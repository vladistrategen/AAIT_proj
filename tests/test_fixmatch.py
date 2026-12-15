from __future__ import annotations

import json
import math

import pytest
import torch

from conftest import NUM_CLASSES
from ssl_imagenet.checkpoint import load_checkpoint, load_model
from ssl_imagenet.fixmatch import (
    DistributionAlignment,
    ModelEMA,
    cosine_schedule,
    fixmatch_loss,
    make_pseudo_labels,
    parameter_groups,
    unlabelled_weight,
)
from ssl_imagenet.loaders import DataConfig
from ssl_imagenet.train_fixmatch import FailureLog, FixMatchConfig, build_parser, configs_from_args, train


# --------------------------------------------------------------------------
# Pseudo-labels and loss
# --------------------------------------------------------------------------

def test_pseudo_labels_mask_follows_threshold():
    logits = torch.tensor([[10.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 5.0]])
    pseudo = make_pseudo_labels(logits, threshold=0.9)
    assert pseudo.labels.tolist() == [0, 0, 2]
    assert pseudo.mask.tolist() == [1.0, 0.0, 1.0]
    assert torch.allclose(pseudo.probs.sum(dim=1), torch.ones(3))


def test_loss_ignores_images_below_threshold():
    logits_x = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 0])
    weak = torch.zeros(6, 3)  # uniform: nothing passes 0.95
    strong = torch.randn(6, 3, requires_grad=True)
    out = fixmatch_loss(logits_x, y, strong, make_pseudo_labels(weak, 0.95), lambda_u=1.0)
    assert out.mask_rate == 0.0
    assert float(out.loss_u) == 0.0
    assert torch.isclose(out.loss, torch.nn.functional.cross_entropy(logits_x, y))


def test_unlabelled_term_is_averaged_over_whole_batch():
    weak = torch.tensor([[20.0, 0.0], [0.0, 0.0]])  # only the first image passes
    strong = torch.tensor([[0.0, 0.0], [5.0, -5.0]])
    pseudo = make_pseudo_labels(weak, 0.95)
    out = fixmatch_loss(torch.zeros(1, 2), torch.tensor([0]), strong, pseudo, lambda_u=2.0)
    expected_u = math.log(2) / 2  # CE of the first image, divided by the batch of 2
    assert out.mask_rate == 0.5
    assert math.isclose(float(out.loss_u), expected_u, rel_tol=1e-5)
    assert math.isclose(float(out.loss), math.log(2) + 2.0 * expected_u, rel_tol=1e-5)


def test_no_gradient_flows_through_the_weak_view():
    weak = torch.tensor([[20.0, 0.0, 0.0]], requires_grad=True)
    strong = torch.zeros(1, 3, requires_grad=True)
    pseudo = make_pseudo_labels(weak, 0.5)
    fixmatch_loss(torch.zeros(1, 3, requires_grad=True), torch.tensor([1]), strong, pseudo, 1.0).loss.backward()
    assert weak.grad is None
    assert strong.grad is not None and strong.grad.abs().sum() > 0


def test_unlabelled_weight_warmup_and_ramp():
    assert unlabelled_weight(0, 1.0) == 1.0
    assert [unlabelled_weight(s, 1.0, warmup_steps=3) for s in range(5)] == [0, 0, 0, 1.0, 1.0]
    ramp = [unlabelled_weight(s, 2.0, warmup_steps=2, ramp_steps=4) for s in range(8)]
    assert ramp == [0, 0, 0.5, 1.0, 1.5, 2.0, 2.0, 2.0]


# --------------------------------------------------------------------------
# Distribution alignment
# --------------------------------------------------------------------------

def test_distribution_alignment_flattens_a_skewed_model():
    align = DistributionAlignment(3, momentum=0.0)  # running mean = this batch
    probs = torch.tensor([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.2, 0.2]])
    aligned = align(probs)
    assert torch.allclose(aligned.sum(dim=1), torch.ones(3))
    assert aligned.mean(dim=0)[0] < probs.mean(dim=0)[0]  # over-predicted class pushed down
    assert aligned.mean(dim=0).std() < probs.mean(dim=0).std()


def test_distribution_alignment_is_identity_when_already_uniform():
    align = DistributionAlignment(4, momentum=0.9)
    probs = torch.full((5, 4), 0.25)
    assert torch.allclose(align(probs), probs)


def test_distribution_alignment_state_round_trip():
    a = DistributionAlignment(3, momentum=0.5)
    a(torch.tensor([[0.9, 0.05, 0.05]]))
    b = DistributionAlignment(3)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.running_mean, b.running_mean) and b.momentum == 0.5


# --------------------------------------------------------------------------
# EMA, optimiser, schedule
# --------------------------------------------------------------------------

def test_ema_averages_parameters_and_copies_buffers():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    ema = ModelEMA(model, decay=0.9, warmup=False)
    before = ema.module[0].weight.clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
        model[1].running_mean.fill_(3.0)
    ema.update(model)
    assert torch.allclose(ema.module[0].weight, 0.9 * before + 0.1 * model[0].weight)
    assert torch.equal(ema.module[1].running_mean, model[1].running_mean)
    assert not any(p.requires_grad for p in ema.module.parameters())


def test_ema_warmup_follows_the_model_early():
    ema = ModelEMA(torch.nn.Linear(2, 2), decay=0.999)
    decays = []
    for _ in range(3):
        decays.append(ema.current_decay())
        ema.update(torch.nn.Linear(2, 2))
    assert decays == pytest.approx([0.1, 2 / 11, 3 / 12])
    ema.updates = 100_000
    assert ema.current_decay() == 0.999


def test_parameter_groups_skip_decay_on_biases_and_norms():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    decay, no_decay = parameter_groups(model, 3e-4)
    assert [p.ndim for p in decay["params"]] == [4]
    assert len(no_decay["params"]) == 3 and no_decay["weight_decay"] == 0.0


def test_cosine_schedule_follows_fixmatch_decay():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_schedule(opt, total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert math.isclose(lrs[0], 0.1) and math.isclose(lrs[9], 1.0)
    assert lrs[10] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(math.cos(7 * math.pi * 89 / 90 / 16))
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def test_failure_log_keeps_most_confident_wrong_labels():
    log = FailureLog(2)
    log.update(
        max_probs=torch.tensor([0.99, 0.97, 0.96, 0.98, 0.50]),
        labels=torch.tensor([1, 1, 1, 0, 1]),
        mask=torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]),
        hidden=torch.tensor([0, 0, 0, 0, 0]),  # image 3 is right, image 4 below threshold
        indices=torch.tensor([10, 11, 12, 13, 14]),
    )
    rows = log.drain()
    assert [r[1] for r in rows] == [10, 11]
    assert log.drain() == []


# --------------------------------------------------------------------------
# End-to-end on the generated dataset
# --------------------------------------------------------------------------

def _configs(fake_imagenet, splits_dir, out, **overrides):
    train_root, _ = fake_imagenet
    data_cfg = DataConfig(
        train_root=str(train_root), splits_dir=str(splits_dir), seed=1, label_pct=20, image_size=32,
        batch_size=8, mu=2, eval_batch_size=32, workers=0, pin_memory=False,
    )
    settings = dict(out_dir=str(out), steps=6, arch="resnet18", lr=0.05, threshold=0.5, device="cpu",
                    log_every=2, eval_every=3, failures_per_eval=5)
    settings.update(overrides)
    return data_cfg, FixMatchConfig(**settings)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_train_writes_logs_and_shared_checkpoint(fake_imagenet, splits_dir, tmp_path):
    out = tmp_path / "run"
    summary = train(*_configs(fake_imagenet, splits_dir, out, dist_align=True, warmup_steps=2))
    assert summary["steps_done"] == 6 and not summary["stopped_early"]

    log = _read_jsonl(out / "train_log.jsonl")
    assert [r["step"] for r in log] == [2, 4, 6]
    assert log[0]["lambda_u"] == 0.0 and log[-1]["lambda_u"] == 1.0
    assert all(0.0 <= r["pl_share_above_threshold"] <= 1.0 for r in log)
    assert all(r["images_per_s"] > 0 for r in log)

    evals = _read_jsonl(out / "eval_log.jsonl")
    assert [r["step"] for r in evals] == [3, 6]
    assert {"dev_top1", "dev_top1_raw"} <= set(evals[0])
    per_class = _read_jsonl(out / "pseudo_per_class.jsonl")
    assert len(per_class[0]["selected"]) == NUM_CLASSES

    payload = load_checkpoint(out / "last.pt")
    assert payload["step"] == 6 and "ema" in payload and "dist_align" in payload["extra"]
    model, info = load_model(out / "last.pt")
    assert info["method"] == "fixmatch" and info["seed"] == 1 and info["label_pct"] == 20.0
    assert info["weights"] == "ema" and info["dist_align"] is True
    assert (out / "best_dev.pt").exists() and (out / "summary.json").exists()


def test_train_refuses_to_overwrite_a_run(fake_imagenet, splits_dir, tmp_path):
    out = tmp_path / "run"
    train(*_configs(fake_imagenet, splits_dir, out, steps=2, eval_every=2))
    with pytest.raises(FileExistsError):
        train(*_configs(fake_imagenet, splits_dir, out, steps=2, eval_every=2))


def test_resume_continues_from_last_step(fake_imagenet, splits_dir, tmp_path):
    out = tmp_path / "run"
    train(*_configs(fake_imagenet, splits_dir, out, steps=6, max_hours=0.0))  # stops after the first step
    assert load_checkpoint(out / "last.pt")["step"] == 1
    assert load_checkpoint(out / "last.pt")["extra"]["ema_updates"] == 1
    summary = train(*_configs(fake_imagenet, splits_dir, out, steps=6, resume=str(out / "last.pt")))
    assert summary["steps_done"] == 6
    assert _read_jsonl(out / "train_log.jsonl")[-1]["step"] == 6


def test_joint_forward_runs(fake_imagenet, splits_dir, tmp_path):
    summary = train(*_configs(fake_imagenet, splits_dir, tmp_path / "run", steps=2, eval_every=2, joint_forward=True))
    assert summary["steps_done"] == 2


def test_label_pct_100_is_rejected(fake_imagenet, splits_dir, tmp_path):
    data_cfg, cfg = _configs(fake_imagenet, splits_dir, tmp_path / "run")
    data_cfg.label_pct = 100
    with pytest.raises(ValueError):
        train(data_cfg, cfg)


def test_command_line_maps_to_configs():
    args = build_parser().parse_args([
        "--train-root", "t", "--splits", "s", "--out", "o", "--label-pct", "0.1", "--threshold", "0.7",
        "--dist-align", "--warmup-steps", "500", "--unlabelled-pct", "30", "--method", "fixmatch_t07",
    ])
    data_cfg, cfg = configs_from_args(args)
    assert data_cfg.label_pct == 0.1 and data_cfg.unlabelled_pct == 30
    assert cfg.threshold == 0.7 and cfg.dist_align and cfg.warmup_steps == 500 and cfg.method == "fixmatch_t07"
