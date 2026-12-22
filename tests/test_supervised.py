from __future__ import annotations

import json

import pytest

from conftest import NUM_CLASSES
from ssl_imagenet.checkpoint import load_checkpoint, load_model
from ssl_imagenet.loaders import DataConfig, build_loaders
from ssl_imagenet.train_supervised import SupervisedConfig, build_parser, configs_from_args, matched_steps, train


def _configs(fake_imagenet, splits_dir, out, label_pct=20, **overrides):
    data_cfg = DataConfig(
        train_root=str(fake_imagenet[0]), splits_dir=str(splits_dir), seed=1, label_pct=label_pct, image_size=32,
        batch_size=8, eval_batch_size=32, workers=0, pin_memory=False, strong_labelled=True,
    )
    settings = dict(out_dir=str(out), steps=6, arch="resnet18", lr=0.05, device="cpu", log_every=2, eval_every=3)
    settings.update(overrides)
    return data_cfg, SupervisedConfig(**settings)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_matched_steps_counts_the_weak_forward_pass():
    # 64 labelled + 320 strong + 320 / 3 weak = 490.7 image passes per FixMatch step
    assert matched_steps(100_000, 64, 5, 128) == 383_333
    assert matched_steps(200, 16, 3, 16) == 1000
    assert matched_steps(10, 8, 0, 8) == 10  # no unlabelled images: same steps


def test_train_writes_logs_and_shared_checkpoint(fake_imagenet, splits_dir, tmp_path):
    out = tmp_path / "run"
    summary = train(*_configs(fake_imagenet, splits_dir, out))
    assert summary["steps_done"] == 6 and not summary["stopped_early"]
    log = _read_jsonl(out / "train_log.jsonl")
    assert [r["step"] for r in log] == [2, 4, 6]
    assert all(0.0 <= r["train_top1"] <= 1.0 and r["images_per_s"] > 0 for r in log)
    assert [r["step"] for r in _read_jsonl(out / "eval_log.jsonl")] == [3, 6]
    _, info = load_model(out / "last.pt")
    assert info["method"] == "supervised" and info["seed"] == 1 and info["label_pct"] == 20.0
    assert info["weights"] == "ema" and info["strong_labelled"] is True
    assert (out / "best_dev.pt").exists() and (out / "summary.json").exists()


def test_upper_bound_trains_on_every_non_dev_image(fake_imagenet, splits_dir, tmp_path):
    data_cfg, cfg = _configs(fake_imagenet, splits_dir, tmp_path / "run", label_pct=100, steps=2, eval_every=2)
    data = build_loaders(data_cfg, with_unlabelled=False)
    small = build_loaders(_configs(fake_imagenet, splits_dir, tmp_path)[0], with_unlabelled=False)
    assert data.unlabelled is None and data.num_classes == NUM_CLASSES
    assert len(data.labelled.dataset) > len(small.labelled.dataset)
    assert train(data_cfg, cfg)["meta"]["label_pct"] == 100.0


def test_refuses_to_overwrite_then_resumes(fake_imagenet, splits_dir, tmp_path):
    out = tmp_path / "run"
    summary = train(*_configs(fake_imagenet, splits_dir, out, max_hours=0.0))  # stops after the first step
    assert summary["stopped_early"] and load_checkpoint(out / "last.pt")["step"] == 1
    with pytest.raises(FileExistsError):
        train(*_configs(fake_imagenet, splits_dir, out))
    summary = train(*_configs(fake_imagenet, splits_dir, out, resume=str(out / "last.pt")))
    assert summary["steps_done"] == 6


def test_command_line_maps_to_configs():
    base = ["--train-root", "t", "--splits", "s", "--out", "o"]
    data_cfg, cfg = configs_from_args(build_parser().parse_args(base + ["--match-fixmatch-steps", "100000"]))
    assert cfg.steps == 383_333 and cfg.method == "supervised" and data_cfg.strong_labelled
    data_cfg, cfg = configs_from_args(build_parser().parse_args(base + ["--weak-aug", "--label-pct", "100"]))
    assert cfg.steps == 100_000 and not data_cfg.strong_labelled and data_cfg.label_pct == 100
    with pytest.raises(SystemExit):
        build_parser().parse_args(base + ["--steps", "5", "--match-fixmatch-steps", "5"])
