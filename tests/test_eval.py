from __future__ import annotations

import csv
import itertools
import json

import pytest
import torch

from conftest import DEV_PER_CLASS, NUM_CLASSES, VAL_PER_CLASS
from ssl_imagenet import aggregate_seeds, bench_loader
from ssl_imagenet import evaluate as evaluate_cli
from ssl_imagenet.checkpoint import build_model, clean_state_dict, load_checkpoint, load_model, save_checkpoint
from ssl_imagenet.evaluate import evaluate
from ssl_imagenet.groups import load_groups, read_groups_file
from ssl_imagenet.loaders import DataConfig, build_loaders
from ssl_imagenet.splits import SplitStore


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A randomly initialised ResNet-18 with EMA weights that differ from the raw ones."""
    torch.manual_seed(0)
    model = build_model("resnet18", NUM_CLASSES)
    ema = build_model("resnet18", NUM_CLASSES)
    path = tmp_path_factory.mktemp("ckpt") / "run" / "last.pt"
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    save_checkpoint(
        path,
        model,
        arch="resnet18",
        num_classes=NUM_CLASSES,
        step=123,
        meta={"method": "fixmatch", "seed": 1, "label_pct": 20.0},
        ema_model=ema,
        optimizer=optimizer,
    )
    return path, model, ema


def _config(fake_imagenet, splits_dir) -> DataConfig:
    return DataConfig(
        train_root=str(fake_imagenet[0]),
        val_root=str(fake_imagenet[1]),
        splits_dir=str(splits_dir),
        label_pct=20,
        image_size=32,
        batch_size=8,
        mu=2,
        eval_batch_size=16,
        workers=0,
        pin_memory=False,
    )


# ---------------------------------------------------------------- checkpoints

def test_checkpoint_round_trip(checkpoint):
    path, model, ema = checkpoint
    assert not path.with_name("last.pt.tmp").exists()
    payload = load_checkpoint(path)
    assert payload["step"] == 123 and payload["arch"] == "resnet18" and "optimizer" in payload

    loaded_ema, info = load_model(path)
    assert info["weights"] == "ema" and info["method"] == "fixmatch" and info["seed"] == 1
    assert not loaded_ema.training
    loaded_raw, info_raw = load_model(path, prefer_ema=False)
    assert info_raw["weights"] == "model"
    for name, value in model.state_dict().items():
        assert torch.equal(loaded_raw.state_dict()[name], value)
    for name, value in ema.state_dict().items():
        assert torch.equal(loaded_ema.state_dict()[name], value)


def test_wrapper_prefixes_are_removed():
    state = {"module.conv.weight": torch.zeros(1), "_orig_mod.module.fc.bias": torch.zeros(1), "bn.weight": torch.zeros(1)}
    assert sorted(clean_state_dict(state)) == ["bn.weight", "conv.weight", "fc.bias"]


def test_foreign_files_are_rejected(tmp_path):
    torch.save({"weights": 1}, tmp_path / "other.pt")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "other.pt")


# ---------------------------------------------------------------- evaluate()

def test_evaluate_restores_training_mode_and_counts_every_image(checkpoint, fake_imagenet, splits_dir):
    _, model, _ = checkpoint
    data = build_loaders(_config(fake_imagenet, splits_dir), with_unlabelled=False)
    model.train()
    result = evaluate(model, data.val, "cpu", NUM_CLASSES)
    assert model.training
    assert result.n == NUM_CLASSES * VAL_PER_CLASS
    assert set(result.per_class_total.tolist()) == {VAL_PER_CLASS}
    partial = evaluate(model, data.val, "cpu", NUM_CLASSES, max_batches=1, confusion=False)
    assert partial.n == 16 and partial.confusion is None


def test_pipeline_delivers_learnable_data(fake_imagenet, splits_dir):
    """Each fake class has its own colour: a linear model on the mean colour must learn it.

    This fails if images and labels are misaligned anywhere in the pipeline.
    """
    torch.manual_seed(0)
    data = build_loaders(_config(fake_imagenet, splits_dir), with_unlabelled=False)
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 64), torch.nn.ReLU(), torch.nn.Linear(64, NUM_CLASSES)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    before = evaluate(model, data.dev, "cpu", NUM_CLASSES).top1
    for images, labels in itertools.islice(data.labelled, 300):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(images), labels).backward()
        optimizer.step()
    dev = evaluate(model, data.dev, "cpu", NUM_CLASSES)
    val = evaluate(model, data.val, "cpu", NUM_CLASSES)
    assert dev.top1 > 0.8 > before, (before, dev.top1)
    assert val.top1 > 0.8, val.top1


# ---------------------------------------------------------------- command line

def test_eval_command_on_val_and_dev(checkpoint, fake_imagenet, splits_dir, tmp_path, capsys):
    path, _, ema = checkpoint
    common = ["--checkpoint", str(path), "--splits", str(splits_dir), "--image-size", "32",
              "--batch-size", "16", "--workers", "0", "--device", "cpu"]
    out, per_class = tmp_path / "res" / "val.json", tmp_path / "res" / "val_classes.csv"
    report = evaluate_cli.main(common + ["--split", "val", "--val-root", str(fake_imagenet[1]),
                                         "--out", str(out), "--per-class-csv", str(per_class)])
    assert "top-1" in capsys.readouterr().out

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["n"] == NUM_CLASSES * VAL_PER_CLASS and saved["complete"]
    assert (saved["method"], saved["seed"], saved["label_pct"], saved["split"]) == ("fixmatch", 1, 20.0, "val")
    assert (saved["arch"], saved["step"], saved["weights"]) == ("resnet18", 123, "ema")
    assert saved["top1_ci"][0] <= saved["top1"] <= saved["top1_ci"][1]
    assert saved["top1"] == report["top1"]

    # The command must agree with a direct evaluation of the same weights.
    data = build_loaders(_config(fake_imagenet, splits_dir), with_unlabelled=False)
    direct = evaluate(ema.eval(), data.val, "cpu", NUM_CLASSES)
    assert saved["top1"] == pytest.approx(direct.top1) and saved["top5"] == pytest.approx(direct.top5)

    rows = list(csv.DictReader(open(per_class, encoding="utf-8", newline="")))
    assert len(rows) == NUM_CLASSES
    assert [row["class"] for row in rows] == SplitStore(splits_dir).classes
    assert all(int(row["n"]) == VAL_PER_CLASS for row in rows)

    dev = evaluate_cli.main(common + ["--split", "dev", "--train-root", str(fake_imagenet[0]),
                                      "--no-ema", "--method", "renamed", "--seed", "7"])
    assert dev["n"] == NUM_CLASSES * DEV_PER_CLASS
    assert (dev["weights"], dev["method"], dev["seed"]) == ("model", "renamed", 7)

    with pytest.raises(SystemExit):
        evaluate_cli.main(common + ["--split", "val"])  # no --val-root


def test_eval_command_with_a_groups_file(checkpoint, fake_imagenet, splits_dir, tmp_path):
    path, _, _ = checkpoint
    classes = SplitStore(splits_dir).classes
    groups_file = tmp_path / "groups.csv"
    groups_file.write_text(
        "wnid,group\n" + "".join(f"{wnid},{'warm' if i < 4 else 'cold'}\n" for i, wnid in enumerate(classes[:-1])),
        encoding="utf-8",
    )
    assert read_groups_file(groups_file)[classes[0]] == "warm"
    assert load_groups(classes, groups_file)[-1] == "other"  # a class the file does not list

    report = evaluate_cli.main(["--checkpoint", str(path), "--splits", str(splits_dir), "--split", "val",
                                "--val-root", str(fake_imagenet[1]), "--image-size", "32", "--workers", "0",
                                "--device", "cpu", "--groups", str(groups_file)])
    assert set(report["groups"]) == {"warm", "cold", "other"}
    assert report["groups"]["warm"]["num_classes"] == 4 and report["groups"]["warm"]["n"] == 4 * VAL_PER_CLASS
    assert sum(group["n"] for group in report["groups"].values()) == report["n"]


def test_packaged_imagenet_groups():
    from ssl_imagenet.groups import DEFAULT_GROUPS_FILE

    mapping = read_groups_file(DEFAULT_GROUPS_FILE)
    assert len(mapping) == 1000
    classes = sorted(mapping)  # the ImageNet class index is the sorted wnid order
    groups = load_groups(classes)
    dogs = [index for index, group in enumerate(groups) if group == "dog"]
    assert dogs == list(range(151, 269))  # the 118 dog breeds
    assert groups.count("bird") == 59
    assert groups[0] == "fish" and mapping["n02123045"] == "cat"  # tench, tabby


def test_default_groups_do_not_apply_to_other_datasets(splits_dir):
    assert load_groups(SplitStore(splits_dir).classes) is None
    with pytest.raises(FileNotFoundError):
        load_groups(["n1"], "does_not_exist.csv")


def _write_result(folder, method, label_pct, seed, top1, top5=0.9, split="val"):
    path = folder / f"{method}_{label_pct}_{seed}_{split}.json"
    path.write_text(json.dumps({"method": method, "label_pct": label_pct, "seed": seed, "split": split,
                                "top1": top1, "top5": top5}), encoding="utf-8")
    return path


def test_aggregate_seeds(tmp_path, capsys):
    for seed, (fix, sup) in enumerate([(0.52, 0.40), (0.50, 0.39), (0.54, 0.41)]):
        _write_result(tmp_path, "fixmatch", 1.0, seed, fix)
        _write_result(tmp_path, "supervised", 1.0, seed, sup)
    _write_result(tmp_path, "fixmatch", 10.0, 0, 0.70)

    out = tmp_path / "summary.json"
    output = aggregate_seeds.main([str(tmp_path / "*_val.json"), "--compare", "fixmatch", "supervised", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "| fixmatch | 1% | val | 3 | 52.00 +/- 4.97 |" in printed
    assert "| fixmatch | 10% | val | 1 | 70.00 |" in printed
    assert printed.isascii()

    runs = {(row["method"], row["label_pct"]): row for row in output["runs"]}
    assert runs[("fixmatch", 1.0)]["top1"]["mean"] == pytest.approx(0.52)
    assert runs[("fixmatch", 1.0)]["top1"]["half_width"] == pytest.approx(4.3027 * 0.02 / 3 ** 0.5, rel=1e-4)
    assert runs[("supervised", 1.0)]["seeds"] == [0, 1, 2]

    (comparison,) = output["comparison"]
    assert comparison["label_pct"] == 1.0 and comparison["seeds"] == [0, 1, 2]
    assert comparison["top1"]["mean"] == pytest.approx(0.12) and comparison["top1"]["significant"]
    assert json.loads(out.read_text(encoding="utf-8"))["confidence"] == 0.95


def test_aggregate_rejects_incomplete_and_duplicate_results(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"top1": 0.5, "top5": 0.9, "split": "val"}), encoding="utf-8")
    with pytest.raises(ValueError, match="method"):
        aggregate_seeds.load_results([str(bad)])
    a = _write_result(tmp_path, "fixmatch", 1.0, 0, 0.5)
    b = tmp_path / "copy.json"
    b.write_text(a.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="two results"):
        aggregate_seeds.aggregate(aggregate_seeds.load_results([str(a), str(b)]))


def test_loader_benchmark(fake_imagenet, splits_dir, tmp_path, capsys):
    out = tmp_path / "throughput.json"
    report = bench_loader.main(["--train-root", str(fake_imagenet[0]), "--splits", str(splits_dir),
                                "--label-pct", "20", "--image-size", "32", "--batch-size", "4", "--mu", "2",
                                "--eval-batch-size", "8", "--workers", "0", "--batches", "3", "--warmup", "1",
                                "--out", str(out)])
    assert "images/s" in capsys.readouterr().out
    (row,) = report["results"]
    assert row["workers"] == 0
    assert row["labelled"]["images"] == 12 and row["unlabelled"]["images"] == 24
    assert row["dev"]["images"] == 16  # 24 dev images: 1 warm-up batch of 8, then 2 batches
    for name in ("labelled", "unlabelled", "dev"):
        assert row[name]["images_per_second"] > 0
    assert json.loads(out.read_text(encoding="utf-8"))["image_size"] == 32
