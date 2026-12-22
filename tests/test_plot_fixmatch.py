"""The FixMatch plots are drawn from run folders as train_fixmatch writes them."""

import json

import pytest

matplotlib = pytest.importorskip("matplotlib")

from PIL import Image  # noqa: E402

from ssl_imagenet import plot_fixmatch as pf  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"
CLASSES = 4


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_run(root, name, method="fixmatch", seed=0, label_pct=5.0, unlabelled_pct=100.0, threshold=0.95,
             warmup=0, best=0.5, image_root=None):
    folder = root / name
    folder.mkdir(parents=True)
    meta = {"method": method, "seed": seed, "label_pct": label_pct, "unlabelled_pct": unlabelled_pct,
            "threshold": threshold, "dist_align": False, "warmup_steps": warmup}
    (folder / "summary.json").write_text(json.dumps(
        {"meta": meta, "steps_done": 40, "best_dev_top1": best, "elapsed_s": 360.0}))
    _jsonl(folder / "train_log.jsonl", [
        {"step": s, "lambda_u": 0.0 if s <= warmup else 1.0, "pl_share_above_threshold": s / 50,
         "pl_pseudo_label_accuracy": float("nan") if s == 10 else 0.5 + s / 100}
        for s in (10, 20, 30, 40)])
    _jsonl(folder / "eval_log.jsonl", [
        {"step": s, "dev_top1": best * s / 40, "dev_top5": 1.0, "pl_share_above_threshold": 0.6,
         "pl_pseudo_label_accuracy": 0.7, "pl_classes_without_pseudo_labels": 1} for s in (20, 40)])
    _jsonl(folder / "pseudo_per_class.jsonl", [
        {"step": 20, "selected": [5, 3, 0, 1], "correct": [4, 1, 0, 1]},
        {"step": 40, "selected": [9, 4, 2, 0], "correct": [8, 2, 1, 0]}])
    _jsonl(folder / "failures.jsonl", [
        {"step": 40, "confidence": c, "path": "c0/img.JPEG", "pseudo_label": 1, "hidden_label": 0}
        for c in (0.99, 0.97, 0.96)])
    return folder


@pytest.fixture
def runs(tmp_path):
    return [make_run(tmp_path, "base"), make_run(tmp_path, "t07", method="fixmatch_t07", threshold=0.7, warmup=20)]


def _png(path):
    return path.read_bytes()[:8] == PNG


def test_names_say_only_what_differs(tmp_path):
    a = pf.load_run(make_run(tmp_path, "a", seed=0))
    b = pf.load_run(make_run(tmp_path, "b", seed=1))
    assert [r.label for r in pf.name_runs([a, b])] == ["fixmatch, seed 0", "fixmatch, seed 1"]
    c = pf.load_run(make_run(tmp_path, "c", method="fixmatch_da"))
    assert [r.label for r in pf.name_runs([a, c])] == ["fixmatch", "fixmatch_da"]
    assert [r.label for r in pf.name_runs([a, c], ["x", "y"])] == ["x", "y"]


def test_duplicate_names_get_the_folder(tmp_path):
    runs = pf.name_runs([pf.load_run(make_run(tmp_path, "a")), pf.load_run(make_run(tmp_path, "b"))])
    assert [r.label for r in runs] == ["fixmatch (a)", "fixmatch (b)"]


def test_fixmatch_keeps_its_colour(runs):
    named = pf.name_runs([pf.load_run(f) for f in runs])
    assert pf._colours(named)["fixmatch"] == pf.SERIES[1]


def test_warmup_end_comes_from_the_log(runs):
    assert pf._warmup_end(pf.load_run(runs[1])) == 20
    assert pf._warmup_end(pf.load_run(runs[0])) == 0


@pytest.mark.parametrize("kind", ["training", "per-class"])
def test_run_plots_write_png(runs, tmp_path, kind):
    out = tmp_path / f"{kind}.png"
    pf.main([kind, *map(str, runs), "--out", str(out), "--note", "Dry run"])
    assert _png(out)


def test_per_class_picks_the_interval(runs):
    run = pf.load_run(runs[0])
    assert pf._per_class_row(run, None)["step"] == 40
    assert pf._per_class_row(run, 30)["step"] == 20
    with pytest.raises(SystemExit):
        pf._per_class_row(run, 5)


def test_budget_uses_eval_results_and_falls_back_to_dev(tmp_path):
    folders = [make_run(tmp_path, f"u{u}_s{s}", unlabelled_pct=u, seed=s, best=u / 200 + s / 100)
               for u in (10, 30, 100) for s in (0, 1)]
    result = tmp_path / "val.json"
    result.write_text(json.dumps({"checkpoint": str(folders[0] / "last.pt"), "split": "val", "top1": 0.9}))
    runs = [pf.load_run(f) for f in folders]
    points, split = pf.budget_points(runs, [result])
    assert len(points) == 6 and points[0]["value"] == 0.9 and points[1]["value"] == pytest.approx(0.06)
    assert split == "dev (best during training) and val"
    out = tmp_path / "budget.png"
    pf.main(["budget", *map(str, folders), "--results", str(result), "--out", str(out)])
    assert _png(out)


def test_failures_draws_images_and_missing_files(tmp_path):
    train_root = tmp_path / "train"
    (train_root / "c0").mkdir(parents=True)
    Image.new("RGB", (40, 30), (200, 10, 10)).save(train_root / "c0" / "img.JPEG")
    run = make_run(tmp_path, "run")
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "classes.txt").write_text("\n".join(f"n{i:08d}" for i in range(CLASSES)))
    out = tmp_path / "failures.png"
    pf.main(["failures", str(run), "--train-root", str(train_root), "--splits", str(splits), "--out", str(out)])
    assert _png(out)
    with pytest.raises(SystemExit):
        pf.main(["failures", str(run), "--train-root", str(train_root), "--splits", str(splits),
                 "--out", str(out), "--step", "7"])


def test_report_table(runs, tmp_path):
    out = tmp_path / "runs.md"
    pf.main(["report", *map(str, runs), "--out", str(out)])
    lines = out.read_text().splitlines()
    assert lines[0].startswith("| Run | Method |")
    assert "| base | fixmatch | 5% | 100% | 0 | 0.95 | no | 0 | 40 | 50.0% | 50.0% | 60.0% | 70.0% | 1 | 0.10 |" in lines


def test_run_folder_without_summary_reads_config(tmp_path):
    folder = tmp_path / "running"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "data": {"seed": 2, "label_pct": 1, "unlabelled_pct": 30},
        "fixmatch": {"method": "fixmatch_da", "threshold": 0.7, "dist_align": True, "warmup_steps": 0}}))
    run = pf.load_run(folder)
    assert run.method == "fixmatch_da" and run.meta["seed"] == 2 and run.train_log == []
    with pytest.raises(SystemExit):
        pf.load_run(tmp_path)
