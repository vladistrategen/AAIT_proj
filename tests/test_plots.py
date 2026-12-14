"""The plots are drawn from the files that the other commands write."""

import json

import pytest

matplotlib = pytest.importorskip("matplotlib")

from matplotlib.colors import to_hex  # noqa: E402

from ssl_imagenet import plot_results  # noqa: E402
from ssl_imagenet.aggregate_seeds import aggregate  # noqa: E402
from ssl_imagenet.split_report import report_splits  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _draw(function, *args, **kwargs):
    with matplotlib.rc_context(plot_results.STYLE):
        return function(*args, **kwargs)


def _texts(fig):
    return [t.get_text() for t in fig.texts]


def _results():
    """Eval results as aggregate_seeds reads them: two methods on three seeds, one method on one seed."""
    results = []
    for method, base in (("fixmatch", 0.40), ("supervised", 0.20), ("single", 0.30)):
        for pct in (1.0, 10.0):
            for seed in (0, 1, 2) if method != "single" else (0,):
                top1 = base + pct / 100 + seed / 100
                results.append({"method": method, "label_pct": pct, "split": "val", "seed": seed, "top1": top1,
                                "top5": min(1.0, top1 + 0.3), "_file": f"{method}_{pct}_{seed}.json"})
    return results


def test_class_balance_plot_reads_the_split_report(splits_dir, tmp_path):
    report = report_splits(splits_dir)
    out = plot_results.save_plot("class-balance", _write(tmp_path / "balance.json", report), tmp_path / "balance.png")
    assert out.read_bytes().startswith(PNG)

    fig = _draw(plot_results.plot_class_balance, report, note="test data")
    assert [ax.get_title(loc="left").split(" ")[0] for ax in fig.axes] == ["5%", "20%", "50%"]
    assert "test data" in _texts(fig)
    # 8 classes in the fixture: the bars of every panel add up to all of them
    for ax in fig.axes:
        assert sum(bar.get_height() for bar in ax.patches) == 8


def test_seeds_plot_reads_the_seed_summary(tmp_path):
    summary = {"confidence": 0.95, "runs": aggregate(_results())}
    out = plot_results.save_plot("seeds", _write(tmp_path / "summary.json", summary), tmp_path / "seeds.png")
    assert out.read_bytes().startswith(PNG)

    fig = _draw(plot_results.plot_seeds, summary)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["supervised", "fixmatch", "single"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1%", "10%"]
    with pytest.raises(SystemExit):
        _draw(plot_results.plot_seeds, summary, split="dev")


def test_a_method_keeps_its_colour_when_plotted_alone():
    summary = {"confidence": 0.95, "runs": aggregate(_results())}
    fig = _draw(plot_results.plot_seeds, summary, methods=["fixmatch"])
    colours = {to_hex(line.get_color()) for line in fig.axes[0].lines}
    assert colours == {plot_results.SERIES[plot_results.METHOD_SLOTS["fixmatch"]]}


def test_loader_plot(tmp_path):
    report = {
        "image_size": 64, "batch_size": 16, "mu": 3, "eval_batch_size": 32,
        "results": [
            {"workers": w, "labelled": {"images_per_second": a}, "unlabelled": {"images_per_second": b},
             "dev": {"images_per_second": c}}
            for w, a, b, c in ((4, 900.0, 500.0, 1200.0), (0, 200.0, 90.0, 300.0))
        ],
    }
    out = plot_results.save_plot("loader", _write(tmp_path / "loader.json", report), tmp_path / "loader.svg")
    assert out.read_bytes().lstrip().startswith(b"<?xml")

    ax = _draw(plot_results.plot_loader_throughput, report).axes[0]
    assert len(ax.lines) == 3
    assert list(ax.lines[0].get_xdata()) == [0, 4]  # sorted by worker count
    assert ax.get_ylim()[0] == 0


def test_gpu_plot_says_when_the_gpu_was_busy(tmp_path):
    report = {
        "gpu": "Test GPU", "torch": "2.0", "date": "2026-01-01", "gpu_busy_at_start": True,
        "results": [{"label": "train", "images_per_second": 1000.0}, {"label": "eval", "images_per_second": 3000.0}],
    }
    fig = _draw(plot_results.plot_gpu_speed, report)
    assert any("not a valid speed measurement" in text for text in _texts(fig))
    report["gpu_busy_at_start"] = False
    assert not any("not a valid" in text for text in _texts(_draw(plot_results.plot_gpu_speed, report)))

    out = plot_results.main(["gpu", str(_write(tmp_path / "gpu.json", report)), "--out", str(tmp_path / "p" / "gpu.png")])
    assert out.read_bytes().startswith(PNG)


def test_groups_plot_ranks_the_groups(tmp_path):
    result = {
        "method": "fixmatch", "label_pct": 1.0, "seed": 0, "split": "val", "n": 300,
        "groups": {
            "bird": {"num_classes": 2, "n": 100, "top1_error": 0.2, "top5_error": 0.1, "within_group_confusion": 0.15},
            "dog": {"num_classes": 3, "n": 150, "top1_error": 0.6, "top5_error": 0.2, "within_group_confusion": 0.5},
            "fish": {"num_classes": 1, "n": 50, "top1_error": 0.4, "top5_error": 0.1, "within_group_confusion": 0.0},
        },
    }
    ax = _draw(plot_results.plot_groups, result).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["dog (3)", "fish (1)", "bird (2)"]
    # two segments for each group, and together they are the top-1 error
    widths = [bar.get_width() for bar in ax.patches]
    assert widths[:3] == pytest.approx([50.0, 0.0, 15.0])
    assert [a + b for a, b in zip(widths[:3], widths[3:])] == pytest.approx([60.0, 40.0, 20.0])

    del result["groups"]
    with pytest.raises(SystemExit):
        _draw(plot_results.plot_groups, result)
