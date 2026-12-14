"""Plots of the result files written by the other commands.

    python -m ssl_imagenet.plot_results class-balance results/class_balance.json --out plots/class_balance.png
    python -m ssl_imagenet.plot_results loader results/loader_throughput.json --out plots/loader_throughput.png
    python -m ssl_imagenet.plot_results seeds results/summary.json --out plots/seeds_top1.png
    python -m ssl_imagenet.plot_results groups results/fixmatch_1pct_seed0_val.json --out plots/groups.png
    python -m ssl_imagenet.plot_results gpu benchmarks/gpu_speed.json --out plots/gpu_speed.png

The file extension of ``--out`` picks the format (.png, .pdf or .svg).
``--note`` adds a line under the title, for anything the reader must know
about the data, such as "dry run on generated data".

Needs matplotlib. Nothing else in the package does.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Colours. The series colours are used in this fixed order and never cycled:
# the first three stay distinguishable under the common colour-vision
# deficiencies in any pairing, the rest only as neighbours.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

# A method keeps its colour in every plot, whatever else is plotted with it.
METHOD_SLOTS = {"supervised": 0, "fixmatch": 1}
LOADER_SERIES = [
    ("labelled", "Labelled"),
    ("unlabelled", "Unlabelled (two views per image)"),
    ("dev", "Dev (eval transform)"),
]

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "savefig.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "svg.fonttype": "none",
}

WIDTH = 7.2  # inches: the text width of an A4 page with normal margins


# --------------------------------------------------------------------------- helpers

def _figure(height: float, title: str, subtitle: str | None = None, note: str | None = None, width: float = WIDTH) -> Figure:
    """An empty figure with the title lines placed at the top left."""
    header = 0.36 + 0.22 * bool(subtitle) + 0.22 * bool(note)
    total = height + header
    fig = Figure(figsize=(width, total))
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 1 - header / total), w_pad=0.12, h_pad=0.08)
    x = 0.14 / width
    y = 1 - 0.12 / total
    fig.text(x, y, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    y -= 0.27 / total
    if subtitle:
        fig.text(x, y, subtitle, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
        y -= 0.22 / total
    if note:
        fig.text(x, y, note, ha="left", va="top", fontsize=9, fontweight="bold", color=INK)
    return fig


def _thousands(value: float, _position=None) -> str:
    return f"{value:,.0f}"


def _pct(value: float) -> str:
    """0.1 -> '0.1%', 10.0 -> '10%'."""
    return f"{value:g}%"


def _value_axis(ax, axis: str) -> None:
    """Hairline grid along the value axis; the category axis keeps only its baseline."""
    ax.grid(axis=axis)
    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)


def _legend_above(ax, **kwargs) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, handletextpad=0.5,
              columnspacing=1.6, labelcolor=INK_SECONDARY, **kwargs)


def _method_order(methods: Sequence[str]) -> list[str]:
    """Known methods first, in their fixed order, then the others by name."""
    return sorted(methods, key=lambda m: (METHOD_SLOTS.get(m, len(METHOD_SLOTS)), m))


def _method_slots(methods: Sequence[str]) -> dict[str, int]:
    """The colour slot of each method. Known methods keep theirs; others take the next free ones."""
    slots = {m: METHOD_SLOTS[m] for m in methods if m in METHOD_SLOTS}
    free = [i for i in range(len(SERIES)) if i not in METHOD_SLOTS.values()]
    others = [m for m in sorted(methods) if m not in METHOD_SLOTS]
    if len(others) > len(free):
        raise SystemExit(f"too many methods for one plot ({len(methods)}); pick some with --methods")
    slots.update(zip(others, free))
    return slots


# --------------------------------------------------------------------------- class balance

def plot_class_balance(report: dict, note: str | None = None) -> Figure:
    """Small multiples: for each label fraction, how many classes have how many labelled images."""
    labelled = [entry for entry in report["splits"].values() if "label_pct" in entry]
    if not labelled:
        raise SystemExit("the report has no labelled subsets")
    pcts = sorted({entry["label_pct"] for entry in labelled})
    seeds = sorted({entry["seed"] for entry in labelled})
    spread = max(entry["max_per_class"] - entry["min_per_class"] for entry in labelled)
    subtitle = (
        f"{report['num_classes']:,} classes. "
        + ("Per-class counts differ by at most 1 in every subset." if spread <= 1
           else f"Per-class counts differ by up to {spread} within a subset.")
    )
    fig = _figure(2.6, "Images per class in each labelled subset", subtitle, note)
    axes = fig.subplots(1, len(pcts), sharey=True, squeeze=False)[0]
    # Every panel shows the same number of x units, so bars have the same width everywhere.
    half_span = max(e["max_per_class"] - e["min_per_class"] for e in labelled) / 2 + 1.0

    for ax, pct in zip(axes, pcts):
        by_seed = {e["seed"]: e for e in labelled if e["label_pct"] == pct}
        histograms = {s: {int(k): v for k, v in by_seed[s]["histogram"].items()} for s in sorted(by_seed)}
        counts = sorted({k for h in histograms.values() for k in h})
        same = len({json.dumps(h, sort_keys=True) for h in histograms.values()}) == 1
        series = [(None, next(iter(histograms.values())))] if same else list(histograms.items())
        width = 0.34 if same else 0.8 / len(series)
        for i, (seed, histogram) in enumerate(series):
            offset = 0.0 if same else (i - (len(series) - 1) / 2) * width
            xs = [c + offset for c in counts]
            ys = [histogram.get(c, 0) for c in counts]
            ax.bar(xs, ys, width=width, color=SERIES[0 if same else seeds.index(seed)], edgecolor=SURFACE,
                   linewidth=1.5, label=None if same else f"Seed {seed}")
            for x, y in zip(xs, ys):
                if y:
                    ax.annotate(f"{y:,}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center",
                                va="bottom", fontsize=8.5, color=INK)
        images = next(iter(by_seed.values()))["num_images"]
        ax.set_title(f"{_pct(pct)} labels: {images:,} images", loc="left")
        ax.set_xlabel("Labelled images per class")
        if 2 * half_span <= 14:
            ax.set_xticks(range(max(0, math.ceil(counts[0] - half_span)), counts[-1] + math.floor(half_span) + 1))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        centre = (counts[0] + counts[-1]) / 2
        ax.set_xlim(centre - half_span, centre + half_span)
        ax.margins(y=0.14)
        _value_axis(ax, "y")
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
        if not same and ax is axes[-1]:
            ax.legend(loc="upper right", labelcolor=INK_SECONDARY)
    axes[0].set_ylabel("Classes")
    if all(len({json.dumps(e["histogram"], sort_keys=True) for e in labelled if e["label_pct"] == p}) == 1 for p in pcts):
        fig.text(1 - 0.14 / WIDTH, 0.012, "Identical for seeds " + ", ".join(str(s) for s in seeds),
                 ha="right", va="bottom", fontsize=8.5, color=INK_SECONDARY)
        fig.get_layout_engine().set(rect=(0, 0.06, 1, fig.get_layout_engine().get()["rect"][3] - 0.06))
    return fig


# --------------------------------------------------------------------------- loader throughput

def plot_loader_throughput(report: dict, note: str | None = None) -> Figure:
    """Images per second of each loader against the number of worker processes."""
    rows = sorted(report["results"], key=lambda r: r["workers"])
    workers = [r["workers"] for r in rows]
    subtitle = (
        f"{report['image_size']} px. Batches: labelled {report['batch_size']}, "
        f"unlabelled {report['mu'] * report['batch_size']}, dev {report['eval_batch_size']}."
    )
    fig = _figure(3.3, "Data-loader throughput by number of worker processes", subtitle, note)
    ax = fig.subplots()
    ends = []
    for i, (key, label) in enumerate(LOADER_SERIES):
        if not all(key in r for r in rows):
            continue
        values = [r[key]["images_per_second"] for r in rows]
        ax.plot(workers, values, color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, solid_capstyle="round",
                solid_joinstyle="round", clip_on=False, zorder=3)
        ends.append(values[-1])
    top = max(ends + [r[k]["images_per_second"] for r in rows for k, _ in LOADER_SERIES if k in r])
    ax.set_ylim(0, top * 1.12)
    # Value at the end of each line, unless two ends are too close to label apart.
    if all(abs(a - b) > 0.06 * top for i, a in enumerate(ends) for b in ends[i + 1:]):
        for value in ends:
            ax.annotate(_thousands(value), (workers[-1], value), xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=9, color=INK)
    ax.set_xticks(workers)
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Images per second")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    pad = max(0.5, 0.06 * (workers[-1] - workers[0]))
    ax.set_xlim(workers[0] - pad, workers[-1] + 2.2 * pad)
    _value_axis(ax, "y")
    _legend_above(ax, ncols=3)
    return fig


# --------------------------------------------------------------------------- seeds

def plot_seeds(summary: dict, metric: str = "top1", split: str = "val", methods: Sequence[str] | None = None,
               note: str | None = None) -> Figure:
    """Mean and confidence interval over seeds, for each method and label fraction."""
    runs = [r for r in summary["runs"] if r["split"] == split and (not methods or r["method"] in methods)]
    if not runs:
        available = sorted({r["split"] for r in summary["runs"]})
        raise SystemExit(f"no runs for split '{split}' (the file has: {', '.join(available) or 'none'})")
    names = _method_order(sorted({r["method"] for r in runs}))
    slots = _method_slots(names)
    pcts = sorted({r["label_pct"] for r in runs})
    counts = sorted({r[metric]["n"] for r in runs})
    confidence = round(100 * summary.get("confidence", 0.95))
    seeds_text = f"{counts[0]} seeds" if len(counts) == 1 else f"{counts[0]} to {counts[-1]} seeds"
    subtitle = (
        f"Large marker: mean. Bar: {confidence}% Student-t interval over {seeds_text}. Small dots: single seeds."
        if counts[-1] > 1 else "One seed for each run, so there are no intervals."
    )
    label = {"top1": "Top-1", "top5": "Top-5"}[metric]
    fig = _figure(3.4, f"{label} accuracy on the {split} split", subtitle, note)
    ax = fig.subplots()
    step = 0.2 if len(names) <= 3 else 0.7 / len(names)
    for i, name in enumerate(names):
        colour, marker = SERIES[slots[name]], MARKERS[slots[name]]
        offset = (i - (len(names) - 1) / 2) * step
        for run in (r for r in runs if r["method"] == name):
            x = pcts.index(run["label_pct"]) + offset
            stat = run[metric]
            lo, hi = stat.get("lo"), stat.get("hi")
            if lo is not None and hi is not None and not (math.isnan(lo) or math.isnan(hi)):
                ax.plot([x, x], [100 * max(lo, 0.0), 100 * min(hi, 1.0)], color=colour, linewidth=2,
                        solid_capstyle="round", zorder=2)
            if len(stat.get("values", [])) > 1:
                ax.plot([x + 0.055] * len(stat["values"]), [100 * v for v in stat["values"]], linestyle="none",
                        marker="o", markersize=3.5, color=colour, alpha=0.55, markeredgewidth=0, zorder=2)
            ax.plot([x], [100 * stat["mean"]], linestyle="none", marker=marker, markersize=8.5, color=colour,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.plot([], [], linestyle="none", marker=marker, markersize=8, color=colour, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=name)
    ax.set_xticks(range(len(pcts)), [_pct(p) for p in pcts])
    ax.set_xlim(-0.6, len(pcts) - 0.4)
    ax.set_xlabel("Labelled share of the training set")
    ax.set_ylabel(f"{label} accuracy (%)")
    low, high = ax.get_ylim()
    ax.set_ylim(max(0.0, low - 2), min(100.5, high + 2))
    _value_axis(ax, "y")
    if len(names) > 1:
        _legend_above(ax, ncols=min(len(names), 4))
    else:
        ax.set_title(f"Method: {names[0]}", loc="left", color=INK_SECONDARY)
    return fig


# --------------------------------------------------------------------------- class groups

def plot_groups(result: dict, note: str | None = None) -> Figure:
    """Top-1 error of each group of related classes, largest first."""
    groups = result.get("groups")
    if not groups:
        raise SystemExit("this eval result has no class groups (they are only known for the ImageNet classes; "
                         "see --groups of ssl_imagenet.evaluate)")
    names = sorted(groups, key=lambda g: (-groups[g]["top1_error"], g))
    split_errors = all("within_group_confusion" in groups[g] for g in names)
    parts = [f"{result[k]}" if k != "label_pct" else f"{_pct(result[k])} labels" for k in ("method", "label_pct") if k in result]
    if "seed" in result:
        parts.append(f"seed {result['seed']}")
    parts.append(f"{result.get('split', 'eval')} split, {result['n']:,} images")
    fig = _figure(0.55 + 0.24 * len(names), "Top-1 error by group of related classes", ", ".join(parts) + ".", note)
    ax = fig.subplots()
    ys = list(range(len(names)))
    total = [100 * groups[g]["top1_error"] for g in names]
    if split_errors:
        inside = [100 * groups[g]["within_group_confusion"] for g in names]
        outside = [max(t - i, 0.0) for t, i in zip(total, inside)]
        ax.barh(ys, inside, height=0.62, color=SERIES[0], edgecolor=SURFACE, linewidth=1.2,
                label="Wrong class, same group")
        ax.barh(ys, outside, left=inside, height=0.62, color=SERIES[1], edgecolor=SURFACE, linewidth=1.2,
                label="Wrong group")
        _legend_above(ax, ncols=2)
    else:
        ax.barh(ys, total, height=0.62, color=SERIES[0], edgecolor=SURFACE, linewidth=1.2)
    for y, value in zip(ys, total):
        ax.annotate(f"{value:.1f}", (value, y), xytext=(4, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys, [f"{g} ({groups[g]['num_classes']})" for g in names])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, max(max(total) * 1.1, 1.0))
    ax.set_xlabel("Top-1 error (%). In brackets: number of classes in the group.")
    _value_axis(ax, "x")
    return fig


# --------------------------------------------------------------------------- GPU speed

def plot_gpu_speed(report: dict, note: str | None = None) -> Figure:
    """Model-only throughput of each measured setting."""
    rows = report["results"]
    labels = [r["label"] for r in rows]
    values = [r["images_per_second"] for r in rows]
    subtitle = "Model only: synthetic batches, no data loading. " + ", ".join(
        part for part in (f"PyTorch {report['torch']}" if report.get("torch") else "", report.get("date", "")) if part
    ) + "."
    if report.get("gpu_busy_at_start") and not note:
        note = "The GPU was busy during this run, so this is not a valid speed measurement."
    fig = _figure(0.6 + 0.3 * len(rows), f"Throughput on {report.get('gpu', 'the GPU')}", subtitle, note)
    ax = fig.subplots()
    ys = list(range(len(rows)))
    ax.barh(ys, values, height=0.58, color=SERIES[0], edgecolor=SURFACE, linewidth=1.2)
    for y, value in zip(ys, values):
        ax.annotate(_thousands(value), (value, y), xytext=(4, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, max(values) * 1.1)
    ax.set_xlabel("Images per second")
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
    _value_axis(ax, "x")
    return fig


# --------------------------------------------------------------------------- command line

PLOTS: dict[str, Callable[..., Figure]] = {
    "class-balance": plot_class_balance,
    "loader": plot_loader_throughput,
    "seeds": plot_seeds,
    "groups": plot_groups,
    "gpu": plot_gpu_speed,
}


def save_plot(kind: str, source: str | Path, out: str | Path, dpi: int = 200, **options) -> Path:
    """Read ``source``, draw the plot of the given kind and write it to ``out``."""
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        fig = PLOTS[kind](data, **options)
        fig.savefig(out, dpi=dpi)
    return out


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(prog="python -m ssl_imagenet.plot_results",
                                     description="Plot a result file written by one of the other commands.")
    commands = parser.add_subparsers(dest="kind", required=True)
    helps = {
        "class-balance": "class balance of the labelled subsets, from split_report --out",
        "loader": "loader throughput by worker count, from bench_loader --out",
        "seeds": "mean and interval over seeds, from aggregate_seeds --out",
        "groups": "error of each group of related classes, from evaluate --out",
        "gpu": "model-only GPU throughput, from tools/gpu_speed.py --out",
    }
    for kind, text in helps.items():
        sub = commands.add_parser(kind, help=text, description=text)
        sub.add_argument("source", help="the JSON result file")
        sub.add_argument("--out", required=True, help="image to write; .png, .pdf or .svg")
        sub.add_argument("--note", help="a line shown under the title")
        sub.add_argument("--dpi", type=int, default=200)
        if kind == "seeds":
            sub.add_argument("--metric", choices=["top1", "top5"], default="top1")
            sub.add_argument("--split", default="val")
            sub.add_argument("--methods", nargs="+", help="only these methods")
    args = parser.parse_args(argv)
    options = {"note": args.note}
    if args.kind == "seeds":
        options.update(metric=args.metric, split=args.split, methods=args.methods)
    out = save_plot(args.kind, args.source, args.out, dpi=args.dpi, **options)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
