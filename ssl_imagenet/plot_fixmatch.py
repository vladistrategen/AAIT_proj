"""Plots and a table of FixMatch runs, read from their run folders.

    python -m ssl_imagenet.plot_fixmatch training runs/fixmatch_1pct_seed0 runs/fixmatch_t07_1pct_seed0 --out plots/training.png
    python -m ssl_imagenet.plot_fixmatch per-class runs/fixmatch_1pct_seed0 runs/fixmatch_da_1pct_seed0 --out plots/per_class.png
    python -m ssl_imagenet.plot_fixmatch budget runs/fixmatch_1pct_u* --results results/*_val.json --out plots/budget.png
    python -m ssl_imagenet.plot_fixmatch failures runs/fixmatch_1pct_seed0 --train-root D:/imagenet/train --splits splits --out plots/failures.png
    python -m ssl_imagenet.plot_fixmatch report runs/* --out results/fixmatch_runs.md

=============  ==============================================================
Plot           Shows
=============  ==============================================================
``training``   Share of unlabelled images above the threshold, accuracy of
               those pseudo-labels, and dev top-1, against the step. One line
               per run: compare a delta-step with the run before it.
``per-class``  How the pseudo-labels spread over the classes (sorted), and
               their per-class accuracy. Shows the concentration on easy
               classes that distribution alignment targets.
``budget``     Top-1 against the share of the unlabelled set used, one line
               per method and label fraction, mean over seeds.
``failures``   The most confident wrong pseudo-labels, with their images.
``report``     A Markdown table with one row per run.
=============  ==============================================================

The run name in a legend is the run's ``--method``, with the seed, label
fraction or unlabelled share added only when runs differ in them. ``--labels``
overrides the names. ``--note`` adds a bold line under the title, e.g.
"Dry run on generated data, not ImageNet."
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .plot_results import (
    INK,
    INK_SECONDARY,
    MARKERS,
    SERIES,
    STYLE,
    _figure,
    _legend_above,
    _method_slots,
    _pct,
    _thousands,
    _value_axis,
)
from .stats import mean_ci


# --------------------------------------------------------------------------- reading runs

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class Run:
    """What a training run left in its folder."""

    folder: Path
    meta: dict
    train_log: list[dict]
    eval_log: list[dict]
    per_class: list[dict]
    failures: list[dict]
    summary: dict = field(default_factory=dict)
    label: str = ""

    @property
    def method(self) -> str:
        return self.meta.get("method", "fixmatch")


def load_run(folder: str | Path) -> Run:
    folder = Path(folder)
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    meta = summary.get("meta")
    if meta is None:
        config_path = folder / "config.json"
        if not config_path.exists():
            raise SystemExit(f"{folder} is not a run folder: no summary.json or config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        data, fm = config["data"], config["fixmatch"]
        meta = {"method": fm["method"], "seed": data["seed"], "label_pct": float(data["label_pct"]),
                "unlabelled_pct": float(data["unlabelled_pct"]), "threshold": fm["threshold"],
                "dist_align": fm["dist_align"], "warmup_steps": fm["warmup_steps"]}
    return Run(
        folder=folder,
        meta=meta,
        train_log=_read_jsonl(folder / "train_log.jsonl"),
        eval_log=_read_jsonl(folder / "eval_log.jsonl"),
        per_class=_read_jsonl(folder / "pseudo_per_class.jsonl"),
        failures=_read_jsonl(folder / "failures.jsonl"),
        summary=summary,
    )


def name_runs(runs: Sequence[Run], labels: Sequence[str] | None = None) -> list[Run]:
    """Give each run a legend name: the method, plus what differs between the runs."""
    if labels:
        if len(labels) != len(runs):
            raise SystemExit(f"--labels needs {len(runs)} names, one per run")
        for run, label in zip(runs, labels):
            run.label = label
        return list(runs)
    parts = [("label_pct", lambda v: f"{_pct(v)} labels"), ("unlabelled_pct", lambda v: f"{_pct(v)} unlabelled"),
             ("seed", lambda v: f"seed {v}")]
    for run in runs:
        bits = [run.method]
        for key, fmt in parts:
            if len({r.meta.get(key) for r in runs}) > 1:
                bits.append(fmt(run.meta.get(key)))
        run.label = ", ".join(bits)
    if len({r.label for r in runs}) < len(runs):
        for run in runs:
            run.label = f"{run.label} ({run.folder.name})"
    return list(runs)


def _colours(runs: Sequence[Run]) -> dict[str, str]:
    """Runs of one method share its colour when that is the only difference; otherwise one colour per name."""
    labels = list(dict.fromkeys(r.label for r in runs))
    methods = {r.method for r in runs}
    if len(methods) == len(labels):
        slots = _method_slots(sorted(methods))
        return {r.label: SERIES[slots[r.method]] for r in runs}
    if len(labels) > len(SERIES):
        raise SystemExit(f"too many runs for one plot ({len(labels)}); at most {len(SERIES)}")
    return {label: SERIES[i] for i, label in enumerate(labels)}


def _is_nan(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _series(log: list[dict], key: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for row in log:
        value = row.get(key)
        if not _is_nan(value):
            xs.append(row["step"])
            ys.append(value)
    return xs, ys


def _warmup_end(run: Run) -> int:
    """Last step with the unlabelled loss switched off, or 0."""
    off = [row["step"] for row in run.train_log if row.get("lambda_u") == 0.0]
    return max(off) if off else int(run.meta.get("warmup_steps") or 0)


# --------------------------------------------------------------------------- training curves

def plot_training(runs: Sequence[Run], note: str | None = None) -> Figure:
    """Pseudo-label share and accuracy, and dev top-1, against the step."""
    colours = _colours(runs)
    thresholds = sorted({r.meta.get("threshold") for r in runs if r.meta.get("threshold") is not None})
    subtitle = "Unlabelled images per logging interval; dev top-1 of the EMA weights"
    if thresholds:
        subtitle += f"; threshold {', '.join(f'{t:g}' for t in thresholds)}"
    fig = _figure(6.2, "Pseudo-labels during training", subtitle, note)
    axes = fig.subplots(3, 1, sharex=True)
    panels = [
        ("pl_share_above_threshold", "Share above threshold", runs, "train_log"),
        ("pl_pseudo_label_accuracy", "Pseudo-label accuracy\n(above threshold)", runs, "train_log"),
        ("dev_top1", "Dev top-1", runs, "eval_log"),
    ]
    for ax, (key, ylabel, _, source) in zip(axes, panels):
        for i, run in enumerate(runs):
            xs, ys = _series(getattr(run, source), key)
            marker = MARKERS[i % len(MARKERS)] if source == "eval_log" else None
            ax.plot(xs, ys, color=colours[run.label], linewidth=1.6, marker=marker, markersize=3.5, label=run.label)
            warmup = _warmup_end(run)
            if warmup:
                ax.axvline(warmup, color=colours[run.label], linewidth=0.8, linestyle=":")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        _value_axis(ax, "y")
    if any(_warmup_end(r) for r in runs):
        axes[0].text(1.0, 1.0, "dotted: end of labelled-only warm-up", transform=axes[0].transAxes,
                     ha="right", va="bottom", fontsize=8, color=INK_SECONDARY)
    axes[-1].set_xlabel("Training step")
    axes[-1].xaxis.set_major_formatter(FuncFormatter(_thousands))
    _legend_above(axes[0], ncol=min(3, len(runs)))
    return fig


# --------------------------------------------------------------------------- per-class spread

def _per_class_row(run: Run, step: int | None) -> dict:
    if not run.per_class:
        raise SystemExit(f"{run.folder} has no pseudo_per_class.jsonl")
    if step is None:
        return run.per_class[-1]
    rows = [r for r in run.per_class if r["step"] <= step]
    if not rows:
        raise SystemExit(f"{run.folder} has no per-class record at or before step {step}")
    return rows[-1]


def plot_per_class(runs: Sequence[Run], step: int | None = None, note: str | None = None) -> Figure:
    """Classes sorted by their share of the pseudo-labels, and per-class pseudo-label accuracy."""
    colours = _colours(runs)
    rows = [_per_class_row(r, step) for r in runs]
    steps = sorted({row["step"] for row in rows})
    num_classes = len(rows[0]["selected"])
    subtitle = (f"Pseudo-labels above the threshold in the eval interval ending at step "
                f"{', '.join(_thousands(s) for s in steps)}; classes sorted for each run")
    fig = _figure(4.6, "How pseudo-labels spread over the classes", subtitle, note)
    ax_share, ax_acc = fig.subplots(1, 2)
    for run, row in zip(runs, rows):
        selected = row["selected"]
        correct = row["correct"]
        total = sum(selected)
        colour = colours[run.label]
        empty = sum(1 for s in selected if s == 0)
        label = f"{run.label} ({empty} {'class' if empty == 1 else 'classes'} without any)"
        if total:
            shares = sorted((s / total for s in selected), reverse=True)
            ranks = [100 * (i + 0.5) / num_classes for i in range(num_classes)]
            ax_share.plot(ranks, shares, color=colour, linewidth=1.6, label=label)
        acc = sorted((c / s for c, s in zip(correct, selected) if s > 0), reverse=True)
        if acc:
            ax_acc.plot([100 * (i + 0.5) / len(acc) for i in range(len(acc))], acc, color=colour, linewidth=1.6)
    ax_share.axhline(1 / num_classes, color=INK, linewidth=0.9, linestyle="--")
    ax_share.annotate("uniform", (100, 1 / num_classes), xytext=(-2, 3), textcoords="offset points",
                      ha="right", va="bottom", fontsize=8, color=INK)
    ax_share.set_yscale("log")
    ax_share.set_xlabel("Classes, from most to least pseudo-labelled (%)")
    ax_share.set_ylabel("Share of the pseudo-labels")
    ax_share.yaxis.set_major_formatter(PercentFormatter(1.0))
    _value_axis(ax_share, "y")
    ax_acc.set_xlabel("Classes with pseudo-labels, best to worst (%)")
    ax_acc.set_ylabel("Pseudo-label accuracy of the class")
    ax_acc.set_ylim(0, 1.02)
    ax_acc.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _value_axis(ax_acc, "y")
    for ax in (ax_share, ax_acc):
        ax.set_xlim(0, 100)
    handles, labels = ax_share.get_legend_handles_labels()
    ax_acc.legend(handles, labels, loc="lower left", frameon=False, labelcolor=INK_SECONDARY)
    return fig


# --------------------------------------------------------------------------- budget ablation

def _eval_results(paths: Sequence[str | Path]) -> dict[Path, dict]:
    """Evaluate results, keyed by the run folder of their checkpoint."""
    found = {}
    for path in paths:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        if "checkpoint" in result:
            found[Path(result["checkpoint"]).resolve().parent] = result
    return found


def budget_points(runs: Sequence[Run], results: Sequence[str | Path] = (), metric: str = "top1") -> tuple[list[dict], str]:
    """One point per run: its top-1 from an evaluate result when given, else its best dev top-1."""
    by_folder = _eval_results(results)
    points, splits = [], set()
    for run in runs:
        result = by_folder.get(run.folder.resolve())
        if result is not None:
            value, split = result[metric], result.get("split", "val")
        else:
            value = run.summary.get("best_dev_top1") if metric == "top1" else None
            split = "dev (best during training)"
            if value is None:
                evals = [r.get(f"dev_{metric}") for r in run.eval_log if not _is_nan(r.get(f"dev_{metric}"))]
                value = max(evals) if evals else None
        if value is None:
            continue
        splits.add(split)
        points.append({"method": run.method, "label_pct": float(run.meta.get("label_pct", 0)),
                       "unlabelled_pct": float(run.meta.get("unlabelled_pct", 100)),
                       "seed": run.meta.get("seed"), "value": float(value)})
    return points, " and ".join(sorted(splits)) or "none"


def plot_budget(points: Sequence[dict], split: str, metric: str = "top1", note: str | None = None) -> Figure:
    """Top-1 against the unlabelled share: one line per method and label fraction, seeds as dots."""
    if not points:
        raise SystemExit("no run has a result to plot")
    groups: dict[tuple[str, float], dict[float, list[float]]] = {}
    for p in points:
        groups.setdefault((p["method"], p["label_pct"]), {}).setdefault(p["unlabelled_pct"], []).append(p["value"])
    methods = sorted({m for m, _ in groups})
    slots = _method_slots(methods)
    label_pcts = sorted({pct for _, pct in groups})
    seeds = max(len(v) for g in groups.values() for v in g.values())
    subtitle = f"{metric.replace('top', 'Top-')} on {split}; line: mean over seeds"
    if seeds > 1:
        subtitle += ", band: 95% t-interval, dots: single seeds"
    fig = _figure(3.6, "Budget ablation: how much unlabelled data is needed", subtitle, note)
    ax = fig.subplots()
    for (method, label_pct), by_budget in sorted(groups.items()):
        colour = SERIES[slots[method]] if len(label_pcts) == 1 else SERIES[(slots[method] + label_pcts.index(label_pct) * 2) % len(SERIES)]
        marker = MARKERS[label_pcts.index(label_pct) % len(MARKERS)]
        xs = sorted(by_budget)
        means = [statistics.fmean(by_budget[x]) for x in xs]
        label = method if len(label_pcts) == 1 else f"{method}, {_pct(label_pct)} labels"
        ax.plot(xs, means, color=colour, linewidth=1.8, marker=marker, markersize=5, label=label)
        lows, highs = [], []
        for x in xs:
            values = by_budget[x]
            if len(values) > 1:
                interval = mean_ci(values)
                lows.append(interval["lo"])
                highs.append(interval["hi"])
            else:
                lows.append(values[0])
                highs.append(values[0])
            ax.scatter([x] * len(values), values, color=colour, s=10, alpha=0.6, linewidths=0)
        if seeds > 1:
            ax.fill_between(xs, [max(0.0, v) for v in lows], [min(1.0, v) for v in highs],
                            color=colour, alpha=0.12, linewidth=0)
    budgets = sorted({p["unlabelled_pct"] for p in points})
    ax.set_xscale("log")
    ax.set_xticks(budgets, [_pct(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("Share of the unlabelled set used")
    ax.set_ylabel(metric.replace("top", "Top-"))
    low, high = ax.get_ylim()
    ax.set_ylim(max(0.0, low), min(1.0, high))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _value_axis(ax, "y")
    _legend_above(ax, ncol=min(3, len(groups)))
    return fig


# --------------------------------------------------------------------------- failure examples

def plot_failures(run: Run, train_root: str | Path, classes: Sequence[str], count: int = 12,
                  step: int | None = None, image_size: int = 160, note: str | None = None) -> Figure:
    """A grid of the most confident wrong pseudo-labels of one eval interval."""
    from PIL import Image, ImageOps

    if not run.failures:
        raise SystemExit(f"{run.folder} has no failures.jsonl entries")
    steps = sorted({f["step"] for f in run.failures})
    chosen = step if step is not None else steps[-1]
    rows = sorted((f for f in run.failures if f["step"] == chosen), key=lambda f: -f["confidence"])[:count]
    if not rows:
        raise SystemExit(f"no failure examples at step {chosen}; steps with examples: {steps}")
    cols = min(6, len(rows))
    nrows = math.ceil(len(rows) / cols)
    subtitle = (f"{run.label or run.method}: wrong pseudo-labels above the threshold, most confident first, "
                f"eval interval ending at step {_thousands(chosen)}")
    fig = _figure(1.55 * nrows, "Confident but wrong pseudo-labels", subtitle, note)
    axes = fig.subplots(nrows, cols, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        path = Path(train_root) / row["path"]
        try:
            with Image.open(path) as img:
                ax.imshow(ImageOps.fit(img.convert("RGB"), (image_size, image_size)))
        except OSError:
            ax.text(0.5, 0.5, "image not found", ha="center", va="center", fontsize=7, color=INK_SECONDARY,
                    transform=ax.transAxes)
        said = classes[row["pseudo_label"]] if row["pseudo_label"] < len(classes) else row["pseudo_label"]
        true = classes[row["hidden_label"]] if row["hidden_label"] < len(classes) else row["hidden_label"]
        ax.set_title(f"said {said}\ntrue {true}\n{row['confidence']:.0%}", fontsize=7, color=INK, pad=2)
    return fig


# --------------------------------------------------------------------------- table

def _fmt(value, kind: str = "pct") -> str:
    if _is_nan(value):
        return "–"
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "int":
        return _thousands(value)
    return f"{value:g}"


def report_table(runs: Sequence[Run], results: Sequence[str | Path] = ()) -> str:
    """A Markdown table with one row per run."""
    by_folder = _eval_results(results)
    has_results = bool(by_folder)
    head = ["Run", "Method", "Labels", "Unlabelled", "Seed", "Threshold", "DA", "Warm-up", "Steps",
            "Best dev top-1", "Last dev top-1", "Above thr.", "PL accuracy", "Classes w/o PL", "Hours"]
    if has_results:
        head += ["Eval split", "Top-1", "Top-5"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run in runs:
        last = run.eval_log[-1] if run.eval_log else {}
        m = run.meta
        cells = [
            run.folder.name, run.method, _pct(m.get("label_pct", 0)), _pct(m.get("unlabelled_pct", 100)),
            str(m.get("seed", "–")), _fmt(m.get("threshold"), "num"), "yes" if m.get("dist_align") else "no",
            _fmt(m.get("warmup_steps", 0), "int"), _fmt(run.summary.get("steps_done", last.get("step")), "int"),
            _fmt(run.summary.get("best_dev_top1")), _fmt(last.get("dev_top1")),
            _fmt(last.get("pl_share_above_threshold")), _fmt(last.get("pl_pseudo_label_accuracy")),
            _fmt(last.get("pl_classes_without_pseudo_labels"), "int"),
            f"{run.summary['elapsed_s'] / 3600:.2f}" if "elapsed_s" in run.summary else "–",
        ]
        if has_results:
            result = by_folder.get(run.folder.resolve(), {})
            cells += [result.get("split", "–"), _fmt(result.get("top1")), _fmt(result.get("top5"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Above thr., PL accuracy and classes without pseudo-labels are over the last eval interval. "
                 "Dev is the model-selection split, not the official validation set.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- command line

def _save(fig: Figure, out: str | Path, dpi: int) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    return out


def main(argv: Sequence[str] | None = None) -> Path | str:
    parser = argparse.ArgumentParser(prog="python -m ssl_imagenet.plot_fixmatch",
                                     description="Plots and a table of FixMatch run folders.")
    commands = parser.add_subparsers(dest="kind", required=True)
    helps = {
        "training": "share above threshold, pseudo-label accuracy and dev top-1 against the step",
        "per-class": "spread of the pseudo-labels over the classes, and their per-class accuracy",
        "budget": "top-1 against the share of the unlabelled set used",
        "failures": "images of the most confident wrong pseudo-labels of one run",
        "report": "Markdown table, one row per run",
    }
    for kind, text in helps.items():
        sub = commands.add_parser(kind, help=text, description=text)
        sub.add_argument("runs", nargs="+", help="run folders written by train_fixmatch")
        sub.add_argument("--out", required=kind != "report",
                         help="file to write: .png, .pdf or .svg (report: .md, default: print)")
        sub.add_argument("--labels", nargs="+", help="legend names, one per run")
        if kind != "report":
            sub.add_argument("--note", help="a bold line shown under the title")
            sub.add_argument("--dpi", type=int, default=200)
        if kind in ("budget", "report"):
            sub.add_argument("--results", nargs="*", default=[], help="evaluate --out files of these runs")
        if kind == "budget":
            sub.add_argument("--metric", choices=["top1", "top5"], default="top1")
        if kind in ("per-class", "failures"):
            sub.add_argument("--step", type=int, help="eval interval to show (default: the last)")
        if kind == "failures":
            sub.add_argument("--train-root", required=True)
            sub.add_argument("--splits", required=True, help="splits folder, for classes.txt")
            sub.add_argument("--count", type=int, default=12)
    args = parser.parse_args(argv)
    runs = name_runs([load_run(f) for f in args.runs], args.labels)

    if args.kind == "report":
        table = report_table(runs, args.results)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(table, encoding="utf-8")
            print(f"wrote {args.out}")
            return args.out
        print(table)
        return table

    with matplotlib.rc_context(STYLE):
        if args.kind == "training":
            fig = plot_training(runs, note=args.note)
        elif args.kind == "per-class":
            fig = plot_per_class(runs, step=args.step, note=args.note)
        elif args.kind == "budget":
            points, split = budget_points(runs, args.results, args.metric)
            fig = plot_budget(points, split, args.metric, note=args.note)
        else:
            if len(runs) != 1:
                raise SystemExit("failures takes one run folder")
            classes = (Path(args.splits) / "classes.txt").read_text(encoding="utf-8").split()
            fig = plot_failures(runs[0], args.train_root, classes, args.count, args.step, note=args.note)
        out = _save(fig, args.out, args.dpi)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
