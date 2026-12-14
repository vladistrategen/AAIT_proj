"""Combine the eval results of several seeds into means with confidence intervals.

    python -m ssl_imagenet.aggregate_seeds results/*_val.json
    python -m ssl_imagenet.aggregate_seeds results/*_val.json --compare fixmatch supervised

Each input is a JSON file written by ``python -m ssl_imagenet.evaluate``. Runs
are grouped by method, label percentage and split; the seeds of a group give a
Student-t confidence interval of the mean. ``--compare A B`` reports the paired
difference ``A - B`` over the seeds that both methods have, which is the test
to use when two results are close.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from .stats import mean_ci, paired_diff_ci

METRICS = ("top1", "top5")


def load_results(patterns: Iterable[str]) -> list[dict]:
    """Read result files. Shell-style patterns are expanded here, for Windows."""
    files: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        files.extend(matches if matches else [pattern])
    results = []
    for name in files:
        with open(name, "r", encoding="utf-8") as fh:
            entry = json.load(fh)
        entry["_file"] = name
        for key in ("method", "seed", "label_pct", "split", "top1", "top5"):
            if entry.get(key) is None:
                raise ValueError(
                    f"{name}: missing {key!r}. Store method, seed and label_pct in the checkpoint meta, "
                    "or pass --method / --seed / --label-pct to the eval script."
                )
        results.append(entry)
    return results


def aggregate(results: Sequence[dict], confidence: float = 0.95) -> list[dict]:
    """One row for each (method, label_pct, split), with intervals over seeds."""
    groups: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for entry in results:
        key = (entry["method"], float(entry["label_pct"]), entry["split"])
        if entry["seed"] in groups[key]:
            raise ValueError(
                f"two results for method={key[0]} label_pct={key[1]} split={key[2]} seed={entry['seed']}: "
                f"{groups[key][entry['seed']]['_file']} and {entry['_file']}"
            )
        groups[key][entry["seed"]] = entry
    rows = []
    for (method, label_pct, split), by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        row = {"method": method, "label_pct": label_pct, "split": split, "seeds": seeds}
        for metric in METRICS:
            row[metric] = mean_ci([by_seed[s][metric] for s in seeds], confidence)
            row[metric]["values"] = [by_seed[s][metric] for s in seeds]
        rows.append(row)
    return rows


def compare(results: Sequence[dict], method_a: str, method_b: str, confidence: float = 0.95) -> list[dict]:
    """Paired difference ``method_a - method_b`` for each label percentage and split."""
    index: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for entry in results:
        index[(entry["method"], float(entry["label_pct"]), entry["split"])][entry["seed"]] = entry
    rows = []
    settings = sorted({(pct, split) for (_, pct, split) in index})
    for label_pct, split in settings:
        a, b = index.get((method_a, label_pct, split), {}), index.get((method_b, label_pct, split), {})
        shared = sorted(set(a) & set(b))
        if not shared:
            continue
        row = {"a": method_a, "b": method_b, "label_pct": label_pct, "split": split, "seeds": shared}
        for metric in METRICS:
            row[metric] = paired_diff_ci([a[s][metric] for s in shared], [b[s][metric] for s in shared], confidence)
        rows.append(row)
    return rows


def _pm(ci: dict) -> str:
    # ASCII only: the output must survive a redirected Windows console.
    if ci["n"] == 1:
        return f"{100 * ci['mean']:.2f}"
    return f"{100 * ci['mean']:.2f} +/- {100 * ci['half_width']:.2f}"


def format_table(rows: Sequence[dict]) -> str:
    lines = [
        "| Method | Labels | Split | Seeds | Top-1 (%) | Top-5 (%) |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['label_pct']:g}% | {row['split']} | {len(row['seeds'])} "
            f"| {_pm(row['top1'])} | {_pm(row['top5'])} |"
        )
    return "\n".join(lines)


def format_comparison(rows: Sequence[dict]) -> str:
    if not rows:
        return "no label percentage has both methods on a shared seed"
    lines = [
        f"| {rows[0]['a']} minus {rows[0]['b']} | Split | Seeds | Top-1 difference (points) | Interval excludes 0 |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for row in rows:
        ci = row["top1"]
        if ci["n"] == 1:
            interval, verdict = f"{100 * ci['mean']:+.2f}", "one seed, no interval"
        else:
            interval = f"{100 * ci['mean']:+.2f} [{100 * ci['lo']:+.2f}, {100 * ci['hi']:+.2f}]"
            verdict = "yes" if ci["significant"] else "no"
        lines.append(f"| {row['label_pct']:g}% | {row['split']} | {len(row['seeds'])} | {interval} | {verdict} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.aggregate_seeds",
        description="Mean and confidence interval over the seeds of the labelled subset.",
    )
    parser.add_argument("results", nargs="+", help="result JSON files or patterns")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired difference A - B over shared seeds")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--out", help="write the tables as JSON to this file")
    args = parser.parse_args(argv)

    results = load_results(args.results)
    rows = aggregate(results, args.confidence)
    print(f"mean +/- half-width of the {100 * args.confidence:g}% confidence interval over seeds\n")
    print(format_table(rows))
    output = {"confidence": args.confidence, "runs": rows}
    if args.compare:
        comparison = compare(results, args.compare[0], args.compare[1], args.confidence)
        print()
        print(format_comparison(comparison))
        output["comparison"] = comparison
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(output, fh, indent=2)
            fh.write("\n")
        print(f"\nwrote {out}")
    return output


if __name__ == "__main__":
    main()
