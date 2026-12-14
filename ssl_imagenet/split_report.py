"""Class balance of every split, and a consistency check of the splits directory.

    python -m ssl_imagenet.split_report --splits splits --verify --out results/class_balance.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from .splits import SplitStore, class_balance, labelled_name, verify_splits


def report_splits(splits_dir: str | os.PathLike) -> dict:
    """Class balance of the train set, the dev split and every labelled subset.

    The size of each unlabelled set is included as ``num_unlabelled``.
    """
    store = SplitStore(splits_dir)
    size = store.num_classes
    train_labels = store.train()[1]
    dev_labels = store.dev()[1]
    report: dict = {
        "num_classes": size,
        "splits": {
            "train.txt": class_balance(train_labels, size),
            "dev.txt": class_balance(dev_labels, size),
        },
    }
    if store.has_val:
        report["splits"]["val.txt"] = class_balance(store.val()[1], size)
    for seed in store.seeds:
        for pct in store.label_pcts:
            labels = store.labelled(seed, pct)[1]
            entry = class_balance(labels, size)
            entry["seed"] = seed
            entry["label_pct"] = pct
            entry["share_of_train"] = len(labels) / len(train_labels)
            entry["num_unlabelled"] = len(train_labels) - len(dev_labels) - len(labels)
            report["splits"][labelled_name(seed, pct)] = entry
    return report


def format_report(report: dict) -> str:
    """The report as a Markdown table."""
    header = "| Split | Images | Per class min | median | max | std | Empty classes | Unlabelled |"
    lines = [header, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, entry in report["splits"].items():
        unlabelled = f"{entry['num_unlabelled']:,}" if "num_unlabelled" in entry else ""
        lines.append(
            f"| {name} | {entry['num_images']:,} | {entry['min_per_class']} | {entry['median_per_class']:g} "
            f"| {entry['max_per_class']} | {entry['std_per_class']:.2f} | {entry['empty_classes']} | {unlabelled} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.split_report",
        description="Report the class balance of each split.",
    )
    parser.add_argument("--splits", default="splits", help="splits directory")
    parser.add_argument("--verify", action="store_true", help="also check hashes, nesting and separation")
    parser.add_argument("--out", help="write the report as JSON to this file")
    args = parser.parse_args(argv)

    if args.verify:
        problems = verify_splits(args.splits)
        if problems:
            raise SystemExit("verification failed:\n  " + "\n  ".join(problems))
        print("verification passed")

    report = report_splits(args.splits)
    print(format_report(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"wrote {out}")
    return report


if __name__ == "__main__":
    main()
