"""Create the splits directory. Run once; commit the result.

    python -m ssl_imagenet.make_splits --train-root D:/imagenet/train \
        --val-root D:/imagenet/val --out splits

With the Kaggle download the validation images sit in one flat folder; pass
their labels with ``--val-labels LOC_val_solution.csv``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

from .split_report import format_report, report_splits
from .splits import MANIFEST_NAME, build_splits, scan_class_folders, scan_val, verify_splits, write_splits


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.make_splits",
        description="Draw the dev split and the nested labelled subsets, and store them as file lists.",
    )
    parser.add_argument("--train-root", required=True, help="ImageNet train folder with one sub-folder per class")
    parser.add_argument("--val-root", help="ImageNet validation folder (class folders, or flat with --val-labels)")
    parser.add_argument("--val-labels", help="labels of a flat validation folder: LOC_val_solution.csv or '<file> <wnid>' lines")
    parser.add_argument("--out", default="splits", help="output directory (default: splits)")
    parser.add_argument("--label-pcts", type=float, nargs="+", default=[0.1, 1, 10], help="labelled subset sizes in percent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the labelled subsets")
    parser.add_argument("--dev-per-class", type=int, default=10, help="labelled dev images held out of each class")
    parser.add_argument("--dev-seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite existing splits")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    started = time.perf_counter()

    # Check before the scan, which takes minutes on the real dataset.
    manifest_path = Path(args.out) / MANIFEST_NAME
    if manifest_path.exists() and not args.force:
        raise SystemExit(
            f"{manifest_path} already exists. The splits are the reference for every run; "
            "pass --force only if you really want to replace them."
        )

    print(f"scanning {args.train_root} ...")
    classes, samples = scan_class_folders(args.train_root)
    print(f"  {len(samples):,} images in {len(classes):,} classes")

    val = None
    if args.val_root:
        print(f"scanning {args.val_root} ...")
        val = scan_val(args.val_root, classes, args.val_labels)
        print(f"  {len(val):,} validation images")

    splits = build_splits(
        classes,
        samples,
        label_pcts=args.label_pcts,
        seeds=args.seeds,
        dev_per_class=args.dev_per_class,
        dev_seed=args.dev_seed,
        val=val,
    )
    manifest = write_splits(splits, args.out, force=args.force)
    print(f"wrote {manifest}")

    problems = verify_splits(args.out)
    if problems:
        raise SystemExit("the written splits failed verification:\n  " + "\n  ".join(problems))
    print("verification passed\n")
    print(format_report(report_splits(args.out)))
    print(f"\ndone in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
