"""Measure the throughput of the data loaders in images per second.

    python -m ssl_imagenet.bench_loader --train-root D:/imagenet/train --splits splits \
        --workers 8 16 24 --out results/loader_throughput.json

Three loaders are timed for every worker count: the labelled loader (one weak
view), the unlabelled loader (a weak and a strong view of each image) and the
dev loader (eval transform). The number is images decoded per second, without
a model, so it is the upper limit that the data pipeline puts on training.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .loaders import DataConfig, eval_loader, labelled_loader, unlabelled_loader
from .splits import SplitStore


def time_loader(loader, batches: int, warmup: int = 5) -> dict:
    """Images per second of a loader, measured after ``warmup`` batches.

    The warm-up covers the start of the worker processes and the first reads.
    """
    iterator = iter(loader)
    images = 0
    measured = 0
    for _ in range(warmup):
        if next(iterator, None) is None:
            break
    started = time.perf_counter()
    for _ in range(batches):
        batch = next(iterator, None)
        if batch is None:  # a finite loader ran out
            break
        images += len(batch[0])
        measured += 1
    seconds = time.perf_counter() - started
    del iterator
    return {
        "batches": measured,
        "images": images,
        "seconds": seconds,
        "images_per_second": images / seconds if seconds > 0 and images else float("nan"),
    }


def run_benchmark(cfg: DataConfig, worker_counts: Sequence[int], batches: int, warmup: int) -> dict:
    store = SplitStore(cfg.splits_dir)
    results = []
    for workers in worker_counts:
        run_cfg = replace(cfg, workers=workers)
        row = {"workers": workers}
        # Batches come from the workers in turn, so after `workers` batches
        # every worker process has started and delivered once.
        warm = max(warmup, workers)
        dev = eval_loader(run_cfg, "dev", store)
        timings = {
            "labelled": lambda: time_loader(labelled_loader(run_cfg, store), batches, warm),
            "unlabelled": lambda: time_loader(unlabelled_loader(run_cfg, store), batches, warm),
            # The dev split is finite: keep at least half of it for the measurement.
            "dev": lambda: time_loader(dev, batches, min(warm, len(dev) // 2)),
        }
        for name, measure in timings.items():
            row[name] = measure()
            print(f"workers={workers:<3} {name:<10} {row[name]['images_per_second']:>10.1f} images/s", flush=True)
        results.append(row)
    return {
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "mu": cfg.mu,
        "eval_batch_size": cfg.eval_batch_size,
        "draft": cfg.draft,
        "label_pct": cfg.label_pct,
        "seed": cfg.seed,
        "results": results,
    }


def format_benchmark(report: dict) -> str:
    lines = [
        "| Workers | Labelled (images/s) | Unlabelled, 2 views (images/s) | Dev (images/s) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['workers']} | {row['labelled']['images_per_second']:.0f} "
            f"| {row['unlabelled']['images_per_second']:.0f} | {row['dev']['images_per_second']:.0f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.bench_loader",
        description="Measure data-loader throughput in images per second.",
    )
    parser.add_argument("--train-root", required=True)
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-pct", type=float, default=1.0)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mu", type=int, default=5)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, nargs="+", default=[8])
    parser.add_argument("--batches", type=int, default=50, help="batches timed for each loader")
    parser.add_argument("--warmup", type=int, default=5, help="batches skipped before timing")
    parser.add_argument("--draft", action="store_true", help="decode JPEGs at reduced resolution")
    parser.add_argument("--out", help="write the result as JSON to this file")
    args = parser.parse_args(argv)

    cfg = DataConfig(
        train_root=args.train_root,
        splits_dir=args.splits,
        seed=args.seed,
        label_pct=args.label_pct,
        image_size=args.image_size,
        batch_size=args.batch_size,
        mu=args.mu,
        eval_batch_size=args.eval_batch_size,
        draft=args.draft,
        pin_memory=False,
    )
    report = run_benchmark(cfg, args.workers, args.batches, args.warmup)
    print()
    print(format_benchmark(report))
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
