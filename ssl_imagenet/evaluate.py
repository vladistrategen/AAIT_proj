"""The shared eval script.

As a library, during training::

    from ssl_imagenet.evaluate import evaluate
    result = evaluate(model, data.dev, device, data.num_classes)
    print(result.top1, result.top5)

From the command line, on a saved checkpoint::

    python -m ssl_imagenet.evaluate --checkpoint runs/fixmatch_1pct_seed0/last.pt \
        --splits splits --split val --val-root D:/imagenet/val \
        --out results/fixmatch_1pct_seed0_val.json

The JSON result holds top-1 and top-5 accuracy with confidence intervals, the
error rate of each group of related classes, the worst classes and the most
frequent confusions. ``--per-class-csv`` also writes the error rate of every
class. ``python -m ssl_imagenet.aggregate_seeds`` combines the results of
several seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Sequence

import torch

from .checkpoint import load_model
from .groups import load_groups
from .loaders import DataConfig, eval_loader
from .metrics import EvalAccumulator, EvalResult
from .splits import SplitStore


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    device: str | torch.device,
    num_classes: int,
    *,
    amp: bool = True,
    max_batches: int | None = None,
    confusion: bool = True,
) -> EvalResult:
    """Score a model on a loader of ``(images, labels)`` batches.

    The model is put in eval mode for the pass and returned to its previous
    mode afterwards, so this can be called in the middle of training.

    Args:
        amp: use mixed precision on a CUDA device.
        max_batches: stop early, for a quick check during training.
        confusion: also collect the confusion matrix (8 MB for 1,000 classes).
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()
    accumulator = EvalAccumulator(num_classes, confusion=confusion)
    use_amp = amp and device.type == "cuda"
    try:
        for batch_index, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            accumulator.update(logits, targets)
    finally:
        model.train(was_training)
    return accumulator.result()


def build_report(
    result: EvalResult,
    classes: Sequence[str],
    groups: Sequence[str] | None = None,
    *,
    worst: int = 20,
    confusions: int = 20,
) -> dict:
    """Turn an :class:`EvalResult` into the JSON structure of a result file."""
    report = result.summary()
    report["worst_classes"] = [
        {**entry, "class": classes[entry["index"]]} for entry in result.worst_classes(worst)
    ]
    report["top_confusions"] = [
        {**entry, "true_class": classes[entry["true"]], "predicted_class": classes[entry["predicted"]]}
        for entry in result.top_confusions(confusions)
    ]
    if groups is not None:
        report["groups"] = result.group_error_rates(groups)
    return report


def write_per_class_csv(
    path: str | os.PathLike,
    result: EvalResult,
    classes: Sequence[str],
    groups: Sequence[str] | None = None,
) -> None:
    """Write the error rate of every class: ``index,class,group,n,top1_error,top5_error``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    error1, error5 = result.per_class_error(1), result.per_class_error(5)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "class", "group", "n", "top1_error", "top5_error"])
        for index, wnid in enumerate(classes):
            writer.writerow(
                [
                    index,
                    wnid,
                    groups[index] if groups is not None else "",
                    int(result.per_class_total[index]),
                    f"{error1[index]:.6f}",
                    f"{error5[index]:.6f}",
                ]
            )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.evaluate",
        description="Evaluate a checkpoint on the dev split or the official validation set.",
    )
    parser.add_argument("--checkpoint", required=True, help="checkpoint file written by save_checkpoint")
    parser.add_argument("--splits", required=True, help="splits directory")
    parser.add_argument("--split", choices=["val", "dev"], default="val")
    parser.add_argument("--train-root", help="ImageNet train folder (needed for --split dev)")
    parser.add_argument("--val-root", help="ImageNet validation folder (needed for --split val)")
    parser.add_argument("--out", help="write the result as JSON to this file")
    parser.add_argument("--per-class-csv", help="also write the error rate of every class to this CSV")
    parser.add_argument("--groups", help="CSV 'wnid,group'; default: the packaged ImageNet-1K groups")
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-ema", action="store_true", help="use the raw weights even if EMA weights exist")
    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    parser.add_argument("--max-batches", type=int, help="evaluate only the first batches (quick check)")
    parser.add_argument("--method", help="override the method name stored in the checkpoint")
    parser.add_argument("--seed", type=int, help="override the seed stored in the checkpoint")
    parser.add_argument("--label-pct", type=float, help="override the label percentage stored in the checkpoint")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    args = _parse_args(argv)
    root = args.val_root if args.split == "val" else args.train_root
    if root is None:
        flag = "--val-root" if args.split == "val" else "--train-root"
        raise SystemExit(f"--split {args.split} needs {flag}")

    store = SplitStore(args.splits)
    model, info = load_model(args.checkpoint, args.device, prefer_ema=not args.no_ema)
    if info["num_classes"] != store.num_classes:
        raise SystemExit(
            f"the checkpoint has {info['num_classes']} classes but the splits have {store.num_classes}"
        )
    cfg = DataConfig(
        train_root=args.train_root or "",
        val_root=args.val_root,
        splits_dir=args.splits,
        image_size=args.image_size,
        eval_batch_size=args.batch_size,
        workers=args.workers,
        pin_memory=torch.device(args.device).type == "cuda",
    )
    loader = eval_loader(cfg, args.split, store)

    started = time.perf_counter()
    result = evaluate(
        model, loader, args.device, store.num_classes, amp=not args.no_amp, max_batches=args.max_batches
    )
    seconds = time.perf_counter() - started

    groups = load_groups(store.classes, args.groups)
    report = build_report(result, store.classes, groups)
    report.update(
        {
            "checkpoint": os.fspath(args.checkpoint),
            "split": args.split,
            "image_size": args.image_size,
            "arch": info["arch"],
            "step": info["step"],
            "weights": info["weights"],
            "method": args.method if args.method is not None else info.get("method"),
            "seed": args.seed if args.seed is not None else info.get("seed"),
            "label_pct": args.label_pct if args.label_pct is not None else info.get("label_pct"),
            "complete": args.max_batches is None,
            "eval_seconds": seconds,
            "images_per_second": result.n / seconds if seconds > 0 else None,
        }
    )

    lo, hi = report["top1_ci"]
    print(
        f"{args.split}: n={report['n']}  top-1 {100 * report['top1']:.2f}% "
        f"[{100 * lo:.2f}, {100 * hi:.2f}]  top-5 {100 * report['top5']:.2f}%  "
        f"({seconds:.1f} s)"
    )
    if "groups" in report:
        print("top-1 error by group:")
        for name, entry in sorted(report["groups"].items(), key=lambda item: -item[1]["top1_error"]):
            print(f"  {name:<24} {100 * entry['top1_error']:6.2f}%  ({entry['num_classes']} classes, n={entry['n']})")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"wrote {out}")
    if args.per_class_csv:
        write_per_class_csv(args.per_class_csv, result, store.classes, groups)
        print(f"wrote {args.per_class_csv}")
    return report


if __name__ == "__main__":
    main()
