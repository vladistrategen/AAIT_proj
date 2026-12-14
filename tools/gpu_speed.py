"""Model-only GPU throughput of ResNet-50, on synthetic batches.

    python tools/gpu_speed.py --out benchmarks/gpu_speed.json

No images are read, so the result is the speed limit of the model on this GPU.
Compare it with ``python -m ssl_imagenet.bench_loader``: the slower of the two
limits a training run.

Close games and other GPU programs first. The script prints a warning when the
GPU is already busy, because the numbers are then meaningless.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch
import torchvision

# (label, settings) of every measurement.
RUNS = [
    ("train 160px b128 amp", dict()),
    ("train 160px b256 amp", dict(batch=256)),
    ("train 224px b128 amp", dict(size=224)),
    ("train 160px b128 fp32", dict(amp=False)),
    ("train 160px b128 amp channels_last", dict(channels_last=True)),
    ("eval 160px b256 amp", dict(batch=256, train=False)),
]


def gpu_load() -> tuple[float, float] | None:
    """Current GPU utilisation in percent and used memory in MiB, from nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().splitlines()[0]
        utilisation, memory = (float(part) for part in out.split(","))
        return utilisation, memory
    except Exception:
        return None


def measure(arch="resnet50", amp=True, channels_last=False, batch=128, size=160, train=True, iters=30, warmup=20) -> dict:
    device = torch.device("cuda")
    model = torchvision.models.get_model(arch, weights=None, num_classes=1000).to(device)
    images = torch.randn(batch, 3, size, size, device=device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        images = images.contiguous(memory_format=torch.channels_last)
    targets = torch.randint(0, 1000, (batch,), device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    model.train(train)
    torch.cuda.reset_peak_memory_stats()
    started = 0.0
    for step in range(warmup + iters):
        if step == warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
        if train:
            with torch.autocast("cuda", enabled=amp):
                loss = torch.nn.functional.cross_entropy(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad(), torch.autocast("cuda", enabled=amp):
                model(images)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    result = {
        "arch": arch, "mode": "train" if train else "eval", "image_size": size, "batch_size": batch,
        "mixed_precision": amp, "channels_last": channels_last,
        "images_per_second": iters * batch / seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    del model, optimizer, images
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Model-only GPU throughput of ResNet-50.")
    parser.add_argument("--arch", default="resnet50")
    parser.add_argument("--iters", type=int, default=30, help="timed steps of each measurement")
    parser.add_argument("--warmup", type=int, default=20, help="untimed steps before them")
    parser.add_argument("--out", help="write the result as JSON to this file")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device is available")

    torch.backends.cudnn.benchmark = True
    load = gpu_load()
    busy = load is not None and load[0] > 10
    if busy:
        print(f"WARNING: the GPU is already at {load[0]:.0f}% load with {load[1]:.0f} MiB in use. "
              "Close other GPU programs; these numbers will be too low.")

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_busy_at_start": busy,
        "gpu_load_at_start": {"utilisation_pct": load[0], "memory_used_mib": load[1]} if load else None,
        "timed_steps": args.iters,
        "warmup_steps": args.warmup,
        "results": [],
    }
    for label, settings in RUNS:
        entry = {"label": label, **measure(arch=args.arch, iters=args.iters, warmup=args.warmup, **settings)}
        report["results"].append(entry)
        print(f"{label:<38} {entry['images_per_second']:8.0f} images/s | peak memory {entry['peak_memory_gb']:.1f} GB",
              flush=True)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
