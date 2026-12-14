"""GPU check: a few mixed-precision training steps fed by the real loaders, then evaluate() on CUDA.

    python rehearsal/gpu_check.py fake_imagenet fake_imagenet/splits runs

Needs a CUDA device. It runs a FixMatch-shaped step (labelled batch, weak and
strong unlabelled views, thresholded pseudo-labels) on the generated data.
"""
import itertools
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the project root, for ssl_imagenet

from ssl_imagenet.checkpoint import build_model, save_checkpoint
from ssl_imagenet.evaluate import evaluate
from ssl_imagenet.loaders import DataConfig, build_loaders
from ssl_imagenet.metrics import PseudoLabelMeter


def main(data_root: str, splits: str, out: str) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = DataConfig(train_root=f"{data_root}/train", val_root=f"{data_root}/val", splits_dir=splits, seed=0,
                     label_pct=20, image_size=160, batch_size=32, mu=3, eval_batch_size=64, workers=8,
                     labelled_workers=2)  # pin_memory stays on, as in a real run
    data = build_loaders(cfg)
    model = build_model("resnet50", data.num_classes).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda")
    meter = PseudoLabelMeter(data.num_classes, threshold=0.5)

    model.train()
    steps = 30
    started = time.perf_counter()
    for (x, y), (weak, strong, hidden, index) in itertools.islice(zip(data.labelled, data.unlabelled), steps):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        weak, strong = weak.to(device, non_blocking=True), strong.to(device, non_blocking=True)
        with torch.autocast("cuda"):
            logits = model(torch.cat([x, weak, strong]).contiguous(memory_format=torch.channels_last))
            logits_x, logits_w, logits_s = logits.split([len(x), len(weak), len(strong)])
            max_probs, pseudo = logits_w.detach().softmax(dim=1).max(dim=1)
            mask = (max_probs >= meter.threshold).float()
            loss = torch.nn.functional.cross_entropy(logits_x, y) + (
                torch.nn.functional.cross_entropy(logits_s, pseudo, reduction="none") * mask).mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        meter.update(max_probs, pseudo, hidden)  # hidden labels stay on the CPU; the meter moves them
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    images = steps * (cfg.batch_size + cfg.mu * cfg.batch_size)
    print(f"train: {steps} steps, loss {loss.item():.3f}, {images / seconds:.0f} images/s end to end "
          f"(includes worker start), peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    print("pseudo-labels:", {k: round(v, 3) if isinstance(v, float) else v for k, v in meter.summary().items()})

    dev = evaluate(model, data.dev, device, data.num_classes)
    val = evaluate(model, data.val, device, data.num_classes)
    val_no_amp = evaluate(model, data.val, device, data.num_classes, amp=False)
    print(f"evaluate on cuda: dev top-1 {dev.top1:.3f} (n={dev.n}) | val top-1 {val.top1:.3f} top-5 {val.top5:.3f} (n={val.n})")
    print(f"val top-1 without mixed precision: {val_no_amp.top1:.3f} | model back in training mode: {model.training}")
    save_checkpoint(f"{out}/gpu_check/last.pt", model, arch="resnet50", num_classes=data.num_classes, step=steps,
                    meta={"method": "fixmatch", "seed": 0, "label_pct": 20.0}, optimizer=optimizer, scaler=scaler)

    # Model-only throughput at 160 px, for comparison with the loader benchmark.
    x = torch.randn(128, 3, 160, 160, device=device).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, data.num_classes, (128,), device=device)
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            started = time.perf_counter()
        with torch.autocast("cuda"):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    print(f"ResNet-50 training step, 160 px, batch 128, mixed precision: {20 * 128 / (time.perf_counter() - started):.0f} images/s (model only)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
