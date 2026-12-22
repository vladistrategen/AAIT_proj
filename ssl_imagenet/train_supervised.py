"""Supervised-only training: the baseline and the upper bound.

    # baseline: the labelled images FixMatch gets, and nothing else
    python -m ssl_imagenet.train_supervised --train-root D:/imagenet/train --splits splits \
        --seed 0 --label-pct 1 --match-fixmatch-steps 100000 --out runs/supervised_1pct_seed0

    # upper bound: every training image with its label
    python -m ssl_imagenet.train_supervised --train-root D:/imagenet/train --splits splits \
        --seed 0 --label-pct 100 --match-fixmatch-steps 100000 --out runs/supervised_100pct_seed0

The network, optimiser, learning-rate schedule, EMA and dev evaluation are the
ones of ``train_fixmatch``, so the unlabelled images are the only thing the
comparison changes. Two settings keep it fair:

* **Augmentation.** The labelled images get the strong augmentation by default
  (RandAugment + Cutout), because FixMatch also trains on strong views.
  ``--weak-aug`` turns it off.
* **Compute.** ``--match-fixmatch-steps N`` picks the number of steps that costs
  as much GPU time as ``N`` FixMatch steps (see ``matched_steps``). ``--steps``
  sets it directly, and ``--max-hours`` caps the wall time.

The ``--out`` folder holds ``last.pt`` and ``best_dev.pt`` in the shared
checkpoint format, ``train_log.jsonl``, ``eval_log.jsonl``, ``config.json`` and
``summary.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import build_model, clean_state_dict, load_checkpoint, save_checkpoint
from .evaluate import evaluate
from .fixmatch import ModelEMA, cosine_schedule, parameter_groups
from .loaders import DataConfig, build_loaders
from .train_fixmatch import _append_jsonl, resolve_device

# Cost of a forward pass without gradients, as a share of a training pass on the
# same image. The GPU benchmark gives 2,000 / 6,000 images/s at 160 px.
FORWARD_COST = 1 / 3


def matched_steps(fixmatch_steps: int, fixmatch_batch: int, mu: int, batch_size: int,
                  forward_cost: float = FORWARD_COST) -> int:
    """Supervised steps that cost as much as ``fixmatch_steps`` FixMatch steps.

    A FixMatch step trains on ``(1 + mu) * fixmatch_batch`` images and predicts
    ``mu * fixmatch_batch`` weak views without gradients.
    """
    per_step = fixmatch_batch * (1 + mu + mu * forward_cost)
    return max(1, round(fixmatch_steps * per_step / batch_size))


@dataclass
class SupervisedConfig:
    """Everything about a run that is not the data."""

    out_dir: str
    steps: int = 100_000
    arch: str = "resnet50"
    method: str = "supervised"
    lr: float = 0.1
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 3e-4
    lr_warmup_steps: int = 0
    ema_decay: float = 0.999
    amp: bool = True
    device: str = "auto"
    log_every: int = 50
    eval_every: int = 2000
    eval_max_batches: int | None = None
    max_hours: float | None = None
    resume: str | None = None


def train(data_cfg: DataConfig, cfg: SupervisedConfig) -> dict:
    """Train on the labelled images only; return what is written to ``summary.json``."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"

    payload = load_checkpoint(cfg.resume) if cfg.resume else None
    step = int(payload["step"]) if payload else 0
    if payload is None and (out / "last.pt").exists():
        raise FileExistsError(f"{out} already holds a run; pass --resume {out / 'last.pt'} or another --out")
    if step:
        # Reseed the sampler, otherwise the resumed run would see the first batches again.
        base = data_cfg.seed if data_cfg.sampler_seed is None else data_cfg.sampler_seed
        data_cfg = dataclasses.replace(data_cfg, sampler_seed=base + 7919 * step)

    torch.manual_seed(data_cfg.seed)
    data = build_loaders(data_cfg, with_unlabelled=False)
    num_classes = data.num_classes

    model = build_model(cfg.arch, num_classes).to(device)
    ema = ModelEMA(model, cfg.ema_decay)
    optimizer = torch.optim.SGD(
        parameter_groups(model, cfg.weight_decay), lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov
    )
    scheduler = cosine_schedule(optimizer, cfg.steps, cfg.lr_warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_dev, elapsed_before = -1.0, 0.0

    if payload:
        model.load_state_dict(clean_state_dict(payload["model"]))
        ema.load_state_dict(clean_state_dict(payload["ema"]))
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        extra = payload.get("extra", {})
        ema.updates = int(extra.get("ema_updates", step))
        best_dev = float(extra.get("best_dev_top1", -1.0))
        elapsed_before = float(extra.get("elapsed_s", 0.0))
        print(f"resumed from {cfg.resume} at step {step}")
    else:
        config = {"data": dataclasses.asdict(data_cfg), "supervised": dataclasses.asdict(cfg), "device": str(device)}
        (out / "config.json").write_text(json.dumps(config, indent=2))

    meta = {
        "method": cfg.method, "seed": data_cfg.seed, "label_pct": float(data_cfg.label_pct),
        "strong_labelled": data_cfg.strong_labelled, "image_size": data_cfg.image_size,
        "batch_size": data_cfg.batch_size, "total_steps": cfg.steps,
    }

    def checkpoint(path: Path, elapsed: float) -> None:
        save_checkpoint(
            path, model, arch=cfg.arch, num_classes=num_classes, step=step, meta=meta, ema_model=ema.module,
            optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            extra={"best_dev_top1": best_dev, "elapsed_s": elapsed, "ema_updates": ema.updates},
        )

    model.train()
    batches = iter(data.labelled)
    t_start = t_log = time.perf_counter()
    images = correct = batches_since_log = 0
    loss_sum = 0.0
    last_eval: dict | None = None
    stopped_early = False

    while step < cfg.steps:
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)
        step += 1

        loss_sum += float(loss.detach())
        correct += int((logits.argmax(1) == y).sum())
        images += len(y)
        batches_since_log += 1
        elapsed = elapsed_before + time.perf_counter() - t_start
        out_of_time = cfg.max_hours is not None and elapsed >= cfg.max_hours * 3600
        last = step == cfg.steps or out_of_time

        if step % cfg.log_every == 0 or last:
            now = time.perf_counter()
            record = {
                "step": step, "lr": optimizer.param_groups[0]["lr"], "loss": loss_sum / batches_since_log,
                "train_top1": correct / images, "images_per_s": images / max(now - t_log, 1e-9), "elapsed_s": elapsed,
            }
            _append_jsonl(out / "train_log.jsonl", record)
            print(f"step {step}/{cfg.steps} loss {record['loss']:.3f} train top-1 {record['train_top1']:.3f} "
                  f"{record['images_per_s']:.0f} img/s")
            images = correct = batches_since_log = 0
            loss_sum = 0.0
            t_log = now

        if step % cfg.eval_every == 0 or last:
            t_eval = time.perf_counter()
            dev = evaluate(ema.module, data.dev, device, num_classes, max_batches=cfg.eval_max_batches, confusion=False)
            raw = evaluate(model, data.dev, device, num_classes, max_batches=cfg.eval_max_batches, confusion=False)
            last_eval = {"step": step, "dev_top1": dev.top1, "dev_top5": dev.top5, "dev_top1_raw": raw.top1,
                         "dev_top5_raw": raw.top5, "elapsed_s": elapsed}
            _append_jsonl(out / "eval_log.jsonl", last_eval)
            print(f"step {step}: dev top-1 {dev.top1:.4f} top-5 {dev.top5:.4f} (EMA), raw top-1 {raw.top1:.4f}")
            if dev.top1 > best_dev:
                best_dev = dev.top1
                checkpoint(out / "best_dev.pt", elapsed)
            checkpoint(out / "last.pt", elapsed)
            t_log += time.perf_counter() - t_eval  # keep eval time out of the next images/s

        if out_of_time:
            stopped_early = step < cfg.steps
            break

    elapsed = elapsed_before + time.perf_counter() - t_start
    summary = {
        "meta": meta, "steps_done": step, "stopped_early": stopped_early, "elapsed_s": elapsed,
        "gpu_hours": elapsed / 3600 if device.type != "cpu" else 0.0, "device": str(device),
        "best_dev_top1": best_dev, "last_eval": last_eval,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--train-root", required=True)
    d.add_argument("--splits", required=True, help="folder written by make_splits")
    d.add_argument("--seed", type=int, default=0, help="seed of the labelled subset (0, 1, 2)")
    d.add_argument("--label-pct", type=float, default=1.0, help="0.1, 1, 10, or 100 for the upper bound")
    d.add_argument("--image-size", type=int, default=160)
    d.add_argument("--batch-size", type=int, default=128)
    d.add_argument("--eval-batch-size", type=int, default=256)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--weak-aug", action="store_true", help="crop and flip only, no RandAugment or Cutout")
    d.add_argument("--randaugment-ops", type=int, default=2)
    d.add_argument("--randaugment-magnitude", type=float, default=1.0)
    d.add_argument("--no-cutout", action="store_true")
    d.add_argument("--draft", action="store_true", help="reduced-resolution JPEG decoding")

    o = p.add_argument_group("optimisation and run")
    length = o.add_mutually_exclusive_group()
    length.add_argument("--steps", type=int, default=None, help="default 100000")
    length.add_argument("--match-fixmatch-steps", type=int, default=None, metavar="N",
                        help="as much GPU time as N FixMatch steps")
    o.add_argument("--fixmatch-batch-size", type=int, default=64, help="for --match-fixmatch-steps")
    o.add_argument("--fixmatch-mu", type=int, default=5, help="for --match-fixmatch-steps")
    o.add_argument("--arch", default="resnet50")
    o.add_argument("--method", default="supervised", help="name in the results")
    o.add_argument("--lr", type=float, default=0.1)
    o.add_argument("--momentum", type=float, default=0.9)
    o.add_argument("--no-nesterov", action="store_true")
    o.add_argument("--weight-decay", type=float, default=3e-4)
    o.add_argument("--lr-warmup-steps", type=int, default=0)
    o.add_argument("--ema-decay", type=float, default=0.999)
    o.add_argument("--no-amp", action="store_true")
    o.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    o.add_argument("--log-every", type=int, default=50)
    o.add_argument("--eval-every", type=int, default=2000)
    o.add_argument("--eval-max-batches", type=int, default=None)
    o.add_argument("--max-hours", type=float, default=None, help="stop and save after this wall time")
    o.add_argument("--out", required=True, help="run folder")
    o.add_argument("--resume", default=None, help="checkpoint to continue from, usually <out>/last.pt")
    return p


def configs_from_args(args: argparse.Namespace) -> tuple[DataConfig, SupervisedConfig]:
    steps = 100_000 if args.steps is None else args.steps
    if args.match_fixmatch_steps is not None:
        steps = matched_steps(args.match_fixmatch_steps, args.fixmatch_batch_size, args.fixmatch_mu, args.batch_size)
    data_cfg = DataConfig(
        train_root=args.train_root, splits_dir=args.splits, seed=args.seed, label_pct=args.label_pct,
        image_size=args.image_size, batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
        workers=args.workers, strong_labelled=not args.weak_aug, randaugment_ops=args.randaugment_ops,
        randaugment_magnitude=args.randaugment_magnitude, cutout=not args.no_cutout, draft=args.draft,
        pin_memory=torch.cuda.is_available(),
    )
    cfg = SupervisedConfig(
        out_dir=args.out, steps=steps, arch=args.arch, method=args.method, lr=args.lr, momentum=args.momentum,
        nesterov=not args.no_nesterov, weight_decay=args.weight_decay, lr_warmup_steps=args.lr_warmup_steps,
        ema_decay=args.ema_decay, amp=not args.no_amp, device=args.device, log_every=args.log_every,
        eval_every=args.eval_every, eval_max_batches=args.eval_max_batches, max_hours=args.max_hours,
        resume=args.resume,
    )
    return data_cfg, cfg


def main(argv: list[str] | None = None) -> None:
    data_cfg, cfg = configs_from_args(build_parser().parse_args(argv))
    summary = train(data_cfg, cfg)
    print(json.dumps({k: summary[k] for k in ("steps_done", "best_dev_top1", "elapsed_s")}))


if __name__ == "__main__":
    main()
