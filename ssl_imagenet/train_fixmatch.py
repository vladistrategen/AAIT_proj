"""FixMatch training run.

    python -m ssl_imagenet.train_fixmatch --train-root D:/imagenet/train --splits splits \
        --seed 0 --label-pct 1 --steps 100000 --out runs/fixmatch_1pct_seed0

Each step takes a labelled batch and ``mu`` times as many unlabelled images.
The model predicts on the weak view of each unlabelled image; when the top
probability reaches ``--threshold`` that class is the target of the strong
view. The loss is ``CE(labelled) + lambda_u * CE(confident unlabelled)``.

The three planned delta-steps are switches:

=====================  =========================================
Delta-step             Flag
=====================  =========================================
1. Lower threshold     ``--threshold 0.7``
2. Distribution align  ``--dist-align``
3. Labelled warm-up    ``--warmup-steps N`` (and ``--ramp-steps``)
=====================  =========================================

The budget ablation is ``--unlabelled-pct 10 / 30 / 100``.

Everything goes into the ``--out`` folder:

* ``last.pt`` / ``best_dev.pt``: checkpoints in the shared format, with the EMA
  weights; ``python -m ssl_imagenet.evaluate`` reads them as they are.
* ``train_log.jsonl``: one line every ``--log-every`` steps (losses, learning
  rate, share of unlabelled images above the threshold, pseudo-label accuracy,
  images/s).
* ``eval_log.jsonl``: one line per dev evaluation, of the EMA weights
  (``dev_top1``, used to pick ``best_dev.pt``) and of the raw weights
  (``dev_top1_raw``).
* ``pseudo_per_class.jsonl``: pseudo-labels selected and correct for each
  class, per evaluation interval.
* ``failures.jsonl``: the most confident wrong pseudo-labels of each
  evaluation interval, with their image paths.
* ``config.json`` and, at the end, ``summary.json``.

The hidden labels of the unlabelled images are used only for these logs,
never in the loss.

``--resume runs/.../last.pt`` continues a run. The data order after a resume
differs from an uninterrupted run (the samplers are reseeded with the step),
which is harmless for training but means two runs are only identical when
neither was interrupted.
"""

from __future__ import annotations

import argparse
import dataclasses
import heapq
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .checkpoint import build_model, load_checkpoint, save_checkpoint, clean_state_dict
from .evaluate import evaluate
from .fixmatch import (
    DistributionAlignment,
    ModelEMA,
    cosine_schedule,
    fixmatch_loss,
    make_pseudo_labels,
    parameter_groups,
    unlabelled_weight,
)
from .loaders import DataConfig, build_loaders
from .metrics import PseudoLabelMeter


@dataclass
class FixMatchConfig:
    """Everything about a run that is not the data."""

    out_dir: str
    steps: int = 100_000
    arch: str = "resnet50"
    method: str = "fixmatch"          # written into the checkpoint meta; name delta runs differently
    # optimiser
    lr: float = 0.1
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 3e-4
    lr_warmup_steps: int = 0
    # FixMatch
    threshold: float = 0.95
    temperature: float = 1.0
    lambda_u: float = 1.0
    dist_align: bool = False
    dist_align_momentum: float = 0.999
    warmup_steps: int = 0             # labelled-only steps before the unlabelled loss starts
    ramp_steps: int = 0               # linear ramp of lambda_u after the warm-up
    ema_decay: float = 0.999
    joint_forward: bool = False       # one forward pass for labelled + weak + strong, as in the paper
    # run
    amp: bool = True
    device: str = "auto"
    log_every: int = 50
    eval_every: int = 2000
    eval_max_batches: int | None = None
    failures_per_eval: int = 50
    max_hours: float | None = None    # stop (and save) after this much wall time
    resume: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


class FailureLog:
    """Keep the ``size`` most confident wrong pseudo-labels that passed the threshold."""

    def __init__(self, size: int):
        self.size = size
        self.heap: list[tuple[float, int, int, int]] = []  # (confidence, index, pseudo, hidden)

    @torch.no_grad()
    def update(self, max_probs, labels, mask, hidden, indices) -> None:
        if self.size <= 0:
            return
        wrong = (mask > 0) & (labels != hidden)
        if not bool(wrong.any()):
            return
        rows = zip(max_probs[wrong].tolist(), indices[wrong].tolist(), labels[wrong].tolist(), hidden[wrong].tolist())
        for row in rows:
            if len(self.heap) < self.size:
                heapq.heappush(self.heap, row)
            elif row[0] > self.heap[0][0]:
                heapq.heapreplace(self.heap, row)

    def drain(self) -> list[tuple[float, int, int, int]]:
        rows = sorted(self.heap, reverse=True)
        self.heap = []
        return rows


def _meta(data_cfg: DataConfig, cfg: FixMatchConfig) -> dict:
    return {
        "method": cfg.method,
        "seed": data_cfg.seed,
        "label_pct": float(data_cfg.label_pct),
        "unlabelled_pct": float(data_cfg.unlabelled_pct),
        "threshold": cfg.threshold,
        "lambda_u": cfg.lambda_u,
        "dist_align": cfg.dist_align,
        "warmup_steps": cfg.warmup_steps,
        "image_size": data_cfg.image_size,
        "batch_size": data_cfg.batch_size,
        "mu": data_cfg.mu,
        "total_steps": cfg.steps,
        **cfg.extra_meta,
    }


def train(data_cfg: DataConfig, cfg: FixMatchConfig) -> dict:
    """Run FixMatch and return the summary that is also written to ``summary.json``."""
    if float(data_cfg.label_pct) == 100.0:
        raise ValueError("FixMatch needs unlabelled images; label_pct=100 is the supervised upper bound")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"

    payload = load_checkpoint(cfg.resume) if cfg.resume else None
    start_step = int(payload["step"]) if payload else 0
    if payload is None and (out / "last.pt").exists():
        raise FileExistsError(f"{out} already holds a run; pass --resume {out / 'last.pt'} or another --out")

    if start_step:
        # Reseed the samplers, otherwise the resumed run would see the first batches again.
        base = data_cfg.seed if data_cfg.sampler_seed is None else data_cfg.sampler_seed
        data_cfg = dataclasses.replace(data_cfg, sampler_seed=base + 7919 * start_step)

    torch.manual_seed(data_cfg.seed)
    data = build_loaders(data_cfg)
    num_classes = data.num_classes

    model = build_model(cfg.arch, num_classes).to(device)
    ema = ModelEMA(model, cfg.ema_decay)
    optimizer = torch.optim.SGD(
        parameter_groups(model, cfg.weight_decay), lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov
    )
    scheduler = cosine_schedule(optimizer, cfg.steps, cfg.lr_warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    align = DistributionAlignment(num_classes, cfg.dist_align_momentum) if cfg.dist_align else None
    best_dev = -1.0
    elapsed_before = 0.0

    if payload:
        model.load_state_dict(clean_state_dict(payload["model"]))
        ema.load_state_dict(clean_state_dict(payload["ema"]))
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        extra = payload.get("extra", {})
        if align is not None and "dist_align" in extra:
            align.load_state_dict(extra["dist_align"])
        ema.updates = int(extra.get("ema_updates", start_step))
        best_dev = float(extra.get("best_dev_top1", -1.0))
        elapsed_before = float(extra.get("elapsed_s", 0.0))
        print(f"resumed from {cfg.resume} at step {start_step}")
    else:
        config = {"data": dataclasses.asdict(data_cfg), "fixmatch": dataclasses.asdict(cfg), "device": str(device)}
        (out / "config.json").write_text(json.dumps(config, indent=2))

    meta = _meta(data_cfg, cfg)
    log_meter = PseudoLabelMeter(num_classes, cfg.threshold)
    eval_meter = PseudoLabelMeter(num_classes, cfg.threshold)
    failures = FailureLog(cfg.failures_per_eval)
    unlabelled_dataset = data.unlabelled.dataset

    def checkpoint(path: Path, step: int, elapsed: float) -> None:
        extra = {"best_dev_top1": best_dev, "elapsed_s": elapsed, "ema_updates": ema.updates}
        if align is not None:
            extra["dist_align"] = align.state_dict()
        save_checkpoint(
            path, model, arch=cfg.arch, num_classes=num_classes, step=step, meta=meta,
            ema_model=ema.module, optimizer=optimizer, scheduler=scheduler, scaler=scaler, extra=extra,
        )

    model.train()
    batches = zip(data.labelled, data.unlabelled)
    t_start = time.perf_counter()
    t_log = t_start
    images_since_log = 0
    sums = {"loss": 0.0, "loss_x": 0.0, "loss_u": 0.0, "n": 0}
    step = start_step
    last_eval: dict | None = None
    stopped_early = False

    while step < cfg.steps:
        (x, y), (u_weak, u_strong, hidden, indices) = next(batches)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        u_weak = u_weak.to(device, non_blocking=True)
        u_strong = u_strong.to(device, non_blocking=True)
        hidden = hidden.to(device, non_blocking=True)
        n_x = x.shape[0]

        with torch.autocast(device_type=device.type, enabled=use_amp):
            if cfg.joint_forward:
                logits = model(torch.cat([x, u_weak, u_strong]))
                logits_x = logits[:n_x]
                logits_weak, logits_strong = logits[n_x:].chunk(2)
            else:
                with torch.no_grad():
                    logits_weak = model(u_weak)
                logits = model(torch.cat([x, u_strong]))
                logits_x, logits_strong = logits[:n_x], logits[n_x:]

        pseudo = make_pseudo_labels(logits_weak, cfg.threshold, cfg.temperature, align)
        weight = unlabelled_weight(step, cfg.lambda_u, cfg.warmup_steps, cfg.ramp_steps)
        result = fixmatch_loss(logits_x, y, logits_strong, pseudo, weight)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(result.loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)
        step += 1

        log_meter.update(pseudo.max_probs, pseudo.labels, hidden)
        eval_meter.update(pseudo.max_probs, pseudo.labels, hidden)
        failures.update(pseudo.max_probs, pseudo.labels, pseudo.mask, hidden, indices.to(device))
        sums["loss"] += float(result.loss.detach())
        sums["loss_x"] += float(result.loss_x)
        sums["loss_u"] += float(result.loss_u)
        sums["n"] += 1
        images_since_log += n_x + 2 * u_weak.shape[0]

        elapsed = elapsed_before + time.perf_counter() - t_start
        out_of_time = cfg.max_hours is not None and elapsed >= cfg.max_hours * 3600

        if step % cfg.log_every == 0 or step == cfg.steps or out_of_time:
            now = time.perf_counter()
            n = max(sums["n"], 1)
            record = {
                "step": step,
                "lr": optimizer.param_groups[0]["lr"],
                "lambda_u": weight,
                "loss": sums["loss"] / n,
                "loss_x": sums["loss_x"] / n,
                "loss_u": sums["loss_u"] / n,
                "images_per_s": images_since_log / max(now - t_log, 1e-9),
                "elapsed_s": elapsed,
                **{f"pl_{k}": v for k, v in log_meter.summary().items()},
            }
            _append_jsonl(out / "train_log.jsonl", record)
            print(
                f"step {step}/{cfg.steps} loss {record['loss']:.3f} (x {record['loss_x']:.3f}, u {record['loss_u']:.3f}) "
                f"above-thr {record['pl_share_above_threshold']:.3f} pl-acc {record['pl_pseudo_label_accuracy']:.3f} "
                f"{record['images_per_s']:.0f} img/s"
            )
            log_meter.reset()
            sums = {"loss": 0.0, "loss_x": 0.0, "loss_u": 0.0, "n": 0}
            images_since_log = 0
            t_log = now

        if step % cfg.eval_every == 0 or step == cfg.steps or out_of_time:
            t_eval = time.perf_counter()
            dev = evaluate(ema.module, data.dev, device, num_classes, max_batches=cfg.eval_max_batches, confusion=False)
            raw = evaluate(model, data.dev, device, num_classes, max_batches=cfg.eval_max_batches, confusion=False)
            pl = eval_meter.summary()
            last_eval = {"step": step, "dev_top1": dev.top1, "dev_top5": dev.top5,
                         "dev_top1_raw": raw.top1, "dev_top5_raw": raw.top5, "elapsed_s": elapsed,
                         **{f"pl_{k}": v for k, v in pl.items()}}
            _append_jsonl(out / "eval_log.jsonl", last_eval)
            _append_jsonl(out / "pseudo_per_class.jsonl", {
                "step": step,
                "selected": eval_meter.selected_per_class.tolist(),
                "correct": eval_meter.correct_per_class.tolist(),
            })
            for conf, index, plabel, true in failures.drain():
                _append_jsonl(out / "failures.jsonl", {
                    "step": step, "confidence": conf, "path": unlabelled_dataset.relative_path(index),
                    "pseudo_label": plabel, "hidden_label": true,
                })
            eval_meter.reset()
            print(f"step {step}: dev top-1 {dev.top1:.4f} top-5 {dev.top5:.4f} (EMA), raw top-1 {raw.top1:.4f}")
            if dev.top1 > best_dev:
                best_dev = dev.top1
                checkpoint(out / "best_dev.pt", step, elapsed)
            checkpoint(out / "last.pt", step, elapsed)
            t_log += time.perf_counter() - t_eval  # keep eval time out of the next images/s

        if out_of_time:
            stopped_early = step < cfg.steps
            break

    elapsed = elapsed_before + time.perf_counter() - t_start
    summary = {
        "meta": meta,
        "steps_done": step,
        "stopped_early": stopped_early,
        "elapsed_s": elapsed,
        "gpu_hours": elapsed / 3600 if device.type != "cpu" else 0.0,
        "device": str(device),
        "best_dev_top1": best_dev,
        "last_eval": last_eval,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--train-root", required=True)
    d.add_argument("--splits", required=True, help="folder written by make_splits")
    d.add_argument("--seed", type=int, default=0, help="seed of the labelled subset (0, 1, 2)")
    d.add_argument("--label-pct", type=float, default=1.0)
    d.add_argument("--unlabelled-pct", type=float, default=100.0, help="budget ablation: 10, 30 or 100")
    d.add_argument("--image-size", type=int, default=160)
    d.add_argument("--batch-size", type=int, default=64, help="labelled batch")
    d.add_argument("--mu", type=int, default=5, help="unlabelled batch = mu * batch size")
    d.add_argument("--eval-batch-size", type=int, default=256)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--labelled-workers", type=int, default=None)
    d.add_argument("--randaugment-ops", type=int, default=2)
    d.add_argument("--randaugment-magnitude", type=float, default=1.0)
    d.add_argument("--no-cutout", action="store_true")
    d.add_argument("--draft", action="store_true", help="reduced-resolution JPEG decoding")

    m = p.add_argument_group("FixMatch")
    m.add_argument("--threshold", type=float, default=0.95)
    m.add_argument("--temperature", type=float, default=1.0)
    m.add_argument("--lambda-u", type=float, default=1.0)
    m.add_argument("--dist-align", action="store_true", help="delta-step 2: distribution alignment to uniform")
    m.add_argument("--dist-align-momentum", type=float, default=0.999)
    m.add_argument("--warmup-steps", type=int, default=0, help="delta-step 3: labelled-only steps first")
    m.add_argument("--ramp-steps", type=int, default=0, help="linear ramp of lambda-u after the warm-up")
    m.add_argument("--ema-decay", type=float, default=0.999)
    m.add_argument("--joint-forward", action="store_true",
                   help="one forward for labelled + weak + strong, as in the paper (more memory)")

    o = p.add_argument_group("optimisation and run")
    o.add_argument("--arch", default="resnet50")
    o.add_argument("--method", default="fixmatch", help="name in the results; e.g. fixmatch_t07 for a delta run")
    o.add_argument("--steps", type=int, default=100_000)
    o.add_argument("--lr", type=float, default=0.1)
    o.add_argument("--momentum", type=float, default=0.9)
    o.add_argument("--no-nesterov", action="store_true")
    o.add_argument("--weight-decay", type=float, default=3e-4)
    o.add_argument("--lr-warmup-steps", type=int, default=0)
    o.add_argument("--no-amp", action="store_true")
    o.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    o.add_argument("--log-every", type=int, default=50)
    o.add_argument("--eval-every", type=int, default=2000)
    o.add_argument("--eval-max-batches", type=int, default=None)
    o.add_argument("--failures-per-eval", type=int, default=50)
    o.add_argument("--max-hours", type=float, default=None, help="stop and save after this wall time")
    o.add_argument("--out", required=True, help="run folder")
    o.add_argument("--resume", default=None, help="checkpoint to continue from, usually <out>/last.pt")
    return p


def configs_from_args(args: argparse.Namespace) -> tuple[DataConfig, FixMatchConfig]:
    data_cfg = DataConfig(
        train_root=args.train_root, splits_dir=args.splits, seed=args.seed, label_pct=args.label_pct,
        unlabelled_pct=args.unlabelled_pct, image_size=args.image_size, batch_size=args.batch_size, mu=args.mu,
        eval_batch_size=args.eval_batch_size, workers=args.workers, labelled_workers=args.labelled_workers,
        randaugment_ops=args.randaugment_ops, randaugment_magnitude=args.randaugment_magnitude,
        cutout=not args.no_cutout, draft=args.draft, pin_memory=torch.cuda.is_available(),
    )
    cfg = FixMatchConfig(
        out_dir=args.out, steps=args.steps, arch=args.arch, method=args.method, lr=args.lr, momentum=args.momentum,
        nesterov=not args.no_nesterov, weight_decay=args.weight_decay, lr_warmup_steps=args.lr_warmup_steps,
        threshold=args.threshold, temperature=args.temperature, lambda_u=args.lambda_u, dist_align=args.dist_align,
        dist_align_momentum=args.dist_align_momentum, warmup_steps=args.warmup_steps, ramp_steps=args.ramp_steps,
        ema_decay=args.ema_decay, joint_forward=args.joint_forward, amp=not args.no_amp, device=args.device,
        log_every=args.log_every, eval_every=args.eval_every, eval_max_batches=args.eval_max_batches,
        failures_per_eval=args.failures_per_eval, max_hours=args.max_hours, resume=args.resume,
    )
    return data_cfg, cfg


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data_cfg, cfg = configs_from_args(args)
    summary = train(data_cfg, cfg)
    print(json.dumps({k: summary[k] for k in ("steps_done", "best_dev_top1", "elapsed_s")}))


if __name__ == "__main__":
    main()
