"""The parts of FixMatch that do not touch the data: loss, EMA, schedules.

* :func:`fixmatch_loss` is the loss of one step: cross-entropy on the labelled
  batch plus weighted cross-entropy on the strongly augmented unlabelled
  images whose weak view is predicted above a confidence threshold.
* :class:`DistributionAlignment` rescales the weak-view probabilities so that
  their running class distribution matches a target (uniform by default),
  as in ReMixMatch. This is delta-step 2 of the proposal.
* :func:`unlabelled_weight` switches the unlabelled loss off for a warm-up
  phase of labelled-only training, then on. This is delta-step 3.
* :class:`ModelEMA` keeps the exponential moving average of the weights that
  FixMatch evaluates.
* :func:`cosine_schedule` is the learning-rate decay of FixMatch,
  ``cos(7 pi k / 16 K)``, with an optional linear warm-up.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Pseudo-labels and loss
# --------------------------------------------------------------------------

class DistributionAlignment:
    """Rescale probabilities so that their average matches a target distribution.

    ``p_aligned = normalise(p * target / running_mean)``, where
    ``running_mean`` is an exponential moving average of the model's
    weak-view probabilities on the unlabelled batches. With a uniform target,
    classes that the model predicts too often get their probabilities pushed
    down, and rare classes get them pushed up, so they can pass the threshold.
    """

    def __init__(self, num_classes: int, momentum: float = 0.999, target: torch.Tensor | None = None):
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        self.num_classes = num_classes
        self.momentum = momentum
        uniform = torch.full((num_classes,), 1.0 / num_classes)
        self.target = uniform if target is None else (target / target.sum()).float()
        self.running_mean = uniform.clone()

    @torch.no_grad()
    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        """Update the running mean with this batch and return the aligned probabilities."""
        batch_mean = probs.float().mean(dim=0).cpu()
        self.running_mean.mul_(self.momentum).add_(batch_mean, alpha=1 - self.momentum)
        ratio = (self.target / self.running_mean.clamp_min(1e-12)).to(probs.device)
        aligned = probs.float() * ratio
        return aligned / aligned.sum(dim=1, keepdim=True)

    def state_dict(self) -> dict:
        return {"running_mean": self.running_mean.clone(), "target": self.target.clone(), "momentum": self.momentum}

    def load_state_dict(self, state: dict) -> None:
        self.running_mean = state["running_mean"].clone().float()
        self.target = state["target"].clone().float()
        self.momentum = float(state["momentum"])


@dataclass
class PseudoLabels:
    """The pseudo-labels of one unlabelled batch, all detached."""

    probs: torch.Tensor      # (n, classes), after distribution alignment when it is on
    max_probs: torch.Tensor  # (n,)
    labels: torch.Tensor     # (n,) argmax class
    mask: torch.Tensor       # (n,) float, 1 where max_probs >= threshold


@torch.no_grad()
def make_pseudo_labels(
    logits_weak: torch.Tensor,
    threshold: float,
    temperature: float = 1.0,
    align: DistributionAlignment | None = None,
) -> PseudoLabels:
    """Hard pseudo-labels from the weak-view logits, with the confidence mask."""
    probs = (logits_weak.detach().float() / temperature).softmax(dim=1)
    if align is not None:
        probs = align(probs)
    max_probs, labels = probs.max(dim=1)
    mask = (max_probs >= threshold).float()
    return PseudoLabels(probs, max_probs, labels, mask)


@dataclass
class LossOutput:
    loss: torch.Tensor        # what to backpropagate
    loss_x: torch.Tensor      # labelled cross-entropy (detached)
    loss_u: torch.Tensor      # unlabelled cross-entropy, averaged over the whole unlabelled batch (detached)
    mask_rate: float          # share of unlabelled images above the threshold


def fixmatch_loss(
    logits_x: torch.Tensor,
    targets_x: torch.Tensor,
    logits_strong: torch.Tensor,
    pseudo: PseudoLabels,
    lambda_u: float,
) -> LossOutput:
    """``CE(labelled) + lambda_u * mean(mask * CE(strong view, pseudo-label))``.

    The unlabelled term is averaged over the whole unlabelled batch, not only
    over the images above the threshold, as in FixMatch: when few images pass,
    the term is small.
    """
    loss_x = F.cross_entropy(logits_x.float(), targets_x)
    per_image = F.cross_entropy(logits_strong.float(), pseudo.labels, reduction="none")
    loss_u = (per_image * pseudo.mask).mean()
    loss = loss_x + lambda_u * loss_u
    return LossOutput(loss, loss_x.detach(), loss_u.detach(), float(pseudo.mask.mean()))


def unlabelled_weight(step: int, lambda_u: float, warmup_steps: int = 0, ramp_steps: int = 0) -> float:
    """Weight of the unlabelled loss at ``step``.

    0 for the first ``warmup_steps`` (labelled-only training), then a linear
    ramp over ``ramp_steps`` up to ``lambda_u``.
    """
    if step < warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return lambda_u
    return lambda_u * min(1.0, (step - warmup_steps + 1) / ramp_steps)


# --------------------------------------------------------------------------
# EMA of the weights
# --------------------------------------------------------------------------

class ModelEMA:
    """Exponential moving average of a model's parameters.

    Buffers (BatchNorm running statistics) are copied, not averaged, as in the
    FixMatch reference code. ``ema.module`` is a normal model in eval mode.

    With ``warmup`` the decay of update ``t`` is ``min(decay, (1 + t) / (10 + t))``,
    so the average follows the model closely at first instead of staying near
    the random initial weights for thousands of steps.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, warmup: bool = True):
        if not 0 <= decay < 1:
            raise ValueError("decay must be in [0, 1)")
        self.decay = decay
        self.warmup = warmup
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        decay = self.current_decay()
        self.updates += 1
        params = dict(model.named_parameters())
        for name, ema_param in self.module.named_parameters():
            ema_param.mul_(decay).add_(params[name].detach(), alpha=1 - decay)
        buffers = dict(model.named_buffers())
        for name, ema_buffer in self.module.named_buffers():
            ema_buffer.copy_(buffers[name])

    def state_dict(self) -> dict:
        return self.module.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state)


# --------------------------------------------------------------------------
# Optimiser and schedule
# --------------------------------------------------------------------------

def parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on weights only, not on biases and BatchNorm parameters."""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def cosine_schedule(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int = 0):
    """Linear warm-up, then the FixMatch decay ``cos(7 pi k / 16 K)``.

    The learning rate ends at about 20% of its peak, not at 0.
    """
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return math.cos(7 * math.pi * min(progress, 1.0) / 16)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
