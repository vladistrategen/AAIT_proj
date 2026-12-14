"""Evaluation metrics: accuracy, per-class and per-group errors, pseudo-label quality.

* :class:`EvalAccumulator` collects predictions batch by batch and produces an
  :class:`EvalResult`.
* :class:`PseudoLabelMeter` measures pseudo-labels against the hidden labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .stats import wilson_interval


@dataclass
class EvalResult:
    """Counts of one evaluation. Everything else is derived from them."""

    per_class_total: np.ndarray         # images of each class
    per_class_top1: np.ndarray          # of those, correct at top-1
    per_class_top5: np.ndarray          # of those, correct at top-5
    confusion: np.ndarray | None = None  # [true class, predicted class] counts

    # -- headline numbers ---------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.per_class_total.sum())

    @property
    def top1(self) -> float:
        return float(self.per_class_top1.sum() / max(self.n, 1))

    @property
    def top5(self) -> float:
        return float(self.per_class_top5.sum() / max(self.n, 1))

    def top1_ci(self, confidence: float = 0.95) -> tuple[float, float]:
        return wilson_interval(int(self.per_class_top1.sum()), self.n, confidence)

    def top5_ci(self, confidence: float = 0.95) -> tuple[float, float]:
        return wilson_interval(int(self.per_class_top5.sum()), self.n, confidence)

    # -- failures -----------------------------------------------------------
    def per_class_error(self, k: int = 1) -> np.ndarray:
        """Error rate of each class; NaN for a class without images."""
        correct = self.per_class_top1 if k == 1 else self.per_class_top5
        total = self.per_class_total.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, 1.0 - correct / total, np.nan)

    def worst_classes(self, count: int = 20) -> list[dict]:
        """Classes with the highest top-1 error rate."""
        error = self.per_class_error(1)
        order = np.argsort(-np.nan_to_num(error, nan=-1.0), kind="stable")[:count]
        return [
            {"index": int(i), "n": int(self.per_class_total[i]), "top1_error": float(error[i])}
            for i in order
            if self.per_class_total[i] > 0
        ]

    def top_confusions(self, count: int = 20) -> list[dict]:
        """Most frequent ``true class -> predicted class`` mistakes."""
        if self.confusion is None:
            return []
        off_diagonal = self.confusion.copy()
        np.fill_diagonal(off_diagonal, 0)
        flat = np.argsort(-off_diagonal, axis=None, kind="stable")[:count]
        rows, cols = np.unravel_index(flat, off_diagonal.shape)
        return [
            {"true": int(r), "predicted": int(c), "count": int(off_diagonal[r, c])}
            for r, c in zip(rows, cols)
            if off_diagonal[r, c] > 0
        ]

    def group_error_rates(self, groups: Sequence[str]) -> dict[str, dict]:
        """Error rates of groups of related classes.

        ``groups[i]`` is the group name of class ``i``. ``within_group_confusion``
        is the share of the group's images predicted as a *different* class of
        the same group, e.g. one dog breed taken for another.
        """
        if len(groups) != len(self.per_class_total):
            raise ValueError("groups needs one name for each class")
        names = np.asarray(groups)
        result: dict[str, dict] = {}
        for name in sorted(set(groups)):
            members = np.flatnonzero(names == name)
            total = int(self.per_class_total[members].sum())
            if total == 0:
                continue
            entry = {
                "num_classes": int(len(members)),
                "n": total,
                "top1_error": float(1.0 - self.per_class_top1[members].sum() / total),
                "top5_error": float(1.0 - self.per_class_top5[members].sum() / total),
            }
            if self.confusion is not None:
                block = self.confusion[np.ix_(members, members)]
                entry["within_group_confusion"] = float((block.sum() - np.trace(block)) / total)
            result[name] = entry
        return result

    def summary(self, confidence: float = 0.95) -> dict:
        lo1, hi1 = self.top1_ci(confidence)
        lo5, hi5 = self.top5_ci(confidence)
        error = self.per_class_error(1)
        return {
            "n": self.n,
            "top1": self.top1,
            "top5": self.top5,
            "top1_ci": [lo1, hi1],
            "top5_ci": [lo5, hi5],
            "confidence": confidence,
            "mean_per_class_top1": float(1.0 - np.nanmean(error)) if self.n else float("nan"),
            "classes_with_zero_top1": int(np.sum((self.per_class_total > 0) & (self.per_class_top1 == 0))),
        }


class EvalAccumulator:
    """Collect top-1 / top-5 counts, per class, over batches of logits."""

    def __init__(self, num_classes: int, confusion: bool = True):
        self.num_classes = num_classes
        self.total = torch.zeros(num_classes, dtype=torch.int64)
        self.top1 = torch.zeros(num_classes, dtype=torch.int64)
        self.top5 = torch.zeros(num_classes, dtype=torch.int64)
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64) if confusion else None

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Add a batch. ``logits`` is ``(batch, classes)``, ``targets`` is ``(batch,)``."""
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError(f"expected logits of shape (batch, {self.num_classes}), got {tuple(logits.shape)}")
        targets = targets.to(logits.device).long()
        k = min(5, self.num_classes)
        top = logits.float().topk(k, dim=1).indices
        hit1 = top[:, 0] == targets
        hit5 = (top == targets[:, None]).any(dim=1)
        size = self.num_classes
        self.total += torch.bincount(targets, minlength=size).cpu()
        self.top1 += torch.bincount(targets[hit1], minlength=size).cpu()
        self.top5 += torch.bincount(targets[hit5], minlength=size).cpu()
        if self.confusion is not None:
            pairs = targets * size + top[:, 0]
            self.confusion += torch.bincount(pairs, minlength=size * size).view(size, size).cpu()

    def result(self) -> EvalResult:
        return EvalResult(
            per_class_total=self.total.numpy().copy(),
            per_class_top1=self.top1.numpy().copy(),
            per_class_top5=self.top5.numpy().copy(),
            confusion=self.confusion.numpy().copy() if self.confusion is not None else None,
        )


class PseudoLabelMeter:
    """Quality of pseudo-labels, measured against the hidden labels.

    Feed it the weak-view predictions of every unlabelled batch::

        probs = logits_weak.softmax(dim=1)
        max_probs, pseudo = probs.max(dim=1)
        meter.update(max_probs, pseudo, hidden)

    ``summary()`` then gives the share of images above the threshold, the
    accuracy of the pseudo-labels that passed it, and how the passed
    pseudo-labels spread over the classes. Call ``reset()`` at each logging
    interval.
    """

    def __init__(self, num_classes: int, threshold: float):
        self.num_classes = num_classes
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.n_above = 0
        self.correct_above = 0
        self.correct_all = 0
        self.selected_per_class = torch.zeros(self.num_classes, dtype=torch.int64)
        self.correct_per_class = torch.zeros(self.num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, max_probs: torch.Tensor, pseudo_labels: torch.Tensor, hidden_labels: torch.Tensor) -> None:
        hidden_labels = hidden_labels.to(pseudo_labels.device).long()
        above = max_probs >= self.threshold
        correct = pseudo_labels == hidden_labels
        self.n += int(pseudo_labels.numel())
        self.n_above += int(above.sum())
        self.correct_above += int((above & correct).sum())
        self.correct_all += int(correct.sum())
        size = self.num_classes
        self.selected_per_class += torch.bincount(pseudo_labels[above], minlength=size).cpu()
        self.correct_per_class += torch.bincount(pseudo_labels[above & correct], minlength=size).cpu()

    def summary(self) -> dict:
        nan = float("nan")
        selected = self.selected_per_class
        return {
            "n": self.n,
            "threshold": self.threshold,
            "share_above_threshold": self.n_above / self.n if self.n else nan,
            "pseudo_label_accuracy": self.correct_above / self.n_above if self.n_above else nan,
            "accuracy_before_threshold": self.correct_all / self.n if self.n else nan,
            "classes_without_pseudo_labels": int((selected == 0).sum()),
            "largest_class_share": float(selected.max() / self.n_above) if self.n_above else nan,
        }
