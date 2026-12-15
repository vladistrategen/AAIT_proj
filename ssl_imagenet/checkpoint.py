"""The checkpoint format shared by the training runs and the eval script.

A checkpoint is one ``torch.save`` file holding a dictionary::

    {
      "format_version": 1,
      "arch":        "resnet50",      # a torchvision model name
      "num_classes": 1000,
      "step":        120000,          # training steps done
      "model":       state_dict,
      "ema":         state_dict,      # optional, weights of the EMA model
      "meta": {                       # what the run was; copied into eval results
        "method": "fixmatch",         # or "supervised"
        "seed": 0,
        "label_pct": 1.0,
        ...
      },
      "optimizer": ..., "scheduler": ..., "scaler": ...   # optional, for resuming
      "extra": {...},                 # optional, other training state for resuming
    }

Only tensors and plain Python values are stored, so the file loads with
``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torchvision

CHECKPOINT_VERSION = 1
_WRAPPER_PREFIXES = ("module.", "_orig_mod.")  # DataParallel / DDP, torch.compile


def build_model(arch: str, num_classes: int) -> torch.nn.Module:
    """A randomly initialised torchvision model, e.g. ``resnet50``."""
    return torchvision.models.get_model(arch, weights=None, num_classes=num_classes)


def clean_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove the key prefixes that DataParallel, DDP and ``torch.compile`` add."""
    cleaned = {}
    for key, value in state.items():
        stripped = True
        while stripped:
            stripped = False
            for prefix in _WRAPPER_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    stripped = True
        cleaned[key] = value
    return cleaned


def save_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    *,
    arch: str,
    num_classes: int,
    step: int,
    meta: dict[str, Any] | None = None,
    ema_model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a checkpoint.

    The file is written under a temporary name and then renamed, so a run that
    is interrupted while saving leaves the previous checkpoint intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_VERSION,
        "arch": arch,
        "num_classes": int(num_classes),
        "step": int(step),
        "model": clean_state_dict(model.state_dict()),
        "meta": dict(meta or {}),
    }
    if ema_model is not None:
        payload["ema"] = clean_state_dict(ema_model.state_dict())
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra is not None:
        payload["extra"] = extra
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | os.PathLike, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Read a checkpoint dictionary and check its format."""
    payload = torch.load(os.fspath(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{path} is not a checkpoint of this project (no 'model' entry)")
    version = payload.get("format_version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: unsupported checkpoint format {version!r}")
    for key in ("arch", "num_classes", "step"):
        if key not in payload:
            raise ValueError(f"{path}: checkpoint has no {key!r} entry")
    return payload


def load_model(
    path: str | os.PathLike,
    device: str | torch.device = "cpu",
    prefer_ema: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild the model of a checkpoint, in eval mode.

    Returns the model and a description: ``arch``, ``num_classes``, ``step``,
    ``weights`` (``"ema"`` or ``"model"``) and the run's ``meta`` entries.
    The EMA weights are used when the checkpoint has them and ``prefer_ema``
    is set.
    """
    payload = load_checkpoint(path)
    use_ema = prefer_ema and "ema" in payload
    model = build_model(payload["arch"], payload["num_classes"])
    model.load_state_dict(clean_state_dict(payload["ema" if use_ema else "model"]))
    model.to(device).eval()
    info = {
        **payload.get("meta", {}),
        "arch": payload["arch"],
        "num_classes": payload["num_classes"],
        "step": payload["step"],
        "weights": "ema" if use_ema else "model",
    }
    return model, info
