"""Data loaders for the baseline and the pseudo-labelling runs.

Typical use in a training script::

    from ssl_imagenet.loaders import DataConfig, build_loaders

    cfg = DataConfig(train_root="D:/imagenet/train", val_root="D:/imagenet/val",
                     splits_dir="splits", seed=0, label_pct=1)
    data = build_loaders(cfg)

    for step, ((x, y), (u_weak, u_strong, hidden, index)) in enumerate(
            zip(data.labelled, data.unlabelled)):
        ...                      # both loaders never end: stop on a step count

    result = evaluate(model, data.dev, device, data.num_classes)

The labelled and unlabelled loaders are infinite, because the labelled subset
is far smaller than the unlabelled one and a run is measured in steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Sampler

from .datasets import ImageListDataset, UnlabelledDataset
from .splits import SplitStore
from .transforms import eval_transform, strong_transform, weak_transform


@dataclass
class DataConfig:
    """Everything that defines the data of one run."""

    train_root: str
    splits_dir: str
    val_root: str | None = None
    seed: int = 0                  # which family of labelled subsets
    label_pct: float = 1.0         # 0.1, 1, 10, or 100 for the upper bound
    unlabelled_pct: float = 100.0  # share of the unlabelled set (budget ablation)
    image_size: int = 160
    min_scale: float = 0.08        # smallest random crop, as a share of the image area
    batch_size: int = 64           # labelled batch
    mu: int = 5                    # unlabelled batch = mu * batch_size
    eval_batch_size: int = 256
    workers: int = 8               # worker processes of each loader
    labelled_workers: int | None = None  # for the labelled loader only; None = `workers`
    strong_labelled: bool = False  # strong augmentation on labelled images (baseline)
    randaugment_ops: int = 2
    randaugment_magnitude: float = 1.0
    cutout: bool = True
    draft: bool = False            # reduced-resolution JPEG decoding, see datasets.load_image
    pin_memory: bool = True
    sampler_seed: int | None = None  # order of the batches; defaults to `seed`

    @property
    def draft_size(self) -> int | None:
        # Twice the crop size keeps enough detail for crops of a part of the image.
        return 2 * self.image_size if self.draft else None


class InfiniteSampler(Sampler[int]):
    """Yield dataset indices forever, one shuffled pass after the other."""

    def __init__(self, size: int, seed: int = 0, shuffle: bool = True):
        if size <= 0:
            raise ValueError("cannot sample from an empty dataset")
        self.size = size
        self.seed = seed
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        while True:
            if self.shuffle:
                yield from torch.randperm(self.size, generator=generator).tolist()
            else:
                yield from range(self.size)


@dataclass
class Loaders:
    """The loaders of one run. ``unlabelled`` and ``val`` can be ``None``."""

    labelled: DataLoader
    unlabelled: DataLoader | None
    dev: DataLoader
    val: DataLoader | None
    classes: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.classes)


def _train_loader(dataset, batch_size: int, cfg: DataConfig, seed_offset: int, workers: int) -> DataLoader:
    base_seed = cfg.seed if cfg.sampler_seed is None else cfg.sampler_seed
    generator = torch.Generator()
    generator.manual_seed(base_seed * 1000 + seed_offset + 1)  # seeds the workers' augmentation
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=InfiniteSampler(len(dataset), seed=base_seed * 1000 + seed_offset),
        num_workers=workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
        persistent_workers=workers > 0,
        generator=generator,
    )


def _eval_loader(dataset, cfg: DataConfig) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )


def labelled_loader(cfg: DataConfig, store: SplitStore | None = None) -> DataLoader:
    """Infinite loader over the labelled subset. Batches are ``(images, labels)``."""
    store = store or SplitStore(cfg.splits_dir)
    paths, labels = store.labelled(cfg.seed, cfg.label_pct)
    if cfg.strong_labelled:
        transform = strong_transform(
            cfg.image_size, cfg.min_scale, cfg.randaugment_ops, cfg.randaugment_magnitude, cfg.cutout
        )
    else:
        transform = weak_transform(cfg.image_size, cfg.min_scale)
    dataset = ImageListDataset(cfg.train_root, paths, labels, transform, cfg.draft_size)
    workers = cfg.workers if cfg.labelled_workers is None else cfg.labelled_workers
    return _train_loader(dataset, min(cfg.batch_size, len(dataset)), cfg, seed_offset=0, workers=workers)


def unlabelled_loader(cfg: DataConfig, store: SplitStore | None = None) -> DataLoader:
    """Infinite loader over the unlabelled set.

    Batches are ``(weak_views, strong_views, hidden_labels, indices)`` with
    ``mu * batch_size`` images. ``loader.dataset.relative_path(i)`` maps an
    index back to its file.
    """
    store = store or SplitStore(cfg.splits_dir)
    paths, hidden = store.unlabelled(cfg.seed, cfg.label_pct, cfg.unlabelled_pct)
    dataset = UnlabelledDataset(
        cfg.train_root,
        paths,
        hidden,
        weak=weak_transform(cfg.image_size, cfg.min_scale),
        strong=strong_transform(
            cfg.image_size, cfg.min_scale, cfg.randaugment_ops, cfg.randaugment_magnitude, cfg.cutout
        ),
        draft_size=cfg.draft_size,
    )
    return _train_loader(
        dataset, min(cfg.mu * cfg.batch_size, len(dataset)), cfg, seed_offset=500, workers=cfg.workers
    )


def eval_loader(cfg: DataConfig, split: str = "val", store: SplitStore | None = None) -> DataLoader:
    """Loader over the ``dev`` split or the official ``val`` set, in a fixed order."""
    store = store or SplitStore(cfg.splits_dir)
    if split == "dev":
        root, (paths, labels) = cfg.train_root, store.dev()
    elif split == "val":
        if cfg.val_root is None:
            raise ValueError("val_root is not set")
        root, (paths, labels) = cfg.val_root, store.val()
    else:
        raise ValueError(f"unknown split {split!r}; use 'dev' or 'val'")
    dataset = ImageListDataset(root, paths, labels, eval_transform(cfg.image_size), cfg.draft_size)
    return _eval_loader(dataset, cfg)


def build_loaders(cfg: DataConfig, with_unlabelled: bool = True) -> Loaders:
    """Build every loader of a run.

    Pass ``with_unlabelled=False`` for the supervised-only baseline. The
    validation loader is ``None`` when ``val_root`` is not set or the splits
    hold no ``val.txt``.
    """
    store = SplitStore(cfg.splits_dir)
    has_unlabelled = with_unlabelled and float(cfg.label_pct) != 100.0
    has_val = cfg.val_root is not None and store.has_val
    return Loaders(
        labelled=labelled_loader(cfg, store),
        unlabelled=unlabelled_loader(cfg, store) if has_unlabelled else None,
        dev=eval_loader(cfg, "dev", store),
        val=eval_loader(cfg, "val", store) if has_val else None,
        classes=store.classes,
    )
