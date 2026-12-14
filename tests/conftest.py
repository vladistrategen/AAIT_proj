"""Shared fixtures: a tiny fake ImageNet on disk and splits drawn from it."""

from __future__ import annotations

import pytest

from ssl_imagenet.fake import make_fake_imagenet
from ssl_imagenet.splits import build_splits, scan_class_folders, scan_val, write_splits

NUM_CLASSES = 8
TRAIN_PER_CLASS = 30
VAL_PER_CLASS = 4
DEV_PER_CLASS = 3
LABEL_PCTS = (5, 20, 50)
SEEDS = (0, 1, 2)


@pytest.fixture(scope="session")
def fake_imagenet(tmp_path_factory):
    """(train_root, val_root) of an 8-class dataset with class folders."""
    root = tmp_path_factory.mktemp("fake_imagenet")
    return make_fake_imagenet(root, NUM_CLASSES, TRAIN_PER_CLASS, VAL_PER_CLASS, size=48, seed=0)


@pytest.fixture(scope="session")
def splits_dir(fake_imagenet, tmp_path_factory):
    """Splits of the fake dataset: 3 seeds, 5% / 20% / 50% labels, 3 dev images per class."""
    train_root, val_root = fake_imagenet
    classes, samples = scan_class_folders(train_root)
    splits = build_splits(
        classes,
        samples,
        label_pcts=LABEL_PCTS,
        seeds=SEEDS,
        dev_per_class=DEV_PER_CLASS,
        val=scan_val(val_root, classes),
    )
    out = tmp_path_factory.mktemp("splits")
    write_splits(splits, out)
    return out
