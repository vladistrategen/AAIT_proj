from __future__ import annotations

import pickle
import random

import pytest
import torch
from PIL import Image, ImageChops

from ssl_imagenet.transforms import (
    RANDAUGMENT_OPS,
    RandAugmentFixMatch,
    TwoViews,
    cutout,
    eval_transform,
    strong_transform,
    weak_transform,
)


@pytest.fixture()
def image():
    rng = random.Random(0)
    return Image.frombytes("RGB", (96, 72), rng.randbytes(96 * 72 * 3))


def _same(a: Image.Image, b: Image.Image) -> bool:
    return ImageChops.difference(a, b).getbbox() is None


@pytest.mark.parametrize("name", sorted(RANDAUGMENT_OPS))
def test_every_operation_keeps_size_and_mode(image, name):
    for v in (0.0, 0.5, 1.0):
        for sign in (1, -1):
            out = RANDAUGMENT_OPS[name](image, v, sign)
            assert out.size == image.size and out.mode == "RGB"


def test_fourteen_operations():
    assert len(RANDAUGMENT_OPS) == 14


def test_geometric_operations_do_nothing_at_zero_magnitude(image):
    for name in ("rotate", "shear_x", "shear_y", "translate_x", "translate_y"):
        assert _same(RANDAUGMENT_OPS[name](image, 0.0, 1), image), name


def test_cutout_paints_a_grey_square(image):
    out = cutout(image, 0.5, random.Random(1))
    assert not _same(out, image)
    assert _same(cutout(image, 0.0, random.Random(1)), image)
    assert out.size == image.size


def test_randaugment_is_reproducible_with_a_seeded_rng(image):
    a = RandAugmentFixMatch(rng=random.Random(5))(image)
    b = RandAugmentFixMatch(rng=random.Random(5))(image)
    c = RandAugmentFixMatch(rng=random.Random(6))(image)
    assert _same(a, b)
    assert not _same(a, c)


def test_randaugment_with_no_operations_is_the_identity(image):
    assert _same(RandAugmentFixMatch(num_ops=0, cutout=False)(image), image)
    with pytest.raises(ValueError):
        RandAugmentFixMatch(max_magnitude=0)


def test_transform_outputs(image):
    for transform in (weak_transform(32), strong_transform(32), eval_transform(32)):
        out = transform(image)
        assert out.shape == (3, 32, 32) and out.dtype == torch.float32
    assert torch.equal(eval_transform(32)(image), eval_transform(32)(image))


def test_two_views_are_augmented_independently(image):
    weak, strong = TwoViews(weak_transform(32), strong_transform(32))(image)
    assert weak.shape == strong.shape == (3, 32, 32)
    assert not torch.equal(weak, strong)


def test_transforms_can_be_sent_to_worker_processes():
    for transform in (weak_transform(32), strong_transform(32), eval_transform(32)):
        assert pickle.loads(pickle.dumps(transform)) is not None
