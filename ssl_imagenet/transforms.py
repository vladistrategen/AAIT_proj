"""Weak, strong and eval image transforms.

* **Weak**: random resized crop and horizontal flip.
* **Strong**: the weak transform, then RandAugment with a random magnitude for
  every operation, then Cutout. This is the strong augmentation of FixMatch.
* **Eval**: resize and centre crop, no randomness.

All transforms take a PIL image and return a normalised ``float32`` tensor of
shape ``(3, size, size)``. They hold no lambdas, so they can be sent to the
worker processes of a ``DataLoader`` on Windows.
"""

from __future__ import annotations

import random
from typing import Callable

from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FILL = (128, 128, 128)  # grey, for pixels that a geometric operation uncovers


# --------------------------------------------------------------------------
# RandAugment operations. ``v`` is a magnitude in [0, 1], ``sign`` is +1 or -1.
# The ranges follow the list of transformations in the FixMatch paper.
# --------------------------------------------------------------------------

def _identity(img, v, sign):
    return img


def _autocontrast(img, v, sign):
    return ImageOps.autocontrast(img)


def _equalize(img, v, sign):
    return ImageOps.equalize(img)


def _brightness(img, v, sign):
    return ImageEnhance.Brightness(img).enhance(0.05 + 0.90 * v)


def _color(img, v, sign):
    return ImageEnhance.Color(img).enhance(0.05 + 0.90 * v)


def _contrast(img, v, sign):
    return ImageEnhance.Contrast(img).enhance(0.05 + 0.90 * v)


def _sharpness(img, v, sign):
    return ImageEnhance.Sharpness(img).enhance(0.05 + 0.90 * v)


def _posterize(img, v, sign):
    return ImageOps.posterize(img, 4 + int(round(4 * v)))  # 4 to 8 bits


def _solarize(img, v, sign):
    return ImageOps.solarize(img, int(round(255 * v)))


def _rotate(img, v, sign):
    return img.rotate(sign * 30.0 * v, resample=Image.BILINEAR, fillcolor=FILL)


def _shear_x(img, v, sign):
    return img.transform(img.size, Image.AFFINE, (1, sign * 0.3 * v, 0, 0, 1, 0), Image.BILINEAR, fillcolor=FILL)


def _shear_y(img, v, sign):
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, sign * 0.3 * v, 1, 0), Image.BILINEAR, fillcolor=FILL)


def _translate_x(img, v, sign):
    shift = sign * 0.3 * v * img.size[0]
    return img.transform(img.size, Image.AFFINE, (1, 0, shift, 0, 1, 0), Image.BILINEAR, fillcolor=FILL)


def _translate_y(img, v, sign):
    shift = sign * 0.3 * v * img.size[1]
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, shift), Image.BILINEAR, fillcolor=FILL)


RANDAUGMENT_OPS: dict[str, Callable] = {
    "identity": _identity,
    "autocontrast": _autocontrast,
    "equalize": _equalize,
    "brightness": _brightness,
    "color": _color,
    "contrast": _contrast,
    "sharpness": _sharpness,
    "posterize": _posterize,
    "solarize": _solarize,
    "rotate": _rotate,
    "shear_x": _shear_x,
    "shear_y": _shear_y,
    "translate_x": _translate_x,
    "translate_y": _translate_y,
}


def cutout(img: Image.Image, v: float, rng: random.Random | None = None) -> Image.Image:
    """Paint a grey square with a side of ``v`` times the shorter image side."""
    rng = rng or random
    width, height = img.size
    side = int(round(v * min(width, height)))
    if side <= 0:
        return img
    cx, cy = rng.uniform(0, width), rng.uniform(0, height)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(width, x0 + side)), int(min(height, y0 + side))
    img = img.copy()
    img.paste(FILL, (x0, y0, x1, y1))
    return img


class RandAugmentFixMatch:
    """RandAugment as used by FixMatch.

    ``num_ops`` operations are drawn at random and applied one after the other.
    Each gets its own magnitude, drawn uniformly, instead of one global
    magnitude. ``max_magnitude`` in (0, 1] scales the strength of every
    operation: 1 is the full range, smaller values are a weaker augmentation.

    With ``cutout`` a grey square of a random size, up to ``cutout_max`` of the
    shorter image side, is painted at the end.

    The random numbers come from Python's ``random`` module, which PyTorch
    seeds differently in every ``DataLoader`` worker. Pass ``rng`` for a
    reproducible sequence.
    """

    def __init__(
        self,
        num_ops: int = 2,
        max_magnitude: float = 1.0,
        cutout: bool = True,
        cutout_max: float = 0.5,
        rng: random.Random | None = None,
    ):
        if num_ops < 0:
            raise ValueError("num_ops must not be negative")
        if not 0 < max_magnitude <= 1:
            raise ValueError("max_magnitude must be in (0, 1]")
        self.num_ops = num_ops
        self.max_magnitude = max_magnitude
        self.cutout = cutout
        self.cutout_max = cutout_max
        self.rng = rng
        self._names = list(RANDAUGMENT_OPS)

    def __call__(self, img: Image.Image) -> Image.Image:
        rng = self.rng or random
        for _ in range(self.num_ops):
            name = rng.choice(self._names)
            v = rng.random() * self.max_magnitude
            sign = 1 if rng.random() < 0.5 else -1
            img = RANDAUGMENT_OPS[name](img, v, sign)
        if self.cutout:
            img = cutout(img, rng.random() * self.cutout_max, rng)
        return img

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(num_ops={self.num_ops}, max_magnitude={self.max_magnitude}, "
            f"cutout={self.cutout}, cutout_max={self.cutout_max})"
        )


# --------------------------------------------------------------------------
# Complete transforms
# --------------------------------------------------------------------------

def _to_tensor() -> list:
    return [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def weak_transform(size: int = 160, min_scale: float = 0.08) -> T.Compose:
    """Random resized crop and horizontal flip."""
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(min_scale, 1.0)),
            T.RandomHorizontalFlip(),
            *_to_tensor(),
        ]
    )


def strong_transform(
    size: int = 160,
    min_scale: float = 0.08,
    num_ops: int = 2,
    max_magnitude: float = 1.0,
    cutout: bool = True,
) -> T.Compose:
    """The weak transform followed by RandAugment and Cutout."""
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(min_scale, 1.0)),
            T.RandomHorizontalFlip(),
            RandAugmentFixMatch(num_ops=num_ops, max_magnitude=max_magnitude, cutout=cutout),
            *_to_tensor(),
        ]
    )


def eval_transform(size: int = 160, crop_ratio: float = 0.875) -> T.Compose:
    """Resize the shorter side to ``size / crop_ratio``, then centre crop."""
    return T.Compose(
        [
            T.Resize(int(round(size / crop_ratio))),
            T.CenterCrop(size),
            *_to_tensor(),
        ]
    )


class TwoViews:
    """Apply two transforms to the same image and return both results.

    The two views are augmented independently, crop and flip included.
    """

    def __init__(self, first: Callable, second: Callable):
        self.first = first
        self.second = second

    def __call__(self, img: Image.Image):
        return self.first(img), self.second(img)
