"""A tiny stand-in for ImageNet, to test the pipeline without the real data.

    python -m ssl_imagenet.fake --out fake_imagenet --classes 20 --train-per-class 60

Each class has its own colour, so a small model can learn the task in seconds.
The class folders use wnid-like names, so the same commands work on the fake
data and on ImageNet.
"""

from __future__ import annotations

import argparse
import colorsys
import os
import random
from pathlib import Path
from typing import Sequence

from PIL import Image


def _class_name(index: int) -> str:
    return f"n{90000000 + index:08d}"


def _make_image(rng: random.Random, hue: float, size: int) -> Image.Image:
    """Noise around a class colour, with a brighter block somewhere in the image."""
    width = size + rng.randrange(0, size // 2 + 1)
    height = size + rng.randrange(0, size // 2 + 1)
    red, green, blue = (int(255 * c) for c in colorsys.hsv_to_rgb(hue, 0.75, 0.55 + 0.25 * rng.random()))
    noise = Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))
    img = Image.blend(Image.new("RGB", (width, height), (red, green, blue)), noise, 0.25)
    block = Image.new("RGB", (width // 3, height // 3), (min(255, red + 60), min(255, green + 60), min(255, blue + 60)))
    img.paste(block, (rng.randrange(0, width - width // 3), rng.randrange(0, height - height // 3)))
    return img


def make_fake_imagenet(
    root: str | os.PathLike,
    num_classes: int = 10,
    train_per_class: int = 40,
    val_per_class: int = 5,
    size: int = 64,
    seed: int = 0,
    flat_val: bool = False,
) -> tuple[Path, Path]:
    """Write ``root/train/<class>/*.JPEG`` and ``root/val``. Returns both folders.

    With ``flat_val`` the validation images go in one folder and their labels
    in ``root/LOC_val_solution.csv``, like the Kaggle download of ImageNet.
    """
    rng = random.Random(seed)
    root = Path(root)
    train_root, val_root = root / "train", root / "val"
    val_rows = []
    for index in range(num_classes):
        wnid = _class_name(index)
        hue = index / num_classes
        (train_root / wnid).mkdir(parents=True, exist_ok=True)
        for item in range(train_per_class):
            _make_image(rng, hue, size).save(train_root / wnid / f"{wnid}_{item}.JPEG", quality=85)
        for item in range(val_per_class):
            name = f"ILSVRC2012_val_{index * val_per_class + item + 1:08d}"
            if flat_val:
                val_root.mkdir(parents=True, exist_ok=True)
                target = val_root / f"{name}.JPEG"
                val_rows.append(f"{name},{wnid} 1 2 3 4")
            else:
                (val_root / wnid).mkdir(parents=True, exist_ok=True)
                target = val_root / wnid / f"{name}.JPEG"
            _make_image(rng, hue, size).save(target, quality=85)
    if flat_val:
        with open(root / "LOC_val_solution.csv", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("ImageId,PredictionString\n")
            fh.writelines(f"{row}\n" for row in val_rows)
    return train_root, val_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_imagenet.fake",
        description="Write a tiny fake ImageNet for smoke tests.",
    )
    parser.add_argument("--out", default="fake_imagenet")
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--train-per-class", type=int, default=40)
    parser.add_argument("--val-per-class", type=int, default=5)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flat-val", action="store_true", help="flat validation folder plus LOC_val_solution.csv")
    args = parser.parse_args(argv)
    train_root, val_root = make_fake_imagenet(
        args.out, args.classes, args.train_per_class, args.val_per_class, args.size, args.seed, args.flat_val
    )
    print(f"train: {train_root}\nval:   {val_root}")


if __name__ == "__main__":
    main()
