"""Datasets that read images from a file list.

* :class:`ImageListDataset` returns ``(image, label)``. It serves the labelled
  subset, the dev split and the validation set.
* :class:`UnlabelledDataset` returns ``(weak_view, strong_view, hidden_label,
  index)``. The hidden label is there to measure pseudo-label accuracy only.
"""

from __future__ import annotations

import os
from typing import Callable, Sequence

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


def load_image(path: str, draft_size: int | None = None) -> Image.Image:
    """Open an image as RGB.

    With ``draft_size`` a JPEG is decoded at a reduced resolution, the smallest
    one that still has both sides of at least ``draft_size`` pixels. Decoding
    is several times faster for large photos, at the cost of some detail in
    small crops.
    """
    with open(path, "rb") as fh:
        img = Image.open(fh)
        if draft_size and img.format == "JPEG":
            img.draft("RGB", (draft_size, draft_size))
        return img.convert("RGB")


class ImageListDataset(Dataset):
    """Images listed as paths relative to ``root``, with integer labels.

    The paths are kept in one NumPy byte array instead of a list of strings:
    1.28M Python strings are slow to send to worker processes and grow the
    memory of every worker.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        paths: Sequence[str],
        labels: Sequence[int],
        transform: Callable | None = None,
        draft_size: int | None = None,
    ):
        if len(paths) != len(labels):
            raise ValueError("paths and labels have different lengths")
        if len(paths) == 0:
            raise ValueError("the file list is empty")
        self.root = os.fspath(root)
        self._paths = np.array([p.encode("utf-8") for p in paths], dtype=np.bytes_)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self.draft_size = draft_size

    def __len__(self) -> int:
        return len(self.labels)

    def relative_path(self, index: int) -> str:
        """Path of an image as written in the file list."""
        return self._paths[index].decode("utf-8")

    def load(self, index: int) -> Image.Image:
        return load_image(os.path.join(self.root, self.relative_path(index)), self.draft_size)

    def __getitem__(self, index: int):
        img = self.load(index)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])


class UnlabelledDataset(ImageListDataset):
    """Two views of every unlabelled image.

    Returns ``(weak_view, strong_view, hidden_label, index)``. ``index`` is the
    position in this dataset; ``relative_path(index)`` gives the file, which is
    how failure examples are traced back to images.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        paths: Sequence[str],
        hidden_labels: Sequence[int],
        weak: Callable,
        strong: Callable,
        draft_size: int | None = None,
    ):
        super().__init__(root, paths, hidden_labels, transform=None, draft_size=draft_size)
        self.weak = weak
        self.strong = strong

    def __getitem__(self, index: int):
        img = self.load(index)
        return self.weak(img), self.strong(img), int(self.labels[index]), index
