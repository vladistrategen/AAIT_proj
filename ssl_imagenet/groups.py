"""Groups of related classes, for per-group error rates.

A groups file is a CSV with one line for each class: ``wnid,group``. A header
line ``wnid,group`` is allowed. The package ships ``data/imagenet_groups.csv``
for ImageNet-1K, built from the WordNet hierarchy by
``tools/make_groups_from_wordnet.py``.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Sequence

DEFAULT_GROUPS_FILE = Path(__file__).parent / "data" / "imagenet_groups.csv"
UNGROUPED = "other"


def read_groups_file(path: str | os.PathLike) -> dict[str, str]:
    """Read a ``wnid,group`` CSV into a dictionary."""
    mapping: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 2:
                raise ValueError(f"{path}: expected 'wnid,group', got {row!r}")
            wnid, group = row[0].strip(), row[1].strip()
            if wnid == "wnid":
                continue  # header
            mapping[wnid] = group
    return mapping


def load_groups(classes: Sequence[str], path: str | os.PathLike | None = None) -> list[str] | None:
    """Group name of every class, in class-index order.

    With no ``path`` the packaged ImageNet-1K file is used, but only when it
    knows at least one of the classes; otherwise the result is ``None`` and
    the eval script skips the per-group table. A class that the file does not
    list goes to the group ``"other"``.
    """
    explicit = path is not None
    path = Path(path) if explicit else DEFAULT_GROUPS_FILE
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"groups file not found: {path}")
        return None
    mapping = read_groups_file(path)
    if not explicit and not any(wnid in mapping for wnid in classes):
        return None
    return [mapping.get(wnid, UNGROUPED) for wnid in classes]
