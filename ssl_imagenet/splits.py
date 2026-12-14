"""Labelled / unlabelled / dev splits of ImageNet-1K, stored as file lists.

Files written by :func:`write_splits` (image paths are relative to the train
root, or to the val root for ``val.txt``)::

    splits/
      classes.txt                one wnid per line; line number = class index
      train.txt                  every training image: "<relpath> <class_idx>"
      dev.txt                    held-out labelled dev split, same for every seed
      val.txt                    official validation set (only with a val root)
      seed0/labelled_0.1pct.txt
      seed0/labelled_1pct.txt
      seed0/labelled_10pct.txt
      seed1/...
      manifest.json              settings, counts and sha256 of every file

The unlabelled set is not stored. It is always ``train - dev - labelled`` and
:class:`SplitStore` derives it on load.

How the subsets are drawn
-------------------------
Every random choice is a sort by ``sha256(tag, seed, name)``. The result
depends only on the file names, not on the listing order, the platform or the
version of any library, so the lists can be regenerated bit for bit.

* **Dev split.** The first ``dev_per_class`` images of each class in the
  ``dev`` order. It does not depend on the subset seed.
* **Labelled subsets.** For a seed, the remaining images of each class are put
  in a fixed order and the classes are ranked. A subset of ``p`` percent has a
  budget of ``round(p / 100 * num_train)`` images, split over the classes as
  evenly as possible (see :func:`balanced_quotas`), and takes the first images
  of each class. Because a larger budget only continues the same hand-out,
  0.1% is inside 1%, which is inside 10%.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

IMG_EXTENSIONS = (".jpeg", ".jpg", ".png", ".bmp", ".webp")
MANIFEST_NAME = "manifest.json"
FORMAT_VERSION = 1

Sample = tuple[str, int]  # (path relative to the image root, class index)


# --------------------------------------------------------------------------
# Naming
# --------------------------------------------------------------------------

def pct_tag(pct: float) -> str:
    """``0.1 -> '0.1pct'``, ``1 -> '1pct'``, ``10 -> '10pct'``."""
    if not 0 < pct <= 100:
        raise ValueError(f"a percentage must be in (0, 100], got {pct}")
    return f"{pct:g}pct"


def labelled_name(seed: int, pct: float) -> str:
    """File name of a labelled subset, relative to the splits directory."""
    return f"seed{seed}/labelled_{pct_tag(pct)}.txt"


def budget_for(pct: float, num_train: int) -> int:
    """Number of labelled images in a subset of ``pct`` percent."""
    return int(math.floor(pct / 100.0 * num_train + 0.5))


# --------------------------------------------------------------------------
# Deterministic ordering
# --------------------------------------------------------------------------

def _digest(*parts: object) -> bytes:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()


def hash_order(names: Iterable[str], *salt: object) -> list[str]:
    """Return ``names`` in a pseudo-random order that depends only on ``salt``."""
    return sorted(names, key=lambda name: (_digest(*salt, name), name))


def balanced_quotas(budget: int, capacities: Sequence[int], rank: Sequence[int]) -> list[int]:
    """Split ``budget`` images over classes as evenly as possible.

    Every class gets the same number of images; what is left over goes one
    image each to the first classes in ``rank``. A class with fewer images than
    its share gives all it has and the rest is shared among the others.

    The quotas never decrease when the budget grows, which is what makes the
    labelled subsets nested.

    Args:
        budget: total number of images to hand out.
        capacities: number of available images in each class.
        rank: a permutation of the class indices, used for the leftover.
    """
    if budget < 0:
        raise ValueError("the budget must not be negative")
    if sorted(rank) != list(range(len(capacities))):
        raise ValueError("rank must be a permutation of the class indices")
    if budget > sum(capacities):
        raise ValueError(f"budget {budget} is larger than the {sum(capacities)} available images")

    # Largest level L such that giving min(capacity, L) to every class fits.
    lo, hi = 0, max(capacities, default=0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(c, mid) for c in capacities) <= budget:
            lo = mid
        else:
            hi = mid - 1
    level = lo
    quotas = [min(c, level) for c in capacities]
    leftover = budget - sum(quotas)
    for cls in rank:
        if leftover == 0:
            break
        if capacities[cls] > level:
            quotas[cls] += 1
            leftover -= 1
    assert leftover == 0
    return quotas


# --------------------------------------------------------------------------
# Scanning the dataset
# --------------------------------------------------------------------------

def scan_class_folders(root: str | os.PathLike) -> tuple[list[str], list[Sample]]:
    """List a ``root/<wnid>/<image>`` tree.

    Returns the sorted class names and the samples sorted by path. Paths use
    forward slashes on every platform.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"image root not found: {root}")
    classes = sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
    if not classes:
        raise FileNotFoundError(f"no class folders in {root}")
    samples: list[Sample] = []
    for index, wnid in enumerate(classes):
        names = sorted(
            entry.name
            for entry in os.scandir(root / wnid)
            if entry.is_file() and entry.name.lower().endswith(IMG_EXTENSIONS)
        )
        if not names:
            raise FileNotFoundError(f"class folder without images: {root / wnid}")
        samples.extend((f"{wnid}/{name}", index) for name in names)
    return classes, samples


def scan_val(
    val_root: str | os.PathLike,
    classes: Sequence[str],
    labels_file: str | os.PathLike | None = None,
) -> list[Sample]:
    """List the validation set with the class indices of the training set.

    Two layouts are supported:

    * class folders (``val/<wnid>/<image>``), with no ``labels_file``;
    * a flat folder plus ``labels_file``. The file is either the Kaggle
      ``LOC_val_solution.csv`` (``ImageId,PredictionString``, where the first
      token of the prediction string is the wnid) or plain text with
      ``<file name> <wnid>`` on each line.
    """
    val_root = Path(val_root)
    class_index = {wnid: i for i, wnid in enumerate(classes)}
    if labels_file is None:
        val_classes, samples = scan_class_folders(val_root)
        unknown = [w for w in val_classes if w not in class_index]
        if unknown:
            raise ValueError(f"validation classes missing from the training set: {unknown[:5]}")
        return [(path, class_index[val_classes[label]]) for path, label in samples]

    on_disk = {
        entry.name
        for entry in os.scandir(val_root)
        if entry.is_file() and entry.name.lower().endswith(IMG_EXTENSIONS)
    }
    by_stem = {Path(name).stem: name for name in on_disk}
    samples = []
    with open(labels_file, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            if "," in line:
                image_id, _, prediction = line.partition(",")
                if image_id == "ImageId":
                    continue  # header
                wnid = prediction.split()[0]
            else:
                image_id, wnid = line.split()[:2]
            name = image_id if image_id in on_disk else by_stem.get(Path(image_id).stem)
            if name is None:
                raise FileNotFoundError(f"{labels_file}:{line_no}: no image for {image_id!r} in {val_root}")
            if wnid not in class_index:
                raise ValueError(f"{labels_file}:{line_no}: unknown class {wnid!r}")
            samples.append((name, class_index[wnid]))
    return sorted(samples)


# --------------------------------------------------------------------------
# Building the splits
# --------------------------------------------------------------------------

@dataclass
class Splits:
    """The result of :func:`build_splits`, before it is written to disk."""

    classes: list[str]
    train: list[Sample]
    dev: list[Sample]
    labelled: dict[int, dict[float, list[Sample]]]  # seed -> percent -> samples
    label_pcts: list[float]
    seeds: list[int]
    dev_per_class: int
    dev_seed: int
    val: list[Sample] | None = None
    budgets: dict[float, int] = field(default_factory=dict)


def _by_class(samples: Iterable[Sample], num_classes: int) -> list[list[str]]:
    groups: list[list[str]] = [[] for _ in range(num_classes)]
    for path, label in samples:
        groups[label].append(path)
    return groups


def build_splits(
    classes: Sequence[str],
    samples: Sequence[Sample],
    *,
    label_pcts: Sequence[float] = (0.1, 1, 10),
    seeds: Sequence[int] = (0, 1, 2),
    dev_per_class: int = 10,
    dev_seed: int = 0,
    val: Sequence[Sample] | None = None,
) -> Splits:
    """Draw the dev split and the nested labelled subsets.

    Args:
        classes: class names; the position is the class index.
        samples: every training image as ``(relative path, class index)``.
        label_pcts: sizes of the labelled subsets, in percent of the training set.
        seeds: one family of nested subsets is drawn for each seed.
        dev_per_class: labelled images held out of every class for model selection.
        dev_seed: seed of the dev split; the dev split is shared by all seeds.
        val: optional validation samples, passed through unchanged.
    """
    num_classes = len(classes)
    label_pcts = sorted(float(p) for p in label_pcts)
    if len(set(label_pcts)) != len(label_pcts):
        raise ValueError("label_pcts contains a value twice")
    for pct in label_pcts:
        pct_tag(pct)  # validates the range
    if len({path for path, _ in samples}) != len(samples):
        raise ValueError("the training list contains a path twice")
    if dev_per_class < 0:
        raise ValueError("dev_per_class must not be negative")

    per_class = _by_class(samples, num_classes)
    dev: list[Sample] = []
    pool: list[list[str]] = []
    for index, paths in enumerate(per_class):
        if len(paths) <= dev_per_class:
            raise ValueError(
                f"class {classes[index]} has {len(paths)} images, "
                f"not enough to hold out {dev_per_class} for the dev split"
            )
        ordered = hash_order(paths, "dev", dev_seed)
        dev.extend((path, index) for path in ordered[:dev_per_class])
        pool.append(ordered[dev_per_class:])

    capacities = [len(paths) for paths in pool]
    budgets = {pct: budget_for(pct, len(samples)) for pct in label_pcts}
    labelled: dict[int, dict[float, list[Sample]]] = {}
    for seed in seeds:
        order = [hash_order(paths, "labelled", seed) for paths in pool]
        ranked = hash_order(classes, "class-rank", seed)
        position = {wnid: i for i, wnid in enumerate(classes)}
        rank = [position[wnid] for wnid in ranked]
        labelled[seed] = {}
        for pct in label_pcts:
            quotas = balanced_quotas(budgets[pct], capacities, rank)
            subset = [(path, index) for index in range(num_classes) for path in order[index][: quotas[index]]]
            labelled[seed][pct] = sorted(subset)

    return Splits(
        classes=list(classes),
        train=sorted(samples),
        dev=sorted(dev),
        labelled=labelled,
        label_pcts=label_pcts,
        seeds=list(seeds),
        dev_per_class=dev_per_class,
        dev_seed=dev_seed,
        val=sorted(val) if val is not None else None,
        budgets=budgets,
    )


# --------------------------------------------------------------------------
# File lists
# --------------------------------------------------------------------------

def write_file_list(path: str | os.PathLike, samples: Iterable[Sample]) -> None:
    """Write ``<relpath> <class_idx>`` lines with ``\\n`` endings on every platform."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rel, label in samples:
            fh.write(f"{rel} {label}\n")


def read_file_list(path: str | os.PathLike) -> tuple[list[str], list[int]]:
    """Read a file list back as parallel lists of paths and class indices."""
    paths: list[str] = []
    labels: list[int] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, _, label = line.rpartition(" ")
            paths.append(rel)
            labels.append(int(label))
    return paths, labels


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_splits(splits: Splits, out_dir: str | os.PathLike, *, force: bool = False) -> Path:
    """Write the file lists and the manifest. Returns the manifest path.

    An existing manifest is never overwritten unless ``force`` is set: the
    lists are the reference for every run of the project.
    """
    out_dir = Path(out_dir)
    manifest_path = out_dir / MANIFEST_NAME
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} already exists; pass force=True (--force) to overwrite the splits")
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, int] = {}

    def emit(name: str, samples: Sequence[Sample]) -> None:
        write_file_list(out_dir / name, samples)
        files[name] = len(samples)

    with open(out_dir / "classes.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(f"{wnid}\n" for wnid in splits.classes)
    emit("train.txt", splits.train)
    emit("dev.txt", splits.dev)
    if splits.val is not None:
        emit("val.txt", splits.val)
    for seed in splits.seeds:
        for pct in splits.label_pcts:
            emit(labelled_name(seed, pct), splits.labelled[seed][pct])

    manifest = {
        "format_version": FORMAT_VERSION,
        "num_classes": len(splits.classes),
        "num_train": len(splits.train),
        "label_pcts": splits.label_pcts,
        "seeds": splits.seeds,
        "dev_per_class": splits.dev_per_class,
        "dev_seed": splits.dev_seed,
        "budgets": {pct_tag(pct): n for pct, n in splits.budgets.items()},
        "files": {
            name: {"num_images": count, "sha256": sha256_file(out_dir / name)}
            for name, count in sorted(files.items())
        },
    }
    manifest["files"]["classes.txt"] = {
        "num_classes": len(splits.classes),
        "sha256": sha256_file(out_dir / "classes.txt"),
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return manifest_path


# --------------------------------------------------------------------------
# Reading the splits
# --------------------------------------------------------------------------

class SplitStore:
    """Read access to a splits directory.

    Every method returns ``(paths, labels)``. For the unlabelled set the labels
    are the *hidden* labels: use them to measure pseudo-label accuracy, never
    to train.
    """

    def __init__(self, splits_dir: str | os.PathLike):
        self.dir = Path(splits_dir)
        manifest_path = self.dir / MANIFEST_NAME
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found; create the splits with `python -m ssl_imagenet.make_splits`"
            )
        with open(manifest_path, "r", encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        if self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported splits format: {self.manifest.get('format_version')}")
        with open(self.dir / "classes.txt", "r", encoding="utf-8") as fh:
            self.classes = [line.strip() for line in fh if line.strip()]
        self._cache: dict[str, tuple[list[str], list[int]]] = {}

    # -- basic properties ---------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def seeds(self) -> list[int]:
        return list(self.manifest["seeds"])

    @property
    def label_pcts(self) -> list[float]:
        return [float(p) for p in self.manifest["label_pcts"]]

    @property
    def has_val(self) -> bool:
        return "val.txt" in self.manifest["files"]

    def _read(self, name: str) -> tuple[list[str], list[int]]:
        if name not in self._cache:
            path = self.dir / name
            if not path.exists():
                raise FileNotFoundError(f"split file not found: {path}")
            self._cache[name] = read_file_list(path)
        return self._cache[name]

    # -- splits -------------------------------------------------------------
    def train(self) -> tuple[list[str], list[int]]:
        """Every training image, including the dev split."""
        return self._read("train.txt")

    def dev(self) -> tuple[list[str], list[int]]:
        """Labelled dev split (paths relative to the train root)."""
        return self._read("dev.txt")

    def val(self) -> tuple[list[str], list[int]]:
        """Official validation set (paths relative to the val root)."""
        if not self.has_val:
            raise FileNotFoundError("the splits were created without a validation root (no val.txt)")
        return self._read("val.txt")

    def pool(self) -> tuple[list[str], list[int]]:
        """Training images that are not in the dev split."""
        dev = set(self.dev()[0])
        paths, labels = self.train()
        keep = [i for i, path in enumerate(paths) if path not in dev]
        return [paths[i] for i in keep], [labels[i] for i in keep]

    def labelled(self, seed: int, label_pct: float) -> tuple[list[str], list[int]]:
        """Labelled subset. ``label_pct=100`` is the whole pool (upper-bound run)."""
        if float(label_pct) == 100.0:
            return self.pool()
        if seed not in self.seeds:
            raise KeyError(f"no splits for seed {seed}; available seeds: {self.seeds}")
        if float(label_pct) not in self.label_pcts:
            raise KeyError(f"no {label_pct}% subset; available: {self.label_pcts} and 100")
        return self._read(labelled_name(seed, label_pct))

    def unlabelled(
        self, seed: int, label_pct: float, unlabelled_pct: float = 100.0
    ) -> tuple[list[str], list[int]]:
        """Unlabelled set: ``train - dev - labelled(seed, label_pct)``.

        ``unlabelled_pct`` below 100 keeps that share of the set, for the
        "more data" budget ablation. The reduced sets are nested: 10% is inside
        30%, which is inside 100%.
        """
        if float(label_pct) == 100.0:
            raise ValueError("with 100% of the labels there is no unlabelled set")
        exclude = set(self.dev()[0]) | set(self.labelled(seed, label_pct)[0])
        paths, labels = self.train()
        hidden = {path: label for path, label in zip(paths, labels) if path not in exclude}
        if float(unlabelled_pct) < 100.0:
            pct_tag(unlabelled_pct)
            keep = int(math.floor(unlabelled_pct / 100.0 * len(hidden) + 0.5))
            chosen = sorted(hash_order(hidden, "unlabelled", seed)[:keep])
        else:
            chosen = sorted(hidden)
        return chosen, [hidden[path] for path in chosen]


# --------------------------------------------------------------------------
# Checks and class balance
# --------------------------------------------------------------------------

def class_balance(labels: Iterable[int], num_classes: int) -> dict:
    """Per-class image counts of one split, summarised.

    ``histogram`` maps a per-class count to the number of classes that have it.
    """
    counts = Counter(labels)
    per_class = [counts.get(index, 0) for index in range(num_classes)]
    total = sum(per_class)
    mean = total / num_classes if num_classes else 0.0
    variance = sum((c - mean) ** 2 for c in per_class) / num_classes if num_classes else 0.0
    ordered = sorted(per_class)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "num_images": total,
        "num_classes": num_classes,
        "min_per_class": min(per_class, default=0),
        "max_per_class": max(per_class, default=0),
        "mean_per_class": mean,
        "median_per_class": median,
        "std_per_class": math.sqrt(variance),
        "empty_classes": sum(1 for c in per_class if c == 0),
        "histogram": {str(count): n for count, n in sorted(Counter(per_class).items())},
    }


def verify_splits(splits_dir: str | os.PathLike) -> list[str]:
    """Check a splits directory. Returns a list of problems; empty means valid.

    Checks: file hashes against the manifest, no duplicates, every image in
    ``train.txt`` with the same label, the dev split size per class and its
    separation from the labelled subsets, the subset sizes, the nesting of the
    subsets, and the class balance of each subset.
    """
    problems: list[str] = []
    store = SplitStore(splits_dir)
    manifest = store.manifest

    for name, info in manifest["files"].items():
        path = store.dir / name
        if not path.exists():
            problems.append(f"{name}: file is missing")
        elif sha256_file(path) != info["sha256"]:
            problems.append(f"{name}: content does not match the manifest (sha256)")
    if problems:
        return problems

    train_paths, train_labels = store.train()
    truth = dict(zip(train_paths, train_labels))
    if len(truth) != len(train_paths):
        problems.append("train.txt: a path is listed twice")
    if len(train_paths) != manifest["num_train"]:
        problems.append("train.txt: size differs from the manifest")

    def check_subset(name: str, paths: list[str], labels: list[int]) -> None:
        if len(set(paths)) != len(paths):
            problems.append(f"{name}: a path is listed twice")
        wrong = sum(1 for path, label in zip(paths, labels) if truth.get(path) != label)
        if wrong:
            problems.append(f"{name}: {wrong} entries are not in train.txt with the same label")

    dev_paths, dev_labels = store.dev()
    check_subset("dev.txt", dev_paths, dev_labels)
    dev_counts = Counter(dev_labels)
    expected = manifest["dev_per_class"]
    if any(dev_counts.get(i, 0) != expected for i in range(store.num_classes)):
        problems.append(f"dev.txt: not every class has {expected} images")
    dev_set = set(dev_paths)

    pool_counts = Counter(train_labels)
    for label in dev_labels:
        pool_counts[label] -= 1

    for seed in store.seeds:
        previous: set[str] | None = None
        previous_name = ""
        for pct in store.label_pcts:
            name = labelled_name(seed, pct)
            paths, labels = store.labelled(seed, pct)
            check_subset(name, paths, labels)
            current = set(paths)
            if current & dev_set:
                problems.append(f"{name}: overlaps the dev split")
            if len(paths) != budget_for(pct, len(train_paths)):
                problems.append(f"{name}: has {len(paths)} images, expected {budget_for(pct, len(train_paths))}")
            if previous is not None and not previous <= current:
                problems.append(f"{name}: does not contain {previous_name}")
            counts = Counter(labels)
            # Classes that still have images left must be within 1 of each other.
            open_counts = [counts.get(i, 0) for i in range(store.num_classes) if counts.get(i, 0) < pool_counts[i]]
            if open_counts and max(open_counts) - min(open_counts) > 1:
                problems.append(f"{name}: per-class counts differ by more than 1")
            previous, previous_name = current, name
    return problems
