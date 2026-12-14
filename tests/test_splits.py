from __future__ import annotations

import random
from collections import Counter

import pytest

from conftest import DEV_PER_CLASS, LABEL_PCTS, NUM_CLASSES, SEEDS, TRAIN_PER_CLASS, VAL_PER_CLASS
from ssl_imagenet.fake import make_fake_imagenet
from ssl_imagenet.split_report import format_report, report_splits
from ssl_imagenet.splits import (
    SplitStore,
    balanced_quotas,
    budget_for,
    build_splits,
    class_balance,
    pct_tag,
    read_file_list,
    scan_class_folders,
    scan_val,
    verify_splits,
    write_file_list,
    write_splits,
)


# ---------------------------------------------------------------- quotas

def test_pct_tag():
    assert [pct_tag(p) for p in (0.1, 1, 10, 100, 0.01)] == ["0.1pct", "1pct", "10pct", "100pct", "0.01pct"]
    with pytest.raises(ValueError):
        pct_tag(0)
    with pytest.raises(ValueError):
        pct_tag(101)


def test_balanced_quotas_even_split_with_leftover():
    quotas = balanced_quotas(11, [10, 10, 10, 10], rank=[2, 0, 3, 1])
    assert quotas == [3, 2, 3, 3]  # 2 each, the 3 left over go to classes 2, 0 and 3


def test_balanced_quotas_small_class_passes_its_share_on():
    quotas = balanced_quotas(20, [1, 50, 50], rank=[0, 1, 2])
    assert quotas == [1, 10, 9]
    assert sum(quotas) == 20


def test_balanced_quotas_budget_below_number_of_classes():
    assert balanced_quotas(2, [5, 5, 5, 5], rank=[3, 1, 0, 2]) == [0, 1, 0, 1]


def test_balanced_quotas_rejects_bad_input():
    with pytest.raises(ValueError):
        balanced_quotas(100, [5, 5], rank=[0, 1])
    with pytest.raises(ValueError):
        balanced_quotas(3, [5, 5], rank=[0, 0])


def test_balanced_quotas_grow_with_the_budget():
    rng = random.Random(0)
    for _ in range(200):
        size = rng.randint(1, 12)
        capacities = [rng.randint(0, 9) for _ in range(size)]
        rank = list(range(size))
        rng.shuffle(rank)
        previous = [0] * size
        for budget in range(sum(capacities) + 1):
            quotas = balanced_quotas(budget, capacities, rank)
            assert sum(quotas) == budget
            assert all(q <= c for q, c in zip(quotas, capacities))
            assert all(q >= p for q, p in zip(quotas, previous)), "quotas must never shrink"
            open_quotas = [q for q, c in zip(quotas, capacities) if q < c]
            assert not open_quotas or max(open_quotas) - min(open_quotas) <= 1
            previous = quotas


# ---------------------------------------------------------------- building

def _listing(sizes):
    classes = [f"n{index:08d}" for index in range(len(sizes))]
    samples = [(f"{wnid}/{wnid}_{item}.JPEG", index) for index, wnid in enumerate(classes) for item in range(sizes[index])]
    return classes, samples


def test_nested_balanced_and_separate_from_dev():
    classes, samples = _listing([40] * 10)
    splits = build_splits(classes, samples, label_pcts=(1, 5, 25), seeds=(0, 1), dev_per_class=4)
    dev = {path for path, _ in splits.dev}
    assert Counter(label for _, label in splits.dev) == {index: 4 for index in range(10)}
    for seed in (0, 1):
        small, mid, large = (set(splits.labelled[seed][p]) for p in (1, 5, 25))
        assert small < mid < large
        assert not {path for path, _ in large} & dev
        assert [len(small), len(mid), len(large)] == [4, 20, 100]
        counts = Counter(label for _, label in large)
        assert set(counts.values()) == {10}
    assert splits.labelled[0][25] != splits.labelled[1][25], "seeds must give different subsets"


def test_result_does_not_depend_on_listing_order():
    classes, samples = _listing([25, 31, 18, 40])
    shuffled = samples[:]
    random.Random(3).shuffle(shuffled)
    a = build_splits(classes, samples, label_pcts=(5, 30), seeds=(0,), dev_per_class=2)
    b = build_splits(classes, shuffled, label_pcts=(5, 30), seeds=(0,), dev_per_class=2)
    assert a.dev == b.dev and a.labelled == b.labelled


def test_rejects_duplicates_and_too_small_classes():
    classes, samples = _listing([5, 5])
    with pytest.raises(ValueError):
        build_splits(classes, samples + samples[:1])
    with pytest.raises(ValueError):
        build_splits(classes, samples, dev_per_class=5)


def test_imagenet_scale_matches_the_proposal():
    """1,281,167 images in 1,000 classes: the sizes of the table in the proposal."""
    # 895 full classes of 1,300 images and 105 smaller ones, as in ImageNet-1K.
    sizes = [1300] * 895 + [1120 + (index % 7 - 3) * 50 + (1 if index < 67 else 0) for index in range(105)]
    assert 732 <= min(sizes) and max(sizes) == 1300
    classes, samples = _listing(sizes)
    assert len(samples) == 1_281_167

    splits = build_splits(classes, samples, seeds=(0,))
    assert len(splits.dev) == 10_000
    expected = {0.1: (1_281, {1, 2}), 1: (12_812, {12, 13}), 10: (128_117, {128, 129})}
    previous = set()
    for pct, (size, per_class) in expected.items():
        subset = splits.labelled[0][pct]
        assert len(subset) == size == budget_for(pct, len(samples))
        assert set(Counter(label for _, label in subset).values()) == per_class
        current = set(subset)
        assert previous <= current
        previous = current


# ---------------------------------------------------------------- files

def test_file_list_round_trip(tmp_path):
    samples = [("a/x 1.JPEG", 0), ("b/y.JPEG", 7)]
    write_file_list(tmp_path / "list.txt", samples)
    assert (tmp_path / "list.txt").read_bytes() == b"a/x 1.JPEG 0\nb/y.JPEG 7\n"
    paths, labels = read_file_list(tmp_path / "list.txt")
    assert list(zip(paths, labels)) == samples


def test_written_splits_verify(splits_dir):
    assert verify_splits(splits_dir) == []
    store = SplitStore(splits_dir)
    assert store.num_classes == NUM_CLASSES
    assert store.seeds == list(SEEDS)
    assert store.label_pcts == [float(p) for p in LABEL_PCTS]
    assert len(store.train()[0]) == NUM_CLASSES * TRAIN_PER_CLASS
    assert len(store.dev()[0]) == NUM_CLASSES * DEV_PER_CLASS
    assert len(store.val()[0]) == NUM_CLASSES * VAL_PER_CLASS


def test_write_refuses_to_overwrite(splits_dir, fake_imagenet):
    classes, samples = scan_class_folders(fake_imagenet[0])
    splits = build_splits(classes, samples, label_pcts=LABEL_PCTS, seeds=SEEDS, dev_per_class=DEV_PER_CLASS)
    with pytest.raises(FileExistsError):
        write_splits(splits, splits_dir)


def test_verify_detects_a_changed_file(fake_imagenet, tmp_path):
    classes, samples = scan_class_folders(fake_imagenet[0])
    write_splits(build_splits(classes, samples, label_pcts=(5, 20), seeds=(0,), dev_per_class=2), tmp_path)
    assert verify_splits(tmp_path) == []
    target = tmp_path / "seed0" / "labelled_5pct.txt"
    lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8", newline="\n")
    problems = verify_splits(tmp_path)
    assert problems and "labelled_5pct.txt" in problems[0]


def test_unlabelled_is_the_rest_of_the_training_set(splits_dir):
    store = SplitStore(splits_dir)
    train = set(store.train()[0])
    dev = set(store.dev()[0])
    truth = dict(zip(*store.train()))
    for pct in LABEL_PCTS:
        labelled = set(store.labelled(0, pct)[0])
        paths, hidden = store.unlabelled(0, pct)
        assert set(paths) == train - dev - labelled
        assert all(truth[path] == label for path, label in zip(paths, hidden))


def test_unlabelled_subsets_are_nested(splits_dir):
    store = SplitStore(splits_dir)
    full = set(store.unlabelled(0, 5)[0])
    ten = set(store.unlabelled(0, 5, unlabelled_pct=10)[0])
    thirty = set(store.unlabelled(0, 5, unlabelled_pct=30)[0])
    assert ten < thirty < full
    assert len(ten) == round(0.1 * len(full)) and len(thirty) == round(0.3 * len(full))


def test_full_labels_is_the_pool(splits_dir):
    store = SplitStore(splits_dir)
    paths, _ = store.labelled(0, 100)
    assert set(paths) == set(store.train()[0]) - set(store.dev()[0])
    with pytest.raises(ValueError):
        store.unlabelled(0, 100)
    with pytest.raises(KeyError):
        store.labelled(0, 3)
    with pytest.raises(KeyError):
        store.labelled(9, 5)


# ---------------------------------------------------------------- validation set, report

def test_flat_validation_folder_with_kaggle_csv(tmp_path):
    train_root, val_root = make_fake_imagenet(tmp_path, 3, 6, 2, size=32, flat_val=True)
    classes, _ = scan_class_folders(train_root)
    val = scan_val(val_root, classes, tmp_path / "LOC_val_solution.csv")
    assert len(val) == 6
    assert Counter(label for _, label in val) == {0: 2, 1: 2, 2: 2}
    assert all("/" not in path for path, _ in val)


def test_class_folder_validation_uses_training_indices(fake_imagenet):
    train_root, val_root = fake_imagenet
    classes, _ = scan_class_folders(train_root)
    val = scan_val(val_root, classes)
    assert all(path.split("/")[0] == classes[label] for path, label in val)


def test_class_balance_and_report(splits_dir):
    balance = class_balance([0, 0, 1, 3], num_classes=4)
    assert balance["num_images"] == 4
    assert (balance["min_per_class"], balance["max_per_class"], balance["empty_classes"]) == (0, 2, 1)
    assert balance["histogram"] == {"0": 1, "1": 2, "2": 1}

    report = report_splits(splits_dir)
    entry = report["splits"]["seed0/labelled_5pct.txt"]
    total = NUM_CLASSES * TRAIN_PER_CLASS
    assert entry["num_images"] == round(0.05 * total)
    assert entry["max_per_class"] - entry["min_per_class"] <= 1
    assert entry["num_unlabelled"] == total - NUM_CLASSES * DEV_PER_CLASS - entry["num_images"]
    assert "seed2/labelled_50pct.txt" in format_report(report)
