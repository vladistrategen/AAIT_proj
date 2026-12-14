from __future__ import annotations

import itertools

import pytest
import torch

from conftest import DEV_PER_CLASS, NUM_CLASSES, VAL_PER_CLASS
from ssl_imagenet.datasets import ImageListDataset, UnlabelledDataset, load_image
from ssl_imagenet.loaders import DataConfig, InfiniteSampler, build_loaders, eval_loader, unlabelled_loader
from ssl_imagenet.splits import SplitStore
from ssl_imagenet.transforms import eval_transform, strong_transform, weak_transform


def _config(fake_imagenet, splits_dir, **overrides) -> DataConfig:
    train_root, val_root = fake_imagenet
    settings = dict(
        train_root=str(train_root),
        val_root=str(val_root),
        splits_dir=str(splits_dir),
        seed=0,
        label_pct=20,
        image_size=32,
        batch_size=4,
        mu=3,
        eval_batch_size=16,
        workers=0,
        pin_memory=False,
    )
    settings.update(overrides)
    return DataConfig(**settings)


def test_infinite_sampler_makes_full_shuffled_passes():
    sampler = InfiniteSampler(7, seed=3)
    first = list(itertools.islice(iter(sampler), 21))
    for start in (0, 7, 14):
        assert sorted(first[start:start + 7]) == list(range(7))
    assert first == list(itertools.islice(iter(InfiniteSampler(7, seed=3)), 21))
    assert first != list(itertools.islice(iter(InfiniteSampler(7, seed=4)), 21))
    with pytest.raises(ValueError):
        InfiniteSampler(0)


def test_image_list_dataset(fake_imagenet, splits_dir):
    store = SplitStore(splits_dir)
    paths, labels = store.dev()
    dataset = ImageListDataset(fake_imagenet[0], paths, labels, eval_transform(32))
    assert len(dataset) == NUM_CLASSES * DEV_PER_CLASS
    image, label = dataset[5]
    assert image.shape == (3, 32, 32) and label == labels[5]
    assert dataset.relative_path(5) == paths[5]
    with pytest.raises(ValueError):
        ImageListDataset(fake_imagenet[0], [], [])


def test_unlabelled_dataset_returns_two_views_hidden_label_and_index(fake_imagenet, splits_dir):
    store = SplitStore(splits_dir)
    paths, hidden = store.unlabelled(0, 20)
    dataset = UnlabelledDataset(fake_imagenet[0], paths, hidden, weak_transform(32), strong_transform(32))
    weak, strong, label, index = dataset[11]
    assert weak.shape == strong.shape == (3, 32, 32)
    assert not torch.equal(weak, strong)
    assert (label, index) == (hidden[11], 11)
    # The class folder in the path is the class of the hidden label.
    assert dataset.relative_path(11).split("/")[0] == store.classes[label]


def test_draft_decoding_keeps_the_requested_size(fake_imagenet, splits_dir):
    store = SplitStore(splits_dir)
    path = f"{fake_imagenet[0]}/{store.train()[0][0]}"
    full, reduced = load_image(path), load_image(path, draft_size=16)
    assert full.mode == reduced.mode == "RGB"
    assert min(reduced.size) >= 16 and reduced.size[0] <= full.size[0]


def test_loaders_shapes_and_infinite_iteration(fake_imagenet, splits_dir):
    cfg = _config(fake_imagenet, splits_dir)
    data = build_loaders(cfg)
    assert data.num_classes == NUM_CLASSES

    labelled_size = len(data.labelled.dataset)
    steps = labelled_size // cfg.batch_size + 3  # more than one pass over the labelled subset
    seen = 0
    for (x, y), (weak, strong, hidden, index) in itertools.islice(zip(data.labelled, data.unlabelled), steps):
        assert x.shape == (4, 3, 32, 32) and y.shape == (4,) and y.dtype == torch.int64
        assert weak.shape == strong.shape == (12, 3, 32, 32)
        assert hidden.shape == index.shape == (12,)
        assert torch.equal(hidden, torch.as_tensor(data.unlabelled.dataset.labels[index.numpy()]))
        seen += 1
    assert seen == steps

    dev_images = sum(len(y) for _, y in data.dev)
    val_images = sum(len(y) for _, y in data.val)
    assert (dev_images, val_images) == (NUM_CLASSES * DEV_PER_CLASS, NUM_CLASSES * VAL_PER_CLASS)


def test_labelled_and_unlabelled_loaders_do_not_share_images(fake_imagenet, splits_dir):
    data = build_loaders(_config(fake_imagenet, splits_dir))
    labelled = {data.labelled.dataset.relative_path(i) for i in range(len(data.labelled.dataset))}
    unlabelled = {data.unlabelled.dataset.relative_path(i) for i in range(len(data.unlabelled.dataset))}
    dev = {data.dev.dataset.relative_path(i) for i in range(len(data.dev.dataset))}
    assert not labelled & unlabelled and not labelled & dev and not unlabelled & dev


def test_baseline_and_upper_bound_configurations(fake_imagenet, splits_dir):
    baseline = build_loaders(_config(fake_imagenet, splits_dir, strong_labelled=True), with_unlabelled=False)
    assert baseline.unlabelled is None
    x, y = next(iter(baseline.labelled))
    assert x.shape == (4, 3, 32, 32)

    upper = build_loaders(_config(fake_imagenet, splits_dir, label_pct=100))
    assert upper.unlabelled is None
    store = SplitStore(splits_dir)
    assert len(upper.labelled.dataset) == len(store.train()[0]) - len(store.dev()[0])


def test_unlabelled_budget_ablation(fake_imagenet, splits_dir):
    full = unlabelled_loader(_config(fake_imagenet, splits_dir))
    third = unlabelled_loader(_config(fake_imagenet, splits_dir, unlabelled_pct=30))
    assert len(third.dataset) == round(0.3 * len(full.dataset))


def test_same_seed_gives_the_same_batches(fake_imagenet, splits_dir):
    def first_indices():
        loader = unlabelled_loader(_config(fake_imagenet, splits_dir))
        return [batch[3].tolist() for batch in itertools.islice(loader, 3)]

    assert first_indices() == first_indices()


def test_eval_loader_needs_a_known_split(fake_imagenet, splits_dir):
    with pytest.raises(ValueError):
        eval_loader(_config(fake_imagenet, splits_dir), "test")
    with pytest.raises(ValueError):
        eval_loader(_config(fake_imagenet, splits_dir, val_root=None), "val")


def test_loaders_work_with_worker_processes(fake_imagenet, splits_dir):
    """Worker processes are spawned on Windows, so everything must pickle."""
    data = build_loaders(_config(fake_imagenet, splits_dir, workers=2))
    (x, y), (weak, strong, hidden, index) = next(zip(data.labelled, data.unlabelled))
    assert x.shape == (4, 3, 32, 32) and weak.shape == (12, 3, 32, 32)
    assert sum(len(labels) for _, labels in data.dev) == NUM_CLASSES * DEV_PER_CLASS
