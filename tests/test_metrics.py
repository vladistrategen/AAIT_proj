from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ssl_imagenet.metrics import EvalAccumulator, PseudoLabelMeter
from ssl_imagenet.stats import mean_ci, paired_diff_ci, t_cdf, t_critical, wilson_interval


# ---------------------------------------------------------------- statistics

@pytest.mark.parametrize(
    "df, expected",
    [(1, 12.7062), (2, 4.3027), (3, 3.1824), (4, 2.7764), (9, 2.2622), (30, 2.0423), (1000, 1.9623)],
)
def test_t_critical_matches_the_tables(df, expected):
    assert t_critical(df, 0.95) == pytest.approx(expected, abs=5e-4)


def test_t_critical_other_levels_and_cdf():
    assert t_critical(2, 0.99) == pytest.approx(9.9248, abs=5e-4)
    assert t_critical(10, 0.90) == pytest.approx(1.8125, abs=5e-4)
    assert t_cdf(0.0, 5) == pytest.approx(0.5)
    assert t_cdf(-2.0, 5) == pytest.approx(1 - t_cdf(2.0, 5))


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.40383, 0.59617), abs=1e-5)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.2
    assert all(math.isnan(v) for v in wilson_interval(0, 0))
    # 50,000 validation images: about +/- 0.4 points around 70%.
    lo, hi = wilson_interval(35_000, 50_000)
    assert hi - lo == pytest.approx(0.00803, abs=1e-4)


def test_mean_ci_over_three_seeds():
    ci = mean_ci([0.70, 0.72, 0.71])
    assert ci["mean"] == pytest.approx(0.71)
    assert ci["std"] == pytest.approx(0.01)
    assert ci["half_width"] == pytest.approx(4.3027 * 0.01 / math.sqrt(3), rel=1e-4)
    assert ci["lo"] < ci["mean"] < ci["hi"]
    single = mean_ci([0.5])
    assert single["mean"] == 0.5 and math.isnan(single["half_width"])
    with pytest.raises(ValueError):
        mean_ci([])


def test_paired_difference():
    clear = paired_diff_ci([0.60, 0.62, 0.61], [0.50, 0.52, 0.505])
    assert clear["mean"] == pytest.approx(0.1016667, rel=1e-5) and clear["significant"]
    unclear = paired_diff_ci([0.60, 0.50, 0.55], [0.55, 0.56, 0.54])
    assert not unclear["significant"]
    with pytest.raises(ValueError):
        paired_diff_ci([1.0], [1.0, 2.0])


# ---------------------------------------------------------------- accuracy

def _brute_force(logits: np.ndarray, targets: np.ndarray, num_classes: int):
    order = np.argsort(-logits, axis=1, kind="stable")
    total = np.zeros(num_classes, int)
    top1 = np.zeros(num_classes, int)
    top5 = np.zeros(num_classes, int)
    confusion = np.zeros((num_classes, num_classes), int)
    for row, target in zip(order, targets):
        total[target] += 1
        top1[target] += int(row[0] == target)
        top5[target] += int(target in row[:5])
        confusion[target, row[0]] += 1
    return total, top1, top5, confusion


def test_accumulator_matches_brute_force():
    generator = torch.Generator().manual_seed(0)
    num_classes, n = 12, 500
    logits = torch.randn(n, num_classes, generator=generator)
    targets = torch.randint(0, num_classes, (n,), generator=generator)
    logits[torch.arange(n), targets] += 1.0  # better than chance

    accumulator = EvalAccumulator(num_classes)
    for start in range(0, n, 64):  # uneven last batch
        accumulator.update(logits[start:start + 64], targets[start:start + 64])
    result = accumulator.result()

    total, top1, top5, confusion = _brute_force(logits.numpy(), targets.numpy(), num_classes)
    assert np.array_equal(result.per_class_total, total)
    assert np.array_equal(result.per_class_top1, top1)
    assert np.array_equal(result.per_class_top5, top5)
    assert np.array_equal(result.confusion, confusion)
    assert result.n == n
    assert result.top1 == pytest.approx(top1.sum() / n)
    assert result.top5 == pytest.approx(top5.sum() / n)
    assert result.top1 < result.top5 <= 1.0
    lo, hi = result.top1_ci()
    assert lo < result.top1 < hi


def test_accumulator_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        EvalAccumulator(5).update(torch.zeros(3, 4), torch.zeros(3, dtype=torch.long))


def _result_from(predictions, targets, num_classes):
    logits = torch.full((len(targets), num_classes), -10.0)
    logits[torch.arange(len(targets)), torch.tensor(predictions)] = 10.0
    accumulator = EvalAccumulator(num_classes)
    accumulator.update(logits, torch.tensor(targets))
    return accumulator.result()


def test_per_class_errors_worst_classes_and_confusions():
    #          class 0: 3 right, 1 taken for class 1 | class 1: always taken for class 0 | class 2: right
    targets = [0, 0, 0, 0, 1, 1, 2, 2]
    predicted = [0, 0, 0, 1, 0, 0, 2, 2]
    result = _result_from(predicted, targets, num_classes=4)

    error = result.per_class_error(1)
    assert error[:3].tolist() == [0.25, 1.0, 0.0]
    assert math.isnan(error[3])  # no images of class 3

    worst = result.worst_classes(2)
    assert [entry["index"] for entry in worst] == [1, 0]
    assert worst[0] == {"index": 1, "n": 2, "top1_error": 1.0}

    assert result.top_confusions(5) == [
        {"true": 1, "predicted": 0, "count": 2},
        {"true": 0, "predicted": 1, "count": 1},
    ]
    summary = result.summary()
    assert summary["top1"] == pytest.approx(5 / 8)
    assert summary["classes_with_zero_top1"] == 1
    assert summary["mean_per_class_top1"] == pytest.approx((0.75 + 0.0 + 1.0) / 3)


def test_group_error_rates():
    targets = [0, 0, 0, 0, 1, 1, 2, 2]
    predicted = [0, 0, 0, 1, 0, 0, 2, 3]
    result = _result_from(predicted, targets, num_classes=4)
    groups = result.group_error_rates(["dog", "dog", "bird", "bird"])
    assert groups["dog"]["num_classes"] == 2 and groups["dog"]["n"] == 6
    assert groups["dog"]["top1_error"] == pytest.approx(3 / 6)
    assert groups["dog"]["within_group_confusion"] == pytest.approx(3 / 6)  # every dog error is another dog
    assert groups["bird"]["top1_error"] == pytest.approx(1 / 2)
    assert groups["bird"]["within_group_confusion"] == pytest.approx(1 / 2)
    with pytest.raises(ValueError):
        result.group_error_rates(["dog"])


# ---------------------------------------------------------------- pseudo-labels

def test_pseudo_label_meter():
    meter = PseudoLabelMeter(num_classes=4, threshold=0.9)
    max_probs = torch.tensor([0.99, 0.95, 0.50, 0.92, 0.10, 0.97])
    pseudo = torch.tensor([0, 0, 1, 2, 3, 0])
    hidden = torch.tensor([0, 1, 1, 2, 0, 0])
    meter.update(max_probs[:4], pseudo[:4], hidden[:4])
    meter.update(max_probs[4:], pseudo[4:], hidden[4:])
    summary = meter.summary()
    assert summary["n"] == 6
    assert summary["share_above_threshold"] == pytest.approx(4 / 6)
    assert summary["pseudo_label_accuracy"] == pytest.approx(3 / 4)
    assert summary["accuracy_before_threshold"] == pytest.approx(4 / 6)
    assert summary["classes_without_pseudo_labels"] == 2  # classes 1 and 3 never pass
    assert summary["largest_class_share"] == pytest.approx(3 / 4)
    assert meter.selected_per_class.tolist() == [3, 0, 1, 0]
    assert meter.correct_per_class.tolist() == [2, 0, 1, 0]

    meter.reset()
    assert meter.summary()["n"] == 0 and math.isnan(meter.summary()["share_above_threshold"])
