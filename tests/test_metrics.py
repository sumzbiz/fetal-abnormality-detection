"""Picture-weighted metrics and the case-level bootstrap."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from fetalscan.metrics import (
    binary_rates,
    classification_summary,
    cluster_bootstrap,
    confusion,
    expected_calibration_error,
    softmax,
    weighted_auc,
)


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    logits = np.array([[2.0, 0.0, -1.0]])
    p1 = softmax(logits)
    p3 = softmax(logits, temperature=3.0)
    assert np.allclose(p1.sum(1), 1) and np.allclose(p3.sum(1), 1)
    assert p3.max() < p1.max()


def test_weights_count_each_picture_once():
    # Picture A (class 0) has three copies, picture B (class 1) one; the model gets A wrong.
    y = np.array([0, 0, 0, 1])
    yhat = np.array([1, 1, 1, 1])
    w = np.array([1 / 3, 1 / 3, 1 / 3, 1.0])
    s = classification_summary(y, yhat, w, 2)
    assert s["accuracy"] == pytest.approx(0.5)
    assert confusion(y, yhat, w, 2).sum() == pytest.approx(2.0)


def test_macro_f1_uses_only_classes_present():
    y = np.array([0, 1, 1])
    yhat = np.array([0, 1, 1])
    s = classification_summary(y, yhat, np.ones(3), 4)
    assert s["macro_f1"] == pytest.approx(1.0)
    assert s["classes_in_macro_f1"] == [0, 1]


def test_binary_rates():
    abnormal = np.array([True, True, False, False])
    flagged = np.array([True, False, False, True])
    r = binary_rates(abnormal, flagged, np.ones(4))
    assert r["sensitivity"] == pytest.approx(0.5)
    assert r["specificity"] == pytest.approx(0.5)


def test_perfect_scores_give_auc_one():
    assert weighted_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), np.ones(4)) == 1.0


def test_calibrated_predictions_have_small_ece():
    rng = np.random.default_rng(0)
    n = 20000
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.uniform(size=n) < conf
    probs = np.stack([conf, 1 - conf], axis=1)
    y = np.where(correct, 0, 1)
    ece, diagram = expected_calibration_error(probs, y, np.ones(n), bins=10)
    assert ece < 0.02
    assert len(diagram["accuracy"]) == len(diagram["confidence"])


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(30), 3)
    values = rng.normal(size=groups.size)

    def stat(rows):
        return {"mean": float(values[rows].mean())}

    ci = cluster_bootstrap(groups, stat, n_resamples=300, seed=0)
    lo, hi = ci["mean"]
    assert lo < values.mean() < hi
