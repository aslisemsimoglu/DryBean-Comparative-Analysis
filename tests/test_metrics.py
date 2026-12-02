"""Unit tests for multiclass classification metrics."""

import numpy as np
import pytest

from src.metrics import compute_metrics


EXPECTED_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "roc_auc_ovr_macro",
}


@pytest.fixture
def perfect_predictions():
    y_true = np.repeat(np.arange(7), 3)
    probabilities = np.eye(7)[y_true]

    return y_true, probabilities


@pytest.fixture
def imperfect_predictions():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])

    probabilities = np.full((6, 3), 0.1)
    probabilities[np.arange(6), y_pred] = 0.8

    return y_true, probabilities


def test_metric_inventory(perfect_predictions):
    metrics = compute_metrics(*perfect_predictions)

    assert set(metrics) == EXPECTED_METRICS


@pytest.mark.parametrize(
    "metric",
    sorted(EXPECTED_METRICS),
)
def test_perfect_classification(
    perfect_predictions,
    metric,
):
    metrics = compute_metrics(*perfect_predictions)

    assert metrics[metric] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("accuracy", 4 / 6),
        ("balanced_accuracy", 2 / 3),
        ("macro_precision", (0.5 + 2 / 3 + 1) / 3),
        ("macro_recall", 2 / 3),
        ("macro_f1", (0.5 + 0.8 + 2 / 3) / 3),
        ("weighted_f1", (0.5 + 0.8 + 2 / 3) / 3),
    ],
)
def test_known_classification_metrics(
    imperfect_predictions,
    metric,
    expected,
):
    metrics = compute_metrics(*imperfect_predictions)

    assert metrics[metric] == pytest.approx(expected)


def test_uniform_probability_auc():
    y_true = np.repeat(np.arange(7), 3)
    probabilities = np.full((21, 7), 1 / 7)

    metrics = compute_metrics(
        y_true,
        probabilities,
    )

    assert metrics["roc_auc_ovr_macro"] == pytest.approx(
        0.5
    )


def test_balanced_accuracy_macro_recall_equivalence(
    imperfect_predictions,
):
    metrics = compute_metrics(*imperfect_predictions)

    assert metrics["balanced_accuracy"] == pytest.approx(
        metrics["macro_recall"]
    )


def test_imbalanced_classification():
    y_true = np.array([0, 0, 0, 0, 1, 2])
    probabilities = np.zeros((6, 3))
    probabilities[:, 0] = 1.0

    metrics = compute_metrics(
        y_true,
        probabilities,
    )

    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["balanced_accuracy"] == pytest.approx(
        1 / 3
    )
    assert metrics["macro_f1"] == pytest.approx(
        0.8 / 3
    )
    assert metrics["weighted_f1"] == pytest.approx(
        0.8 * 4 / 6
    )


@pytest.mark.parametrize(
    "metric",
    sorted(EXPECTED_METRICS),
)
def test_metric_range(
    imperfect_predictions,
    metric,
):
    metrics = compute_metrics(*imperfect_predictions)

    assert np.isfinite(metrics[metric])
    assert 0.0 <= metrics[metric] <= 1.0


def test_sample_order_invariance(
    imperfect_predictions,
):
    y_true, probabilities = imperfect_predictions

    original = compute_metrics(
        y_true,
        probabilities,
    )

    order = np.array([5, 2, 0, 4, 1, 3])

    reordered = compute_metrics(
        y_true[order],
        probabilities[order],
    )

    assert reordered == pytest.approx(original)


def test_metric_repeatability(
    imperfect_predictions,
):
    first = compute_metrics(*imperfect_predictions)
    second = compute_metrics(*imperfect_predictions)

    assert first == second