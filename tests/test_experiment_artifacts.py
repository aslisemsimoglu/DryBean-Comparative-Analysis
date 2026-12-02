"""Integration tests for completed experiment artifacts."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics import compute_metrics


ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = ROOT / "results" / "metrics"
HISTORY_DIR = ROOT / "results" / "training_history"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
LOG_DIR = ROOT / "logs" / "experiments"

ARCHITECTURES = ["RNN", "LSTM"]
WINDOW_SIZES = [20, 30, 90]
DROPOUT_RATES = [0.05, 0.20, 0.50]
SEEDS = [42, 101, 202]

PARAMETER_COUNTS = {
    "RNN": 19591,
    "LSTM": 75655,
}

CONFIGURATIONS = list(
    itertools.product(
        ARCHITECTURES,
        WINDOW_SIZES,
        DROPOUT_RATES,
        SEEDS,
    )
)

PROBABILITY_COLUMNS = [
    f"probability_{index}"
    for index in range(7)
]

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f1",
    "validation_balanced_accuracy",
    "epoch_time_seconds",
]


def make_run_id(
    architecture,
    window_size,
    dropout,
    seed,
):
    dropout_code = round(dropout * 100)

    return (
        f"{architecture.lower()}"
        f"_w{window_size}"
        f"_d{dropout_code:02d}"
        f"_s{seed}"
    )


RUN_IDS = [
    make_run_id(*configuration)
    for configuration in CONFIGURATIONS
]


@pytest.fixture(scope="module")
def test_partition():
    path = ROOT / "data" / "processed" / "test.npz"

    with np.load(path) as data:
        return {
            "indices": data["indices"].copy(),
            "y": data["y"].copy(),
        }


@pytest.fixture(
    scope="module",
    params=CONFIGURATIONS,
    ids=RUN_IDS,
)
def experiment(request):
    architecture, window_size, dropout, seed = (
        request.param
    )

    run_id = make_run_id(
        architecture,
        window_size,
        dropout,
        seed,
    )

    with (
        METRICS_DIR / f"{run_id}.json"
    ).open(encoding="utf-8") as file:
        metadata = json.load(file)

    history = pd.read_csv(
        HISTORY_DIR / f"{run_id}.csv"
    )

    predictions = pd.read_csv(
        PREDICTIONS_DIR / f"{run_id}.csv"
    )

    return {
        "run_id": run_id,
        "architecture": architecture,
        "window_size": window_size,
        "dropout": dropout,
        "seed": seed,
        "metadata": metadata,
        "history": history,
        "predictions": predictions,
    }


@pytest.mark.parametrize(
    "directory,extension",
    [
        (METRICS_DIR, ".json"),
        (HISTORY_DIR, ".csv"),
        (PREDICTIONS_DIR, ".csv"),
        (CHECKPOINT_DIR, ".pt"),
        (LOG_DIR, ".log"),
    ],
)
def test_artifact_inventory(directory, extension):
    observed = {
        path.stem
        for path in directory.glob(f"*{extension}")
        if path.is_file()
    }

    assert observed == set(RUN_IDS)
    assert len(observed) == 54


def test_experiment_identity(experiment):
    metadata = experiment["metadata"]

    assert metadata["run_id"] == experiment["run_id"]
    assert metadata["pilot"] is False
    assert metadata["architecture"] == experiment[
        "architecture"
    ]
    assert metadata["window_size"] == experiment[
        "window_size"
    ]
    assert metadata["dropout"] == pytest.approx(
        experiment["dropout"]
    )
    assert metadata["seed"] == experiment["seed"]


def test_hyperparameter_consistency(experiment):
    metadata = experiment["metadata"]

    assert metadata["epochs"] == 50
    assert metadata["batch_size"] == 128
    assert metadata["learning_rate"] == pytest.approx(
        0.001
    )
    assert metadata["hidden_size"] == 128
    assert metadata["num_layers"] == 1
    assert metadata["optimizer"] == "Adam"
    assert metadata["loss_function"] == "CrossEntropyLoss"
    assert metadata["gradient_clip_norm"] == pytest.approx(
        1.0
    )


def test_parameter_count(experiment):
    metadata = experiment["metadata"]

    expected = PARAMETER_COUNTS[
        experiment["architecture"]
    ]

    assert metadata["parameter_count"] == expected


def test_training_history_integrity(experiment):
    history = experiment["history"]

    assert list(history.columns) == HISTORY_COLUMNS
    assert len(history) == 50

    np.testing.assert_array_equal(
        history["epoch"].to_numpy(),
        np.arange(1, 51),
    )

    assert np.isfinite(history.to_numpy()).all()

    for column in [
        "train_loss",
        "validation_loss",
        "epoch_time_seconds",
    ]:
        assert (history[column] >= 0).all()

    for column in [
        "train_accuracy",
        "validation_accuracy",
        "validation_macro_f1",
        "validation_balanced_accuracy",
    ]:
        assert history[column].between(0, 1).all()


def test_best_checkpoint_selection(experiment):
    metadata = experiment["metadata"]
    history = experiment["history"]

    best_epoch = metadata["best_epoch"]

    assert 1 <= best_epoch <= 50

    best_row = history.loc[
        history["epoch"] == best_epoch
    ].iloc[0]

    maximum_f1 = history[
        "validation_macro_f1"
    ].max()

    assert best_row[
        "validation_macro_f1"
    ] == pytest.approx(maximum_f1, abs=1e-8)

    assert metadata[
        "best_validation_macro_f1"
    ] == pytest.approx(maximum_f1, abs=1e-8)

    assert metadata[
        "validation_metrics"
    ]["macro_f1"] == pytest.approx(
        maximum_f1,
        abs=1e-8,
    )


def test_prediction_schema(experiment):
    predictions = experiment["predictions"]

    expected_columns = [
        "sample_index",
        "y_true",
        "y_pred",
        *PROBABILITY_COLUMNS,
    ]

    assert list(predictions.columns) == expected_columns
    assert len(predictions) == 2709
    assert predictions["sample_index"].is_unique
    assert predictions["y_true"].isin(range(7)).all()
    assert predictions["y_pred"].isin(range(7)).all()


def test_test_partition_alignment(
    experiment,
    test_partition,
):
    predictions = experiment["predictions"]

    expected = pd.DataFrame({
        "sample_index": test_partition["indices"],
        "y_true": test_partition["y"],
    }).sort_values("sample_index")

    observed = predictions[
        ["sample_index", "y_true"]
    ].sort_values("sample_index")

    np.testing.assert_array_equal(
        observed.to_numpy(),
        expected.to_numpy(),
    )


def test_probability_validity(experiment):
    probabilities = experiment["predictions"][
        PROBABILITY_COLUMNS
    ].to_numpy()

    assert probabilities.shape == (2709, 7)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(2709),
        rtol=0,
        atol=1e-6,
    )


def test_prediction_argmax_consistency(experiment):
    predictions = experiment["predictions"]

    probabilities = predictions[
        PROBABILITY_COLUMNS
    ].to_numpy()

    expected = probabilities.argmax(axis=1)

    np.testing.assert_array_equal(
        predictions["y_pred"].to_numpy(),
        expected,
    )


def test_saved_test_metrics(experiment):
    metadata = experiment["metadata"]
    predictions = experiment["predictions"]

    y_true = predictions["y_true"].to_numpy()

    probabilities = predictions[
        PROBABILITY_COLUMNS
    ].to_numpy()

    recalculated = compute_metrics(
        y_true,
        probabilities,
    )

    saved = metadata["test_metrics"]

    for metric, value in recalculated.items():
        assert saved[metric] == pytest.approx(
            value,
            rel=1e-6,
            abs=1e-6,
        )


def test_saved_metric_validity(experiment):
    metadata = experiment["metadata"]

    for partition in [
        "validation_metrics",
        "test_metrics",
    ]:
        metrics = metadata[partition]

        for name, value in metrics.items():
            assert np.isfinite(value)

            if name == "loss":
                assert value >= 0
            else:
                assert 0 <= value <= 1


def test_resource_measurements(experiment):
    metadata = experiment["metadata"]

    for name in [
        "training_time_seconds",
        "peak_gpu_memory_mb",
    ]:
        value = metadata[name]

        assert np.isfinite(value)
        assert value > 0


def test_checkpoint_and_log_files(experiment):
    run_id = experiment["run_id"]

    checkpoint = CHECKPOINT_DIR / f"{run_id}.pt"
    log = LOG_DIR / f"{run_id}.log"

    assert checkpoint.is_file()
    assert checkpoint.stat().st_size > 0

    assert log.is_file()
    assert log.stat().st_size > 0