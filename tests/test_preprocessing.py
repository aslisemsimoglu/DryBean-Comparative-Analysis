"""Integration tests for dataset preprocessing and partition isolation."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"

EXPECTED_SIZES = {
    "train": 9479,
    "validation": 1355,
    "test": 2709,
}

EXPECTED_CLASSES = [
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
]


@pytest.fixture(scope="module")
def partitions():
    result = {}

    for name in EXPECTED_SIZES:
        with np.load(PROCESSED / f"{name}.npz") as data:
            result[name] = {
                key: data[key].copy()
                for key in ("X", "y", "indices")
            }

    return result


@pytest.fixture(scope="module")
def clean_dataset():
    return (
        load_dataset()
        .drop_duplicates()
        .reset_index(drop=True)
    )


@pytest.fixture(scope="module")
def scaler():
    return joblib.load(
        PROCESSED / "standard_scaler.joblib"
    )


@pytest.fixture(scope="module")
def encoder():
    return joblib.load(
        PROCESSED / "label_encoder.joblib"
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_partition_size(partitions, partition):
    data = partitions[partition]
    expected = EXPECTED_SIZES[partition]

    assert len(data["X"]) == expected
    assert len(data["y"]) == expected
    assert len(data["indices"]) == expected


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_feature_dimensions(partitions, partition):
    assert partitions[partition]["X"].shape == (
        EXPECTED_SIZES[partition],
        16,
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_partition_dtypes(partitions, partition):
    data = partitions[partition]

    assert data["X"].dtype == np.float32
    assert data["y"].dtype == np.int64
    assert np.issubdtype(
        data["indices"].dtype,
        np.integer,
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_finite_features(partitions, partition):
    assert np.isfinite(
        partitions[partition]["X"]
    ).all()


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_class_coverage(partitions, partition):
    np.testing.assert_array_equal(
        np.unique(partitions[partition]["y"]),
        np.arange(7),
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_unique_partition_indices(
    partitions,
    partition,
):
    indices = partitions[partition]["indices"]

    assert len(np.unique(indices)) == len(indices)


@pytest.mark.parametrize(
    "first,second",
    [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ],
)
def test_partition_isolation(
    partitions,
    first,
    second,
):
    overlap = np.intersect1d(
        partitions[first]["indices"],
        partitions[second]["indices"],
    )

    assert len(overlap) == 0


def test_complete_dataset_coverage(partitions):
    indices = np.concatenate([
        data["indices"]
        for data in partitions.values()
    ])

    np.testing.assert_array_equal(
        np.sort(indices),
        np.arange(13543),
    )


def test_training_feature_mean(partitions):
    np.testing.assert_allclose(
        partitions["train"]["X"].mean(axis=0),
        np.zeros(16),
        atol=1e-5,
        rtol=0,
    )


def test_training_feature_standard_deviation(
    partitions,
):
    np.testing.assert_allclose(
        partitions["train"]["X"].std(axis=0),
        np.ones(16),
        atol=1e-5,
        rtol=0,
    )


def test_scaler_training_sample_count(
    scaler,
    partitions,
):
    assert scaler.n_samples_seen_ == len(
        partitions["train"]["X"]
    )


def test_scaler_training_mean(
    scaler,
    partitions,
    clean_dataset,
):
    indices = partitions["train"]["indices"]

    raw_features = clean_dataset.iloc[
        indices
    ][FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(
        scaler.mean_,
        raw_features.mean(axis=0),
        rtol=1e-10,
        atol=1e-10,
    )


def test_scaler_training_variance(
    scaler,
    partitions,
    clean_dataset,
):
    indices = partitions["train"]["indices"]

    raw_features = clean_dataset.iloc[
        indices
    ][FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(
        scaler.var_,
        raw_features.var(axis=0),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_transformation_consistency(
    scaler,
    partitions,
    clean_dataset,
    partition,
):
    data = partitions[partition]

    raw_features = clean_dataset.iloc[
        data["indices"]
    ][FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    expected = scaler.transform(
        raw_features
    ).astype(np.float32)

    np.testing.assert_allclose(
        data["X"],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_label_encoder_classes(encoder):
    assert list(encoder.classes_) == EXPECTED_CLASSES


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_label_alignment(
    encoder,
    partitions,
    clean_dataset,
    partition,
):
    data = partitions[partition]

    original_labels = clean_dataset.iloc[
        data["indices"]
    ][TARGET_COLUMN].to_numpy()

    expected = encoder.transform(original_labels)

    np.testing.assert_array_equal(
        data["y"],
        expected,
    )


@pytest.mark.parametrize("partition", EXPECTED_SIZES)
def test_saved_split_consistency(
    partitions,
    partition,
):
    saved_indices = np.load(
        SPLITS / f"{partition}_indices.npy"
    )

    np.testing.assert_array_equal(
        partitions[partition]["indices"],
        saved_indices,
    )