"""Integration tests for the Dry Bean dataset loader."""

import numpy as np
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_dataset_shape(dataset):
    assert dataset.shape == (13611, 17)


def test_feature_schema(dataset):
    assert len(FEATURE_COLUMNS) == 16

    assert list(dataset.columns) == [
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]


def test_target_classes(dataset):
    expected = {
        "BARBUNYA",
        "BOMBAY",
        "CALI",
        "DERMASON",
        "HOROZ",
        "SEKER",
        "SIRA",
    }

    assert set(dataset[TARGET_COLUMN]) == expected


def test_missing_values(dataset):
    assert dataset.isna().sum().sum() == 0


def test_finite_features(dataset):
    features = dataset[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(features).all()


def test_duplicate_count(dataset):
    assert dataset.duplicated().sum() == 68


def test_unique_sample_count(dataset):
    assert len(dataset.drop_duplicates()) == 13543


def test_class_distribution(dataset):
    expected = {
        "BARBUNYA": 1322,
        "BOMBAY": 522,
        "CALI": 1630,
        "DERMASON": 3546,
        "HOROZ": 1928,
        "SEKER": 2027,
        "SIRA": 2636,
    }

    observed = dataset[
        TARGET_COLUMN
    ].value_counts().to_dict()

    assert observed == expected


def test_no_conflicting_feature_labels(dataset):
    counts = (
        dataset.groupby(FEATURE_COLUMNS)[TARGET_COLUMN]
        .nunique()
    )

    assert counts.max() == 1


def test_nonconstant_features(dataset):
    assert (
        dataset[FEATURE_COLUMNS].nunique() > 1
    ).all()