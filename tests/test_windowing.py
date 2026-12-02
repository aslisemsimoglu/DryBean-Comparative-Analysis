"""Unit tests for nearest-neighbor contextual windowing."""

import numpy as np
import pytest

from src.windowing import (
    build_neighbor_indices,
    construct_window,
)


@pytest.fixture
def partitions():
    return {
        "train": {
            "X": np.array(
                [[0.0], [1.0], [4.0], [10.0], [20.0]],
                dtype=np.float32,
            ),
            "y": np.array([0, 1, 0, 1, 0]),
        },
        "validation": {
            "X": np.array(
                [[2.0], [12.0]],
                dtype=np.float32,
            ),
            "y": np.array([0, 1]),
        },
        "test": {
            "X": np.array(
                [[3.0], [18.0]],
                dtype=np.float32,
            ),
            "y": np.array([1, 0]),
        },
    }


def test_partition_inventory(partitions):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    assert set(indices) == {
        "train",
        "validation",
        "test",
    }


@pytest.mark.parametrize(
    "partition,expected_samples",
    [
        ("train", 5),
        ("validation", 2),
        ("test", 2),
    ],
)
def test_neighbor_shape(
    partitions,
    partition,
    expected_samples,
):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    assert indices[partition].shape == (
        expected_samples,
        3,
    )


def test_training_self_exclusion(partitions):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    for row_index, neighbors in enumerate(
        indices["train"]
    ):
        assert row_index not in neighbors


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_reference_bounds(partitions, partition):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    neighbors = indices[partition]

    assert neighbors.min() >= 0
    assert neighbors.max() < len(
        partitions["train"]["X"]
    )


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_unique_neighbors(partitions, partition):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    for neighbors in indices[partition]:
        assert len(np.unique(neighbors)) == len(
            neighbors
        )


def test_expected_nearest_neighbors(partitions):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    np.testing.assert_array_equal(
        indices["validation"][0],
        np.array([1, 0, 2]),
    )


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_neighbor_distance_order(
    partitions,
    partition,
):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    reference = partitions["train"]["X"]

    for target, neighbors in zip(
        partitions[partition]["X"],
        indices[partition],
    ):
        distances = np.linalg.norm(
            reference[neighbors] - target,
            axis=1,
        )

        assert np.all(
            np.diff(distances) >= -1e-7
        )


def test_label_independence(partitions):
    original = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    for partition in partitions.values():
        partition["y"] = (
            partition["y"][::-1].copy()
        )

    modified = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    for name in original:
        np.testing.assert_array_equal(
            original[name],
            modified[name],
        )


def test_window_target_position(partitions):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    target = partitions["validation"]["X"][0]

    window = construct_window(
        target,
        partitions["train"]["X"],
        indices["validation"][0],
        4,
    )

    np.testing.assert_array_equal(
        window[-1],
        target,
    )


def test_window_context_order(partitions):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    window = construct_window(
        partitions["validation"]["X"][0],
        partitions["train"]["X"],
        indices["validation"][0],
        4,
    )

    expected = np.array(
        [[4.0], [0.0], [1.0], [2.0]],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(
        window,
        expected,
    )


@pytest.mark.parametrize("window_size", [2, 3, 4])
def test_window_shape(partitions, window_size):
    indices = build_neighbor_indices(
        partitions,
        max_window_size=4,
    )

    window = construct_window(
        partitions["validation"]["X"][0],
        partitions["train"]["X"],
        indices["validation"][0],
        window_size,
    )

    assert window.shape == (window_size, 1)
    assert window.dtype == np.float32
    assert np.isfinite(window).all()


def test_invalid_maximum_window(partitions):
    with pytest.raises(ValueError):
        build_neighbor_indices(
            partitions,
            max_window_size=1,
        )


def test_insufficient_reference_samples(partitions):
    with pytest.raises(ValueError):
        build_neighbor_indices(
            partitions,
            max_window_size=10,
        )