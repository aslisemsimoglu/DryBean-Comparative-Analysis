"""Unit tests for contextual sequence datasets."""

import numpy as np
import pytest
import torch

from torch.utils.data import DataLoader

from src.dataset import DryBeanWindowDataset


@pytest.fixture
def dataset_inputs():
    reference = np.arange(
        100 * 16,
        dtype=np.float32,
    ).reshape(100, 16)

    targets = np.arange(
        4 * 16,
        dtype=np.float32,
    ).reshape(4, 16) + 2000

    labels = np.array(
        [0, 2, 4, 6],
        dtype=np.int64,
    )

    neighbors = np.tile(
        np.arange(89, dtype=np.int32),
        (4, 1),
    )

    return targets, labels, reference, neighbors


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_dataset_length(dataset_inputs, window_size):
    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    assert len(dataset) == 4


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_sample_shape(dataset_inputs, window_size):
    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    features, label = dataset[0]

    assert features.shape == (window_size, 16)
    assert label.ndim == 0


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_tensor_dtypes(dataset_inputs, window_size):
    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    features, label = dataset[0]

    assert features.dtype == torch.float32
    assert label.dtype == torch.long


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_target_and_label_alignment(
    dataset_inputs,
    window_size,
):
    targets, labels, _, _ = dataset_inputs

    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    for index in range(len(dataset)):
        features, label = dataset[index]

        np.testing.assert_array_equal(
            features[-1].numpy(),
            targets[index],
        )

        assert label.item() == labels[index]


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_context_alignment(
    dataset_inputs,
    window_size,
):
    _, _, reference, neighbors = dataset_inputs

    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    features, _ = dataset[0]

    expected = reference[
        neighbors[0, :window_size - 1][::-1]
    ]

    np.testing.assert_array_equal(
        features[:-1].numpy(),
        expected,
    )


@pytest.mark.parametrize("window_size", [20, 30, 90])
def test_dataloader_batch(
    dataset_inputs,
    window_size,
):
    dataset = DryBeanWindowDataset(
        *dataset_inputs,
        window_size=window_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    features, labels = next(iter(loader))

    assert features.shape == (2, window_size, 16)
    assert labels.shape == (2,)
    assert torch.isfinite(features).all()


def test_invalid_window_size(dataset_inputs):
    with pytest.raises(ValueError):
        DryBeanWindowDataset(
            *dataset_inputs,
            window_size=1,
        )


def test_insufficient_neighbors(dataset_inputs):
    with pytest.raises(ValueError):
        DryBeanWindowDataset(
            *dataset_inputs,
            window_size=100,
        )


def test_mismatched_sample_count(dataset_inputs):
    targets, labels, reference, neighbors = dataset_inputs

    with pytest.raises(ValueError):
        DryBeanWindowDataset(
            targets,
            labels[:-1],
            reference,
            neighbors,
            window_size=20,
        )