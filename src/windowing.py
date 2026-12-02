
"""Construct training-reference contextual windows."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_neighbor_indices(partitions, max_window_size):
    """Find nearest training references for every target."""

    train = partitions["train"]
    X_train = train["X"]

    max_neighbors = max_window_size - 1

    if max_window_size < 2:
        raise ValueError("Window size must be at least two.")

    if max_neighbors >= len(X_train):
        raise ValueError("Insufficient training references.")

    estimator = NearestNeighbors(
        n_neighbors=max_neighbors + 1,
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1,
    )

    estimator.fit(X_train)

    results = {}

    for name, partition in partitions.items():
        X = partition["X"]

        distances, candidates = estimator.kneighbors(
            X,
            return_distance=True,
        )

        selected = np.empty(
            (len(X), max_neighbors),
            dtype=np.int32,
        )

        for i in range(len(X)):
            row = candidates[i]

            if name == "train":
                row = row[row != i]

            selected[i] = row[:max_neighbors]

        validate_neighbor_indices(
            selected,
            len(X_train),
            name,
        )

        results[name] = selected

    return results


def validate_neighbor_indices(indices, train_size, partition):
    """Validate reference bounds, uniqueness, and self-exclusion."""

    if indices.ndim != 2:
        raise ValueError("Invalid neighbor index dimensions.")

    if indices.min() < 0 or indices.max() >= train_size:
        raise ValueError("Neighbor index outside training data.")

    sorted_indices = np.sort(indices, axis=1)

    if np.any(np.diff(sorted_indices, axis=1) == 0):
        raise ValueError("Duplicate neighbors detected.")

    if partition == "train":
        targets = np.arange(len(indices))[:, None]

        if np.any(indices == targets):
            raise ValueError("Target included as its own neighbor.")


def construct_window(
    target,
    X_train,
    neighbor_indices,
    window_size,
):
    """Build a contextual sequence with the target at the end."""

    required = window_size - 1

    if required < 1 or required > len(neighbor_indices):
        raise ValueError("Invalid window size.")

    selected = neighbor_indices[:required][::-1]

    context = X_train[selected]

    window = np.concatenate(
        [context, target[None, :]],
        axis=0,
    )

    return window.astype(np.float32, copy=False)
