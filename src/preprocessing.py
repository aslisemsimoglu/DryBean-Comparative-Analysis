
"""Leakage-controlled preprocessing and stratified dataset partitioning."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)


def prepare_dataset(config):
    """Clean, partition, encode, and standardize the dataset."""

    df = load_dataset()

    df = df.drop_duplicates().reset_index(drop=True)

    expected_samples = config["data"]["expected_samples"]

    if len(df) != expected_samples:
        raise ValueError("Unexpected cleaned dataset size.")

    if df[FEATURE_COLUMNS].duplicated().any():
        raise ValueError("Duplicate feature vectors remain.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET_COLUMN])

    indices = np.arange(len(df))

    split_config = config["split"]

    train_ratio = split_config["train_ratio"]
    val_ratio = split_config["validation_ratio"]
    test_ratio = split_config["test_ratio"]
    seed = split_config["random_state"]

    if not np.isclose(
        train_ratio + val_ratio + test_ratio, 1.0
    ):
        raise ValueError("Invalid split ratios.")

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_ratio,
        random_state=seed,
        stratify=y,
    )

    relative_val_ratio = val_ratio / (
        train_ratio + val_ratio
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_ratio,
        random_state=seed,
        stratify=y[train_val_idx],
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    X_test = scaler.transform(X[test_idx])

    partitions = {
        "train": {
            "X": X_train.astype(np.float32),
            "y": y[train_idx].astype(np.int64),
            "indices": train_idx,
        },
        "validation": {
            "X": X_val.astype(np.float32),
            "y": y[val_idx].astype(np.int64),
            "indices": val_idx,
        },
        "test": {
            "X": X_test.astype(np.float32),
            "y": y[test_idx].astype(np.int64),
            "indices": test_idx,
        },
    }

    validate_partitions(partitions, len(df))

    return partitions, scaler, encoder


def validate_partitions(partitions, expected_samples):
    """Validate partition isolation and numerical integrity."""

    names = list(partitions)

    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            overlap = np.intersect1d(
                partitions[name_a]["indices"],
                partitions[name_b]["indices"],
            )

            if overlap.size:
                raise ValueError(
                    f"Partition overlap: {name_a}, {name_b}"
                )

    all_indices = np.concatenate([
        partition["indices"]
        for partition in partitions.values()
    ])

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(expected_samples),
    ):
        raise ValueError("Partition coverage mismatch.")

    for name, partition in partitions.items():
        X = partition["X"]
        y = partition["y"]

        if X.shape != (len(y), 16):
            raise ValueError(f"Invalid shape: {name}")

        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite features: {name}")

        if len(np.unique(y)) != 7:
            raise ValueError(f"Missing classes: {name}")

    train = partitions["train"]["X"]

    if not np.allclose(
        train.mean(axis=0), 0.0, atol=1e-5
    ):
        raise ValueError("Training mean validation failed.")

    if not np.allclose(
        train.std(axis=0), 1.0, atol=1e-5
    ):
        raise ValueError("Training variance validation failed.")
