
"""PyTorch dataset for contextual sequence classification."""

import numpy as np
import torch
from torch.utils.data import Dataset

from src.windowing import construct_window


class DryBeanWindowDataset(Dataset):
    """Generate contextual windows on demand."""

    def __init__(
        self,
        X,
        y,
        X_train,
        neighbor_indices,
        window_size,
    ):
        self.X = X
        self.y = y
        self.X_train = X_train
        self.neighbor_indices = neighbor_indices
        self.window_size = int(window_size)

        if not (
            len(X) == len(y) == len(neighbor_indices)
        ):
            raise ValueError("Dataset length mismatch.")

        if self.window_size < 2:
            raise ValueError("Invalid window size.")

        if (
            self.window_size - 1
            > neighbor_indices.shape[1]
        ):
            raise ValueError("Insufficient neighbors.")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        window = construct_window(
            target=self.X[index],
            X_train=self.X_train,
            neighbor_indices=self.neighbor_indices[index],
            window_size=self.window_size,
        )

        label = np.int64(self.y[index])

        return (
            torch.from_numpy(window),
            torch.tensor(label, dtype=torch.long),
        )
