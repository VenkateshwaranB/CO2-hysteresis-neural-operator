"""Datasets over the pre-built per-(case, physics, orientation, scenario) arrays.

Disk layout (the Zenodo layout), produced by ``build_dataset.py``:

    data/<case>/<physics>/<orientation>/<scenario>/
        X_train.npy   (N, C, H, W)   inputs
        Y_train.npy   (N, 3, H, W)   targets: SG, SW, hysteresis-class
        X_test.npy    ...
        Y_test.npy    ...

Complete geological realizations are held out for the test split, so the test
set never shares a geology with training.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config


class ArrayDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y, dtype=torch.float32)
        if torch.isnan(self.X).any() or torch.isnan(self.Y).any():
            raise ValueError("NaN in dataset arrays")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def case_dir(data_root, case, physics, orientation, scenario):
    return os.path.join(data_root, config.CASES[case]["name"], physics,
                        orientation, scenario)


def load_split(data_root, case, physics, orientation, scenario):
    """Return (train_dataset, test_dataset) for one configuration."""
    d = case_dir(data_root, case, physics, orientation, scenario)
    X_tr, Y_tr = np.load(f"{d}/X_train.npy"), np.load(f"{d}/Y_train.npy")
    X_te, Y_te = np.load(f"{d}/X_test.npy"), np.load(f"{d}/Y_test.npy")
    exp = config.CASES[case]["in_channels"]
    assert X_tr.shape[1] == exp, f"{case}: expected {exp} channels, got {X_tr.shape[1]}"
    return ArrayDataset(X_tr, Y_tr), ArrayDataset(X_te, Y_te)
