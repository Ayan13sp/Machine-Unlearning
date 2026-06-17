"""
data_handler.py — Dataset Generation & Retain/Forget Set Management
====================================================================

This module is the single source of truth for all data in the pipeline.
It handles:
    1. Generating 2D toy datasets (sklearn) for visual debugging.
    2. Wrapping any data into PyTorch DataLoaders.
    3. Tracking which data points are "retained" vs. "forgotten" across
       sequential unlearning rounds.

SWAPPING TO A KAGGLE DATASET
-----------------------------
When you're ready to move beyond toy data:

    Option A — Direct tensor swap:
        X = torch.tensor(your_features, dtype=torch.float32)
        y = torch.tensor(your_labels, dtype=torch.long)
        handler = DataHandler.from_tensors(X, y, test_ratio=0.2, batch_size=128)

    Option B — From an existing torch Dataset:
        handler = DataHandler.from_dataset(your_torch_dataset, test_ratio=0.2, batch_size=128)

    Option C — Config-driven (recommended for reproducibility):
        1. Create a file, e.g., `my_kaggle_loader.py`, that defines a class
           inheriting from `torch.utils.data.Dataset`.
        2. In `config/default.yaml`, set:
               data:
                 dataset_type: "custom"
                 custom_dataset_module: "my_kaggle_loader"
                 custom_dataset_class: "KaggleTabularDataset"
        3. The framework will auto-import and instantiate your class.

All downstream code (Trainer, UnlearningEngine, Visualizer) only ever calls
`handler.get_retain_loader()`, `handler.get_forget_loader()`, etc. — they
never touch the raw data directly.  So the swap is completely transparent.
"""

import importlib
from typing import Optional, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset, Dataset
from sklearn.datasets import make_moons, make_blobs, make_circles
from sklearn.model_selection import train_test_split


class DataHandler:
    """
    Manages data lifecycle for sequential unlearning experiments.

    Internally stores the full dataset as tensors and maintains an index-level
    mask to track which points belong to the retain set vs. the forget set.
    This avoids copying data and keeps memory usage O(n).

    Attributes
    ----------
    X_train : torch.Tensor       — Training features, shape (n_train, d).
    y_train : torch.Tensor       — Training labels,   shape (n_train,).
    X_test  : torch.Tensor       — Test features,     shape (n_test, d).
    y_test  : torch.Tensor       — Test labels,       shape (n_test,).
    forgotten_mask : np.ndarray   — Boolean mask over training indices;
                                    True = forgotten, False = retained.
    """

    def __init__(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_test: torch.Tensor,
        y_test: torch.Tensor,
        batch_size: int = 64,
        num_classes: int = 2,
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.batch_size = batch_size
        self.num_classes = num_classes

        # Index-level mask: False = retained, True = forgotten
        self.forgotten_mask = np.zeros(len(X_train), dtype=bool)

        # History of forget operations for reproducibility
        self.forget_history: List[np.ndarray] = []

    # ------------------------------------------------------------------ #
    #  Factory constructors                                                #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: dict) -> "DataHandler":
        """
        Build a DataHandler from the YAML config dictionary.

        Parameters
        ----------
        config : dict
            The full config dict (parsed from default.yaml).

        Returns
        -------
        DataHandler
        """
        data_cfg = config["data"]
        dataset_type = data_cfg["dataset_type"]
        seed = data_cfg["random_seed"]
        n_samples = data_cfg["n_samples"]
        noise = data_cfg["noise"]
        test_ratio = data_cfg["test_ratio"]
        batch_size = config["training"]["batch_size"]
        num_classes = data_cfg.get("num_classes", 2)

        if dataset_type == "custom":
            return cls._load_custom_dataset(data_cfg, batch_size)

        # --- Toy dataset generators --------------------------------------
        generators = {
            "moons": lambda: make_moons(
                n_samples=n_samples, noise=noise, random_state=seed
            ),
            "blobs": lambda: make_blobs(
                n_samples=n_samples,
                centers=num_classes,
                random_state=seed,
                cluster_std=noise * 5,
            ),
            "circles": lambda: make_circles(
                n_samples=n_samples, noise=noise, factor=0.5, random_state=seed
            ),
        }

        if dataset_type not in generators:
            raise ValueError(
                f"Unknown dataset_type '{dataset_type}'. "
                f"Choose from {list(generators.keys())} or 'custom'."
            )

        X, y = generators[dataset_type]()

        # Train / test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=seed, stratify=y
        )

        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_test = torch.tensor(y_test, dtype=torch.long)

        return cls(X_train, y_train, X_test, y_test, batch_size, num_classes)

    @classmethod
    def from_tensors(
        cls,
        X: torch.Tensor,
        y: torch.Tensor,
        test_ratio: float = 0.2,
        batch_size: int = 64,
        seed: int = 42,
    ) -> "DataHandler":
        """
        Create a DataHandler directly from feature and label tensors.

        This is the easiest way to swap in a Kaggle dataset:
            X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
            y = torch.tensor(df['target'].values, dtype=torch.long)
            handler = DataHandler.from_tensors(X, y, batch_size=128)
        """
        X_np, y_np = X.numpy(), y.numpy()
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_np, y_np, test_size=test_ratio, random_state=seed, stratify=y_np
        )
        num_classes = len(np.unique(y_np))
        return cls(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
            torch.tensor(X_te, dtype=torch.float32),
            torch.tensor(y_te, dtype=torch.long),
            batch_size,
            num_classes,
        )

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        test_ratio: float = 0.2,
        batch_size: int = 64,
        seed: int = 42,
    ) -> "DataHandler":
        """
        Create a DataHandler from any torch Dataset that yields (x, y) tuples.

        Usage:
            from torchvision.datasets import MNIST
            ds = MNIST(root='./data', train=True, transform=my_transform)
            handler = DataHandler.from_dataset(ds, batch_size=256)
        """
        # Materialise into tensors (works for small–medium datasets)
        xs, ys = [], []
        for x, y in dataset:
            xs.append(x if isinstance(x, torch.Tensor) else torch.tensor(x))
            ys.append(y if isinstance(y, torch.Tensor) else torch.tensor(y))
        X = torch.stack(xs)
        y = torch.stack(ys).long()
        # Flatten if needed (e.g. images → vector)
        if X.dim() > 2:
            X = X.view(X.size(0), -1)
        return cls.from_tensors(X, y, test_ratio, batch_size, seed)

    @classmethod
    def _load_custom_dataset(cls, data_cfg: dict, batch_size: int) -> "DataHandler":
        """Load a dataset from a user-provided module + class name."""
        mod_name = data_cfg["custom_dataset_module"]
        cls_name = data_cfg["custom_dataset_class"]
        if mod_name is None or cls_name is None:
            raise ValueError(
                "For dataset_type='custom', you must set "
                "'custom_dataset_module' and 'custom_dataset_class' in config."
            )
        mod = importlib.import_module(mod_name)
        dataset_cls = getattr(mod, cls_name)
        dataset = dataset_cls()  # Instantiate with defaults; customise as needed
        return cls.from_dataset(
            dataset,
            test_ratio=data_cfg.get("test_ratio", 0.2),
            batch_size=batch_size,
            seed=data_cfg.get("random_seed", 42),
        )

    # ------------------------------------------------------------------ #
    #  Forget-set management                                               #
    # ------------------------------------------------------------------ #

    def mark_for_unlearning(self, indices: np.ndarray) -> None:
        """
        Mark training indices as 'forgotten'.

        Parameters
        ----------
        indices : np.ndarray
            Integer array of training-set indices to forget in this round.
        """
        self.forgotten_mask[indices] = True
        self.forget_history.append(indices.copy())

    def select_forget_indices(
        self,
        n: int,
        mode: str = "random",
        target_class: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Select the next batch of indices to forget.

        Parameters
        ----------
        n : int
            Number of points to forget.
        mode : str
            Selection strategy: "random", "class", "cluster", "manual".
        target_class : int, optional
            Target class when mode == "class".
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        np.ndarray of int indices.
        """
        rng = np.random.default_rng(seed)
        retain_indices = np.where(~self.forgotten_mask)[0]

        if len(retain_indices) == 0:
            raise RuntimeError("No retained data points left to forget.")

        n = min(n, len(retain_indices))

        if mode == "random":
            return rng.choice(retain_indices, size=n, replace=False)

        elif mode == "class":
            if target_class is None:
                raise ValueError("target_class must be set when mode='class'.")
            class_mask = self.y_train.numpy() == target_class
            candidates = np.where(~self.forgotten_mask & class_mask)[0]
            n = min(n, len(candidates))
            return rng.choice(candidates, size=n, replace=False)

        elif mode == "cluster":
            # K-means on retained features → forget the smallest cluster
            from sklearn.cluster import KMeans

            X_retain = self.X_train[retain_indices].numpy()
            n_clusters = min(5, len(retain_indices))
            km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            labels = km.fit_predict(X_retain)
            # Pick the smallest cluster
            unique, counts = np.unique(labels, return_counts=True)
            smallest = unique[np.argmin(counts)]
            cluster_indices = retain_indices[labels == smallest]
            n = min(n, len(cluster_indices))
            return rng.choice(cluster_indices, size=n, replace=False)

        elif mode == "manual":
            raise NotImplementedError(
                "For 'manual' mode, call mark_for_unlearning(indices) directly "
                "with your hand-picked index array."
            )
        else:
            raise ValueError(f"Unknown forget_mode: '{mode}'")

    def reset_forget_state(self) -> None:
        """Reset all forgetting — restore the full training set."""
        self.forgotten_mask[:] = False
        self.forget_history.clear()

    # ------------------------------------------------------------------ #
    #  DataLoader accessors                                                #
    # ------------------------------------------------------------------ #

    def get_full_train_loader(self) -> DataLoader:
        """DataLoader over the entire original training set (before any unlearning)."""
        ds = TensorDataset(self.X_train, self.y_train)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True)

    def get_retain_loader(self) -> DataLoader:
        """DataLoader over currently retained (non-forgotten) training points."""
        retain_idx = np.where(~self.forgotten_mask)[0]
        ds = TensorDataset(self.X_train[retain_idx], self.y_train[retain_idx])
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True)

    def get_forget_loader(self) -> DataLoader:
        """DataLoader over all points that have been marked for forgetting."""
        forget_idx = np.where(self.forgotten_mask)[0]
        ds = TensorDataset(self.X_train[forget_idx], self.y_train[forget_idx])
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False)

    def get_test_loader(self) -> DataLoader:
        """DataLoader over the held-out test set."""
        ds = TensorDataset(self.X_test, self.y_test)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False)

    # ------------------------------------------------------------------ #
    #  Convenience properties                                              #
    # ------------------------------------------------------------------ #

    @property
    def n_train(self) -> int:
        return len(self.X_train)

    @property
    def n_retained(self) -> int:
        return int((~self.forgotten_mask).sum())

    @property
    def n_forgotten(self) -> int:
        return int(self.forgotten_mask.sum())

    @property
    def input_dim(self) -> int:
        return self.X_train.shape[1]

    @property
    def retain_indices(self) -> np.ndarray:
        return np.where(~self.forgotten_mask)[0]

    @property
    def forget_indices(self) -> np.ndarray:
        return np.where(self.forgotten_mask)[0]

    def __repr__(self) -> str:
        return (
            f"DataHandler(n_train={self.n_train}, n_test={len(self.X_test)}, "
            f"retained={self.n_retained}, forgotten={self.n_forgotten}, "
            f"input_dim={self.input_dim}, num_classes={self.num_classes})"
        )
