"""
trainer.py — Baseline Supervised Training Loop
================================================

Handles standard training of the model before any unlearning occurs.
Deliberately separated from the UnlearningEngine so that baseline training
and unlearning remain independently testable and swappable.
"""

import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_accuracy, compute_loss
from .logger import Logger


class Trainer:
    """
    Standard supervised training loop for classification.

    Parameters
    ----------
    model : nn.Module
        The neural network to train.
    device : torch.device
        Target device.
    config : dict
        Full config dict.
    logger : Logger, optional
        Logger instance for metric tracking.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: dict,
        logger: Optional[Logger] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.logger = logger

        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.lr = train_cfg["lr"]
        self.weight_decay = train_cfg.get("weight_decay", 0.0)

        # Build optimiser
        opt_name = train_cfg.get("optimizer", "adam").lower()
        if opt_name == "adam":
            self.optimizer = optim.Adam(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        elif opt_name == "sgd":
            self.optimizer = optim.SGD(
                model.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: '{opt_name}'. Use 'adam' or 'sgd'.")

        self.criterion = nn.CrossEntropyLoss()

    def train(
        self,
        train_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """
        Train the model for `self.epochs` epochs.

        Parameters
        ----------
        train_loader : DataLoader
            Training data.
        test_loader : DataLoader, optional
            If provided, evaluate on test set after each epoch.

        Returns
        -------
        dict
            Final metrics: train_acc, train_loss, and optionally test_acc, test_loss.
        """
        self.model.train()
        best_acc = 0.0

        for epoch in range(1, self.epochs + 1):
            running_loss = 0.0
            n_samples = 0

            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * y_batch.size(0)
                n_samples += y_batch.size(0)

            # --- Epoch-level metrics --------------------------------------
            epoch_loss = running_loss / n_samples
            train_acc = compute_accuracy(self.model, train_loader, self.device)

            metrics = {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "train_acc": train_acc,
            }

            if test_loader is not None:
                metrics["test_acc"] = compute_accuracy(
                    self.model, test_loader, self.device
                )
                metrics["test_loss"] = compute_loss(
                    self.model, test_loader, self.device
                )

            # Log (only at intervals to avoid flooding)
            if epoch % max(1, self.epochs // 20) == 0 or epoch == self.epochs:
                if self.logger:
                    self.logger.log_metrics(metrics, step=epoch)
                else:
                    parts = [f"Epoch {epoch:>4d}/{self.epochs}"]
                    for k, v in metrics.items():
                        if k != "epoch":
                            parts.append(
                                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            )
                    print("  ".join(parts))

            # Track best
            best_acc = max(best_acc, train_acc)

            # Put model back in train mode (compute_accuracy sets eval)
            self.model.train()

        # Final metrics
        final = {
            "train_acc": compute_accuracy(self.model, train_loader, self.device),
            "train_loss": compute_loss(self.model, train_loader, self.device),
        }
        if test_loader:
            final["test_acc"] = compute_accuracy(self.model, test_loader, self.device)
            final["test_loss"] = compute_loss(self.model, test_loader, self.device)

        return final

    def save_checkpoint(self, path: str) -> None:
        """Save model + optimiser state to disk."""
        dirpath = Path(path).parent
        dirpath.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )
        print(f"[Trainer] Checkpoint saved → {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load model + optimiser state from disk."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(f"[Trainer] Checkpoint loaded ← {path}")
