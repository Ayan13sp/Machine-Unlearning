"""
metrics.py — Evaluation Utilities
===================================

Stateless helper functions used by the Trainer, UnlearningEngine, and
Visualizer to compute accuracy, loss, parameter drift, and membership
inference scores.

All functions are device-agnostic — they move data to the model's device
automatically.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def compute_accuracy(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """
    Compute classification accuracy over a DataLoader.

    Returns
    -------
    float
        Accuracy in [0, 1].  Returns 0.0 if the dataloader is empty.
    """
    model.eval()
    correct = 0
    total = 0
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)
    return correct / total if total > 0 else 0.0


@torch.no_grad()
def compute_loss(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """
    Compute mean cross-entropy loss over a DataLoader.

    Returns
    -------
    float
        Mean loss.  Returns 0.0 if the dataloader is empty.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = F.cross_entropy(logits, y_batch, reduction="sum")
        total_loss += loss.item()
        total_samples += y_batch.size(0)
    return total_loss / total_samples if total_samples > 0 else 0.0


def compute_drift(
    state_dict_a: Dict[str, torch.Tensor],
    state_dict_b: Dict[str, torch.Tensor],
) -> float:
    """
    Compute the L2 (Euclidean) distance between two model state dicts.

    This quantifies how far the model parameters have moved from a
    reference point (e.g., the baseline model before unlearning).

    Parameters
    ----------
    state_dict_a, state_dict_b : dict
        Two state_dicts with identical keys.

    Returns
    -------
    float
        L2 norm of the flattened parameter difference.
    """
    total = 0.0
    for key in state_dict_a:
        diff = state_dict_a[key].float() - state_dict_b[key].float()
        total += (diff ** 2).sum().item()
    return total ** 0.5


@torch.no_grad()
def membership_inference_score(
    model: nn.Module,
    forget_loader: DataLoader,
    retain_loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Simple membership inference attack (MIA) score for unlearning verification.

    Intuition: After successful unlearning, the model's confidence on
    forgotten data should be indistinguishable from unseen data.  As a
    proxy, we compare mean max-probability on forget vs. retain sets.

    A score close to 0 means the model treats forget data similarly to
    retain data (good unlearning).  A large positive score means the model
    is still confident on forgotten data (unlearning was insufficient).

    Returns
    -------
    float
        confidence_forget - confidence_retain.  Lower is better.

    Note
    ----
    This is a *placeholder* metric.  For rigorous MIA evaluation, consider
    training a shadow model or using the LiRA (Likelihood Ratio Attack)
    framework.  This function gives a quick sanity check.
    """
    model.eval()

    def mean_max_confidence(loader: DataLoader) -> float:
        total_conf = 0.0
        total_n = 0
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            probs = F.softmax(model(X_batch), dim=1)
            total_conf += probs.max(dim=1).values.sum().item()
            total_n += X_batch.size(0)
        return total_conf / total_n if total_n > 0 else 0.0

    conf_forget = mean_max_confidence(forget_loader)
    conf_retain = mean_max_confidence(retain_loader)
    return conf_forget - conf_retain


@torch.no_grad()
def compute_per_class_accuracy(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 2,
) -> Dict[int, float]:
    """
    Compute per-class accuracy.

    Returns
    -------
    dict[int, float]
        Mapping from class label to accuracy in [0, 1].
    """
    model.eval()
    correct = {c: 0 for c in range(num_classes)}
    total = {c: 0 for c in range(num_classes)}
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        preds = model(X_batch).argmax(dim=1)
        for c in range(num_classes):
            mask = y_batch == c
            correct[c] += (preds[mask] == y_batch[mask]).sum().item()
            total[c] += mask.sum().item()
    return {c: correct[c] / total[c] if total[c] > 0 else 0.0 for c in range(num_classes)}
