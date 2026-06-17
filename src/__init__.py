"""
Sequential Machine Unlearning — Core Package
=============================================

Modules:
    data_handler      — Dataset generation, retain/forget set management
    model             — Configurable neural network architectures
    trainer           — Baseline supervised training loop
    unlearning_engine — Sequential unlearning strategies
    visualizer        — Decision boundary and metric plotting
    metrics           — Evaluation utilities (accuracy, drift, MIA)
    logger            — W&B + local logging abstraction
"""

from .data_handler import DataHandler
from .model import ConfigurableNet
from .trainer import Trainer
from .unlearning_engine import UnlearningEngine
from .visualizer import Visualizer
from .metrics import compute_accuracy, compute_loss, compute_drift
from .logger import Logger
from .mc_dropout_rkl import mc_dropout_reverse_kl

__all__ = [
    "DataHandler",
    "ConfigurableNet",
    "Trainer",
    "UnlearningEngine",
    "Visualizer",
    "compute_accuracy",
    "compute_loss",
    "compute_drift",
    "Logger",
    "mc_dropout_reverse_kl",
]
