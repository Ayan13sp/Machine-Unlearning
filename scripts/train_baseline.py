#!/usr/bin/env python3
"""
train_baseline.py — Train the initial baseline model.
======================================================

Usage:
    python scripts/train_baseline.py --config config/default.yaml

This script:
    1. Loads the config.
    2. Generates / loads the dataset via DataHandler.
    3. Builds the ConfigurableNet model.
    4. Trains it using the Trainer.
    5. Saves a checkpoint for later unlearning.
    6. Optionally plots the initial decision boundary.
"""

import argparse
import sys
from pathlib import Path

import yaml
import torch

# Add project root to path so `src` is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_handler import DataHandler
from src.model import ConfigurableNet
from src.trainer import Trainer
from src.logger import Logger
from src.visualizer import Visualizer


def resolve_device(config: dict) -> torch.device:
    """
    Resolve the compute device from config.

    Priority: cuda > mps > cpu (when set to 'auto').
    """
    dev = config.get("device", "auto")
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(dev)


def main():
    parser = argparse.ArgumentParser(description="Train baseline model.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save the trained model checkpoint.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot decision boundary after training (2D data only).",
    )
    args = parser.parse_args()

    # --- Load config ------------------------------------------------------
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = resolve_device(config)
    print(f"[Device] Using: {device}")

    # --- Data -------------------------------------------------------------
    data_handler = DataHandler.from_config(config)
    print(f"[Data]   {data_handler}")

    # --- Model ------------------------------------------------------------
    model = ConfigurableNet.from_config(config)
    print(f"[Model]  {model}")

    # --- Logger -----------------------------------------------------------
    logger = Logger(config)

    # --- Train ------------------------------------------------------------
    trainer = Trainer(model, device, config, logger)
    train_loader = data_handler.get_full_train_loader()
    test_loader = data_handler.get_test_loader()

    print(f"\n{'='*50}")
    print(f"  Training baseline model for {config['training']['epochs']} epochs")
    print(f"{'='*50}\n")

    final_metrics = trainer.train(train_loader, test_loader)

    print(f"\n[Result] Final train_acc={final_metrics['train_acc']:.4f}, "
          f"test_acc={final_metrics.get('test_acc', 'N/A')}")

    # --- Save checkpoint --------------------------------------------------
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = ckpt_dir / "baseline.pt"
    trainer.save_checkpoint(str(ckpt_path))

    # --- Optional: plot initial boundary ----------------------------------
    if args.plot and data_handler.input_dim == 2:
        Visualizer.plot_boundary(
            model,
            data_handler,
            title="Baseline Decision Boundary",
            save_path=str(ckpt_dir / "baseline_boundary.png"),
        )

    logger.finish()
    print("[Done]")


if __name__ == "__main__":
    main()
