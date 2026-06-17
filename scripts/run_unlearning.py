#!/usr/bin/env python3
"""
run_unlearning.py — Execute Sequential Machine Unlearning
==========================================================

Usage:
    python scripts/run_unlearning.py --config config/default.yaml \\
                                     --checkpoint checkpoints/baseline.pt

This script:
    1. Loads the config and baseline model checkpoint.
    2. Rebuilds the DataHandler and Visualizer.
    3. Instantiates the UnlearningEngine with the chosen strategy.
    4. Runs the sequential unlearning loop, producing live visualisation
       and/or W&B logs at each step.

Typical workflow:
    # Step 1: Train baseline
    python scripts/train_baseline.py --config config/default.yaml

    # Step 2: Run sequential unlearning
    python scripts/run_unlearning.py --config config/default.yaml \\
                                     --checkpoint checkpoints/baseline.pt

To change the unlearning strategy, edit config/default.yaml:
    unlearning:
      strategy: "gradient_ascent"   # or "fisher", "fine_tune", "custom"
"""

import argparse
import sys
from pathlib import Path

import yaml
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_handler import DataHandler
from src.model import ConfigurableNet
from src.unlearning_engine import UnlearningEngine
from src.visualizer import Visualizer
from src.logger import Logger
from src.mc_dropout_rkl import mc_dropout_reverse_kl


def resolve_device(config: dict) -> torch.device:
    """Resolve the compute device from config."""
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
    parser = argparse.ArgumentParser(description="Run sequential unlearning.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/baseline.pt",
        help="Path to the trained baseline model checkpoint.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="Override unlearning strategy (gradient_ascent, fisher, fine_tune).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Override number of sequential unlearning rounds.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable live plotting (useful for HPC / headless runs).",
    )
    args = parser.parse_args()

    # --- Load config ------------------------------------------------------
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # CLI overrides
    if args.strategy:
        config["unlearning"]["strategy"] = args.strategy
    if args.rounds:
        config["unlearning"]["sequential_rounds"] = args.rounds
    if args.no_plot:
        config["visualization"]["live_plot"] = False

    device = resolve_device(config)
    print(f"[Device] Using: {device}")

    # --- Data -------------------------------------------------------------
    data_handler = DataHandler.from_config(config)
    print(f"[Data]   {data_handler}")

    # --- Model (load from checkpoint) ------------------------------------
    model = ConfigurableNet.from_config(config)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    print(f"[Model]  {model}")
    print(f"[Ckpt]   Loaded from: {args.checkpoint}")

    # --- Logger -----------------------------------------------------------
    logger = Logger(config)

    # --- Visualizer -------------------------------------------------------
    visualizer = Visualizer(config)

    # --- Unlearning Engine ------------------------------------------------
    engine = UnlearningEngine(model, data_handler, device, config)
    engine.register_strategy("mc_dropout_rkl", mc_dropout_reverse_kl)

    # --- Run --------------------------------------------------------------
    history = engine.run_sequential(visualizer=visualizer, logger=logger)

    # --- Save results -----------------------------------------------------
    logger.finish()
    visualizer.show_final()

    # Save final model state
    final_path = Path("checkpoints") / "after_unlearning.pt"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "unlearning_history": history,
        },
        str(final_path),
    )
    print(f"[Saved]  Final model → {final_path}")
    print("[Done]")


if __name__ == "__main__":
    main()
