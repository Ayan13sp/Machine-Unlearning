"""
logger.py — Unified Logging (Local + Weights & Biases)
=======================================================

Provides a `Logger` class that always logs to local CSV / console, and
optionally mirrors all metrics to Weights & Biases for remote monitoring
on HPC clusters.

W&B Setup Instructions
----------------------
1. Install:   pip install wandb
2. Login:     wandb login          (paste your API key from wandb.ai/authorize)
3. Enable:    In config/default.yaml, set:
                  logging:
                    use_wandb: true
                    wandb_project: "sequential-unlearning"
                    wandb_entity: "your-username"
4. Run:       python scripts/run_unlearning.py --config config/default.yaml

On HPC nodes without internet, use W&B offline mode:
    export WANDB_MODE=offline
    python scripts/run_unlearning.py ...
Then sync later:
    wandb sync outputs/wandb/offline-run-*
"""

import csv
import os
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import matplotlib.pyplot as plt


class Logger:
    """
    Dual-mode logger: local CSV + optional Weights & Biases.

    Parameters
    ----------
    config : dict
        Full config dict (parsed from YAML).
    """

    def __init__(self, config: dict):
        log_cfg = config.get("logging", {})
        self.use_wandb = log_cfg.get("use_wandb", False)
        self.log_interval = log_cfg.get("log_interval", 1)

        # --- Local logging ------------------------------------------------
        self.local_dir = Path(log_cfg.get("local_log_dir", "outputs/logs"))
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.local_dir / "metrics.csv"
        self._csv_file = None
        self._csv_writer = None
        self._csv_header_written = False

        # --- W&B ----------------------------------------------------------
        self._wandb_run = None
        if self.use_wandb:
            self._init_wandb(config, log_cfg)

    def _init_wandb(self, config: dict, log_cfg: dict) -> None:
        """Initialise a W&B run.  Imports wandb only when needed."""
        try:
            import wandb

            self._wandb_run = wandb.init(
                project=log_cfg.get("wandb_project", "sequential-unlearning"),
                entity=log_cfg.get("wandb_entity", None),
                config=config,
                reinit=True,
            )
            print(f"[Logger] W&B run initialised: {wandb.run.url}")
        except ImportError:
            print(
                "[Logger] WARNING: wandb not installed. "
                "Install with `pip install wandb`. Falling back to local-only logging."
            )
            self.use_wandb = False
        except Exception as e:
            print(f"[Logger] WARNING: W&B init failed: {e}. Falling back to local-only.")
            self.use_wandb = False

    # ------------------------------------------------------------------ #
    #  Scalar logging                                                      #
    # ------------------------------------------------------------------ #

    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """
        Log a dictionary of scalar metrics.

        Parameters
        ----------
        metrics : dict
            Keys are metric names, values are scalars.
        step : int
            The current sequential unlearning round index.
        """
        if step % self.log_interval != 0:
            return

        # Console
        parts = [f"[Step {step:>3d}]"]
        for k, v in metrics.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        print("  ".join(parts))

        # CSV
        self._write_csv(metrics, step)

        # W&B
        if self.use_wandb and self._wandb_run is not None:
            import wandb

            wandb.log(metrics, step=step)

    # ------------------------------------------------------------------ #
    #  Image / figure logging                                              #
    # ------------------------------------------------------------------ #

    def log_figure(
        self,
        fig: plt.Figure,
        name: str,
        step: int,
        save_local: bool = True,
    ) -> None:
        """
        Log a matplotlib Figure to W&B and/or save locally.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
        name : str
            Name/key for the figure (e.g. "decision_boundary").
        step : int
        save_local : bool
            Whether to save a PNG locally.
        """
        if save_local:
            figs_dir = self.local_dir / "figures"
            figs_dir.mkdir(parents=True, exist_ok=True)
            path = figs_dir / f"{name}_step{step:04d}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")

        if self.use_wandb and self._wandb_run is not None:
            import wandb

            wandb.log({name: wandb.Image(fig)}, step=step)

    # ------------------------------------------------------------------ #
    #  CSV helpers                                                         #
    # ------------------------------------------------------------------ #

    def _write_csv(self, metrics: Dict[str, Any], step: int) -> None:
        row = {"step": step, **metrics}
        if not self._csv_header_written:
            self._csv_file = open(self.csv_path, "w", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=list(row.keys()))
            self._csv_writer.writeheader()
            self._csv_header_written = True
        self._csv_writer.writerow(row)  # type: ignore[union-attr]
        self._csv_file.flush()  # type: ignore[union-attr]

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def finish(self) -> None:
        """Close all open handles."""
        if self._csv_file is not None:
            self._csv_file.close()
        if self.use_wandb and self._wandb_run is not None:
            import wandb

            wandb.finish()
        print(f"[Logger] Logs saved to {self.local_dir}")
