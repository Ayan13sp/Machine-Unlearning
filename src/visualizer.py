"""
visualizer.py — Decision Boundary & Metric Plotting
=====================================================

Handles all visualisation for the sequential unlearning pipeline.

For 2D toy data:
    - Decision boundary contour plots with retain/forget/test overlays.
    - Accuracy curves (retain, forget, test) over unlearning rounds.
    - Parameter drift curve over rounds.
    - Live interactive updates using matplotlib's interactive mode.
    - Frame saving for GIF/video assembly.

For high-dimensional data:
    - Falls back to metric-only plots (no decision boundary).
    - Figures are logged to W&B as images when enabled.

Usage on headless HPC nodes:
    Set `visualization.live_plot: false` in config/default.yaml.
    All figures will be saved to disk and (if enabled) logged to W&B.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

import numpy as np
import torch
import torch.nn as nn

from .data_handler import DataHandler
from .logger import Logger


class Visualizer:
    """
    Handles all plotting for the sequential unlearning pipeline.

    Parameters
    ----------
    config : dict
        Full config dict.
    """

    def __init__(self, config: dict):
        vis_cfg = config.get("visualization", {})
        self.live_plot = vis_cfg.get("live_plot", True)
        self.plot_interval = vis_cfg.get("plot_interval", 1)
        self.save_frames = vis_cfg.get("save_frames", True)
        self.output_dir = Path(vis_cfg.get("output_dir", "outputs/frames"))
        self.mesh_resolution = vis_cfg.get("mesh_resolution", 200)

        # Choose backend before importing pyplot
        if not self.live_plot:
            matplotlib.use("Agg")  # Non-interactive backend for HPC

        import matplotlib.pyplot as plt
        self.plt = plt

        if self.save_frames:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # Accumulated metrics for curve plotting
        self._steps: List[int] = []
        self._retain_accs: List[float] = []
        self._forget_accs: List[float] = []
        self._test_accs: List[float] = []
        self._drifts: List[float] = []
        self._mia_scores: List[float] = []

        # Figure and axes (created on first call)
        self._fig = None
        self._axes = None

        # Style
        self.plt.style.use("dark_background")

    # ------------------------------------------------------------------ #
    #  Main update entry point                                             #
    # ------------------------------------------------------------------ #

    def update(
        self,
        model: nn.Module,
        data_handler: DataHandler,
        metrics: Dict[str, float],
        step: int,
        logger: Optional[Logger] = None,
    ) -> None:
        """
        Update the visualisation after an unlearning step.

        Parameters
        ----------
        model : nn.Module
        data_handler : DataHandler
        metrics : dict
        step : int
        logger : Logger, optional
        """
        if step % self.plot_interval != 0:
            return

        # Accumulate history
        self._steps.append(step)
        self._retain_accs.append(metrics.get("retain_acc", 0.0))
        self._forget_accs.append(metrics.get("forget_acc", 0.0))
        self._test_accs.append(metrics.get("test_acc", 0.0))
        self._drifts.append(metrics.get("drift_from_baseline", 0.0))
        self._mia_scores.append(metrics.get("mia_score", 0.0))

        # Determine if we can plot decision boundaries (2D data)
        is_2d = data_handler.input_dim == 2

        if is_2d:
            fig = self._plot_full_dashboard(model, data_handler, metrics, step)
        else:
            fig = self._plot_metrics_only(metrics, step)

        # Save frame
        if self.save_frames:
            path = self.output_dir / f"step_{step:04d}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

        # Log to W&B
        if logger:
            logger.log_figure(fig, "dashboard", step, save_local=False)

        # Live display
        if self.live_plot:
            self.plt.pause(0.1)
        else:
            self.plt.close(fig)

    # ------------------------------------------------------------------ #
    #  Full dashboard (2D data)                                            #
    # ------------------------------------------------------------------ #

    def _plot_full_dashboard(
        self,
        model: nn.Module,
        data_handler: DataHandler,
        metrics: Dict[str, float],
        step: int,
    ):
        """Create a 2×2 dashboard: boundary, accuracy curves, drift, MIA."""
        plt = self.plt

        if self._fig is None or not plt.fignum_exists(self._fig.number):
            self._fig, self._axes = plt.subplots(2, 2, figsize=(16, 12))
            if self.live_plot:
                plt.ion()
                plt.show(block=False)

        fig, axes = self._fig, self._axes

        for ax in axes.flat:
            ax.clear()

        # --- Panel 1: Decision Boundary ----------------------------------
        self._plot_decision_boundary(axes[0, 0], model, data_handler, step)

        # --- Panel 2: Accuracy Curves ------------------------------------
        self._plot_accuracy_curves(axes[0, 1])

        # --- Panel 3: Parameter Drift ------------------------------------
        self._plot_drift_curve(axes[1, 0])

        # --- Panel 4: MIA Score ------------------------------------------
        self._plot_mia_curve(axes[1, 1])

        fig.suptitle(
            f"Sequential Unlearning — Step {step + 1}  |  "
            f"Retained: {data_handler.n_retained}  |  "
            f"Forgotten: {data_handler.n_forgotten}",
            fontsize=14,
            fontweight="bold",
            color="#00d4ff",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

        return fig

    # ------------------------------------------------------------------ #
    #  Decision boundary plotting                                          #
    # ------------------------------------------------------------------ #

    def _plot_decision_boundary(
        self,
        ax,
        model: nn.Module,
        data_handler: DataHandler,
        step: int,
    ) -> None:
        """
        Plot the model's decision boundary with data point overlays.
        """
        device = next(model.parameters()).device
        model.eval()

        # Build mesh grid
        X_all = torch.cat([data_handler.X_train, data_handler.X_test], dim=0).numpy()
        margin = 0.5
        x_min, x_max = X_all[:, 0].min() - margin, X_all[:, 0].max() + margin
        y_min, y_max = X_all[:, 1].min() - margin, X_all[:, 1].max() + margin

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, self.mesh_resolution),
            np.linspace(y_min, y_max, self.mesh_resolution),
        )
        grid = torch.tensor(
            np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32
        ).to(device)

        with torch.no_grad():
            logits = model(grid)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(class=1)
            probs = probs.cpu().numpy().reshape(xx.shape)

        # Contour fill
        ax.contourf(
            xx, yy, probs,
            levels=np.linspace(0, 1, 50),
            cmap="RdYlBu_r",
            alpha=0.8,
        )
        # Decision boundary line
        ax.contour(
            xx, yy, probs,
            levels=[0.5],
            colors=["#00ff88"],
            linewidths=2.0,
        )

        # --- Data points -------------------------------------------------
        retain_idx = data_handler.retain_indices
        forget_idx = data_handler.forget_indices

        X_train = data_handler.X_train.numpy()
        y_train = data_handler.y_train.numpy()
        X_test = data_handler.X_test.numpy()
        y_test = data_handler.y_test.numpy()

        # Retained points (filled circles)
        if len(retain_idx) > 0:
            ax.scatter(
                X_train[retain_idx, 0],
                X_train[retain_idx, 1],
                c=y_train[retain_idx],
                cmap="coolwarm",
                edgecolors="white",
                linewidths=0.5,
                s=25,
                alpha=0.8,
                label="Retained",
                zorder=3,
            )

        # Forgotten points (red X markers)
        if len(forget_idx) > 0:
            ax.scatter(
                X_train[forget_idx, 0],
                X_train[forget_idx, 1],
                c="#ff2222",
                marker="x",
                s=40,
                linewidths=1.5,
                alpha=0.9,
                label="Forgotten",
                zorder=4,
            )

        # Test points (triangles, semi-transparent)
        ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=y_test,
            cmap="coolwarm",
            marker="^",
            edgecolors="gray",
            linewidths=0.3,
            s=15,
            alpha=0.4,
            label="Test",
            zorder=2,
        )

        ax.set_title("Decision Boundary", fontsize=12, color="white")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.6)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    # ------------------------------------------------------------------ #
    #  Metric curve plots                                                  #
    # ------------------------------------------------------------------ #

    def _plot_accuracy_curves(self, ax) -> None:
        """Retain / Forget / Test accuracy over unlearning rounds."""
        ax.plot(self._steps, self._retain_accs, "o-", color="#00ff88", label="Retain Acc", linewidth=2)
        ax.plot(self._steps, self._forget_accs, "s--", color="#ff4444", label="Forget Acc", linewidth=2)
        ax.plot(self._steps, self._test_accs, "^:", color="#44aaff", label="Test Acc", linewidth=2)
        ax.set_xlabel("Unlearning Round")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy Degradation", fontsize=12, color="white")
        ax.legend(fontsize=8, framealpha=0.6)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.2)

    def _plot_drift_curve(self, ax) -> None:
        """Parameter drift from baseline over rounds."""
        ax.plot(self._steps, self._drifts, "D-", color="#ffaa00", linewidth=2)
        ax.fill_between(self._steps, 0, self._drifts, alpha=0.15, color="#ffaa00")
        ax.set_xlabel("Unlearning Round")
        ax.set_ylabel("L2 Drift")
        ax.set_title("Parameter Drift from Baseline", fontsize=12, color="white")
        ax.grid(True, alpha=0.2)

    def _plot_mia_curve(self, ax) -> None:
        """Membership Inference Attack score over rounds."""
        ax.plot(self._steps, self._mia_scores, "p-", color="#ff66ff", linewidth=2)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, label="Ideal (0)")
        ax.set_xlabel("Unlearning Round")
        ax.set_ylabel("MIA Score (Δ confidence)")
        ax.set_title("Membership Inference Score", fontsize=12, color="white")
        ax.legend(fontsize=8, framealpha=0.6)
        ax.grid(True, alpha=0.2)

    # ------------------------------------------------------------------ #
    #  Metrics-only dashboard (high-dimensional data)                      #
    # ------------------------------------------------------------------ #

    def _plot_metrics_only(self, metrics: Dict[str, float], step: int):
        """Fallback when data is not 2D (no decision boundary)."""
        plt = self.plt

        if self._fig is None or not plt.fignum_exists(self._fig.number):
            self._fig, self._axes = plt.subplots(1, 3, figsize=(18, 5))
            if self.live_plot:
                plt.ion()
                plt.show(block=False)

        fig, axes = self._fig, self._axes

        for ax in axes.flat:
            ax.clear()

        self._plot_accuracy_curves(axes[0])
        self._plot_drift_curve(axes[1])
        self._plot_mia_curve(axes[2])

        fig.suptitle(
            f"Sequential Unlearning — Step {step + 1} (metrics only)",
            fontsize=14,
            fontweight="bold",
            color="#00d4ff",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        return fig

    # ------------------------------------------------------------------ #
    #  Standalone boundary plot (for use outside the pipeline)             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_boundary(
        model: nn.Module,
        data_handler: DataHandler,
        title: str = "Decision Boundary",
        save_path: Optional[str] = None,
    ) -> None:
        """
        Convenience method: plot a single decision boundary snapshot.

        Usage:
            Visualizer.plot_boundary(model, data_handler, title="Before Unlearning")
        """
        import matplotlib.pyplot as plt

        vis = Visualizer({"visualization": {"live_plot": True, "mesh_resolution": 200}})
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        vis._plot_decision_boundary(ax, model, data_handler, step=0)
        ax.set_title(title, fontsize=14, color="white")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.show()

    def close(self) -> None:
        """Close all figures."""
        self.plt.close("all")

    def show_final(self) -> None:
        """Block and keep the final dashboard open until the user closes it."""
        if self.live_plot and self._fig is not None:
            self.plt.ioff()
            self.plt.show(block=True)
