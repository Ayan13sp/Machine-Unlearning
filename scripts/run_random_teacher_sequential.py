#!/usr/bin/env python3
"""
run_random_teacher_sequential.py
=================================

End-to-end script that:
  1. Loads baseline model & MNIST data
  2. Runs sequential unlearning with MC-Dropout + Reverse-KL ("Random Teacher")
  3. After EVERY deletion round captures:
       • t-SNE decision boundary (2D projection of high-dim features)
       • Accuracy degradation  (retain / forget / test)
       • Parameter drift from baseline  (L2 norm)
       • Membership inference score  (Δ confidence)
  4. Produces a publication-quality composite figure

Usage:
    python scripts/run_random_teacher_sequential.py
    python scripts/run_random_teacher_sequential.py --lambda_forget 5.0 --teacher_temperature 0.3 --run_name grid_L5.0_T0.3
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")            # headless-safe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from sklearn.manifold import TSNE

# ── project path ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_handler import DataHandler
from src.model import ConfigurableNet
from src.unlearning_engine import UnlearningEngine
from src.mc_dropout_rkl import mc_dropout_reverse_kl
from src.metrics import (
    compute_accuracy,
    compute_drift,
    membership_inference_score,
)


# ── helpers ───────────────────────────────────────────────────────────

def extract_penultimate_features(model, loader, device, max_samples=2000):
    """
    Run data through the model up to the penultimate layer and return
    (features, labels, predictions).
    """
    model.eval()
    # Build a hook-free "feature extractor" from all layers except the last Linear
    layers = list(model.network.children())
    # Find the last Linear layer index
    last_linear_idx = None
    for i in reversed(range(len(layers))):
        if isinstance(layers[i], torch.nn.Linear):
            last_linear_idx = i
            break
    feature_net = torch.nn.Sequential(*layers[:last_linear_idx])

    feats, labels, preds = [], [], []
    n_collected = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            h = feature_net(X_batch)                 # penultimate features
            logits = model(X_batch)
            pred = logits.argmax(dim=1)
            feats.append(h.cpu().numpy())
            labels.append(y_batch.cpu().numpy())
            preds.append(pred.cpu().numpy())
            n_collected += X_batch.size(0)
            if n_collected >= max_samples:
                break
    feats = np.concatenate(feats)[:max_samples]
    labels = np.concatenate(labels)[:max_samples]
    preds = np.concatenate(preds)[:max_samples]
    return feats, labels, preds


def tsne_boundary_plot(ax, model, retain_loader, forget_loader, test_loader,
                       device, round_idx, total_rounds):
    """
    Project penultimate features to 2-D via t-SNE and colour by
    predicted class, marking retained / forgotten / test differently.
    """
    # Collect features from each split
    f_ret, l_ret, p_ret = extract_penultimate_features(model, retain_loader, device, 800)
    f_for, l_for, p_for = extract_penultimate_features(model, forget_loader, device, 400)
    f_tst, l_tst, p_tst = extract_penultimate_features(model, test_loader, device, 400)

    all_feats = np.concatenate([f_ret, f_for, f_tst])
    all_preds = np.concatenate([p_ret, p_for, p_tst])

    n_ret = len(f_ret)
    n_for = len(f_for)

    # t-SNE (perplexity scaled to dataset size)
    perp = min(30, max(5, len(all_feats) // 10))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42,
                learning_rate="auto", init="pca", n_iter=800)
    emb = tsne.fit_transform(all_feats)

    emb_ret = emb[:n_ret]
    emb_for = emb[n_ret:n_ret + n_for]
    emb_tst = emb[n_ret + n_for:]

    # Plot retained
    scatter_ret = ax.scatter(
        emb_ret[:, 0], emb_ret[:, 1],
        c=p_ret, cmap="tab10", s=12, alpha=0.55,
        edgecolors="white", linewidths=0.15, zorder=3, label="Retained",
    )
    # Plot forgotten
    if n_for > 0:
        ax.scatter(
            emb_for[:, 0], emb_for[:, 1],
            c="#ff2244", marker="x", s=28, linewidths=1.0,
            alpha=0.85, zorder=4, label="Forgotten",
        )
    # Plot test
    ax.scatter(
        emb_tst[:, 0], emb_tst[:, 1],
        c=p_tst, cmap="tab10", marker="^", s=14, alpha=0.30,
        edgecolors="gray", linewidths=0.15, zorder=2, label="Test",
    )
    ax.set_title(
        f"Decision Boundary (t-SNE) — Round {round_idx + 1}/{total_rounds}",
        fontsize=11, fontweight="bold", color="white", pad=8,
    )
    ax.legend(fontsize=7, loc="upper right", framealpha=0.5,
              facecolor="#1a1a2e", edgecolor="#444")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#333")


# ── CLI argument parsing ─────────────────────────────────────────────

def parse_args():
    """
    Parse optional CLI overrides for hyperparameter grid search.

    All arguments are optional — when omitted the script falls back
    to the values in config/default.yaml, preserving full backward
    compatibility.
    """
    parser = argparse.ArgumentParser(
        description="Run Random Teacher sequential unlearning."
    )
    parser.add_argument(
        "--lambda_forget", type=float, default=None,
        help="Override forget_weight (λ_forget) from config.",
    )
    parser.add_argument(
        "--teacher_temperature", type=float, default=None,
        help="Override teacher_temperature (τ) from config.",
    )
    parser.add_argument(
        "--unlearn_last_n_layers", type=int, default=None,
        help="Layer-selective unlearning: only update the last N Linear layers."
             " Default: None (all layers).",
    )
    parser.add_argument(
        "--run_name", type=str, default=None,
        help="Unique run name; outputs are saved under outputs/<run_name>/.",
    )
    return parser.parse_args()


# ── main ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ─── Load config ─────────────────────────────────────────────────
    config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Force random-teacher strategy
    config["unlearning"]["strategy"] = "mc_dropout_rkl"

    # ─── CLI overrides (for grid search) ─────────────────────────────
    if args.lambda_forget is not None:
        config["unlearning"]["forget_weight"] = args.lambda_forget
    if args.teacher_temperature is not None:
        config["unlearning"]["teacher_temperature"] = args.teacher_temperature
    if args.unlearn_last_n_layers is not None:
        config["unlearning"]["unlearn_last_n_layers"] = args.unlearn_last_n_layers

    run_name = args.run_name  # may be None → use default output paths

    device_str = config.get("device", "auto")
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    print(f"[Device] {device}")

    # ─── Data ────────────────────────────────────────────────────────
    data_handler = DataHandler.from_config(config)
    print(f"[Data]   {data_handler}")

    # ─── Model (from baseline checkpoint) ────────────────────────────
    ckpt_path = PROJECT_ROOT / "checkpoints" / "baseline.pt"
    model = ConfigurableNet.from_config(config)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    print(f"[Model]  {model}")

    # ─── Engine ──────────────────────────────────────────────────────
    engine = UnlearningEngine(model, data_handler, device, config)
    engine.register_strategy("mc_dropout_rkl", mc_dropout_reverse_kl)

    ul_cfg = config["unlearning"]
    n_rounds = ul_cfg["sequential_rounds"]
    n_forget = ul_cfg["forget_per_round"]
    forget_mode = ul_cfg["forget_mode"]
    target_class = ul_cfg.get("target_class", None)

    # ─── Collect metrics per round ───────────────────────────────────
    rounds_list      = []
    retain_accs      = []
    forget_accs      = []
    test_accs        = []
    drift_values     = []
    mia_scores       = []
    boundary_data    = []   # list of (emb_ret, emb_for, emb_tst, p_ret, p_for, p_tst)

    print(f"\n{'═'*60}")
    print(f"  Random Teacher Sequential Deletion — {n_rounds} rounds")
    print(f"  Strategy: {ul_cfg['strategy']}")
    print(f"  λ_forget: {ul_cfg['forget_weight']}  |  τ_teacher: {ul_cfg.get('teacher_temperature', 0.2)}")
    layer_sel = ul_cfg.get('unlearn_last_n_layers', None)
    print(f"  Layer-selective: {'last ' + str(layer_sel) + ' layers' if layer_sel else 'all layers'}")
    print(f"  Forget mode: {forget_mode}, {n_forget} pts/round")
    if run_name:
        print(f"  Run name: {run_name}")
    print(f"{'═'*60}\n")

    for r in range(n_rounds):
        # Select & mark forget indices
        forget_indices = data_handler.select_forget_indices(
            n=n_forget, mode=forget_mode, target_class=target_class, seed=r,
        )
        data_handler.mark_for_unlearning(forget_indices)
        print(f"─── Round {r+1}/{n_rounds} │ Forgetting {len(forget_indices)} │ "
              f"Total forgotten: {data_handler.n_forgotten} ───")

        # Run unlearning step
        metrics = engine.unlearn_step(r)

        # Store scalar metrics
        rounds_list.append(r + 1)
        retain_accs.append(metrics["retain_acc"])
        forget_accs.append(metrics["forget_acc"])
        test_accs.append(metrics["test_acc"])
        drift_values.append(metrics["drift_from_baseline"])
        mia_scores.append(metrics["mia_score"])

        # --- t-SNE snapshot -----------------------------------------------
        retain_loader = data_handler.get_retain_loader()
        forget_loader = data_handler.get_forget_loader()
        test_loader   = data_handler.get_test_loader()

        f_ret, l_ret, p_ret = extract_penultimate_features(
            model, retain_loader, device, 800)
        f_for, l_for, p_for = extract_penultimate_features(
            model, forget_loader, device, 400)
        f_tst, l_tst, p_tst = extract_penultimate_features(
            model, test_loader, device, 400)

        all_feats = np.concatenate([f_ret, f_for, f_tst])
        perp = min(30, max(5, len(all_feats) // 10))
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42,
                    learning_rate="auto", init="pca", n_iter=800)
        emb = tsne.fit_transform(all_feats)

        n_r, n_f = len(f_ret), len(f_for)
        boundary_data.append({
            "emb_ret": emb[:n_r],
            "emb_for": emb[n_r:n_r + n_f],
            "emb_tst": emb[n_r + n_f:],
            "p_ret": p_ret,
            "p_for": p_for,
            "p_tst": p_tst,
        })

        print(f"   retain_acc={metrics['retain_acc']:.4f}  "
              f"forget_acc={metrics['forget_acc']:.4f}  "
              f"test_acc={metrics['test_acc']:.4f}  "
              f"drift={metrics['drift_from_baseline']:.2f}  "
              f"mia={metrics['mia_score']:.4f}")

    # ═════════════════════════════════════════════════════════════════
    #  VISUALISATION
    # ═════════════════════════════════════════════════════════════════
    print("\n[Viz] Generating composite figure …")

    plt.style.use("dark_background")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })

    # Layout: top row = t-SNE boundaries per round, bottom row = 3 metric panels
    n_boundary_cols = min(n_rounds, 5)  # cap to 5 columns for readability
    fig = plt.figure(figsize=(4.5 * n_boundary_cols, 12))
    gs = GridSpec(2, n_boundary_cols, figure=fig, height_ratios=[1.1, 1],
                  hspace=0.32, wspace=0.28)

    # ── NEON COLOUR PALETTE ──────────────────────────────────────────
    C_RETAIN  = "#00ff88"
    C_FORGET  = "#ff2244"
    C_TEST    = "#44aaff"
    C_DRIFT   = "#ffaa00"
    C_MIA     = "#ff66ff"
    C_ACCENT  = "#00d4ff"

    # ── TOP ROW: t-SNE Decision Boundaries ───────────────────────────
    # Show up to n_boundary_cols rounds (evenly spaced if more than 5)
    if n_rounds <= n_boundary_cols:
        show_indices = list(range(n_rounds))
    else:
        show_indices = np.linspace(0, n_rounds - 1, n_boundary_cols, dtype=int).tolist()

    for col_i, r_idx in enumerate(show_indices):
        ax = fig.add_subplot(gs[0, col_i])
        bd = boundary_data[r_idx]

        # retained points (coloured by predicted class)
        ax.scatter(
            bd["emb_ret"][:, 0], bd["emb_ret"][:, 1],
            c=bd["p_ret"], cmap="tab10", s=10, alpha=0.50,
            edgecolors="white", linewidths=0.12, zorder=3,
        )
        # forgotten points (red X)
        if len(bd["emb_for"]) > 0:
            ax.scatter(
                bd["emb_for"][:, 0], bd["emb_for"][:, 1],
                c=C_FORGET, marker="x", s=24, linewidths=0.9,
                alpha=0.80, zorder=4,
            )
        # test points (faint triangles)
        ax.scatter(
            bd["emb_tst"][:, 0], bd["emb_tst"][:, 1],
            c=bd["p_tst"], cmap="tab10", marker="^", s=10,
            alpha=0.25, edgecolors="gray", linewidths=0.1, zorder=2,
        )
        ax.set_title(
            f"Round {r_idx + 1}  (−{(r_idx+1)*n_forget} pts)",
            fontsize=10, fontweight="bold", color="white", pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#333")

    # Legend for boundary panels (add to last boundary axis)
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RETAIN,
               markersize=6, label="Retained", linestyle="None"),
        Line2D([0], [0], marker="x", color=C_FORGET,
               markersize=6, label="Forgotten", linestyle="None"),
        Line2D([0], [0], marker="^", color="gray",
               markersize=6, label="Test", linestyle="None"),
    ]
    fig.axes[len(show_indices) - 1].legend(
        handles=legend_elements, fontsize=7, loc="lower right",
        framealpha=0.4, facecolor="#1a1a2e", edgecolor="#444",
    )

    # ── BOTTOM-LEFT: Accuracy Degradation ────────────────────────────
    n_metric_cols = 3
    ax_acc = fig.add_subplot(gs[1, :max(1, n_boundary_cols // 3)])
    ax_acc.plot(rounds_list, retain_accs, "o-", color=C_RETAIN, lw=2.2,
                label="Retain Acc", markersize=6)
    ax_acc.plot(rounds_list, test_accs, "^:", color=C_TEST, lw=2.0,
                label="Test Acc", markersize=6)
    ax_acc.plot(rounds_list, forget_accs, "s--", color=C_FORGET, lw=2.2,
                label="Forget Acc", markersize=6)
    ax_acc.set_ylim(-0.05, 1.08)
    ax_acc.set_xlabel("Unlearning Round")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Accuracy Degradation", fontsize=12,
                     fontweight="bold", color="white")
    ax_acc.set_xticks(rounds_list)
    ax_acc.grid(True, alpha=0.15, color="#555")
    ax_acc.legend(fontsize=8, framealpha=0.5, facecolor="#1a1a2e",
                  edgecolor="#444")

    # ── BOTTOM-MIDDLE: Parameter Drift ───────────────────────────────
    mid_start = max(1, n_boundary_cols // 3)
    mid_end   = max(2, 2 * n_boundary_cols // 3)
    ax_drift = fig.add_subplot(gs[1, mid_start:mid_end])
    ax_drift.plot(rounds_list, drift_values, "D-", color=C_DRIFT, lw=2.2,
                  markersize=6)
    ax_drift.fill_between(rounds_list, 0, drift_values, alpha=0.12,
                          color=C_DRIFT)
    ax_drift.set_xlabel("Unlearning Round")
    ax_drift.set_ylabel("L2 Drift")
    ax_drift.set_title("Parameter Drift from Baseline", fontsize=12,
                       fontweight="bold", color="white")
    ax_drift.set_xticks(rounds_list)
    ax_drift.grid(True, alpha=0.15, color="#555")

    # ── BOTTOM-RIGHT: MIA Score ──────────────────────────────────────
    ax_mia = fig.add_subplot(gs[1, mid_end:n_boundary_cols])
    ax_mia.plot(rounds_list, mia_scores, "p-", color=C_MIA, lw=2.2,
                markersize=7)
    ax_mia.axhline(y=0, color="gray", linestyle="--", alpha=0.6,
                   label="Ideal (0)")
    ax_mia.set_xlabel("Unlearning Round")
    ax_mia.set_ylabel("MIA Δ Confidence")
    ax_mia.set_title("Membership Inference Score", fontsize=12,
                     fontweight="bold", color="white")
    ax_mia.set_xticks(rounds_list)
    ax_mia.grid(True, alpha=0.15, color="#555")
    ax_mia.legend(fontsize=8, framealpha=0.5, facecolor="#1a1a2e",
                  edgecolor="#444")

    # ── Super title ──────────────────────────────────────────────────
    fig.suptitle(
        "Sequential Deletion — Random Teacher Unlearning (MC-Dropout + Reverse KL)",
        fontsize=16, fontweight="bold", color=C_ACCENT, y=0.97,
    )

    # ── Save ─────────────────────────────────────────────────────────
    if run_name:
        out_dir = PROJECT_ROOT / "outputs" / run_name
    else:
        out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "random_teacher_sequential_dashboard.png"
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[Saved] Dashboard → {out_path}")

    # Also save individual per-round boundary frames
    frames_dir = out_dir / "frames_random_teacher"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for r_idx in range(n_rounds):
        fig_r, ax_r = plt.subplots(1, 1, figsize=(6, 5))
        fig_r.patch.set_facecolor("#0d1117")
        ax_r.set_facecolor("#0d1117")
        bd = boundary_data[r_idx]
        ax_r.scatter(bd["emb_ret"][:, 0], bd["emb_ret"][:, 1],
                     c=bd["p_ret"], cmap="tab10", s=14, alpha=0.55,
                     edgecolors="white", linewidths=0.15)
        if len(bd["emb_for"]) > 0:
            ax_r.scatter(bd["emb_for"][:, 0], bd["emb_for"][:, 1],
                         c=C_FORGET, marker="x", s=30, linewidths=1.0, alpha=0.85)
        ax_r.scatter(bd["emb_tst"][:, 0], bd["emb_tst"][:, 1],
                     c=bd["p_tst"], cmap="tab10", marker="^", s=12,
                     alpha=0.28, edgecolors="gray", linewidths=0.12)
        ax_r.set_title(
            f"Round {r_idx+1}/{n_rounds}  |  Forgotten: {(r_idx+1)*n_forget}  |  "
            f"Retain: {retain_accs[r_idx]:.2%}  Forget: {forget_accs[r_idx]:.2%}",
            fontsize=10, color="white", fontweight="bold",
        )
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        for spine in ax_r.spines.values():
            spine.set_color("#333")
        frame_path = frames_dir / f"round_{r_idx+1:02d}.png"
        fig_r.savefig(str(frame_path), dpi=150, bbox_inches="tight",
                      facecolor=fig_r.get_facecolor())
        plt.close(fig_r)
    print(f"[Saved] {n_rounds} per-round frames → {frames_dir}/")

    # ── Summary table ────────────────────────────────────────────────
    print(f"\n{'═'*70}")
    print(f" {'Round':>5} │ {'Retain':>8} │ {'Forget':>8} │ {'Test':>8} │ {'L2 Drift':>10} │ {'MIA':>8}")
    print(f"{'─'*70}")
    for i in range(n_rounds):
        print(f" {rounds_list[i]:>5} │ {retain_accs[i]:>8.4f} │ {forget_accs[i]:>8.4f} │ "
              f"{test_accs[i]:>8.4f} │ {drift_values[i]:>10.2f} │ {mia_scores[i]:>8.4f}")
    print(f"{'═'*70}")
    print("[Done]")


if __name__ == "__main__":
    main()
