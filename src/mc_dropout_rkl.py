"""
mc_dropout_rkl.py — MC Dropout + Reverse KL Divergence Unlearning Strategy
============================================================================

This module implements a Bayesian-inspired unlearning strategy that uses
Monte Carlo Dropout to approximate the model's predictive distribution,
then pushes it toward a **Random Teacher's** chaotic output distribution
using the Reverse KL Divergence.

┌─────────────────────────────────────────────────────────────────────┐
│                        MATHEMATICAL OVERVIEW                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Let K = number of classes.                                         │
│                                                                     │
│  1. TARGET DISTRIBUTION — "Random Teacher":                         │
│                                                                     │
│     A freshly-initialised (untrained) neural network with the       │
│     same architecture produces chaotic, input-dependent noise:      │
│                                                                     │
│        p(y|x) = softmax( f_random(x) / τ )                         │
│                                                                     │
│     Temperature τ < 1 sharpens the random logits into spiky,        │
│     non-uniform distributions that break learned patterns.          │
│                                                                     │
│  2. APPROXIMATE POSTERIOR — MC Dropout:                              │
│                                                                     │
│     Run N stochastic forward passes with dropout active:            │
│                                                                     │
│        q(y|x) ≈ (1/N) Σᵢ softmax(f_θᵢ(x))                        │
│                                                                     │
│     where θᵢ ~ Dropout(θ) are different masked weight configs.     │
│     This gives us an empirical approximation of the model's         │
│     predictive distribution, capturing epistemic uncertainty.       │
│                                                                     │
│  3. REVERSE KL DIVERGENCE — "mode-covering":                        │
│                                                                     │
│        KL(p ‖ q) = Σ_y  p(y|x) · log[ p(y|x) / q(y|x) ]          │
│                                                                     │
│     Expanding with p(y|x) = 1/K:                                    │
│                                                                     │
│        KL(p ‖ q) = Σ_y (1/K) · [ log(1/K) - log q(y|x) ]          │
│                  = -log(K) - (1/K) · Σ_y log q(y|x)                │
│                                                                     │
│     Since -log(K) is a constant w.r.t. θ, the gradient-relevant    │
│     part is:                                                        │
│                                                                     │
│        ∇_θ KL(p ‖ q) ∝ -(1/K) · ∇_θ Σ_y log q(y|x)               │
│                                                                     │
│  WHY REVERSE KL (not Forward KL)?                                   │
│                                                                     │
│     Forward KL:  KL(q ‖ p) — "mode-seeking"                        │
│       → q collapses to a single mode where p has mass.              │
│       → Ignores low-probability regions of p.                       │
│       → Would NOT force q to spread across all classes.             │
│                                                                     │
│     Reverse KL:  KL(p ‖ q) — "mode-covering" / "mass-covering"     │
│       → Penalises q whenever p(y) > 0 but q(y) ≈ 0.                │
│       → Since p is uniform, EVERY class has p(y) = 1/K > 0.        │
│       → Forces q to assign non-zero probability to ALL classes.     │
│       → This WIDENS q's variance → effective forgetting.            │
│                                                                     │
│  4. COMBINED LOSS:                                                   │
│                                                                     │
│     L = λ_forget · KL(p ‖ q_forget)                                │
│       + λ_retain · CE(q_retain, y_retain)                           │
│                                                                     │
│     The retain anchor prevents catastrophic forgetting of           │
│     information that should be preserved.                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

Usage:
    from src.mc_dropout_rkl import mc_dropout_reverse_kl

    engine = UnlearningEngine(model, data_handler, device, config)
    engine.register_strategy("mc_dropout_rkl", mc_dropout_reverse_kl)
    config["unlearning"]["strategy"] = "mc_dropout_rkl"

Important: The model MUST have dropout > 0 for MC sampling to work.
           Set model.dropout > 0 in config/default.yaml.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .model import ConfigurableNet


def mc_dropout_reverse_kl(
    model: nn.Module,
    forget_loader: DataLoader,
    retain_loader: DataLoader,
    config: dict,
    device: torch.device,
) -> None:
    """
    Unlearn via MC Dropout + Reverse KL Divergence.

    Pushes the model's predictive distribution on forgotten data toward
    a uniform distribution (= maximum ignorance), while anchoring
    performance on retained data via cross-entropy.

    Parameters
    ----------
    model : nn.Module
        The model to unlearn from.  Must have dropout layers.
    forget_loader : DataLoader
        Data to forget.
    retain_loader : DataLoader
        Data to retain (anchor).
    config : dict
        Full config dict.  Reads from config["unlearning"]:
            - mc_n_samples  : int   (default 10)  — MC forward passes
            - unlearn_lr    : float (default 1e-3) — learning rate
            - unlearn_steps : int   (default 5)    — optimisation steps
            - retain_weight : float (default 1.0)  — λ_retain
            - forget_weight : float (default 1.0)  — λ_forget
            - max_grad_norm : float (default 1.0)  — gradient clipping
    device : torch.device
        Target device.
    """
    ul_cfg = config.get("unlearning", {})

    # ------------------------------------------------------------------ #
    #  Hyperparameters                                                     #
    # ------------------------------------------------------------------ #
    N             = ul_cfg.get("mc_n_samples", 10)      # MC forward passes
    lr            = ul_cfg.get("unlearn_lr", 1e-3)
    steps         = ul_cfg.get("unlearn_steps", 5)
    retain_weight = ul_cfg.get("retain_weight", 1.0)    # λ_retain
    forget_weight = ul_cfg.get("forget_weight", 1.0)    # λ_forget
    max_grad_norm = ul_cfg.get("max_grad_norm", 1.0)
    temperature   = ul_cfg.get("teacher_temperature", 0.2)  # τ for sharpening

    # ------------------------------------------------------------------ #
    #  Layer-Selective Freezing                                             #
    # ------------------------------------------------------------------ #
    #  When unlearn_last_n_layers is set, only the last N Linear layers    #
    #  (counting from the output) receive gradient updates.  Early layers  #
    #  that learn generic features are frozen, making forgetting more       #
    #  surgical and reducing collateral damage to retained knowledge.       #
    # ------------------------------------------------------------------ #
    unlearn_last_n = ul_cfg.get("unlearn_last_n_layers", None)

    frozen_params = []  # Track params we froze so we can restore them later
    if unlearn_last_n is not None:
        # Collect all Linear layers in the model's network
        linear_layers = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        ]
        n_linear = len(linear_layers)
        n_to_freeze = max(0, n_linear - unlearn_last_n)

        # Freeze the first (n_linear - unlearn_last_n) Linear layers
        frozen_layer_names = {name for name, _ in linear_layers[:n_to_freeze]}
        for pname, param in model.named_parameters():
            # Check if this param belongs to a frozen layer
            # pname looks like "network.0.weight" — extract module path
            module_name = ".".join(pname.split(".")[:-1])  # e.g. "network.0"
            if module_name in frozen_layer_names:
                if param.requires_grad:
                    param.requires_grad = False
                    frozen_params.append(param)

        print(f"  [Layer-Selective] {n_linear} Linear layers total, "
              f"unlearning last {unlearn_last_n}, "
              f"freezing {n_to_freeze} early layers "
              f"({len(frozen_params)} params frozen)")

    # Build optimizer with only unfrozen parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=lr)
    retain_iter = iter(retain_loader)

    # ------------------------------------------------------------------ #
    #  Random Teacher — spawn a fresh, untrained model                     #
    # ------------------------------------------------------------------ #
    #  FIX 1 (Clone Bug): Build from config, NOT by copying the trained   #
    #  model.  Then explicitly call reset_parameters() on every layer to  #
    #  guarantee the weights are purely random.                            #
    # ------------------------------------------------------------------ #
    model_cfg = config.get("model", {})
    teacher = ConfigurableNet(
        layer_sizes=model_cfg["layer_sizes"],
        activation=model_cfg.get("activation", "relu"),
        dropout=0.0,  # No dropout — we want deterministic chaos
    )

    # Explicitly reinitialise ALL weights to guarantee randomness.
    # ConfigurableNet.__init__ calls Xavier init, but we force a
    # reset here to be absolutely certain no trained weights survive.
    for module in teacher.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    teacher = teacher.to(device)
    teacher.eval()   # Deterministic forward pass (no dropout noise)

    # Freeze — the teacher must never be updated
    for param in teacher.parameters():
        param.requires_grad = False

    for step in range(steps):
        for X_forget, _ in forget_loader:
            X_forget = X_forget.to(device)
            batch_size = X_forget.size(0)

            # ============================================================ #
            #  STEP 1: MC Dropout — Approximate q(y|x) on forget data      #
            # ============================================================ #
            #                                                                #
            #  We need dropout ACTIVE → model.train().                       #
            #  Run N stochastic forward passes through the network.          #
            #  Each pass uses a different random dropout mask, giving us      #
            #  N samples from the approximate posterior over weights.         #
            #                                                                #
            #  q(y|x) ≈ (1/N) Σᵢ softmax(logitsᵢ)                          #
            # ============================================================ #

            model.train()  # <-- CRITICAL: keeps dropout ON

            # Collect softmax outputs from N stochastic passes
            # Shape: (N, batch_size, num_classes)
            mc_softmax_samples = []

            for _ in range(N):
                logits_i = model(X_forget)                       # (B, K)
                softmax_i = F.softmax(logits_i, dim=1)           # (B, K)
                mc_softmax_samples.append(softmax_i)

            # Stack → (N, B, K), then mean over MC dimension → (B, K)
            mc_stack = torch.stack(mc_softmax_samples, dim=0)    # (N, B, K)
            q = mc_stack.mean(dim=0)                              # (B, K)

            # ============================================================ #
            #  STEP 2: Random Teacher target — sharp chaotic noise          #
            # ============================================================ #
            #                                                                #
            #  FIX 2 (Softmax Flatline): Xavier-init logits are tiny, so    #
            #  softmax(logits) ≈ Uniform(1/K) — a flat, uninformative       #
            #  target.  Dividing by a low temperature τ (e.g. 0.2)          #
            #  amplifies the random logits by 5×, producing sharp,          #
            #  chaotic spikes like [35%, 2%, 15%, ...] instead of a         #
            #  flat 10% line.  This gives the KL loss meaningful,           #
            #  input-dependent gradients that actually break the learned    #
            #  decision boundary.                                           #
            #                                                                #
            #  FIX 3: .detach() ensures no gradients flow into the          #
            #  frozen teacher — it is a pure noise source.                  #
            # ============================================================ #

            with torch.no_grad():
                teacher_logits = teacher(X_forget)                # (B, K)
                p = F.softmax(teacher_logits / temperature, dim=1)  # sharp spikes
            p = p.detach()                                        # (B, K)

            # ============================================================ #
            #  STEP 3: Reverse KL Divergence — KL(p ‖ q)                   #
            # ============================================================ #
            #                                                                #
            #  KL(p ‖ q) = Σ_y  p(y) · log[ p(y) / q(y) ]                  #
            #            = Σ_y  p(y) · [ log p(y) - log q(y) ]              #
            #                                                                #
            #  With the Random Teacher, p(y|x) varies per sample, so       #
            #  no terms vanish.  We compute the full KL without             #
            #  simplification.                                              #
            #                                                                #
            #  Because p is now a per-sample distribution from the          #
            #  Random Teacher (not a constant), every term contributes      #
            #  gradient signal.                                             #
            #                                                                #
            #  Clamp q to avoid log(0) = -inf:                               #
            # ============================================================ #

            q_clamped = q.clamp(min=1e-8)                         # numerical safety
            log_q = q_clamped.log()                               # (B, K)
            log_p = p.log()                                       # (B, K) = log(1/K)

            # KL(p ‖ q) = Σ_y p(y) * (log p(y) - log q(y))
            # Per-sample KL, then mean over the batch
            kl_per_sample = (p * (log_p - log_q)).sum(dim=1)      # (B,)
            reverse_kl_loss = kl_per_sample.mean()                # scalar

            # ============================================================ #
            #  STEP 4: Retain Anchor — CE loss on one batch of retain data  #
            # ============================================================ #
            #                                                                #
            #  Without this, the model's weights drift too far and           #
            #  retained data performance collapses.  We grab one batch       #
            #  from the retain set and compute standard cross-entropy.       #
            # ============================================================ #

            try:
                X_retain, y_retain = next(retain_iter)
            except StopIteration:
                retain_iter = iter(retain_loader)
                X_retain, y_retain = next(retain_iter)

            X_retain, y_retain = X_retain.to(device), y_retain.to(device)

            # Standard forward pass (with dropout for consistency,
            # though you could also do model.eval() here)
            retain_logits = model(X_retain)
            retain_loss = F.cross_entropy(retain_logits, y_retain)

            # ============================================================ #
            #  STEP 5: Combined Loss & Backpropagation                      #
            # ============================================================ #
            #                                                                #
            #  L = λ_forget · KL(p ‖ q)  +  λ_retain · CE(retain)          #
            #                                                                #
            #  Minimising KL(p ‖ q) forces q → p = Random Teacher noise.   #
            #  Minimising CE(retain) preserves performance on kept data.    #
            # ============================================================ #

            total_loss = (forget_weight * reverse_kl_loss) + (retain_weight * retain_loss)

            optimizer.zero_grad()
            total_loss.backward()

            # Clip gradients to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

    # ------------------------------------------------------------------ #
    #  Restore requires_grad on frozen layers                              #
    # ------------------------------------------------------------------ #
    #  The layer-selective freezing is scoped to this function only.        #
    #  We restore all params so evaluation / future steps work normally.   #
    # ------------------------------------------------------------------ #
    for param in frozen_params:
        param.requires_grad = True
