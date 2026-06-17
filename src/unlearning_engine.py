"""
unlearning_engine.py — Sequential Unlearning Strategies
========================================================

The core of the framework.  Implements multiple unlearning strategies behind
a unified interface, and orchestrates the sequential unlearning loop.

Strategies:
    1. gradient_ascent  — Maximise loss on the forget set.
    2. fisher           — Perturb weights using diagonal Fisher Information.
    3. fine_tune        — Naively fine-tune on the retain set only.
    4. custom           — User-registered callable.

Adding your own strategy:
    engine = UnlearningEngine(model, data_handler, device, config)
    engine.register_strategy("my_method", my_unlearning_fn)
    # my_unlearning_fn signature:
    #   def my_unlearning_fn(model, forget_loader, retain_loader, config, device) -> None
"""

import copy
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .data_handler import DataHandler
from .metrics import compute_accuracy, compute_loss, compute_drift, membership_inference_score


class UnlearningEngine:
    """
    Orchestrates sequential machine unlearning.

    Parameters
    ----------
    model : nn.Module
        The trained model to unlearn from.
    data_handler : DataHandler
        Manages retain/forget splits.
    device : torch.device
        Target device.
    config : dict
        Full config dict.
    """

    def __init__(
        self,
        model: nn.Module,
        data_handler: DataHandler,
        device: torch.device,
        config: dict,
    ):
        self.model = model.to(device)
        self.data_handler = data_handler
        self.device = device
        self.config = config
        self.ul_cfg = config["unlearning"]

        # Snapshot of the baseline model (before any unlearning)
        self.baseline_state = copy.deepcopy(model.state_dict())

        # Per-step snapshots for incremental drift tracking
        self.step_snapshots: list = []

        # Metrics history
        self.history: list = []

        # Strategy registry
        self._strategies: Dict[str, Callable] = {
            "gradient_ascent": self._gradient_ascent,
            "fisher": self._fisher_forgetting,
            "fine_tune": self._fine_tune_retain,
        }

    # ------------------------------------------------------------------ #
    #  Strategy registration                                               #
    # ------------------------------------------------------------------ #

    def register_strategy(self, name: str, fn: Callable) -> None:
        """
        Register a custom unlearning strategy.

        Parameters
        ----------
        name : str
            Strategy name (used in config).
        fn : callable
            Signature: fn(model, forget_loader, retain_loader, config, device) -> None
            The function should modify `model` in-place.
        """
        self._strategies[name] = fn
        print(f"[UnlearningEngine] Registered strategy: '{name}'")

    # ------------------------------------------------------------------ #
    #  Core unlearning step                                                #
    # ------------------------------------------------------------------ #

    def unlearn_step(self, round_idx: int) -> Dict[str, float]:
        """
        Execute a single unlearning round.

        1. Snapshot current state.
        2. Run the selected unlearning strategy.
        3. Evaluate metrics.
        4. Return metrics dict.

        Parameters
        ----------
        round_idx : int
            Index of the current sequential round (0-based).

        Returns
        -------
        dict
            Metrics for this round.
        """
        strategy_name = self.ul_cfg["strategy"]
        if strategy_name not in self._strategies:
            raise ValueError(
                f"Unknown strategy '{strategy_name}'. "
                f"Available: {list(self._strategies.keys())}"
            )

        # Snapshot before this step
        pre_state = copy.deepcopy(self.model.state_dict())
        self.step_snapshots.append(pre_state)

        # Get current loaders
        forget_loader = self.data_handler.get_forget_loader()
        retain_loader = self.data_handler.get_retain_loader()

        # Dispatch to strategy
        strategy_fn = self._strategies[strategy_name]
        builtin = {"gradient_ascent", "fisher", "fine_tune"}
        if strategy_name in builtin:
            # Built-in strategies use the internal (forget_loader, retain_loader) API
            strategy_fn(forget_loader, retain_loader)
        else:
            # User-registered strategies receive the full signature
            strategy_fn(
                self.model, forget_loader, retain_loader, self.config, self.device
            )

        # Evaluate
        metrics = self.evaluate(round_idx)
        self.history.append(metrics)
        return metrics

    def evaluate(self, round_idx: int = -1) -> Dict[str, float]:
        """
        Evaluate the model on retain, forget, and test sets.

        Returns
        -------
        dict
            Keys: round, retain_acc, forget_acc, test_acc,
                  retain_loss, forget_loss, test_loss,
                  drift_from_baseline, drift_from_prev, mia_score,
                  n_retained, n_forgotten.
        """
        retain_loader = self.data_handler.get_retain_loader()
        forget_loader = self.data_handler.get_forget_loader()
        test_loader = self.data_handler.get_test_loader()

        current_state = self.model.state_dict()

        metrics = {
            "round": round_idx,
            "retain_acc": compute_accuracy(self.model, retain_loader, self.device),
            "forget_acc": compute_accuracy(self.model, forget_loader, self.device),
            "test_acc": compute_accuracy(self.model, test_loader, self.device),
            "retain_loss": compute_loss(self.model, retain_loader, self.device),
            "forget_loss": compute_loss(self.model, forget_loader, self.device),
            "test_loss": compute_loss(self.model, test_loader, self.device),
            "drift_from_baseline": compute_drift(self.baseline_state, current_state),
            "n_retained": self.data_handler.n_retained,
            "n_forgotten": self.data_handler.n_forgotten,
        }

        # Incremental drift (from previous step)
        if self.step_snapshots:
            metrics["drift_from_prev"] = compute_drift(
                self.step_snapshots[-1], current_state
            )
        else:
            metrics["drift_from_prev"] = 0.0

        # Membership inference score (only if we have forget data)
        if self.data_handler.n_forgotten > 0:
            metrics["mia_score"] = membership_inference_score(
                self.model, forget_loader, retain_loader, self.device
            )
        else:
            metrics["mia_score"] = 0.0

        return metrics

    # ------------------------------------------------------------------ #
    #  Sequential pipeline                                                 #
    # ------------------------------------------------------------------ #

    def run_sequential(
        self,
        visualizer=None,
        logger=None,
    ) -> list:
        """
        Run the full sequential unlearning pipeline.

        This is the main entry point: it iterates over rounds, selecting
        forget batches, applying the unlearning strategy, and logging +
        visualising at each step.

        Parameters
        ----------
        visualizer : Visualizer, optional
        logger : Logger, optional

        Returns
        -------
        list[dict]
            History of metrics for every round.
        """
        n_rounds = self.ul_cfg["sequential_rounds"]
        n_forget = self.ul_cfg["forget_per_round"]
        forget_mode = self.ul_cfg["forget_mode"]
        target_class = self.ul_cfg.get("target_class", None)

        print(f"\n{'='*60}")
        print(f"  Sequential Unlearning — {n_rounds} rounds")
        print(f"  Strategy: {self.ul_cfg['strategy']}")
        print(f"  Forget mode: {forget_mode}, {n_forget} points/round")
        print(f"{'='*60}\n")

        for round_idx in range(n_rounds):
            # 1. Select points to forget
            forget_indices = self.data_handler.select_forget_indices(
                n=n_forget,
                mode=forget_mode,
                target_class=target_class,
                seed=round_idx,  # Deterministic per round
            )
            self.data_handler.mark_for_unlearning(forget_indices)

            print(
                f"\n--- Round {round_idx + 1}/{n_rounds} | "
                f"Forgetting {len(forget_indices)} points | "
                f"Total forgotten: {self.data_handler.n_forgotten} ---"
            )

            # 2. Execute unlearning
            metrics = self.unlearn_step(round_idx)

            # 3. Log
            if logger:
                logger.log_metrics(metrics, step=round_idx)

            # 4. Visualise
            if visualizer:
                visualizer.update(
                    model=self.model,
                    data_handler=self.data_handler,
                    metrics=metrics,
                    step=round_idx,
                    logger=logger,
                )

        print(f"\n{'='*60}")
        print(f"  Sequential unlearning complete.")
        print(f"  Total points forgotten: {self.data_handler.n_forgotten}")
        print(f"  Final retain accuracy:  {self.history[-1]['retain_acc']:.4f}")
        print(f"  Final test accuracy:    {self.history[-1]['test_acc']:.4f}")
        print(f"  Final forget accuracy:  {self.history[-1]['forget_acc']:.4f}")
        print(f"{'='*60}\n")

        return self.history

    # ================================================================== #
    #  UNLEARNING STRATEGIES                                               #
    # ================================================================== #

    def _gradient_ascent(
        self,
        forget_loader,
        retain_loader,
    ) -> None:
        """
        Gradient Ascent: Maximise loss on the forget set.

        This is the simplest unlearning method.  By ascending the loss
        landscape on forgotten data, the model's predictions on those
        points are pushed toward randomness.

        Caveat: Too many steps or too high a learning rate will degrade
        performance on the retain set as well.
        """
        self.model.train()
        unlearn_lr = self.ul_cfg["unlearn_lr"]
        unlearn_steps = self.ul_cfg["unlearn_steps"]
        max_grad_norm = self.ul_cfg.get("max_grad_norm", 1.0)

        optimizer = optim.SGD(self.model.parameters(), lr=unlearn_lr)
        criterion = nn.CrossEntropyLoss()

        for step in range(unlearn_steps):
            # --- Ascend on forget set ------------------------------------
            for X_batch, y_batch in forget_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)

                # ASCEND: negate the loss so optimizer.step() moves uphill
                (-loss).backward()

                # Clip gradients to prevent NaN / explosion
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                optimizer.step()

            # --- Descend on retain set (regularisation) ------------------
            # A single pass on the retain set keeps retained performance
            # from collapsing alongside the forget set.
            for X_batch, y_batch in retain_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                optimizer.step()
                break  # Only one batch for gentle regularisation

    def _fisher_forgetting(
        self,
        forget_loader,
        retain_loader,
    ) -> None:
        """
        Fisher Information-based Forgetting.

        Computes the diagonal of the Fisher Information Matrix (FIM) on
        the forget set, then adds noise to model parameters scaled
        inversely by the Fisher values.  Parameters that are important
        for the forget data get perturbed more.

        Reference:
            Golatkar et al., "Eternal Sunshine of the Spotless Net", CVPR 2020.
        """
        self.model.eval()
        damp = self.ul_cfg.get("fisher_damp", 1e-3)

        # --- Step 1: Compute diagonal Fisher on the forget set -----------
        fisher_diag = {}
        for name, param in self.model.named_parameters():
            fisher_diag[name] = torch.zeros_like(param)

        n_samples = 0
        for X_batch, y_batch in forget_loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            self.model.zero_grad()
            logits = self.model(X_batch)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    fisher_diag[name] += param.grad.data ** 2
            n_samples += y_batch.size(0)

        # Average over samples
        for name in fisher_diag:
            fisher_diag[name] /= max(n_samples, 1)

        # --- Step 2: Perturb parameters ----------------------------------
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                # Scale noise by inverse Fisher (high Fisher → more perturbation)
                fisher_vals = fisher_diag[name] + damp
                noise_scale = 1.0 / fisher_vals.sqrt()
                # Clamp noise scale to avoid extreme perturbations
                noise_scale = torch.clamp(noise_scale, max=10.0)
                noise = torch.randn_like(param) * noise_scale
                param.add_(noise)

    def _fine_tune_retain(
        self,
        forget_loader,
        retain_loader,
    ) -> None:
        """
        Fine-Tune on Retain Set.

        The simplest baseline: just continue training on the retained data.
        This won't actively erase information about the forgotten data,
        but serves as a useful comparison point.
        """
        self.model.train()
        ft_epochs = self.ul_cfg.get("fine_tune_epochs", 5)
        ft_lr = self.ul_cfg.get("unlearn_lr", 0.001)

        optimizer = optim.Adam(self.model.parameters(), lr=ft_lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(ft_epochs):
            for X_batch, y_batch in retain_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
