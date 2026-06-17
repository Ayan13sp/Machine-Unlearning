"""
model.py — Configurable Neural Network Architecture
=====================================================

Provides `ConfigurableNet`, a fully parameterised MLP that is built
dynamically from a list of layer sizes.  The UnlearningEngine and Trainer
depend only on the standard `nn.Module` interface, so you can replace this
with any PyTorch model (CNN, Transformer, etc.) without changing other code.

Example — using your own model:
    class MyResNet(nn.Module):
        ...
    # Just pass it to the Trainer / UnlearningEngine as usual:
    trainer = Trainer(model=MyResNet(), ...)
"""

import copy
from typing import Dict, List, Optional

import torch
import torch.nn as nn


# Registry of supported activation functions
_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "silu": nn.SiLU,
}


class ConfigurableNet(nn.Module):
    """
    A dynamically constructed multi-layer perceptron (MLP).

    Parameters
    ----------
    layer_sizes : list[int]
        Sizes of each layer, e.g. [2, 128, 128, 64, 2].
        First element = input features, last = output classes.
    activation : str
        Name of the activation function (see _ACTIVATIONS).
    dropout : float
        Dropout probability applied after each hidden layer.
        Set to 0.0 to disable.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()

        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must have at least 2 elements (input, output).")

        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{activation}'. "
                f"Choose from: {list(_ACTIVATIONS.keys())}"
            )

        self.layer_sizes = layer_sizes
        self.activation_name = activation
        act_cls = _ACTIVATIONS[activation]

        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

            # No activation / dropout after the final (output) layer
            if i < len(layer_sizes) - 2:
                layers.append(act_cls())
                if dropout > 0.0:
                    layers.append(nn.Dropout(p=dropout))

        self.network = nn.Sequential(*layers)

        # Apply Xavier initialisation for better starting gradients
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.  Returns raw logits (no softmax)."""
        return self.network(x)

    # ------------------------------------------------------------------ #
    #  Snapshot utilities for tracking drift                                #
    # ------------------------------------------------------------------ #

    def snapshot(self) -> Dict[str, torch.Tensor]:
        """
        Return a deep copy of the current state_dict.

        Use this before an unlearning step to later compute parameter drift:
            snap = model.snapshot()
            ... # perform unlearning
            drift = compute_drift(snap, model.state_dict())
        """
        return copy.deepcopy(self.state_dict())

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------ #
    #  Factory from config                                                 #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: dict) -> "ConfigurableNet":
        """
        Instantiate a ConfigurableNet from the YAML config dict.

        Parameters
        ----------
        config : dict
            The full config (parsed from default.yaml).
        """
        model_cfg = config["model"]
        return cls(
            layer_sizes=model_cfg["layer_sizes"],
            activation=model_cfg.get("activation", "relu"),
            dropout=model_cfg.get("dropout", 0.0),
        )

    def __repr__(self) -> str:
        return (
            f"ConfigurableNet(layers={self.layer_sizes}, "
            f"activation={self.activation_name}, "
            f"params={self.count_parameters():,})"
        )
