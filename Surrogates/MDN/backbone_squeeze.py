"""Squeeze-expand MDN backbone: residual bottleneck pairs (``ResBlock``, ``BottleneckPair``).

As the option table in ``backbones.py`` specifies, the MDN input layer stays the
plain MLP's ``Linear(input_dim, hidden_dim) -> SiLU``; only the backbone after it
is the bottleneck primitive (``depth`` pairs), generalised over ``activation``
exactly as for the CFM squeeze-expand backbone:

- ``swiglu``: gate/value/proj feed-forward, inner = 2 * dim.
- ``silu``: plain ``Linear(dim, 2*dim) -> SiLU -> Linear(2*dim, dim)``.

Subclasses ``Multivariate_MDN`` (``model.py`` stays untouched); heads and
``final_norm`` are inherited unchanged.
"""

import torch.nn as nn
import torch.nn.functional as F

from model import Multivariate_MDN

ACTIVATIONS = ("silu", "swiglu")


class ResBlock(nn.Module):
    """LN -> FF(activation, 2x inner) -> dropout -> x + residual_scale * h."""

    def __init__(self, dim: int, dropout: float, residual_scale: float, activation: str = "swiglu"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        self.activation = activation
        self.norm = nn.LayerNorm(dim)
        inner = dim * 2
        if activation == "swiglu":
            self.gate = nn.Linear(dim, inner)
            self.value = nn.Linear(dim, inner)
            self.proj = nn.Linear(inner, dim)
        else:
            self.fc1 = nn.Linear(dim, inner)
            self.fc2 = nn.Linear(inner, dim)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = residual_scale

    def forward(self, x):
        h = self.norm(x)
        if self.activation == "swiglu":
            h = F.silu(self.gate(h)) * self.value(h)
            h = self.proj(h)
        else:
            h = F.silu(self.fc1(h))
            h = self.fc2(h)
        h = self.dropout(h)
        return x + self.residual_scale * h


class BottleneckPair(nn.Module):
    def __init__(self, hidden_dim, bottleneck_dim, dropout, residual_scale, activation="swiglu"):
        super().__init__()
        self.upper_block = ResBlock(hidden_dim, dropout, residual_scale, activation)
        self.compress = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(),
        )
        self.lower_block = ResBlock(bottleneck_dim, dropout, residual_scale, activation)
        self.expand = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, x):
        h = self.upper_block(x)
        h = self.compress(h)
        h = self.lower_block(h)
        h = self.expand(h)
        return x + h


class MDNSqueezeExpand(Multivariate_MDN):
    """Plain-MLP input layer, then ``depth`` x ``BottleneckPair``, then the
    existing ``final_norm`` and heads."""

    def __init__(
        self,
        input_dim: int = 26,
        n_components: int = 32,
        depth: int = 6,
        hidden_dim: int = 512,
        dropout: float = 0.0,
        target_dim: int = 4,
        backbone: str = "plain_mlp",
        activation: str = "silu",
        bottleneck_dim: int = 128,
        residual_scale: float = 0.1,
    ):
        super().__init__(
            input_dim=input_dim,
            n_components=n_components,
            depth=depth,
            hidden_dim=hidden_dim,
            dropout=dropout,
            target_dim=target_dim,
            backbone=backbone,
        )
        self.backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.pairs = nn.ModuleList(
            [
                BottleneckPair(hidden_dim, bottleneck_dim, dropout, residual_scale, activation)
                for _ in range(depth)
            ]
        )

    def _get_features(self, x):
        h = self.backbone(x)
        for pair in self.pairs:
            h = pair(h)
        return self.final_norm(h)
