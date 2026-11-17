"""Squeeze-expand velocity net: residual bottleneck pairs (``ResBlock``, ``BottleneckPair``).

As the option table in ``backbones.py`` specifies, the CFM input layer stays the
plain MLP's ``Linear(4+128+cond, w) -> SiLU``; only the backbone after it is the
bottleneck primitive, generalised over ``activation``:

- ``swiglu``: gate/value/proj feed-forward, inner = 2 * dim.
- ``silu``: plain ``Linear(dim, 2*dim) -> SiLU -> Linear(2*dim, dim)``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SinusoidalTimeEmbedding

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    """upper ResBlock(w) -> compress(w->bottleneck) -> lower ResBlock(bottleneck) -> expand -> x + h."""

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int,
        dropout: float,
        residual_scale: float,
        activation: str = "swiglu",
    ):
        super().__init__()
        self.upper_block = ResBlock(hidden_dim, dropout, residual_scale, activation)
        self.compress = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(),
        )
        self.lower_block = ResBlock(bottleneck_dim, dropout, residual_scale, activation)
        self.expand = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.upper_block(x)
        h = self.compress(h)
        h = self.lower_block(h)
        h = self.expand(h)
        return x + h


class VelocitySqueezeExpand(nn.Module):
    """Plain-MLP input layer, then ``depth`` x ``BottleneckPair``, then zero-init head."""

    def __init__(
        self,
        cond_dim: int = 26,
        target_dim: int = 4,
        width: int = 512,
        depth: int = 6,
        t_embed_dim: int = 128,
        activation: str = "silu",
        bottleneck_dim: int = 128,
        residual_scale: float = 0.1,
        dropout: float = 0.0,
        backbone: str = "plain_mlp",
    ):
        super().__init__()
        if backbone != "plain_mlp":
            raise NotImplementedError(
                f"Backbone '{backbone}' not implemented for the squeeze-expand velocity net."
            )

        self.cond_dim = cond_dim
        self.target_dim = target_dim
        self.width = width
        self.depth = depth

        self.t_embedder = SinusoidalTimeEmbedding(t_embed_dim)

        in_dim = target_dim + t_embed_dim + cond_dim
        self.input_layer = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())

        self.pairs = nn.ModuleList(
            [
                BottleneckPair(width, bottleneck_dim, dropout, residual_scale, activation)
                for _ in range(depth)
            ]
        )

        self.head = nn.Linear(width, target_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_embedder(t)
        h = torch.cat([x_t, t_emb, c], dim=-1)
        h = self.input_layer(h)
        for pair in self.pairs:
            h = pair(h)
        return self.head(h)
