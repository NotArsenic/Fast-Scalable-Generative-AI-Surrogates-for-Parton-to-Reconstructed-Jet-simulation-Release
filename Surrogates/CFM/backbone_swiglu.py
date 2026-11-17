"""SwiGLU-activation, concat-conditioning velocity net.

Same layout as the plain-MLP ``VelocityMLP``: input is ``concat[x_t, t_emb(128), c]``,
``depth`` hidden layers, zero-init head. Each ``Linear(in, w) -> SiLU`` unit of
the plain MLP becomes a SwiGLU unit ``SiLU(Linear_g(in, w)) * Linear_v(in, w)``.
No residual.

``hidden_norm``:
  none       no norm. This variant does not train. A SwiGLU unit is quadratic in
             its input, so at PyTorch's default init the input-dependent part of
             the activations shrinks ~80x per unit (3.6e-2 after the first unit,
             2e-11 after the sixth, beneath a ~5e-4 bias-driven pattern), and the
             zero-init head only ever learns the mean velocity.
  layernorm  a parameter-free LayerNorm after every unit: each unit sees
             unit-scale input and the head sees normalised features. Same
             n_params as ``none`` (every norm feeds a Linear, which absorbs any
             affine). A single LayerNorm before the head does not help: it cannot
             recover a 1e-11 signal beneath the bias pattern.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SinusoidalTimeEmbedding

HIDDEN_NORMS = ("none", "layernorm")


class SwiGLUUnit(nn.Module):
    """SiLU(Linear_g(x)) * Linear_v(x): a gated linear unit, no bias tricks."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.gate = nn.Linear(in_dim, out_dim)
        self.value = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.gate(x)) * self.value(x)


class VelocitySwiGLU(nn.Module):
    """Plain-MLP ``VelocityMLP`` layout with every hidden unit replaced by SwiGLU."""

    def __init__(
        self,
        cond_dim: int = 26,
        target_dim: int = 4,
        width: int = 512,
        depth: int = 6,
        t_embed_dim: int = 128,
        hidden_norm: str = "none",
        backbone: str = "plain_mlp",
    ):
        super().__init__()
        if backbone != "plain_mlp":
            raise NotImplementedError(
                f"Backbone '{backbone}' not implemented for the swiglu velocity net."
            )
        if hidden_norm not in HIDDEN_NORMS:
            raise ValueError(f"hidden_norm must be one of {HIDDEN_NORMS}, got {hidden_norm!r}")

        self.cond_dim = cond_dim
        self.target_dim = target_dim
        self.width = width
        self.depth = depth

        self.t_embedder = SinusoidalTimeEmbedding(t_embed_dim)

        in_dim = target_dim + t_embed_dim + cond_dim
        units = [SwiGLUUnit(in_dim, width)]
        for _ in range(depth - 1):
            units.append(SwiGLUUnit(width, width))
        self.units = nn.ModuleList(units)
        # Neither norm has parameters or state: the state dict is the same for both.
        self.norms = nn.ModuleList(
            nn.LayerNorm(width, elementwise_affine=False) if hidden_norm == "layernorm"
            else nn.Identity()
            for _ in range(depth)
        )

        self.head = nn.Linear(width, target_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_embedder(t)
        h = torch.cat([x_t, t_emb, c], dim=-1)
        for unit, norm in zip(self.units, self.norms):
            h = norm(unit(h))
        return self.head(h)
