"""SwiGLU-activation MDN backbone.

Subclasses ``Multivariate_MDN`` (``model.py`` stays untouched) and replaces
only ``self.backbone`` (a plain MLP) with a stack of SwiGLU units, one per
layer of the plain-MLP backbone. ``pi_head``/``mu_head``/``tril_head`` and
``final_norm`` are inherited unchanged, per the option table in ``backbones.py``.
"""

import torch.nn as nn
import torch.nn.functional as F

from model import Multivariate_MDN


class SwiGLUUnit(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.gate = nn.Linear(in_dim, out_dim)
        self.value = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return F.silu(self.gate(x)) * self.value(x)


class MDNSwiGLU(Multivariate_MDN):
    """Plain-MLP ``Multivariate_MDN`` with every backbone layer replaced by SwiGLU."""

    def __init__(
        self,
        input_dim: int = 26,
        n_components: int = 32,
        depth: int = 6,
        hidden_dim: int = 512,
        dropout: float = 0.0,
        target_dim: int = 4,
        backbone: str = "plain_mlp",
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
        units = [SwiGLUUnit(input_dim, hidden_dim)]
        for _ in range(depth - 1):
            units.append(SwiGLUUnit(hidden_dim, hidden_dim))
        self.backbone = nn.ModuleList(units)

    def _get_features(self, x):
        h = x
        for unit in self.backbone:
            h = unit(h)
        return self.final_norm(h)
