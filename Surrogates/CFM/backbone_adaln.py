"""AdaLN-Zero velocity net.

A physics encoder for the conditioner, a sinusoidal time embedding and residual
blocks modulated by adaptive LayerNorm with zero-initialised modulation
(``PhysicsEncoder``, ``SinusoidalTimeEmbedding``, ``AdaLNResBlock``,
``VelocityAdaLN``), with two options:

- ``activation``: ``swiglu`` gives every block a SwiGLU feed-forward; ``silu``
  gives a plain ``Linear(w, 2w) -> SiLU -> Linear(2w, w)`` feed-forward
  instead, per the option table in ``backbones.py``.
- ``physics_bypass``: a zero-init additive physics pathway after every block.
  When off, the pathway (and its parameters) do not exist at all.

``dropout`` defaults to 0 and ``noise_loc``/``noise_scale`` are
NOT registered as buffers, matching ``VelocityMLP``: they are plain attributes
set post-hoc by ``CFM/inference.load_checkpoint``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = ("silu", "swiglu")


class PhysicsEncoder(nn.Module):
    """Two-layer MLP, Kaiming-initialised: cond_dim -> hidden -> out_dim."""

    def __init__(self, cond_dim: int, hidden: int = 128, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="linear")
                nn.init.zeros_(m.bias)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.net(cond)


class SinusoidalTimeEmbedding(nn.Module):
    """t in [0,1] -> (2*n_freq)-dim sinusoidal features -> MLP -> out_dim.

    Unlike ``CFM/model.py``'s ``SinusoidalTimeEmbedding`` (which ties the
    frequency count to the output width), this one decouples ``n_freq``
    from ``out_dim`` so the embedding can target any block width.
    """

    def __init__(self, n_freq: int = 64, out_dim: int = 256):
        super().__init__()
        embed_dim = 2 * n_freq
        freqs = torch.exp(
            -torch.log(torch.tensor(10_000.0)) * torch.arange(n_freq, dtype=torch.float32) / n_freq
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1).float()
        args = t * self.freqs.unsqueeze(0)
        raw = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(raw)


class AdaLNResBlock(nn.Module):
    """AdaLN-Zero residual block: modulated norm -> feed-forward -> gated add.

    ``adaln_mlp``'s final layer is zero-init, so ``gamma = beta = alpha = 0``
    at initialisation and the block is exactly the identity regardless of the
    feed-forward's output (test 2 in ``tests/test_backbones.py``).
    """

    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.1, activation: str = "swiglu"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        self.activation = activation
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

        inner = dim * 2
        if activation == "swiglu":
            self.gate = nn.Linear(dim, inner)
            self.value = nn.Linear(dim, inner)
            self.proj = nn.Linear(inner, dim)
        else:  # silu
            self.fc1 = nn.Linear(dim, inner)
            self.fc2 = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

        self.adaln_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * dim),
        )
        nn.init.zeros_(self.adaln_mlp[-1].weight)
        nn.init.zeros_(self.adaln_mlp[-1].bias)

    def forward(self, x: torch.Tensor, joint_cond: torch.Tensor) -> torch.Tensor:
        mods = self.adaln_mlp(joint_cond)
        gamma, beta, alpha = mods.chunk(3, dim=-1)

        h = (1.0 + gamma) * self.norm(x) + beta
        if self.activation == "swiglu":
            h = F.silu(self.gate(h)) * self.value(h)
            h = self.proj(h)
        else:
            h = F.silu(self.fc1(h))
            h = self.fc2(h)
        h = self.drop(h)

        return x + alpha * h


class VelocityAdaLN(nn.Module):
    """AdaLN-Zero velocity net.

    Submodules: ``phys_encoder``, ``time_embed``, ``noisy_proj``, ``blocks``,
    ``phys_bypass`` (only with ``physics_bypass=True``), ``final_norm``,
    ``final_adaln``, ``velocity_head``.
    """

    def __init__(
        self,
        cond_dim: int = 26,
        target_dim: int = 4,
        width: int = 512,
        depth: int = 6,
        activation: str = "swiglu",
        physics_bypass: bool = False,
        dropout: float = 0.0,
        backbone: str = "plain_mlp",
    ):
        super().__init__()
        if backbone != "plain_mlp":
            raise NotImplementedError(
                f"Backbone '{backbone}' not implemented for the AdaLN velocity net."
            )
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")

        self.cond_dim = cond_dim
        self.target_dim = target_dim
        self.width = width
        self.depth = depth
        self.activation = activation
        self.physics_bypass_enabled = physics_bypass

        self.phys_encoder = PhysicsEncoder(cond_dim=cond_dim, hidden=128, out_dim=width)
        self.time_embed = SinusoidalTimeEmbedding(n_freq=64, out_dim=width)
        self.noisy_proj = nn.Linear(target_dim, width)

        self.blocks = nn.ModuleList(
            [
                AdaLNResBlock(dim=width, cond_dim=width, dropout=dropout, activation=activation)
                for _ in range(depth)
            ]
        )

        if physics_bypass:
            self.phys_bypass = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.phys_bypass.weight)

        self.final_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(width, 2 * width),
        )
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)

        self.velocity_head = nn.Linear(width, target_dim)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1)

        time_emb = self.time_embed(t)
        phys_emb = self.phys_encoder(cond)
        joint_cond = time_emb + phys_emb

        phys_bypass = self.phys_bypass(phys_emb) if self.physics_bypass_enabled else None

        h = self.noisy_proj(x_t)
        for block in self.blocks:
            h = block(h, joint_cond)
            if phys_bypass is not None:
                h = h + phys_bypass

        mods = self.final_adaln(joint_cond)
        gamma, beta = mods.chunk(2, dim=-1)
        h = (1.0 + gamma) * self.final_norm(h) + beta

        return self.velocity_head(h)

    # Optimiser param groups: phys_encoder, phys_bypass,
    # all biases and all norm params get no weight decay.
    def param_groups(self, lr: float, weight_decay: float) -> list:
        no_decay_names = set()
        for name, _ in self.phys_encoder.named_parameters():
            no_decay_names.add(f"phys_encoder.{name}")
        if self.physics_bypass_enabled:
            for name, _ in self.phys_bypass.named_parameters():
                no_decay_names.add(f"phys_bypass.{name}")

        no_decay_params, decay_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name in no_decay_names or name.endswith(".bias") or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        return [
            {"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "name": "no_decay"},
            {"params": decay_params, "lr": lr, "weight_decay": weight_decay, "name": "decay"},
        ]
