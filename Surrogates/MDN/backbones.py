"""
Backbones for the MDN surrogate (backbone study).

``build_mdn`` is the single constructor used by training and by checkpoint
loading. With every backbone option at its default it returns the plain-MLP
``Multivariate_MDN`` unchanged (same class, same state-dict keys). A config or
checkpoint that lacks an option gets the default value. The output heads keep
their names (``pi_head``, ``mu_head``, ``tril_head``) in every variant: the
optimizer's no-weight-decay group is selected by those names.

Exactly these three option combinations exist for MDN; any other raises ``NotImplementedError``
(an enum violation, or an unsupported option for MDN such as
``cond_injection``/``physics_bypass``, which do not exist here) or
``ValueError`` (a syntactically valid combination whose non-default option
would otherwise be silently ignored):

  1. defaults                          -> Multivariate_MDN (plain MLP, the default)
  2. activation=swiglu, block=mlp      -> MDNSwiGLU
  3. block=squeeze_expand              -> MDNSqueezeExpand (activation in {silu, swiglu})
"""

from model import Multivariate_MDN
from backbone_swiglu import MDNSwiGLU
from backbone_squeeze import MDNSqueezeExpand

# Default (plain MLP) value of every backbone option.
BACKBONE_DEFAULTS = {
    "activation": "silu",
    "block": "mlp",
    "bottleneck_dim": 128,
    "residual_scale": 0.1,
}
ACTIVATIONS = ("silu", "swiglu")
BLOCKS = ("mlp", "squeeze_expand")


def backbone_settings(cfg: dict) -> dict:
    """Effective backbone options: values from ``cfg`` over the defaults."""
    return {
        k: (cfg[k] if cfg.get(k) is not None else default)
        for k, default in BACKBONE_DEFAULTS.items()
    }


def is_default_backbone(settings: dict) -> bool:
    """True iff every option is exactly at its default (row 1). Checking
    ``bottleneck_dim``/``residual_scale`` too means those cannot be silently
    ignored by falling through to the plain-MLP class when ``block=mlp``."""
    return settings == BACKBONE_DEFAULTS


def build_mdn(
    input_dim: int = 26,
    n_components: int = 32,
    depth: int = 6,
    hidden_dim: int = 512,
    dropout: float = 0.0,
    backbone: str = "plain_mlp",
    **options,
):
    """Construct the MDN for the given size and backbone options."""
    settings = backbone_settings(options)
    if settings["activation"] not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {settings['activation']!r}")
    if settings["block"] not in BLOCKS:
        raise ValueError(f"block must be one of {BLOCKS}, got {settings['block']!r}")

    if is_default_backbone(settings):
        return Multivariate_MDN(
            input_dim=input_dim,
            n_components=n_components,
            depth=depth,
            hidden_dim=hidden_dim,
            dropout=dropout,
            backbone=backbone,
        )

    # Row 2: activation=swiglu, block=mlp. bottleneck_dim/residual_scale are
    # squeeze-expand-only and must stay at default (else silently ignored).
    if settings["block"] == "mlp":
        if settings["bottleneck_dim"] != BACKBONE_DEFAULTS["bottleneck_dim"] or (
            settings["residual_scale"] != BACKBONE_DEFAULTS["residual_scale"]
        ):
            raise ValueError(
                f"block='mlp' has no bottleneck path to apply {settings} to "
                "(option table row 2 in backbones.py)."
            )
        if settings["activation"] != "swiglu":
            # activation == "silu" with block=mlp and defaults is the plain-MLP
            # case, already returned above.
            raise NotImplementedError(
                f"MDN backbone {settings} is not implemented (option table row 2 in backbones.py)."
            )
        return MDNSwiGLU(
            input_dim=input_dim,
            n_components=n_components,
            depth=depth,
            hidden_dim=hidden_dim,
            dropout=dropout,
            backbone=backbone,
        )

    # Row 3: block=squeeze_expand (activation in {silu, swiglu}).
    if settings["block"] == "squeeze_expand":
        return MDNSqueezeExpand(
            input_dim=input_dim,
            n_components=n_components,
            depth=depth,
            hidden_dim=hidden_dim,
            dropout=dropout,
            backbone=backbone,
            activation=settings["activation"],
            bottleneck_dim=settings["bottleneck_dim"],
            residual_scale=settings["residual_scale"],
        )

    raise NotImplementedError(
        f"MDN backbone {settings} is not implemented (see the module docstring)."
    )


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def match_width(build_fn, target_n_params: int, tol: float = 0.02, width_min: int = 8, width_max: int = 16384):
    """Bisect on width (multiples of 8) so ``count_params(build_fn(width))`` matches.

    ``build_fn(width) -> nn.Module`` should close over every other option
    (fixed; ``bottleneck_dim`` stays at its default for squeeze-expand, per
    the backbone specification). Returns ``(width, n_params, rel_error)`` for the best
    width found; the caller checks ``rel_error <= tol``. Assumes ``n_params``
    is monotonically non-decreasing in ``width``, true for every backbone
    here.
    """

    def n_params_at(w: int) -> int:
        return count_params(build_fn(w))

    lo = width_min
    hi = width_min
    while n_params_at(hi) < target_n_params and hi < width_max:
        hi *= 2
    hi = min(hi, width_max)

    def rel_err(n: int) -> float:
        return abs(n - target_n_params) / target_n_params

    best_w, best_n = lo, n_params_at(lo)
    best_err = rel_err(best_n)
    cand_hi_n = n_params_at(hi)
    if rel_err(cand_hi_n) < best_err:
        best_w, best_n, best_err = hi, cand_hi_n, rel_err(cand_hi_n)

    while hi - lo > 8:
        mid = ((lo + hi) // 2 // 8) * 8
        if mid <= lo:
            mid = lo + 8
        if mid >= hi:
            break
        mid_n = n_params_at(mid)
        mid_err = rel_err(mid_n)
        if mid_err < best_err:
            best_w, best_n, best_err = mid, mid_n, mid_err
        if mid_n < target_n_params:
            lo = mid
        else:
            hi = mid

    return best_w, best_n, best_err
