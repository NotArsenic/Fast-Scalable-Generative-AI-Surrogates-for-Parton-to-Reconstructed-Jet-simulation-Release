"""
Velocity-field backbones for the CFM surrogate (backbone study).

``build_velocity_net`` is the single constructor used by training and by
checkpoint loading. With every backbone option at its default it returns the
plain-MLP ``VelocityMLP`` unchanged (same class, same state-dict keys), so older
checkpoints load and evaluate exactly as before. A config or checkpoint that
lacks an option gets the default value.

Exactly these option combinations exist; any other combination raises ``NotImplementedError`` (an
enum violation) or ``ValueError`` (a syntactically valid combination whose
non-default option would otherwise be silently ignored by the chosen
architecture):

  1. defaults                                            -> VelocityMLP (plain MLP, the default)
  2. activation=swiglu,  cond_injection=concat, block=mlp -> VelocitySwiGLU
     (hidden_norm in {none, layernorm}; only layernorm trains, see backbone_swiglu.py)
  3. cond_injection=adaln, block=mlp                      -> VelocityAdaLN
     (activation in {silu, swiglu}; physics_bypass in {False, True})
  4. cond_injection=concat, block=squeeze_expand          -> VelocitySqueezeExpand
     (activation in {silu, swiglu})

hidden_norm exists in row 2 only; every other row requires its default.
"""

from model import VelocityMLP
from backbone_swiglu import HIDDEN_NORMS, VelocitySwiGLU
from backbone_adaln import VelocityAdaLN
from backbone_squeeze import VelocitySqueezeExpand

# Default (plain MLP) value of every backbone option.
BACKBONE_DEFAULTS = {
    "activation": "silu",
    "cond_injection": "concat",
    "block": "mlp",
    "physics_bypass": False,
    "bottleneck_dim": 128,
    "residual_scale": 0.1,
    "dropout": 0.0,
    "hidden_norm": "none",
}
ACTIVATIONS = ("silu", "swiglu")
COND_INJECTIONS = ("concat", "adaln")
BLOCKS = ("mlp", "squeeze_expand")


def backbone_settings(cfg: dict) -> dict:
    """Effective backbone options: values from ``cfg`` over the defaults."""
    return {
        k: (cfg[k] if cfg.get(k) is not None else default)
        for k, default in BACKBONE_DEFAULTS.items()
    }


def is_default_backbone(settings: dict) -> bool:
    """True iff every option is exactly at its default (row 1 of the table
    above). Checking all eight keys (not just the four architecture
    keys) means an unused option (e.g. ``bottleneck_dim`` with ``block=mlp``)
    cannot be silently ignored by falling through to the plain-MLP class."""
    return settings == BACKBONE_DEFAULTS


def _unused_options_at_default(settings: dict, *keys: str) -> bool:
    """True iff every option named in ``keys`` is still at its default."""
    return all(settings[k] == BACKBONE_DEFAULTS[k] for k in keys)


def build_velocity_net(
    cond_dim: int,
    target_dim: int = 4,
    width: int = 512,
    depth: int = 6,
    backbone: str = "plain_mlp",
    **options,
):
    """Construct the velocity field for the given width, depth and backbone options."""
    settings = backbone_settings(options)
    if settings["activation"] not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {settings['activation']!r}")
    if settings["cond_injection"] not in COND_INJECTIONS:
        raise ValueError(
            f"cond_injection must be one of {COND_INJECTIONS}, got {settings['cond_injection']!r}"
        )
    if settings["block"] not in BLOCKS:
        raise ValueError(f"block must be one of {BLOCKS}, got {settings['block']!r}")
    if settings["hidden_norm"] not in HIDDEN_NORMS:
        raise ValueError(
            f"hidden_norm must be one of {HIDDEN_NORMS}, got {settings['hidden_norm']!r}"
        )

    if is_default_backbone(settings):
        return VelocityMLP(
            cond_dim=cond_dim,
            target_dim=target_dim,
            width=width,
            depth=depth,
            backbone=backbone,
        )

    # physics_bypass only means anything with cond_injection=adaln (row 3/4 of
    # the spec table). Any other combination that asks for it is not one we
    # implement -- raise rather than silently drop the bypass.
    if settings["physics_bypass"] and settings["cond_injection"] != "adaln":
        raise ValueError(
            "physics_bypass=True only applies to cond_injection='adaln' "
            "(option table row 4 in backbones.py)."
        )

    # hidden_norm exists in row 2 only; any other row would silently drop it.
    is_row2 = (
        settings["activation"] == "swiglu"
        and settings["cond_injection"] == "concat"
        and settings["block"] == "mlp"
    )
    if settings["hidden_norm"] != BACKBONE_DEFAULTS["hidden_norm"] and not is_row2:
        raise ValueError(
            "hidden_norm only applies to activation='swiglu', cond_injection='concat', "
            "block='mlp' (option table row 2 in backbones.py)."
        )

    # Row 2: activation=swiglu, cond_injection=concat, block=mlp. No residual,
    # no dropout, no bottleneck: those options must stay at default.
    if (
        settings["cond_injection"] == "concat"
        and settings["block"] == "mlp"
        and not settings["physics_bypass"]
    ):
        if not _unused_options_at_default(settings, "dropout", "bottleneck_dim", "residual_scale"):
            raise ValueError(
                f"block='mlp' with cond_injection='concat' has no residual/dropout/"
                f"bottleneck path to apply {settings} to (option table row 2 in backbones.py)."
            )
        if settings["activation"] != "swiglu":
            # activation == "silu" with everything else default is the plain-MLP
            # case, already returned above; reaching here otherwise means the
            # unused-option check above has a gap -- fail loudly rather than
            # silently pick a class.
            raise NotImplementedError(
                f"CFM backbone {settings} is not implemented (option table row 2 in backbones.py)."
            )
        return VelocitySwiGLU(
            cond_dim=cond_dim,
            target_dim=target_dim,
            width=width,
            depth=depth,
            hidden_norm=settings["hidden_norm"],
            backbone=backbone,
        )

    # Row 3: cond_injection=adaln, block=mlp. bottleneck_dim/residual_scale are
    # squeeze-expand-only and must stay at default.
    if settings["cond_injection"] == "adaln" and settings["block"] == "mlp":
        if not _unused_options_at_default(settings, "bottleneck_dim", "residual_scale"):
            raise ValueError(
                f"block='mlp' with cond_injection='adaln' has no bottleneck path to "
                f"apply {settings} to (option table row 3 in backbones.py)."
            )
        return VelocityAdaLN(
            cond_dim=cond_dim,
            target_dim=target_dim,
            width=width,
            depth=depth,
            activation=settings["activation"],
            physics_bypass=settings["physics_bypass"],
            dropout=settings["dropout"],
            backbone=backbone,
        )

    # Row 4: cond_injection=concat, block=squeeze_expand.
    if settings["cond_injection"] == "concat" and settings["block"] == "squeeze_expand":
        return VelocitySqueezeExpand(
            cond_dim=cond_dim,
            target_dim=target_dim,
            width=width,
            depth=depth,
            activation=settings["activation"],
            bottleneck_dim=settings["bottleneck_dim"],
            residual_scale=settings["residual_scale"],
            dropout=settings["dropout"],
            backbone=backbone,
        )

    raise NotImplementedError(
        f"CFM backbone {settings} is not implemented (see the module docstring)."
    )


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def match_width(build_fn, target_n_params: int, tol: float = 0.02, width_min: int = 8, width_max: int = 16384):
    """Bisect on width (multiples of 8) so ``count_params(build_fn(width))`` matches.

    ``build_fn(width) -> nn.Module`` should close over every other option
    (fixed). Returns ``(width, n_params, rel_error)`` for the best width found;
    the caller checks ``rel_error <= tol``. Assumes ``n_params`` is
    monotonically non-decreasing in ``width``, true for every backbone here.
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
