"""
Forward passes at initialisation (no optimiser step, no training): the hidden-state
scale after every unit of the CFM velocity nets, on one training batch.

The nets are built right after ``torch.manual_seed(seed)``, as ``train.py`` builds
them (nothing between the seed and the build draws from torch's generator), so the
weights are the trained runs' initial weights. Variants: (i) SwiGLU without LN,
(ii) SwiGLU with one parameter-free LayerNorm before the head only, (iii) SwiGLU +
LN after every unit, (iv) the plain MLP. Per unit it records the RMS of the
hidden state, of its input-dependent part (spread across the batch) and of its
batch-mean pattern.

    python Surrogates/CFM/init_diagnostic.py --batch <npz> --seed 1 --width 360 --out <json>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbones import build_velocity_net  # noqa: E402

from common.precision import enforce_fp32  # noqa: E402
from common.provenance import write_json  # noqa: E402


def _stats(h: torch.Tensor) -> dict:
    h = h.double()
    mean = h.mean(dim=0)
    return dict(rms=float(h.pow(2).mean().sqrt()), rms_input_dependent=float((h - mean).pow(2).mean().sqrt()),
                rms_batch_mean=float(mean.pow(2).mean().sqrt()))


@torch.no_grad()
def trace(model, kind: str, xt, t, c) -> list:
    out = []
    if kind == "mlp":
        h = torch.cat([xt, model.t_embedder(t), c], dim=-1)
        out.append(dict(unit=0, **_stats(h)))
        for i, layer in enumerate(model.net[:-1]):
            h = layer(h)
            if isinstance(layer, nn.SiLU):
                out.append(dict(unit=len(out), **_stats(h)))
        return out
    h = torch.cat([xt, model.t_embedder(t), c], dim=-1)
    out.append(dict(unit=0, **_stats(h)))
    for unit, norm in zip(model.units, model.norms):
        h = norm(unit(h))
        out.append(dict(unit=len(out), **_stats(h)))
    if kind == "swiglu_ln_head":
        h = nn.functional.layer_norm(h, h.shape[-1:])
        out.append(dict(unit="LN before head", **_stats(h)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batch", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--mlp_width", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    enforce_fp32()
    b = np.load(args.batch)
    c = torch.from_numpy(b["X"]).float()
    y = torch.from_numpy(b["y"]).float()
    loc, scale = torch.from_numpy(b["loc"]).float(), torch.from_numpy(b["scale"]).float()
    g = torch.Generator().manual_seed(10_000 + args.seed)
    x0 = loc + scale * torch.randn(y.shape, generator=g)
    t = torch.rand(len(y), 1, generator=g)
    xt = (1 - t) * x0 + t * y
    res = {}
    for kind, opts, width in (("swiglu_no_ln", dict(activation="swiglu"), args.width),
                              ("swiglu_ln_head", dict(activation="swiglu"), args.width),
                              ("swiglu_ln_every_unit", dict(activation="swiglu", hidden_norm="layernorm"), args.width),
                              ("mlp", {}, args.mlp_width)):
        torch.manual_seed(args.seed)  # train.py: manual_seed(seed), then the build is the first draw
        model = build_velocity_net(cond_dim=c.shape[1], target_dim=4, width=width, depth=6, **opts)
        res[kind] = dict(width=width, units=trace(model, "mlp" if kind == "mlp" else kind, xt, t, c))
    write_json(args.out, dict(seed=args.seed, batch_rows=int(len(y)), variants=res))


if __name__ == "__main__":
    main()
