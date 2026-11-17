"""
Calibrate the conditional-OT beta grid by how much re-pairing it does.

On real training batches (seed-1 split, batch 16384, OT chunks of 256 as in
training), it measures for each beta the fraction of rows whose noise is moved
to another row (``repaired_frac``) and the transport cost relative to the
identity pairing. beta = 0 is minibatch OT. The sweep configs
(Experiments/configs/coupling_cot/) use the betas that re-pair about 90%, 50%,
20% and 5% of rows.

    python Experiments/calibrate_cot_beta.py [--betas 0 0.6 5 20 65] [--n_batches 6]

Writes Results/cot_beta_calibration.json.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Surrogates" / "CFM"))

from common import paths as _paths  # noqa: E402
from common.dataset import prepare_datasets  # noqa: E402
from common.provenance import write_json  # noqa: E402
from common.settings import DATA_PATH  # noqa: E402
from coupling import COUPLING_DEFAULTS, Coupler  # noqa: E402

SWEEP_BETAS = (0.6, 5.0, 20.0, 65.0)  # Experiments/configs/coupling_cot/
DEFAULT_BETAS = sorted({0.0, *SWEEP_BETAS, *(float(b) for b in np.round(np.logspace(-3, 2, 26), 6))})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.environ.get("DATA", str(DATA_PATH)))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--betas", type=float, nargs="+", default=DEFAULT_BETAS)
    ap.add_argument("--n_batches", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=16384)
    ap.add_argument("--ot_batch_size", type=int, default=256)
    args = ap.parse_args(argv)

    datasets, stats, _ = prepare_datasets(args.data, seed=args.seed)
    X, Y = datasets["train"].X, datasets["train"].y
    loc, scale = Y.mean(0), Y.std(0)
    g = torch.Generator().manual_seed(0)
    batches = [torch.randperm(len(X), generator=g)[: args.batch_size] for _ in range(args.n_batches)]

    rows = []
    for beta in args.betas:
        cfg = dict(COUPLING_DEFAULTS, ot_solver="exact", ot_batch_size=args.ot_batch_size)
        if beta == 0:
            cfg["coupling"] = "minibatch_ot"
        else:
            cfg.update(coupling="conditional_ot", ot_beta=float(beta))
        coupler = Coupler(cfg, scale, stats)
        repaired, cost_ratio = [], []
        for idx in batches:
            x0 = loc + scale * torch.randn(len(idx), Y.shape[1], generator=g)
            _, info = coupler(x0, Y[idx], X[idx])
            repaired.append(info["repaired_frac"])
            cost_ratio.append(info["cost"] / info["cost_identity"])
        rows.append(dict(
            beta=float(beta),
            repaired_frac=float(np.mean(repaired)),
            repaired_frac_sd=float(np.std(repaired, ddof=1)),
            cost_over_identity=float(np.mean(cost_ratio)),
        ))
        print(f"[calibrate_cot_beta] beta={beta:<10g} re-paired {rows[-1]['repaired_frac']:.4f}"
              f"  cost/identity {rows[-1]['cost_over_identity']:.3f}", flush=True)

    out = _paths.RESULTS / "cot_beta_calibration.json"
    write_json(out, dict(
        generated_by="Experiments/calibrate_cot_beta.py",
        seed=args.seed, batch_size=args.batch_size, ot_batch_size=args.ot_batch_size,
        n_batches=args.n_batches, cond_features="informative (coupling.COND_DISTANCE_FEATURES)",
        rows=rows,
    ))
    print(f"[calibrate_cot_beta] wrote {_paths.rel(out)}")


if __name__ == "__main__":
    main()
