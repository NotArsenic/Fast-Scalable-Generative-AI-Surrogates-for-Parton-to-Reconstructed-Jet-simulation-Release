"""
Draw one CFM checkpoint's samples on a frame of parton-jet pairs outside (or inside) the training p_T^parton window,
for the out-of-range evaluation (common.extrapolation; Experiments/analysis/extrapolation.py). Midpoint solver as
``evaluate_model`` (solver_sweep._integrate's batching), ``n_samples`` independent draws per jet, seed + EVAL_EXTRAP.
No training.

    python Surrogates/CFM/eval_extrapolation.py --checkpoint <run_dir>/best_model.pt \
        --frame <frame.parquet> --seed 1 --out <out> [--n_samples 20] [--n_steps 100]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import load_checkpoint  # noqa: E402
from solver_sweep import _integrate  # noqa: E402

from common import extrapolation  # noqa: E402
from common.precision import enforce_fp32  # noqa: E402
from common.provenance import checkpoint_sha256  # noqa: E402
from common.seeding import EVAL_EXTRAP, seed_torch  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=20)
    ap.add_argument("--n_steps", type=int, default=100)
    args = ap.parse_args(argv)
    enforce_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    sha, fsha = checkpoint_sha256(args.checkpoint), extrapolation.file_sha256(args.frame)
    if extrapolation.current(out, sha, fsha, args.n_samples):
        print(f"[eval_extrapolation] {extrapolation.rel(out)}: up to date")
        return
    model, stats, _ = load_checkpoint(args.checkpoint, device)
    X = extrapolation.conditioner(args.frame, stats)
    t0 = time.perf_counter()
    seed_torch(args.seed + EVAL_EXTRAP)
    samples = np.stack([_integrate(model, X, len(X), args.n_steps, device) for _ in range(args.n_samples)], axis=1)
    elapsed = time.perf_counter() - t0
    extrapolation.write(out, samples, dict(
        model="fm", checkpoint=extrapolation.rel(args.checkpoint), checkpoint_sha256=sha,
        frame=extrapolation.rel(args.frame), frame_sha256=fsha, seed=args.seed, solver="midpoint",
        n_steps=args.n_steps, n=len(X), n_samples=args.n_samples, sampling_time_s=elapsed))
    print(f"[eval_extrapolation] {extrapolation.rel(out)}: {len(X):,} jets x {args.n_samples} in {elapsed:.0f} s", flush=True)


if __name__ == "__main__":
    main()
