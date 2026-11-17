"""
Re-draw one MDN checkpoint's evaluation samples exactly as ``main.evaluate_model``
draws them (seed + EVAL_SINGLE: one sample per test jet; seed + EVAL_MULTI: the
CRPS ensemble on the first CRPS_EVAL_EVENTS test jets; batches of 4096) and save
them (common.eval_samples). No training.

    python Surrogates/MDN/eval_samples.py --checkpoint <run_dir>/best_model.pt \
        --data <parquet> --seed 1 --out <run_dir>/eval_samples
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import load_checkpoint  # noqa: E402

from common import eval_samples  # noqa: E402
from common import paths as _paths  # noqa: E402
from common.dataset import prepare_datasets  # noqa: E402
from common.precision import enforce_fp32  # noqa: E402
from common.provenance import checkpoint_sha256  # noqa: E402
from common.seeding import EVAL_MULTI, EVAL_SINGLE, seed_torch  # noqa: E402
from common.settings import CRPS_EVAL_EVENTS  # noqa: E402

BATCH = 4096  # evaluate_model's batch size; the draws depend on it


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eval_samples", type=int, default=50)
    args = ap.parse_args(argv)
    enforce_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sha = checkpoint_sha256(args.checkpoint)
    if eval_samples.current(Path(args.out), sha):
        print(f"[eval_samples] {_paths.rel(Path(args.out))}: up to date")
        return
    model, stats, _ = load_checkpoint(args.checkpoint, device)
    datasets, _, raw = prepare_datasets(
        args.data, seed=args.seed, pt_min=stats.get("pt_min"), pt_max=stats.get("pt_max"),
        stage=stats.get("stage", "parton2reco"),
        require_common_event_set=stats.get("require_common_event_set"),
        conditioner_blocks=stats.get("conditioner_blocks"),
    )
    X = datasets["test"].X.numpy()
    y = datasets["test"].y.numpy()
    n_multi = min(len(y), CRPS_EVAL_EVENTS)
    t0 = time.perf_counter()
    with torch.no_grad():
        seed_torch(args.seed + EVAL_SINGLE)
        single = np.concatenate([
            model.sample(torch.from_numpy(X[s:s + BATCH]).float().to(device), n_samples=1).cpu().numpy()
            for s in range(0, len(y), BATCH)], axis=0)
        seed_torch(args.seed + EVAL_MULTI)
        multi = np.concatenate([
            model.sample(torch.from_numpy(X[s:min(s + BATCH, n_multi)]).float().to(device),
                         n_samples=args.n_eval_samples).cpu().numpy()
            for s in range(0, n_multi, BATCH)], axis=0)
    elapsed = time.perf_counter() - t0
    metrics = json.loads((Path(args.checkpoint).parent / "metrics.json").read_text())
    rep = eval_samples.reproduction(metrics, y, single, multi, raw["test"])
    eval_samples.write(Path(args.out), single, multi, dict(
        model="mdn", checkpoint=_paths.rel(Path(args.checkpoint)), checkpoint_sha256=sha, seed=args.seed,
        n_test=len(y), n_multi=n_multi, n_eval_samples=args.n_eval_samples, sampling_time_s=elapsed,
        reproduction=rep,
    ))
    print(f"[eval_samples] {_paths.rel(Path(args.out))}: {elapsed:.0f} s; reproduces metrics.json "
          f"to {rep['max_abs_diff']} ({rep['n_keys']} keys, worst {rep['worst_key']})", flush=True)


if __name__ == "__main__":
    main()
