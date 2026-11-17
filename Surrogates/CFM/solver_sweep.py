"""
Solver-step sweep for one CFM checkpoint: CRPS/floor and W1 at each number of
midpoint steps, on exactly the samples ``main.evaluate_model`` draws.

The noise draws, events and batch size are those of ``evaluate_model``
(seed + EVAL_SINGLE for the single samples on the whole test set, seed +
EVAL_MULTI for the CRPS ensemble on the first CRPS_EVAL_EVENTS events), and
they are the same at every step count, so the steps are compared on paired
samples. At 100 steps the values reproduce metrics.json; ``reproduces_metrics``
records the largest difference.

    python Surrogates/CFM/solver_sweep.py --checkpoint <run_dir>/best_model.pt \
        --data <parquet> --seed 1 --out <run_dir>/solver_steps.json \
        [--steps 5 10 25 50 100] [--n_eval_samples 50]

Run through Experiments/solver_sweep.py, which picks the checkpoints and
aggregates the results.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import load_checkpoint, midpoint_integrate  # noqa: E402

from common import paths as _paths  # noqa: E402
from common.dataset import prepare_datasets  # noqa: E402
from common.features import TARGET_NAMES  # noqa: E402
from common.metrics import compute_crps, compute_wasserstein, crps_unconditional_floor  # noqa: E402
from common.precision import enforce_fp32  # noqa: E402
from common.provenance import checkpoint_sha256, write_json  # noqa: E402
from common.seeding import EVAL_MULTI, EVAL_SINGLE, seed_torch  # noqa: E402
from common.settings import CRPS_EVAL_EVENTS  # noqa: E402

BATCH = 4096  # evaluate_model's batch size; the noise draws depend on it


def _integrate(model, X, n_events, n_steps, device):
    out = []
    for start in range(0, n_events, BATCH):
        end = min(start + BATCH, n_events)
        c = torch.from_numpy(X[start:end]).float().to(device)
        x0 = model.noise_loc + model.noise_scale * torch.randn(end - start, 4, device=device)
        with torch.no_grad():
            out.append(midpoint_integrate(model, x0, c, n_steps).cpu().numpy())
    return np.concatenate(out, axis=0)


def sweep(checkpoint, data, seed, steps, n_eval_samples, device):
    model, stats, _ = load_checkpoint(checkpoint, device)
    datasets, _, _ = prepare_datasets(
        data,
        seed=seed,
        pt_min=stats.get("pt_min"),
        pt_max=stats.get("pt_max"),
        stage=stats.get("stage", "parton2reco"),
        require_common_event_set=stats.get("require_common_event_set"),
        conditioner_blocks=stats.get("conditioner_blocks"),
    )
    X = datasets["test"].X.numpy()
    y = datasets["test"].y.numpy()
    n_multi = min(len(y), CRPS_EVAL_EVENTS)
    floor = crps_unconditional_floor(y[:n_multi], n_samples=n_eval_samples)

    rows = []
    for n_steps in steps:
        t0 = time.perf_counter()
        seed_torch(seed + EVAL_SINGLE)
        single = _integrate(model, X, len(y), n_steps, device)
        seed_torch(seed + EVAL_MULTI)
        multi = np.stack(
            [_integrate(model, X, n_multi, n_steps, device) for _ in range(n_eval_samples)], axis=1
        )
        row = {"n_steps": int(n_steps), "sampling_time_s": time.perf_counter() - t0}
        crps = compute_crps(y[:n_multi], multi)
        for name in TARGET_NAMES:
            row[f"crps_ratio_{name}"] = crps[f"crps_{name}"] / floor[f"crps_floor_{name}"]
        row.update({k: v for k, v in compute_wasserstein(y, single).items() if k.startswith("w1_")})
        rows.append(row)
        print(f"[solver_sweep] n_steps={n_steps}: " + ", ".join(
            f"{k}={v:.5g}" for k, v in row.items() if k != "n_steps"), flush=True)
    return rows, len(y), n_multi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 10, 25, 50, 100])
    ap.add_argument("--n_eval_samples", type=int, default=50)
    args = ap.parse_args(argv)
    enforce_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows, n_test, n_multi = sweep(args.checkpoint, args.data, args.seed, args.steps,
                                  args.n_eval_samples, device)
    result = dict(
        checkpoint=_paths.rel(Path(args.checkpoint)),
        checkpoint_sha256=checkpoint_sha256(args.checkpoint),
        seed=args.seed,
        solver="midpoint",
        n_test=n_test,
        crps_n_events=n_multi,
        crps_n_samples=args.n_eval_samples,
        steps=rows,
    )
    metrics_path = Path(args.checkpoint).parent / "metrics.json"
    at_100 = next((r for r in rows if r["n_steps"] == 100), None)
    if at_100 is not None and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        diffs = [abs(at_100[k] - metrics[k]) for k in at_100 if k in metrics]
        result["reproduces_metrics"] = dict(n_keys=len(diffs), max_abs_diff=max(diffs) if diffs else None)
        print(f"[solver_sweep] 100 steps vs metrics.json: max |diff| = {result['reproduces_metrics']['max_abs_diff']}")
    write_json(args.out, result)


if __name__ == "__main__":
    main()
