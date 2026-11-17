"""
Joint HDR calibration of the CFM MLP and the MDN MLP at the same n (events) and
M (samples per event), from existing checkpoints (no training).

The CFM evaluation already uses the CFM config's n_hdr_events x n_hdr_samples
(20k x 20; metrics.json). The MDN evaluation uses 100k x 50, so this recomputes
the MDN HDR coverage on the same first n test events with M samples each (MDN
density exact; CFM density an ODE estimate at n_hdr_steps, see metrics.json
hdr_scheme_note). The MDN part runs in its own process, like the evaluation:
seed + EVAL_HDR, batches of 4096 events.

    python Experiments/hdr_matched.py [--seeds 1 2 3]

Writes <MDN run_dir>/hdr_matched.json and Results/hdr_matched/{summary.json, hdr_matched.md}.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Experiments"))

PY = sys.executable
KEYS = ("hdr_max_deviation", "hdr_rank_ks")


def worker(checkpoint, data, seed, n_events, n_samples, out):
    """MDN HDR coverage on the first n_events test events, n_samples draws each."""
    sys.path.insert(0, str(REPO / "Surrogates" / "MDN"))
    import torch
    from inference import compute_hdr_logp, load_checkpoint

    from common import paths as _paths
    from common.dataset import prepare_datasets
    from common.metrics import compute_hdr_coverage
    from common.precision import enforce_fp32
    from common.provenance import checkpoint_sha256, write_json
    from common.seeding import EVAL_HDR, seed_torch

    enforce_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, stats, _ = load_checkpoint(checkpoint, device)
    datasets, _, _ = prepare_datasets(
        data, seed=seed, pt_min=stats.get("pt_min"), pt_max=stats.get("pt_max"),
        stage=stats.get("stage", "parton2reco"),
        require_common_event_set=stats.get("require_common_event_set"),
        conditioner_blocks=stats.get("conditioner_blocks"),
    )
    X, y = datasets["test"].X.numpy(), datasets["test"].y.numpy()
    n = min(len(y), n_events)
    seed_torch(seed + EVAL_HDR)
    lp_truth, lp_samp = [], []
    with torch.no_grad():
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            t, s = compute_hdr_logp(
                model,
                torch.from_numpy(X[start:end]).float().to(device),
                torch.from_numpy(y[start:end]).float().to(device),
                n_samples=n_samples,
            )
            lp_truth.append(t.cpu().numpy())
            lp_samp.append(s.cpu().numpy())
    hdr = compute_hdr_coverage(np.concatenate(lp_truth), np.concatenate(lp_samp))
    write_json(out, dict(
        checkpoint=_paths.rel(Path(checkpoint)),
        checkpoint_sha256=checkpoint_sha256(checkpoint),
        seed=seed, n_events=n, n_samples=n_samples,
        metrics={k: v for k, v in hdr.items() if isinstance(v, (int, float))},
    ))
    print(f"[hdr_matched] MDN seed {seed}, n={n}, M={n_samples}: "
          + ", ".join(f"{k}={hdr[k]:.4f}" for k in KEYS), flush=True)


def _stat(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else None, n=int(a.size),
                values=[float(v) for v in a])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--checkpoint")
    ap.add_argument("--data")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n_events", type=int)
    ap.add_argument("--n_samples", type=int)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.worker:
        worker(args.checkpoint, args.data, args.seed, args.n_events, args.n_samples, args.out)
        return

    from common import paths as _paths
    from common.provenance import write_json
    from compare_variants import BASELINES, fmt
    from run_experiment import resolve_config, run_dir_for

    runs = {}
    for key in ("fm", "mdn"):
        model, stage, _seeds, merged = resolve_config(BASELINES[key], data=os.environ.get("DATA"))
        runs[key] = (merged, {s: run_dir_for(model, stage, merged, s) for s in args.seeds})
    fm_merged, fm_dirs = runs["fm"]
    mdn_merged, mdn_dirs = runs["mdn"]

    rows = {"CFM MLP": {}, "MDN MLP (matched)": {}, "MDN MLP (own evaluation)": {}}
    for seed in args.seeds:
        fm_metrics = json.loads((fm_dirs[seed] / "metrics.json").read_text())
        n, m = fm_metrics["hdr_n_events"], fm_metrics["hdr_n_samples"]
        rows["CFM MLP"][seed] = (n, m, {k: fm_metrics[k] for k in KEYS})
        mdn_metrics = json.loads((mdn_dirs[seed] / "metrics.json").read_text())
        rows["MDN MLP (own evaluation)"][seed] = (
            mdn_metrics["hdr_n_events"], mdn_metrics["hdr_n_samples"], {k: mdn_metrics[k] for k in KEYS})
        out = mdn_dirs[seed] / "hdr_matched.json"
        ckpt = mdn_dirs[seed] / "best_model.pt"
        cmd = [PY, "Experiments/hdr_matched.py", "--worker", "--checkpoint", _paths.rel(ckpt),
               "--data", mdn_merged["data"], "--seed", str(seed), "--n_events", str(n),
               "--n_samples", str(m), "--out", _paths.rel(out)]
        print(f"[hdr_matched] $ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
        done = json.loads(out.read_text())
        rows["MDN MLP (matched)"][seed] = (done["n_events"], done["n_samples"], done["metrics"])

    summary = {}
    for name, per_seed in rows.items():
        sizes = {(n, m) for n, m, _ in per_seed.values()}
        summary[name] = dict(n_events_x_samples=sorted(sizes),
                             **{k: _stat([v[k] for _, _, v in per_seed.values()]) for k in KEYS})
    out_dir = _paths.RESULTS / "hdr_matched"
    write_json(out_dir / "summary.json", dict(generated_by="Experiments/hdr_matched.py", seeds=args.seeds,
                                              rows=summary))
    md = ["# Joint HDR calibration at matched n and M", "",
          "Generated by `Experiments/hdr_matched.py`. Mean ± SD over seeds "
          f"{args.seeds}; lower is better. The CFM density is an ODE estimate, the MDN density exact.", "",
          "| model | n × M | HDR max deviation ×10² | HDR rank KS ×10² |", "|---|---|---|---|"]
    for name, row in summary.items():
        sizes = ", ".join(f"{n:,} × {m}" for n, m in row["n_events_x_samples"])
        md.append(f"| {name} | {sizes} | {fmt(row['hdr_max_deviation'], 1e2)} | {fmt(row['hdr_rank_ks'], 1e2)} |")
    (out_dir / "hdr_matched.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
