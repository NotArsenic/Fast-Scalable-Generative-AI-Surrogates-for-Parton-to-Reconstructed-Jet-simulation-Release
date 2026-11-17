"""
Pick the conditional-OT beta that gets the extra seeds (run_all.sh phase cot).

Rule: the smallest beta (the most OT) whose seed-1 validation CRPS/floor, on
both the mass and the pT response, is at most 0.002 above independent
coupling. If none qualifies, the largest beta.

Validation CRPS is the training probe (losses.json val_crps_history: the first
20k validation events, 20 samples, 20 midpoint steps), averaged over the last
10 epochs, where the learning rate is ~0 and the spread is probe noise. The
floor is the exact unconditional CRPS floor of the same validation events
(common.metrics.crps_unconditional_floor); every seed-1 run shares it.

    python Experiments/select_cot_beta.py [--seed 1]

Prints the chosen config path on the last line and writes
Results/cot_beta_selection.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Experiments"))

from common import paths as _paths  # noqa: E402
from common.provenance import write_json  # noqa: E402
from run_experiment import identity_hash, resolve_config, run_dir_for  # noqa: E402

TOLERANCE = 0.002
LAST_EPOCHS = 10
TARGETS = ("log_pT_resp", "log_mass_frac")
BASELINE = _paths.CONFIGS / "baseline" / "fm_parton2reco_b16384.json"
SWEEP_DIR = _paths.CONFIGS / "coupling_cot"


def _finished_run(config_path: Path, seed: int):
    """(run_dir, merged config, losses) of a finished seed, or SystemExit."""
    model, stage, _seeds, merged = resolve_config(config_path, data=os.environ.get("DATA"))
    run_dir = run_dir_for(model, stage, merged, seed)
    stats_path = run_dir / "stats.json"
    if not stats_path.exists():
        raise SystemExit(f"[select_cot_beta] {_paths.rel(run_dir)} has not finished training")
    stats = json.loads(stats_path.read_text())
    if stats.get("config_hash") != identity_hash(merged, model, stage):
        raise SystemExit(f"[select_cot_beta] {_paths.rel(run_dir)}: stale run directory")
    losses = json.loads((run_dir / "losses.json").read_text())
    if len(losses["val_crps_history"]) != merged.get("epochs", 100):
        raise SystemExit(f"[select_cot_beta] {_paths.rel(run_dir)}: training is incomplete")
    return run_dir, merged, stats, losses


def _val_crps(losses: dict) -> dict:
    tail = losses["val_crps_history"][-LAST_EPOCHS:]
    return {t: float(np.mean([row[f"crps_{t}"] for row in tail])) for t in TARGETS}


def _val_floor(merged: dict, stats: dict, losses: dict, seed: int) -> dict:
    from common.dataset import prepare_datasets
    from common.metrics import crps_unconditional_floor

    datasets, _, _ = prepare_datasets(
        merged["data"],
        seed=seed,
        pt_min=stats.get("pt_min"),
        pt_max=stats.get("pt_max"),
        stage=stats.get("stage", "parton2reco"),
        conditioner_blocks=stats.get("conditioner_blocks"),
    )
    n = losses["val_crps_config"]["n_events"]
    floor = crps_unconditional_floor(datasets["val"].y[:n].numpy())
    return {t: floor[f"crps_floor_{t}"] for t in TARGETS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    sweep = sorted(SWEEP_DIR.glob("*.json"))
    if not sweep:
        raise SystemExit(f"[select_cot_beta] no configs under {_paths.rel(SWEEP_DIR)}")
    _, base_merged, base_stats, base_losses = _finished_run(BASELINE, args.seed)
    floor = _val_floor(base_merged, base_stats, base_losses, args.seed)
    ref = {t: _val_crps(base_losses)[t] / floor[t] for t in TARGETS}

    rows = []
    for path in sweep:
        run_dir, merged, _stats, losses = _finished_run(path, args.seed)
        ratio = {t: _val_crps(losses)[t] / floor[t] for t in TARGETS}
        delta = {t: ratio[t] - ref[t] for t in TARGETS}
        rows.append(dict(
            config=_paths.rel(path),
            run_dir=_paths.rel(run_dir),
            ot_beta=float(merged["ot_beta"]),
            val_crps_ratio=ratio,
            delta_vs_independent=delta,
            qualifies=all(d <= TOLERANCE for d in delta.values()),
            repaired_frac_last=(losses.get("repaired_frac_history") or [None])[-1],
        ))
    rows.sort(key=lambda r: r["ot_beta"])
    qualified = [r for r in rows if r["qualifies"]]
    chosen = qualified[0] if qualified else rows[-1]

    for r in rows:
        d = r["delta_vs_independent"]
        print(f"[select_cot_beta] beta={r['ot_beta']:g}: delta CRPS/floor pT {d['log_pT_resp']:+.4f}, "
              f"m {d['log_mass_frac']:+.4f} -> {'qualifies' if r['qualifies'] else 'no'}")
    write_json(_paths.RESULTS / "cot_beta_selection.json", dict(
        rule=(f"smallest beta whose seed-{args.seed} validation CRPS/floor (pT and mass) is at most "
              f"{TOLERANCE} above independent coupling; else the largest beta"),
        val_crps=f"mean of the last {LAST_EPOCHS} epochs of losses.json val_crps_history",
        seed=args.seed,
        floor=floor,
        independent=dict(config=_paths.rel(BASELINE), val_crps_ratio=ref),
        sweep=rows,
        chosen=chosen["config"],
        any_qualified=bool(qualified),
    ))
    print(chosen["config"])


if __name__ == "__main__":
    main()
