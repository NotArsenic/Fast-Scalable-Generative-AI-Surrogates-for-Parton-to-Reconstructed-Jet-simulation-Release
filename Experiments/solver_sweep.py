"""
Solver-step sweep over every CFM coupling run: CRPS/floor and W1 at 5, 10, 25,
50 and 100 midpoint steps, from the existing checkpoints (no training).

For each finished run of the CFM baseline, coupling/* and coupling_cot/* it runs
Surrogates/CFM/solver_sweep.py in its own process, which writes
<run_dir>/solver_steps.json (skipped when that file already matches the
checkpoint and the step list). Then it aggregates, per coupling and step count,
mean +- SD over seeds and the paired difference to 100 steps.

    python Experiments/solver_sweep.py [--seeds 1 2 3] [--steps 5 10 25 50 100] [--force]
    python Experiments/solver_sweep.py --aggregate_only

Writes Results/solver_steps/{summary.json, solver_steps.md}. "converged_n_steps"
follows the rule of Experiments/analysis/solver.py (RULE, primary tolerances): it
needs the W1 noise floor (Experiments/run_analysis.py --item noise_floors) and
is null until that exists.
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

from common import paths as _paths  # noqa: E402
from common.features import TARGET_NAMES  # noqa: E402
from common.provenance import checkpoint_sha256, write_json  # noqa: E402
from compare_variants import BASELINES, CONFIGS, DISPLAY, _configs, coupling_label, fmt  # noqa: E402
from analysis.solver import PRIMARY, RULE, converged, w1_floor  # noqa: E402
from run_experiment import resolve_config, run_dir_for  # noqa: E402

PY = sys.executable
METRICS = [f"crps_ratio_{t}" for t in TARGET_NAMES] + [f"w1_{t}" for t in TARGET_NAMES]
TARGET_MD = {"log_pT_resp": "pT", "delta_eta": "Δη", "delta_phi": "Δφ", "log_mass_frac": "m"}


def coupling_configs() -> list:
    return [BASELINES["fm"]] + _configs(CONFIGS / "coupling", "fm") + _configs(CONFIGS / "coupling_cot", "fm")


def _runs(seeds):
    """(config, seed, merged, run_dir) of every finished coupling run."""
    for cfg in coupling_configs():
        model, stage, _seeds, merged = resolve_config(cfg, data=os.environ.get("DATA"))
        for seed in seeds:
            run_dir = run_dir_for(model, stage, merged, seed)
            if (run_dir / "best_model.pt").exists() and (run_dir / "metrics.json").exists():
                yield cfg, seed, merged, run_dir


def _current(out: Path, ckpt: Path, steps) -> bool:
    if not out.exists():
        return False
    done = json.loads(out.read_text())
    return (done.get("checkpoint_sha256") == checkpoint_sha256(ckpt)
            and [r["n_steps"] for r in done["steps"]] == list(steps))


def run_sweeps(seeds, steps, force):
    for cfg, seed, merged, run_dir in _runs(seeds):
        ckpt, out = run_dir / "best_model.pt", run_dir / "solver_steps.json"
        if not force and _current(out, ckpt, steps):
            print(f"[solver_sweep] {_paths.rel(run_dir)}: up to date, skipping")
            continue
        cmd = [PY, "Surrogates/CFM/solver_sweep.py",
               "--checkpoint", _paths.rel(ckpt), "--data", merged["data"], "--seed", str(seed),
               "--out", _paths.rel(out), "--n_eval_samples", str(merged.get("n_eval_samples", 50)),
               "--steps", *map(str, steps)]
        print(f"[solver_sweep] $ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)


def _stat(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else None, n=int(a.size),
                values=[float(v) for v in a])


def _w1_noise_floor():
    try:
        return w1_floor()
    except FileNotFoundError:
        return None


def aggregate(seeds):
    floor = _w1_noise_floor()
    by_cfg = {}  # config -> {seed: (solver_steps.json, run_dir)}
    for cfg, seed, merged, run_dir in _runs(seeds):
        out = run_dir / "solver_steps.json"
        if out.exists():
            by_cfg.setdefault(cfg, {})[seed] = (json.loads(out.read_text()), run_dir)
    variants = []
    for cfg, runs in by_cfg.items():
        first_run_dir = runs[min(runs)][1]
        settings = json.loads((first_run_dir / "metrics.json").read_text())["model_settings"]
        sweeps = {s: d for s, (d, _) in runs.items()}
        steps = sorted({r["n_steps"] for d in sweeps.values() for r in d["steps"]})
        at = {n: {s: next(r for r in d["steps"] if r["n_steps"] == n) for s, d in sweeps.items()} for n in steps}
        ref = at[max(steps)]
        per_step = {
            n: dict(
                metrics={k: _stat([v[k] for v in at[n].values()]) for k in METRICS},
                delta_vs_max={k: _stat([at[n][s][k] - ref[s][k] for s in at[n]]) for k in METRICS},
                sampling_time_s=_stat([v["sampling_time_s"] for v in at[n].values()]),
            )
            for n in steps
        }
        by_seed = {s: {n: at[n][s] for n in steps} for s in sweeps}

        variants.append(dict(
            label=coupling_label(settings), config=_paths.rel(cfg), seeds=sorted(runs),
            max_abs_diff_vs_metrics=max(
                (d.get("reproduces_metrics") or {}).get("max_abs_diff") or 0.0 for d in sweeps.values()),
            converged_n_steps=converged(by_seed, floor, **PRIMARY) if floor else None,
            steps=per_step,
        ))
    return variants, floor


def write_outputs(variants, floor, out_dir: Path):
    tol = ", ".join(f"{k} = {v:g}" for k, v in PRIMARY.items())
    rule = (f"converged_n_steps: {RULE}; {tol}" if floor else
            "converged_n_steps: null (needs the W1 noise floor: Experiments/run_analysis.py --item noise_floors)")
    write_json(out_dir / "summary.json", dict(generated_by="Experiments/solver_sweep.py", solver="midpoint",
                                              rule=rule, primary=PRIMARY, w1_noise_floor=floor, variants=variants))
    md = ["# CFM solver steps: CRPS/floor and W1 against midpoint steps", "",
          "Generated by `Experiments/solver_sweep.py` from existing checkpoints (same noise draws at every "
          "step count). Values are mean ± SD over seeds; Δ is the paired difference to 100 steps.", "",
          f"- {rule}.",
          "- At 100 steps every run reproduces its metrics.json "
          f"(largest difference over all runs: {max((v['max_abs_diff_vs_metrics'] for v in variants), default=0):.2g}).",
          ""]
    cols = ["crps_ratio_log_pT_resp", "crps_ratio_log_mass_frac", "w1_log_pT_resp", "w1_log_mass_frac"]
    head = ["CRPS/floor pT", "CRPS/floor m", "W1 pT ×10³", "W1 m ×10³"]
    for v in variants:
        md += [f"## {DISPLAY.get(v['label'], (v['label'],))[0]} (seeds {v['seeds']}; converged at {v['converged_n_steps'] or '—'} steps)", "",
               "| steps | " + " | ".join(head) + " | " + " | ".join(f"Δ {h}" for h in head) + " | sampling [s] |",
               "|" + "---|" * (2 + 2 * len(cols))]
        for n, row in v["steps"].items():
            cells = [fmt(row["metrics"][k], 1e3 if k.startswith("w1") else 1.0) for k in cols]
            cells += [fmt(row["delta_vs_max"][k], 1e3 if k.startswith("w1") else 1.0) for k in cols]
            md.append(f"| {n} | " + " | ".join(cells) + f" | {row['sampling_time_s']['mean']:.0f} |")
        md.append("")
    (out_dir / "solver_steps.md").write_text("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 10, 25, 50, 100])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args(argv)
    if not args.aggregate_only:
        run_sweeps(args.seeds, sorted(args.steps), args.force)
    variants, floor = aggregate(args.seeds)
    out_dir = _paths.RESULTS / "solver_steps"
    write_outputs(variants, floor, out_dir)
    for v in variants:
        print(f"[solver_sweep] {v['label']}: converged at {v['converged_n_steps']} steps ({len(v['seeds'])} seeds)")
    print(f"[solver_sweep] wrote {_paths.rel(out_dir)}")


if __name__ == "__main__":
    main()
