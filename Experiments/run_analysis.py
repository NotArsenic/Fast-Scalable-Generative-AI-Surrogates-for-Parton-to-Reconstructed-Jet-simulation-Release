"""
Post-hoc analysis of the trained runs: reference samplers, noise floors, jet-physics
tests, calibration within conditioning cells, p_T^parton extrapolation, zero-shot
Z -> q qbar transfer, and every analysis table and figure. Run from the repository root.

    python Experiments/run_analysis.py --all
    python Experiments/run_analysis.py --item focus_figures [--item ...]
    python Experiments/run_analysis.py --list

Writes Results/analysis/: numbers.json (one entry per number, with its sources
and the code commit), tables/, figures/ (+ figures/data/) and census/. Items that
sample a model write their raw outputs next to the runs or under Results/, and the
item here reads them.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis import baselines, cell_calibration, census, curves, derived, extra_figures, extrapolation, figures, floors, focus_figures, focus_more, physics_figures, physics_samples, gpu, main_tables, oversampling, physics, reports, sample_floors, samples, solver, swiglu, tables, timing, zcheck, zeval  # noqa: E402
from analysis.common import Numbers  # noqa: E402

ITEMS = {  # in dependency order: --all runs them top to bottom
    # inventory and source records (no model)
    "census_runs": census.item_runs,
    "census_data": census.item_data,
    "census_record": census.item_record,
    "z0": zcheck.item_z0,
    # model sampling (GPU): evaluation samples, reference samplers, out-of-range and Z frames
    "eval_samples": gpu.item_eval_samples,
    "baselines_eval": baselines.item_baselines_eval,
    "extrapolation_samples": extrapolation.item_extrapolation_samples,
    "z_samples": zeval.item_z_samples,
    # analyses of the stored samples and run outputs
    "noise_floors": floors.item_noise_floors,
    "lean_check": samples.item_lean_check,
    "crps_estimator": samples.item_crps_estimator,
    "closure": samples.item_closure,
    "residual_mass": samples.item_residual_mass,
    "flavot_overshoot": physics.item_flavot_overshoot,
    "flavour_maps": physics.item_flavour_maps,
    "curves": curves.item_curves,
    "swiglu": swiglu.item_swiglu,
    "physics_samples": physics_samples.item_physics_samples,
    "cell_calibration": cell_calibration.item_cell_calibration,
    "same_partons": sample_floors.item_same_partons,
    "dijet_ks": sample_floors.item_dijet_ks,
    "oversampling": oversampling.item_oversampling,
    "extrapolation": extrapolation.item_extrapolation,
    "z_physics": zeval.item_z_physics,
    # paired statistics and tables
    "d1": tables.item_d1,
    "d2": tables.item_d2,
    "d4": tables.item_d4,
    "ll": tables.item_ll,
    "paired_sd": tables.item_paired_sd,
    "solver_convergence": solver.item_solver_convergence,
    "matched_steps": solver.item_matched_steps,
    "timing": timing.item_timing,
    "report_tables": reports.item_report_tables,
    "derived": derived.item_derived,
    "main_tables": main_tables.item_main_tables,
    # figures (stored JSON only)
    "physics_figures": physics_figures.item_physics_figures,
    "focus_figures": focus_figures.item_focus_figures,
    "focus_more": focus_more.item_focus_more,
    "extra_figures": extra_figures.item_extra_figures,
    "figures": figures.item_figures,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--item", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(ITEMS))
        return
    todo = list(ITEMS) if args.all else args.item
    unknown = [i for i in todo if i not in ITEMS]
    if unknown:
        raise SystemExit(f"[analysis] unknown item(s) {unknown}; --list shows them")
    numbers = Numbers()
    for item in todo:
        t0 = time.time()
        print(f"[analysis] {item} ...", flush=True)
        ITEMS[item](numbers)
        numbers.save()
        os.sync()
        print(f"[analysis] {item} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
