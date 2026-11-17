"""
Solver-step convergence and the couplings at matched step counts,
from the per-run solver sweeps (<run_dir>/solver_steps.json: CRPS/floor and W1
of every target at 5, 10, 25, 50, 100 midpoint steps on paired noise draws).

converged_steps = the smallest s such that, in every seed and every target,
    CRPS/floor(s) - CRPS/floor(100) <= tol_c   and
    W1(s) - W1(100) <= max(tol_w, k * W1 noise floor)       (one-sided: only degradation counts)
with the W1 noise floor of floors.py (truth vs truth at the evaluation's sample size).
"""

from __future__ import annotations

import numpy as np

from .common import OUT, Numbers, load_json, paired, rel, src, write_json
from .tables import COUPLINGS, T_CRIT, TMD, TTEX, display, handle_runs, write_table

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")
STEPS = (5, 10, 25, 50, 100)
PRIMARY = dict(tol_c=1e-4, k=1.0, tol_w=0.0)
RULE = ("smallest s in {5, 10, 25, 50, 100} with, in every seed and target, CRPS/floor(s) - CRPS/floor(100) "
        "<= tol_c and W1(s) - W1(100) <= max(tol_w, k * W1 noise floor); one-sided (only degradation counts)")
GRID = [(tc, k) for tc in (5e-5, 1e-4, 2.5e-4) for k in (0.5, 1.0, 2.0)]


def sweeps(label: str) -> dict:
    """{seed: {n_steps: row}} of one coupling's solver sweeps."""
    out = {}
    for s, d in handle_runs(("coupling", label)).items():
        p = d / "solver_steps.json"
        if p.exists():
            out[s] = {r["n_steps"]: r for r in load_json(p)["steps"]}
    return out


def w1_floor() -> dict:
    nf = load_json(OUT / "floors" / "noise_floors.json")["per_seed"]
    return {t: float(np.mean([sp[f"w1_{t}"] for s in nf.values() for sp in s["splits"]])) for t in TARGETS}


def converged(sw: dict, floor: dict, tol_c: float, k: float, tol_w: float = 0.0) -> int:
    """The convergence rule (RULE) on {seed: {n_steps: row}}; also used by Experiments/solver_sweep.py."""
    for n in STEPS:
        ok = all(
            sw[s][n][f"crps_ratio_{t}"] - sw[s][100][f"crps_ratio_{t}"] <= tol_c
            and sw[s][n][f"w1_{t}"] - sw[s][100][f"w1_{t}"] <= max(tol_w, k * floor[t])
            for s in sw for t in TARGETS)
        if ok:
            return n
    return 100


def item_solver_convergence(numbers: Numbers) -> None:
    import compare_variants as cv

    numbers.clear_item("solver_convergence")
    floor = w1_floor()
    out, rows_md, rows_tex = {}, [], []
    for lab in COUPLINGS:
        sw = sweeps(lab)
        res = {f"tol_c={tc:g},k={k:g}": converged(sw, floor, tc, k) for tc, k in GRID}
        prim = converged(sw, floor, **PRIMARY)
        out[lab] = dict(seeds=sorted(sw), primary=prim, grid=res)
        numbers.add(f"SOLVER.converged_steps.{lab.replace(' ', '_')}", prim, item="solver_convergence",
                    unit="midpoint steps", n_seeds=len(sw),
                    sources=[src(d / "solver_steps.json", "steps[]", s) for s, d in handle_runs(("coupling", lab)).items()]
                    + [src(OUT / "floors" / "noise_floors.json", "w1_<target>")],
                    note="primary rule tol_c = 1e-4, k = 1, tol_w = 0; every seed and every target; one-sided",
                    grid=res)
        mark = "†" if len(sw) < 3 else ""
        disp = cv.DISPLAY.get(lab, (lab, lab))
        rows_md.append([disp[0] + (f" {mark}" if mark else ""), len(sw), prim] + [res[f"tol_c={tc:g},k={k:g}"] for tc, k in GRID])
        rows_tex.append([disp[1] + (r"$^\dagger$" if mark else ""), len(sw), prim] + [res[f"tol_c={tc:g},k={k:g}"] for tc, k in GRID])
    write_json(OUT / "solver" / "convergence.json", dict(
        rule=RULE, primary=PRIMARY, w1_noise_floor=floor, couplings=out))
    for t in TARGETS:
        numbers.add(f"SOLVER.w1_floor_used.{t}", floor[t], item="solver_convergence", unit="target units",
                    sources=[src(OUT / "floors" / "noise_floors.json", f"per_seed.<s>.splits[].w1_{t}")])
    heads = [f"tol_c={tc:g}, k={k:g}" for tc, k in GRID]
    notes = ["Converged steps: the smallest midpoint step count s ∈ {5, 10, 25, 50, 100} such that in every seed and "
             "for every target CRPS/floor(s) − CRPS/floor(100) ≤ tol_c and W1(s) − W1(100) ≤ k × the W1 noise floor "
             "(truth vs truth at the evaluation's sample size); one-sided (only degradation counts). Primary: "
             "tol_c = 1e-4, k = 1. Paired noise draws at every s (Experiments/solver_sweep.py).",
             "† One seed."]
    write_table("SOLVER_convergence", "Converged midpoint steps per coupling and rule",
                ["coupling", "seeds", "primary"] + heads, ["Coupling", "seeds", "primary"] + heads,
                rows_md, rows_tex, notes)


def item_matched_steps(numbers: Numbers) -> None:
    import compare_variants as cv

    numbers.clear_item("matched_steps")
    ind = sweeps("independent")
    keys = [("crps_ratio_log_pT_resp", "CRPS/floor pT"), ("crps_ratio_log_mass_frac", "CRPS/floor m")] + \
           [(f"w1_{t}", f"W1 {TMD[t]}") for t in TARGETS]
    res, rows_md = {}, []
    better_at_25 = []
    for lab in COUPLINGS[1:]:
        sw = sweeps(lab)
        for n in STEPS:
            cells = []
            for key, name in keys:
                diffs = {s: sw[s][n][key] - ind[s][n][key] for s in sw}
                st = paired(list(diffs.values()))
                res.setdefault(lab, {}).setdefault(n, {})[key] = dict(per_seed=diffs, **st)
                numbers.add(f"MATCHED.{key}.s{n}.{lab.replace(' ', '_')}", st["value"], item="matched_steps",
                            sd=st["sd"], t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"],
                            n_seeds=len(diffs), per_seed=diffs, solver_steps=n, unit=f"{name}: coupling − independent",
                            sources=[src(d / "solver_steps.json", f"steps[n_steps={n}].{key}", s)
                                     for s, d in handle_runs(("coupling", lab)).items()])
                tcrit = T_CRIT.get(len(diffs) - 1)
                resolved = st["t"] is not None and abs(st["t"]) > tcrit
                if n >= 25 and resolved and st["value"] < 0 and len(diffs) == 3:
                    better_at_25.append(f"{lab} {name} at {n} steps (t = {st['t']:+.1f})")
                cells.append(f"{st['value'] * (1e3 if key.startswith('crps') else 1e3):+.3f}"
                             + ("" if st["t"] is None else f" ({st['t']:+.1f}{'*' if resolved else ''})"))
            rows_md.append([cv.DISPLAY.get(lab, (lab,))[0] + (" †" if len(sw) < 3 else ""), n] + cells)
    write_json(OUT / "solver" / "matched_steps.json", dict(
        note="coupling - independent at the same midpoint step count, same seed (paired noise within a run)",
        results={lab: {str(n): v for n, v in r.items()} for lab, r in res.items()},
        multi_seed_better_than_independent_at_25_or_more=better_at_25))
    numbers.add("MATCHED.claim.no_multiseed_coupling_better_at_ge25", len(better_at_25) == 0, item="matched_steps",
                sources=[src(OUT / "solver" / "matched_steps.json", "multi_seed_better_than_independent_at_25_or_more")],
                note="; ".join(better_at_25) or "none resolved (|t| > 4.30) with the coupling better")
    notes = ["Δ = coupling − independent at the same number of midpoint steps and seed (×10³; CRPS/floor and W1 in "
             "target units); (t) over 3 seeds, * |t| > 4.30; † one seed (a single difference, no t). Negative = the "
             "coupling is better."]
    write_table("SOLVER_matched_steps", "Couplings vs independent at matched step counts",
                ["coupling", "steps"] + [f"Δ {nm} ×10³ (t)" for _, nm in keys],
                ["Coupling", "steps"] + [f"$\\Delta$ {nm}" for _, nm in keys], rows_md, rows_md, notes)
