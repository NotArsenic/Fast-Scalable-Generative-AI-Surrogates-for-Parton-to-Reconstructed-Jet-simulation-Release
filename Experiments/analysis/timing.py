"""
Measured sampling times and the D5 solver budget.

timing: the per-sample generation times of Experiments/time_sampling.py
(Results/timing/timing.json: CFM MLP at 5-100 midpoint steps and MDN MLP over GPU
batches and CPU 4096; every backbone at GPU batch 4096) as TIME.* numbers; the
training overhead of each coupling from the per-epoch training times train.py
printed (census runs.json: train_time_from_log_s / epochs_in_log), as a ratio to
independent coupling at the same seed; and D5, the solver budget per coupling:
its converged step count under the convergence rule of solver.py (Results/analysis/solver/
convergence.json) priced with the measured CFM MLP times (every coupling samples
with the same MLP, so the cost per step is the same).
"""

from __future__ import annotations

import numpy as np

from .common import OUT, Numbers, load_json, paired, src
from .tables import COUPLINGS, fnum, write_table

TIMING = OUT.parent / "timing" / "timing.json"
RUNS = OUT / "census" / "runs.json"
CONVERGENCE = OUT / "solver" / "convergence.json"
BATCH = 4096


def _tex(s: str) -> str:
    return s.replace("µ", r"$\mu$").replace("×", r"$\times$").replace("%", r"\%").replace("−", "$-$")


def _numbers_times(numbers: Numbers, t: dict) -> None:
    mdn = {(r["device"], r["batch"]): r["us_per_sample"] for r in t["mdn"]["rows"]}
    for r in t["fm"]["rows"]:
        tag = f"{r['device']}.b{r['batch']}"
        numbers.add(f"TIME.cfm_mlp.{tag}.s{r['n_steps']}", r["us_per_sample"], item="timing", unit="µs/sample",
                    solver_steps=r["n_steps"], nfe=2 * r["n_steps"], ratio_to_mdn_mlp=r["us_per_sample"] / mdn[(r["device"], r["batch"])],
                    sources=[src(TIMING, f"fm.rows[device={r['device']},batch={r['batch']},n_steps={r['n_steps']}].us_per_sample")],
                    note=f"seed-{t['seed']} checkpoint; median of timed calls; other GPU processes at start: "
                         f"{t['other_gpu_processes_at_start']}")
    for (dev, b), us in mdn.items():
        numbers.add(f"TIME.mdn_mlp.{dev}.b{b}", us, item="timing", unit="µs/sample",
                    sources=[src(TIMING, f"mdn.rows[device={dev},batch={b}].us_per_sample")])
    for bb in t.get("backbones", []):
        fam = {"fm": "cfm", "mdn": "mdn"}[bb["family"]]
        for r in bb["rows"]:
            steps = r.get("n_steps")
            numbers.add(f"TIME.{fam}.{bb['label'].replace(' ', '_')}.{r['device']}.b{r['batch']}" + (f".s{steps}" if steps else ""),
                        r["us_per_sample"], item="timing", unit="µs/sample", solver_steps=steps,
                        nfe=None if steps is None else 2 * steps,
                        sources=[src(TIMING, f"backbones[config_hash={bb['config_hash']}].rows[n_steps={steps}].us_per_sample")])


def _training_overhead(numbers: Numbers) -> list:
    runs = load_json(RUNS)["runs"]

    def per_epoch(label):
        out = {}
        for r in runs:
            if "coupling" in r["studies"] and r["labels"][r["studies"].index("coupling")] == label \
                    and r.get("epochs_in_log") and r.get("train_time_from_log_s"):
                out[r["seed"]] = r["train_time_from_log_s"] / r["epochs_in_log"]
        return out

    ind = per_epoch("independent")
    rows = []
    for lab in COUPLINGS:
        pe = per_epoch(lab)
        if not pe:
            continue
        seeds = sorted(set(pe) & set(ind))
        ratio = {s: pe[s] / ind[s] for s in seeds}
        st = paired([pe[s] - ind[s] for s in seeds])
        numbers.add(f"TIME.train_epoch_s.{lab.replace(' ', '_')}", float(np.mean(list(pe.values()))),
                    sd=float(np.std(list(pe.values()), ddof=1)) if len(pe) > 1 else None, n_seeds=len(pe),
                    per_seed=pe, item="timing", unit="s per epoch (training only)",
                    ratio_to_independent=float(np.mean(list(ratio.values()))), ratio_per_seed=ratio,
                    sources=[src(RUNS, f"runs[config,seed].train_time_from_log_s / epochs_in_log")],
                    note="per-epoch times printed by train.py (logs/run_all.log), one run at a time on the GPU; the "
                         "OT couplings solve their assignments on the CPU (thread pool)")
        rows.append([lab, len(pe), f"{np.mean(list(pe.values())):.1f}", f"{np.mean(list(ratio.values())):.2f}",
                     "—" if st["t"] is None else f"{st['value']:+.1f} (t {st['t']:+.1f})"])
    return rows


def item_timing(numbers: Numbers) -> None:
    import compare_variants as cv

    numbers.clear_item("timing")
    rows_ot = _training_overhead(numbers)
    disp = lambda lab: cv.DISPLAY.get(lab, (lab, lab))  # noqa: E731
    if rows_ot:
        write_table("TIME_training_overhead", "Training time per epoch by coupling (CFM MLP)",
                    ["coupling", "seeds", "s/epoch", "× independent", "Δ s/epoch vs independent (t)"],
                    ["Coupling", "seeds", "s/epoch", r"$\times$ indep.", r"$\Delta$ s/epoch ($t$)"],
                    [[disp(r[0])[0]] + r[1:] for r in rows_ot], [[_tex(disp(r[0])[1])] + r[1:] for r in rows_ot],
                    ["Training-only time per epoch (525 optimiser steps at batch 16,384): the per-epoch times train.py "
                     "printed, summed over logged epochs and divided by their number (census runs.json). Runs ran one at "
                     "a time; × independent is the mean of the same-seed ratios."])
    if not TIMING.exists():
        print("[timing] no Results/timing/timing.json yet (python Experiments/time_sampling.py on an idle GPU); "
              "training overhead only")
        return
    t = load_json(TIMING)
    _numbers_times(numbers, t)
    gpu = {r["n_steps"]: r["us_per_sample"] for r in t["fm"]["rows"] if r["device"] == "cuda" and r["batch"] == BATCH}
    cpu = {r["n_steps"]: r["us_per_sample"] for r in t["fm"]["rows"] if r["device"] == "cpu" and r["batch"] == BATCH}
    mdn = {(r["device"], r["batch"]): r["us_per_sample"] for r in t["mdn"]["rows"]}
    if not CONVERGENCE.exists():
        print("[timing] D5 skipped: no solver convergence (item solver_convergence)")
        return
    conv = load_json(CONVERGENCE)["couplings"]
    rows_md, rows_tex = [], []
    for lab in COUPLINGS:
        if lab not in conv:
            continue
        s = conv[lab]["primary"]
        g, c = gpu.get(s), cpu.get(s)
        numbers.add(f"D5.us_per_sample_gpu.{lab.replace(' ', '_')}", g, item="timing", unit="µs/sample",
                    solver_steps=s, nfe=2 * s, ratio_to_mdn_mlp=None if g is None else g / mdn[("cuda", BATCH)],
                    saving_vs_100_steps=None if g is None else 1 - g / gpu[100],
                    sources=[src(CONVERGENCE, f"couplings.{lab}.primary"),
                             src(TIMING, f"fm.rows[device=cuda,batch={BATCH},n_steps={s}].us_per_sample")])
        mark = " †" if len(conv[lab]["seeds"]) < 3 else ""
        cells = [s, 2 * s, fnum(g, 2), fnum(c, 1), "—" if g is None else f"{g / mdn[('cuda', BATCH)]:.0f}",
                 "—" if g is None else f"{(1 - g / gpu[100]) * 100:.0f}"]
        rows_md.append([disp(lab)[0] + mark] + cells)
        rows_tex.append([_tex(disp(lab)[1]) + (r"$^\dagger$" if mark else "")] + cells)
    notes = [f"Converged steps: the rule of solver.py (primary tol_c = 1e-4, k = 1; Results/analysis/solver/convergence.json). "
             f"Cost: the CFM MLP's measured time per sample at that step count, seed-1 checkpoint, batch {BATCH} "
             f"(GPU {t['fm']['gpu']}; CPU {t['fm']['cpu_threads']} threads); every coupling samples with the same MLP. "
             f"NFE = 2 × steps (midpoint). MDN MLP at batch {BATCH}: {mdn[('cuda', BATCH)]:.3g} µs/sample on the GPU, "
             f"{mdn.get(('cpu', BATCH), float('nan')):.3g} on the CPU. Saving = 1 − cost / cost at 100 steps.",
             "† One seed."]
    head = ["coupling", "converged steps", "NFE", f"GPU µs/sample", f"CPU µs/sample", "× MDN MLP (GPU)", "saving vs 100 steps [%]"]
    write_table("D5_solver_budget", "D5. Solver budget: converged steps priced with measured times", head,
                [_tex(h) for h in head[:1]] + [_tex(h) for h in head[1:]], rows_md, rows_tex, notes)
