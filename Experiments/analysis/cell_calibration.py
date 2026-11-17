"""
Calibration within conditioning cells, from the saved CRPS ensembles (<run_dir>/eval_samples.npz "multi": 50
samples for each of the first 50,000 test jets; no model is run).

Global PIT KS, coverage and HDR do not separate the partially collapsed couplings from independent pairing (D2):
a forecast that ignores part of the conditioning can still be calibrated on average over the conditioning. Here
the same diagnostics are computed within cells of the conditioning, one cell set per axis, keeping cells with at
least MIN_CELL jets:
  pt_flavour  p_T^parton (settings.PT_EDGES, 14 bins) x flavour (uds, c, b, g)
  eta         |eta^parton| (physics_samples.SURF_ETA, 5 bins)
  pileup      nTrueInt (physics_samples.PU_EDGES, 5 bins)
and with all jets as one cell (global). The detector phi structure is too small to test at 50,000 jets.

Per run, seed, cell set and target:
  pit_ks     mean over cells of sqrt(n_cell) x KS(PIT, uniform); PIT = randomised rank of the truth among the
             samples 1..49 (common.metrics.compute_pit_sampled's estimator)
  cov<L>_z2  mean over cells of z^2, z = (coverage - ideal) / sqrt(ideal (1 - ideal) / n_cell), for the central
             L = 50, 80, 90% interval from the same 49 samples' empirical quantiles (common.metrics.compute_coverage's
             estimator); ideal = the finite-M ideal at M = 49
The global set is the size-normalised version of D2's global PIT KS and coverage.
Floor: sample 0 replaces the truth, ranked among the same samples 1..49. It is exchangeable with them, so it is
calibrated in every cell by construction; its statistics are the noise level at the same cell sizes (about 0.87
for sqrt(n) KS and 1 for z^2). The cell sizes depend on the seed's test split only, so the floor is pooled over runs.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, Numbers, arrays, paired, src, write_json
from .physics_samples import PU_EDGES, SURF_ETA
from .samples import GROUPS, TARGETS, all_sample_runs, samples_of

ITEM = "cell_calibration"
P = OUT / "calibration" / "cell_calibration.json"
MIN_CELL = 100
LEVELS = (0.5, 0.8, 0.9)
FLAVOURS = ("uds", "c", "b", "g")
STATS = ("pit_ks",) + tuple(f"cov{int(L * 100)}_z2" for L in LEVELS)
SETS = ("pt_flavour", "eta", "pileup", "global")
# paired comparisons: (variant key, reference key)
COMPARE = ([(f"coupling:{v}", "coupling:independent") for v in
            ("minibatch OT", "pT-binned OT", "flavour-binned OT", "flavour × pT-binned OT", "conditional OT β=5")]
           + [("backbone_mdn:MLP", "coupling:independent")]
           + [(f"backbone_cfm:{v}", "coupling:independent") for v in
              ("SwiGLU + LN", "AdaLN-Zero", "AdaLN-Zero + SwiGLU", "AdaLN-Zero + SwiGLU + bypass", "squeeze-expand")]
           + [(f"backbone_mdn:{v}", "backbone_mdn:MLP") for v in ("SwiGLU", "squeeze-expand")]
           + [(f"reference:{v}", "coupling:independent") for v in ("marginal", "lookup")])


def _bin(x, edges) -> np.ndarray:
    b = np.digitize(x, edges) - 1
    return np.where((b >= 0) & (b < len(edges) - 1), b, -1)


def _cells(df, n: int) -> dict:
    """Cell id per cell set for the first n test jets; -1 outside every cell."""
    from common.settings import PT_EDGES

    col = lambda k: np.asarray(df[k][:n], dtype=np.float64)  # noqa: E731
    pdg = np.abs(np.asarray(df["parton_pdgId"][:n], dtype=np.int64))
    fl = np.select([np.isin(pdg, GROUPS[f]) for f in FLAVOURS], range(len(FLAVOURS)), default=-1)
    pt = _bin(col("parton_pt"), PT_EDGES)
    pu, eta = _bin(col("pileup_nTrueInt"), PU_EDGES), _bin(np.abs(col("parton_eta")), SURF_ETA)
    return dict(pt_flavour=np.where((fl >= 0) & (pt >= 0), pt * len(FLAVOURS) + fl, -1),
                eta=eta, pileup=pu,
                **{"global": np.zeros(n, dtype=np.int64)})


def _ideal(m: int) -> dict:
    from common.metrics import _finite_M_coverage_reference

    return _finite_M_coverage_reference(m, list(LEVELS), n_sim=400_000)


def _diagnostics(truth: np.ndarray, ens: np.ndarray, cells: dict, ideal: dict, rng) -> dict:
    """Per cell set: per-cell sqrt(n) KS of the PIT and coverage z per level, per target, and their cell means."""
    from scipy.stats import kstest

    n, m, d = ens.shape
    pit = ((ens < truth[:, None, :]).sum(axis=1) + rng.random((n, d))) / (m + 1)
    cov = {}
    for L in LEVELS:
        a = (1 - L) / 2
        lo, hi = np.quantile(ens, [a, 1 - a], axis=1)
        cov[L] = (truth >= lo) & (truth <= hi)
    out = {}
    for name, cid in cells.items():
        ids = [c for c in np.unique(cid[cid >= 0]) if (cid == c).sum() >= MIN_CELL]
        o = dict(cells=[int(c) for c in ids], n=[int((cid == c).sum()) for c in ids])
        for k, t in enumerate(TARGETS):
            per = {"pit_ks": [], **{f"cov{int(L * 100)}_z": [] for L in LEVELS}}
            for c in ids:
                s = cid == c
                per["pit_ks"].append(float(np.sqrt(s.sum()) * kstest(pit[s, k], "uniform").statistic))
                for L in LEVELS:
                    per[f"cov{int(L * 100)}_z"].append(
                        float((cov[L][s, k].mean() - ideal[L]) / np.sqrt(ideal[L] * (1 - ideal[L]) / s.sum())))
            o[t] = dict(per_cell=per, pit_ks=float(np.mean(per["pit_ks"])),
                        **{f"cov{int(L * 100)}_z2": float(np.mean(np.square(per[f"cov{int(L * 100)}_z"]))) for L in LEVELS})
        out[name] = o
    return out


def item_cell_calibration(numbers: Numbers) -> None:
    res, cells_seed, ideal = {}, {}, None
    for key, fam, seed, d in all_sample_runs():
        S = samples_of(d)["multi"].astype(np.float64)
        n = S.shape[0]
        if seed not in cells_seed:
            a = arrays(seed)
            cells_seed[seed] = (_cells(a["df"]["test"], n), np.asarray(a["y"]["test"][:n], dtype=np.float64))
        cells, y = cells_seed[seed]
        ideal = ideal or _ideal(S.shape[1] - 1)
        ens = S[:, 1:, :]
        res.setdefault(key, {})[seed] = dict(
            truth=_diagnostics(y, ens, cells, ideal, np.random.default_rng(100 + seed)),
            floor=_diagnostics(S[:, 0, :], ens, cells, ideal, np.random.default_rng(200 + seed)))
        r = res[key][seed]["truth"]
        print(f"[cell_calibration] {key} seed {seed}: sqrt(n) KS "
              + "; ".join(f"{cs} " + " ".join(f"{r[cs][t]['pit_ks']:.2f}" for t in TARGETS) for cs in SETS), flush=True)
    write_json(P, dict(definition=__doc__.strip(), min_cell=MIN_CELL, levels=list(LEVELS), flavours=list(FLAVOURS),
                       cell_id=dict(pt_flavour="p_T^parton bin x 4 + flavour index", eta="|eta| bin", pileup="nTrueInt bin"),
                       ideal_m49={str(k): v for k, v in ideal.items()},
                       runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()}))
    _numbers(numbers, res)


def _numbers(numbers: Numbers, res: dict) -> None:
    numbers.clear_item(ITEM)
    for key, per in res.items():
        tag = key.replace(" ", "_")
        for cs in SETS:
            for t in TARGETS:
                for q in STATS:
                    vals = {s: per[s]["truth"][cs][t][q] for s in per}
                    st = paired(list(vals.values()))
                    numbers.add(f"LCAL.{cs}.{q}.{t}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=len(vals),
                                per_seed=vals, sources=[src(P, f"runs.{key}.<seed>.truth.{cs}.{t}.{q}")], n_events=50_000, m=49,
                                note=f"calibration within {cs} cells (cell_calibration.json); sqrt(n) KS of the PIT or "
                                     f"coverage z^2, cell mean")
    for cs in SETS:
        for t in TARGETS:
            for q in STATS:
                allv = [per[s]["floor"][cs][t][q] for per in res.values() for s in per]
                numbers.add(f"LCALNF.{cs}.{q}.{t}", float(np.mean(allv)), item=ITEM, sd=float(np.std(allv, ddof=1)),
                            sources=[src(P, f"runs.<run>.<seed>.floor.{cs}.{t}.{q}")], n_events=50_000, m=49,
                            note=f"floor: one model sample as the truth (calibrated by construction); mean and SD over "
                                 f"{len(allv)} run-seeds (sd is not a seed SD)")
    for var, ref in COMPARE:
        if var not in res or ref not in res:
            continue
        seeds = sorted(set(res[var]) & set(res[ref]))
        tag = f"{var.replace(' ', '_')}_vs_{ref.replace(' ', '_')}"
        for cs in SETS:
            for t in TARGETS:
                for q in STATS:
                    per = {s: res[var][s]["truth"][cs][t][q] - res[ref][s]["truth"][cs][t][q] for s in seeds}
                    st = paired(list(per.values()))
                    numbers.add(f"LCALX.{cs}.{q}.{t}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], t=st["t"],
                                p=st["p"], ci95_halfwidth=st["ci95_halfwidth"], per_seed=per,
                                sources=[src(P, f"runs.{var}.<seed>.truth.{cs}.{t}.{q}"),
                                         src(P, f"runs.{ref}.<seed>.truth.{cs}.{t}.{q}")],
                                note="paired (same seed) variant - reference; + = variant less calibrated")
