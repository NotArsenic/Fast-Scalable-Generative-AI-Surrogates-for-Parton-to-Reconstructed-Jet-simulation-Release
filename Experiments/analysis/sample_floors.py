"""
Tighter floors and literature-style two-sample distances, from the saved samples (no model is run).

same_partons: on the first 50,000 test jets (the CRPS ensemble "multi", 50 samples per jet), per run and seed:
  model     every per-jet statistic of physics_samples._compare, model sample k against the truth, mean over k = 0..4
  null      the same with model sample k + 5 in place of the truth (mean over k = 0..4). Given the partons, a perfect
            model's sample is distributed as the truth and independent of sample k, so this is the exact null of the
            comparison on the same partons: the model's own sampling noise at this size
  truth floor  the truth of the first 50,000 validation jets in place of the model (other events, so other partons:
            the floor physics_samples uses, at this size; it overstates the noise where the partons matter)
  plus the sliced Wasserstein distance (SWD; mean over 256 fixed random unit directions of the 1-D W1, features
  standardised by the truth's mean and SD, as arXiv:2610.00569 and OTUS) of the 4 targets (swd_y) and of the
  joint (log p_T^parton, |eta|, nTrueInt, targets) (swd_joint).
  Test rows are shuffled per jet, so both jets of an event are rarely among the first 50,000: the dijet and
  event-topology statistics are left out here.
dijet_ks: two-sample KS distance of m_jj(jets) and of m_jj(jets) / m_jj(partons) over the test events with exactly
  two matched jets (P10's selection; one sample per test jet), the units of Turbo-Sim, OTUS and PIPPIN, with the
  truth-vs-truth floor of physics_samples (test + validation truth pooled, split by event into halves, 5 per seed).
"""

from __future__ import annotations

import numpy as np

from .common import OUT, Numbers, arrays, paired, src, write_json
from .physics_samples import N_SPLITS, _compare, _context_df, _mjj, stats
from .samples import all_sample_runs, samples_of

N_SUB = 50_000
K_DRAWS = 5
N_DIR = 256
P_SP = OUT / "physics" / "same_partons.json"
P_KS = OUT / "physics" / "dijet_ks.json"
SKIP = ("dijet_", "topology_")  # need both jets of an event (see the docstring)
# paired comparisons: (variant, reference)
COMPARE = ([("backbone_mdn:MLP", "coupling:independent")]
           + [(f"coupling:{v}", "coupling:independent") for v in
              ("minibatch OT", "pT-binned OT", "flavour-binned OT", "flavour × pT-binned OT", "conditional OT β=5")]
           + [(f"reference:{v}", "coupling:independent") for v in ("marginal", "lookup")])


def _sub_context(df, y, n: int) -> dict:
    return _context_df(df[:n], np.asarray(y[:n], dtype=np.float64))


def _joint(c: dict, y: np.ndarray) -> np.ndarray:
    return np.column_stack([np.log(c["parton_pt"]), np.abs(c["parton_eta"]), c["pileup_nTrueInt"], y])


def _swd(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> float:
    """Mean 1-D W1 over N_DIR fixed unit directions; a and b of equal size, standardised by ref."""
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    u = np.random.default_rng(2610).normal(size=(N_DIR, a.shape[1]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pa, pb = np.sort(((a - mu) / sd) @ u.T, axis=0), np.sort(((b - mu) / sd) @ u.T, axis=0)
    return float(np.abs(pa - pb).mean())


def _cmp(ya, ca, yb, cb, ref_joint) -> dict:
    """physics_samples._compare of sample a against reference b (per-jet statistics only), plus both SWDs."""
    sa, _ = stats(ya, ca)
    sb, _ = stats(yb, cb)
    sa["dijet"]["w1_rel"] = sa["dijet"]["ratio_parton_w1"] = None
    v = {k: x for k, x in _compare(sa, sb).items() if not k.startswith(SKIP)}
    v["swd_y"] = _swd(ya, yb, yb)
    v["swd_joint"] = _swd(_joint(ca, ya), _joint(cb, yb), ref_joint)
    return v


def _mean(rows: list) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def item_same_partons(numbers: Numbers) -> None:
    res, truth_floor, ctx_seed = {}, {}, None
    for key, fam, seed, d in all_sample_runs():
        if ctx_seed != seed:
            a = arrays(seed)
            c = _sub_context(a["df"]["test"], a["y"]["test"], N_SUB)
            cv = _sub_context(a["df"]["val"], a["y"]["val"], N_SUB)
            yt, ref_joint, ctx_seed = c["y_true"], _joint(c, c["y_true"]), seed
            truth_floor[seed] = _cmp(cv["y_true"], cv, yt, c, ref_joint)
            del a
        M = samples_of(d)["multi"].astype(np.float64)
        model = _mean([_cmp(M[:, k], c, yt, c, ref_joint) for k in range(K_DRAWS)])
        null = _mean([_cmp(M[:, k], c, M[:, k + K_DRAWS], c, ref_joint) for k in range(K_DRAWS)])
        res.setdefault(key, {})[seed] = dict(model=model, null=null)
        print(f"[same_partons] {key} seed {seed}: swd_y {model['swd_y']:.4f} (null {null['swd_y']:.4f}, "
              f"truth floor {truth_floor[seed]['swd_y']:.4f})", flush=True)
    write_json(P_SP, dict(definition=__doc__.split("dijet_ks:")[0].strip(), n_jets=N_SUB, k_draws=K_DRAWS, n_directions=N_DIR,
                          truth_floor={str(s): v for s, v in truth_floor.items()},
                          runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()}))
    numbers.clear_item("same_partons")
    for key, per in res.items():
        tag = key.replace(" ", "_")
        for q in per[next(iter(per))]["model"]:
            for part, pre in (("model", "SP"), ("null", "SPN")):
                vals = {s: per[s][part][q] for s in per}
                st = paired(list(vals.values()))
                numbers.add(f"{pre}.{q}.{tag}", st["value"], item="same_partons", sd=st["sd"], n_seeds=len(vals),
                            per_seed=vals, sources=[src(P_SP, f"runs.{key}.<seed>.{part}.{q}")], n_events=N_SUB,
                            note=("model vs truth" if part == "model" else "same-parton null: model vs its own second sample")
                                 + f" on the first {N_SUB:,} test jets, mean of {K_DRAWS} draws")
    for q in truth_floor[next(iter(truth_floor))]:
        vals = {s: truth_floor[s][q] for s in truth_floor}
        st = paired(list(vals.values()))
        numbers.add(f"SPT.{q}", st["value"], item="same_partons", sd=st["sd"], n_seeds=len(vals), per_seed=vals,
                    sources=[src(P_SP, f"truth_floor.<seed>.{q}")], n_events=N_SUB,
                    note=f"truth vs truth at {N_SUB:,} jets: first validation jets vs first test jets (other partons)")
    for var, ref in COMPARE:
        if var in res and ref in res:
            for q in ("swd_y", "swd_joint"):
                seeds = sorted(set(res[var]) & set(res[ref]))
                per = {s: res[var][s]["model"][q] - res[ref][s]["model"][q] for s in seeds}
                st = paired(list(per.values()))
                numbers.add(f"SPX.{q}.{var.replace(' ', '_')}_vs_{ref.replace(' ', '_')}", st["value"], item="same_partons",
                            sd=st["sd"], n_seeds=st["n"], t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"],
                            per_seed=per, sources=[src(P_SP, f"runs.{var}.<seed>.model.{q}"), src(P_SP, f"runs.{ref}.<seed>.model.{q}")],
                            note="paired (same seed) variant - reference; + = variant farther from the truth")


# ---------------------------------------------------------------------------


def _ratio(c, y):
    from common.features import reconstruct_jet

    j = reconstruct_jet(c["parton_pt"], c["parton_eta"], c["parton_phi"], np.asarray(y, dtype=np.float64))
    m = _mjj(j, c["dijA"], c["dijB"])
    return m, m / np.maximum(c["mjj_parton"], 1e-9)


def _ks(a, b) -> float:
    from scipy.stats import ks_2samp

    return float(ks_2samp(a, b).statistic)


def item_dijet_ks(numbers: Numbers) -> None:
    import polars as pl

    res, floors, ctx_seed = {}, {}, None
    for key, fam, seed, d in all_sample_runs():
        if ctx_seed != seed:
            a = arrays(seed)
            c, ctx_seed = _context_df(a["df"]["test"], a["y"]["test"]), seed
            mt, rt = _ratio(c, c["y_true"])
            df = pl.concat([a["df"]["test"], a["df"]["val"]], how="vertical")
            y = np.concatenate([a["y"]["test"], a["y"]["val"]])
            ev = np.unique(np.stack([np.asarray(df[k], dtype=np.int64) for k in ("run", "luminosityBlock", "event")], axis=1),
                           axis=0, return_inverse=True)[1].ravel()
            fl = []
            for k in range(N_SPLITS):  # the splits of physics_samples._floors
                in_a = np.random.default_rng(1000 * seed + k).permutation(ev.max() + 1) < (ev.max() + 1) // 2
                ia, ib = np.flatnonzero(in_a[ev]), np.flatnonzero(~in_a[ev])
                (ma, ra), (mb, rb) = (_ratio(cx, cx["y_true"]) for cx in (_context_df(df[ia], y[ia]), _context_df(df[ib], y[ib])))
                fl.append(dict(mjj=_ks(ma, mb), mjj_ratio=_ks(ra, rb)))
            floors[seed] = fl
            print(f"[dijet_ks] seed {seed}: {len(mt):,} dijet events; floor KS m_jj "
                  f"{np.mean([f['mjj'] for f in fl]):.4f}, ratio {np.mean([f['mjj_ratio'] for f in fl]):.4f}", flush=True)
            del a, df, y
        m, r = _ratio(c, samples_of(d)["single"])
        res.setdefault(key, {})[seed] = dict(mjj=_ks(m, mt), mjj_ratio=_ks(r, rt))
    write_json(P_KS, dict(definition=__doc__.split("dijet_ks:")[1].strip(), floors={str(s): v for s, v in floors.items()},
                          runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()}))
    numbers.clear_item("dijet_ks")
    for key, per in res.items():
        for q in ("mjj", "mjj_ratio"):
            vals = {s: per[s][q] for s in per}
            st = paired(list(vals.values()))
            numbers.add(f"KS.{q}.{key.replace(' ', '_')}", st["value"], item="dijet_ks", sd=st["sd"], n_seeds=len(vals),
                        per_seed=vals, sources=[src(P_KS, f"runs.{key}.<seed>.{q}")],
                        note="two-sample KS distance to the test truth, events with exactly two matched jets")
    for q in ("mjj", "mjj_ratio"):
        allv = [f[q] for s in floors for f in floors[s]]
        numbers.add(f"KSNF.{q}", float(np.mean(allv)), item="dijet_ks", sd=float(np.std(allv, ddof=1)), n_seeds=len(floors),
                    sources=[src(P_KS, f"floors.<seed>[k].{q}")],
                    note=f"truth vs truth (halves of test + validation, by event); mean and SD over {len(allv)} splits")
    for var, ref in COMPARE:
        if var in res and ref in res:
            for q in ("mjj", "mjj_ratio"):
                seeds = sorted(set(res[var]) & set(res[ref]))
                per = {s: res[var][s][q] - res[ref][s][q] for s in seeds}
                st = paired(list(per.values()))
                numbers.add(f"KSX.{q}.{var.replace(' ', '_')}_vs_{ref.replace(' ', '_')}", st["value"], item="dijet_ks",
                            sd=st["sd"], n_seeds=st["n"], t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"],
                            per_seed=per, sources=[src(P_KS, f"runs.{var}.<seed>.{q}"), src(P_KS, f"runs.{ref}.<seed>.{q}")],
                            note="paired (same seed) variant - reference; + = variant farther from the truth")
