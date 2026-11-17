"""
Analyses of the saved evaluation samples (<run_dir>/eval_samples.npz, re-drawn
exactly as evaluate_model draws them; Experiments/analysis/gpu.py) and of the
reference samplers' samples (Experiments/analysis/baselines.py).

lean_check:   the lean loader reproduces metrics.json from the saved samples
              (same test rows in the same order as prepare_datasets).
crps_estimator: fair vs plain CRPS/floor for every run and both reference samplers.
closure (D3): flavour closure incl. c - uds, truth and every variant.
residual_mass: where flavour x p_T^parton OT loses mass skill.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, SEEDS, Numbers, arrays, catalogue, load_json, metrics, paired, rel, src, write_json

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")
GROUPS = {"uds": (1, 2, 3), "c": (4,), "b": (5,), "g": (21,)}


def samples_of(run_dir):
    from common import eval_samples

    return eval_samples.load(run_dir / "eval_samples")


def all_sample_runs():
    """[(label key, family, seed, run_dir)] for every model run and both reference samplers that
    has a sample file, ordered by seed so arrays(seed) (cache of one) loads each split once."""
    from .baselines import SAMPLERS, run_dir as bdir
    from .gpu import unique_runs

    out = [(f"{v['study']}:{v['label']}", v["family"], s, d) for v, s, d in unique_runs()]
    out += [(f"reference:{n}", "reference", s, bdir(n, s)) for n in SAMPLERS for s in SEEDS]
    out = [(k, f, s, d) for k, f, s, d in out if (d / "eval_samples.npz").exists()]
    return sorted(out, key=lambda r: r[2])


# ---------------------------------------------------------------------------


def item_lean_check(numbers: Numbers) -> None:
    from common.metrics import compute_crps, compute_wasserstein, crps_unconditional_floor

    rows = []
    for key, fam, seed, d in all_sample_runs():
        if fam == "reference":
            continue
        a = arrays(seed)
        y = a["y"]["test"]
        S = samples_of(d)
        n = S["multi"].shape[0]
        fl = crps_unconditional_floor(y[:n])
        c = compute_crps(y[:n], S["multi"])
        mine = {f"crps_ratio_{t}": c[f"crps_{t}"] / fl[f"crps_floor_{t}"] for t in TARGETS}
        mine.update(compute_wasserstein(y, S["single"]))
        m = metrics(d)
        rows.append(dict(run=rel(d), seed=seed, max_abs_diff=max(abs(mine[k] - m[k]) for k in mine)))
        print(f"[lean_check] {rel(d)}: max |diff| {rows[-1]['max_abs_diff']:.3g}", flush=True)
    write_json(OUT / "checks" / "lean_check.json", dict(rows=rows))
    numbers.clear_item("lean_check")
    numbers.add("CHECK.lean_loader.max_abs_diff", max(r["max_abs_diff"] for r in rows), item="lean_check",
                sources=[src(OUT / "checks" / "lean_check.json", "rows[].max_abs_diff")],
                note=f"CRPS/floor and W1 recomputed from the saved samples with the lean loader's test targets, "
                     f"against metrics.json, over {len(rows)} runs")


# ---------------------------------------------------------------------------
# CRPS estimator
# ---------------------------------------------------------------------------


def _crps_fair_plain(y, multi):
    """(fair, plain) mean CRPS per target; plain = fair + spread_fair / m."""
    from common.metrics import crps_per_event

    m = multi.shape[1]
    fair = crps_per_event(y, multi).mean(axis=0)
    s = np.sort(multi, axis=1)
    r = np.arange(1, m + 1)
    spread = (np.einsum("nmd,m->nd", s, 2 * r - m - 1) / (m * (m - 1))).mean(axis=0)  # 0.5 E|X-X'| (fair)
    return fair, fair + spread / m


def item_crps_estimator(numbers: Numbers) -> None:
    from common.metrics import crps_unconditional_floor

    numbers.clear_item("crps_estimator")
    res = {}
    for key, fam, seed, d in all_sample_runs():
        y = arrays(seed)["y"]["test"]
        S = samples_of(d)
        n = S["multi"].shape[0]
        fl = crps_unconditional_floor(y[:n])
        floor = np.array([fl[f"crps_floor_{t}"] for t in TARGETS])
        fair, plain = _crps_fair_plain(y[:n], S["multi"])
        res.setdefault(key, {})[seed] = dict(fair=(fair / floor).tolist(), plain=(plain / floor).tolist())
    write_json(OUT / "crps" / "fair_vs_plain.json", dict(
        note="CRPS/floor per target with the fair (unbiased, m(m-1)) and the plain (m^2) ensemble estimator, "
             "from the saved samples; floor = exact Gini of the same 50,000 test targets",
        targets=list(TARGETS), runs=res))
    for key in res:
        if not (key.startswith("reference:") or key in ("coupling:independent",)):
            continue
        name = key.split(":")[1].replace(" ", "_")
        for i, t in enumerate(TARGETS):
            for est in ("fair", "plain"):
                vals = {s: res[key][s][est][i] for s in res[key]}
                numbers.add(f"CRPS.{name}.{est}.{t}", float(np.mean(list(vals.values()))),
                            sd=float(np.std(list(vals.values()), ddof=1)) if len(vals) > 1 else None,
                            n_seeds=len(vals), per_seed=vals, item="crps_estimator", unit="CRPS/floor",
                            sources=[src(OUT / "crps" / "fair_vs_plain.json", f"runs.{key}.<seed>.{est}[{i}]")],
                            n_events=50_000, m=50)


# ---------------------------------------------------------------------------
# D3 flavour closure, including c - uds
# ---------------------------------------------------------------------------


def closure_stats(y, pdg, ppt, peta, pt_hat) -> dict:
    """Mean log pT response per flavour group minus uds, and <m/pT> ratios to uds, on the
    fiducial sample of common.metrics.physics_closure_checks."""
    mask = (ppt >= 90) & (ppt <= 110) & (np.abs(peta) < 2.4) & (pt_hat >= 80) & (pt_hat <= 170)
    yf, af = y[mask], np.abs(pdg[mask])
    sel = {g: np.isin(af, ids) for g, ids in GROUPS.items()}
    r = {g: float(yf[s, 0].mean()) for g, s in sel.items()}
    mf = {g: float(np.exp(yf[s, 3]).mean()) for g, s in sel.items()}
    out = {f"logpt_resp_{g}_minus_uds": r[g] - r["uds"] for g in ("g", "b", "c")}
    out.update({f"mass_frac_ratio_{g}_uds": mf[g] / mf["uds"] for g in ("g", "b", "c")})
    out.update({f"n_{g}": int(s.sum()) for g, s in sel.items()})
    return out


def item_closure(numbers: Numbers) -> None:
    res, truth, checks = {}, {}, []
    for key, fam, seed, d in all_sample_runs():
        a = arrays(seed)
        df = a["df"]["test"]
        cols = [np.asarray(df[c], dtype=np.float64) for c in ("parton_pt", "parton_eta", "pt_hat")]
        pdg = np.asarray(df["parton_pdgId"], dtype=np.int64)
        if seed not in truth:
            truth[seed] = closure_stats(a["y"]["test"], pdg, cols[0], cols[1], cols[2])
        S = samples_of(d)
        mod = closure_stats(S["single"], pdg, cols[0], cols[1], cols[2])
        res.setdefault(key, {})[seed] = mod
        m = load_json(d / "metrics.json")
        for k_mine, k_m in (("logpt_resp_g_minus_uds", "closure_model_logpt_resp_g_minus_uds"),
                            ("logpt_resp_b_minus_uds", "closure_model_logpt_resp_b_minus_uds"),
                            ("mass_frac_ratio_g_uds", "closure_model_mass_frac_ratio_g_uds")):
            if m.get(k_m) is not None:
                checks.append(abs(mod[k_mine] - m[k_m]))
    write_json(OUT / "closure" / "closure.json", dict(
        definition=("fiducial: 90 <= pT_parton <= 110 GeV, |eta_parton| < 2.4, 80 <= pt_hat <= 170 GeV "
                    "(common.metrics.physics_closure_checks); means over jets; model = the single sample per jet "
                    "drawn as in evaluate_model (seed + 1000); groups uds (1,2,3), c (4), b (5), g (21)"),
        truth={str(s): v for s, v in truth.items()},
        runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()},
        reproduces_metrics_max_abs_diff=max(checks) if checks else None))
    numbers.clear_item("closure")
    P = OUT / "closure" / "closure.json"
    numbers.add("CHECK.closure.reproduces_metrics", max(checks), item="closure",
                sources=[src(P, "reproduces_metrics_max_abs_diff")],
                note="g-uds, b-uds and g/uds recomputed from the saved samples vs metrics.json closure_model_*")
    for q in ("logpt_resp_g_minus_uds", "logpt_resp_b_minus_uds", "logpt_resp_c_minus_uds",
              "mass_frac_ratio_g_uds", "mass_frac_ratio_b_uds", "mass_frac_ratio_c_uds"):
        vals = {s: truth[s][q] for s in truth}
        numbers.add(f"D3.truth.{q}", float(np.mean(list(vals.values()))), sd=float(np.std(list(vals.values()), ddof=1)),
                    n_seeds=len(vals), per_seed=vals, item="closure", sources=[src(P, f"truth.<seed>.{q}")],
                    n_events=int(np.mean([truth[s]["n_uds"] + truth[s]["n_g"] + truth[s]["n_b"] + truth[s]["n_c"] for s in truth])))
        for key, r in res.items():
            vals = {s: r[s][q] for s in r}
            diffs = [r[s][q] - truth[s][q] for s in r]
            st = paired(diffs)
            numbers.add(f"D3.{key.replace(' ', '_')}.{q}", float(np.mean(list(vals.values()))),
                        sd=float(np.std(list(vals.values()), ddof=1)) if len(vals) > 1 else None,
                        n_seeds=len(vals), per_seed=vals, item="closure",
                        sources=[src(P, f"runs.{key}.<seed>.{q}")],
                        minus_truth=st["value"], minus_truth_t=st["t"], minus_truth_ci95=st["ci95_halfwidth"])


# ---------------------------------------------------------------------------
# 3.12 where flavour x p_T^parton OT loses mass skill
# ---------------------------------------------------------------------------

BINS = {
    "nTrueInt": [0, 15, 19, 23, 28, 100],
    "abs_eta": [0.0, 0.5, 1.0, 1.5, 2.0, 2.7],
    "pt_parton": [50, 70, 100, 150, 250, 400, 1000],
}


def item_residual_mass(numbers: Numbers) -> None:
    from common.metrics import crps_floor_within, crps_per_event

    ind = [(s, d) for k, f, s, d in all_sample_runs() if k == "coupling:independent"]
    fpt = [(s, d) for k, f, s, d in all_sample_runs() if k == "coupling:flavour × pT-binned OT"]
    out = {}
    for (s, di), (s2, df_) in zip(sorted(ind), sorted(fpt)):
        assert s == s2
        a = arrays(s)
        y = a["y"]["test"]
        df = a["df"]["test"]
        n = 50_000
        yi = y[:n]
        c_ind = crps_per_event(yi, samples_of(di)["multi"])[:, 3]
        c_fpt = crps_per_event(yi, samples_of(df_)["multi"])[:, 3]
        gfloor = float(crps_floor_within(yi[:, 3:4])[0])
        var = {"nTrueInt": np.asarray(df["pileup_nTrueInt"], dtype=float)[:n],
               "abs_eta": np.abs(np.asarray(df["parton_eta"], dtype=float))[:n],
               "pt_parton": np.asarray(df["parton_pt"], dtype=float)[:n]}
        excess_total = float((c_fpt - c_ind).sum())
        per = {}
        for name, edges in BINS.items():
            idx = np.clip(np.digitize(var[name], edges) - 1, 0, len(edges) - 2)
            rows = []
            for b in range(len(edges) - 1):
                sel = idx == b
                if sel.sum() < 2:
                    continue
                wfloor = float(crps_floor_within(yi[sel, 3:4])[0])
                ci, cf = float(c_ind[sel].mean()), float(c_fpt[sel].mean())
                rows.append(dict(lo=edges[b], hi=edges[b + 1], n=int(sel.sum()), crps_independent=ci,
                                 crps_flavptot=cf, floor_within=wfloor,
                                 retained_global_floor=(gfloor - cf) / (gfloor - ci),
                                 retained_within_floor=(wfloor - cf) / (wfloor - ci) if wfloor > ci else None,
                                 share_of_excess=float((c_fpt[sel] - c_ind[sel]).sum()) / excess_total))
            per[name] = rows
        out[s] = dict(global_floor=gfloor, retained_global=(gfloor - c_fpt.mean()) / (gfloor - c_ind.mean()),
                      bins=per)
    P = OUT / "residual_mass" / "residual_mass.json"
    write_json(P, dict(
        note=("per-jet mass CRPS (fair, m = 50, first 50,000 test jets) of independent coupling and flavour x "
              "p_T^parton OT from the saved samples; retained = (floor - CRPS_flavptot)/(floor - CRPS_independent) "
              "per bin, with the global floor and with the bin's own floor; share_of_excess = the bin's part of "
              "the total CRPS excess of flavour x p_T^parton OT over independent"),
        bins=BINS, per_seed={str(k): v for k, v in out.items()}))
    numbers.clear_item("residual_mass")
    vals = {s: out[s]["retained_global"] for s in out}
    numbers.add("R12.mass_skill_retained.flavptot", float(np.mean(list(vals.values()))),
                sd=float(np.std(list(vals.values()), ddof=1)), n_seeds=len(vals), per_seed=vals,
                item="residual_mass", sources=[src(P, "per_seed.<s>.retained_global")], n_events=50_000, m=50,
                solver_steps=100, unit="fraction")
    for name in BINS:
        for b, row in enumerate(out[min(out)]["bins"][name]):
            share = {s: out[s]["bins"][name][b]["share_of_excess"] for s in out}
            ret = {s: out[s]["bins"][name][b]["retained_global_floor"] for s in out}
            frac = {s: out[s]["bins"][name][b]["n"] / 50_000 for s in out}
            tag = f"{name}.{row['lo']:g}-{row['hi']:g}"
            numbers.add(f"R12.share_of_excess.{tag}", float(np.mean(list(share.values()))),
                        sd=float(np.std(list(share.values()), ddof=1)), n_seeds=3, per_seed=share,
                        item="residual_mass", sources=[src(P, f"per_seed.<s>.bins.{name}[{b}].share_of_excess")],
                        jet_fraction=float(np.mean(list(frac.values()))))
            numbers.add(f"R12.retained_global_floor.{tag}", float(np.mean(list(ret.values()))),
                        sd=float(np.std(list(ret.values()), ddof=1)), n_seeds=3, per_seed=ret,
                        item="residual_mass", sources=[src(P, f"per_seed.<s>.bins.{name}[{b}].retained_global_floor")])
