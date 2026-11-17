"""
Jet-physics observables of every model, from its saved evaluation samples and the
test truth (CPU; no model is run). One sample per test jet (<run_dir>/eval_samples.npz
"single", drawn as in evaluate_model); the truth and the parton kinematics come from
the lean loader (the same split and order as the evaluation).

Per run and seed, written to Results/analysis/physics/physics_samples.json:
  kin       histograms of the reconstructed jet p_T, eta, phi, E, m (common.features.reconstruct_jet)
  jes       per flavour group and p_T^parton bin (settings.PT_EDGES): median, 16th and 84th percentile of
            the response y0 and of y3 = ln(m/p_T)
  massfrac  per flavour group and p_T^parton bin: mean m/p_T = exp(y3)
  casimir   per p_T^parton bin (50-170 GeV): g/uds ratio of <(m/p_T)^2>, all jets and nTrueInt < median
  phi       per jet-phi bin (36): mean y0 minus the global mean, its SEM, count
  dijet     events with exactly two matched jets in the test split: m_jj histogram, W1 to the truth m_jj,
            quantiles of model m_jj / true m_jj per event, and the parton-level m_jj quantiles
  pileup    per nTrueInt bin: median y0, mean exp(y3)
  support   share of samples with sqrt(y1^2 + y2^2) > 0.2 (outside the matching disk) before the clamp
  joint     2-D histograms of (y0, y3) and (y1, y2); corr(y0, y3) per flavour group
  surface   median y0 per p_T^parton x |eta| cell for g and uds
  targets   per flavour group histograms of the four targets
  fiducial  y0 histograms of g and uds jets with 90-110 GeV p_T^parton, |eta| < 2.4
  dijet     also: histogram of the per-event ratio m_jj(jets) / m_jj(partons), and its W1 to the truth ratio
            (the parton kinematics are in the conditioner, so this ratio is the dijet test without them); the
            correlation of each target between the two jets of an event (pair_corr); per p_T^parton bin, the (16-84%)/2
            width of y0 and y2 for jets in exactly-two-matched-jet events over that of the other jets
            (topology_width_ratio; the conditioner does not know the event topology). Truth also gets a decorrelated
            control: jet B's truth targets swapped with another dijet jet B's from the same p_T^parton x |eta| x
            flavour cell (the within-event correlation removed, the per-jet distribution kept), and its ratio W1.

floors: the truth-vs-truth floor of every summary statistic, as the noise floors (floors.py): per seed the test
and validation truth are pooled and split by event into two random halves, 5 times; each half has about as many
jets as the test set; the first half is treated as the model and the second as truth, through the same
statistics. Per split the per-bin differences behind the bias statistics are kept for the figures.

Summary numbers (seed mean +- SD; per_seed) go to numbers.json as PHYS.*; the floors as PHYSNF.* (mean and SD
over the 15 splits, not a seed SD).
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, SEEDS, Numbers, arrays, load_json, paired, src, write_json
from .samples import GROUPS, all_sample_runs, samples_of

ITEM = "physics_samples"
P = OUT / "physics" / "physics_samples.json"
GROUP_SETS = {"all": None, "uds": GROUPS["uds"], "g": GROUPS["g"], "c": GROUPS["c"], "b": GROUPS["b"]}
CASIMIR_EDGES = [50, 60, 70, 80, 95, 110, 130, 170]
PU_EDGES = [0, 15, 19, 23, 28, 100]
SURF_PT = [50, 70, 100, 150, 250, 400, 1000]
SURF_ETA = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
H = {  # fixed histogram edges, the same for every run and seed
    "jet_pt": np.geomspace(30, 1500, 61), "jet_eta": np.linspace(-2.6, 2.6, 53), "jet_phi": np.linspace(-np.pi, np.pi, 37),
    "jet_energy": np.geomspace(30, 6000, 61), "jet_mass": np.geomspace(1, 400, 61),
    "mjj": np.geomspace(100, 4000, 71),
    "y0": np.linspace(-1.0, 0.35, 70), "y1": np.linspace(-0.2, 0.2, 61), "y2": np.linspace(-0.2, 0.2, 61),
    "y3": np.linspace(-3.6, -1.2, 61),
    "y0_fid": np.linspace(-0.8, 0.35, 59), "mjj_ratio": np.linspace(0.4, 1.4, 101),
}
N_SPLITS = 5
KIN = ("jet_pt", "jet_eta", "jet_phi", "jet_energy", "jet_mass")


def _context(seed: int) -> dict:
    """Everything that depends on the seed's test split only."""
    a = arrays(seed)
    return _context_df(a["df"]["test"], a["y"]["test"])


def _context_df(df, y_true) -> dict:
    """The binning context of one set of jets (a frame and its truth targets)."""
    from common.settings import PT_EDGES

    from common.features import reconstruct_jet

    c = {k: np.asarray(df[k], dtype=np.float64) for k in ("parton_pt", "parton_eta", "parton_phi", "pileup_nTrueInt")}
    pdg = np.abs(np.asarray(df["parton_pdgId"], dtype=np.int64))
    c["groups"] = {g: (np.ones(len(pdg), bool) if ids is None else np.isin(pdg, ids)) for g, ids in GROUP_SETS.items()}
    c["ptbin"] = np.digitize(c["parton_pt"], PT_EDGES) - 1
    c["pt_edges"] = [float(x) for x in PT_EDGES]
    c["cas_bin"] = np.digitize(c["parton_pt"], CASIMIR_EDGES) - 1
    c["low_pu"] = c["pileup_nTrueInt"] < np.median(c["pileup_nTrueInt"])
    c["pu_bin"] = np.digitize(c["pileup_nTrueInt"], PU_EDGES) - 1
    c["surf_pt"] = np.digitize(c["parton_pt"], SURF_PT) - 1
    c["surf_eta"] = np.digitize(np.abs(c["parton_eta"]), SURF_ETA) - 1
    c["fid"] = (c["parton_pt"] >= 90) & (c["parton_pt"] <= 110) & (np.abs(c["parton_eta"]) < 2.4)
    # dijet: events with exactly two matched jets, as the per-run dijet plot (CFM/MDN main.py)
    key = np.stack([np.asarray(df[k], dtype=np.int64) for k in ("run", "luminosityBlock", "event")], axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    two = (counts == 2)[inv]
    o = order[two[order]]
    c["dijA"], c["dijB"] = o[0::2], o[1::2]
    c["in_dijet"] = np.zeros(len(pdg), bool)
    c["in_dijet"][o] = True
    zeros = np.zeros((len(pdg), 4))
    zeros[:, 3] = -10
    pj = reconstruct_jet(c["parton_pt"], c["parton_eta"], c["parton_phi"], zeros)  # massless partons
    c["mjj_parton"] = _mjj(pj, c["dijA"], c["dijB"])
    c["y_true"] = np.asarray(y_true)
    return c


def _mjj(j, ia, ib):
    e = j["jet_energy"][ia] + j["jet_energy"][ib]
    px, py, pz = (j[f"jet_p{k}"][ia] + j[f"jet_p{k}"][ib] for k in "xyz")
    return np.sqrt(np.clip(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 0, None))


def _q(x, qs=(16, 50, 84)):
    return [float(v) for v in np.percentile(x, qs)] if len(x) >= 20 else [None] * len(qs)


def stats(y: np.ndarray, c: dict, mjj_true=None) -> dict:
    from scipy.stats import wasserstein_distance

    from common.features import reconstruct_jet

    y = np.asarray(y, dtype=np.float64)
    j = reconstruct_jet(c["parton_pt"], c["parton_eta"], c["parton_phi"], y)
    out = {"kin": {k: np.histogram(j[k], bins=H[k])[0].tolist() for k in ("jet_pt", "jet_eta", "jet_phi", "jet_energy", "jet_mass")}}
    nb = len(c["pt_edges"]) - 1
    out["jes"], out["massfrac"] = {}, {}
    for g, m in c["groups"].items():
        rows = []
        mf = []
        for b in range(nb):
            s = m & (c["ptbin"] == b)
            rows.append(dict(n=int(s.sum()), y0=_q(y[s, 0]), y3=_q(y[s, 3])))
            mf.append(float(np.exp(y[s, 3]).mean()) if s.sum() >= 20 else None)
        out["jes"][g], out["massfrac"][g] = rows, mf
    m2 = np.exp(2 * y[:, 3])
    cas = {}
    for name, sel in (("all", np.ones(len(y), bool)), ("low_pu", c["low_pu"])):
        r = []
        for b in range(len(CASIMIR_EDGES) - 1):
            sb = sel & (c["cas_bin"] == b)
            g, u = sb & c["groups"]["g"], sb & c["groups"]["uds"]
            r.append(float(m2[g].mean() / m2[u].mean()) if g.sum() > 20 and u.sum() > 20 else None)
        cas[name] = r
    out["casimir"] = cas
    phib = np.clip(np.digitize(j["jet_phi"], H["jet_phi"]) - 1, 0, 35)
    gm = float(y[:, 0].mean())
    cnt = np.bincount(phib, minlength=36)
    s1 = np.bincount(phib, weights=y[:, 0], minlength=36)
    s2 = np.bincount(phib, weights=y[:, 0] ** 2, minlength=36)
    mean = s1 / np.maximum(cnt, 1)
    var = s2 / np.maximum(cnt, 1) - mean ** 2
    out["phi"] = dict(mean_minus_global=(mean - gm).tolist(), sem=np.sqrt(np.clip(var, 0, None) / np.maximum(cnt, 1)).tolist(),
                      count=cnt.tolist())
    mjj = _mjj(j, c["dijA"], c["dijB"])
    ratio = mjj / np.maximum(c["mjj_parton"], 1e-9)
    d = dict(n_events=int(len(mjj)), hist=np.histogram(mjj, bins=H["mjj"])[0].tolist(),
             ratio_parton_hist=np.histogram(ratio, bins=H["mjj_ratio"])[0].tolist())
    if mjj_true is not None:
        d["w1"] = float(wasserstein_distance(mjj, mjj_true))
        d["w1_rel"] = d["w1"] / float(np.median(mjj_true))
        d["ratio_to_truth_q"] = _q(mjj / np.maximum(mjj_true, 1e-9), (5, 16, 50, 84, 95))
        d["ratio_parton_w1"] = float(wasserstein_distance(ratio, mjj_true / np.maximum(c["mjj_parton"], 1e-9)))
    d["ratio_to_parton_q"] = _q(ratio, (5, 16, 50, 84, 95))
    d["pair_corr"] = [float(np.corrcoef(y[c["dijA"], k], y[c["dijB"], k])[0, 1]) for k in range(4)]
    # event topology: (16-84%)/2 width of jets in exactly-two-matched-jet events over that of the other jets, per p_T^parton bin
    tw = {}
    for k in (0, 2):
        r = []
        for b in range(nb):
            s_ = c["ptbin"] == b
            a_, o_ = y[s_ & c["in_dijet"], k], y[s_ & ~c["in_dijet"], k]
            if len(a_) >= 200 and len(o_) >= 200:
                r.append(float(np.subtract(*np.percentile(a_, [84, 16])) / np.subtract(*np.percentile(o_, [84, 16]))))
        tw[f"y{k}"] = r
    d["topology_width_ratio"] = tw
    out["dijet"] = d
    out["y0_median"] = float(np.median(y[:, 0]))
    pu = []
    for b in range(len(PU_EDGES) - 1):
        s = c["pu_bin"] == b
        pu.append(dict(n=int(s.sum()), y0_median=float(np.median(y[s, 0])), massfrac_mean=float(np.exp(y[s, 3]).mean())))
    out["pileup"] = pu
    out["support"] = dict(outside_disk=float((np.sqrt(y[:, 1] ** 2 + y[:, 2] ** 2) > 0.2).mean()))
    out["joint"] = dict(
        y0_y3=np.histogram2d(y[:, 0], y[:, 3], bins=[H["y0"], H["y3"]])[0].tolist(),
        y1_y2=np.histogram2d(y[:, 1], y[:, 2], bins=[H["y1"], H["y2"]])[0].tolist(),
        corr_y0_y3={g: float(np.corrcoef(y[m, 0], y[m, 3])[0, 1]) for g, m in c["groups"].items()})
    surf = {}
    for g in ("g", "uds"):
        grid = []
        for bp in range(len(SURF_PT) - 1):
            row = []
            for be in range(len(SURF_ETA) - 1):
                s = c["groups"][g] & (c["surf_pt"] == bp) & (c["surf_eta"] == be)
                row.append(float(np.median(y[s, 0])) if s.sum() >= 50 else None)
            grid.append(row)
        surf[g] = grid
    out["surface"] = surf
    out["targets"] = {g: {f"y{k}": np.histogram(y[m, k], bins=H[f"y{k}"])[0].tolist() for k in range(4)}
                      for g, m in c["groups"].items() if g != "all"}
    out["fiducial"] = {g: np.histogram(y[c["fid"] & c["groups"][g], 0], bins=H["y0_fid"])[0].tolist() for g in ("g", "uds")}
    return out, mjj


def _floors(a: dict, seed: int) -> dict:
    """Truth vs truth: test + validation truth pooled, split by event into halves (as floors.py)."""
    import polars as pl
    from scipy.stats import wasserstein_distance

    df = pl.concat([a["df"]["test"], a["df"]["val"]], how="vertical")
    y = np.concatenate([a["y"]["test"], a["y"]["val"]])
    key = np.stack([np.asarray(df[k], dtype=np.int64) for k in ("run", "luminosityBlock", "event")], axis=1)
    _, ev_idx = np.unique(key, axis=0, return_inverse=True)
    ev_idx = ev_idx.ravel()
    n_ev = ev_idx.max() + 1
    splits = []
    for k in range(N_SPLITS):
        rng = np.random.default_rng(1000 * seed + k)
        in_a = rng.permutation(n_ev) < n_ev // 2
        ia, ib = np.flatnonzero(in_a[ev_idx]), np.flatnonzero(~in_a[ev_idx])
        ca, cb = _context_df(df[ia], y[ia]), _context_df(df[ib], y[ib])
        sa, mjj_a = stats(ca["y_true"], ca)
        sb, mjj_b = stats(cb["y_true"], cb)
        ra, rb = mjj_a / np.maximum(ca["mjj_parton"], 1e-9), mjj_b / np.maximum(cb["mjj_parton"], 1e-9)
        sa["dijet"]["w1"] = float(wasserstein_distance(mjj_a, mjj_b))
        sa["dijet"]["w1_rel"] = sa["dijet"]["w1"] / float(np.median(mjj_b))
        sa["dijet"]["ratio_parton_w1"] = float(wasserstein_distance(ra, rb))
        splits.append(dict(n_a=int(len(ia)), n_b=int(len(ib)), stats=_compare(sa, sb), bins=_bin_diffs(sa, sb)))
        print(f"[physics] seed {seed} floor split {k}: {len(ia):,} vs {len(ib):,} jets", flush=True)
    return dict(splits=splits)


def _decorrelated(c: dict, mjj_true: np.ndarray, seed: int) -> dict:
    """Truth with the within-event correlation removed: jet B's targets permuted within p_T^parton x |eta| x flavour cells."""
    from scipy.stats import wasserstein_distance

    from common.features import reconstruct_jet

    rng = np.random.default_rng(7000 + seed)
    y = np.array(c["y_true"], dtype=np.float64)
    B = c["dijB"]
    flav = np.select([c["groups"][g] for g in ("uds", "c", "b", "g")], [0, 1, 2, 3], default=4)
    cell = (c["surf_pt"][B] * 10 + c["surf_eta"][B]) * 10 + flav[B]
    yB = y[B].copy()
    for v in np.unique(cell):
        idx = np.flatnonzero(cell == v)
        yB[idx] = yB[rng.permutation(idx)]
    y[B] = yB
    j = reconstruct_jet(c["parton_pt"], c["parton_eta"], c["parton_phi"], y)
    mjj = _mjj(j, c["dijA"], B)
    ratio, ratio_t = mjj / np.maximum(c["mjj_parton"], 1e-9), mjj_true / np.maximum(c["mjj_parton"], 1e-9)
    return dict(ratio_parton_w1=float(wasserstein_distance(ratio, ratio_t)), ratio_to_parton_q=_q(ratio, (5, 16, 50, 84, 95)),
                pair_corr=[float(np.corrcoef(y[c["dijA"], k], y[B, k])[0, 1]) for k in range(4)],
                ratio_parton_hist=np.histogram(ratio, bins=H["mjj_ratio"])[0].tolist())


def _bin_diffs(r: dict, t: dict) -> dict:
    """Per-bin differences behind the bias statistics (for the floor bands in the figures)."""
    jes = {g: {var: [None if m[var][1] is None or q[var][1] is None else m[var][1] - q[var][1] for m, q in zip(r["jes"][g], t["jes"][g])]
               for var in ("y0", "y3")} for g in ("all", "g", "uds", "c", "b")}
    pu = [m["y0_median"] - q["y0_median"] for m, q in zip(r["pileup"], t["pileup"])]
    phi = (np.array(r["phi"]["mean_minus_global"]) - np.array(t["phi"]["mean_minus_global"])).tolist()
    return dict(jes=jes, pileup_y0=pu, phi=phi)


def item_physics_samples(numbers: Numbers) -> None:
    runs = all_sample_runs()
    res, truth, floors, ctx_seed = {}, {}, {}, None
    for key, fam, seed, d in runs:
        if ctx_seed != seed:
            a = arrays(seed)
            c, ctx_seed = _context_df(a["df"]["test"], a["y"]["test"]), seed
            truth[seed], mjj_true = stats(c["y_true"], c)
            truth[seed]["dijet"]["ratio_to_parton_q"] = _q(mjj_true / np.maximum(c["mjj_parton"], 1e-9), (5, 16, 50, 84, 95))
            truth[seed]["dijet"]["decorrelated"] = _decorrelated(c, mjj_true, seed)
            print(f"[physics] seed {seed}: {len(c['y_true']):,} test jets, {len(c['dijA']):,} dijet events", flush=True)
            floors[seed] = _floors(a, seed)
            del a
        S = samples_of(d)
        res.setdefault(key, {})[seed], _ = stats(S["single"], c, mjj_true)
        print(f"[physics]   {key} seed {seed}", flush=True)
    write_json(P, dict(definition=__doc__.split("\n\n", 1)[1].strip(), edges={k: [float(x) for x in v] for k, v in H.items()},
                       pt_edges=c["pt_edges"], casimir_edges=CASIMIR_EDGES, pileup_edges=PU_EDGES, surface_pt=SURF_PT,
                       surface_eta=SURF_ETA, truth={str(s): v for s, v in truth.items()},
                       runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()},
                       floors={str(s): v for s, v in floors.items()}))
    _numbers(numbers, truth, res, floors)


def _bias(model_rows, truth_rows, var):
    """Mean and max |median(model) - median(truth)| over p_T^parton bins."""
    d = [abs(m[var][1] - t[var][1]) for m, t in zip(model_rows, truth_rows) if m[var][1] is not None and t[var][1] is not None]
    return float(np.mean(d)), float(np.max(d))


def _compare(r: dict, t: dict) -> dict:
    """Every summary statistic of a sample r against truth t (r may itself be a half of the truth)."""
    v = {}
    v["jes_bias_mean"], v["jes_bias_max"] = _bias(r["jes"]["all"], t["jes"]["all"], "y0")
    v["mass_bias_mean"], v["mass_bias_max"] = _bias(r["jes"]["all"], t["jes"]["all"], "y3")
    for g in ("g", "uds"):
        v[f"jes_bias_mean_{g}"], _ = _bias(r["jes"][g], t["jes"][g], "y0")
    widths = [(m["y0"][2] - m["y0"][0]) / (q["y0"][2] - q["y0"][0]) for m, q in zip(r["jes"]["all"], t["jes"]["all"])
              if m["y0"][0] is not None and q["y0"][0] is not None]
    v["jer_ratio_mean"] = float(np.mean(widths))
    cm = [a / b for a, b in zip(r["casimir"]["all"], t["casimir"]["all"]) if a and b]
    v["casimir_ratio_model_over_truth"] = float(np.mean(cm))
    pm, ps = np.array(r["phi"]["mean_minus_global"]), np.array(r["phi"]["sem"])
    tm, ts = np.array(t["phi"]["mean_minus_global"]), np.array(t["phi"]["sem"])
    v["phi_chi2_ndf"] = float(np.mean((pm - tm) ** 2 / (ps ** 2 + ts ** 2)))
    v["phi_corr"] = float(np.corrcoef(pm, tm)[0, 1])
    v["dijet_w1_rel"] = r["dijet"]["w1_rel"]
    v["dijet_ratio_parton_w1"] = r["dijet"]["ratio_parton_w1"]
    if "ratio_to_truth_q" in r["dijet"]:  # per-event pairing exists for model samples only
        v["dijet_ratio_median"] = r["dijet"]["ratio_to_truth_q"][2]
        v["dijet_ratio_width"] = (r["dijet"]["ratio_to_truth_q"][3] - r["dijet"]["ratio_to_truth_q"][1]) / 2
    v["support_outside_disk"] = r["support"]["outside_disk"]
    v["corr_y0_y3_g"] = r["joint"]["corr_y0_y3"]["g"]
    v["corr_y0_y3_uds"] = r["joint"]["corr_y0_y3"]["uds"]
    pt = np.array([x["y0_median"] for x in r["pileup"]]) - np.array([x["y0_median"] for x in t["pileup"]])
    v["pileup_bias_max"] = float(np.max(np.abs(pt)))
    rise = [x["pileup"][-1]["massfrac_mean"] - x["pileup"][0]["massfrac_mean"] for x in (r, t)]
    v["pileup_rise_ratio"] = float(rise[0] / rise[1])
    for g in ("g", "uds"):
        d = [abs(a - b) for ra, rt in zip(r["surface"][g], t["surface"][g]) for a, b in zip(ra, rt) if a is not None and b is not None]
        v[f"surface_absdiff_median_{g}"], v[f"surface_absdiff_max_{g}"] = float(np.median(d)), float(np.max(d))
    q = r["dijet"]["ratio_to_parton_q"]
    v["dijet_ratio_parton_half_width"] = (q[3] - q[1]) / 2
    for k in range(4):
        v[f"dijet_pair_corr_y{k}"] = r["dijet"]["pair_corr"][k]
    for k in (0, 2):
        v[f"topology_width_ratio_y{k}"] = float(np.mean(r["dijet"]["topology_width_ratio"][f"y{k}"]))
    for k in KIN:
        R, T = np.asarray(r["kin"][k], float), np.asarray(t["kin"][k], float)
        ok = T >= 100  # bins with at least 100 truth jets in this seed
        v[f"kin_maxdev_{k}"] = float(np.max(np.abs((R[ok] / R.sum()) / (T[ok] / T.sum()) - 1)))
    return v


def _numbers(numbers: Numbers, truth: dict, res: dict, floors: dict) -> None:
    numbers.clear_item(ITEM)
    for key, per in res.items():
        tag = key.replace(" ", "_")
        vals = {s: _compare(r, truth[s]) for s, r in per.items()}
        for q in next(iter(vals.values())):
            per_seed = {s: vals[s][q] for s in vals}
            st = paired(list(per_seed.values()))
            numbers.add(f"PHYS.{q}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=len(per_seed), per_seed=per_seed,
                        sources=[src(P, f"runs.{key}.<seed>; truth.<seed>")], unit="",
                        note="from the saved evaluation samples (one per test jet) and the test truth; see physics_samples.json")
    for q in floors[next(iter(floors))]["splits"][0]["stats"]:
        allv = [sp["stats"][q] for s in floors for sp in floors[s]["splits"]]
        numbers.add(f"PHYSNF.{q}", float(np.mean(allv)), item=ITEM, sd=float(np.std(allv, ddof=1)), n_seeds=len(floors),
                    per_seed={s: float(np.mean([sp["stats"][q] for sp in floors[s]["splits"]])) for s in floors},
                    sources=[src(P, f"floors.<seed>.splits[k].stats.{q}")],
                    n_events=int(np.mean([floors[s]["splits"][0]["n_a"] for s in floors])),
                    note=f"truth vs truth (test + validation truth pooled, split by event into halves); mean and SD over "
                         f"{N_SPLITS} splits x {len(floors)} seeds (sd is over the 15 splits, not a seed SD)")
    rise = lambda t: t["pileup"][-1]["massfrac_mean"] - t["pileup"][0]["massfrac_mean"]  # noqa: E731
    span = lambda t, g: float(np.nanmax(np.array(t["surface"][g], float)) - np.nanmin(np.array(t["surface"][g], float)))  # noqa: E731
    for q, f in (("dijet_ratio_to_parton_median", lambda t: t["dijet"]["ratio_to_parton_q"][2]),
                 ("support_outside_disk", lambda t: t["support"]["outside_disk"]),
                 ("casimir_ratio_mean", lambda t: float(np.mean([x for x in t["casimir"]["all"] if x]))),
                 ("corr_y0_y3_g", lambda t: t["joint"]["corr_y0_y3"]["g"]), ("corr_y0_y3_uds", lambda t: t["joint"]["corr_y0_y3"]["uds"]),
                 ("phi_chi2_flat", lambda t: float(np.sum((np.array(t["phi"]["mean_minus_global"]) / np.array(t["phi"]["sem"])) ** 2)
                                                   / (len(t["phi"]["sem"]) - 1))),
                 ("pileup_massfrac_rise", rise), ("response_median", lambda t: float(np.exp(t["y0_median"]))),
                 ("surface_span_g", lambda t: span(t, "g")), ("surface_span_uds", lambda t: span(t, "uds")),
                 ("dijet_ratio_half_width", lambda t: (t["dijet"]["ratio_to_parton_q"][3] - t["dijet"]["ratio_to_parton_q"][1]) / 2),
                 ("dijet_decorrelated_ratio_parton_w1", lambda t: t["dijet"]["decorrelated"]["ratio_parton_w1"]),
                 ("dijet_decorrelated_ratio_half_width", lambda t: (t["dijet"]["decorrelated"]["ratio_to_parton_q"][3]
                                                                    - t["dijet"]["decorrelated"]["ratio_to_parton_q"][1]) / 2),
                 *[(f"dijet_pair_corr_y{k}", (lambda k: lambda t: t["dijet"]["pair_corr"][k])(k)) for k in range(4)],
                 *[(f"topology_width_ratio_y{k}", (lambda k: lambda t: float(np.mean(t["dijet"]["topology_width_ratio"][f"y{k}"])))(k))
                   for k in (0, 2)],
                 *[(f"dijet_decorrelated_pair_corr_y{k}", (lambda k: lambda t: t["dijet"]["decorrelated"]["pair_corr"][k])(k))
                   for k in range(4)]):
        per_seed = {s: f(truth[s]) for s in truth}
        st = paired(list(per_seed.values()))
        numbers.add(f"PHYS.truth.{q}", st["value"], item=ITEM, sd=st["sd"], n_seeds=len(per_seed), per_seed=per_seed,
                    sources=[src(P, f"truth.<seed>.{q}")],
                    note="test truth" + ("; chi2 of the phi profile against flat over 36 bins, ndf 35" if q == "phi_chi2_flat" else ""))
    for s in truth:
        numbers.add(f"PHYS.truth.n_dijet_events.seed{s}", truth[s]["dijet"]["n_events"], item=ITEM,
                    sources=[src(P, f"truth.{s}.dijet.n_events")], note="test events with exactly two matched jets")
