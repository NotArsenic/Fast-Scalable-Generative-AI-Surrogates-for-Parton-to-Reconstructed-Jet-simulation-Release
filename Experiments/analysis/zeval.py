"""
Zero-shot transfer to Z -> q qbar: the CFM MLP and the MDN MLP checkpoints (trained on QCD; no training here) sampled on
the Z-decay parton-jet pairs of Data/dataset/PJ_dataset_zqq_ht200to400.parquet (Data/root2par_dataset_gen_zqq.py).

z_samples (GPU): the frame is the Z pairs through the loader's filters (parton p_T window, genjet-mass drop), keeping
  the events with exactly two matched jets (both Z-decay jets), sorted so the two jets of an event are adjacent. Then
  per model and seed a worker (Surrogates/{CFM,MDN}/eval_extrapolation.py, one model family per process) draws
  N_SAMPLES samples per jet with the checkpoint's own train-split standardisation. The frame is the same for every
  seed: no Z event was in any training split.
z_physics: per model, seed and draw (a draw = one sample for every jet; the statistics are averaged over the draws):
  absolute jet kinematics (Z6): histograms of jet p_T, eta, phi, energy and mass (the QCD P1 binning) and the 1-D W1
                   of each to the truth (W1 / truth median for p_T, energy and mass; eta and phi in their own units)
  dijet resonance (Z1): m_jj of the two jets of an event, and m_jj / m_qq (m_qq of the two partons, massless):
    median, mode (centre of the highest 2 GeV bin; 0.01 bin for the ratio), half_width = (16-84%)/2, w1 / w1_rel (W1 of m_jj
    to the truth, and divided by the truth median), median_shift (model - truth median).
  parton resonance (Z7): the parton-pair m_qq is the Z mass and is the model's input, not its output. (a) m_qq and the generator
    Z mass in 0.5 GeV bins with a Breit-Wigner fit (pole mass M, full width Gamma; unbinned, truncated to 60-120 GeV) against the PDG
    values; (b) the median and 16-84% of m_jj in 1 GeV bins of m_qq (bins with 300+ events), truth against both models, and the
    straight-line trend of the median (slope, and the value at m_Z).
  The truth-vs-truth floor is the same statistic between two random halves of the events (N_SPLITS splits).
  The model SD over seeds is the checkpoint-to-checkpoint spread on one fixed Z sample.
"""

from __future__ import annotations

import subprocess
import warnings

import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

from .common import CACHE, LEAN_COLUMNS, OUT, REPO, SEEDS, Numbers, paired, rel, src, variant, write_json
from .extrapolation import MODELS, WORKER
from .figstyle import GREY_LIGHT, GREY_MID, INK, INK2, RED, SPREAD_EDGE, SPREAD_FILL, kin_grid, legend_top, plt, ratio_gap, save
from .focus_figures import BLUE, ORANGE
from .gpu import PY
from .physics_samples import H, KIN, N_SPLITS, _mjj

ITEM_SAMPLES, ITEM = "z_samples", "z_physics"
SOURCE = REPO / "Data" / "dataset" / "PJ_dataset_zqq_ht200to400.parquet"
DIR = CACHE / "z"
FRAME = DIR / "frame.parquet"
P = OUT / "z" / "z_physics.json"
N_SAMPLES = 5
M_Z, GAMMA_Z = 91.1876, 2.4955  # GeV (PDG)
MQQ_EDGES = np.arange(60.0, 120.5, 0.5)  # also the Breit-Wigner fit window
Z_EDGES = MQQ_EDGES - 0.125  # NanoAOD stores GenPart_mass in 0.25 GeV steps; these bins hold two whole storage cells
PROFILE_EDGES = np.arange(76.0, 107.0, 1.0)  # m_qq bins of the m_jj profile
PROFILE_MIN = 300  # events a profile bin needs
MJJ_EDGES = np.arange(0.0, 202.0, 2.0)
RATIO_EDGES = H["mjj_ratio"]
STYLE = {"cfm_MLP": ("CFM MLP", BLUE), "mdn_MLP": ("MDN MLP", ORANGE)}
LIGHT = GREY_LIGHT
Z1_WIDE = True  # Z1 across the text width (True) or stacked in one column
LS = {"cfm_MLP": "-", "mdn_MLP": (0, (4.2, 1.8))}  # line styles: the two models overlap almost everywhere
MK = {"cfm_MLP": "o", "mdn_MLP": "D"}
CMD = "python Experiments/run_analysis.py --item z_physics"
KEY = ["run", "luminosityBlock", "event"]
SUB = "z"


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------


def frame_from_parquet(path):
    """The Z pairs through the loader's filters, only events with exactly two matched jets, sorted by event."""
    import polars as pl

    from common.settings import PT_MAX, PT_MIN

    df = pl.read_parquet(str(path), columns=LEAN_COLUMNS + ["z_mass"])
    df = df.filter((pl.col("parton_pt") >= PT_MIN) & (pl.col("parton_pt") < PT_MAX))
    df = df.filter(~(df["has_genjet_match"].cast(pl.Boolean) & (df["genjet_mass"] <= 0)))
    two = df.group_by(KEY).agg(pl.len().alias("n")).filter(pl.col("n") == 2).select(KEY)
    return df.join(two, on=KEY, how="semi").sort(KEY, maintain_order=True)


def _frame():
    """Write (once, and again if the Z parquet changed) and return the path of the frame."""
    import json

    from common.extrapolation import file_sha256

    sha = file_sha256(SOURCE)
    meta = FRAME.with_suffix(".json")
    if FRAME.exists() and meta.exists() and json.loads(meta.read_text()).get("source_sha256") == sha:
        return FRAME
    df = frame_from_parquet(SOURCE)
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = FRAME.with_name(FRAME.name + ".tmp")
    df.write_parquet(str(tmp))
    tmp.replace(FRAME)
    write_json(meta, dict(source=rel(SOURCE), source_sha256=sha, n_jets=len(df), n_events=len(df) // 2,
                          rows_per_event=2, parton_pt_window=[float(df["parton_pt"].min()), float(df["parton_pt"].max())]))
    print(f"[z_samples] frame: {len(df) // 2:,} dijet events, {len(df):,} jets", flush=True)
    return FRAME


def pairs(df):
    """Row indices (a, b) of the two jets of every event: the frame holds exactly two adjacent rows per event."""
    a = np.arange(0, len(df), 2)
    b = a + 1
    for k in KEY:
        v = np.asarray(df[k])
        if not (v[a] == v[b]).all():
            raise ValueError(f"frame is not two adjacent rows per event ({k} differs within a pair)")
    return a, b


# ---------------------------------------------------------------------------
# GPU sampling
# ---------------------------------------------------------------------------


def _out(tag: str, seed: int):
    return DIR / f"{tag}_seed{seed}"


def item_z_samples(numbers: Numbers) -> None:
    frame = _frame()
    for tag in sorted(MODELS, key=lambda t: t != "mdn_MLP"):  # the MDN is seconds, the CFM minutes
        study, label = MODELS[tag]
        v = variant(study, label)
        for seed in SEEDS:
            cmd = [PY, WORKER[v["family"]], "--checkpoint", rel(v["runs"][seed] / "best_model.pt"), "--frame", rel(frame),
                   "--seed", str(seed), "--out", rel(_out(tag, seed)), "--n_samples", str(N_SAMPLES)]
            print(f"[z_samples] {tag} seed {seed}: $ {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=REPO, check=True)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def truth_targets(df) -> np.ndarray:
    from common.features import eng_targets

    return eng_targets(df, source_prefix="parton", target_prefix="jet")[0].astype(np.float64)


def _jets(df, y):
    from common.features import reconstruct_jet

    return reconstruct_jet(df["parton_pt"].to_numpy(), df["parton_eta"].to_numpy(), df["parton_phi"].to_numpy(), y)


def mjj_of(df, y) -> np.ndarray:
    """m_jj of the two jets of each event for the targets y (rows of the frame)."""
    a, b = pairs(df)
    return _mjj(_jets(df, y), a, b)


def parton_mjj(df) -> np.ndarray:
    """m_qq of the two partons of each event, massless (the same convention as the QCD dijet test)."""
    zeros = np.zeros((len(df), 4))
    zeros[:, 3] = -10
    a, b = pairs(df)
    return _mjj(_jets(df, zeros), a, b)


def stored_mjj(df) -> np.ndarray:
    """m_jj of the two jets as stored in the parquet (pT, eta, phi, mass of the matched reco jets)."""
    pt, eta, phi, m = (df[k].to_numpy().astype(np.float64) for k in ("jet_pt", "jet_eta", "jet_phi", "jet_mass"))
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e = np.sqrt(px**2 + py**2 + pz**2 + m**2)
    a, b = pairs(df)
    return np.sqrt(np.clip((e[a] + e[b]) ** 2 - (px[a] + px[b]) ** 2 - (py[a] + py[b]) ** 2 - (pz[a] + pz[b]) ** 2, 0, None))


def _w1(x, y) -> float:
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(x, y))


def dijet_summary(m, truth=None, edges=MJJ_EDGES) -> dict:
    """Peak position and width of a dijet-mass-like distribution, and (given the truth) its distance to it."""
    m = np.asarray(m, dtype=np.float64)
    h, e = np.histogram(m, bins=edges)
    q16, q50, q84 = np.percentile(m, [16, 50, 84])
    out = dict(median=float(q50), mode=float(0.5 * (e[h.argmax()] + e[h.argmax() + 1])), half_width=float((q84 - q16) / 2))
    if truth is not None:
        t = np.asarray(truth, dtype=np.float64)
        out["w1"] = _w1(m, t)
        out["w1_rel"] = out["w1"] / float(np.median(t))
        out["median_shift"] = float(q50 - np.median(t))
    return out


def bw_fit(x, lo: float = MQQ_EDGES[0], hi: float = MQQ_EDGES[-1]) -> dict:
    """Breit-Wigner (Cauchy) pole mass M and full width gamma, unbinned maximum likelihood truncated to (lo, hi)."""
    from scipy.optimize import minimize
    from scipy.stats import cauchy

    x = np.asarray(x, dtype=np.float64)
    x = x[(x > lo) & (x < hi)]

    def nll(p):
        m, g = p
        return 1e30 if g <= 0 else -(cauchy.logpdf(x, m, g) - np.log(cauchy.cdf(hi, m, g) - cauchy.cdf(lo, m, g))).sum()

    m, g = minimize(nll, [float(np.median(x)), 1.3], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8)).x
    return dict(M=float(m), gamma=float(2 * g), n=int(len(x)))


def bw_pdf(x, M: float, gamma: float, lo: float = MQQ_EDGES[0], hi: float = MQQ_EDGES[-1]):
    """The Breit-Wigner density, normalised on (lo, hi) like the fit."""
    from scipy.stats import cauchy

    return cauchy.pdf(x, M, gamma / 2) / (cauchy.cdf(hi, M, gamma / 2) - cauchy.cdf(lo, M, gamma / 2))


def mjj_profile(mqq, mjj, edges=PROFILE_EDGES, min_n: int = PROFILE_MIN) -> dict:
    """Median and 16/84% of m_jj in bins of m_qq (NaN where a bin holds fewer than min_n events)."""
    idx = np.digitize(mqq, edges) - 1
    out = {k: np.full(len(edges) - 1, np.nan) for k in ("median", "q16", "q84")}
    for i in range(len(edges) - 1):
        v = mjj[idx == i]
        if len(v) >= min_n:
            out["q16"][i], out["median"][i], out["q84"][i] = np.percentile(v, [16, 50, 84])
    return out


def mjj_trend(p: dict, edges=PROFILE_EDGES) -> dict:
    """Straight line through the median m_jj against m_qq: its slope and its value at the Z pole mass."""
    c = 0.5 * (np.asarray(edges)[:-1] + np.asarray(edges)[1:])
    ok = np.isfinite(p["median"])
    slope, icpt = np.polyfit(c[ok], np.asarray(p["median"])[ok], 1)
    return dict(slope=float(slope), at_mz=float(slope * M_Z + icpt))


def _none(a) -> list:
    return [float(v) if np.isfinite(v) else None for v in a]


def _kin_w1(j: dict, jt: dict, k: str) -> float:
    w = _w1(j[k], jt[k])
    return w / float(np.median(jt[k])) if k in ("jet_pt", "jet_energy", "jet_mass") else w


def _run_stats(df, y, jt, mjj_t, ratio_t, mqq) -> dict:
    """Statistics of one draw (targets y of every frame row) against the truth jets jt."""
    a, b = pairs(df)
    j = _jets(df, y)
    mjj = _mjj(j, a, b)
    ratio = mjj / np.maximum(mqq, 1e-9)
    prof = mjj_profile(mqq, mjj)
    return dict(
        kin_hist={k: np.histogram(j[k], bins=H[k])[0] for k in KIN},
        kin_w1={k: _kin_w1(j, jt, k) for k in KIN},
        mjj=dijet_summary(mjj, mjj_t), mjj_hist=np.histogram(mjj, bins=MJJ_EDGES)[0],
        ratio=dijet_summary(ratio, ratio_t, RATIO_EDGES), ratio_hist=np.histogram(ratio, bins=RATIO_EDGES)[0],
        profile=prof, mjj_vs_mqq=mjj_trend(prof))


def _mean_over_draws(draws: list) -> dict:
    """Counts (integer arrays) are summed over the draws; scalars and float arrays are averaged."""
    out = {}
    for k in draws[0]:
        v = [d[k] for d in draws]
        if isinstance(v[0], dict):
            out[k] = _mean_over_draws(v)
        elif isinstance(v[0], np.ndarray) and np.issubdtype(v[0].dtype, np.integer):
            out[k] = np.sum(v, axis=0).tolist()
        elif isinstance(v[0], np.ndarray):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a bin empty in every draw
                out[k] = _none(np.nanmean(v, axis=0))
        else:
            out[k] = float(np.mean(v))
    return out


def _floor(df, jt, mjj_t) -> dict:
    """Truth against truth: the same statistics between two random halves of the events."""
    a, b = pairs(df)
    n_ev = len(a)
    rows, mm = [], []
    for k in range(N_SPLITS):
        in_a = np.random.default_rng(9000 + k).permutation(n_ev) < n_ev // 2
        ia, ib = np.concatenate([a[in_a], b[in_a]]), np.concatenate([a[~in_a], b[~in_a]])
        w = {}
        for key in KIN:
            x, z = jt[key][ia], jt[key][ib]
            w[key] = _w1(x, z) / (float(np.median(z)) if key in ("jet_pt", "jet_energy", "jet_mass") else 1.0)
        rows.append(w)
        mm.append(_w1(mjj_t[in_a], mjj_t[~in_a]) / float(np.median(mjj_t[~in_a])))
    return dict(kin_w1={k: float(np.mean([r[k] for r in rows])) for k in KIN}, mjj_w1_rel=float(np.mean(mm)), n_splits=N_SPLITS)


# ---------------------------------------------------------------------------
# The item
# ---------------------------------------------------------------------------


def item_z_physics(numbers: Numbers) -> None:
    import polars as pl

    from common import extrapolation as ex

    frame = _frame()
    df = pl.read_parquet(str(frame))
    y_t = truth_targets(df)
    jt = _jets(df, y_t)
    a, b = pairs(df)
    mjj_t, mqq = _mjj(jt, a, b), parton_mjj(df)
    ratio_t = mjj_t / np.maximum(mqq, 1e-9)
    stored = stored_mjj(df)
    truth = dict(
        n_events=int(len(a)), n_jets=int(len(df)),
        kin_hist={k: np.histogram(jt[k], bins=H[k])[0].tolist() for k in KIN},
        mjj=dijet_summary(mjj_t), mjj_hist=np.histogram(mjj_t, bins=MJJ_EDGES)[0].tolist(),
        mqq=dijet_summary(mqq), mqq_hist=np.histogram(mqq, bins=MJJ_EDGES)[0].tolist(),
        ratio=dijet_summary(ratio_t, edges=RATIO_EDGES), ratio_hist=np.histogram(ratio_t, bins=RATIO_EDGES)[0].tolist(),
        z_mass=dijet_summary(df["z_mass"].to_numpy()[a]),
        target_pipeline_check=dict(median_rel_diff=float(np.median(np.abs(mjj_t - stored) / stored)),
                                   q999_rel_diff=float(np.quantile(np.abs(mjj_t - stored) / stored, 0.999))))
    zmass = df["z_mass"].to_numpy().astype(np.float64)[a]
    prof_t = mjj_profile(mqq, mjj_t)
    truth.update(mqq_fine_hist=np.histogram(mqq, bins=MQQ_EDGES)[0].tolist(), z_mass_fine_hist=np.histogram(zmass, bins=Z_EDGES)[0].tolist(),
                 mqq_bw=bw_fit(mqq), z_mass_bw=bw_fit(zmass), profile={k: _none(v) for k, v in prof_t.items()}, mjj_vs_mqq=mjj_trend(prof_t))
    floor = _floor(df, jt, mjj_t)
    print(f"[z_physics] truth: {truth['n_events']:,} events; m_jj median {truth['mjj']['median']:.2f}, mode {truth['mjj']['mode']:.1f}; "
          f"m_qq median {truth['mqq']['median']:.2f}; Z mass median {truth['z_mass']['median']:.2f}", flush=True)
    for name in ("mqq", "z_mass"):
        print(f"[z_physics] truth Breit-Wigner fit of {name}: M = {truth[name + '_bw']['M']:.3f} GeV, Gamma = {truth[name + '_bw']['gamma']:.3f} GeV", flush=True)
    print(f"[z_physics] truth m_jj vs m_qq: slope {truth['mjj_vs_mqq']['slope']:.3f}, {truth['mjj_vs_mqq']['at_mz']:.2f} GeV at m_Z", flush=True)
    fsha = ex.file_sha256(frame)
    runs = {}
    for tag in MODELS:
        for seed in SEEDS:
            r = ex.load(_out(tag, seed))
            if r["meta"]["frame_sha256"] != fsha or r["samples"].shape[0] != len(df):
                raise RuntimeError(f"{rel(_out(tag, seed))} was drawn on a different frame; rerun --item z_samples")
            S = r["samples"].astype(np.float64)
            runs.setdefault(tag, {})[seed] = _mean_over_draws(
                [_run_stats(df, S[:, k], jt, mjj_t, ratio_t, mqq) for k in range(S.shape[1])])
            s = runs[tag][seed]
            print(f"[z_physics] {tag} seed {seed}: m_jj median {s['mjj']['median']:.2f} mode {s['mjj']['mode']:.1f} "
                  f"half-width {s['mjj']['half_width']:.2f}; ratio half-width {s['ratio']['half_width']:.4f}", flush=True)
    J = dict(definition=__doc__.strip(), m_z=M_Z, gamma_z=GAMMA_Z, n_samples=N_SAMPLES, source=rel(SOURCE), frame=rel(FRAME),
             edges=dict(mjj=MJJ_EDGES.tolist(), ratio=RATIO_EDGES.tolist(), mqq=MQQ_EDGES.tolist(), z_mass=Z_EDGES.tolist(), profile=PROFILE_EDGES.tolist(), **{k: H[k].tolist() for k in KIN}),
             truth=truth, floor=floor, runs={t: {str(s): v for s, v in per.items()} for t, per in runs.items()})
    write_json(P, J)
    _numbers(numbers, J, runs)
    _figures(J)
    _resonance_figure(J)


def _numbers(numbers: Numbers, J: dict, runs: dict) -> None:
    numbers.clear_item(ITEM)
    T = J["truth"]
    n_ev = T["n_events"]
    numbers.add("Z.m_Z", M_Z, item=ITEM, unit="GeV", sources=[src(P, "m_z")], note="PDG Z mass, the reference line of Z1")
    numbers.add("Z.n_dijet_events", n_ev, item=ITEM, sources=[src(P, "truth.n_events")],
                note="events with exactly two matched Z-decay jets, both partons inside the training window")
    for q in ("median", "mode", "half_width"):
        for name, key in (("mjj", "mjj"), ("mqq", "mqq"), ("ratio", "ratio"), ("z_mass", "z_mass")):
            numbers.add(f"Z.truth.{name}.{q}", T[key][q], item=ITEM, unit="" if name == "ratio" else "GeV",
                        sources=[src(P, f"truth.{key}.{q}")], n_events=n_ev,
                        note="truth reco jets of the Z sample" if name in ("mjj", "ratio") else "parton level (Z -> q qbar)")
    numbers.add("Z.truth.target_pipeline.q999_rel_diff", T["target_pipeline_check"]["q999_rel_diff"], item=ITEM,
                sources=[src(P, "truth.target_pipeline_check.q999_rel_diff")], n_events=n_ev,
                note="m_jj rebuilt from the four targets (reconstruct_jet) vs m_jj of the stored jets: 99.9% quantile of |difference| / m_jj")
    numbers.add("ZNF.mjj.w1_rel", J["floor"]["mjj_w1_rel"], item=ITEM, sources=[src(P, "floor.mjj_w1_rel")],
                note=f"truth vs truth: W1(m_jj) / median between two random event halves (mean of {N_SPLITS} splits)")
    for k in KIN:
        numbers.add(f"ZNF.kin.w1.{k}", J["floor"]["kin_w1"][k], item=ITEM, sources=[src(P, f"floor.kin_w1.{k}")],
                    note="truth vs truth, halves; W1 / median for jet_pt, jet_energy, jet_mass, else W1 in the variable's unit")
    numbers.add("Z.pdg.Gamma_Z", GAMMA_Z, item=ITEM, unit="GeV", sources=[src(P, "gamma_z")], note="PDG Z width")
    for name in ("mqq", "z_mass"):
        for q in ("M", "gamma"):
            numbers.add(f"Z.truth.{name}_bw.{q}", T[f"{name}_bw"][q], item=ITEM, unit="GeV", n_events=T[f"{name}_bw"]["n"],
                        sources=[src(P, f"truth.{name}_bw.{q}")],
                        note="Breit-Wigner (Cauchy) fit, unbinned, truncated to 60-120 GeV; M the pole mass, gamma the full width; the "
                             "lineshape is not exactly Cauchy at this statistics (chi2/ndf >> 1), so M and gamma are descriptive")
    for q in ("slope", "at_mz"):
        numbers.add(f"Z.truth.mjj_vs_mqq.{q}", T["mjj_vs_mqq"][q], item=ITEM, unit="GeV" if q == "at_mz" else "", n_events=n_ev,
                    sources=[src(P, f"truth.mjj_vs_mqq.{q}")],
                    note="straight line through the median m_jj in 1 GeV bins of m_qq (bins with 300+ events); slope, and the value at m_Z")
    stats = {"mjj": ("median", "mode", "half_width", "w1_rel", "median_shift"), "ratio": ("median", "mode", "half_width", "w1", "median_shift"),
             "mjj_vs_mqq": ("slope", "at_mz")}
    values = {}
    for tag in runs:
        for g, qs in stats.items():
            for q in qs:
                vals = {s: runs[tag][s][g][q] for s in SEEDS}
                values[(tag, g, q)] = vals
                st = paired(list(vals.values()))
                numbers.add(f"Z.{g}.{q}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], per_seed=vals,
                            unit="GeV" if (g == "mjj" and q != "w1_rel") or q == "at_mz" else "", n_events=n_ev, m=N_SAMPLES,
                            sources=[src(P, f"runs.{tag}.<seed>.{g}.{q}")],
                            note="Z -> q qbar zero-shot, mean over the draws; SD over the checkpoints' seeds")
        for k in KIN:
            vals = {s: runs[tag][s]["kin_w1"][k] for s in SEEDS}
            values[(tag, "kin", k)] = vals
            st = paired(list(vals.values()))
            numbers.add(f"Z.kin.w1.{k}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], per_seed=vals, n_events=n_ev,
                        m=N_SAMPLES, sources=[src(P, f"runs.{tag}.<seed>.kin_w1.{k}")],
                        note="W1 to the truth marginal; / truth median for jet_pt, jet_energy, jet_mass, else in the variable's unit")
    for (tag, g, q), vals in values.items():
        if tag != "cfm_MLP":
            continue
        per = {s: values[("mdn_MLP", g, q)][s] - vals[s] for s in SEEDS}
        st = paired(list(per.values()))
        key = f"Z.kin.w1.{q}" if g == "kin" else f"Z.{g}.{q}"
        numbers.add(key.replace("Z.", "ZX.", 1) + ".mdn_vs_cfm", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], t=st["t"], p=st["p"],
                    ci95_halfwidth=st["ci95_halfwidth"], per_seed=per,
                    sources=[src(P, f"runs.mdn_MLP.<seed>.{g}.{q}"), src(P, f"runs.cfm_MLP.<seed>.{g}.{q}")],
                    note="paired (same seed) MDN MLP - CFM MLP")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save(fig, name, data):
    (OUT / "figures" / SUB).mkdir(parents=True, exist_ok=True)
    (OUT / "figures" / "data" / SUB).mkdir(parents=True, exist_ok=True)
    save(fig, f"{SUB}/{name}", data, CMD)


def _get(d: dict, dotted: str):
    for part in dotted.split("."):
        d = d[part]
    return d


def _stairs_pair(J, hist_key, edges, axd, axr, xlabel, min_truth=300, fill=True):
    """Density of the truth and of both models (seeds summed) and their ratio to the truth; ``hist_key`` is a
    dotted path into a truth or run entry."""
    e = np.asarray(edges, float)
    x = 0.5 * (e[:-1] + e[1:])
    T = np.asarray(_get(J["truth"], hist_key), float)
    dens = T / T.sum() / np.diff(e)
    if fill:
        axd.stairs(dens, e, baseline=0.0, fill=True, fc=SPREAD_FILL, ec=INK, lw=1.0, zorder=1, label="truth")
    else:
        axd.stairs(dens, e, color=INK, lw=1.5, zorder=2, label="truth")
    data = {"truth": T.tolist()}
    for tag, (lab, c) in STYLE.items():
        R = np.sum([_get(J["runs"][tag][str(s)], hist_key) for s in SEEDS], axis=0).astype(float)
        axd.stairs(R / R.sum() / np.diff(e), e, color=c, lw=1.5, ls=LS[tag], zorder=3, label=lab)
        ok = T >= min_truth
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (R / R.sum()) / (T / T.sum())
        axr.plot(x[ok], ratio[ok], MK[tag], ls="none", ms=2.8, color=c, zorder=3)
        data[lab] = R.tolist()
    axr.axhline(1, color=INK, lw=0.9, zorder=1)
    axr.set_ylim(0.8, 1.2)
    axr.set_xlabel(xlabel)
    axr.set_ylabel("model / truth", fontsize=8, loc="center")
    axd.tick_params(labelbottom=False)
    return data


def _figures(J: dict) -> None:
    p = plt()
    # Z1: the dijet resonance
    if Z1_WIDE:  # the m_jj panel and the ratio-to-partons panel side by side, each with its model/truth ratio below
        fig, ax = p.subplots(2, 2, figsize=(7.0, 3.5), layout="constrained", sharex="col", gridspec_kw=dict(height_ratios=[2.6, 1]))
    else:  # one column: the two blocks stacked
        fig, ax5 = p.subplots(5, 1, figsize=(3.4, 6.4), layout="constrained", gridspec_kw=dict(height_ratios=[2.2, 1, 0.32, 2.2, 1]))
        ax5[2].set_visible(False)  # spacer between the two blocks
        ax4 = [ax5[0], ax5[1], ax5[3], ax5[4]]
        ax4[1].sharex(ax4[0])
        ax4[3].sharex(ax4[2])
        ax = np.array([[ax4[0], ax4[2]], [ax4[1], ax4[3]]])
    d1 = _stairs_pair(J, "mjj_hist", J["edges"]["mjj"], ax[0, 0], ax[1, 0], r"dijet mass $m_{jj}$ [GeV]", fill=False)
    e = np.asarray(J["edges"]["mjj"], float)
    Q = np.asarray(J["truth"]["mqq_hist"], float)
    ax[0, 0].stairs(Q / Q.sum() / np.diff(e), e, baseline=0.0, color=INK2, lw=0.8, fill=True, fc=SPREAD_FILL, zorder=0, label=r"partons $m_{qq}$")
    ax[0, 0].axvline(J["m_z"], color=INK2, ls=":", lw=1, zorder=1)
    ax[0, 0].text(J["m_z"] + 1.5, ax[0, 0].get_ylim()[1] * 0.97, r"$m_Z$", fontsize=8, color=INK2, va="top")
    ax[0, 0].set_xlim(20, 160)
    ax[0, 0].set_ylabel("density [1/GeV]", loc="center")
    d2 = _stairs_pair(J, "ratio_hist", J["edges"]["ratio"], ax[0, 1], ax[1, 1], r"$m_{jj}\,/\,m_{qq}$")
    ax[0, 1].axvline(1, color=INK2, ls=":", lw=1, zorder=1)
    ax[0, 1].set_ylabel("density", loc="center")
    ax[0, 1].set_xlim(0.4, 1.4)
    ratio_gap(fig)
    legend_top(fig, [ax[0, 0]])
    _save(fig, "Z1_dijet_mass", dict(note="Z -> qq zero-shot; events with exactly two matched jets; seeds summed; ratio only where the truth bin "
                                         "has 300+ events; dotted: PDG m_Z and m_jj = m_qq", m_jj=d1, ratio_to_partons=d2))
    p.close(fig)
    # Z6: absolute jet kinematics
    vars_ = [("jet_pt", r"jet $p_T$ [GeV]", True), ("jet_eta", r"jet $\eta$", False), ("jet_phi", r"jet $\phi$ [rad]", False),
             ("jet_energy", "jet energy [GeV]", True), ("jet_mass", "jet mass [GeV]", True)]
    fig = p.figure(figsize=(7.0, 4.9), layout="constrained")
    axes = kin_grid(fig)
    data = {}
    for j, (v, xl, logx) in enumerate(vars_):
        data[v] = _stairs_pair(J, f"kin_hist.{v}", J["edges"][v], axes[0, j], axes[1, j], xl)
        axes[0, j].set_yticks([])
        axes[0, j].yaxis.set_minor_locator(NullLocator())
        axes[1, j].set_ylim(0.8, 1.2)
        axes[1, j].set_xlabel(xl, fontsize=8, loc="center")
        T = np.asarray(J["truth"]["kin_hist"][v])
        occ = np.flatnonzero(T >= 30)
        e = np.asarray(J["edges"][v])
        dens = T / T.sum() / np.diff(e)
        if logx:
            axes[0, j].set_xscale("log")
            axes[0, j].set_yscale("log")
            axes[1, j].xaxis.set_minor_formatter(NullFormatter())
            axes[0, j].set_ylim(dens[occ].min() / 3, dens[occ].max() * 3)
        axes[0, j].set_xlim(e[occ[0]], e[occ[-1] + 1])
        for a_ in axes[:, j]:
            a_.tick_params(labelsize=7)
        if j in (1, 2, 4):
            axes[1, j].set_yticklabels([])
    for j in (0, 3):
        axes[1, j].set_ylabel("model / truth", fontsize=8, loc="center")
    ratio_gap(fig)
    legend_top(fig, axes[0, 0])
    _save(fig, "Z6_jet_kinematics", dict(note="reconstructed jets (common.features.reconstruct_jet) of the Z -> qq dijet events; seeds summed; "
                                              "axes trimmed to bins with 30+ truth jets; QCD P1 binning", values=data))
    p.close(fig)


def _resonance_figure(J: dict) -> None:
    """Z7: (a) the parton m_qq against the Z Breit-Wigner, (b) the median m_jj in bins of m_qq."""
    T = J["truth"]
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))
    e = np.asarray(J["edges"]["mqq"], float)
    x, w = 0.5 * (e[:-1] + e[1:]), np.diff(e)
    Q, Zh = (np.asarray(T[k], float) for k in ("mqq_fine_hist", "z_mass_fine_hist"))
    ax[0].stairs(Q / Q.sum() / w, e, color=INK, lw=1.4, label=r"partons $m_{qq}$")
    ez = np.asarray(J["edges"]["z_mass"], float)
    ax[0].stairs(Zh / Zh.sum() / np.diff(ez), ez, color=GREY_MID, lw=1.0, label=r"generator $Z$")
    xs = np.linspace(e[0], e[-1], 600)
    fit = T["mqq_bw"]
    ax[0].plot(xs, bw_pdf(xs, fit["M"], fit["gamma"]), "--", color=INK2, lw=1.4, label="Breit–Wigner fit")
    ax[0].plot(xs, bw_pdf(xs, J["m_z"], J["gamma_z"]), ":", color=RED, lw=1.8, label="PDG")
    ax[0].text(0.97, 0.97, rf"fit: $M$ = {fit['M']:.2f}, $\Gamma$ = {fit['gamma']:.2f} GeV" "\n"
                           rf"PDG: $M$ = {J['m_z']:.2f}, $\Gamma$ = {J['gamma_z']:.2f} GeV",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=7.5, linespacing=1.5)
    ax[0].set_xlim(75, 108)
    ax[0].set_xlabel(r"parton-pair mass $m_{qq}$ [GeV]")
    ax[0].set_ylabel("density [1/GeV]")
    ax[0].set_ylim(0, 1.25 * float((Q / Q.sum() / w).max()))
    pe = np.asarray(J["edges"]["profile"], float)
    c = 0.5 * (pe[:-1] + pe[1:])
    f = lambda v: np.array(v, dtype=float)  # noqa: E731  (None -> nan)
    lo, md, hi = (f(T["profile"][k]) for k in ("q16", "median", "q84"))
    ok = np.isfinite(md)
    ax[1].fill_between(c[ok], lo[ok], hi[ok], fc=SPREAD_FILL, ec="none", lw=0, label="truth 16–84%")
    ax[1].plot(c[ok], lo[ok], color=SPREAD_EDGE, lw=0.7)
    ax[1].plot(c[ok], hi[ok], color=SPREAD_EDGE, lw=0.7)
    ax[1].plot(c[ok], md[ok], "-", color=INK, lw=1.8, label="truth median")
    data = {"truth": dict(median=T["profile"]["median"], q16=T["profile"]["q16"], q84=T["profile"]["q84"])}
    slopes = [("truth", T["mjj_vs_mqq"]["slope"])]
    for tag, (lab, col) in STYLE.items():
        per = np.array([f(J["runs"][tag][str(s)]["profile"]["median"]) for s in SEEDS])
        m = np.full(len(c), np.nan)
        m[ok] = per[:, ok].mean(axis=0)  # the empty bins are the same for every seed and draw
        slope = np.mean([J["runs"][tag][str(s)]["mjj_vs_mqq"]["slope"] for s in SEEDS])
        ax[1].plot(c[ok], m[ok], color=col, lw=1.4, ls=LS[tag], label=lab)
        slopes.append((lab.replace(" MLP", ""), slope))
        data[lab] = _none(m)
    ax[1].plot(c[ok], c[ok], ":", color=INK2, lw=1.1, label=r"$m_{jj} = m_{qq}$")
    ax[1].text(0.97, 0.05, "slope of a straight-line fit\n" + ", ".join(f"{n} {v:.2f}" for n, v in slopes),
               transform=ax[1].transAxes, ha="right", va="bottom", fontsize=7.5, linespacing=1.5)
    ax[1].set_xlabel(r"parton-pair mass $m_{qq}$ [GeV]")
    ax[1].set_ylabel(r"dijet mass $m_{jj}$ [GeV]")
    legend_top(fig, fontsize=7, handlelength=1.3, columnspacing=0.9, handletextpad=0.35)
    _save(fig, "Z7_parton_resonance", dict(
        note="(a) the Z -> qq dijet events' parton m_qq and generator Z mass (NanoAOD stores it in 0.25 GeV steps) with a truncated unbinned "
             "Breit-Wigner fit (60-120 GeV) and the PDG lineshape; (b) median m_jj in 1 GeV bins of m_qq (bins with 300+ events), models are "
             "seed means; the models do not generate m_qq, it is computed from their inputs",
        fits=dict(mqq=T["mqq_bw"], z_mass=T["z_mass_bw"]), profile=data))
    p.close(fig)


