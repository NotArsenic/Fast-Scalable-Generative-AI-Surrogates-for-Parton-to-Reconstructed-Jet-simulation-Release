"""
p_T^parton extrapolation: the CFM MLP and the MDN MLP checkpoints evaluated on parton-jet pairs outside the training
window 50 <= p_T^parton < 1000 GeV (the parquet holds 22.5M pairs from 15 to 6,500 GeV), with two in-range control
slices. No training; the models are only sampled.

extrapolation_samples (GPU): per seed, a frame of jets whose events are in neither that seed's training nor its
  validation split (the same lean loader and genjet-mass drop as the evaluation; the in-range control slices come
  from the test split), up to N_SLICE random jets per p_T^parton slice; then per model a worker draws N_SAMPLES
  samples per jet with the checkpoint's own train-split standardisation (common.extrapolation).
extrapolation: per slice, against that slice's truth:
  crps_ratio_<t>   fair CRPS / the exact Gini floor of the slice's own truth marginal (the floor recomputed per slice;
                   not the global floor of metrics.json, so in-range values here are higher than the evaluation's)
  w1_<t>           1-D W1 of one sample per jet against the truth
  jes_bias_<g>     median y0 (all samples) minus the truth median, flavour group g (all, g, uds); mass_bias_<g> the
                   same for y3 = ln(m/p_T); jer_ratio_<g> model/truth (16-84%)/2 width of y0
  outside_disk     share of samples with sqrt(y1^2 + y2^2) > 0.2
  truth_response_median, truth_jet_pt_min   the slice's truth: median p_T^jet / p_T^parton and the smallest jet p_T
                   (the reconstruction threshold that truncates the response at low p_T^parton)
"""

from __future__ import annotations

import subprocess

import numpy as np

from .common import CACHE, OUT, REPO, SEEDS, Numbers, paired, rel, split, src, variant, write_json
from .gpu import PY
from .samples import GROUPS, TARGETS

ITEM = "extrapolation"
P = OUT / "extrapolation" / "extrapolation.json"
DIR = CACHE / "extrapolation"
SLICES = [(14, 20), (20, 30), (30, 40), (40, 50), (50, 100), (500, 1000),
          (1000, 1500), (1500, 2000), (2000, 3000), (3000, 4500), (4500, 7000)]
CONTROL = {(50, 100), (500, 1000)}
N_SLICE = 10_000
N_SAMPLES = 20
MODELS = {"cfm_MLP": ("coupling", "independent"), "mdn_MLP": ("backbone_mdn", "MLP")}
WORKER = {"fm": "Surrogates/CFM/eval_extrapolation.py", "mdn": "Surrogates/MDN/eval_extrapolation.py"}


def _label(s) -> str:
    return f"pt{s[0]}_{s[1]}"


def _keys(df):
    return df.select(["run", "luminosityBlock", "event"])


def _frame(seed: int):
    """Write (once) and return the path of the seed's frame of slices."""
    import polars as pl

    from common.settings import DATA_PATH

    from .common import LEAN_COLUMNS

    path = DIR / f"frame_seed{seed}.parquet"
    if path.exists():
        return path
    tr, va, te = split(seed)
    full = pl.read_parquet(str(REPO / DATA_PATH), columns=LEAN_COLUMNS)
    full = full.filter(~(full["has_genjet_match"].cast(pl.Boolean) & (full["genjet_mass"] <= 0)))
    seen = pl.concat([_keys(tr), _keys(va)]).unique()
    outside = full.join(seen, on=["run", "luminosityBlock", "event"], how="anti")
    rng = np.random.default_rng(8000 + seed)
    parts = []
    for i, (lo, hi) in enumerate(SLICES):
        src_df = te if (lo, hi) in CONTROL else outside
        s = src_df.filter((pl.col("parton_pt") >= lo) & (pl.col("parton_pt") < hi))
        if len(s) > N_SLICE:
            s = s[np.sort(rng.choice(len(s), N_SLICE, replace=False))]
        parts.append(s.with_columns(pl.lit(i, dtype=pl.Int32).alias("slice")))
        print(f"[extrapolation] seed {seed} slice {lo}-{hi} GeV: {len(s):,} jets", flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pl.concat(parts).write_parquet(str(tmp))
    tmp.replace(path)
    return path


def _out(tag: str, seed: int):
    return DIR / f"{tag}_seed{seed}"


def item_extrapolation_samples(numbers: Numbers) -> None:
    for seed in SEEDS:
        frame = _frame(seed)
        for tag, (study, label) in MODELS.items():
            v = variant(study, label)
            cmd = [PY, WORKER[v["family"]], "--checkpoint", rel(v["runs"][seed] / "best_model.pt"), "--frame", rel(frame),
                   "--seed", str(seed), "--out", rel(_out(tag, seed)), "--n_samples", str(N_SAMPLES)]
            print(f"[extrapolation_samples] {tag} seed {seed}: $ {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=REPO, check=True)


def _slice_stats(y: np.ndarray, S: np.ndarray, groups: dict) -> dict:
    from scipy.stats import wasserstein_distance

    from common.metrics import compute_crps, crps_unconditional_floor

    c, fl = compute_crps(y, S), crps_unconditional_floor(y, n_samples=S.shape[1])
    v = {f"crps_ratio_{t}": c[f"crps_{t}"] / fl[f"crps_floor_{t}"] for t in TARGETS}
    v.update({f"w1_{t}": float(wasserstein_distance(S[:, 0, k], y[:, k])) for k, t in enumerate(TARGETS)})
    for g, m in groups.items():
        if m.sum() < 200:
            continue
        ms, mt = S[m].reshape(-1, 4), y[m]
        v[f"jes_bias_{g}"] = float(np.median(ms[:, 0]) - np.median(mt[:, 0]))
        v[f"mass_bias_{g}"] = float(np.median(ms[:, 3]) - np.median(mt[:, 3]))
        w = lambda a: np.subtract(*np.percentile(a, [84, 16])) / 2  # noqa: E731
        v[f"jer_ratio_{g}"] = float(w(ms[:, 0]) / w(mt[:, 0]))
    v["outside_disk"] = float((np.sqrt(S[..., 1] ** 2 + S[..., 2] ** 2) > 0.2).mean())
    v["n_jets"] = int(len(y))
    return v


def item_extrapolation(numbers: Numbers) -> None:
    import polars as pl

    from common import extrapolation as ex
    from common.features import eng_targets

    res = {}
    for seed in SEEDS:
        df = pl.read_parquet(str(_frame(seed)))
        y = eng_targets(df, source_prefix="parton", target_prefix="jet")[0].astype(np.float64)
        sl = np.asarray(df["slice"])
        pdg = np.abs(np.asarray(df["parton_pdgId"]))
        for tag in MODELS:
            S = ex.load(_out(tag, seed))["samples"].astype(np.float64)
            for i, s in enumerate(SLICES):
                m = sl == i
                groups = {"all": np.ones(m.sum(), bool), "g": np.isin(pdg[m], GROUPS["g"]), "uds": np.isin(pdg[m], GROUPS["uds"])}
                v = _slice_stats(y[m], S[m], groups)
                v["truth_response_median"] = float(np.exp(np.median(y[m, 0])))
                v["truth_jet_pt_min"] = float(np.min(np.asarray(df["jet_pt"])[m]))
                res.setdefault(tag, {}).setdefault(_label(s), {})[seed] = v
            print(f"[extrapolation] {tag} seed {seed}: CRPS/floor pT " + " ".join(
                f"{_label(s)} {res[tag][_label(s)][seed]['crps_ratio_log_pT_resp']:.3f}" for s in SLICES), flush=True)
    write_json(P, dict(definition=__doc__.strip(), slices=[list(s) for s in SLICES], control=[list(s) for s in sorted(CONTROL)],
                       n_slice=N_SLICE, n_samples=N_SAMPLES,
                       runs={t: {lab: {str(s): v for s, v in per.items()} for lab, per in r.items()} for t, r in res.items()}))
    numbers.clear_item(ITEM)
    for tag, r in res.items():
        for lab, per in r.items():
            for q in per[SEEDS[0]]:
                vals = {s: per[s][q] for s in per if q in per[s]}
                st = paired(list(vals.values()))
                numbers.add(f"EXT.{q}.{lab}.{tag}", st["value"], item=ITEM, sd=st["sd"], n_seeds=len(vals), per_seed=vals,
                            sources=[src(P, f"runs.{tag}.{lab}.<seed>.{q}")], n_events=per[SEEDS[0]]["n_jets"], m=N_SAMPLES,
                            note="p_T^parton slice evaluation of the checkpoint (extrapolation.json)")
    for lab in res["cfm_MLP"]:
        for q in res["cfm_MLP"][lab][SEEDS[0]]:
            if q in ("n_jets", "truth_response_median", "truth_jet_pt_min"):
                continue
            per = {s: res["mdn_MLP"][lab][s][q] - res["cfm_MLP"][lab][s][q] for s in SEEDS
                   if q in res["mdn_MLP"][lab][s] and q in res["cfm_MLP"][lab][s]}
            st = paired(list(per.values()))
            numbers.add(f"EXTX.{q}.{lab}.mdn_vs_cfm", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], t=st["t"], p=st["p"],
                        ci95_halfwidth=st["ci95_halfwidth"], per_seed=per,
                        sources=[src(P, f"runs.mdn_MLP.{lab}.<seed>.{q}"), src(P, f"runs.cfm_MLP.{lab}.<seed>.{q}")],
                        note="paired (same seed) MDN MLP - CFM MLP")
