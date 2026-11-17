"""
Reference samplers evaluated with the models' own evaluation code (no training):
the Marginal sampler (zero information) and the LookupTable sampler
(common.baselines), per seed, on that seed's test split.

Each writes Results/analysis/baselines/<name>/seed_<s>/metrics.json in the
layout of a model run (evaluate_all + hep_metrics) and eval_samples.{npz,json}
(single sample per test jet, seed + EVAL_SINGLE; CRPS ensemble of 50 on the first
50,000 test jets, seed + EVAL_MULTI). Metrics that need a density (log-likelihood,
HDR) are not applicable and are absent.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, SEEDS, Numbers, rel, src, write_json

BASE_DIR = OUT / "baselines"
SAMPLERS = ("marginal", "lookup")


def run_dir(name: str, seed: int):
    return BASE_DIR / name / f"seed_{seed}"


def _evaluate(name: str, seed: int, datasets, raw) -> None:
    import torch

    from common import eval_samples
    from common.baselines import LookupTableSampler, MarginalSampler
    from common.hep_metrics import evaluate_hep_metrics, joint_condition_features
    from common.metrics import evaluate_all, sanitize_for_json
    from common.provenance import event_set_sha256
    from common.seeding import EVAL_HEP, EVAL_MULTI, EVAL_SINGLE
    from common.settings import CRPS_EVAL_EVENTS

    Xtr, ytr = datasets["train"].X.numpy(), datasets["train"].y.numpy()
    X, y = datasets["test"].X.numpy(), datasets["test"].y.numpy()
    df = raw["test"]
    n_multi = min(len(y), CRPS_EVAL_EVENTS)

    def make(s):
        return MarginalSampler(ytr, seed=s) if name == "marginal" else LookupTableSampler(Xtr, ytr, seed=s)

    single = make(seed + EVAL_SINGLE).sample(X, 1)[:, 0, :]
    multi = make(seed + EVAL_MULTI).sample(X[:n_multi], 50)
    pdg = np.abs(np.asarray(df["parton_pdgId"], dtype=np.int32))
    ppt = np.asarray(df["parton_pt"], dtype=np.float64)
    peta = np.asarray(df["parton_eta"], dtype=np.float64)
    pphi = np.asarray(df["parton_phi"], dtype=np.float64)
    m = evaluate_all(truth=y, sampled_single=single, sampled_multi=multi, pdg_ids=pdg, parton_pt=ppt,
                     parton_eta=peta, parton_phi=pphi, pt_hat=np.asarray(df["pt_hat"], dtype=np.float64),
                     target_prefix="jet", dr_cone=0.2)
    hep = evaluate_hep_metrics(y, single, joint_condition_features(
        ppt, peta, np.asarray(df["pileup_nTrueInt"], dtype=np.float64)), clf_seed=seed + EVAL_HEP,
        device="cuda" if torch.cuda.is_available() else "cpu")
    out = sanitize_for_json(m)
    out.update(dict(seed=seed, sampler=name, n_test=len(y), config_hash=None,
                    test_ids_sha256=event_set_sha256(df["global_match_id"].to_numpy()),
                    model_settings=dict(sampler=name, fit="training split of this seed",
                                        **({} if name == "marginal" else dict(n_pt_bins=40, n_eta_bins=12,
                                                                              n_pu_bins=6, min_count=20))),
                    hep_metrics=sanitize_for_json(hep),
                    not_applicable=["mean_log_likelihood", "hdr_*: no density"]))
    d = run_dir(name, seed)
    write_json(d / "metrics.json", out)
    eval_samples.write(d / "eval_samples", single, multi, dict(
        model=name, seed=seed, n_test=len(y), n_multi=n_multi, n_eval_samples=50,
        sampler_seeds=dict(single=seed + EVAL_SINGLE, multi=seed + EVAL_MULTI)))


def item_baselines_eval(numbers: Numbers) -> None:
    from .common import lean_datasets

    numbers.clear_item("baselines_eval")
    for seed in SEEDS:
        datasets, raw = lean_datasets(seed)
        for name in SAMPLERS:
            print(f"[baselines] {name} seed {seed}", flush=True)
            _evaluate(name, seed, datasets, raw)
        del datasets, raw
    # the Marginal sampler's CRPS/floor (fair estimator) must be 1 up to sampling noise.
    from .common import load_json, paired

    for t in ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac"):
        vals = {s: load_json(run_dir("marginal", s) / "metrics.json")[f"crps_ratio_{t}"] for s in SEEDS}
        st = paired([v - 1.0 for v in vals.values()])
        numbers.add(f"CRPS.marginal_sampler.crps_ratio.{t}", float(np.mean(list(vals.values()))),
                    item="baselines_eval", unit="CRPS/floor", sd=st["sd"], n_seeds=len(vals),
                    t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"], per_seed=vals,
                    sources=[src(run_dir("marginal", s) / "metrics.json", f"crps_ratio_{t}", s) for s in SEEDS],
                    n_events=50_000, m=50,
                    note="fair estimator; the sampler draws training targets; t, p test the mean against 1")
