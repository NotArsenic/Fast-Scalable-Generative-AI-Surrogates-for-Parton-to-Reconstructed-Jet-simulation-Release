"""
Noise floors of the two-sample metrics: truth against truth.

Per seed, the test and validation truth (both random 10% of events, disjoint
from training) are pooled and split **by event** into two disjoint random
halves, 5 times. Each half has about as many jets as the test set, so the floors
are at the sample sizes the model evaluation uses (test truth vs one model sample
per test jet). On each split, with the first half as "truth" and the second as
"model", exactly as the evaluation computes them:

* W1 and KL per target (common.metrics; KL bins from the first half's range);
* FPD on the target and joint feature sets (common.hep_metrics.fpd);
* classifier AUC, marginal (targets) and conditional (joint set), with the
  evaluation's classifier and its 200,000-jet cap; the halves are not paired, so
  the classifier runs unpaired.

Writes Results/analysis/floors/noise_floors.json and the NF.* numbers.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, SEEDS, Numbers, rel, src, write_json

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")
N_SPLITS = 5
PATH = OUT / "floors" / "noise_floors.json"


def _features(y, df):
    from common.hep_metrics import joint_condition_features

    cond = joint_condition_features(np.asarray(df["parton_pt"], dtype=np.float64),
                                    np.asarray(df["parton_eta"], dtype=np.float64),
                                    np.asarray(df["pileup_nTrueInt"], dtype=np.float64))
    return y.astype(np.float64), np.hstack([cond, y.astype(np.float64)])


def _one_split(yA, jA, yB, jB, seed: int, device: str) -> dict:
    from common import settings
    from common.hep_metrics import classifier_auc, fpd
    from common.metrics import compute_kl_divergence, compute_wasserstein

    out = {}
    out.update(compute_wasserstein(yA, yB))
    out.update({k: v for k, v in compute_kl_divergence(yA, yB, report_floor=False).items()})
    for name, (a, b) in (("target", (yA, yB)), ("joint", (jA, jB))):
        out[f"fpd_{name}"], out[f"fpd_{name}_err"] = fpd(a, b, seed=settings.HEP_SEED, **settings.HEP_FPD)
        clf = classifier_auc(a, b, seed=seed, device=device, paired=False)
        c = {"target": "marginal", "joint": "conditional"}[name]
        out[f"clf_auc_{c}_test"] = clf["auc_test_at_best"]
        out[f"clf_auc_{c}_val_best"] = clf["auc_val_best"]
        out[f"clf_{c}_n_train_val_test"] = [clf["n_train"], clf["n_val"], clf["n_test"]]
    return out


def item_noise_floors(numbers: Numbers) -> None:
    import polars as pl
    import torch

    from .common import lean_datasets, seed_stat

    device = "cuda" if torch.cuda.is_available() else "cpu"
    per_seed = {}
    for seed in SEEDS:
        datasets, raw = lean_datasets(seed)
        y = np.concatenate([datasets["test"].y.numpy(), datasets["val"].y.numpy()])
        df = pl.concat([raw["test"].select(["run", "luminosityBlock", "event", "parton_pt", "parton_eta",
                                            "pileup_nTrueInt"]),
                        raw["val"].select(["run", "luminosityBlock", "event", "parton_pt", "parton_eta",
                                           "pileup_nTrueInt"])])
        n_test = len(datasets["test"])
        del datasets, raw
        yy, jj = _features(y, df)
        ev = df.select(pl.concat_str([pl.col("run").cast(pl.Utf8), pl.col("luminosityBlock").cast(pl.Utf8),
                                      pl.col("event").cast(pl.Utf8)], separator="_")).to_series().to_numpy()
        _, ev_idx = np.unique(ev, return_inverse=True)
        n_ev = ev_idx.max() + 1
        splits = []
        for k in range(N_SPLITS):
            rng = np.random.default_rng(1000 * seed + k)
            in_a = rng.permutation(n_ev) < n_ev // 2
            a, b = np.flatnonzero(in_a[ev_idx]), np.flatnonzero(~in_a[ev_idx])
            rng.shuffle(a)
            rng.shuffle(b)
            print(f"[noise_floors] seed {seed} split {k}: {len(a):,} vs {len(b):,} jets", flush=True)
            r = _one_split(yy[a], jj[a], yy[b], jj[b], seed=10_000 * seed + k, device=device)
            r.update(n_a=int(len(a)), n_b=int(len(b)))
            splits.append(r)
        per_seed[seed] = dict(n_test=n_test, splits=splits)

    write_json(PATH, dict(
        generated_by="Experiments/run_analysis.py --item noise_floors",
        method=("per seed: test + validation truth pooled, split by event into two random halves "
                f"(~n_test jets each), {N_SPLITS} times; metrics computed as in the evaluation with the "
                "first half as truth and the second as model; classifier unpaired, 200k cap"),
        per_seed={str(k): v for k, v in per_seed.items()}))

    numbers.clear_item("noise_floors")
    keys = ([f"w1_{t}" for t in TARGETS] + [f"kl_{t}" for t in TARGETS]
            + ["fpd_target", "fpd_joint", "clf_auc_marginal_test", "clf_auc_conditional_test"])
    for key in keys:
        vals = [sp[key] for s in SEEDS for sp in per_seed[s]["splits"]]
        st = seed_stat(vals)
        numbers.add(f"NF.{key}", st["mean"], sd=st["sd"], item="noise_floors",
                    unit={"w": "target units", "k": "nats", "f": "FPD", "c": "AUC"}[key[0]],
                    per_seed={s: float(np.mean([sp[key] for sp in per_seed[s]["splits"]])) for s in SEEDS},
                    sources=[src(PATH, f"per_seed.<s>.splits[k].{key}")],
                    n_events=int(np.mean([per_seed[s]["splits"][0]["n_a"] for s in SEEDS])),
                    note=f"truth vs truth; mean and SD over {N_SPLITS} splits x {len(SEEDS)} seeds "
                         "(sd here is over the 15 splits, not a seed SD)")
