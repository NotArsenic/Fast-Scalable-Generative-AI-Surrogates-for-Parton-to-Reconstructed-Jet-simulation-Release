"""
Oversampling with fold-aware histogram uncertainties (Vaselli et al., arXiv:2402.13684 §4.3), from the saved CRPS
ensembles (the first 50,000 test jets, 50 samples each; no model is run). With N samples per parton (N folds), a
histogram bin is p_i = sum_j p_j / n, with p_j the share of parton j's N samples in bin i (their Eq. 11), and its
statistical uncertainty is estimated as
  naive       sqrt(sum_j p_j / N) / n    all n N samples treated as independent (their Eq. 10 with unit weights)
  fold-aware  sqrt(sum_j p_j^2) / n      one unit per parton (their Eq. 12)
  per-parton  sqrt(sum_j (p_j - p_i)^2 / (n - 1)) / sqrt(n)   the variance of the per-parton shares (what a
              bootstrap over partons estimates); Eq. 12 is this plus a (mean share)^2 term, so it is conservative
observed: the jets are split into G groups (test rows are in random order); the SD of the bin over the groups is the
  actual statistical error at n / G partons (partons and samples both random), compared with each estimate at that
  size (mean over the groups)
gain: fold-aware variance at N = 1 over that at N (the effective-statistics factor; the naive estimate gives N).
Per observable, bin summaries are medians over the bins holding at least MIN_SHARE of the jets. Observables: the
residual targets y0 (log p_T response), y2 (delta phi) and y3 (log m/p_T), which the detector response dominates,
and the reconstructed jet p_T, eta and mass, which the parton kinematics dominate (common.features.reconstruct_jet;
physics_samples.H edges). Models: the CFM MLP and the MDN MLP.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, Numbers, arrays, paired, src, write_json
from .physics_samples import H
from .samples import all_sample_runs, samples_of

ITEM = "oversampling"
P = OUT / "oversampling" / "oversampling.json"
RUNS = {"coupling:independent": "cfm_MLP", "backbone_mdn:MLP": "mdn_MLP"}
NS = (1, 2, 5, 10, 20, 50)
G = 10
MIN_SHARE = 0.005
OBS = ("y0", "y2", "y3", "jet_pt", "jet_eta", "jet_mass")


def _bins(M: np.ndarray, df) -> dict:
    """Bin index (n, n_samples) of every sample per observable; -1 outside the edges."""
    from common.features import reconstruct_jet

    n, m, _ = M.shape
    c = {k: np.asarray(df[k][:n], dtype=np.float64) for k in ("parton_pt", "parton_eta", "parton_phi")}
    out = {o: np.empty((n, m), dtype=np.int64) for o in OBS}
    for s in range(m):
        y = M[:, s, :]
        j = reconstruct_jet(c["parton_pt"], c["parton_eta"], c["parton_phi"], y)
        vals = dict(y0=y[:, 0], y2=y[:, 2], y3=y[:, 3], jet_pt=j["jet_pt"], jet_eta=j["jet_eta"], jet_mass=j["jet_mass"])
        for o in OBS:
            e = H[o]
            b = np.digitize(vals[o], e) - 1
            out[o][:, s] = np.where((b >= 0) & (b < len(e) - 1), b, -1)
    return out


def _shares(b: np.ndarray, N: int, nb: int) -> np.ndarray:
    """p_j: (n, nb) share of each parton's first N samples in each bin."""
    n = b.shape[0]
    p = np.zeros((n, nb))
    rows = np.repeat(np.arange(n), N)
    bb = b[:, :N].ravel()
    ok = bb >= 0
    np.add.at(p, (rows[ok], bb[ok]), 1.0 / N)
    return p


def _one(b: np.ndarray, nb: int) -> dict:
    n = b.shape[0]
    grp = np.arange(n) % G
    out, fold1 = {}, None
    for N in NS:
        p = _shares(b, N, nb)
        hist = p.mean(axis=0)
        naive, fold = np.sqrt(p.sum(axis=0) / N) / n, np.sqrt((p ** 2).sum(axis=0)) / n
        part = p.std(axis=0, ddof=1) / np.sqrt(n)
        gh = np.stack([p[grp == g].mean(axis=0) for g in range(G)])
        ng = np.array([(grp == g).sum() for g in range(G)])
        g_naive = np.mean([np.sqrt(p[grp == g].sum(axis=0) / N) / ng[g] for g in range(G)], axis=0)
        g_fold = np.mean([np.sqrt((p[grp == g] ** 2).sum(axis=0)) / ng[g] for g in range(G)], axis=0)
        g_part = np.mean([p[grp == g].std(axis=0, ddof=1) / np.sqrt(ng[g]) for g in range(G)], axis=0)
        observed = gh.std(axis=0, ddof=1)
        if N == 1:
            fold1, keep = fold, hist >= MIN_SHARE
        out[N] = dict(hist=hist.tolist(), naive=naive.tolist(), fold=fold.tolist(), parton=part.tolist(),
                      observed_group=observed.tolist(), naive_group=g_naive.tolist(), fold_group=g_fold.tolist(),
                      parton_group=g_part.tolist(),
                      obs_over_parton=float(np.median(observed[keep] / g_part[keep])),
                      gain=float(np.median((fold1[keep] / fold[keep]) ** 2)),
                      obs_over_naive=float(np.median(observed[keep] / g_naive[keep])),
                      obs_over_fold=float(np.median(observed[keep] / g_fold[keep])),
                      fold_over_naive=float(np.median(fold[keep] / naive[keep])))
    return dict(bins_kept=int(keep.sum()), by_n={str(k): v for k, v in out.items()})


def item_oversampling(numbers: Numbers) -> None:
    res = {}
    for key, fam, seed, d in all_sample_runs():
        if key not in RUNS:
            continue
        M = samples_of(d)["multi"].astype(np.float64)
        b = _bins(M, arrays(seed)["df"]["test"])
        res.setdefault(key, {})[seed] = {o: _one(b[o], len(H[o]) - 1) for o in OBS}
        r = res[key][seed]
        print(f"[oversampling] {key} seed {seed}: gain at N=50 " + " ".join(f"{o} {r[o]['by_n']['50']['gain']:.1f}" for o in OBS)
              + "; observed/naive at N=50 " + " ".join(f"{o} {r[o]['by_n']['50']['obs_over_naive']:.2f}" for o in OBS), flush=True)
    write_json(P, dict(definition=__doc__.strip(), n_values=list(NS), groups=G, min_share=MIN_SHARE,
                       edges={o: [float(x) for x in H[o]] for o in OBS},
                       runs={k: {str(s): v for s, v in r.items()} for k, r in res.items()}))
    numbers.clear_item(ITEM)
    for key, per in res.items():
        for o in OBS:
            for N in NS[1:]:
                for q in ("gain", "obs_over_naive", "obs_over_fold", "obs_over_parton", "fold_over_naive"):
                    vals = {s: per[s][o]["by_n"][str(N)][q] for s in per}
                    st = paired(list(vals.values()))
                    numbers.add(f"OS.{q}.{o}.N{N}.{RUNS[key]}", st["value"], item=ITEM, sd=st["sd"], n_seeds=len(vals),
                                per_seed=vals, sources=[src(P, f"runs.{key}.<seed>.{o}.by_n.{N}.{q}")], n_events=50_000, m=N,
                                note="oversampling (arXiv:2402.13684 Eqs. 10-12): median over bins; see oversampling.json")
