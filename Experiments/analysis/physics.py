"""
Truth-only physics checks.

flavot_overshoot: why flavour-binned OT overshoots the g/uds mass ratio:
  (a) the fiducial truth ratio (the closure definition);
  (b) the ratio if every fiducial jet received its flavour's mass-target
      distribution pooled over the whole training p_T^parton range (what pairing
      across pT within a flavour bin would produce in the limit).
flavour_maps: QCD flavour-response maps in p_T^parton x |eta| bins with at
  least 500 jets per flavour group per bin in every seed's test split.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, SEEDS, Numbers, arrays, load_json, rel, src, write_json
from .samples import GROUPS, closure_stats

ETA_EDGES = [0.0, 1.0, 1.8, 2.6]
MIN_PER_CELL = 500


def _group_masks(pdg):
    a = np.abs(pdg)
    return {g: np.isin(a, ids) for g, ids in GROUPS.items()}


def item_flavot_overshoot(numbers: Numbers) -> None:
    numbers.clear_item("flavot_overshoot")
    clo = load_json(OUT / "closure" / "closure.json")
    res = {}
    for s in SEEDS:
        a = arrays(s)
        tr, te = a["df"]["train"], a["df"]["test"]
        ytr = a["y"]["train"]
        gm = _group_masks(np.asarray(tr["parton_pdgId"]))
        pooled = {g: float(np.exp(ytr[m, 3]).mean()) for g, m in gm.items()}
        # pooled within the fiducial eta acceptance too (|eta| < 2.4), for reference
        eta = np.abs(np.asarray(tr["parton_eta"], dtype=float))
        pooled_eta = {g: float(np.exp(ytr[m & (eta < 2.4), 3]).mean()) for g, m in gm.items()}
        fid = closure_stats(a["y"]["test"], np.asarray(te["parton_pdgId"]), np.asarray(te["parton_pt"], dtype=float),
                            np.asarray(te["parton_eta"], dtype=float), np.asarray(te["pt_hat"], dtype=float))
        res[s] = dict(fiducial_truth=fid["mass_frac_ratio_g_uds"], pooled_train=pooled["g"] / pooled["uds"],
                      pooled_train_abs_eta_lt_2p4=pooled_eta["g"] / pooled_eta["uds"],
                      model_flavour_binned=clo["runs"]["coupling:flavour-binned OT"][str(s)]["mass_frac_ratio_g_uds"],
                      model_independent=clo["runs"]["coupling:independent"][str(s)]["mass_frac_ratio_g_uds"])
    P = OUT / "physics" / "flavot_overshoot.json"
    write_json(P, dict(definition=("ratio = <m/pT>_g / <m/pT>_uds; (a) fiducial test jets (closure definition); "
                                   "(b) all training jets of the flavour group, pooled over 50-1000 GeV"),
                       per_seed={str(k): v for k, v in res.items()}))
    for key in ("fiducial_truth", "pooled_train", "pooled_train_abs_eta_lt_2p4", "model_flavour_binned", "model_independent"):
        vals = {s: res[s][key] for s in SEEDS}
        numbers.add(f"R11.g_uds_mass_ratio.{key}", float(np.mean(list(vals.values()))),
                    sd=float(np.std(list(vals.values()), ddof=1)), n_seeds=3, per_seed=vals, item="flavot_overshoot",
                    unit="ratio", sources=[src(P, f"per_seed.<s>.{key}")])


def _choose_pt_edges(per_seed_frames) -> list:
    """Merge PT_EDGES bins from low pT until every |eta| cell has >= MIN_PER_CELL jets of every
    flavour group in every seed."""
    from common.settings import PT_EDGES

    cand = list(PT_EDGES)
    edges = [cand[0]]
    lo = cand[0]

    def ok(lo, hi):
        for pt, eta, grp in per_seed_frames:
            sel_pt = (pt >= lo) & (pt < hi)
            for e0, e1 in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
                sel = sel_pt & (eta >= e0) & (eta < e1)
                if any((sel & m).sum() < MIN_PER_CELL for m in grp.values()):
                    return False
        return True

    for hi in cand[1:]:
        if ok(lo, hi):
            edges.append(hi)
            lo = hi
    if len(edges) == 1:
        edges.append(cand[-1])
    elif edges[-1] != cand[-1]:
        edges[-1] = cand[-1]  # fold the short remainder into the last bin
    return [float(e) for e in edges]


def _map(pt, eta, grp, y, pt_edges) -> list:
    cells = []
    for i in range(len(pt_edges) - 1):
        for j in range(len(ETA_EDGES) - 1):
            sel = (pt >= pt_edges[i]) & (pt < pt_edges[i + 1]) & (eta >= ETA_EDGES[j]) & (eta < ETA_EDGES[j + 1])
            n_tot = int(sel.sum())
            fl = {}
            for g, m in grp.items():
                s = sel & m
                yy = y[s]
                fl[g] = dict(count=int(s.sum()), p_flavour=float(s.sum() / n_tot) if n_tot else None,
                             mean_log_pt_resp=float(yy[:, 0].mean()), median_log_pt_resp=float(np.median(yy[:, 0])),
                             mean_log_mass_frac=float(yy[:, 3].mean()), mean_mass_frac=float(np.exp(yy[:, 3]).mean()))
            cells.append(dict(pt_lo=pt_edges[i], pt_hi=pt_edges[i + 1], abs_eta_lo=ETA_EDGES[j],
                              abs_eta_hi=ETA_EDGES[j + 1], n=n_tot, flavours=fl))
    return cells


def item_flavour_maps(numbers: Numbers) -> None:
    numbers.clear_item("flavour_maps")
    frames, raw = [], {}
    for s in SEEDS:
        a = arrays(s)
        te = a["df"]["test"]
        pt = np.asarray(te["parton_pt"], dtype=float)
        eta = np.abs(np.asarray(te["parton_eta"], dtype=float))
        grp = _group_masks(np.asarray(te["parton_pdgId"]))
        raw[s] = (pt, eta, grp, a["y"]["test"], np.asarray(te["global_match_id"], dtype=np.int64))
        frames.append((pt, eta, grp))
    pt_edges = _choose_pt_edges(frames)
    per_seed = {str(s): _map(*raw[s][:4], pt_edges) for s in SEEDS}
    # pooled: the union of the three test sets, each jet once
    ids = np.concatenate([raw[s][4] for s in SEEDS])
    _, first = np.unique(ids, return_index=True)
    cat = lambda k: np.concatenate([raw[s][k] for s in SEEDS])[first]  # noqa: E731
    grp_pooled = {g: np.concatenate([raw[s][2][g] for s in SEEDS])[first] for g in GROUPS}
    pooled = _map(cat(0), cat(1), grp_pooled, np.concatenate([raw[s][3] for s in SEEDS])[first], pt_edges)
    P = OUT / "data" / "qcd_flavour_response_map.json"
    write_json(P, dict(
        generated_by="Experiments/run_analysis.py --item flavour_maps",
        definition=("QCD test truth (recid 63168, flat p-hat_T, unweighted); bins in p_T^parton [GeV] x |eta_parton|; "
                    "edges merged from settings.PT_EDGES until every cell has >= 500 jets of each flavour group "
                    "(uds, c, b, g) in every seed's test split. Per cell and group: count, p(flavour | cell) "
                    "(unweighted), mean and median log pT response y0 = ln(pT_jet/pT_parton), mean log mass "
                    "fraction y3 = ln(m_jet/pT_jet) and mean m_jet/pT_jet. 'pooled' = the union of the three "
                    "seeds' test sets, each jet once."),
        pt_edges=pt_edges, abs_eta_edges=ETA_EDGES, min_per_cell=MIN_PER_CELL,
        per_seed=per_seed, pooled=dict(n_jets=int(len(first)), cells=pooled)))
    numbers.add("MAPS.n_cells", len(pooled), item="flavour_maps", unit="cells", sources=[src(P, "pooled.cells")],
                pt_edges=pt_edges, abs_eta_edges=ETA_EDGES)
    numbers.add("MAPS.min_count_per_flavour_cell", min(c["flavours"][g]["count"] for cells in per_seed.values()
                                                        for c in cells for g in GROUPS),
                item="flavour_maps", unit="jets", sources=[src(P, "per_seed.<s>[].flavours.<g>.count")])
