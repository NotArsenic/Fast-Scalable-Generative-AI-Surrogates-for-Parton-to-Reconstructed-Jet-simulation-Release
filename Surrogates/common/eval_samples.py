"""
Saved evaluation samples: the draws ``main.evaluate_model`` makes, re-drawn from
a checkpoint with the same seeds, events and batching, and written to disk so
post-hoc analyses (per-event CRPS, flavour closure, binned skill) work from the
exact samples behind ``metrics.json``.

``{CFM,MDN}/eval_samples.py`` (one model family per process) produce
``<out>.npz`` (``single``: one sample per test jet, seed + EVAL_SINGLE;
``multi``: the CRPS ensemble on the first CRPS_EVAL_EVENTS test jets, seed +
EVAL_MULTI) and ``<out>.json`` (provenance and ``reproduction``, the largest
difference to the metrics.json values recomputed from these samples).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import TARGET_NAMES
from .metrics import compute_crps, compute_wasserstein, crps_unconditional_floor, physics_closure_checks

FORMAT = 1


def reproduction(metrics: dict, y_test: np.ndarray, single: np.ndarray, multi: np.ndarray, df_test) -> dict:
    """Recompute CRPS/floor, W1 and the closure keys from the samples and compare with metrics.json."""
    n_multi = multi.shape[0]
    floor = crps_unconditional_floor(y_test[:n_multi], n_samples=multi.shape[1])
    crps = compute_crps(y_test[:n_multi], multi)
    mine = {f"crps_ratio_{t}": crps[f"crps_{t}"] / floor[f"crps_floor_{t}"] for t in TARGET_NAMES}
    mine.update(compute_wasserstein(y_test, single))
    pdg = np.abs(np.asarray(df_test["parton_pdgId"], dtype=np.int32))
    mine.update(physics_closure_checks(
        y_test, single,
        np.asarray(df_test["parton_pt"], dtype=np.float64),
        np.asarray(df_test["parton_eta"], dtype=np.float64),
        np.asarray(df_test["parton_phi"], dtype=np.float64),
        pdg,
        pt_hat=np.asarray(df_test["pt_hat"], dtype=np.float64) if "pt_hat" in df_test.columns else None,
    ))
    diffs = {k: abs(float(v) - float(metrics[k])) for k, v in mine.items()
             if k in metrics and isinstance(metrics[k], (int, float)) and metrics[k] is not None}
    worst = max(diffs, key=diffs.get) if diffs else None
    return dict(n_keys=len(diffs), max_abs_diff=diffs[worst] if worst else None, worst_key=worst)


def write(out: Path, single: np.ndarray, multi: np.ndarray, meta: dict) -> None:
    from .provenance import write_json

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, single=single.astype(np.float32), multi=multi.astype(np.float32))
    tmp.replace(out.with_suffix(".npz"))
    write_json(out.with_suffix(".json"), dict(meta, format=FORMAT))


def current(out: Path, checkpoint_sha: str) -> bool:
    out = Path(out)
    j, z = out.with_suffix(".json"), out.with_suffix(".npz")
    if not (j.exists() and z.exists()):
        return False
    meta = json.loads(j.read_text())
    return meta.get("checkpoint_sha256") == checkpoint_sha and meta.get("format") == FORMAT


def load(out: Path) -> dict:
    out = Path(out)
    z = np.load(out.with_suffix(".npz"))
    return dict(single=z["single"], multi=z["multi"], meta=json.loads(out.with_suffix(".json").read_text()))
