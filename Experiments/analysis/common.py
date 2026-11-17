"""
Shared pieces of the analysis: output locations, the numbers store, the
run catalogue, the paired-seed statistics and the per-seed data splits.

Every reported number is one entry of Results/analysis/numbers.json:

    {"id", "value", "sd", "n_seeds", "t", "p", "ci95_halfwidth", "per_seed",
     "scale", "unit", "sources": [{"file", "key", "seed"}], "n_events", "m",
     "solver_steps", "code_commit", "note", "item"}

``value`` is in natural units; ``scale`` is only the factor a table prints it
with. ``code_commit`` is the commit of this code; ``sources`` name the
artifacts (repo-relative file and JSON key path) the value was read from.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Surrogates", REPO / "Experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import paths as _paths  # noqa: E402
from common.provenance import write_json  # noqa: E402

OUT = _paths.RESULTS / "analysis"
CACHE = OUT / "cache"  # bulky intermediates
NUMBERS = OUT / "numbers.json"
SEEDS = (1, 2, 3)


def rel(p) -> str:
    return _paths.rel(p)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def code_commit() -> str:
    """HEAD of the checkout this code runs from, with ``+dirty`` if a tracked file is modified."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO,
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=REPO, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"
    return sha + ("+dirty" if dirty else "")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=REPO,
                                   stderr=subprocess.STDOUT).decode()


def load_json(path) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# The numbers store
# ---------------------------------------------------------------------------


def _clean(v):
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, (np.integer,)):
        v = int(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


class Numbers:
    """numbers.json: one entry per id. Re-running an item replaces that item's entries."""

    def __init__(self, path: Path = NUMBERS):
        self.path = path
        self.touched = set()  # items this process (re)wrote; save() merges, so concurrent items don't clobber
        self.entries = {}
        if path.exists():
            for e in load_json(path).get("numbers", []):
                self.entries[e["id"]] = e

    def clear_item(self, item: str) -> None:
        self.touched.add(item)
        self.entries = {k: e for k, e in self.entries.items() if e.get("item") != item}

    def add(self, id: str, value, *, item: str, unit: str = "", scale: float = 1.0, sd=None,
            n_seeds=None, t=None, p=None, ci95_halfwidth=None, per_seed=None, sources=(),
            n_events=None, m=None, solver_steps=None, note: str = "", **extra) -> dict:
        if id in self.entries and self.entries[id].get("item") != item:
            raise ValueError(f"number id {id!r} already belongs to item {self.entries[id].get('item')!r}")
        self.touched.add(item)
        e = dict(
            id=id, value=_clean(value), sd=_clean(sd), n_seeds=n_seeds, t=_clean(t), p=_clean(p),
            ci95_halfwidth=_clean(ci95_halfwidth),
            per_seed=None if per_seed is None else {str(k): _clean(v) for k, v in per_seed.items()},
            scale=scale, unit=unit, sources=list(sources), n_events=n_events, m=m,
            solver_steps=solver_steps, code_commit=code_commit(), note=note, item=item,
        )
        e.update({k: _clean(v) if not isinstance(v, (dict, list)) else v for k, v in extra.items()})
        self.entries[id] = e
        return e

    def get(self, id: str) -> dict:
        return self.entries[id]

    def save(self) -> None:
        if self.path.exists():  # merge: keep entries other processes wrote for items this one did not touch
            on_disk = {e["id"]: e for e in load_json(self.path).get("numbers", [])}
            mine = {k: e for k, e in self.entries.items() if e.get("item") in self.touched}
            self.entries = {k: e for k, e in on_disk.items() if e.get("item") not in self.touched}
            self.entries.update(mine)
        write_json(self.path, dict(
            generated_by="Experiments/run_analysis.py",
            schema="id, value, sd, n_seeds, t, p, ci95_halfwidth, per_seed, scale, unit, sources, "
                   "n_events, m, solver_steps, code_commit, note, item",
            conventions=("± and sd are the seed SD (ddof = 1), never a standard error. Paired means "
                         "same seed (so the same data split): value = mean of the per-seed differences, "
                         "t = value / (sd / sqrt(n)), df = n - 1, two-sided p, "
                         "ci95_halfwidth = t_0.975,df * sd / sqrt(n). Single-seed entries have no sd, t or p."),
            numbers=[self.entries[k] for k in sorted(self.entries)],
        ), allow_nan=False)


def src(path, key: str, seed=None) -> dict:
    d = {"file": rel(path), "key": key}
    if seed is not None:
        d["seed"] = int(seed)
    return d


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def seed_stat(values) -> dict:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return dict(mean=float(a.mean()) if a.size else None,
                sd=float(a.std(ddof=1)) if a.size > 1 else None, n=int(a.size))


def paired(diffs) -> dict:
    """Mean of per-seed differences with its t, two-sided p and 95% CI half-width (df = n - 1)."""
    from scipy import stats as st

    d = np.asarray(diffs, dtype=float)
    n = d.size
    out = dict(value=float(d.mean()) if n else None, sd=None, n=n, t=None, p=None, ci95_halfwidth=None)
    if n > 1:
        sd = float(d.std(ddof=1))
        out["sd"] = sd
        se = sd / math.sqrt(n)
        tq = float(st.t.ppf(0.975, n - 1))
        out["ci95_halfwidth"] = tq * se
        if se > 0:
            out["t"] = out["value"] / se
            out["p"] = float(2 * st.t.sf(abs(out["t"]), n - 1))
    return out


T975 = {2: 4.302652729911275}  # df -> t_0.975 (for captions; computed values use scipy)


# ---------------------------------------------------------------------------
# Run catalogue
# ---------------------------------------------------------------------------

BASE_CONFIG = _paths.CONFIGS / "base.json"
# The un-normalised CFM SwiGLU (did not train): its config was replaced by
# swiglu_ln_w360; its resolved config is kept under its hash.
SWIGLU_NO_LN_HASH = "a3d51d314442f197"


def _registry():
    from run_experiment import load_registry

    return load_registry()


@lru_cache(maxsize=None)
def catalogue() -> tuple:
    """Every variant of the study: dicts with study, family, label, display names,
    config, config_hash, merged config and {seed: run_dir}. Built exactly as
    compare_variants.py builds its studies (same labels and order), plus the
    un-normalised CFM SwiGLU runs (did not train)."""
    import compare_variants as cv
    from run_experiment import identity_hash, resolve_config, run_dir_for

    out = []
    for spec in cv.study_specs():
        for i, cfg in enumerate([spec["baseline"]] + spec["variants"]):
            model, stage, seeds, merged = resolve_config(cfg, data=os.environ.get("DATA"))
            h = identity_hash(merged, model, stage)
            runs = {s: run_dir_for(model, stage, merged, s) for s in seeds}
            runs = {s: d for s, d in runs.items() if (d / "metrics.json").exists()}
            first = load_json(runs[min(runs)] / "metrics.json")
            label = spec["axis"](first.get("model_settings", {}))
            out.append(dict(study=spec["key"], family=model, is_baseline=(i == 0), label=label,
                            md=cv.DISPLAY.get(label, (label,))[0], config=rel(cfg), config_hash=h,
                            merged=merged, runs=runs))
    # un-normalised CFM SwiGLU
    resolved = _paths.RESOLVED_CONFIGS / f"{SWIGLU_NO_LN_HASH}.json"
    if resolved.exists():
        merged = load_json(resolved)
        merged = {k: v for k, v in merged.items() if not k.startswith("wandb_")}
        h = identity_hash({k: v for k, v in merged.items() if k != "stage"}, "fm", merged["stage"])
        runs = {s: run_dir_for("fm", merged["stage"], merged, s) for s in SEEDS}
        runs = {s: d for s, d in runs.items() if (d / "metrics.json").exists()}
        out.append(dict(study="backbone_cfm_untrained", family="fm", is_baseline=False,
                        label="SwiGLU (no LN)", md="SwiGLU without LayerNorm", config=None,
                        resolved_config=rel(resolved), config_hash=h, merged=merged, runs=runs))
    return tuple(out)


def variant(study: str, label: str) -> dict:
    for v in catalogue():
        if v["study"] == study and v["label"] == label:
            return v
    raise KeyError((study, label))


def baseline_of(v: dict) -> dict:
    study = "backbone_cfm" if v["study"] == "backbone_cfm_untrained" else v["study"]
    return next(w for w in catalogue() if w["study"] == study and w["is_baseline"])


def metrics(run_dir: Path) -> dict:
    return _metrics_cached(str(run_dir))


@lru_cache(maxsize=None)
def _metrics_cached(run_dir: str) -> dict:
    return load_json(Path(run_dir) / "metrics.json")


@lru_cache(maxsize=None)
def losses(run_dir: Path) -> dict:
    return load_json(Path(run_dir) / "losses.json")


def get_key(d: dict, key: str):
    """``a/b`` walks nested dicts (``hep_metrics/fpd_joint``); plain keys are looked up directly."""
    if key in d:
        return d[key]
    cur = d
    for part in key.split("/"):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------
# Data: the per-seed splits exactly as prepare_datasets builds them
# ---------------------------------------------------------------------------


LEAN_COLUMNS = ["global_match_id", "event", "run", "luminosityBlock", "pt_hat", "generator_weight",
                "pileup_nTrueInt", "jet_pt", "jet_eta", "jet_phi", "jet_mass", "has_genjet_match",
                "genjet_mass", "parton_pt", "parton_eta", "parton_phi", "parton_pdgId", "delta_R"]


@lru_cache(maxsize=1)
def filtered_frame():
    """common.dataset.load_parquet's filters (parton pT window, then the genjet-mass drop), on the
    columns the analysis needs only (the full frame needs ~17 GB)."""
    import polars as pl

    from common.settings import DATA_PATH, PT_MAX, PT_MIN

    df = pl.read_parquet(str(REPO / DATA_PATH), columns=LEAN_COLUMNS)
    df = df.filter(pl.col("parton_pt") >= PT_MIN).filter(pl.col("parton_pt") < PT_MAX)
    bad = df["has_genjet_match"].cast(pl.Boolean) & (df["genjet_mass"] <= 0)
    return df.filter(~bad)


@lru_cache(maxsize=1)
def split(seed: int):
    """(train, val, test) polars frames of one seed, row order as in evaluation."""
    from common.dataset import split_by_event

    return split_by_event(filtered_frame(), val_frac=0.1, test_frac=0.1, seed=seed)


@lru_cache(maxsize=1)
def arrays(seed: int) -> dict:
    """prepare_datasets' conditioner X and targets y per split (train-split standardisation), plus the
    raw frames: {"X": {split: ndarray}, "y": {...}, "df": {...}, "stats": cond stats}."""
    from common.features import eng_conditioner, eng_targets

    tr, va, te = split(seed)
    frames = {"train": tr, "val": va, "test": te}
    Xtr, _, stats = eng_conditioner(tr, source_prefix="parton")
    X = {"train": Xtr}
    for k in ("val", "test"):
        X[k] = eng_conditioner(frames[k], source_prefix="parton", stats=stats)[0]
    y = {k: eng_targets(f, source_prefix="parton", target_prefix="jet")[0] for k, f in frames.items()}
    return dict(X=X, y=y, df=frames, stats=stats)


class LeanDataset:
    """The .X/.y tensors interface of common.dataset.JetDataset, over the lean arrays."""

    def __init__(self, X, y):
        import torch

        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)

    def __len__(self):
        return len(self.y)


def lean_datasets(seed: int):
    """(datasets, raw) shaped like prepare_datasets' (datasets, _, raw_splits)."""
    a = arrays(seed)
    return {k: LeanDataset(a["X"][k], a["y"][k]) for k in a["X"]}, a["df"]
