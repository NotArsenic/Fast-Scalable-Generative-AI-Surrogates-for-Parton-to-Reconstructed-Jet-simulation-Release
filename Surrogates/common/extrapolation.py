"""
Inputs and outputs of the out-of-range p_T^parton evaluation (Experiments/analysis/extrapolation.py).

The analysis code writes a frame of parton-jet pairs (lean columns plus ``slice``); ``{CFM,MDN}/eval_extrapolation.py``
(one model family per process) builds the conditioner with the checkpoint's own train-split standardisation, draws
``n_samples`` samples per jet (seed + EVAL_EXTRAP) and writes ``<out>.npz`` (``samples``: (n, n_samples, 4)) and
``<out>.json`` (provenance). No training.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import paths as _paths
from .features import eng_conditioner
from .provenance import write_json


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def conditioner(frame_path, stats: dict) -> np.ndarray:
    """The checkpoint's conditioner for every row of the frame (train-split standardisation from ``stats``)."""
    import polars as pl

    df = pl.read_parquet(str(frame_path))
    X, _, _ = eng_conditioner(df, source_prefix=stats.get("source_prefix", "parton"), stats=stats,
                              flavour_col=stats.get("flavour_col"), blocks=stats.get("conditioner_blocks"))
    return X.astype(np.float32)


def current(out: Path, checkpoint_sha: str, frame_sha: str, n_samples: int) -> bool:
    meta = out.with_suffix(".json")
    if not (meta.exists() and out.with_suffix(".npz").exists()):
        return False
    m = json.loads(meta.read_text())
    return (m.get("checkpoint_sha256"), m.get("frame_sha256"), m.get("n_samples")) == (checkpoint_sha, frame_sha, n_samples)


def write(out: Path, samples: np.ndarray, meta: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, samples=samples.astype(np.float32))
    tmp.replace(out.with_suffix(".npz"))
    write_json(out.with_suffix(".json"), meta)


def load(out: Path) -> dict:
    out = Path(out)
    return dict(samples=np.load(out.with_suffix(".npz"))["samples"], meta=json.loads(out.with_suffix(".json").read_text()))


def rel(p) -> str:
    return _paths.rel(Path(p))
