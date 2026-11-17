"""
GPU evaluation passes over existing checkpoints (no training). Each checkpoint
runs in its own process (one model family per process).

eval_samples: re-draw every run's evaluation samples (common.eval_samples) into
<run_dir>/eval_samples.{npz,json}; skipped when current.
"""

from __future__ import annotations

import os
import subprocess
import sys

from .common import REPO, Numbers, catalogue, rel

PY = sys.executable
WORKER = {"fm": "Surrogates/CFM/eval_samples.py", "mdn": "Surrogates/MDN/eval_samples.py"}


def unique_runs(include_untrained: bool = False):
    """(variant, seed, run_dir) once per run directory, MDN first (fast)."""
    seen, out = set(), []
    for v in sorted(catalogue(), key=lambda v: v["family"] != "mdn"):
        if v["study"] == "backbone_cfm_untrained" and not include_untrained:
            continue
        for seed, run_dir in sorted(v["runs"].items()):
            if run_dir not in seen:
                seen.add(run_dir)
                out.append((v, seed, run_dir))
    return out


def item_eval_samples(numbers: Numbers) -> None:
    for v, seed, run_dir in unique_runs():
        cmd = [PY, WORKER[v["family"]], "--checkpoint", rel(run_dir / "best_model.pt"),
               "--data", v["merged"]["data"], "--seed", str(seed), "--out", rel(run_dir / "eval_samples")]
        print(f"[eval_samples] {v['md']} seed {seed}: $ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
        os.sync()  # a crash must not leave a renamed-but-unwritten sample file behind
