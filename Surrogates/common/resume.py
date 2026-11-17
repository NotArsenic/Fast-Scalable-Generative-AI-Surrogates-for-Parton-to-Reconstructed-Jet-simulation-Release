"""
Epoch-level crash recovery for training.

After every epoch, train.py writes <run_dir>/last.pt: model, optimizer,
scheduler and scaler state, the loss histories and every RNG state (torch, CUDA,
numpy, python). When a run dies (power cut, crash, kill), launching the same run
again (same config hash, seed and epoch budget) resumes at the next epoch and
continues bit-identically to an uninterrupted run. last.pt is removed once
training finishes.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch

LAST = "last.pt"
# Test hook: raise right after last.pt of this 1-based epoch is written.
CRASH_ENV = "TEST_CRASH_AFTER_EPOCH"


def rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def identity(config_hash, seed: int, epochs: int) -> dict:
    return {"config_hash": config_hash, "seed": seed, "epochs": epochs}


def save_last(save_dir: str, state: dict) -> None:
    """Atomically write last.pt (a crash mid-write leaves the previous one intact)."""
    atomic_torch_save(state, os.path.join(save_dir, LAST))


def load_last(save_dir: str, ident: dict):
    """Return the saved state of this run, or None. A last.pt of another run is an error."""
    path = os.path.join(save_dir, LAST)
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("identity") != ident:
        raise SystemExit(
            f"[resume] {Path(save_dir).name}/{LAST} belongs to a different run "
            f"({state.get('identity')} != {ident}); refusing to overwrite it"
        )
    return state


def atomic_torch_save(obj, path: str) -> None:
    """torch.save through a temporary file, so a crash never leaves a truncated checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def clear_last(save_dir: str) -> None:
    path = os.path.join(save_dir, LAST)
    if os.path.exists(path):
        os.remove(path)


def maybe_simulate_crash(epoch: int) -> None:
    """Test hook only: see CRASH_ENV."""
    if os.environ.get(CRASH_ENV) == str(epoch + 1):
        raise SystemExit(f"[resume] simulated crash after epoch {epoch + 1} ({CRASH_ENV})")
