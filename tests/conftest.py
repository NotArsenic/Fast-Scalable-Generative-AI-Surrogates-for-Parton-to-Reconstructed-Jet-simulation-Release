import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts"
PY = sys.executable


def child_env(**extra) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", WANDB_MODE="disabled", MPLBACKEND="Agg")
    env.pop("SMOKE", None)
    env.update(extra)
    return env


def run_python(code: str, paths=(), env=None, timeout=1800) -> str:
    """Run ``code`` in a fresh interpreter from the repository root with ``paths`` first on sys.path. The CFM and
    MDN directories define modules with the same names, so each model family needs its own process."""
    prelude = "import sys\nsys.path[:0] = " + repr([str(REPO / p) for p in paths]) + "\n"
    r = subprocess.run([PY, "-c", prelude + code], cwd=REPO, env=env or child_env(), capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode != 0:
        raise AssertionError(f"exit {r.returncode}\n--- stdout\n{r.stdout[-4000:]}\n--- stderr\n{r.stderr[-4000:]}")
    return r.stdout


def last_json(stdout: str):
    return json.loads(stdout.strip().splitlines()[-1])


@pytest.fixture(scope="session")
def artifact_root():
    """A throwaway ARTIFACT_ROOT inside the repository: the released runs, registry, configs and log are linked from
    artifacts/, Results/ is empty apart from links to the released study-level JSON. Analysis items write their
    outputs here, so the tracked files under artifacts/ are never touched."""
    if not (ART / "Surrogates" / "Output").is_dir():
        pytest.skip("artifacts/ is not present")
    name = f".pytest_root_{uuid.uuid4().hex[:8]}"
    root = REPO / name
    (root / "Surrogates").mkdir(parents=True)
    (root / "Surrogates" / "Output").symlink_to(ART / "Surrogates" / "Output", target_is_directory=True)
    (root / "logs").symlink_to(ART / "logs", target_is_directory=True)
    res = root / "Results"
    (res / "analysis").mkdir(parents=True)
    for p in (ART / "Results").iterdir():
        if p.name not in ("analysis", "variants"):
            (res / p.name).symlink_to(p, target_is_directory=p.is_dir())
    yield name
    shutil.rmtree(root)
