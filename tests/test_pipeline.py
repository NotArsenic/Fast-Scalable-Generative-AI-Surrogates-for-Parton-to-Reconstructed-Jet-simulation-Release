"""End-to-end smoke run of both baselines (train one epoch, evaluate, write metrics.json) through run_experiment.py,
on the event-hash sample that Scripts/make_smoke_data.py writes. Skipped when that sample is missing."""
import json
import shutil
import subprocess
import uuid

import pytest

from conftest import PY, REPO, child_env

SMOKE_DATA = "Smoke/Data/dataset/smoke.parquet"
pytestmark = pytest.mark.skipif(not (REPO / SMOKE_DATA).exists(), reason=f"{SMOKE_DATA} missing (Scripts/make_smoke_data.py)")


@pytest.mark.parametrize("config,family", [("Experiments/configs/baseline/mdn_parton2reco_b16384.json", "MDN"),
                                           ("Experiments/configs/baseline/fm_parton2reco_b16384.json", "CFM")])
def test_smoke_run(config, family):
    root = f"Smoke/_pytest_{uuid.uuid4().hex[:8]}"
    env = child_env(SMOKE="1", ARTIFACT_ROOT=root, DATA=SMOKE_DATA)
    try:
        r = subprocess.run([PY, "Experiments/run_experiment.py", config, "--seeds", "1"], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=3600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        run = REPO / root / "Surrogates" / "Output" / family / "Experiments" / "baseline" / "seed_1_b16384"
        m = json.loads((run / "metrics.json").read_text())
        for k in ("crps_ratio_log_pT_resp", "crps_ratio_log_mass_frac", "w1_log_pT_resp", "hdr_max_deviation"):
            assert m.get(k) is not None, k
        assert 0 < m["crps_ratio_log_pT_resp"] < 2 and m["model_settings"]["n_params"] > 0
        assert (run / "best_model.pt").exists() and not (run / "last.pt").exists()
    finally:
        shutil.rmtree(REPO / root, ignore_errors=True)
