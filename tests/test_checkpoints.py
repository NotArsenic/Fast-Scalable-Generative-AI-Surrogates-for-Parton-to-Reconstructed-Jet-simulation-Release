"""The released checkpoints: contents, parameter counts of the paper's tables, best-validation epochs, and sampling
through the public API (CPU)."""
import json

import numpy as np
import pytest
import torch

from conftest import ART, last_json, run_python

OUTPUT = ART / "Surrogates" / "Output"
RUNS = sorted(OUTPUT.glob("*/Experiments/*/seed_*"))
KEYS = {"model_state_dict", "config", "stats", "noise_loc", "noise_scale", "epoch", "step", "best_val_loss", "best_val_nll"}

# parameter counts of the backbone table, by run tag
N_PARAMS = {
    ("CFM", "b16384"): 1_429_764, ("CFM", "swiglu_ln_w360"): 1_448_548, ("CFM", "swiglu_w360"): 1_448_548,
    ("CFM", "adaln_w176"): 1_451_236, ("CFM", "adaln_swiglu_w154"): 1_404_244,
    ("CFM", "adaln_swiglu_bypass_w154"): 1_427_960, ("CFM", "squeeze_w168"): 1_401_724,
    ("MDN", "b16384"): 1_950_328, ("MDN", "swiglu_w392"): 1_933_072, ("MDN", "squeeze_w216"): 1_984_680,
}


def _tag(run_dir):
    return run_dir.name.split("_", 2)[2]


def test_all_runs_present():
    if not RUNS:
        pytest.skip("artifacts/ is not present")
    fams = [r.relative_to(OUTPUT).parts[0] for r in RUNS]
    assert len(RUNS) == 48 and fams.count("CFM") == 39 and fams.count("MDN") == 9


@pytest.mark.parametrize("run_dir", RUNS, ids=lambda d: str(d.relative_to(OUTPUT)))
def test_checkpoint_contents(run_dir):
    ck = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    assert set(ck) <= KEYS and "optimizer_state_dict" not in ck
    m = json.loads((run_dir / "metrics.json").read_text())
    fam = run_dir.relative_to(OUTPUT).parts[0]
    assert ck["config"]["n_params"] == m["model_settings"]["n_params"] == N_PARAMS.get((fam, _tag(run_dir)), N_PARAMS[(fam, "b16384")])
    # the checkpoint is the epoch with the lowest validation loss
    val = json.loads((run_dir / "losses.json").read_text())["val_losses"]
    assert ck["epoch"] == int(np.argmin(val))
    assert ck["stats"]["input_dim"] == 26 and ck["stats"]["target_names"] == ["log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac"]


SAMPLE = """
import json
import numpy as np, polars as pl, torch
from pathlib import Path
from inference import load_checkpoint, generate_jets, _build_conditioner_from_kinematics
from common.features import eng_conditioner
torch.manual_seed(0)
out = {}
pt, eta, phi = np.array([60., 250., 900.]), np.array([0.3, -1.4, 2.1]), np.array([0.5, -2.0, 3.0])
pdg, nti = np.array([21, 2, 5]), np.array([18., 25., 40.])
n_params = {}
for d in sorted(Path("artifacts/Surrogates/Output/FAMILY/Experiments").glob("*/seed_*")):
    model, stats, ck = load_checkpoint(d / "best_model.pt", device="cpu")
    n_params[d.parent.name + "/" + d.name] = [sum(p.numel() for p in model.parameters()), ck["config"]["n_params"]]
    if not d.name.startswith("seed_1_"):
        continue
    c = _build_conditioner_from_kinematics(pt, eta, phi, pdg, nti, stats, "cpu").numpy()
    df = pl.DataFrame({"parton_pt": pt, "parton_eta": eta, "parton_phi": phi, "parton_pdgId": pdg, "pileup_nTrueInt": nti})
    X = eng_conditioner(df, source_prefix="parton", stats=stats)[0]
    kw = dict(n_steps=10) if "FAMILY" == "CFM" else {}
    jets = generate_jets(model, pt, eta, phi, np.zeros(3), pdg, stats, device="cpu", n_samples=4, **kw)
    out[d.name + "/" + d.parent.name] = dict(
        conditioner_matches=bool(np.allclose(c, X, atol=1e-5)),
        shapes=sorted({tuple(v.shape) for v in jets.values()}),
        finite=bool(all(np.isfinite(v).all() for v in jets.values())),
        min_pt=float(jets["jet_pt"].min()),
        max_dr=float(np.max(np.hypot(jets["jet_eta"] - eta[:, None], (jets["jet_phi"] - phi[:, None] + np.pi) % (2 * np.pi) - np.pi))))
print(json.dumps(dict(samples=out, n_params=n_params)))
"""


@pytest.mark.parametrize("family", ["CFM", "MDN"])
def test_generate_jets(family):
    if not (OUTPUT / family).is_dir():
        pytest.skip("artifacts/ is not present")
    out = last_json(run_python(SAMPLE.replace("FAMILY", family), paths=(f"Surrogates/{family}", "Surrogates")))
    assert len(out["n_params"]) == (39 if family == "CFM" else 9)
    for name, (built, stored) in out["n_params"].items():
        assert built == stored, name  # the network rebuilt from the checkpoint config has the recorded size
    res = out["samples"]
    assert len(res) == (15 if family == "CFM" else 3)  # one seed-1 run per config
    for name, r in res.items():
        assert r["conditioner_matches"], name
        assert r["shapes"] == [[3, 4]] and r["finite"] and r["min_pt"] > 0, name
        assert r["max_dr"] <= 0.2 + 1e-6, name  # reconstruct_jet clamps the residual to the matching disk
