"""The paper's numbers that follow from the released runs alone (no dataset, no evaluation samples), recomputed with
the analysis code and compared at the precision the paper prints them."""
import json

import pytest

from conftest import ART, child_env, last_json, run_python

COMPUTE = """
import json
import run_analysis
run_analysis.main(["--item", "census_runs", "--item", "d1", "--item", "d2", "--item", "d4", "--item", "ll"])
from analysis import derived
from analysis.common import NUMBERS, OUT, Numbers, load_json
n = Numbers()
n.clear_item("derived")
for f in (derived._abs, derived._available_skill, derived._train_minutes, derived._hdr_matched):
    f(n)
n.save()
N = {e["id"]: e for e in load_json(NUMBERS)["numbers"]}
print(json.dumps(N))
"""


@pytest.fixture(scope="module")
def N(artifact_root):
    return last_json(run_python(COMPUTE, paths=("Experiments", "Surrogates"), env=child_env(ARTIFACT_ROOT=artifact_root)))


@pytest.fixture(scope="module")
def timing():
    return json.loads((ART / "Results" / "timing" / "timing.json").read_text())


def near(x, want, d):
    """x printed with d decimals reads as want (or as its last-digit neighbour when x sits on a rounding edge)."""
    return abs(x - want) <= 0.5 * 10 ** -d + 1e-9 * max(1.0, abs(want))


def check(N, id_, value, d, scale=1.0, sd=None, t=None):
    e = N[id_]
    assert near(e["value"] * scale, value, d), (id_, e["value"] * scale, value)
    if sd is not None:
        assert near(e["sd"] * scale, sd, d), (id_, "sd", e["sd"] * scale, sd)
    if t is not None:
        assert near(e["t"], t, 1), (id_, "t", e["t"], t)


F = "mdn.MLP_vs_cfm.MLP"
TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")


def test_families_table(N):
    # CRPS/floor per target: CFM MLP, MDN MLP, MDN - CFM (x10^3, t), CI/skill (%)
    rows = {"log_pT_resp": ((0.9647, 0.0020), (0.9640, 0.0009), (-0.74, 1.54, -0.8), 10.8),
            "delta_eta": ((0.9787, 0.0008), (0.9792, 0.0005), (0.47, 1.19, 0.7), 13.8),
            "delta_phi": ((0.9877, 0.0007), (0.9879, 0.0008), (0.19, 0.25, 1.3), 5.0),
            "log_mass_frac": ((0.7141, 0.0021), (0.7142, 0.0022), (0.06, 0.42, 0.3), 0.4)}
    for t, (cfm, mdn, diff, ci) in rows.items():
        check(N, f"ABS.backbone_cfm.MLP.crps_ratio_{t}", *cfm[:1], 4, sd=cfm[1])
        check(N, f"ABS.backbone_mdn.MLP.crps_ratio_{t}", *mdn[:1], 4, sd=mdn[1])
        check(N, f"D4.crps_ratio.{t}.{F}", diff[0], 2, 1e3, sd=diff[1], t=diff[2])
        assert near(N[f"D4.crps_ratio.{t}.{F}"]["ci95_pct_of_available_skill"], ci, 1), t
    # two-sample metrics: (key, scale, decimals, CFM, MDN, difference with t)
    for key, row, sc, d, cfm, mdn, diff in (
            ("w1_log_pT_resp", "w1.log_pT_resp", 1e3, 2, (0.63, 0.15), (3.38, 0.72), (2.75, 0.60, 8.0)),
            ("w1_log_mass_frac", "w1.log_mass_frac", 1e3, 2, (0.73, 0.15), (3.56, 1.05), (2.83, 1.08, 4.6)),
            ("kl_log_mass_frac", "kl.log_mass_frac", 1e3, 2, (0.32, 0.04), (1.21, 0.04), (0.89, 0.01, 133.4)),
            ("fpd_joint", "fpd.joint", 1e4, 3, (0.715, 0.008), (0.811, 0.047), (0.10, 0.04, 4.1)),
            ("clf_auc_marginal_test", "auc.marginal", 1, 3, (0.501, 0.002), (0.549, 0.000), (47.54, 1.54, 53.6)),
            ("clf_auc_conditional_test", "auc.conditional", 1, 3, (0.501, 0.002), (0.533, 0.019), (31.68, 18.39, 3.0))):
        check(N, f"ABS.backbone_cfm.MLP.{key}", cfm[0], d, sc, sd=cfm[1])
        check(N, f"ABS.backbone_mdn.MLP.{key}", mdn[0], d, sc, sd=mdn[1])
        dd = 2 if row.startswith(("w1", "kl", "auc")) else 2
        check(N, f"D2.{row}.{F}", diff[0], dd, 1e3 if row.startswith("auc") else sc, sd=diff[1], t=diff[2])
    # HDR at the matched size of 20,000 jets x 20 samples (x10^-2)
    for key, cfm, mdn, diff in (("hdr_max_deviation", (0.48, 0.16), (0.87, 0.28), (0.39, 0.28, 2.4)),
                                ("hdr_rank_ks", (0.58, 0.16), (0.97, 0.24), (0.39, 0.27, 2.5))):
        check(N, f"HDRM.cfm_MLP.{key}", cfm[0], 2, 1e2, sd=cfm[1])
        check(N, f"HDRM.mdn_MLP_matched.{key}", mdn[0], 2, 1e2, sd=mdn[1])
        check(N, f"D2.hdr.{key.replace('hdr_', '')}.{F}", diff[0], 2, 1e2, sd=diff[1], t=diff[2])
    # training time, minutes, and the MDN/CFM ratio
    check(N, "TRAINMIN.backbone_cfm.MLP", 23.4, 1, sd=0.1)
    check(N, "TRAINMIN.backbone_mdn.MLP", 21.1, 1, sd=0.1)
    check(N, "TRAINX.mdn.MLP_vs_cfm.MLP", 0.90, 2)


COUPLINGS = {  # skill retained pT, eta, phi, mass (%); re-paired (%); cost (% of independent); delta log-lik (x10^3)
    "independent": ((100.0, 100.0, 100.0, 100.0), 0.0, 100.0, None),
    "minibatch_OT": ((23.4, 26.8, 32.5, 22.6), 99.6, 15.4, (-323.8, 2.5)),
    "pT-binned_OT": ((44.3, 48.8, 81.6, 77.9), 99.6, 20.6, (-122.3, 0.9)),
    "flavour-binned_OT": ((79.5, 47.0, 62.6, 47.8), 99.6, 18.0, (-233.8, 3.6)),
    "flavour_×_pT-binned_OT": ((94.2, 66.8, 99.9, 94.4), 99.4, 23.3, (-41.5, 0.5)),
    "conditional_OT_β=0.6": ((61.6, 71.5, 80.9, 72.5), 90.5, 24.8, (-123.7, None)),
    "conditional_OT_β=5": ((99.3, 98.8, 99.9, 99.6), 51.6, 61.0, (-2.3, 0.8)),
    "conditional_OT_β=20": ((100.1, 100.3, 100.2, 100.0), 19.2, 84.9, (1.6, None)),
    "conditional_OT_β=65": ((100.1, 100.5, 99.7, 100.0), 5.0, 95.7, (1.2, None)),
}


@pytest.mark.parametrize("coupling", list(COUPLINGS))
def test_couplings_table(N, coupling):
    ret, rep, cost, ll = COUPLINGS[coupling]
    for t, want in zip(TARGETS, ret):
        check(N, f"D1.skill_retained.{t}.{coupling}", want, 1, 100)
    check(N, f"D1.repaired_frac.{coupling}", rep, 1, 100)
    check(N, f"D1.cost_rel_independent.{coupling}", cost, 1, 100)
    if ll is not None:
        check(N, f"LL.richardson.coupling.{coupling}_vs_cfm.MLP", ll[0], 1, 1e3, sd=ll[1])


BACKBONES = {  # delta CRPS/floor pT (x10^3, t), pT skill gain (%), delta mass, delta log-lik (x10^3), train-time ratio
    ("cfm", "SwiGLU_+_LN"): ((-0.79, 0.16, -8.4), 2.2, (-0.04, 0.06, -1.0), (9.19, 0.91, 17.4), 1.35),
    ("cfm", "AdaLN-Zero"): ((-0.75, 0.22, -6.0), 2.1, (-0.03, 0.11, -0.5), (6.84, 0.94, 12.6), 1.58),
    ("cfm", "AdaLN-Zero_+_SwiGLU"): ((-0.77, 0.13, -10.5), 2.2, (-0.04, 0.10, -0.7), (9.04, 0.99, 15.8), 1.87),
    ("cfm", "AdaLN-Zero_+_SwiGLU_+_bypass"): ((-0.68, 0.18, -6.4), 1.9, (-0.03, 0.07, -0.8), (8.30, 1.18, 12.2), 1.93),
    ("cfm", "squeeze-expand"): ((-0.42, 0.03, -22.1), 1.2, (-0.05, 0.04, -2.2), (8.21, 1.00, 14.2), 1.53),
    ("mdn", "SwiGLU"): ((1.01, 0.10, 17.7), -2.8, (0.61, 0.21, 4.9), (-6.31, 1.12, -9.7), 1.36),
    ("mdn", "squeeze-expand"): ((0.17, 0.12, 2.5), -0.5, (0.29, 0.39, 1.3), (-1.43, 0.92, -2.7), 1.48),
}


@pytest.mark.parametrize("fam,tag", list(BACKBONES), ids=lambda x: str(x))
def test_backbones_table(N, fam, tag):
    dpt, gain, dm, dll, train = BACKBONES[(fam, tag)]
    ref = f"{fam}.MLP"
    check(N, f"D2.crps_ratio.log_pT_resp.{fam}.{tag}_vs_{ref}", dpt[0], 2, 1e3, sd=dpt[1], t=dpt[2])
    check(N, f"D2.crps_ratio.log_mass_frac.{fam}.{tag}_vs_{ref}", dm[0], 2, 1e3, sd=dm[1], t=dm[2])
    avail = 1 - N[f"ABS.backbone_{fam}.MLP.crps_ratio_log_pT_resp"]["value"]
    assert near(-N[f"D2.crps_ratio.log_pT_resp.{fam}.{tag}_vs_{ref}"]["value"] / avail * 100, gain, 1)
    if fam == "cfm":
        check(N, f"LL.richardson.cfm.{tag}_vs_cfm.MLP", dll[0], 2, 1e3, sd=dll[1], t=dll[2])
    else:  # stored as the signed difference with + = worse
        e = N[f"D2.log_likelihood.mdn.{tag}_vs_mdn.MLP"]
        assert near(-e["value"] * 1e3, dll[0], 2) and near(e["sd"] * 1e3, dll[1], 2) and near(-e["t"], dll[2], 1)
    check(N, f"TRAINX.{fam}.{tag}_vs_{ref}", train, 2)


def test_available_skill(N):
    # the p_T skill each family's MLP leaves to its backbones: 3.53% (CFM) and 3.60% (MDN)
    assert near((1 - N["ABS.backbone_cfm.MLP.crps_ratio_log_pT_resp"]["value"]) * 100, 3.53, 2)
    assert near((1 - N["ABS.backbone_mdn.MLP.crps_ratio_log_pT_resp"]["value"]) * 100, 3.60, 2)


def test_compute_and_recipe(N):
    check(N, "COMPUTE.n_runs", 48, 0)
    check(N, "COMPUTE.gpu_hours.train_and_eval", 48.1, 1)
    check(N, "COMPUTE.gpu_hours.train_only_from_log", 40.9, 1)
    check(N, "TRAIN.steps_per_epoch.seed1", 525, 0)
    assert N["RUN.checkpoint_is_best_val.all"]["value"] is True
    assert (N["RUN.best_val_epoch.mdn.min"]["value"], N["RUN.best_val_epoch.mdn.max"]["value"]) == (30, 45)


def test_sampling_speed(timing):
    fm = {(r["device"], r["batch"], r["n_steps"]): r["us_per_sample"] for r in timing["fm"]["rows"]}
    mdn = {(r["device"], r["batch"]): r["us_per_sample"] for r in timing["mdn"]["rows"]}
    cfm100, cfm25, mdn_us = fm[("cuda", 4096, 100)], fm[("cuda", 4096, 25)], mdn[("cuda", 4096)]
    assert near(cfm100, 62.40, 2) and near(mdn_us, 0.437, 3)
    assert round(cfm100 / mdn_us) == 143
    assert round(1e6 / mdn_us / 1e5) / 10 == 2.3  # about 2.3 million jets per second
    assert round(1e6 / cfm100, -3) == 16_000 and round(1e6 / cfm25, -3) == 64_000
    mlp = {"fm": cfm100, "mdn": mdn_us}
    want = {"SwiGLU + LN": 1.23, "AdaLN-Zero": 1.38, "AdaLN-Zero + SwiGLU": 1.75, "AdaLN-Zero + SwiGLU + bypass": 1.83,
            "squeeze-expand": 1.57}
    want_mdn = {"SwiGLU": 1.22, "squeeze-expand": 1.45}
    for b in timing["backbones"]:
        rows = {r.get("n_steps"): r["us_per_sample"] for r in b["rows"] if r["device"] == "cuda" and r["batch"] == 4096}
        us = rows.get(100, rows.get(None))
        table = want if b["family"] == "fm" else want_mdn
        if b["label"] in table:
            assert near(us / mlp[b["family"]], table[b["label"]], 2), b["label"]
