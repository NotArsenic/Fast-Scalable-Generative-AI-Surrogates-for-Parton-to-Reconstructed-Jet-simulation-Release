"""
The three results tables (model families, backbones, couplings), from numbers.json only
(no data load, no model). Each cell is one numbers.json entry; the .md lists the ids
behind every column, and the .tex compiles as it is (booktabs). ± is the seed SD; (t) is
the paired t over seeds, * |t| > 4.30; † one seed (against seed-1 independent coupling, no t).
"""

from __future__ import annotations

from .common import NUMBERS, OUT, Numbers, load_json
from .tables import TABLES, _cell, _num, _write

CMD = "python Experiments/run_analysis.py --item main_tables"


def _families(N: dict) -> None:
    F = "mdn.MLP_vs_cfm.MLP"
    rows = []
    spec = [("CRPS/floor pT", "crps_ratio_log_pT_resp", f"D4.crps_ratio.log_pT_resp.{F}", 1, 4, 1e3),
            ("CRPS/floor Δη", "crps_ratio_delta_eta", f"D4.crps_ratio.delta_eta.{F}", 1, 4, 1e3),
            ("CRPS/floor Δφ", "crps_ratio_delta_phi", f"D4.crps_ratio.delta_phi.{F}", 1, 4, 1e3),
            ("CRPS/floor m", "crps_ratio_log_mass_frac", f"D4.crps_ratio.log_mass_frac.{F}", 1, 4, 1e3),
            ("W1 pT [×10⁻³]", "w1_log_pT_resp", f"D2.w1.log_pT_resp.{F}", 1e3, 2, 1e3),
            ("W1 m [×10⁻³]", "w1_log_mass_frac", f"D2.w1.log_mass_frac.{F}", 1e3, 2, 1e3),
            ("KL m [×10⁻³]", "kl_log_mass_frac", f"D2.kl.log_mass_frac.{F}", 1e3, 2, 1e3),
            ("FPD joint [×10⁻⁴]", "fpd_joint", f"D2.fpd.joint.{F}", 1e4, 3, 1e4),
            ("AUC marginal", "clf_auc_marginal_test", f"D2.auc.marginal.{F}", 1, 3, 1e3),
            ("AUC conditional", "clf_auc_conditional_test", f"D2.auc.conditional.{F}", 1, 3, 1e3)]
    for lab, key, did, sc, d, dsc in spec:
        a, b, e = N.get(f"ABS.backbone_cfm.MLP.{key}"), N.get(f"ABS.backbone_mdn.MLP.{key}"), N.get(did)
        ci = N.get(f"D4X.ci_over_skill.{key.replace('crps_ratio_', '')}.mdn.MLP") if did.startswith("D4.") else None
        rows.append([lab, _cell(a, sc, d), _cell(b, sc, d), _cell(e, dsc, 2, True, t=True),
                     "—" if ci is None else f"{ci['value'] * 100:.1f}%"])
    for lab, key, d in (("HDR max dev. [×10⁻²], 20k × 20", "hdr_max_deviation", 2), ("HDR rank KS [×10⁻²], 20k × 20", "hdr_rank_ks", 2)):
        a, b, e = N.get(f"HDRM.cfm_MLP.{key}"), N.get(f"HDRM.mdn_MLP_matched.{key}"), N.get(f"D2.hdr.{key.replace('hdr_', '')}.{F}")
        rows.append([lab, _cell(a, 1e2, d), _cell(b, 1e2, d), _cell(e, 1e2, 2, True, t=True), "—"])
    rows.append(["GPU µs per jet (100 steps)", _cell(N.get("TIME.cfm_mlp.cuda.b4096.s100"), 1, 2, sd=False),
                 _cell(N.get("TIME.mdn_mlp.cuda.b4096"), 1, 3, sd=False),
                 f"×{N['TIMEX.cfm_over_mdn.cuda.s100']['value']:.0f} (CFM/MDN)", "—"])
    rows.append(["training [min]", _cell(N.get("TRAINMIN.backbone_cfm.MLP"), 1, 1), _cell(N.get("TRAINMIN.backbone_mdn.MLP"), 1, 1),
                 f"×{N['TRAINX.mdn.MLP_vs_cfm.MLP']['value']:.2f} (MDN/CFM)", "—"])
    notes = ["CFM MLP and MDN MLP: seed mean ± SD over seeds 1–3; Δ = MDN − CFM, mean ± SD of the same-seed differences "
             "(t), * |t| > 4.30. Δ is in the row's units; for CRPS/floor and AUC it is ×10³, and for AUC it is the "
             "difference of |AUC − 0.5|.",
             "CI/skill: 95% CI half-width of Δ (4.303·SD/√3) as a share of the CFM MLP's available skill 1 − CRPS/floor.",
             "CRPS: first 50,000 test jets, m = 50, global floor. HDR at matched size: 20,000 jets × 20 samples for both "
             "(CFM: ODE density at 50 steps; MDN: exact, Results/hdr_matched). Timing: batch 4096, seed-1 checkpoints, "
             "one GPU; training: training-only minutes from the logs.",
             "Log-likelihood is not compared across families (exact MDN vs the CFM's ODE estimate)."]
    ids = [("CFM / MDN", "ABS.backbone_{cfm,mdn}.MLP.<metric>, HDRM.{cfm_MLP,mdn_MLP_matched}.<metric>, TIME.*, TRAINMIN.*"),
           ("Δ (t)", f"D4.crps_ratio.<target>.{F}, D2.<row>.{F}, TIMEX.cfm_over_mdn.cuda.s100, TRAINX.mdn.MLP_vs_cfm.MLP"),
           ("CI/skill", "D4X.ci_over_skill.<target>.mdn.MLP")]
    _write("T1_families", "Model families: MDN MLP vs CFM MLP",
           ["metric", "CFM MLP", "MDN MLP", "Δ MDN − CFM (t)", "CI/skill"], rows, notes, ids, CMD)


def _backbones(N: dict) -> None:
    rows = []
    cfm = ["MLP", "SwiGLU + LN", "AdaLN-Zero", "AdaLN-Zero + SwiGLU", "AdaLN-Zero + SwiGLU + bypass", "squeeze-expand"]
    for lab in cfm:
        tag = lab.replace(" ", "_")
        if lab == "MLP":
            rows.append(["CFM MLP", f"{N['ABS.backbone_cfm.MLP.n_params']['value']:,.0f}",
                         _cell(N["ABS.backbone_cfm.MLP.crps_ratio_log_pT_resp"], 1, 4),
                         _cell(N["ABS.backbone_cfm.MLP.crps_ratio_log_mass_frac"], 1, 4),
                         _cell(N["ABS.backbone_cfm.MLP.mean_log_likelihood_richardson"], 1, 4),
                         _cell(N["TRAINMIN.backbone_cfm.MLP"], 1, 1) + " min",
                         _cell(N["TIME.cfm_mlp.cuda.b4096.s100"], 1, 1, sd=False) + " µs"])
            continue
        tx = N.get(f"TRAINX.cfm.{tag}_vs_cfm.MLP")
        rows.append([f"CFM {lab.replace('squeeze-expand', 'squeeze–expand')}", f"{N[f'ABS.backbone_cfm.{tag}.n_params']['value']:,.0f}",
                     _cell(N[f"D2.crps_ratio.log_pT_resp.cfm.{tag}_vs_cfm.MLP"], 1e3, 2, True, t=True),
                     _cell(N[f"D2.crps_ratio.log_mass_frac.cfm.{tag}_vs_cfm.MLP"], 1e3, 2, True, t=True),
                     _cell(N[f"LL.richardson.cfm.{tag}_vs_cfm.MLP"], 1e3, 2, True, t=True),
                     "×" + _num(tx["value"], 1, 2) + ("" if tx["n_seeds"] >= 3 else " §"),
                     "×" + _num(N[f"TIMEX.backbone.cfm.{tag}.s100"]["value"], 1, 2)])
    for lab in ("MLP", "SwiGLU", "squeeze-expand"):
        tag = lab.replace(" ", "_")
        if lab == "MLP":
            rows.append(["MDN MLP", f"{N['ABS.backbone_mdn.MLP.n_params']['value']:,.0f}",
                         _cell(N["ABS.backbone_mdn.MLP.crps_ratio_log_pT_resp"], 1, 4),
                         _cell(N["ABS.backbone_mdn.MLP.crps_ratio_log_mass_frac"], 1, 4),
                         "— (exact; not comparable)",
                         _cell(N["TRAINMIN.backbone_mdn.MLP"], 1, 1) + " min",
                         _cell(N["TIME.mdn_mlp.cuda.b4096"], 1, 3, sd=False) + " µs"])
            continue
        ll = N[f"D2.log_likelihood.mdn.{tag}_vs_mdn.MLP"]  # stored as −ΔLL (+ = worse)
        ll = dict(ll, value=-ll["value"], t=-ll["t"])
        rows.append([f"MDN {lab.replace('squeeze-expand', 'squeeze–expand')}", f"{N[f'ABS.backbone_mdn.{tag}.n_params']['value']:,.0f}",
                     _cell(N[f"D2.crps_ratio.log_pT_resp.mdn.{tag}_vs_mdn.MLP"], 1e3, 2, True, t=True),
                     _cell(N[f"D2.crps_ratio.log_mass_frac.mdn.{tag}_vs_mdn.MLP"], 1e3, 2, True, t=True),
                     _cell(ll, 1e3, 2, True, t=True),
                     "×" + _num(N[f"TRAINX.mdn.{tag}_vs_mdn.MLP"]["value"], 1, 2),
                     "×" + _num(N[f"TIMEX.backbone.mdn.{tag}"]["value"], 1, 2)])
    notes = ["Baseline rows (CFM MLP, MDN MLP): absolute seed mean ± SD (CRPS/floor; log-likelihood in nats per jet; "
             "training minutes; GPU µs per jet at batch 4096, CFM at 100 midpoint steps). Other rows: same-seed difference "
             "to the family's MLP, ×10³, mean ± SD (t), * |t| > 4.30; training and sampling time as ratios to the MLP.",
             "Δ CRPS/floor: + = worse. Δ log-likelihood: + = better; CFM: Richardson estimate 2·LL₂₀₀ − LL₁₀₀ on the first "
             "100,000 test jets; MDN: exact on all test jets. Not comparable across families.",
             "§ AdaLN-Zero training time from two seeds (seed 1 resumed after a crash; its log is incomplete).",
             "Sampling time: seed-1 checkpoints, one GPU. The un-normalised CFM SwiGLU did not train and is not a row (‡)."]
    ids = [("parameters", "ABS.<study>.<label>.n_params"),
           ("Δ CRPS/floor", "D2.crps_ratio.<target>.<cfm|mdn>.<label>_vs_<cfm|mdn>.MLP; baseline ABS.<study>.MLP.crps_ratio_<target>"),
           ("Δ log-likelihood", "LL.richardson.cfm.<label>_vs_cfm.MLP; −D2.log_likelihood.mdn.<label>_vs_mdn.MLP"),
           ("training", "TRAINX.<cfm|mdn>.<label>_vs_<cfm|mdn>.MLP; TRAINMIN.<study>.MLP"),
           ("sampling", "TIMEX.backbone.<cfm|mdn>.<label>[.s100]; TIME.<cfm|mdn>_mlp.cuda.b4096[.s100]")]
    _write("T2_backbones", "Backbones: differences to each family's MLP",
           ["backbone", "parameters", "Δ CRPS/floor pT", "Δ CRPS/floor m", "Δ log-lik.", "training", "sampling"],
           rows, notes, ids, CMD)


def _couplings(N: dict) -> None:
    from .tables import COUPLINGS

    import compare_variants as cv

    rows = []
    for lab in COUPLINGS:
        tag = lab.replace(" ", "_")
        single = (N[f"D1.skill_retained.log_pT_resp.{tag}"].get("n_seeds") or 0) < 3
        name = cv.DISPLAY.get(lab, (lab,))[0] + (" †" if single else "")
        ret = [f"{N[f'D1.skill_retained.{t}.{tag}']['value'] * 100:.1f}" for t in
               ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")]
        rep, cost = N[f"D1.repaired_frac.{tag}"]["value"] * 100, N[f"D1.cost_rel_independent.{tag}"]["value"] * 100
        if lab == "independent":
            rows.append([name] + ret + [f"{rep:.1f}", f"{cost:.1f}", "—", "—",
                                        f"{N['D3X.kept_g_uds.coupling:independent']['value'] * 100:.1f}",
                                        _cell(N["TIME.train_epoch_s.independent"], 1, 2) + " s/ep."])
            continue
        dm = N[f"MATCHED.crps_ratio_log_mass_frac.s100.{tag}"]
        ll = N[f"LL.richardson.coupling.{tag}_vs_cfm.MLP"]
        rows.append([name] + ret + [f"{rep:.1f}", f"{cost:.1f}", _cell(dm, 1e3, 2, True, sd=not single, t=not single),
                                    _cell(ll, 1e3, 2, True, sd=not single, t=not single),
                                    f"{N[f'D3X.kept_g_uds.coupling:{tag}']['value'] * 100:.1f}",
                                    "×" + _num(N[f"TRAINX.coupling.{tag}_vs_independent"]["value"], 1, 2)])
    notes = ["Skill retained: S_variant / S_independent in %, S = 1 − CRPS/floor (global floor, fair estimator, m = 50, "
             "first 50,000 test jets, 100 midpoint steps); ratio of the seed means.",
             "Re-paired: fraction of rows whose noise x0 the coupling moves; cost: noise–target transport cost as % of "
             "independent pairing's, without the β term; both post hoc on 6 training batches of 16,384.",
             "Δ CRPS/floor m (+ = worse) and Δ log-likelihood (Richardson, nats per jet; + = better): coupling − independent, "
             "×10³, mean ± SD of the same-seed differences (t), * |t| > 4.30.",
             "Kept split: model g − uds mean response / truth's on the fiducial closure sample, in %.",
             "Training: training-only time per epoch; ratio to independent coupling (mean of the same-seed ratios).",
             "† One seed (seed 1): compared with seed-1 independent coupling; no SD or t."]
    ids = [("retained", "D1.skill_retained.<target>.<coupling>"), ("re-paired, cost", "D1.repaired_frac.<c>, D1.cost_rel_independent.<c>"),
           ("Δ CRPS/floor m", "MATCHED.crps_ratio_log_mass_frac.s100.<c>"), ("Δ log-likelihood", "LL.richardson.coupling.<c>_vs_cfm.MLP"),
           ("kept split", "D3X.kept_g_uds.coupling:<c>"), ("training", "TRAINX.coupling.<c>_vs_independent; TIME.train_epoch_s.independent")]
    _write("T3_couplings", "Noise–target couplings (CFM, MLP)",
           ["coupling", "ret. pT %", "ret. Δη %", "ret. Δφ %", "ret. m %", "re-paired %", "cost %", "Δ CRPS/floor m",
            "Δ log-lik.", "kept g−uds %", "training"], rows, notes, ids, CMD)


def item_main_tables(numbers: Numbers) -> None:
    N = {e["id"]: e for e in load_json(NUMBERS)["numbers"]}
    _families(N)
    _backbones(N)
    _couplings(N)
    print(f"[main_tables] wrote {TABLES.relative_to(OUT.parent.parent)}/T1_families, T2_backbones, T3_couplings (.md, .tex)")
