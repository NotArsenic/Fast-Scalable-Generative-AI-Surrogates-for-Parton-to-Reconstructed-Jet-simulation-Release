"""
Tables over the JSON the analysis items write (no data load, no model):

D3 flavour closure (closure), NF noise floors with each variant's multiple of the
floor (noise_floors), R10 re-pairing partners (Experiments/coupling_stats.py),
R11 the g/uds mass-ratio overshoot (flavot_overshoot), R12 where flavour x
p_T^parton OT loses mass skill (residual_mass), CRPS fair vs plain estimator
(crps_estimator), MAPS the QCD flavour-response maps (flavour_maps). A table whose
input is missing is skipped with a message.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, SEEDS, Numbers, load_json, src
from .tables import TMD, TTEX, display, fnum, handle_runs, write_table

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")


def _ms(vals, scale=1.0, d=3):
    """'mean ± SD' of per-seed values (SD with ddof 1; '—' for fewer than 2)."""
    a = np.asarray([v for v in vals if v is not None], dtype=float) * scale
    if a.size == 0:
        return "—"
    return f"{a.mean():.{d}f}" + (f" ± {a.std(ddof=1):.{d}f}" if a.size > 1 else "")


def _tex(s: str) -> str:
    return s.replace("±", r"$\pm$").replace("×", r"$\times$").replace("−", "$-$").replace("%", r"\%")


def _handle(key: str) -> tuple:
    study, label = key.split(":", 1)
    return (study, label)


def _name(key: str) -> str:
    """Display name of a sample-run key; the CFM MLP baseline is listed under the coupling study."""
    return "CFM MLP, independent coupling" if key == "coupling:independent" else display(_handle(key))


def _seed_mark(n: int) -> str:
    return "" if n >= 3 else (" †" if n == 1 else " §")


# ---------------------------------------------------------------------------


def table_d3() -> None:
    p = OUT / "closure" / "closure.json"
    if not p.exists():
        print("[report_tables] D3 skipped: no closure.json")
        return
    c = load_json(p)
    from .common import paired

    qs = [("logpt_resp_g_minus_uds", "g−uds resp. ×10³", 1e3, 2), ("logpt_resp_b_minus_uds", "b−uds resp. ×10³", 1e3, 2),
          ("logpt_resp_c_minus_uds", "c−uds resp. ×10³", 1e3, 2), ("mass_frac_ratio_g_uds", "g/uds ⟨m/pT⟩", 1, 3),
          ("mass_frac_ratio_b_uds", "b/uds ⟨m/pT⟩", 1, 3), ("mass_frac_ratio_c_uds", "c/uds ⟨m/pT⟩", 1, 3)]
    truth = c["truth"]
    rows = [["truth (test)", 3] + [_ms([truth[str(s)][q] for s in SEEDS], sc, d) for q, _, sc, d in qs]]
    for key, r in c["runs"].items():
        seeds = sorted(int(s) for s in r)
        cells = []
        for q, _, sc, d in qs:
            st = paired([r[str(s)][q] - truth[str(s)][q] for s in seeds])
            cell = f"{np.mean([r[str(s)][q] for s in seeds]) * sc:.{d}f}"
            if st["t"] is not None:
                cell += f" ({st['value'] * sc:+.{d}f}, t {st['t']:+.1f})"
            cells.append(cell)
        rows.append([_name(key) + _seed_mark(len(seeds)), len(seeds)] + cells)
    notes = ["Fiducial closure sample: 90 ≤ p_T^parton ≤ 110 GeV, |η_parton| < 2.4, 80 ≤ p̂_T ≤ 170 GeV (the "
             "evaluation's physics_closure_checks); groups uds (|pdgId| 1–3), c (4), b (5), g (21). Response = mean "
             "ln(pT_jet/pT_parton); ⟨m/pT⟩ = mean m_jet/pT_jet; model = the single sample per jet drawn as in "
             "evaluate_model. Truth: mean ± SD over the three seeds' test splits. Model cells: seed mean (model − "
             "truth, paired t over seeds, df = n − 1).",
             "† One seed (no t). § Two seeds: CFM SwiGLU + LN, whose seed-3 evaluation samples were not re-drawn "
             "(df = 1)."]
    head = ["model", "seeds"] + [h for _, h, _, _ in qs]
    write_table("D3_closure", "D3. Flavour closure on the fiducial sample (incl. c − uds)", head,
                [_tex(h) for h in head], rows, [[_tex(str(x)) for x in r] for r in rows], notes)


NF_COLS = [("backbone_cfm", "MLP"), ("backbone_mdn", "MLP"), ("coupling", "minibatch OT"),
           ("coupling", "pT-binned OT"), ("coupling", "flavour × pT-binned OT"), ("reference", "marginal")]


def _nf_value(m: dict, key: str):
    if key.startswith(("w1_", "kl_")):
        return m.get(key)
    return (m.get("hep_metrics") or {}).get(key)


def table_nf() -> None:
    p = OUT / "floors" / "noise_floors.json"
    if not p.exists():
        print("[report_tables] NF skipped: no noise_floors.json")
        return
    nf = load_json(p)["per_seed"]
    keys = ([(f"w1_{t}", f"W1 {TMD[t]}") for t in TARGETS] + [(f"kl_{t}", f"KL {TMD[t]}") for t in TARGETS]
            + [("fpd_target", "FPD target"), ("fpd_joint", "FPD joint"),
               ("clf_auc_marginal_test", "AUC marginal"), ("clf_auc_conditional_test", "AUC conditional")])
    runs = {}
    for h in NF_COLS:
        try:
            runs[h] = {s: load_json(d / "metrics.json") for s, d in handle_runs(h).items()}
        except KeyError:
            runs[h] = {}
    rows = []
    for key, lab in keys:
        fl = np.array([sp[key] for s in nf.values() for sp in s["splits"]], dtype=float)
        auc = key.startswith("clf_auc")
        row = [lab, f"{fl.mean():.4g} ± {fl.std(ddof=1):.2g}"]
        for h in NF_COLS:
            vals = [_nf_value(m, key) for m in runs[h].values()]
            vals = [v for v in vals if v is not None]
            if not vals:
                row.append("—")
            elif auc:
                row.append(f"{np.mean(vals):.4f}")
            else:
                row.append(f"{np.mean(vals):.4g} (×{np.mean(vals) / fl.mean():.1f})")
        rows.append(row)
    notes = ["Floor: truth vs truth, per seed the test + validation truth pooled and split by event into two random "
             "halves of ~n_test jets, 5 splits × 3 seeds; mean ± SD over the 15 splits (Experiments/analysis/floors.py). "
             "Metrics computed exactly as in the evaluation (classifier unpaired, 200,000-jet cap).",
             "Variant cells: seed mean of the evaluation value and, for W1, KL and FPD, its multiple of the floor. "
             "AUC: the value itself (the floor is ≈ 0.5)."]
    head = ["metric", "truth-vs-truth floor"] + [display(h) for h in NF_COLS]
    write_table("NF_noise_floors", "NF. Noise floors of the two-sample metrics and each model's multiple", head,
                [_tex(h) for h in head], rows, [[_tex(str(x)) for x in r] for r in rows], notes)


def table_r10(numbers: Numbers) -> None:
    import compare_variants as cv

    p = cv.COUPLING_STATS
    if not p.exists():
        print("[report_tables] R10 skipped: no coupling_stats.json")
        return
    cs = load_json(p)
    if "random_partner" not in cs:
        print("[report_tables] R10 skipped: coupling_stats.json predates the partner fields")
        return
    numbers.clear_item("r10_partners")
    rows = []
    for r in cs["rows"]:
        if not r.get("repaired_frac"):
            continue
        lab = r["label"]
        tag = lab.replace(" ", "_")
        for k in ("repaired_frac", "repaired_cross_flavour_frac", "repaired_mean_abs_dlogpt"):
            if r.get(k) is not None:
                numbers.add(f"R10.{k}.{tag}", r[k], sd=r.get(f"{k}_sd"), item="r10_partners",
                            unit="fraction" if k.endswith("frac") else "|Δ ln pT^parton|",
                            sources=[src(p, f"rows[config={r['config']}].{k}")],
                            note="post hoc on 6 training batches of 16,384 (seed-1 split); sd over batches, not seeds")
        rows.append([cv.DISPLAY.get(lab, (lab,))[0], fnum(r["repaired_frac"] * 100, 1),
                     "—" if r.get("repaired_cross_flavour_frac") is None else
                     f"{r['repaired_cross_flavour_frac'] * 100:.1f} ± {r['repaired_cross_flavour_frac_sd'] * 100:.1f}",
                     "—" if r.get("repaired_mean_abs_dlogpt") is None else
                     f"{r['repaired_mean_abs_dlogpt']:.3f} ± {r['repaired_mean_abs_dlogpt_sd']:.3f}"])
    rp = cs["random_partner"]
    for k in ("cross_flavour_frac", "mean_abs_dlogpt"):
        numbers.add(f"R10.random_partner.{k}", rp[k], item="r10_partners", sources=[src(p, f"random_partner.{k}")],
                    note="a uniformly random partner in the same batch")
    rows.append(["random partner (reference)", "—", f"{rp['cross_flavour_frac'] * 100:.1f}", f"{rp['mean_abs_dlogpt']:.3f}"])
    notes = ["Among the rows whose noise x0 the coupling moved: the fraction whose partner (the row that x0 was drawn "
             "for) is of another flavour group (uds, c, b, g), and the mean |Δ ln p_T^parton| between the row and its "
             "partner; ± SD over the 6 training batches of 16,384 (seed-1 split), not over seeds. Reference: a "
             "uniformly random partner in the same batch (Experiments/coupling_stats.py)."]
    head = ["coupling", "re-paired [%]", "cross-flavour partner [% of re-paired]", "|Δ ln p_T^parton| to partner"]
    write_table("R10_repairing_partners", "R10. Who the re-paired noise came from", head,
                [_tex(h) for h in head], rows, [[_tex(str(x)) for x in r] for r in rows], notes)


def table_r11() -> None:
    p = OUT / "physics" / "flavot_overshoot.json"
    if not p.exists():
        print("[report_tables] R11 skipped: no flavot_overshoot.json")
        return
    r = load_json(p)["per_seed"]
    labels = [("fiducial_truth", "(a) truth, fiducial test jets"),
              ("pooled_train", "(b) truth, training jets pooled over 50–1000 GeV"),
              ("pooled_train_abs_eta_lt_2p4", "(b′) as (b), |η_parton| < 2.4"),
              ("model_flavour_binned", "model: flavour-binned OT"),
              ("model_independent", "model: independent coupling")]
    rows = [[lab, _ms([r[str(s)][k] for s in SEEDS], 1, 3)] + [f"{r[str(s)][k]:.3f}" for s in SEEDS] for k, lab in labels]
    notes = ["g/uds ratio of ⟨m_jet/pT_jet⟩. (a) the closure definition (D3); (b) what every fiducial jet would get if "
             "it received its flavour's mass-target distribution pooled over the whole training p_T^parton range, the "
             "limit of pairing across p_T within a flavour bin. Mean ± SD over seeds."]
    head = ["quantity", "mean ± SD", "seed 1", "seed 2", "seed 3"]
    write_table("R11_flavot_overshoot", "R11. The g/uds mass-ratio overshoot of flavour-binned OT", head,
                [_tex(h) for h in head], rows, [[_tex(str(x)) for x in r] for r in rows], notes)


def table_r12() -> None:
    p = OUT / "residual_mass" / "residual_mass.json"
    if not p.exists():
        print("[report_tables] R12 skipped: no residual_mass.json")
        return
    res = load_json(p)
    ps = res["per_seed"]
    seeds = sorted(ps)
    names = {"nTrueInt": "nTrueInt", "abs_eta": "|η_parton|", "pt_parton": "p_T^parton [GeV]"}
    rows = [["all", "—", "100", _ms([ps[s]["retained_global"] for s in seeds], 100, 1), "—", "100"]]
    for name, lab in names.items():
        for b, row in enumerate(ps[seeds[0]]["bins"][name]):
            g = lambda k: [ps[s]["bins"][name][b][k] for s in seeds]  # noqa: E731
            rows.append([lab, f"{row['lo']:g}–{row['hi']:g}", f"{np.mean(g('n')) / 500:.1f}",
                         _ms(g("retained_global_floor"), 100, 1), _ms(g("retained_within_floor"), 100, 1),
                         _ms(g("share_of_excess"), 100, 1)])
    notes = ["Mass CRPS per jet (fair, m = 50, first 50,000 test jets, 100 midpoint steps) of independent coupling and "
             "flavour × p_T^parton-binned OT, from the saved evaluation samples. Retained = (floor − CRPS_flavptot) / "
             "(floor − CRPS_independent) in the bin, with the global floor and with the bin's own floor; share = the "
             "bin's part of flavour × p_T^parton OT's total CRPS excess over independent. Mean ± SD over seeds, in %."]
    head = ["variable", "bin", "jets [%]", "retained, global floor [%]", "retained, bin floor [%]", "share of excess [%]"]
    write_table("R12_residual_mass", "R12. Where flavour × p_T^parton OT loses mass skill", head,
                [_tex(h) for h in head], rows, [[_tex(str(x)) for x in r] for r in rows], notes)


def table_crps_estimator() -> None:
    p = OUT / "crps" / "fair_vs_plain.json"
    if not p.exists():
        print("[report_tables] CRPS estimator skipped: no fair_vs_plain.json")
        return
    res = load_json(p)["runs"]
    rows, worst = [], 0.0
    for key, r in res.items():
        seeds = sorted(r)
        row = [_name(key) + _seed_mark(len(seeds))]
        for i in (0, 3):
            fair = [r[s]["fair"][i] for s in seeds]
            plain = [r[s]["plain"][i] for s in seeds]
            row += [f"{np.mean(fair):.5f}", f"{np.mean(plain):.5f}", f"{(np.mean(plain) - np.mean(fair)) * 1e3:+.2f}"]
            worst = max(worst, max(abs(a - b) for a, b in zip(plain, fair)))
        rows.append(row)
    notes = ["CRPS/floor with the fair ensemble estimator (denominator m(m − 1), the evaluation's) and the plain one "
             "(m²), from the saved samples (m = 50, first 50,000 test jets, global floor). The plain estimator adds "
             "E|X − X′|/(2m) per jet, so it is larger for every model by about the model's own spread / 2m.",
             f"Largest per-seed |plain − fair| over all rows and both targets: {worst:.2e}."]
    head = ["model", "fair pT", "plain pT", "Δ pT ×10³", "fair m", "plain m", "Δ m ×10³"]
    write_table("CRPS_estimator", "CRPS estimator: fair vs plain", head, [_tex(h) for h in head], rows,
                [[_tex(str(x)) for x in r] for r in rows], notes)


def table_maps() -> None:
    p = OUT / "data" / "qcd_flavour_response_map.json"
    if not p.exists():
        print("[report_tables] MAPS skipped: no qcd_flavour_response_map.json")
        return
    m = load_json(p)
    cells = m["pooled"]["cells"]
    groups = ("uds", "c", "b", "g")
    rows_f, rows_r = [], []
    for c in cells:
        lab = [f"{c['pt_lo']:g}–{c['pt_hi']:g}", f"{c['abs_eta_lo']:g}–{c['abs_eta_hi']:g}"]
        rows_f.append(lab + [f"{c['n']:,}"] + [f"{c['flavours'][g]['p_flavour'] * 100:.1f}" for g in groups])
        rows_r.append(lab + [f"{c['flavours'][g]['mean_log_pt_resp'] * 1e3:+.1f}" for g in groups]
                      + [f"{c['flavours'][g]['mean_mass_frac']:.4f}" for g in groups])
    base = (f"QCD test truth (recid 63168), the union of the three seeds' test splits (each jet once, "
            f"{m['pooled']['n_jets']:,} jets), unweighted. p_T^parton edges merged from settings.PT_EDGES until every "
            f"cell has ≥ {m['min_per_cell']} jets of every flavour group in every seed's test split. Per-seed maps "
            "and medians: Results/analysis/data/qcd_flavour_response_map.json.")
    head = ["p_T^parton [GeV]", "|η_parton|", "jets"] + [f"p({g}) [%]" for g in groups]
    write_table("MAPS_flavour_fractions", "MAPS. Flavour fractions per p_T^parton × |η| cell", head,
                [_tex(h) for h in head], rows_f, [[_tex(str(x)) for x in r] for r in rows_f], [base])
    head = ["p_T^parton [GeV]", "|η_parton|"] + [f"⟨ln R⟩ {g} ×10³" for g in groups] + [f"⟨m/pT⟩ {g}" for g in groups]
    write_table("MAPS_flavour_response", "MAPS. Mean response and mass fraction per flavour and cell", head,
                [_tex(h) for h in head], rows_r, [[_tex(str(x)) for x in r] for r in rows_r],
                [base, "⟨ln R⟩ = mean ln(pT_jet/pT_parton); ⟨m/pT⟩ = mean m_jet/pT_jet."])


def item_report_tables(numbers: Numbers) -> None:
    table_d3()
    table_nf()
    table_r10(numbers)
    table_r11()
    table_r12()
    table_crps_estimator()
    table_maps()
