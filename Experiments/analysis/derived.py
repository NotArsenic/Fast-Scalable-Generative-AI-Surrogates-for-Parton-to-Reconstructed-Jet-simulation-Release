"""
Derived numbers that the analysis items do not store (no data load, no model): per-variant seed means of the metrics.json values, training times
from the census, extra paired comparisons, the solver sweep's per-step values,
the matched-size HDR, and ratios between stored numbers. Every entry names the
stored values it was computed from; a ratio of two numbers.json entries names
both ids.
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, Numbers, catalogue, get_key, load_json, paired, rel, seed_stat, src
from .tables import TARGETS, _closure, compare, handle_runs, row_sources, row_specs

ITEM = "derived"
REFERENCES = ("marginal", "lookup")

ABS_KEYS = (
    [f"crps_ratio_{t}" for t in TARGETS]
    + [f"w1_{t}" for t in TARGETS]
    + [f"kl_{t}" for t in TARGETS]
    + [f"kl_floor_{t}" for t in TARGETS]
    + ["mean_log_likelihood", "mean_log_likelihood_at_n_steps", "mean_log_likelihood_at_2n_steps",
       "mean_log_likelihood_richardson"]
    + [f"hep_metrics/{k}" for k in ("fpd_target", "fpd_joint", "kpd_target", "kpd_joint", "kpd_target_err",
                                    "kpd_joint_err", "clf_auc_marginal_test", "clf_auc_conditional_test")]
    + ["hdr_max_deviation", "hdr_rank_ks", "hdr_rank_ks_pval"]
    + [f"sampled_pit_ks_{t}" for t in TARGETS]
    + [f"coverage_{t}_{lvl}" for lvl in (50, 80, 90) for t in TARGETS]
    + ["ci_test_log_mass_frac_jet_mass_collapse", "ci_test_log_mass_frac_jet_mass_std_model",
       "ci_test_log_mass_frac_jet_mass_std_truth", "ci_test_log_mass_frac_jet_mass_std_shuffled", "model_settings/n_params"]
)
LOSS_KEYS = ("best_val_loss",)  # read from losses.json


def _lab(label: str) -> str:
    return label.replace(" ", "_")


def _short(key: str) -> str:
    return key.split("/")[-1]


def _nsrc(id_: str) -> dict:
    return src(NUMBERS, id_)


def _variants():
    """(study, label, {seed: run_dir}) of every catalogued variant and the two reference samplers."""
    out = [(v["study"], v["label"], dict(v["runs"])) for v in catalogue()]
    out += [("reference", r, handle_runs(("reference", r))) for r in REFERENCES]
    return out


def _add_stat(numbers: Numbers, id_: str, per_seed: dict, sources: list, unit: str = "", note: str = "", **kw):
    st = seed_stat(list(per_seed.values()))
    if st["n"] == 0:
        return None
    return numbers.add(id_, st["mean"], item=ITEM, sd=st["sd"], n_seeds=st["n"], per_seed=per_seed,
                       sources=sources, unit=unit, note=note, **kw)


def _ratio(numbers: Numbers, id_: str, num_id: str, den_id: str, note: str = "", unit: str = "ratio"):
    if num_id not in numbers.entries or den_id not in numbers.entries:
        return None
    a, b = numbers.get(num_id)["value"], numbers.get(den_id)["value"]
    if a is None or not b:
        return None
    return numbers.add(id_, a / b, item=ITEM, unit=unit, sources=[_nsrc(num_id), _nsrc(den_id)],
                       note=note or f"{num_id} / {den_id} (ratio of the stored values)")


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def _abs(numbers: Numbers) -> None:
    """ABS.<study>.<label>.<metric>: seed mean ± SD of a metrics.json value."""
    for study, label, runs in _variants():
        for key, fname in [(k, "metrics.json") for k in ABS_KEYS] + [(k, "losses.json") for k in LOSS_KEYS]:
            per = {}
            for s, d in runs.items():
                if not (d / fname).exists():
                    continue
                v = get_key(load_json(d / fname), key)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    per[s] = float(v)
            if per:
                _add_stat(numbers, f"ABS.{study}.{_lab(label)}.{_short(key)}", per,
                          [src(runs[s] / fname, key, s) for s in per],
                          note=f"seed mean ± SD (ddof = 1) of the run's {fname} value")


def _available_skill(numbers: Numbers) -> None:
    """AVAIL.<target>: 1 − CRPS/floor of the CFM MLP (independent coupling); D4X: D4's CI as a share of it;
    SKILLX: a CFM backbone's paired CRPS/floor gain as a share of it."""
    runs = handle_runs(("backbone_cfm", "MLP"))
    for t in TARGETS:
        per = {s: 1 - load_json(d / "metrics.json")[f"crps_ratio_{t}"] for s, d in runs.items()}
        _add_stat(numbers, f"AVAIL.{t}", per, [src(d / "metrics.json", f"crps_ratio_{t}", s) for s, d in runs.items()],
                  unit="fraction", note="available skill S = 1 − CRPS/floor of the CFM MLP, seed mean ± SD")
        for lab in ("MLP", "SwiGLU", "squeeze-expand"):
            did = f"D4.crps_ratio.{t}.mdn.{_lab(lab)}_vs_cfm.MLP"
            if did in numbers.entries:
                e = numbers.get(did)
                numbers.add(f"D4X.ci_over_skill.{t}.mdn.{_lab(lab)}", e["ci95_halfwidth"] / numbers.get(f"AVAIL.{t}")["value"],
                            item=ITEM, unit="fraction", sources=[_nsrc(did), _nsrc(f"AVAIL.{t}")],
                            note="95% CI half-width of the MDN − CFM paired difference / available skill")
        for v in catalogue():
            if v["study"] != "backbone_cfm" or v["is_baseline"]:
                continue
            did = f"D2.crps_ratio.{t}.cfm.{_lab(v['label'])}_vs_cfm.MLP"
            if did in numbers.entries:
                e = numbers.get(did)
                numbers.add(f"SKILLX.{t}.cfm.{_lab(v['label'])}", -e["value"] / numbers.get(f"AVAIL.{t}")["value"],
                            item=ITEM, unit="fraction", sources=[_nsrc(did), _nsrc(f"AVAIL.{t}")],
                            note="−(paired Δ CRPS/floor) / available skill: the gain as a share of the skill (+ = better)")


def _train_minutes(numbers: Numbers) -> None:
    """TRAINMIN.<study>.<label>: training-only minutes from the run log (census); TRAINX: same-seed ratio to the
    study's baseline (CFM and MDN backbones) and of the MDN MLP to the CFM MLP."""
    census = OUT / "census" / "runs.json"
    runs = load_json(census)["runs"]
    by = {}
    for r in runs:
        for st, lab in zip(r["studies"], r["labels"]):
            if r.get("train_time_from_log_s") is not None:
                by.setdefault((st, lab), {})[r["seed"]] = (r["train_time_from_log_s"] / 60, r["config_hash"])
    for (st, lab), per in by.items():
        _add_stat(numbers, f"TRAINMIN.{st}.{_lab(lab)}", {s: v[0] for s, v in per.items()},
                  [src(census, f"runs[config_hash={h}, seed={s}].train_time_from_log_s", s) for s, (_, h) in per.items()],
                  unit="min", note="training-only time: the per-epoch times train.py printed, summed (census); "
                                   "seeds whose log is incomplete (a resumed run) are left out")
    pairs = [(("backbone_cfm", lab), ("backbone_cfm", "MLP")) for (st, lab) in by if st == "backbone_cfm" and lab != "MLP"]
    pairs += [(("backbone_mdn", lab), ("backbone_mdn", "MLP")) for (st, lab) in by if st == "backbone_mdn" and lab != "MLP"]
    pairs += [(("backbone_mdn", "MLP"), ("backbone_cfm", "MLP"))]
    for (sv, lv), (sr, lr) in pairs:
        a, b = by.get((sv, lv), {}), by.get((sr, lr), {})
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        per = {s: a[s][0] / b[s][0] for s in seeds}
        fam = lambda st: "mdn" if st == "backbone_mdn" else "cfm"  # noqa: E731
        _add_stat(numbers, f"TRAINX.{fam(sv)}.{_lab(lv)}_vs_{fam(sr)}.{_lab(lr)}", per,
                  [_nsrc(f"TRAINMIN.{sv}.{_lab(lv)}"), _nsrc(f"TRAINMIN.{sr}.{_lab(lr)}")],
                  unit="ratio", note="mean ± SD of the same-seed ratios of training-only minutes")


def _extra_pairs(numbers: Numbers) -> None:
    """PAIR.<row>.<comparison>: paired comparisons D2 does not hold — the physics bypass against AdaLN-Zero +
    SwiGLU on every D2 row, and KPD (target, joint) for every D2 comparison. Sign as in D2: + = the first is
    worse; the ids follow D2's column ids."""
    from .tables import _col_id, d2_columns

    closure = _closure()
    a, b = ("backbone_cfm", "AdaLN-Zero + SwiGLU + bypass"), ("backbone_cfm", "AdaLN-Zero + SwiGLU")
    for row in row_specs():
        c = compare(a, b, row, closure)
        if c.get("applicable"):
            _add_pair(numbers, f"PAIR.{row[0]}.{_col_id(a, b)}", c, a, b, row[0])
    kpd = [(f"kpd.{s}", f"KPD {s}", lambda m, c, s=s: (m.get("hep_metrics") or {}).get(f"kpd_{s}"), 1)
           for s in ("target", "joint")]
    for var, ref in d2_columns():
        for row in kpd:
            c = compare(var, ref, row, closure)
            if c.get("applicable"):
                _add_pair(numbers, f"PAIR.{row[0]}.{_col_id(var, ref)}", c, var, ref, row[0])


def _add_pair(numbers: Numbers, id_: str, c: dict, var, ref, row_id: str) -> None:
    numbers.add(id_, c["value"], item=ITEM, sd=c["sd"], n_seeds=c["n"], t=c["t"], p=c["p"],
                ci95_halfwidth=c["ci95_halfwidth"], per_seed=c["per_seed"], sources=row_sources(c, var, ref, row_id),
                unit="signed difference (larger worse)", note="mean of same-seed differences, + = the first is worse")


def _solver_steps(numbers: Numbers) -> None:
    """STEPS.<metric>.s<N>.<coupling>: the solver sweep's per-step seed mean ± SD (same noise draws at every N)."""
    p = OUT.parent / "solver_steps" / "summary.json"
    for v in load_json(p)["variants"]:
        for n, block in v["steps"].items():
            for key, st in block["metrics"].items():
                per = {s: x for s, x in zip(v["seeds"], st["values"])}
                numbers.add(f"STEPS.{key}.s{n}.{_lab(v['label'])}", st["mean"], item=ITEM, sd=st.get("sd"),
                            n_seeds=st["n"], per_seed=per, solver_steps=int(n), n_events=50_000, m=50,
                            sources=[src(p, f"variants[label={v['label']}].steps.{n}.metrics.{key}")],
                            note="midpoint solver at this step count; the 100-step values reproduce metrics.json")


def _steps_paired(numbers: Numbers) -> None:
    """STEPSD.<metric>.s<N>_vs_s100.<coupling>: same-seed difference of the value at N steps and at 100 steps
    (same noise draws), with its t; + = larger at N steps."""
    p = OUT.parent / "solver_steps" / "summary.json"
    for v in load_json(p)["variants"]:
        ref = v["steps"]["100"]["metrics"]
        for n, block in v["steps"].items():
            if n == "100":
                continue
            for key, st in block["metrics"].items():
                diffs = [a - b for a, b in zip(st["values"], ref[key]["values"])]
                c = paired(diffs)
                numbers.add(f"STEPSD.{key}.s{n}_vs_s100.{_lab(v['label'])}", c["value"], item=ITEM, sd=c["sd"],
                            n_seeds=c["n"], t=c["t"], p=c["p"], ci95_halfwidth=c["ci95_halfwidth"],
                            per_seed={s: d for s, d in zip(v["seeds"], diffs)}, solver_steps=int(n),
                            sources=[src(p, f"variants[label={v['label']}].steps.{n}.metrics.{key}.values"),
                                     src(p, f"variants[label={v['label']}].steps.100.metrics.{key}.values")],
                            unit="signed difference", note=f"value at {n} steps − value at 100 steps, same seed")


def _best_epochs(numbers: Numbers) -> None:
    """RUNX.best_val_epoch.<study>.<label>: the checkpoint epoch (minimum validation loss) per seed (census)."""
    census = OUT / "census" / "runs.json"
    by = {}
    for r in load_json(census)["runs"]:
        for st, lab in zip(r["studies"], r["labels"]):
            if r.get("best_val_epoch") is not None:
                by.setdefault((st, lab), {})[r["seed"]] = (r["best_val_epoch"], r["config_hash"])
    for (st, lab), per in by.items():
        _add_stat(numbers, f"RUNX.best_val_epoch.{st}.{_lab(lab)}", {s: v[0] for s, v in per.items()},
                  [src(census, f"runs[config_hash={h}, seed={s}].best_val_epoch", s) for s, (_, h) in per.items()],
                  unit="epoch", note="epoch of minimum validation loss = the evaluated checkpoint; per_seed holds each")


def _hdr_matched(numbers: Numbers) -> None:
    """HDRM.<row>.<metric>: HDR at 20,000 jets × 20 samples for both MLPs (CFM: its own evaluation; MDN:
    Results/hdr_matched), and the MDN at its own 100,000 × 50, with the rank-KS p-values."""
    keys = ("hdr_max_deviation", "hdr_rank_ks", "hdr_rank_ks_pval", "hdr_n_events", "hdr_n_samples")
    rows = {"cfm_MLP": (handle_runs(("backbone_cfm", "MLP")), "metrics.json", None),
            "mdn_MLP_matched": (handle_runs(("backbone_mdn", "MLP")), "hdr_matched.json", "metrics"),
            "mdn_MLP_own": (handle_runs(("backbone_mdn", "MLP")), "metrics.json", None)}
    for row, (runs, fname, sub) in rows.items():
        for key in keys:
            per, sources = {}, []
            for s, d in runs.items():
                j = load_json(d / fname)
                v = (j[sub] if sub else j).get(key)
                if v is not None:
                    per[s] = float(v)
                    sources.append(src(d / fname, f"{sub}.{key}" if sub else key, s))
            if per:
                _add_stat(numbers, f"HDRM.{row}.{key}", per, sources, note="seed mean ± SD")


def _flavour_fractions(numbers: Numbers) -> None:
    """DATA.flavour_frac.<group>: share of the used pairs (train + val + test of seed 1; the splits partition
    the same jets in every seed)."""
    groups = ("uds", "c", "b", "g")
    ids = {g: [f"DATA.flavour.seed1.{sp}.{g}" for sp in ("train", "val", "test")] for g in groups}
    tot = sum(numbers.get(i)["value"] for g in groups for i in ids[g])
    for g in groups:
        numbers.add(f"DATA.flavour_frac.{g}", sum(numbers.get(i)["value"] for i in ids[g]) / tot, item=ITEM,
                    unit="fraction", sources=[_nsrc(i) for gg in groups for i in ids[gg]],
                    note="seed-1 train + val + test counts of the group / all groups")


def _closure_kept(numbers: Numbers) -> None:
    """D3X.kept_g_uds.<variant>: model g − uds response split / truth's (ratio of seed means)."""
    truth = "D3.truth.logpt_resp_g_minus_uds"
    for id_ in [k for k in numbers.entries if k.startswith("D3.") and k.endswith(".logpt_resp_g_minus_uds") and k != truth]:
        name = id_[len("D3."):-len(".logpt_resp_g_minus_uds")]
        _ratio(numbers, f"D3X.kept_g_uds.{name}", id_, truth, unit="fraction",
               note="model g − uds mean response / truth's, ratio of the seed means (fiducial closure sample)")


def _ratios(numbers: Numbers) -> None:
    """Family ratios of seed means, multiples of the truth-vs-truth floors, and timing ratios."""
    for key in [f"w1_{t}" for t in TARGETS] + [f"kl_{t}" for t in TARGETS] + ["fpd_target", "fpd_joint"]:
        _ratio(numbers, f"RATIO.{key}.mdn.MLP_over_cfm.MLP", f"ABS.backbone_mdn.MLP.{key}", f"ABS.backbone_cfm.MLP.{key}",
               note="MDN MLP / CFM MLP, ratio of the seed means")
    floors = {f"w1_{t}": f"NF.w1_{t}" for t in TARGETS} | {f"kl_{t}": f"NF.kl_{t}" for t in TARGETS} \
        | {"fpd_target": "NF.fpd_target", "fpd_joint": "NF.fpd_joint"}
    for study, label, _ in _variants():
        for key, nf in floors.items():
            aid = f"ABS.{study}.{_lab(label)}.{key}"
            if aid in numbers.entries and nf in numbers.entries:
                _ratio(numbers, f"NFX.{key}.{study}.{_lab(label)}", aid, nf,
                       note="seed mean of the evaluation value / truth-vs-truth floor (Results/analysis/floors)")
    for dev in ("cuda", "cpu"):
        for n in (5, 10, 25, 50, 100):
            _ratio(numbers, f"TIMEX.cfm_over_mdn.{dev}.s{n}", f"TIME.cfm_mlp.{dev}.b4096.s{n}", f"TIME.mdn_mlp.{dev}.b4096",
                   note="CFM MLP at n midpoint steps / MDN MLP, µs per sample at batch 4096 (measured)")
    _ratio(numbers, "TIMEX.cfm_mlp.cuda.s100_over_s50", "TIME.cfm_mlp.cuda.b4096.s100", "TIME.cfm_mlp.cuda.b4096.s50",
           note="linearity of GPU sampling time in the step count")
    for id_ in [k for k in numbers.entries if k.startswith("TIME.cfm.") and ".cuda.b4096.s" in k]:
        lab, n = id_[len("TIME.cfm."):].split(".cuda.b4096.s")
        _ratio(numbers, f"TIMEX.backbone.cfm.{lab}.s{n}", id_, f"TIME.cfm_mlp.cuda.b4096.s{n}",
               note="CFM backbone / CFM MLP, µs per sample at batch 4096 and the same step count (measured)")
    for id_ in [k for k in numbers.entries if k.startswith("TIME.mdn.") and k.endswith(".cuda.b4096")]:
        lab = id_[len("TIME.mdn."):-len(".cuda.b4096")]
        _ratio(numbers, f"TIMEX.backbone.mdn.{lab}", id_, "TIME.mdn_mlp.cuda.b4096",
               note="MDN backbone / MDN MLP, µs per sample at batch 4096 (measured)")


def _zero_shot(numbers: Numbers) -> None:
    """ZW.*: the Z -> q qbar zero-shot widths as multiples of the truth's, the QCD dijet-ratio width they are compared
    with, and the m_jj W1 as a multiple of its truth-vs-truth floor (ratios of stored values)."""
    for tag, qcd in (("cfm_MLP", "coupling:independent"), ("mdn_MLP", "backbone_mdn:MLP")):
        _ratio(numbers, f"ZW.ratio_half_width_over_truth.{tag}", f"Z.ratio.half_width.{tag}", "Z.truth.ratio.half_width",
               note="Z m_jj/m_qq half-width of the model / the Z truth's (seed mean over the truth value)")
        _ratio(numbers, f"ZW.mjj_half_width_over_truth.{tag}", f"Z.mjj.half_width.{tag}", "Z.truth.mjj.half_width",
               note="Z m_jj half-width of the model / the Z truth's (seed mean over the truth value)")
        _ratio(numbers, f"ZW.qcd_ratio_half_width_over_truth.{tag}", f"PHYS.dijet_ratio_parton_half_width.{qcd}",
               "PHYS.truth.dijet_ratio_half_width",
               note="QCD m_jj(jets)/m_jj(partons) half-width of the model / the test truth's (the comparison for the Z excess)")
        _ratio(numbers, f"ZW.mjj_w1_over_floor.{tag}", f"Z.mjj.w1_rel.{tag}", "ZNF.mjj.w1_rel",
               note="Z W1(m_jj)/median of the model / the truth-vs-truth floor (event halves)")


def _couplings(numbers: Numbers) -> None:
    """TRAINX.coupling.<c>_vs_independent: the timing item's same-seed per-epoch ratio as a value of its own;
    RATIO.<metric>.coupling.<c>_over_independent: ratio of seed means; SOLVERX.converged.<c>.k<k>: converged
    steps at tol_c = 1e-4 for each W1 noise-floor multiple k; STEPSX.max_abs_crps_change: the largest
    |CRPS/floor(N) − CRPS/floor(100)| over couplings, targets and N."""
    for v in catalogue():
        if v["study"] != "coupling" or v["is_baseline"]:
            continue
        lab = _lab(v["label"])
        tid = f"TIME.train_epoch_s.{lab}"
        if tid in numbers.entries and numbers.get(tid).get("ratio_to_independent") is not None:
            e = numbers.get(tid)
            per = {int(s): x for s, x in (e.get("ratio_per_seed") or {}).items()}
            numbers.add(f"TRAINX.coupling.{lab}_vs_independent", e["ratio_to_independent"], item=ITEM, unit="ratio",
                        sd=seed_stat(list(per.values()))["sd"] if per else None, n_seeds=len(per) or 1, per_seed=per or None,
                        sources=[_nsrc(tid), _nsrc("TIME.train_epoch_s.independent")],
                        note="training-only time per epoch / independent coupling's, mean of the same-seed ratios")
        for key in [f"w1_{t}" for t in TARGETS] + [f"kl_{t}" for t in TARGETS] + ["fpd_target", "fpd_joint"]:
            _ratio(numbers, f"RATIO.{key}.coupling.{lab}_over_independent", f"ABS.coupling.{lab}.{key}",
                   f"ABS.coupling.independent.{key}", note="coupling / independent, ratio of the seed means")
    conv = OUT / "solver" / "convergence.json"
    for lab, c in load_json(conv)["couplings"].items():
        for k in ("0.5", "1", "2"):
            g = f"tol_c=0.0001,k={k}"
            if g in c["grid"]:
                numbers.add(f"SOLVERX.converged.{_lab(lab)}.k{k}", c["grid"][g], item=ITEM, unit="midpoint steps",
                            n_seeds=len(c["seeds"]), sources=[src(conv, f"couplings.{lab}.grid.{g}")],
                            note="smallest step count meeting the one-sided rule with W1 tolerance k × the noise floor")
    ids = [k for k in numbers.entries if k.startswith("STEPSD.crps_ratio_")]
    if ids:
        top = max(ids, key=lambda k: abs(numbers.get(k)["value"]))
        numbers.add("STEPSX.max_abs_crps_change", abs(numbers.get(top)["value"]), item=ITEM, unit="CRPS/floor",
                    sources=[_nsrc(k) for k in ids], note=f"max over {len(ids)} STEPSD.crps_ratio_* entries; argmax {top}")
        multi = [k for k in ids if (numbers.get(k).get("n_seeds") or 0) >= 3]
        top = max(multi, key=lambda k: abs(numbers.get(k)["value"]))
        numbers.add("STEPSX.max_abs_crps_change.seed_mean_3seed", abs(numbers.get(top)["value"]), item=ITEM,
                    unit="CRPS/floor", sources=[_nsrc(k) for k in multi],
                    note=f"largest |seed-mean CRPS/floor(N) − CRPS/floor(100)| over the three-seed couplings; argmax {top}")
        per = [(abs(v), k, s) for k in multi for s, v in numbers.get(k)["per_seed"].items()]
        v, k, s = max(per)
        numbers.add("STEPSX.max_abs_crps_change.per_seed_3seed", v, item=ITEM, unit="CRPS/floor",
                    sources=[_nsrc(k) for k in multi],
                    note=f"largest single-seed |CRPS/floor(N) − CRPS/floor(100)| over the three-seed couplings; {k}, seed {s}")


def _curve_gaps(numbers: Numbers) -> None:
    """CURVEX.val_gap.<target>.<backbone>.ep<a>_<b>: the CFM backbone's validation-probe CRPS/floor minus the
    MLP's (the independent-coupling runs), same seed, averaged over epochs a–b (Results/analysis/curves/curves.json);
    + = the backbone is worse."""
    p = OUT / "curves" / "curves.json"
    if not p.exists():
        return
    runs = load_json(p)["runs"]
    mlp = {r["seed"]: r for r in runs if r["study"] == "coupling" and r["label"] == "independent"}
    gaps = {}
    for r in runs:
        if r["study"] != "backbone_cfm" or r["seed"] not in mlp:
            continue
        lab = _lab(r["label"].removeprefix("CFM ").replace("–", "-"))
        for t in TARGETS:
            for a, b in ((41, 60), (91, 100)):
                d = np.asarray(r["val_crps_ratio"][t][a - 1:b]) - np.asarray(mlp[r["seed"]]["val_crps_ratio"][t][a - 1:b])
                gaps.setdefault((t, lab, a, b), {})[r["seed"]] = (float(d.mean()), r["label"])
    for (t, lab, a, b), per in gaps.items():
        c = paired([v for v, _ in per.values()])
        numbers.add(f"CURVEX.val_gap.{t}.{lab}.ep{a}_{b}", c["value"], item=ITEM, sd=c["sd"], n_seeds=c["n"], t=c["t"],
                    p=c["p"], ci95_halfwidth=c["ci95_halfwidth"], per_seed={s: v for s, (v, _) in per.items()},
                    unit="CRPS/floor (backbone − MLP)",
                    sources=[src(p, f"runs[study=backbone_cfm, label={name}, seed={s}].val_crps_ratio.{t}", s)
                             for s, (_, name) in per.items()]
                    + [src(p, f"runs[study=coupling, label=independent, seed={s}].val_crps_ratio.{t}", s) for s in per],
                    note=f"validation probe (first 20,000 validation jets, m = 20, 20 steps), mean over epochs {a}–{b}")


def _ll_natural(numbers: Numbers) -> None:
    """LLX.<fam>.<variant>_vs_<fam>.<reference>: log-likelihood difference variant − reference, same seed, + = better
    (D2 stores the opposite sign). MDN: exact mean_log_likelihood; CFM: its Richardson estimate."""
    pairs = [(("backbone_mdn", lab), ("backbone_mdn", "MLP"), "mean_log_likelihood") for lab in ("SwiGLU", "squeeze-expand")]
    pairs += [(("backbone_cfm", "AdaLN-Zero + SwiGLU + bypass"), ("backbone_cfm", "AdaLN-Zero + SwiGLU"),
               "mean_log_likelihood_richardson")]
    fam = {"backbone_mdn": "mdn", "backbone_cfm": "cfm"}
    for var, ref, key in pairs:
        a, b = handle_runs(var), handle_runs(ref)
        seeds = sorted(set(a) & set(b))
        per = {s: load_json(a[s] / "metrics.json")[key] - load_json(b[s] / "metrics.json")[key] for s in seeds}
        c = paired(list(per.values()))
        numbers.add(f"LLX.{fam[var[0]]}.{_lab(var[1])}_vs_{fam[ref[0]]}.{_lab(ref[1])}", c["value"], item=ITEM, sd=c["sd"],
                    n_seeds=c["n"], t=c["t"], p=c["p"], ci95_halfwidth=c["ci95_halfwidth"], per_seed=per,
                    unit="nats per jet (variant − reference; + = better)",
                    sources=[src(a[s] / "metrics.json", key, s) for s in seeds] + [src(b[s] / "metrics.json", key, s) for s in seeds],
                    note="same-seed difference of the mean test log-likelihood")


def _cot_selection(numbers: Numbers) -> None:
    """COT.*: the conditional-OT β selection as run (Results/cot_beta_selection.json): the tolerance, each β's
    seed-1 validation CRPS/floor excess over independent coupling, and the chosen β."""
    import select_cot_beta as scb

    p = OUT.parent / "cot_beta_selection.json"
    sel = load_json(p)
    numbers.add("COT.tolerance", scb.TOLERANCE, item=ITEM, unit="CRPS/floor",
                sources=[dict(file="Experiments/select_cot_beta.py", key="TOLERANCE")],
                note="a β qualifies when its seed-1 validation CRPS/floor (pT and m) is at most this above independent")
    for row in sel["sweep"]:
        b = f"{row['ot_beta']:g}"
        for t, d in row["delta_vs_independent"].items():
            numbers.add(f"COT.val_delta.{t}.β={b}", d, item=ITEM, unit="CRPS/floor", n_seeds=1,
                        sources=[src(p, f"sweep[ot_beta={b}].delta_vs_independent.{t}")],
                        note="seed 1, mean of the last 10 epochs of the 20-step validation probe, minus independent's")
        if row["config"] == sel["chosen"]:
            numbers.add("COT.chosen_beta", row["ot_beta"], item=ITEM, unit="β", sources=[src(p, "chosen")],
                        note="the smallest qualifying β")


def _repaired_logged(numbers: Numbers) -> None:
    """REPAIR.logged.<coupling>: training's logged re-paired fraction (mean over epochs and seeds), where the run
    logged it; REPAIR.logged_minus_posthoc: its difference to the post-hoc value (D1.repaired_frac)."""
    for v in catalogue():
        if v["study"] != "coupling" or v["is_baseline"]:
            continue
        per, sources = {}, []
        for s, d in v["runs"].items():
            h = load_json(d / "losses.json").get("repaired_frac_history")
            if h:
                per[s] = float(np.mean(h))
                sources.append(src(d / "losses.json", "repaired_frac_history (mean over epochs)", s))
        if not per:
            continue
        lab = _lab(v["label"])
        _add_stat(numbers, f"REPAIR.logged.{lab}", per, sources, unit="fraction",
                  note="fraction of rows whose x0 the coupling moved, logged every training batch; mean over epochs")
        post = f"D1.repaired_frac.{lab}"
        if post in numbers.entries:
            numbers.add(f"REPAIR.logged_minus_posthoc.{lab}", numbers.get(f"REPAIR.logged.{lab}")["value"]
                        - numbers.get(post)["value"], item=ITEM, unit="fraction",
                        sources=[_nsrc(f"REPAIR.logged.{lab}"), _nsrc(post)], note="logged − post hoc")


def item_derived(numbers: Numbers) -> None:
    numbers.clear_item(ITEM)
    _abs(numbers)
    _available_skill(numbers)
    _train_minutes(numbers)
    _extra_pairs(numbers)
    _solver_steps(numbers)
    _steps_paired(numbers)
    _best_epochs(numbers)
    _hdr_matched(numbers)
    _flavour_fractions(numbers)
    _closure_kept(numbers)
    _ratios(numbers)
    _zero_shot(numbers)
    _couplings(numbers)
    _cot_selection(numbers)
    _ll_natural(numbers)
    _curve_gaps(numbers)
    _repaired_logged(numbers)
    n = sum(1 for e in numbers.entries.values() if e.get("item") == ITEM)
    print(f"[derived] {n} numbers ({rel(NUMBERS)})")
