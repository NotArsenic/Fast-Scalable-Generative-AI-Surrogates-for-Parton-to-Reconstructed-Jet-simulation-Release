"""
The statistics engine and the derived tables, all from per-seed values
(metrics.json, the saved-sample analyses, the reference samplers).

D1 skill retained per coupling; D2 metric sensitivity (signed paired t, + = the
variant is worse); D4 the two families with 95% CIs; LL the log-likelihood
under each solver estimate; PSD the per-seed values behind the paired SDs.
"""

from __future__ import annotations

import math

import numpy as np

from .common import OUT, SEEDS, Numbers, catalogue, load_json, paired, rel, src, write_json

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")
TMD = {"log_pT_resp": "pT", "delta_eta": "Δη", "delta_phi": "Δφ", "log_mass_frac": "m"}
TTEX = {"log_pT_resp": r"$p_T$", "delta_eta": r"$\Delta\eta$", "delta_phi": r"$\Delta\phi$", "log_mass_frac": r"$m$"}
TABLES = OUT / "tables"
T_CRIT = {2: 4.302652729911275, 1: 12.706204736174705}


# ---------------------------------------------------------------------------
# Variants and per-seed values
# ---------------------------------------------------------------------------


def handle_runs(h: tuple) -> dict:
    """{seed: run_dir} of a variant handle (study, label) or ("reference", name)."""
    if h[0] == "reference":
        from .baselines import run_dir

        return {s: run_dir(h[1], s) for s in SEEDS if (run_dir(h[1], s) / "metrics.json").exists()}
    for v in catalogue():
        if v["study"] == h[0] and v["label"] == h[1]:
            return dict(v["runs"])
    raise KeyError(h)


def display(h: tuple) -> str:
    import compare_variants as cv

    if h[0] == "reference":
        return {"marginal": "Marginal sampler", "lookup": "LookupTable sampler"}[h[1]]
    fam = "MDN " if h[0] == "backbone_mdn" else ("CFM " if h[0] == "backbone_cfm" else "")
    return fam + cv.DISPLAY.get(h[1], (h[1],))[0]


def _closure():
    p = OUT / "closure" / "closure.json"
    return load_json(p) if p.exists() else None


def _metrics(run_dir):
    return load_json(run_dir / "metrics.json")


def row_specs():
    """D2 rows: (id, markdown label, getter(metrics, ctx) -> value or None, sign; sign = +1 when larger is worse)."""
    rows = []
    for t in TARGETS:
        rows.append((f"crps_ratio.{t}", f"CRPS/floor {TMD[t]}", lambda m, c, t=t: m.get(f"crps_ratio_{t}"), 1))
    rows.append(("log_likelihood", "log-likelihood", lambda m, c: m.get("mean_log_likelihood"), -1))
    for t in TARGETS:
        rows.append((f"w1.{t}", f"W1 {TMD[t]}", lambda m, c, t=t: m.get(f"w1_{t}"), 1))
    for t in TARGETS:
        rows.append((f"kl.{t}", f"KL {TMD[t]}", lambda m, c, t=t: m.get(f"kl_{t}"), 1))
    for s in ("target", "joint"):
        rows.append((f"fpd.{s}", f"FPD {s}", lambda m, c, s=s: (m.get("hep_metrics") or {}).get(f"fpd_{s}"), 1))
    for s in ("marginal", "conditional"):
        rows.append((f"auc.{s}", f"|AUC − 0.5| {s}",
                     lambda m, c, s=s: (None if (m.get("hep_metrics") or {}).get(f"clf_auc_{s}_test") is None
                                        else abs(m["hep_metrics"][f"clf_auc_{s}_test"] - 0.5)), 1))
    rows.append(("hdr.max_deviation", "HDR max deviation", lambda m, c: c.get("hdr", {}).get("hdr_max_deviation", m.get("hdr_max_deviation")), 1))
    rows.append(("hdr.rank_ks", "HDR rank KS", lambda m, c: c.get("hdr", {}).get("hdr_rank_ks", m.get("hdr_rank_ks")), 1))
    for t in TARGETS:
        rows.append((f"pit_ks.{t}", f"PIT KS {TMD[t]}", lambda m, c, t=t: m.get(f"sampled_pit_ks_{t}"), 1))
    for lvl in (50, 80, 90):
        for t in TARGETS:
            rows.append((f"coverage_err.{lvl}.{t}", f"|cov − ideal| {lvl}% {TMD[t]}",
                         lambda m, c, t=t, lvl=lvl: (None if m.get(f"coverage_{t}_{lvl}") is None else
                                                     abs(m[f"coverage_{t}_{lvl}"] - m[f"coverage_ideal_M50_{lvl}"])), 1))
    rows.append(("collapse.m", "|collapse m→m_jet|",
                 lambda m, c: None if m.get("ci_test_log_mass_frac_jet_mass_collapse") is None
                 else abs(m["ci_test_log_mass_frac_jet_mass_collapse"]), 1))
    for q, lab in (("logpt_resp_g_minus_uds", "|closure g−uds response − truth|"),
                   ("logpt_resp_b_minus_uds", "|closure b−uds response − truth|"),
                   ("logpt_resp_c_minus_uds", "|closure c−uds response − truth|"),
                   ("mass_frac_ratio_g_uds", "|closure g/uds mass ratio − truth|")):
        rows.append((f"closure.{q}", lab, lambda m, c, q=q: None if c.get("closure") is None
                     else abs(c["closure"][q] - c["closure_truth"][q]), 1))
    return rows


def row_source_key(row_id: str) -> tuple:
    """(file name in the run directory or None for closure.json, key) that a D2-style row reads."""
    head, _, rest = row_id.partition(".")
    if head == "closure":
        return None, f"runs[<variant>][seed].{rest} − truth[seed].{rest} (absolute value)"
    if head == "coverage_err":
        lvl, t = rest.split(".")
        return "metrics.json", f"coverage_{t}_{lvl} − coverage_ideal_M50_{lvl} (absolute value)"
    key = {"crps_ratio": f"crps_ratio_{rest}", "log_likelihood": "mean_log_likelihood", "w1": f"w1_{rest}",
           "kl": f"kl_{rest}", "fpd": f"hep_metrics/fpd_{rest}", "kpd": f"hep_metrics/kpd_{rest}",
           "auc": f"hep_metrics/clf_auc_{rest}_test (|AUC − 0.5|)", "hdr": f"hdr_{rest}",
           "pit_ks": f"sampled_pit_ks_{rest}",
           "collapse": "ci_test_log_mass_frac_jet_mass_collapse (absolute value)"}[head]
    return "metrics.json", key


def row_sources(c: dict, var: tuple, ref: tuple, row_id: str) -> list:
    """Sources of a paired comparison: the key read from each seed's run of the variant and the reference
    (HDR across families: the MDN's hdr_matched.json; closure rows: closure.json)."""
    fname, key = row_source_key(row_id)
    out = []
    for h in (var, ref):
        runs = handle_runs(h)
        for s in c.get("seeds", []):
            if fname is None:
                out.append(src(OUT / "closure" / "closure.json", key, s))
            elif row_id.startswith("hdr.") and h[0] == "backbone_mdn" and (var[0] == "backbone_mdn") != (ref[0] == "backbone_mdn"):
                out.append(src(runs[s] / "hdr_matched.json", f"metrics.{key}", s))
            else:
                out.append(src(runs[s] / fname, key, s))
    return out


def _ctx(h: tuple, seed: int, run_dir, closure, use_matched_hdr: bool) -> dict:
    ctx = {}
    if closure is not None:
        # closure.json keys a run directory once, by the first variant listing it (the CFM MLP baseline
        # is "coupling:independent"), so look the run up under every variant that shares its directory
        keys = [f"reference:{h[1]}"] if h[0] == "reference" else \
            [f"{h[0]}:{h[1]}"] + [f"{v['study']}:{v['label']}" for v in catalogue() if v["runs"].get(seed) == run_dir]
        key = next((k for k in keys if str(seed) in closure["runs"].get(k, {})), keys[0])
        r = closure["runs"].get(key, {}).get(str(seed))
        if r is not None:
            ctx["closure"], ctx["closure_truth"] = r, closure["truth"][str(seed)]
    if h[0] == "reference":
        ctx["hdr"] = {"hdr_max_deviation": None, "hdr_rank_ks": None}
    elif use_matched_hdr and (run_dir / "hdr_matched.json").exists():
        ctx["hdr"] = load_json(run_dir / "hdr_matched.json")["metrics"]
    return ctx


def per_seed(h: tuple, row, closure, matched_hdr=False) -> dict:
    """{seed: value} of one D2 row for a variant (None where not applicable)."""
    rid, _, get, _ = row
    out = {}
    for s, d in handle_runs(h).items():
        m = _metrics(d)
        if h[0] == "reference" and rid == "log_likelihood":
            out[s] = None
            continue
        out[s] = get(m, _ctx(h, s, d, closure, matched_hdr))
    return out


def compare(var: tuple, ref: tuple, row, closure) -> dict:
    """Signed paired comparison of one row: delta = sign * (variant - reference), same seeds."""
    hdr_row = row[0].startswith("hdr.")
    if var[0] == "reference" and (hdr_row or row[0] == "log_likelihood"):
        return dict(applicable=False, reason="no density")
    is_mdn = lambda h: h[0] == "backbone_mdn"  # noqa: E731
    cross = is_mdn(var) != is_mdn(ref) and var[0] != "reference"
    if cross and row[0] == "log_likelihood":
        # exact MDN log-likelihood on all test jets vs the CFM's ODE estimate on the first 100,000
        return dict(applicable=False, reason="not comparable across families")
    if cross and hdr_row:
        # Cross-family HDR only at matched n x M: the MDN at the CFM's 20,000 x 20 (Results/hdr_matched).
        mdn_h = var if is_mdn(var) else ref
        if not all((d / "hdr_matched.json").exists() for d in handle_runs(mdn_h).values()):
            return dict(applicable=False, reason="no matched-n HDR for this MDN variant")
    v = per_seed(var, row, closure, matched_hdr=cross and hdr_row and is_mdn(var))
    r = per_seed(ref, row, closure, matched_hdr=cross and hdr_row and is_mdn(ref))
    seeds = sorted(s for s in set(v) & set(r) if v[s] is not None and r[s] is not None)
    if not seeds:
        return dict(applicable=False, reason="missing")
    sign = row[3]
    diffs = {s: sign * (v[s] - r[s]) for s in seeds}
    st = paired(list(diffs.values()))
    return dict(applicable=True, seeds=seeds, per_seed=diffs, variant=v, reference=r, **st)


# ---------------------------------------------------------------------------
# Table writers
# ---------------------------------------------------------------------------


_TEX_MATH = {"β": r"\beta", "±": r"\pm", "Δ": r"\Delta", "†": r"^\dagger", "η": r"\eta", "φ": r"\phi",
             "⟨": r"\langle", "⟩": r"\rangle", "²": "^2", "³": "^3", "×": r"\times", "′": "'", "−": "-",
             "µ": r"\mu", "≥": r"\geq", "≤": r"\leq", "→": r"\to", "·": r"\cdot", "√": r"\sqrt{}", "π": r"\pi",
             "σ": r"\sigma", "≈": r"\approx", "∞": r"\infty", "⁻": "^-", "¹": "^1", "₀": "_0"}
_TEX_TEXT = {"–": "--", "—": "---", "§": r"\S{}", "’": "'"}


def tex_safe(s: str) -> str:
    """A table cell or line as compilable LaTeX: outside $...$ escape _ ^ % # and wrap math symbols in $...$;
    inside $...$ map the symbols to their commands. Idempotent."""
    import re

    s = str(s).replace(r"p\_T\textasciicircum{}parton", "p_T^parton").replace("p_T^parton", r"$p_T^{\mathrm{parton}}$")
    out = []
    for i, seg in enumerate(re.split(r"(?<!\\)\$", s)):
        if i % 2:  # math
            out.append("".join(_TEX_MATH.get(ch, ch) for ch in seg))
            continue
        seg = re.sub(r"(?<!\\)([_%#])", r"\\\1", seg)
        seg = re.sub(r"(?<!\\)\^", r"\\textasciicircum{}", seg)
        seg = "".join(_TEX_TEXT.get(ch, f"${_TEX_MATH[ch]}$" if ch in _TEX_MATH else ch) for ch in seg)
        out.append(seg)
    return "$".join(out).replace("$$", "{}")


def write_table(name: str, title: str, header_md: list, header_tex: list, rows_md: list, rows_tex: list,
                notes: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    md = [f"### {title}", "", "| " + " | ".join(header_md) + " |", "|" + "---|" * len(header_md)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows_md]
    md += [""] + [f"- {n}" for n in notes]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    tex = [r"% Generated by Experiments/run_analysis.py; do not edit by hand.", "% Caption notes:"]
    tex += [f"%   {n}" for n in notes]
    tex += [r"\begin{tabular}{l" + "c" * (len(header_tex) - 1) + "}", r"\toprule",
            " & ".join(tex_safe(h) for h in header_tex) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_safe(c) for c in r) + r" \\" for r in rows_tex]
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (TABLES / f"{name}.tex").write_text("\n".join(tex))


SIGN = "−"
T_RES = T_CRIT[2]


def _num(x, scale=1.0, d=2, sign=False):
    if x is None:
        return "—"
    s = f"{x * scale:{'+' if sign else ''}.{d}f}"
    return s.replace("-", SIGN)


def _cell(e, scale=1.0, d=2, sign=False, sd=True, t=False):
    """md text of one numbers.json entry: value [± sd] [(t)] with * when resolved."""
    if e is None:
        return "—"
    s = _num(e["value"], scale, d, sign)
    if sd and e.get("sd") is not None:
        s += f" ± {_num(e['sd'], scale, d)}"
    if t and e.get("t") is not None:
        s += f" ({_num(e['t'], 1, 1, True)}{'*' if abs(e['t']) > T_RES else ''})"
    return s


def _tex(s: str) -> str:
    s = s.replace(SIGN, "$-$").replace("±", r"$\pm$").replace("×", r"$\times$").replace("†", r"$^\dagger$")
    s = s.replace("%", r"\%").replace("*", r"$^*$").replace("p_T^parton", r"$p_T^{\mathrm{parton}}$")
    s = s.replace("Δη", r"$\Delta\eta$").replace("Δφ", r"$\Delta\phi$").replace("–", "--").replace("β", r"$\beta$")
    s = s.replace("10⁻³", r"$10^{-3}$").replace("10⁻⁴", r"$10^{-4}$").replace("10⁻²", r"$10^{-2}$")
    s = s.replace("Δ", r"$\Delta$").replace("µ", r"$\mu$")
    return s.replace("$$", "")


def _write(name: str, title: str, header: list, rows: list, notes: list, ids: list, cmd: str) -> None:
    """A table whose cells are numbers.json entries: .md (with the ids behind every column) and .tex (booktabs)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    md = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += [""] + [f"- {n}" for n in notes] + ["", "numbers.json ids per column:"] + [f"- {c}: `{i}`" for c, i in ids]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    tex = [f"% Generated by {cmd}; do not edit by hand.", "% Caption notes:"] + [f"%   {n}" for n in notes]
    tex += [f"%   ids: {c}: {i}" for c, i in ids]
    tex += [r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(_tex(h) for h in header) + r" \\",
            r"\midrule"] + [" & ".join(_tex(c) for c in r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", ""]
    (TABLES / f"{name}.tex").write_text("\n".join(tex))


def fnum(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


# ---------------------------------------------------------------------------
# D1 skill retained
# ---------------------------------------------------------------------------

COUPLINGS = ["independent", "minibatch OT", "pT-binned OT", "flavour-binned OT", "flavour × pT-binned OT",
             "conditional OT β=0.6", "conditional OT β=5", "conditional OT β=20", "conditional OT β=65"]


def item_d1(numbers: Numbers) -> None:
    import compare_variants as cv

    numbers.clear_item("d1")
    cs = load_json(cv.COUPLING_STATS)
    ind = handle_runs(("coupling", "independent"))
    S_ind = {s: {t: 1 - _metrics(d)[f"crps_ratio_{t}"] for t in TARGETS} for s, d in ind.items()}
    rows_md, rows_tex, out = [], [], {}
    for lab in COUPLINGS:
        runs = handle_runs(("coupling", lab))
        S = {s: {t: 1 - _metrics(d)[f"crps_ratio_{t}"] for t in TARGETS} for s, d in runs.items()}
        single = len(runs) < 3
        ret = {}
        for t in TARGETS:
            if single:
                ret[t] = {s: S[s][t] / S_ind[s][t] for s in S}
                value = float(np.mean(list(ret[t].values())))
            else:
                value = float(np.mean([S[s][t] for s in S]) / np.mean([S_ind[s][t] for s in S]))
                ret[t] = {s: S[s][t] / S_ind[s][t] for s in S}
            per = ret[t]
            numbers.add(f"D1.skill_retained.{t}.{lab.replace(' ', '_')}", value, item="d1", unit="fraction",
                        n_seeds=len(S), per_seed=per,
                        sd=float(np.std(list(per.values()), ddof=1)) if len(per) > 1 else None,
                        sources=[src(d / "metrics.json", f"crps_ratio_{t}", s) for s, d in runs.items()]
                        + [src(d / "metrics.json", f"crps_ratio_{t}", s) for s, d in ind.items()],
                        n_events=50_000, m=50, solver_steps=100,
                        note=("single seed: against seed-1 independent" if single else
                              "ratio of seed means of S = 1 - CRPS/floor; sd is the SD of the per-seed ratios"))
            out.setdefault(lab, {})[t] = value
        settings = _metrics(runs[min(runs)])["model_settings"]
        eff = {k: settings.get(k, dflt) for k, dflt in cs["coupling_defaults"].items()}
        row = next((r for r in cs["rows"] if r["settings"] == eff), None)
        rep = None if row is None else row["repaired_frac"]
        cost = None if row is None else row["cost_rel_independent"]
        for k, val in (("repaired_frac", rep), ("cost_rel_independent", cost)):
            if val is not None:
                numbers.add(f"D1.{k}.{lab.replace(' ', '_')}", val, item="d1", unit="fraction",
                            sources=[src(cv.COUPLING_STATS, f"rows[config={row['config']}].{k}")],
                            note="post hoc, 6 training batches of 16,384 (seed-1 split); not a seed statistic")
        mark = "†" if single else ""
        disp = cv.DISPLAY.get(lab, (lab, lab))
        rows_md.append([disp[0] + (f" {mark}" if mark else ""), len(runs)] + [fnum(out[lab][t] * 100, 1) for t in TARGETS]
                       + [fnum(None if rep is None else rep * 100, 1), fnum(None if cost is None else cost * 100, 1)])
        rows_tex.append([disp[1] + (r"$^\dagger$" if single else ""), len(runs)] + [fnum(out[lab][t] * 100, 1) for t in TARGETS]
                        + [fnum(None if rep is None else rep * 100, 1), fnum(None if cost is None else cost * 100, 1)])
    notes = ["Skill S = 1 − CRPS/floor (global floor, fair estimator, m = 50, first 50,000 test jets, 100 midpoint steps); "
             "skill retained = S_variant / S_independent in %, the ratio of the seed means for the 3-seed rows.",
             "† One seed (seed 1): retained relative to seed-1 independent coupling.",
             "Re-paired: fraction of rows whose noise x0 the coupling moves; transport cost: noise–target cost as % of "
             "independent pairing's, without the conditional-OT β term; both post hoc on 6 training batches of 16,384 "
             "(Experiments/coupling_stats.py)."]
    write_table("D1_skill_retained", "D1. Skill retained per coupling (CFM, MLP)",
                ["coupling", "seeds"] + [f"retained {TMD[t]} [%]" for t in TARGETS] + ["re-paired [%]", "cost [% of indep.]"],
                ["Coupling", "seeds"] + [f"retained {TTEX[t]} [\\%]" for t in TARGETS] + [r"re-paired [\%]", r"cost [\% indep.]"],
                rows_md, rows_tex, notes)


# ---------------------------------------------------------------------------
# D2 metric sensitivity
# ---------------------------------------------------------------------------


def d2_columns():
    cfm = [("backbone_cfm", lab) for lab in ("SwiGLU + LN", "AdaLN-Zero", "AdaLN-Zero + SwiGLU",
                                             "AdaLN-Zero + SwiGLU + bypass", "squeeze-expand")]
    cpl = [("coupling", lab) for lab in ("minibatch OT", "pT-binned OT", "flavour-binned OT",
                                         "flavour × pT-binned OT", "conditional OT β=5")]
    cols = [(v, ("backbone_cfm", "MLP")) for v in cfm] + [(v, ("coupling", "independent")) for v in cpl]
    cols += [(("backbone_mdn", "MLP"), ("backbone_cfm", "MLP"))]
    cols += [(("backbone_mdn", lab), ("backbone_mdn", "MLP")) for lab in ("SwiGLU", "squeeze-expand")]
    cols += [(("reference", n), ("backbone_cfm", "MLP")) for n in ("marginal", "lookup")]
    return cols


def _col_id(var, ref):
    f = lambda h: (h[0].replace("backbone_", "") + "." + h[1]).replace(" ", "_")
    return f"{f(var)}_vs_{f(ref)}"


def item_d2(numbers: Numbers) -> None:
    numbers.clear_item("d2")
    closure = _closure()
    cols = d2_columns()
    res = {}
    rows_md, rows_tex = [], []
    for row in row_specs():
        cells, k, n = [], 0, 0
        for var, ref in cols:
            c = compare(var, ref, row, closure)
            res.setdefault(row[0], {})[_col_id(var, ref)] = c
            if not c.get("applicable"):
                cells.append("n/a")
                continue
            n += 1
            tcrit = T_CRIT.get(len(c["seeds"]) - 1)
            resolved = c["t"] is not None and tcrit is not None and abs(c["t"]) > tcrit
            k += int(resolved)
            cells.append(("—" if c["t"] is None else f"{c['t']:+.1f}" + ("*" if resolved else ""))
                         + (" §" if len(c["seeds"]) < 3 else ""))
            numbers.add(f"D2.{row[0]}.{_col_id(var, ref)}", c["value"], item="d2", sd=c["sd"],
                        n_seeds=len(c["seeds"]), t=c["t"], p=c["p"], ci95_halfwidth=c["ci95_halfwidth"],
                        per_seed=c["per_seed"], unit=f"signed difference ({'larger worse' if row[3] > 0 else 'smaller worse'})",
                        sources=row_sources(c, var, ref, row[0]),
                        note=f"{display(var)} vs {display(ref)}; + = the variant is worse")
        rows_md.append([row[1]] + cells + [f"{k}/{n}"])
        rows_tex.append([row[1].replace("|", "$|$").replace("−", "$-$").replace("→", r"$\to$").replace("%", r"\%")]
                        + [c.replace("*", "$^*$").replace(" §", r"$^\S$") for c in cells] + [f"{k}/{n}"])
    write_json(OUT / "d2" / "sensitivity.json", dict(
        convention="delta = sign * (variant - reference) per seed, so + = the variant is worse; t, p, ci95 over seeds (df = n-1)",
        columns=[dict(id=_col_id(v, r), variant=display(v), reference=display(r)) for v, r in cols],
        rows=[dict(id=r[0], label=r[1], sign=r[3]) for r in row_specs()], cells=res))
    heads = [display(v) + " vs " + display(r) for v, r in cols]
    notes = ["Cells: paired t over seeds (n = 3, df = 2) of the signed difference variant − reference, signed so that "
             "+ means the variant is worse; * |t| > 4.30 (two-sided p < 0.05). Δ, SD, 95% CI and p of every cell: "
             "numbers.json D2.<row>.<column>.",
             "|AUC − 0.5|, |coverage − finite-M ideal|, |collapse| and |closure − truth| are distances to the ideal, so "
             "larger is worse. log-likelihood: larger is better (sign flipped).",
             "HDR: MDN vs CFM uses the MDN at the CFM's n × M (20,000 × 20 jets × samples, Results/hdr_matched); within "
             "a family each model's own evaluation. n/a: the reference samplers have no density (log-likelihood, HDR); "
             "log-likelihood is not compared across families (exact MDN on all test jets vs the CFM's ODE estimate "
             "on the first 100,000).",
             "Reference samplers: drawn from the seed's training targets, evaluated with the models' evaluation code "
             "(Experiments/analysis/baselines.py).",
             "k/n: columns where the row resolves the difference, of the applicable ones.",
             "§ Two seeds (df = 1, resolved at |t| > 12.71): the closure rows of CFM SwiGLU + LN, whose seed-3 "
             "evaluation samples were not re-drawn."]
    write_table("D2_sensitivity", "D2. Metric sensitivity: signed paired t (+ = variant worse)",
                ["metric"] + heads + ["resolved"], ["Metric"] + heads + ["resolved"], rows_md, rows_tex, notes)


# ---------------------------------------------------------------------------
# D4 families
# ---------------------------------------------------------------------------


def item_d4(numbers: Numbers) -> None:
    numbers.clear_item("d4")
    closure = _closure()
    ref = ("backbone_cfm", "MLP")
    vars_ = [("backbone_mdn", "MLP"), ("backbone_mdn", "SwiGLU"), ("backbone_mdn", "squeeze-expand")]
    S_avail = {t: float(np.mean([1 - _metrics(d)[f"crps_ratio_{t}"] for d in handle_runs(ref).values()]))
               for t in TARGETS}
    rows_md = []
    for var in vars_:
        for t in TARGETS:
            row = next(r for r in row_specs() if r[0] == f"crps_ratio.{t}")
            c = compare(var, ref, row, closure)
            pct = c["ci95_halfwidth"] / S_avail[t] * 100
            numbers.add(f"D4.crps_ratio.{t}.{_col_id(var, ref)}", c["value"], item="d4", sd=c["sd"],
                        n_seeds=len(c["seeds"]), t=c["t"], p=c["p"], ci95_halfwidth=c["ci95_halfwidth"],
                        per_seed=c["per_seed"], unit="CRPS/floor (variant − CFM MLP)",
                        ci95_pct_of_available_skill=pct, available_skill=S_avail[t], n_events=50_000, m=50,
                        sources=row_sources(c, var, ref, row[0]),
                        note="available skill = 1 - CRPS/floor of the CFM MLP (seed mean)")
            rows_md.append([display(var), TMD[t], f"{c['value'] * 1e3:+.2f}", f"±{c['ci95_halfwidth'] * 1e3:.2f}",
                            f"{c['t']:+.1f}", f"{c['p']:.3g}", f"{S_avail[t] * 1e3:.1f}", f"{pct:.0f}%"])
    notes = ["Δ = model − CFM MLP in CRPS/floor (×10³), mean of the same-seed differences (n = 3); 95% CI half-width "
             "= 4.30 · SD/√3; available skill = 1 − CRPS/floor of the CFM MLP (×10³); last column: the CI half-width "
             "as % of the available skill. + = the MDN is worse."]
    write_table("D4_families", "D4. Families: MDN − CFM MLP, CRPS/floor",
                ["MDN variant", "target", "Δ ×10³", "95% CI ×10³", "t", "p", "available skill ×10³", "CI / skill"],
                ["MDN variant", "target", r"$\Delta\times10^3$", r"95\% CI $\times10^3$", "$t$", "$p$",
                 r"skill $\times10^3$", r"CI/skill"],
                rows_md, [[c.replace("%", r"\%") for c in r] for r in rows_md], notes)


# ---------------------------------------------------------------------------
# Log-likelihood under each solver estimate
# ---------------------------------------------------------------------------


def item_ll(numbers: Numbers) -> None:
    numbers.clear_item("ll")
    ref = handle_runs(("backbone_cfm", "MLP"))
    est = {"n": "mean_log_likelihood_at_n_steps", "2n": "mean_log_likelihood_at_2n_steps",
           "richardson": "mean_log_likelihood_richardson"}
    rows_md = []
    for v in catalogue():
        if v["family"] != "fm" or v["is_baseline"] or v["study"] == "backbone_cfm_untrained":
            continue
        h = (v["study"], v["label"])
        runs = handle_runs(h)
        cells = [display(h) + (" †" if len(runs) < 3 else ""), len(runs)]
        for e, key in est.items():
            diffs = {s: _metrics(d)[key] - _metrics(ref[s])[key] for s, d in runs.items()}
            st = paired(list(diffs.values()))
            numbers.add(f"LL.{e}.{_col_id(h, ('backbone_cfm', 'MLP'))}", st["value"], item="ll", sd=st["sd"],
                        t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"], n_seeds=len(diffs),
                        per_seed=diffs, unit="nats per jet (variant − CFM MLP)", n_events=100_000,
                        solver_steps={"n": 100, "2n": 200, "richardson": "2*LL(200) - LL(100)"}[e],
                        sources=[src(d / "metrics.json", key, s) for s, d in runs.items()]
                        + [src(ref[s] / "metrics.json", key, s) for s in runs])
            cells.append(f"{st['value'] * 1e3:+.2f}" + (f" ({st['t']:+.1f})" if st["t"] is not None else ""))
        rich = [_metrics(d)["mean_log_likelihood_richardson"] - _metrics(d)["mean_log_likelihood_at_2n_steps"]
                for d in runs.values()]
        cells.append(f"{np.mean(rich) * 1e3:+.2f}")
        rows_md.append(cells)
    corr = [_metrics(d)["mean_log_likelihood_richardson"] - _metrics(d)["mean_log_likelihood_at_2n_steps"] for d in ref.values()]
    notes = ["Δ mean log-likelihood (nats per jet, ×10³) of each CFM variant − CFM MLP, same seed, under the 100-step, "
             "200-step and Richardson (2·LL₂₀₀ − LL₁₀₀) estimates; (t) over 3 seeds († rows: one seed, no t). "
             "First 100,000 test jets; pseudo-midpoint reverse ODE with exact divergence.",
             f"Last column: the variant's own Richardson correction LL_R − LL₂₀₀ (×10³); CFM MLP: {np.mean(corr) * 1e3:+.2f}."]
    write_table("LL_solver_bias", "LL. Log-likelihood differences under each solver estimate",
                ["variant", "seeds", "Δ LL₁₀₀ ×10³ (t)", "Δ LL₂₀₀ ×10³ (t)", "Δ LL_Richardson ×10³ (t)", "own correction ×10³"],
                ["Variant", "seeds", r"$\Delta$LL$_{100}$", r"$\Delta$LL$_{200}$", r"$\Delta$LL$_R$", "correction"],
                rows_md, rows_md, notes)


# ---------------------------------------------------------------------------
# Why the paired SDs differ
# ---------------------------------------------------------------------------


def item_paired_sd(numbers: Numbers) -> None:
    from common.metrics import crps_per_event

    from .common import arrays
    from .samples import samples_of

    numbers.clear_item("paired_sd")
    hs = [("backbone_cfm", "MLP"), ("backbone_cfm", "SwiGLU + LN"), ("backbone_cfm", "AdaLN-Zero"),
          ("backbone_cfm", "AdaLN-Zero + SwiGLU"), ("backbone_cfm", "AdaLN-Zero + SwiGLU + bypass"),
          ("backbone_cfm", "squeeze-expand"), ("backbone_mdn", "MLP")]
    vals = {h: {s: _metrics(d) for s, d in handle_runs(h).items()} for h in hs}
    rows_md = []
    for h in hs:
        rows_md.append([display(h)] + [f"{vals[h][s]['crps_ratio_log_pT_resp']:.5f} / {vals[h][s]['crps_ratio_log_mass_frac']:.5f}"
                                       for s in SEEDS])
    # Monte Carlo SE of the mean per-jet CRPS difference, from the saved samples (pT)
    mc = {}
    for s in SEEDS:
        y = arrays(s)["y"]["test"][:50_000]
        floor = None
        per = {}
        for h in hs:
            d = handle_runs(h)[s]
            if not (d / "eval_samples.npz").exists():
                continue
            c = crps_per_event(y, samples_of(d)["multi"])
            per[h] = c
        from common.metrics import crps_floor_within

        floor = crps_floor_within(y)
        base = per.get(hs[0])
        for h, c in per.items():
            if h == hs[0] or base is None:
                continue
            dd = (c - base) / floor
            mc.setdefault(display(h), {})[s] = dict(se_pT=float(dd[:, 0].std(ddof=1) / math.sqrt(len(dd))),
                                                    se_m=float(dd[:, 3].std(ddof=1) / math.sqrt(len(dd))))
    sds = {}
    for h in hs[1:]:
        for t in ("log_pT_resp", "log_mass_frac"):
            diffs = [vals[h][s][f"crps_ratio_{t}"] - vals[hs[0]][s][f"crps_ratio_{t}"] for s in SEEDS]
            st = paired(diffs)
            sds[(display(h), t)] = st["sd"]
            numbers.add(f"PSD.paired_sd.{t}.{_col_id(h, hs[0])}", st["sd"], item="paired_sd", n_seeds=3,
                        per_seed=dict(zip(SEEDS, diffs)), unit="CRPS/floor",
                        mc_se_per_seed={str(s): mc.get(display(h), {}).get(s, {}).get("se_pT" if t == "log_pT_resp" else "se_m")
                                        for s in SEEDS},
                        sources=[src(d / "metrics.json", f"crps_ratio_{t}", s) for s, d in handle_runs(h).items()],
                        note="SD over seeds of the same-seed difference to the CFM MLP; mc_se: Monte Carlo SE of that "
                             "difference within one seed (per-jet CRPS differences / floor, 50,000 jets, saved samples)")
    write_json(OUT / "paired_sd" / "paired_sd.json", dict(
        per_seed={display(h): {str(s): {t: vals[h][s][f"crps_ratio_{t}"] for t in TARGETS} for s in SEEDS} for h in hs},
        mc_se=mc, paired_sd={f"{k[0]}|{k[1]}": v for k, v in sds.items()}))
    rows_md.append(["paired SD vs CFM MLP (pT / m)", "", "", ""])
    for h in hs[1:]:
        rows_md.append([display(h), f"{sds[(display(h), 'log_pT_resp')]:.2e} / {sds[(display(h), 'log_mass_frac')]:.2e}",
                        "MC SE (seed 1) pT: " + (f"{mc[display(h)][1]['se_pT']:.1e}" if display(h) in mc and 1 in mc[display(h)] else "—"), ""])
    notes = ["CRPS/floor pT / m per seed (global floor, m = 50, 50,000 test jets). Every model at one seed shares the "
             "split and the 50,000 test jets; the CFM variants also share the evaluation noise x0 draws, so a "
             "CFM–CFM difference cancels most of the sampling noise, while the MDN draws its samples differently.",
             "Paired SD: SD over seeds of the same-seed difference to the CFM MLP. MC SE: Monte Carlo standard error "
             "of that difference within one seed, from the per-jet CRPS of the saved samples."]
    write_table("PSD_paired_sd", "PSD. Per-seed CRPS/floor and the paired SDs",
                ["model", "seed 1", "seed 2", "seed 3"], ["Model", "seed 1", "seed 2", "seed 3"], rows_md, rows_md, notes)

