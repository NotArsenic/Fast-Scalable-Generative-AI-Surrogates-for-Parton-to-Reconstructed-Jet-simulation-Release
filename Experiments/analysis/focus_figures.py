"""
Focused figures: one question each, few series, from stored JSON only (numbers.json,
run metrics.json, Results/timing). Written to Results/analysis/figures/focus/.

S1 skill ladder: CRPS/floor per target for the reference samplers and the two MLPs;
C1 binning attribution: skill retained (pT response, mass) for the four
   condition-blind or binned couplings, seed dots;
C2 conditional OT: skill retained against the re-paired fraction across β;
M1 calibration vs closure: HDR coverage deviation of three couplings beside the share of
   the g − uds response split each keeps;
F1 per-flavour W1 of the two MLP families;
T1 sampling cost against batch size (measured).
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, Numbers, load_json
from .figstyle import (CFM_C, CPL_C, EM3, FLOOR_EDGE, FLOOR_FILL, GREY_MID, INK, INK2, MARK, MDN_C, RED, TARGET_C, W1, dodge, legend_top, no_minor,
                       plt, pts, save)
from .tables import COUPLINGS, handle_runs

CMD = "python Experiments/run_analysis.py --item focus_figures"
SUB = "focus"
# palette slots (figstyle, Paul Tol): CFM blue, MDN orange, teal, yellow, indigo; RED comes from figstyle
BLUE, ORANGE, AQUA, YELLOW, VIOLET = CFM_C, MDN_C, "#44aa99", "#ddaa33", "#332288"
TARGETS = (("log_pT_resp", r"$p_T$ response"), ("delta_eta", r"$\Delta\eta$"), ("delta_phi", r"$\Delta\phi$"),
           ("log_mass_frac", "mass"))


def _n():
    return {e["id"]: e for e in load_json(NUMBERS)["numbers"]}


def _save(fig, name, data, cmd=CMD):
    (OUT / "figures" / SUB).mkdir(parents=True, exist_ok=True)
    (OUT / "figures" / "data" / SUB).mkdir(parents=True, exist_ok=True)
    save(fig, f"{SUB}/{name}", data, cmd)


def _legend_top(fig, ax=None, **kw):
    """One legend for the whole figure, in a flat row above the panels."""
    return legend_top(fig, ax, **kw)


def _per_seed(e):
    return [v for _, v in sorted((e.get("per_seed") or {}).items())]


def s1_skill_ladder(N) -> None:
    rows = [("Marginal sampler", "reference.marginal", GREY_MID, "o"), ("LookupTable (p_T × |η| × flavour × pileup)", "reference.lookup", INK2, "s"),
            ("MDN MLP", "backbone_mdn.MLP", ORANGE, "D"), ("CFM MLP", "backbone_cfm.MLP", BLUE, "o")]
    p = plt()
    fig, axes = p.subplots(1, 4, figsize=(7.0, 2.3), layout="constrained", sharey=True)
    data = {}
    for ax, (t, tl) in zip(axes, TARGETS):
        for i, (lab, key, c, mk) in enumerate(rows):
            e = N[f"ABS.{key}.crps_ratio_{t}"]
            pts(ax, [e["value"]], [i], xerr=[e["sd"]], color=c, marker=mk, ms=5, lw=1.3)
            data.setdefault(lab, {})[t] = dict(mean=e["value"], sd=e["sd"], seeds=_per_seed(e))
        ax.axvline(1, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_title(tl)
        no_minor(ax, "y")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0].replace("p_T", r"$p_T$").replace("|η|", r"$|\eta|$") for r in rows])
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    # one shared x title, centred on the panels rather than on the figure
    fig.canvas.draw()
    fig.supxlabel("CRPS / floor", fontsize=9.5, x=(axes[0].get_position().x0 + axes[-1].get_position().x1) / 2)
    _save(fig, "S1_skill_ladder", dict(note="1 = no information beyond the marginal; marker = seed mean, bar = ±1 seed SD (ddof = 1)",
                                       ids="ABS.<study>.<label>.crps_ratio_<target>", values=data))
    p.close(fig)


def c1_binning(N) -> None:
    groups = [("minibatch\nOT", "minibatch_OT"), ("$p_T^{\\rm parton}$\nbins", "pT-binned_OT"), ("flavor\nbins", "flavour-binned_OT"),
              ("flavor × $p_T^{\\rm parton}$\nbins", "flavour_×_pT-binned_OT")]
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.8), layout="constrained")
    w, data = 0.38, {}
    for gi, (gl, tag) in enumerate(groups):
        for k, (t, tl, c) in enumerate((("log_pT_resp", r"$p_T$ response", TARGET_C["log_pT_resp"]), ("log_mass_frac", "mass", TARGET_C["log_mass_frac"]))):
            e = N[f"D1.skill_retained.{t}.{tag}"]
            x = gi + (k - 0.5) * w
            ax.bar(x, e["value"] * 100, width=w * 0.94, color=c, label=tl if gi == 0 else None, zorder=2)
            ax.plot([x] * len(_per_seed(e)), np.array(_per_seed(e)) * 100, "o", ms=2.4, color=INK, mew=0, zorder=3)
            ax.text(x, e["value"] * 100 + 3, f"{e['value'] * 100:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
            data.setdefault(gl, {})[t] = dict(mean=e["value"], seeds=_per_seed(e))
    ax.axhline(100, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylabel("skill retained [% of independent]", loc="center", fontsize=8.5)
    ax.set_ylim(0, 118)
    no_minor(ax, "x")
    ax.tick_params(axis="x", top=False)
    legend_top(fig, ax)
    _save(fig, "C1_binning_attribution", dict(ids="D1.skill_retained.<target>.<coupling>", dots="per-seed ratios",
                                              values=data))
    p.close(fig)


def c2_beta(N) -> None:
    pts_ = [("independent", 0.0, "independent")] + [
        (f"β={b}", N[f"D1.repaired_frac.conditional_OT_β={b}"]["value"], f"conditional_OT_β={b}") for b in ("65", "20", "5", "0.6")]
    pts_ += [("minibatch", N["D1.repaired_frac.minibatch_OT"]["value"], "minibatch_OT")]
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.8), layout="constrained")
    data = {}
    for t, tl, mk in (("log_pT_resp", r"$p_T$ response", "o"), ("log_mass_frac", "mass", "s")):
        c = TARGET_C[t]
        xs, ys = [], []
        for lab, rep, tag in pts_:
            e = N[f"D1.skill_retained.{t}.{tag}"]
            single = (e.get("n_seeds") or 0) < 3
            xs.append(rep * 100)
            ys.append(e["value"] * 100)
            ax.plot(rep * 100, e["value"] * 100, mk, ms=5.5, color=c, mfc="white" if single else c, mec=c, mew=1.2, zorder=3)
            data.setdefault(lab, {})[t] = dict(retained=e["value"], repaired=rep, single_seed=single)
        ax.plot(xs, ys, "-", color=c, lw=1.0, label=tl, zorder=2)
    offsets = {"independent": (4, -10, "left"), "β=65": (2, 10, "left"), "β=20": (3, 22, "left"),
               "β=5": (-3, -11, "right"), "β=0.6": (-7, 4, "right"), "minibatch": (-7, 4, "right")}
    for lab, rep, tag in pts_:
        y = N[f"D1.skill_retained.log_mass_frac.{tag}"]["value"] * 100
        dx, dy, ha = offsets[lab]
        ax.annotate(lab + (" †" if lab in ("β=65", "β=20", "β=0.6") else ""), (rep * 100, y), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=7, color=INK)
    ax.set_xlabel("rows whose noise is re-paired [%]")
    ax.set_ylabel("skill retained [% of independent]", loc="center", fontsize=8.5)
    ax.set_ylim(0, 128)
    ax.set_xlim(-6, 106)
    legend_top(fig, ax, extra=[(__import__("matplotlib").lines.Line2D([], [], marker="o", mfc="white", mec=INK2, mew=1.2, ms=5, ls="none"), "single seed (†)")])
    _save(fig, "C2_conditional_ot_tradeoff", dict(ids="D1.skill_retained.*, D1.repaired_frac.*",
                                                  note="hollow = single seed (†)", values=data))
    p.close(fig)


def m1_calibration_vs_closure(N) -> None:
    sel = [("independent (CFM MLP)", "independent", CPL_C["independent"], "o"), ("$p_T^{\\rm parton}$-binned OT", "pT-binned OT", CPL_C["pT-binned_OT"], "D"),
           ("flavor × $p_T^{\\rm parton}$ OT", "flavour × pT-binned OT", CPL_C["flavour_×_pT-binned_OT"], "v"),
           ("minibatch OT", "minibatch OT", CPL_C["minibatch_OT"], "s")]
    levels = np.arange(10, 100, 10)
    p = plt()
    # one column: the HDR coverage curves on top, the share of the g - uds split that each coupling keeps below
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 4.7), layout="constrained", gridspec_kw=dict(height_ratios=[1.6, 1]))
    data = {}
    a.axhline(0, color=INK, lw=0.9, zorder=1)
    for i, (name, lab, c, mk) in enumerate(sel):
        runs = handle_runs(("coupling", lab))
        dev = np.array([[load_json(d / "metrics.json")[f"hdr_coverage_{lv}"] - lv / 100 for lv in levels] for d in runs.values()]) * 100
        m, sd = dev.mean(axis=0), dev.std(axis=0, ddof=1)
        if i == 0:   # the reference: points with their seed SD
            pts(a, levels, m, sd, color=c, marker=mk, ms=4.2, lw=1.0, label=name, zorder=4)
        else:        # the others: lines, to be read against the reference's bars
            a.plot(levels, m, "-", marker=mk, color=c, lw=1.3, ms=3.4, label=name, zorder=3)
        data.setdefault(name, {})["hdr_coverage_minus_nominal_pct"] = dev.tolist()
    a.set_xlabel("nominal HDR level [%]")
    a.set_ylabel("empirical − nominal [%]", loc="center", fontsize=8.5)
    a.set_xlim(0, 100)
    for i, (name, lab, c, mk) in enumerate(sel):
        tag = lab.replace(" ", "_")
        e = N[f"D3X.kept_g_uds.coupling:{tag}"]
        b.barh(i, e["value"] * 100, color=c, height=0.62)
        b.text(e["value"] * 100 + 2, i, f"{e['value'] * 100:.0f}%", va="center", fontsize=7.5, color=INK)
        data[name]["kept_g_uds_split"] = e["value"]
    b.set_yticks(range(len(sel)))
    b.set_yticklabels([s[0].replace(" (CFM MLP)", "") for s in sel], fontsize=8)
    b.set_ylim(len(sel) - 0.45, -0.55)
    b.set_xlim(0, 118)
    b.set_xlabel("g − uds response split kept [%]")
    no_minor(b, "y")
    legend_top(fig, [a], rows=2)
    _save(fig, "M1_calibration_vs_closure", dict(sources="run metrics.json hdr_coverage_<level> (CFM: 20,000 jets x 20); "
                                                          "D3X.kept_g_uds.coupling:<c>", band="independent: ± seed SD; others: seed means",
                                                 values=data))
    p.close(fig)


def f1_per_flavour_w1(N) -> None:
    flav = ["d", "u", "s", "c", "b", "g"]
    p = plt()
    fig, axes = p.subplots(2, 1, figsize=(3.4, 4.5), layout="constrained", sharex=True)  # one column, panels stacked
    data = {}
    for ax, (t, tl) in zip(axes, (TARGETS[0], TARGETS[3])):
        for k, (lab, study, c, mk) in enumerate((("CFM MLP", "backbone_cfm", BLUE, "o"), ("MDN MLP", "backbone_mdn", ORANGE, "D"))):
            runs = handle_runs((study, "MLP"))
            vals = np.array([[load_json(d / "metrics.json")[f"{f}/w1_{t}"] for f in flav] for d in runs.values()]) * 1e3
            x = np.arange(len(flav)) + (k - 0.5) * 0.22
            pts(ax, x, vals.mean(axis=0), vals.std(axis=0, ddof=1), color=c, marker=mk, ms=5, lw=1.3, label=lab)
            data.setdefault(lab, {})[t] = vals.tolist()
        ax.set_xticks(range(len(flav)))
        ax.set_xticklabels(flav)
        ax.set_xlim(-0.6, len(flav) - 0.4)
        ax.set_ylabel(f"{W1}, {tl} [{EM3}]", loc="center", fontsize=8.5)
        ax.set_ylim(bottom=0)
        no_minor(ax, "x")
    axes[1].set_xlabel("parton flavour")
    _legend_top(fig)
    _save(fig, "F1_per_flavour_w1", dict(sources="run metrics.json <flavour>/w1_<target>", band="± seed SD", values=data))
    p.close(fig)


def t1_cost(N) -> None:
    t = load_json(OUT.parent / "timing" / "timing.json")
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.7), layout="constrained")
    data = {}
    for steps, c, mk in ((100, BLUE, "o"), (25, AQUA, "s"), (5, VIOLET, "^")):
        rows = sorted((r["batch"], r["us_per_sample"]) for r in t["fm"]["rows"] if r["device"] == "cuda" and r["n_steps"] == steps)
        ax.plot(*zip(*rows), "-", marker=mk, ms=4, lw=1.3, color=c, label=f"CFM, {steps} steps")
        data[f"cfm_{steps}"] = rows
    rows = sorted((r["batch"], r["us_per_sample"]) for r in t["mdn"]["rows"] if r["device"] == "cuda")
    ax.plot(*zip(*rows), "-", marker="D", ms=3.6, lw=1.3, color=ORANGE, label="MDN")
    data["mdn"] = rows
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size [jets]")
    ax.set_ylabel("GPU time [µs per jet]")
    legend_top(fig, ncol=4, fontsize=6.8, handlelength=1.2, columnspacing=0.8, handletextpad=0.35)
    _save(fig, "T1_sampling_cost", dict(source="Results/timing/timing.json", note="seed-1 checkpoints, one GPU, median of 20 calls",
                                        values=data))
    p.close(fig)


def item_focus_figures(numbers: Numbers) -> None:
    N = _n()
    for f in (s1_skill_ladder, c1_binning, c2_beta, m1_calibration_vs_closure, f1_per_flavour_w1, t1_cost):
        f(N)
    print(f"[focus_figures] wrote {OUT.relative_to(OUT.parent.parent)}/figures/{SUB}/")
