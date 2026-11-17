"""
Jet-physics figures from Results/analysis/physics/physics_samples.json (no data load,
no model). One question each; curves are seed means, bands the seed SD.
Written to Results/analysis/figures/focus/.

The core comparison is the MDN MLP against the CFM MLP (and truth): D1, D2, P1-P6, P8,
P9, G1-G3 and the physics table (tables/T_physics_core) show only those two. The couplings and backbones are ablations
and appear only in their own figures: C4, C5, C16-C23 (couplings, CFM MLP = independent
coupling as the reference) and B11 (backbones, each against its family's MLP).
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, Numbers, load_json, paired, src
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .figstyle import (kin_grid, CPL_C, EM3, FLAVOUR, FLAVOUR_LS, FLAVOUR_MK, FLOOR_EDGE, FLOOR_FILL, GREY_LIGHT, GREY_MID, INK, INK2, SEQUENTIAL,
                       SPREAD_EDGE, SPREAD_FILL, band, dodge, floor_band, gev_axis, legend_top, no_minor, plt, pts, ratio_gap, text_on)
from .focus_figures import AQUA, BLUE, ORANGE, RED, VIOLET, YELLOW, _save
from .tables import _cell, _write

P = OUT / "physics" / "physics_samples.json"
CMD = "python Experiments/run_analysis.py --item physics_figures"
ITEM = "physics_figures"
GREY = INK2
LIGHT = GREY_LIGHT
CFM, MDN = "coupling:independent", "backbone_mdn:MLP"
# core: the two MLPs
CORE = {CFM: ("CFM MLP", BLUE), MDN: ("MDN MLP", ORANGE)}
REF = {"reference:lookup": ("LookupTable", GREY_MID), "reference:marginal": ("Marginal sampler", GREY)}
# coupling ablation (CFM MLP); colours as focus_more.CPL; † = one seed
CPL = {CFM: ("independent (CFM MLP)", CPL_C["independent"]), "coupling:minibatch OT": ("minibatch OT", CPL_C["minibatch_OT"]),
       "coupling:pT-binned OT": ("p_T^parton-binned OT", CPL_C["pT-binned_OT"]), "coupling:flavour-binned OT": ("flavor-binned OT", CPL_C["flavour-binned_OT"]),
       "coupling:flavour × pT-binned OT": ("flavor × p_T^parton OT", CPL_C["flavour_×_pT-binned_OT"]),
       "coupling:conditional OT β=5": ("conditional OT β = 5", CPL_C["conditional_OT_β=5"])}
COT = {"coupling:conditional OT β=0.6": ("conditional OT β = 0.6 †", CPL_C["conditional_OT_β=0.6"]),
       "coupling:conditional OT β=5": ("conditional OT β = 5", CPL_C["conditional_OT_β=5"]),
       "coupling:conditional OT β=20": ("conditional OT β = 20 †", CPL_C["conditional_OT_β=20"]),
       "coupling:conditional OT β=65": ("conditional OT β = 65 †", CPL_C["conditional_OT_β=65"])}
# backbone ablation: each family against its own MLP
BB = {CFM: ("CFM MLP", BLUE), "backbone_cfm:SwiGLU + LN": ("CFM SwiGLU + LN", BLUE), "backbone_cfm:AdaLN-Zero": ("CFM AdaLN-Zero", BLUE),
      "backbone_cfm:AdaLN-Zero + SwiGLU": ("CFM AdaLN-Zero + SwiGLU", BLUE),
      "backbone_cfm:AdaLN-Zero + SwiGLU + bypass": ("CFM AdaLN-Zero + SwiGLU + bypass", BLUE),
      "backbone_cfm:squeeze-expand": ("CFM squeeze–expand", BLUE), MDN: ("MDN MLP", ORANGE),
      "backbone_mdn:SwiGLU": ("MDN SwiGLU", ORANGE), "backbone_mdn:squeeze-expand": ("MDN squeeze–expand", ORANGE)}
G_C, U_C = FLAVOUR["g"], FLAVOUR["uds"]  # gluon, light quark: hues of their own, never the model colours
MK = {CFM: "o", MDN: "D", "reference:lookup": "s"}  # marker per core model
LS = {CFM: "-", MDN: (0, (4.2, 1.8)), "reference:lookup": (0, (1.2, 1.4))}  # line style: overlapping histograms stay readable
TESTS = [  # (label, PHYS quantity, kind, scale, decimals); every test has a truth-vs-truth floor PHYSNF.<quantity>
    ("JES bias, g [×10³]", "jes_bias_mean_g", "bias", 1e3, 2), ("JES bias, uds [×10³]", "jes_bias_mean_uds", "bias", 1e3, 2),
    ("ln(m/p_T) trend bias [×10³]", "mass_bias_mean", "bias", 1e3, 2), ("JER ratio model/truth", "jer_ratio_mean", "ratio", 1, 3),
    ("g/uds ⟨(m/p_T)²⟩, model/truth", "casimir_ratio_model_over_truth", "ratio", 1, 3),
    ("φ profile: correlation r", "phi_corr", "corr", 1, 2), ("φ profile: χ²/ndf", "phi_chi2_ndf", "ratio", 1, 2),
    ("pileup: max response bias [×10³]", "pileup_bias_max", "bias", 1e3, 2),
    ("pileup: m/p_T rise, model/truth", "pileup_rise_ratio", "ratio", 1, 2),
    ("response surface: median abs. Δ, g [×10³]", "surface_absdiff_median_g", "bias", 1e3, 2),
    ("dijet m_jj: W1 / median [%]", "dijet_w1_rel", "bias", 1e2, 2),
    ("m_jj(jets)/m_jj(partons): W1 [×10³]", "dijet_ratio_parton_w1", "bias", 1e3, 2),
    ("outside ΔR < 0.2 [%]", "support_outside_disk", "bias", 1e2, 2)]
NAME_SHORT = {"independent (CFM MLP)": "independent", "minibatch OT": "minibatch", "p_T^parton-binned OT": "$p_T^{\\rm parton}$ bins",
              "flavor-binned OT": "flavor bins", "flavor × p_T^parton OT": "flavor × $p_T^{\\rm parton}$", "conditional OT β = 5": "cond. OT β = 5",
              "conditional OT β = 0.6 †": "cond. OT β = 0.6 †", "conditional OT β = 20 †": "cond. OT β = 20 †", "conditional OT β = 65 †": "cond. OT β = 65 †"}
BETTER = {"bias": "lower", "ratio": "closer to 1", "corr": "higher"}


def _dev(kind, v):
    return (1 - v) if kind == "corr" else (abs(v - 1) if kind == "ratio" else v)


def _floor_dev(N, q, kind):
    """Typical deviation of truth against truth: the floor's mean for an absolute statistic, else its RMS distance
    from the ideal value (1)."""
    e = N[f"PHYSNF.{q}"]
    m, sd = e["value"], e["sd"] or 0.0
    return m if kind == "bias" else float(np.hypot(_dev(kind, m), sd))


def _floor_rms(J, path):
    """RMS over the 15 truth splits of a per-bin difference list (path into splits[k]["bins"])."""
    rows = []
    for s in J["floors"].values():
        for sp in s["splits"]:
            x = sp["bins"]
            for k in path:
                x = x[k]
            rows.append([np.nan if v is None else v for v in x])
    return np.sqrt(np.nanmean(np.array(rows, float) ** 2, axis=0))


def mt(s):
    return s.replace("p_T^parton", r"$p_T^{\rm parton}$").replace("β", r"$\beta$").replace("ln(m/p_T)", r"$\ln(m/p_T)$")


def _tag(key):
    return key.replace(" ", "_")


def _N():
    return {e["id"]: e for e in load_json(NUMBERS)["numbers"]}


def _runs(J, key):
    return [J["runs"][key][s] for s in sorted(J["runs"][key])]


def _truths(J):
    return [J["truth"][s] for s in sorted(J["truth"])]


def _arr(items, f):
    return np.array([[np.nan if v is None else v for v in f(x)] for x in items], dtype=float)


def _ms(a):
    return np.nanmean(a, axis=0), (np.nanstd(a, axis=0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1]))


def _centers(edges):
    e = np.asarray(edges, float)
    return np.sqrt(e[:-1] * e[1:])


def _jes_curve(items, g, var, idx):
    return _arr(items, lambda x: [row[var][idx] for row in x["jes"][g]])


def _hbar(ax, vals, fmt, scale, band_to=None):
    """Horizontal bars (label, numbers entry, colour), seed circles, value text. ``band_to``: the truth-vs-truth floor."""
    if band_to is not None:
        ax.axvspan(0, band_to, fc=FLOOR_FILL, ec="none", lw=0, zorder=0)
        ax.axvline(band_to, color=FLOOR_EDGE, lw=0.7, zorder=0)
    for i, (lab, e, c) in enumerate(vals):
        ax.barh(i, e["value"] * scale, color=c, height=0.6, zorder=2)
        ps = [v for v in (e.get("per_seed") or {}).values() if v is not None]
        ax.plot(np.array(ps) * scale, [i] * len(ps), "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=3)
        right = max([e["value"]] + ps + [0]) * scale
        ax.text(right + 0.03 * ax.get_xlim()[1], i, fmt.format(e["value"] * scale), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([mt(v[0]) for v in vals])
    ax.invert_yaxis()
    ax.set_ylim(len(vals) - 0.45, -0.55)
    no_minor(ax, "y")


def _hist_truth(ax, e, dens, log=False, label="truth"):
    """Truth as a grey-filled histogram with a black outline; the models are drawn over it."""
    base = float(dens[dens > 0].min() / 3) if log else 0.0
    ax.stairs(dens, e, baseline=base, fill=True, fc=SPREAD_FILL, ec=INK, lw=1.0, zorder=1, label=label)
    if log:
        ax.set_ylim(bottom=base)


def _ratio_axis(ax, ylim):
    ax.axhline(1, color=INK, lw=0.9, zorder=1)
    ax.set_ylim(*ylim)
    ax.set_ylabel("model / truth", fontsize=8, loc="center")


# ============================================================================ truth (task section)
def d1_targets(J) -> None:
    labels = [r"response $\ln(p_T^{\rm jet}/p_T^{\rm parton})$", r"$\Delta\eta$ (parity-folded)", r"$\Delta\phi$", r"$\ln(m_{\rm jet}/p_T^{\rm jet})$"]
    p = plt()
    fig, axes = p.subplots(1, 4, figsize=(7.0, 2.2), layout="constrained")
    for k, ax in enumerate(axes):
        e = np.array(J["edges"][f"y{k}"])
        for g in ("g", "uds", "c", "b"):
            h = np.sum([t["targets"][g][f"y{k}"] for t in _truths(J)], axis=0)
            ax.stairs(h / h.sum() / np.diff(e), e, color=FLAVOUR[g], ls=FLAVOUR_LS[g], lw=1.4, label=g)
        ax.set_xlabel(labels[k], fontsize=8, loc="center")
        ax.set_yticks([])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("density (truth)")
    legend_top(fig, axes[0])
    _save(fig, "D1_truth_targets_by_flavour", dict(source="physics_samples.json truth.<seed>.targets"), CMD)
    p.close(fig)


def d2_truth_trends(J) -> None:
    x = _centers(J["pt_edges"])
    T = _truths(J)
    p = plt()
    # one journal column, panels stacked
    fig, axes = p.subplots(2, 1, figsize=(3.4, 4.3), layout="constrained", sharex=True)
    for ax, var, yl in ((axes[0], "y0", "response (median, 16–84%)"), (axes[1], "y3", r"$\ln(m/p_T)$ (median, 16–84%)")):
        for g in ("g", "uds"):
            c = FLAVOUR[g]
            med = _ms(_jes_curve(T, g, var, 1))[0]
            lo, hi = _ms(_jes_curve(T, g, var, 0))[0], _ms(_jes_curve(T, g, var, 2))[0]
            ax.fill_between(x, lo, hi, color=c, alpha=0.13, lw=0)
            ax.plot(x, lo, color=c, lw=0.6, alpha=0.8)
            ax.plot(x, hi, color=c, lw=0.6, alpha=0.8)
            ax.plot(x, med, "-", marker=FLAVOUR_MK[g], color=c, ms=3.6, label=g)
        gev_axis(ax)
        ax.set_xlim(J["pt_edges"][0], J["pt_edges"][-1])
        ax.set_ylabel(yl, loc="center", fontsize=8.5)
    axes[1].set_xlabel(mt("p_T^parton [GeV]"))
    legend_top(fig, axes[0])
    _save(fig, "D2_truth_trends_by_flavour", dict(source="physics_samples.json truth.<seed>.jes"), CMD)
    p.close(fig)


# ============================================================================ core: MDN MLP vs CFM MLP
def _jes_residuals(J, keys, style, flavours, name, note) -> None:
    edges = np.asarray(J["pt_edges"], float)
    x = _centers(edges)
    T = _truths(J)
    p = plt()
    fig, axes = p.subplots(2, len(keys), figsize=(7.0, 4.0), layout="constrained", sharex=True, sharey="row", squeeze=False)
    data = {}
    for j, key in enumerate(keys):
        R = _runs(J, key)
        for i, var in enumerate(("y0", "y3")):
            ax = axes[i, j]
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            if "floors" in J:
                f = np.nanmax(np.vstack([_floor_rms(J, ["jes", g, var]) for g, _ in flavours]), axis=0) * 1e3
                floor_band(ax, edges, f, label="truth vs truth (RMS)")
            for k, (g, c) in enumerate(flavours):
                d = (_jes_curve(R, g, var, 1) - _jes_curve(T[:len(R)], g, var, 1)) * 1e3
                m, s = _ms(d)
                pts(ax, dodge(x, k, len(flavours), 0.06), m, s, color=c, marker=FLAVOUR_MK[g], ms=3.8, lw=1.0, label=g)
                data.setdefault(style[key][0], {})[f"{var}_{g}"] = dict(mean=m.tolist(), sd=s.tolist())
            gev_axis(ax)
            ax.set_xlim(edges[0], edges[-1])
            if i == 0:
                ax.set_title(mt(style[key][0]))
            if i == 1:
                ax.set_xlabel(mt("p_T^parton [GeV]"))
    axes[0, 0].set_ylabel("median response\nmodel − truth [×10³]", loc="center")
    axes[1, 0].set_ylabel(r"median $\ln(m/p_T)$" + "\nmodel − truth [×10³]", loc="center")
    legend_top(fig, rows=1 if len(flavours) < 4 else 2)
    _save(fig, name, dict(note=note, values=data), CMD)
    p.close(fig)


def p2_jes_residuals(J) -> None:
    _jes_residuals(J, [CFM, MDN], CORE, (("g", G_C), ("uds", U_C)), "P2_jes_residuals",
                   "seed mean ± SD of the per-seed median difference, per p_T^parton bin; g and uds; grey: RMS of the same "
                   "difference between two halves of the truth (15 splits; the larger of g and uds)")


def p2c_jes_residuals_cb(J) -> None:
    _jes_residuals(J, [CFM, MDN], CORE, (("c", FLAVOUR["c"]), ("b", FLAVOUR["b"])), "P2c_jes_residuals_c_b",
                   "as P2 for c and b jets")


def p2b_jes_absolute(J) -> None:
    _jes_absolute(J, [CFM, MDN], CORE, "P2b_jes_absolute")


def _jes_absolute(J, keys, style, name) -> None:
    edges = np.asarray(J["pt_edges"], float)
    x = _centers(edges)
    T = _truths(J)
    p = plt()
    fig, axes = p.subplots(2, 1, figsize=(3.4, 4.6), layout="constrained", sharex=True)  # one column, panels stacked
    for ax, var, yl in ((axes[0], "y0", "median response"), (axes[1], "y3", r"median $\ln(m/p_T)$")):
        lo, hi = _ms(_jes_curve(T, "all", var, 0))[0], _ms(_jes_curve(T, "all", var, 2))[0]
        ax.fill_between(x, lo, hi, fc=SPREAD_FILL, ec="none", lw=0, label="truth 16–84%")
        ax.plot(x, lo, color=SPREAD_EDGE, lw=0.7)
        ax.plot(x, hi, color=SPREAD_EDGE, lw=0.7)
        ax.plot(x, _ms(_jes_curve(T, "all", var, 1))[0], "-", color=INK, lw=2, label="truth median")
        for k, key in enumerate(keys):
            ax.plot(x, _ms(_jes_curve(_runs(J, key), "all", var, 1))[0], "--", marker=MK.get(key, "sD^v<>"[k % 6]), color=style[key][1],
                    ms=3.6, lw=1.2, label=mt(style[key][0]))
        gev_axis(ax)
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylabel(yl, loc="center")
    axes[1].set_xlabel(mt("p_T^parton [GeV]"))
    legend_top(fig)
    _save(fig, name, dict(note="all flavours; seed means"), CMD)
    p.close(fig)


def _casimir(J, keys, style, name, legend_loc) -> None:
    x = _centers(J["casimir_edges"])
    T = _arr(_truths(J), lambda t: t["casimir"]["all"])
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 3.0), layout="constrained")
    m, s = _ms(T)
    ax.errorbar(x, m, yerr=s, fmt="o-", color=INK, ms=4, lw=1.6, elinewidth=1.1, capsize=0, label="truth", zorder=3)
    data = {"truth": dict(mean=m.tolist(), sd=s.tolist())}
    for k, key in enumerate(keys):
        mm = _ms(_arr(_runs(J, key), lambda r: r["casimir"]["all"]))[0]
        lab = style[key][0]
        ax.plot(x, mm, "--", marker=MK.get(key, "oDs^vP"[k % 6]), color=style[key][1], ms=3.6, lw=1.2, label=mt(NAME_SHORT.get(lab, lab)))
        data[style[key][0]] = mm.tolist()
    if any(np.nanmax(_arr(_runs(J, k), lambda r: r["casimir"]["all"])) > 1.7 for k in keys):
        ax.axhline(2.25, color=INK2, ls=":", lw=1)
        ax.text(x[0], 2.2, r"$C_A/C_F = 9/4$ (leading order)", fontsize=7, va="top", color=INK2)
    else:
        ax.text(0.03, 0.96, r"leading-order $C_A/C_F = 9/4$ is off scale", transform=ax.transAxes, fontsize=7, va="top", color=INK2)
    ax.set_xlabel(mt("p_T^parton [GeV]"))
    ax.set_ylabel(r"$\langle (m/p_T)^2\rangle_g\,/\,\langle (m/p_T)^2\rangle_{uds}$", loc="center", fontsize=8.5)
    legend_top(fig, ax)
    _save(fig, name, dict(note="all pileup; truth: seed mean ± SD; models: seed means", values=data), CMD)
    p.close(fig)


def p3_casimir(J) -> None:
    _casimir(J, [CFM, MDN], CORE, "P3_casimir_scaling", "lower right")


def _phi_panels(J, keys, style, name, ncols) -> None:
    e = np.array(J["edges"]["jet_phi"])
    T = _arr(_truths(J), lambda t: t["phi"]["mean_minus_global"]) * 1e3
    N = _N()
    nrows = int(np.ceil(len(keys) / ncols))
    p = plt()
    # one column when ncols == 1 (panels stacked), else the full text width
    fig, axes = p.subplots(nrows, ncols, figsize=(3.4 if ncols == 1 else 7.0, 1.88 * nrows + 0.3 if ncols == 1 else 2.1 * nrows + 0.2),
                           layout="constrained", sharex=True, sharey=True, squeeze=False)
    tm, ts = _ms(T)
    for ax, key in zip(axes.flat, keys):
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        band(ax, e, tm - ts, tm + ts, label="truth, seed SD")
        ax.stairs(tm, e, color=INK, lw=1.2, zorder=3, label="truth")
        mm, _ = _ms(_arr(_runs(J, key), lambda r: r["phi"]["mean_minus_global"]) * 1e3)
        ax.stairs(mm, e, color=style[key][1], lw=1.2, zorder=4, label=mt(style[key][0]) if ncols == 1 else "_model")
        cid = f"PHYS.phi_corr.{_tag(key)}"
        ax.set_title(mt(style[key][0]) + (f"   (r = {N[cid]['value']:.2f})" if cid in N else ""))
    extra = []
    if "PHYSNF.phi_corr" in N and ncols > 1:  # in one column the ceiling is given in the caption
        extra.append((Line2D([], [], color="none"), f"truth half vs truth half: r = {N['PHYSNF.phi_corr']['value']:.2f} ± {N['PHYSNF.phi_corr']['sd']:.2f}"))
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"jet $\phi$ [rad]")
    for ax in axes.flat:
        ax.set_xlim(e[0], e[-1])
    for ax in axes[:, 0]:
        ax.set_ylabel("mean response − global [×10³]", loc="center", fontsize=8.5 if ncols == 1 else (9 if nrows == 1 else 7.5))
    legend_top(fig, list(axes.flat), extra=extra)
    _save(fig, name, dict(note="36 jet-phi bins; band: truth seed SD; r: correlation of the seed-mean profiles (PHYS.phi_corr)"), CMD)
    p.close(fig)


def p4_phi(J) -> None:
    _phi_panels(J, [CFM, MDN], CORE, "P4_phi_profile", 1)


def p5_dijet(J, wide=True) -> None:
    e = np.array(J["edges"]["mjj"])
    x = _centers(e)
    T = np.array([t["dijet"]["hist"] for t in _truths(J)], float).sum(0)
    N = _N()
    p = plt()
    if wide:  # histogram and ratio on the left, the W1 bars on the right
        fig = p.figure(figsize=(7.0, 3.1), layout="constrained")
        ax = fig.subplot_mosaic([["d", "w"], ["r", "w"]], gridspec_kw=dict(height_ratios=[2.6, 1], width_ratios=[1.5, 1]))
    else:  # one column, stacked, with a spacer row so the ratio panel's x label clears the bar panel
        fig = p.figure(figsize=(3.4, 5.4), layout="constrained")
        ax = fig.subplot_mosaic([["d"], ["r"], ["."], ["w"]], gridspec_kw=dict(height_ratios=[2.4, 1, 0.3, 1.8]))
    _hist_truth(ax["d"], e, T / T.sum() / np.diff(e), log=True)
    data = {}
    for key, (lab, c) in CORE.items():
        R = np.array([r["dijet"]["hist"] for r in _runs(J, key)], float).sum(0)
        ax["d"].stairs(R / R.sum() / np.diff(e), e, color=c, lw=1.5, ls=LS[key], zorder=3, label=lab)
        ok = T >= 300
        ax["r"].plot(x[ok], ((R / R.sum()) / (T / T.sum()))[ok], MK[key], ls="none", ms=2.8 if wide else 2.6, color=c, zorder=3)
        data[lab] = R.tolist()
    ax["d"].set_xscale("log")
    ax["d"].set_yscale("log")
    ax["d"].set_ylabel("density [1/GeV]", loc="center")
    ax["d"].tick_params(labelbottom=False)
    ax["r"].set_xscale("log")
    ax["r"].set_xlim(ax["d"].get_xlim())
    _ratio_axis(ax["r"], (0.9, 1.1))
    ax["r"].set_xlabel(r"dijet mass $m_{jj}$ [GeV]")
    ratio_gap(fig, h_pad=0.0, hspace=0.0)
    vals = [(lab, N[f"PHYS.dijet_w1_rel.{_tag(k)}"], c) for k, (lab, c) in {**CORE, **REF}.items()]
    ax["w"].set_xlim(0, max(v[1]["value"] for v in vals) * 100 * 1.3)
    _hbar(ax["w"], vals, "{:.2f}%", 100, band_to=N["PHYSNF.dijet_w1_rel"]["value"] * 100 if "PHYSNF.dijet_w1_rel" in N else None)
    ax["w"].set_xlabel(r"$W_{\mathrm{1}}(m_{jj})$ / median $m_{jj}$ [%]")
    if wide:
        ax["w"].set_title("reference samplers in grey", fontsize=7.5, color=INK2)
    legend_top(fig, [ax["d"]], extra=[(Patch(fc=FLOOR_FILL, ec=FLOOR_EDGE, lw=0.7), "truth vs truth floor")])
    _save(fig, "P5_dijet_mass", dict(note="test events with exactly two matched jets; seeds summed; ratio only where truth has 300+ events",
                                    ids="PHYS.dijet_w1_rel.<model>", values=data), CMD)
    p.close(fig)


def p10_dijet_ratio(J) -> None:
    """The dijet test without the conditioner: per-event m_jj(jets) / m_jj(partons)."""
    e = np.array(J["edges"]["mjj_ratio"])
    x = 0.5 * (e[:-1] + e[1:])
    T = np.array([t["dijet"]["ratio_parton_hist"] for t in _truths(J)], float).sum(0)
    N = _N()
    p = plt()
    fig = p.figure(figsize=(7.0, 3.1), layout="constrained")
    ax = fig.subplot_mosaic([["d", "w"], ["r", "w"]], gridspec_kw=dict(height_ratios=[2.6, 1], width_ratios=[1.5, 1]))
    _hist_truth(ax["d"], e, T / T.sum() / np.diff(e))
    D = np.array([t["dijet"]["decorrelated"]["ratio_parton_hist"] for t in _truths(J)], float).sum(0)
    ax["d"].stairs(D / D.sum() / np.diff(e), e, color=INK2, lw=1.1, ls=(0, (1.5, 1.5)), zorder=2, label="truth, jet pair decorrelated")
    data = {"truth_decorrelated": D.tolist()}
    for key, (lab, c) in {**CORE, "reference:lookup": REF["reference:lookup"]}.items():
        R = np.array([r["dijet"]["ratio_parton_hist"] for r in _runs(J, key)], float).sum(0)
        ax["d"].stairs(R / R.sum() / np.diff(e), e, color=c, lw=1.5, ls=LS[key], zorder=3, label=lab)
        ok = T >= 300
        ax["r"].plot(x[ok], ((R / R.sum()) / (T / T.sum()))[ok], MK[key], ls="none", ms=2.8, color=c, zorder=3)
        data[lab] = R.tolist()
    ax["d"].set_ylabel("density")
    ax["d"].tick_params(labelbottom=False)
    ax["r"].set_xlim(ax["d"].get_xlim())
    _ratio_axis(ax["r"], (0.6, 1.8))
    ax["r"].set_xlabel(r"$m_{jj}$(jets) / $m_{jj}$(partons), per event")
    ratio_gap(fig)
    vals = [(lab, N[f"PHYS.dijet_ratio_parton_w1.{_tag(k)}"], c) for k, (lab, c) in {**CORE, **REF}.items()]
    vals.append(("truth, pair decorrelated", N["PHYS.truth.dijet_decorrelated_ratio_parton_w1"], LIGHT))
    ax["w"].set_xlim(0, max(v[1]["value"] for v in vals) * 1e3 * 1.3)
    fl = N["PHYSNF.dijet_ratio_parton_w1"]
    _hbar(ax["w"], vals, "{:.2f}", 1e3, band_to=fl["value"] * 1e3)
    ax["w"].set_xlabel(r"$W_{\mathrm{1}}$ of the ratio to truth's [$\times\mathrm{10^{-3}}$]")
    legend_top(fig, [ax["d"]], extra=[(Patch(fc=FLOOR_FILL, ec=FLOOR_EDGE, lw=0.7), f"truth vs truth floor ({fl['value'] * 1e3:.2f})")])
    _save(fig, "P10_dijet_ratio_to_partons", dict(note="test events with exactly two matched jets; seeds summed; yellow band: the truth "
                                                       "split-half floor; dotted: truth with jet B's targets permuted within "
                                                       "p_T^parton x |eta| x flavour cells (the within-event correlation removed)", ids="PHYS.dijet_ratio_parton_w1.<model>, PHYSNF.dijet_ratio_parton_w1",
                                                  values=data), CMD)
    p.close(fig)


def p1_kinematics(J) -> None:
    vars_ = [("jet_pt", r"jet $p_T$ [GeV]", True), ("jet_eta", r"jet $\eta$", False), ("jet_phi", r"jet $\phi$ [rad]", False),
             ("jet_energy", "jet energy [GeV]", True), ("jet_mass", "jet mass [GeV]", True)]
    p = plt()
    fig = p.figure(figsize=(7.0, 4.9), layout="constrained")
    axes = kin_grid(fig)
    for j, (v, xl, logx) in enumerate(vars_):
        e = np.array(J["edges"][v])
        T = np.array([t["kin"][v] for t in _truths(J)], float).sum(0)
        _hist_truth(axes[0, j], e, T / T.sum() / np.diff(e), log=logx)
        for key, (lab, c) in CORE.items():
            R = np.array([r["kin"][v] for r in _runs(J, key)], float).sum(0)
            axes[0, j].stairs(R / R.sum() / np.diff(e), e, color=c, lw=1.3, ls=LS[key], zorder=3, label=lab)
            ok = T >= 300  # bins with enough truth jets for a readable ratio
            xc = 0.5 * (e[:-1] + e[1:])
            axes[1, j].plot(xc[ok], ((R / R.sum()) / np.maximum(T / T.sum(), 1e-12))[ok], MK[key], ls="none", ms=2.2, color=c, zorder=3)
        axes[1, j].axhline(1, color=INK, lw=0.8, zorder=1)
        axes[1, j].set_ylim(0.9, 1.1)
        axes[1, j].set_xlabel(xl, fontsize=8, loc="center")
        axes[0, j].set_yticks([])
        axes[0, j].yaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        if logx:
            axes[0, j].set_xscale("log")
            axes[0, j].set_yscale("log")
            axes[0, j].set_ylim(bottom=float((T / T.sum() / np.diff(e))[T > 0].min() / 3))
        for ax in axes[:, j]:
            ax.tick_params(labelsize=7)
    for j in (0, 3):
        axes[1, j].set_ylabel("model / truth", fontsize=8, loc="center")
    for j in (1, 2, 4):
        axes[1, j].set_yticklabels([])
    ratio_gap(fig)
    legend_top(fig, axes[0, 0])
    _save(fig, "P1_jet_kinematics", dict(note="reconstructed jets (common.features.reconstruct_jet), all test jets, seeds summed"), CMD)
    p.close(fig)


def _pileup(J, keys, style, name, wide=False) -> None:
    e = J["pileup_edges"]
    x = np.arange(len(e) - 1)
    T = _truths(J)
    p = plt()
    # wide: the two panels side by side across the text width; otherwise stacked in one column
    if wide:
        fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    else:
        fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 3.25), layout="constrained", sharex=True)
    tm = _ms(_arr(T, lambda t: [r["massfrac_mean"] for r in t["pileup"]]))[0]
    b.plot(x, tm, "-", marker="o", color=INK, lw=1.6, ms=4, label="truth")
    a.axhline(0, color=INK2, lw=0.8, zorder=1)
    if "floors" in J:
        floor_band(a, np.arange(len(x) + 1) - 0.5, _floor_rms(J, ["pileup_y0"]) * 1e3, label="truth vs truth (RMS)")
    for k, key in enumerate(keys):
        R = _runs(J, key)
        d = (_arr(R, lambda r: [q["y0_median"] for q in r["pileup"]]) - _arr(T[:len(R)], lambda t: [q["y0_median"] for q in t["pileup"]])) * 1e3
        m, s = _ms(d)
        mk = MK.get(key, "sD^v<>"[k % 6])
        pts(a, dodge(x, k, len(keys), 0.07, log=False), m, s, color=style[key][1], marker=mk, ms=4.5, lw=1.1, label=mt(style[key][0]))
        b.plot(x, _ms(_arr(R, lambda r: [q["massfrac_mean"] for q in r["pileup"]]))[0], "--", marker=mk, color=style[key][1],
               ms=3.8, lw=1.2, label=mt(style[key][0]))
    for ax in (a, b):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{e[i]}–{e[i + 1]}" for i in x])
        ax.set_xlim(-0.5, len(x) - 0.5)
        no_minor(ax, "x")
        if wide:
            ax.set_xlabel("pileup (nTrueInt)")
    if not wide:
        b.set_xlabel("pileup (nTrueInt)")
    a.set_ylabel("median response: model − truth [×10³]" if wide else "median response\nmodel − truth [×10³]", loc="center", fontsize=8.5)
    b.set_ylabel(r"mean $m/p_T$", loc="center")
    legend_top(fig, [b, a])
    _save(fig, name, dict(note="seed mean ± SD (%s); seed means (%s)" % (("left", "right") if wide else ("top", "bottom"))), CMD)
    p.close(fig)


def p6_pileup(J) -> None:
    _pileup(J, [CFM, MDN], CORE, "P6_pileup_dependence", wide=False)


def p8_jer(J) -> None:
    """Resolution: model/truth ratio of half the 16-84% width per p_T^parton bin, g and uds (absolute widths: D2's bands)."""
    edges = np.asarray(J["pt_edges"], float)
    x = _centers(edges)
    T = _truths(J)
    p = plt()
    fig, axes = p.subplots(2, 2, figsize=(7.0, 4.0), layout="constrained", sharex=True, sharey="row")
    data = {}

    def width(items, g, var):
        return (_jes_curve(items, g, var, 2) - _jes_curve(items, g, var, 0)) / 2

    for j, (key, (lab, _)) in enumerate(CORE.items()):
        R = _runs(J, key)
        for i, (var, title) in enumerate((("y0", "response"), ("y3", r"$\ln(m/p_T)$"))):
            ax = axes[i, j]
            ax.axhline(1, color=INK, lw=0.9, zorder=1)
            for k, g in enumerate(("g", "uds")):
                m, s_ = _ms(width(R, g, var) / width(T[:len(R)], g, var))
                pts(ax, dodge(x, k, 2, 0.06), m, s_, color=FLAVOUR[g], marker=FLAVOUR_MK[g], ms=3.8, lw=1.0, label=g)
                data[f"{lab}_{var}_{g}"] = dict(mean=m.tolist(), sd=s_.tolist())
            gev_axis(ax)
            ax.set_xlim(edges[0], edges[-1])
            if i == 0:
                ax.set_title(lab)
            if i == 1:
                ax.set_xlabel(mt("p_T^parton [GeV]"))
    axes[0, 0].set_ylabel("response width\nmodel / truth", loc="center")
    axes[1, 0].set_ylabel(r"$\ln(m/p_T)$ width" + "\nmodel / truth", loc="center")
    legend_top(fig)
    _save(fig, "P8_jer", dict(note="per-seed ratio of half the 16–84% interval, model over truth, per p_T^parton bin; mean ± seed SD",
                             values=data), CMD)
    p.close(fig)


def _fiducial(J, panels, name) -> None:
    e = np.array(J["edges"]["y0_fid"])
    p = plt()
    n = len(panels)
    if n <= 3:  # one column, panels stacked
        fig, axes = p.subplots(n, 1, figsize=(3.4, 1.2 * n + 0.55), layout="constrained", sharex=True, sharey=True)
    else:
        rows = (n + 2) // 3
        fig, axes = p.subplots(rows, 3, figsize=(7.0, 1.75 * rows + 0.5), layout="constrained", sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (lab, items) in zip(axes, panels):
        for g in ("g", "uds"):
            h = np.array([x["fiducial"][g] for x in items], float).sum(0)
            ax.stairs(h / h.sum() / np.diff(e), e, color=FLAVOUR[g], lw=1.4, label=g)
        ax.text(0.04, 0.93, mt(lab), transform=ax.transAxes, fontsize=8, va="top", ha="left")
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
        ax.set_ylim(bottom=0)
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes[max(0, n - 3 if n > 3 else n - 1):n]:
        ax.set_xlabel("response", fontsize=8, loc="center")
    for ax in axes[:n:(1 if n <= 3 else 3)]:
        ax.set_ylabel("density")
    legend_top(fig, axes[0])
    _save(fig, name, dict(note="jets with 90–110 GeV p_T^parton, |eta| < 2.4; seeds summed"), CMD)
    p.close(fig)


def p9_fiducial(J) -> None:
    _fiducial(J, [("truth", _truths(J))] + [(lab, _runs(J, k)) for k, (lab, _) in CORE.items()], "P9_flavour_response_fiducial")


def _radial(h, e1, e2):
    """Areal density per |Δ| annulus from the (Δη, Δφ) histogram; bins that straddle r = 0.2 are left out."""
    c1, c2 = 0.5 * (e1[:-1] + e1[1:]), 0.5 * (e2[:-1] + e2[1:])
    w1, w2 = np.diff(e1)[0], np.diff(e2)[0]
    X, Y = np.meshgrid(c1, c2, indexing="ij")
    near = np.hypot(np.maximum(np.abs(X) - w1 / 2, 0), np.maximum(np.abs(Y) - w2 / 2, 0))
    far = np.hypot(np.abs(X) + w1 / 2, np.abs(Y) + w2 / 2)
    keep = (far <= 0.2) | (near > 0.2)
    r = np.hypot(X, Y)
    dens = h / h.sum() / (w1 * w2)
    redges = np.arange(0, 0.2801, 0.01)
    out = []
    for lo, hi in zip(redges[:-1], redges[1:]):
        sel = keep & (r >= lo) & (r < hi)
        out.append(float(dens[sel].mean()) if sel.any() else np.nan)
    return 0.5 * (redges[:-1] + redges[1:]), np.array(out)


def g1_support(J) -> None:
    e1, e2 = np.array(J["edges"]["y1"]), np.array(J["edges"]["y2"])
    N = _N()
    p = plt()
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 4.6), layout="constrained", gridspec_kw=dict(height_ratios=[1.5, 1]))  # one column, stacked
    rc, td = _radial(np.array([t["joint"]["y1_y2"] for t in _truths(J)], float).sum(0), e1, e2)
    a.plot(rc[td > 0], td[td > 0], "-", marker="o", color=INK, lw=1.8, ms=2.8, label="truth")
    data = {"r": rc.tolist(), "truth": td.tolist()}
    for k, (key, (lab, c)) in enumerate(CORE.items()):
        _, md = _radial(np.array([r["joint"]["y1_y2"] for r in _runs(J, key)], float).sum(0), e1, e2)
        a.plot(rc[md > 0], md[md > 0], "-", marker=MK[key], color=c, lw=1.3, ms=3.2, label=lab)
        data[lab] = md.tolist()
    a.axvline(0.2, color=INK2, ls=":", lw=1.1)
    a.text(0.204, 0.96, r"$\Delta R$ = 0.2", color=INK2, fontsize=7.5, va="top", transform=a.get_xaxis_transform())
    a.set_yscale("log")
    a.set_xlabel(r"$\sqrt{\Delta\eta^2 + \Delta\phi^2}$ of the sample")
    a.set_ylabel("areal density (share per unit area)", loc="center", fontsize=8)
    vals = [(lab, N[f"PHYS.support_outside_disk.{_tag(k)}"], c) for k, (lab, c) in CORE.items()]
    b.set_xlim(0, max(v[1]["value"] for v in vals) * 100 * 1.35)
    _hbar(b, vals, "{:.2f}%", 100)
    b.set_xlabel(r"samples outside the $\Delta R$ < 0.2 disk [%]")
    legend_top(fig, [a])
    _save(fig, "G1_support_leakage", dict(ids="PHYS.support_outside_disk.<model>",
                                         note="top: mean areal density per 0.01 annulus from the 60 x 60 (Δη, Δφ) histogram on [-0.2, 0.2]², "
                                              "bins that straddle r = 0.2 left out, beyond 0.2 only the square's corners; bottom: share outside "
                                              "the disk before the reconstruction clamp, seed dots", values=data), CMD)
    p.close(fig)


def _h2(items, key):
    return np.array([x["joint"][key] for x in items], float).sum(0)


def g2_joint(J) -> None:
    e0, e3, e1, e2 = (np.array(J["edges"][k]) for k in ("y0", "y3", "y1", "y2"))
    panels = [("truth", _truths(J), INK)] + [(lab, _runs(J, k), c) for k, (lab, c) in CORE.items()]
    p = plt()
    fig, axes = p.subplots(2, 3, figsize=(7.0, 4.5), layout="constrained")
    for j, (lab, items, c) in enumerate(panels):
        for i, (key, ex, ey, xl, yl) in enumerate((("y0_y3", e0, e3, "response", r"$\ln(m/p_T)$"), ("y1_y2", e1, e2, r"$\Delta\eta$", r"$\Delta\phi$"))):
            h = _h2(items, key)
            h = h / h.sum()
            ax = axes[i, j]
            ax.pcolormesh(ex, ey, np.log10(np.maximum(h, 1e-7)).T, cmap="Greys", vmin=-6, vmax=np.log10(h.max()), shading="flat", rasterized=True)
            if j > 0:
                t = _h2(_truths(J), key)
                t = t / t.sum()
                xc, yc = 0.5 * (ex[:-1] + ex[1:]), 0.5 * (ey[:-1] + ey[1:])
                ax.contour(xc, yc, np.log10(np.maximum(t, 1e-7)).T, levels=[-5, -4, -3], colors=[INK2], linewidths=0.7, linestyles="--")
                ax.contour(xc, yc, np.log10(np.maximum(h, 1e-7)).T, levels=[-5, -4, -3], colors=[c], linewidths=1.1)
            if key == "y1_y2":
                th = np.linspace(0, 2 * np.pi, 200)
                ax.plot(0.2 * np.cos(th), 0.2 * np.sin(th), color=RED, lw=0.9, ls=":")
                ax.set_aspect("equal")
            if i == 0:
                ax.set_title(lab)
            ax.set_xlabel(xl, loc="center")
            if j == 0:
                ax.set_ylabel(yl, loc="center")
            ax.tick_params(labelsize=7)
    _save(fig, "G2_joint_shapes", dict(note="2-D densities, all test jets, seeds summed; grey: log density; contours at 1e-3, 1e-4, 1e-5 "
                                            "of the bin probability (truth grey, model coloured); red dotted: the ΔR = 0.2 disk"), CMD)
    p.close(fig)


def _surface(J, flavour, key):
    shape = (len(J["surface_pt"]) - 1, len(J["surface_eta"]) - 1)
    items = _truths(J) if key is None else _runs(J, key)
    return np.nanmean(_arr(items, lambda x: [v for row in x["surface"][flavour] for v in row]), 0).reshape(shape)


def _surface_axes(ax, J, Z, cmap, lim, fig, title, cbar=True):
    pe, ee = J["surface_pt"], J["surface_eta"]
    shape = Z.shape
    if lim is None:
        im = ax.pcolormesh(range(shape[1] + 1), range(shape[0] + 1), Z, cmap=cmap, shading="flat", rasterized=True)
    else:
        im = ax.pcolormesh(range(shape[1] + 1), range(shape[0] + 1), np.clip(Z, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim, shading="flat",
                           rasterized=True)
    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=7, length=3)
        cb.outline.set_linewidth(0.6)
        cb.set_label("" if lim is None else "×10³", fontsize=8)
    ax.set_title(mt(title), fontsize=8)
    ax.set_xticks(np.arange(shape[1]) + 0.5)
    ax.set_xticklabels([f"{ee[i]:g}–{ee[i + 1]:g}" for i in range(shape[1])], fontsize=6.5)
    ax.set_yticks(np.arange(shape[0]) + 0.5)
    ax.set_yticklabels([f"{pe[i]}–{pe[i + 1]}" for i in range(shape[0])], fontsize=6.5)
    ax.set_xlabel(r"$|\eta_{\rm parton}|$", loc="center", fontsize=8)
    ax.tick_params(which="both", length=0)
    return im


def g3_surface(J) -> None:
    p = plt()
    fig, axes = p.subplots(2, 3, figsize=(7.0, 4.6), layout="constrained")
    data = {}
    for i, (g, gl) in enumerate((("g", "g"), ("uds", "uds"))):
        tm = _surface(J, g, None)
        _surface_axes(axes[i, 0], J, tm, "viridis", None, fig, f"truth: median response, {gl}")
        data[f"truth_{g}"] = tm.tolist()
        for j, (key, (lab, _)) in enumerate(CORE.items(), start=1):
            d = (_surface(J, g, key) - tm) * 1e3
            _surface_axes(axes[i, j], J, d, "RdBu_r", 30, fig, f"{lab} − truth, {gl}")
            data[f"{lab}_{g}"] = d.tolist()
        axes[i, 0].set_ylabel(mt("p_T^parton [GeV]"), fontsize=8, loc="center")
    _save(fig, "G3_response_surface", dict(note="median response per p_T^parton x |eta| cell; model − truth ×10³ (clipped at ±30); seed means",
                                          values=data), CMD)
    p.close(fig)


def t4_physics_table(N, numbers: Numbers) -> None:
    """Physics table (core): each test's truth-vs-truth floor, CFM MLP, MDN MLP and the paired MDN − CFM difference."""
    numbers.clear_item(ITEM)
    rows, P_ = [], OUT / "physics" / "physics_samples.json"
    for lab, q, kind, sc, d in TESTS:
        a, b = N[f"PHYS.{q}.{_tag(CFM)}"], N[f"PHYS.{q}.{_tag(MDN)}"]
        seeds = sorted(set(a["per_seed"]) & set(b["per_seed"]))
        per = {s: b["per_seed"][s] - a["per_seed"][s] for s in seeds}
        st = paired(list(per.values()))
        e = numbers.add(f"PHYSX.{q}.mdn_vs_cfm", st["value"], item=ITEM, sd=st["sd"], n_seeds=st["n"], t=st["t"], p=st["p"],
                        ci95_halfwidth=st["ci95_halfwidth"], per_seed=per,
                        sources=[src(P_, f"runs.{MDN}.<seed>; runs.{CFM}.<seed>; truth.<seed>")],
                        note=f"paired (same seed) MDN MLP − CFM MLP of PHYS.{q}")
        rows.append([lab, BETTER[kind], _cell(N.get(f"PHYSNF.{q}"), sc, d), _cell(a, sc, d), _cell(b, sc, d),
                     _cell(e, sc, d, True, t=True)])
    notes = ["Truth vs truth: the same statistic between two halves of the truth (test + validation truth pooled, split by "
             "event into halves of about the test size, 5 splits per seed); mean ± SD over the 15 splits. Below it a model "
             "cannot be told from truth. The halves differ in their partons as well as their jets, while a model is compared "
             "with truth on the same partons, so for statistics driven by the parton spectrum (dijet m_jj) the floor is an "
             "upper estimate of the model's noise.",
             "CFM MLP and MDN MLP: seed mean ± SD over seeds 1–3, from the saved evaluation samples (one sample per test jet) and the "
             "test truth. Δ: mean ± SD of the same-seed differences MDN − CFM (t), * |t| > 4.30; read its sign with the "
             "'better' column.",
             "Bias tests: mean over the p_T^parton bins of |median(model) − median(truth)|. JER ratio: model/truth 16–84% width, "
             "mean over bins. g/uds ⟨(m/p_T)²⟩: model over truth, 50–170 GeV. φ: 36 jet-φ bins of the mean response. Pileup rise: "
             "mean m/p_T at nTrueInt 28–100 minus 0–15, model over truth. Surface: median over 30 p_T^parton × |η| cells of "
             "|median response difference|, gluons. Dijet: test events with exactly two matched jets; the ratio test compares "
             "the per-event m_jj(jets)/m_jj(partons) distributions. Outside ΔR < 0.2: before the reconstruction clamp."]
    ids = [("truth vs truth", "PHYSNF.<test>"), ("CFM / MDN", "PHYS.<test>.coupling:independent, PHYS.<test>.backbone_mdn:MLP"),
           ("Δ (t)", "PHYSX.<test>.mdn_vs_cfm")]
    _write("T_physics_core", "Table. Jet-physics tests: MDN MLP vs CFM MLP, with truth-vs-truth floors",
           ["test", "better", "truth vs truth", "CFM MLP", "MDN MLP", "Δ MDN − CFM (t)"], rows, notes, ids, cmd=CMD)


# ============================================================================ coupling ablation (CFM MLP)
CPL_MAIN = [CFM, "coupling:minibatch OT", "coupling:pT-binned OT", "coupling:flavour-binned OT", "coupling:flavour × pT-binned OT"]


def c16_jes_residuals_couplings(J) -> None:
    _jes_residuals(J, CPL_MAIN, {k: (NAME_SHORT.get(v[0], v[0]), v[1]) for k, v in CPL.items()}, (("g", G_C), ("uds", U_C)), "C16_jes_residuals_couplings",
                   "as P2, per coupling; independent = the CFM MLP")


def c17_jes_absolute_minibatch(J) -> None:
    _jes_absolute(J, [CFM, "coupling:minibatch OT"], CPL, "C17_jes_absolute_minibatch")


def c18_casimir_couplings(J) -> None:
    _casimir(J, CPL_MAIN, CPL, "C18_casimir_couplings", "outside")


def c19_phi_couplings(J) -> None:
    _phi_panels(J, list(CPL), CPL, "C19_phi_profile_couplings", 3)


def c20_phi_corr_couplings(J) -> None:
    N = _N()
    style = {**CPL, **COT}
    vals = [(NAME_SHORT.get(style[k][0], style[k][0]), N[f"PHYS.phi_corr.{_tag(k)}"], style[k][1]) for k in style if f"PHYS.phi_corr.{_tag(k)}" in N]
    vals.sort(key=lambda v: -v[1]["value"])
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 3.3), layout="constrained")
    lo = min([0] + [v for _, e, _ in vals for v in (e.get("per_seed") or {}).values() if v is not None])
    ax.set_xlim(lo - 0.08, 1.2)
    nf = N.get("PHYSNF.phi_corr")
    if nf:
        ax.axvspan(nf["value"] - nf["sd"], nf["value"] + nf["sd"], fc=FLOOR_FILL, ec="none", zorder=0, label="truth half vs truth half")
        ax.axvline(nf["value"], color=FLOOR_EDGE, lw=0.8, zorder=0)
    _hbar(ax, vals, "{:.2f}", 1)
    ax.axvline(0, color=INK, lw=0.9, zorder=3)
    ax.set_xlabel("correlation of the φ profile with truth", loc="center")
    legend_top(fig, ax)
    _save(fig, "C20_phi_corr_couplings", dict(ids="PHYS.phi_corr.<coupling>", note="seed circles; † one seed; band: truth half vs truth half, mean ± SD"), CMD)
    p.close(fig)


def c21_pileup_couplings(J) -> None:
    _pileup(J, CPL_MAIN, CPL, "C21_pileup_couplings")


def _tlabel(t: str) -> str:
    """A physics test's row label with mathtext for the symbols."""
    return (mt(t).replace("⟨(m/p_T)²⟩", r"$\langle (m/p_T)^2\rangle$").replace("m_jj", r"$m_{jj}$").replace("W1", r"$W_{\mathrm{1}}$")
            .replace("m/p_T rise", r"$m/p_T$ rise").replace("ΔR < 0.2", r"$\Delta R$ < 0.2"))


def _matrix(keys, style, name, title, width=None) -> None:
    """Each test's deviation from truth in units of its truth-vs-truth floor (0 = indistinguishable from truth)."""
    N = _N()
    V = np.full((len(TESTS), len(keys)), np.nan)
    score = np.full_like(V, np.nan)
    for i, (_, q, kind, *_r) in enumerate(TESTS):
        F = max(_floor_dev(N, q, kind), 1e-9)
        for j, k in enumerate(keys):
            e = N.get(f"PHYS.{q}.{_tag(k)}")
            if e is None:
                continue
            V[i, j] = e["value"]
            score[i, j] = np.log10(max(_dev(kind, e["value"]), F) / F)
    p = plt()
    fig, ax = p.subplots(figsize=(width or 1.6 + 0.62 * len(keys), 4.2), layout="constrained")
    im = ax.imshow(np.clip(score, 0, 2), cmap=SEQUENTIAL, vmin=0, vmax=2, aspect="auto")
    for i, (_, _, _, sc, d) in enumerate(TESTS):
        for j in range(len(keys)):
            if not np.isnan(V[i, j]):
                ax.text(j, i, f"{V[i, j] * sc:.{d}f}", ha="center", va="center", fontsize=5.8,
                        color=text_on(im.cmap(im.norm(np.clip(score[i, j], 0, 2)))))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([mt(NAME_SHORT.get(style[k][0], style[k][0])) for k in keys], rotation=35, ha="right", fontsize=7.2)
    ax.set_yticks(range(len(TESTS)))
    ax.set_yticklabels([_tlabel(t[0]) for t in TESTS], fontsize=7.2)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1, 2])
    cb.ax.set_yticklabels(["at floor", "10×", "≥100×"], fontsize=6)
    cb.set_label("deviation from truth / truth-vs-truth floor", fontsize=6.5)
    ax.set_title(title, fontsize=6.8, color=INK2)
    _save(fig, name, dict(ids="PHYS.<test>.<model>, PHYSNF.<test>", tests=[t[1] for t in TESTS], models=keys, values=V.tolist(),
                          log10_floor_units=np.where(np.isnan(score), None, score).tolist()), CMD)
    p.close(fig)


def c22_physics_matrix_couplings(J) -> None:
    keys = CPL_MAIN + list(COT) + ["reference:marginal"]
    style = {**CPL, **COT, **REF}
    _matrix(keys, style, "C22_physics_matrix_couplings",
            "numbers: seed-mean value (row units); color: deviation from truth in units of the truth-vs-truth floor", width=7.0)


SHORT = {CFM: "independent\n(CFM MLP)", "coupling:minibatch OT": "minibatch OT", "coupling:pT-binned OT": "p_T^parton-\nbinned OT",
         "coupling:flavour-binned OT": "flavour-\nbinned OT", "coupling:flavour × pT-binned OT": "flavour × p_T^parton\nOT"}


def c23_surface_couplings(J) -> None:
    p = plt()
    fig, axes = p.subplots(1, len(CPL_MAIN), figsize=(7.6, 2.5), layout="constrained", sharey=True)
    tm = _surface(J, "g", None)
    data = {}
    im = None
    for ax, key in zip(axes, CPL_MAIN):
        d = (_surface(J, "g", key) - tm) * 1e3
        im = _surface_axes(ax, J, d, "RdBu_r", 30, fig, SHORT[key], cbar=False)
        data[CPL[key][0]] = d.tolist()
    axes[0].set_ylabel(mt("p_T^parton [GeV]"), fontsize=6.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("median response, model − truth [×10³] (gluon jets)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    _save(fig, "C23_response_surface_couplings", dict(note="gluon jets; model − truth ×10³, clipped at ±30; seed means", values=data), CMD)
    p.close(fig)


def c4_fiducial(J) -> None:
    keys = [CFM, "coupling:minibatch OT", "coupling:pT-binned OT", "coupling:flavour-binned OT", "coupling:flavour × pT-binned OT"]
    _fiducial(J, [("truth", _truths(J))] + [(NAME_SHORT[CPL[k][0]], _runs(J, k)) for k in keys], "C4_flavour_response_fiducial")


def c5_mass_ratio(J) -> None:
    N = _N()
    x = _centers(J["pt_edges"])
    T = _arr(_truths(J), lambda t: np.array(t["massfrac"]["g"], float) / np.array(t["massfrac"]["uds"], float))
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 3.0), layout="constrained")
    m, s = _ms(T)
    ax.errorbar(x, m, yerr=s, fmt="o-", color=INK, ms=3.6, lw=1.6, elinewidth=1.0, capsize=0, label="truth", zorder=4)
    for k, key in enumerate((CFM, "coupling:flavour-binned OT", "coupling:flavour × pT-binned OT", "coupling:minibatch OT")):
        R = _arr(_runs(J, key), lambda r: np.array(r["massfrac"]["g"], float) / np.array(r["massfrac"]["uds"], float))
        ax.plot(x, _ms(R)[0], "--", marker="oD^s"[k], color=CPL[key][1], ms=3.4, lw=1.2, label=mt(NAME_SHORT[CPL[key][0]]), zorder=3)
    pool = N.get("R11.g_uds_mass_ratio.pooled_train")
    if pool:
        ax.axhline(pool["value"], color=INK2, ls=":", lw=1.1, zorder=1)
        ax.text(x[0], pool["value"] + 0.008, "pooled over $p_T^{\\rm parton}$", fontsize=7, ha="left", va="bottom", color=INK2)
    ax.set_xscale("log")
    gev_axis(ax)
    ax.set_xlim(J["pt_edges"][0], J["pt_edges"][-1])
    ax.set_xlabel(mt("p_T^parton [GeV]"))
    ax.set_ylabel(r"$\langle m/p_T\rangle_g\,/\,\langle m/p_T\rangle_{uds}$", loc="center", fontsize=8.5)
    ax.set_ylim(0.98, 1.43)
    legend_top(fig, ax)
    _save(fig, "C5_mass_ratio_vs_pt", dict(note="per p_T^parton bin; truth: seed mean ± SD; dotted: R11.g_uds_mass_ratio.pooled_train"), CMD)
    p.close(fig)


# ============================================================================ backbone ablation
def b11_physics_matrix_backbones(J) -> None:
    keys = [k for k in BB if k in J["runs"]]
    _matrix(keys, BB, "B11_physics_matrix_backbones",
            "numbers: seed-mean value (row units); color: deviation from truth in units of the truth-vs-truth floor", width=7.0)


CORE_FIGS = (d1_targets, d2_truth_trends, p2_jes_residuals, p2c_jes_residuals_cb, p2b_jes_absolute, p3_casimir, p4_phi, p5_dijet,
             p10_dijet_ratio,
             p1_kinematics, p6_pileup, p8_jer, p9_fiducial, g1_support, g2_joint, g3_surface)
ABLATION_FIGS = (c4_fiducial, c5_mass_ratio, c16_jes_residuals_couplings, c17_jes_absolute_minibatch, c18_casimir_couplings,
                 c19_phi_couplings, c20_phi_corr_couplings, c21_pileup_couplings, c22_physics_matrix_couplings, c23_surface_couplings,
                 b11_physics_matrix_backbones)


def item_physics_figures(numbers: Numbers) -> None:
    J = load_json(P)
    t4_physics_table(_N(), numbers)
    failed = []
    for f in CORE_FIGS + ABLATION_FIGS:
        try:
            f(J)
        except Exception as ex:  # noqa: BLE001
            failed.append(f"{f.__name__}: {type(ex).__name__}: {ex}")
    n = len(CORE_FIGS) + len(ABLATION_FIGS)
    print(f"[physics_figures] {n - len(failed)} of {n} figures, table T_physics_core")
    for x in failed:
        print("  FAILED", x)
