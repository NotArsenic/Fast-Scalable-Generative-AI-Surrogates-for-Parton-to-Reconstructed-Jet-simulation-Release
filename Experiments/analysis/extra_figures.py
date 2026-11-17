"""
Figures and tables of the stored-sample checks, from numbers.json and the items' JSON (no data, no model):

C24_calibration_cells   calibration within conditioning cells vs global, per coupling (cell_calibration)
Fam9_oversampling       oversampling gain and the error estimates against the observed spread (oversampling)
X1_extrapolation        CRPS/floor per p_T^parton slice, CFM MLP vs MDN MLP (extrapolation)
X2_extrapolation_bias   response and mass bias and resolution ratio per slice (extrapolation)
X12_extrapolation_combined  X1 and X2 in one 2 x 3 figure
tables/T_two_sample     KS on m_jj and its ratio, SWD of the targets and of (conditioning, targets), with floors
tables/T_zero_shot      the Z -> q qbar dijet-mass peak and width, truth vs CFM MLP vs MDN MLP (z_physics)
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, Numbers, load_json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .figstyle import GRID, INK, INK2, RANGE_FILL, SEQUENTIAL, gev_axis, legend_top, no_minor, plt, text_on
from .focus_figures import BLUE, ORANGE, _save
from .tables import _write

CMD = "python Experiments/run_analysis.py --item extra_figures"
T_CRIT = 4.302652729911275
TARGETS = (("log_pT_resp", r"$p_T$ resp."), ("delta_eta", r"$\Delta\eta$"), ("delta_phi", r"$\Delta\phi$"), ("log_mass_frac", "mass"))
CELL_SETS = (("global", "global (one cell)"), ("pt_flavour", r"$p_T^{parton}$ × flavor"), ("eta", r"$|\eta^{parton}|$"),
             ("pileup", "pileup (nTrueInt)"))
ROWS = (("coupling:independent", "independent (CFM MLP)"), ("coupling:minibatch OT", "minibatch OT"),
        ("coupling:pT-binned OT", r"$p_T^{parton}$-binned OT"), ("coupling:flavour-binned OT", "flavor-binned OT"),
        ("coupling:flavour × pT-binned OT", r"flavor × $p_T^{parton}$ OT"), ("coupling:conditional OT β=5", r"cond. OT $\beta$ = 5"),
        ("reference:lookup", "LookupTable"), ("reference:marginal", "Marginal sampler"))
CORE = (("cfm_MLP", "CFM MLP", BLUE, "o"), ("mdn_MLP", "MDN MLP", ORANGE, "D"))


def _n():
    return {e["id"]: e for e in load_json(NUMBERS)["numbers"]}


def _tag(k):
    return k.replace(" ", "_")


def c24_calibration_cells(N) -> None:
    p = plt()
    fig, axes = p.subplots(1, len(CELL_SETS), figsize=(7.0, 3.3), layout="constrained", sharey=True)
    data = {}
    for ax, (cs, title) in zip(axes, CELL_SETS):
        V = np.full((len(ROWS), len(TARGETS)), np.nan)
        S = np.full_like(V, np.nan)
        R = np.zeros_like(V, dtype=bool)
        for j, (t, _) in enumerate(TARGETS):
            fl = N[f"LCALNF.{cs}.pit_ks.{t}"]["value"]
            for i, (k, _) in enumerate(ROWS):
                e = N.get(f"LCAL.{cs}.pit_ks.{t}.{_tag(k)}")
                if e is None:
                    continue
                V[i, j], S[i, j] = e["value"], np.log10(max(e["value"], fl) / fl)
                x = N.get(f"LCALX.{cs}.pit_ks.{t}.{_tag(k)}_vs_coupling:independent")
                R[i, j] = bool(x and x["t"] is not None and x["t"] > T_CRIT)
        im = ax.imshow(np.clip(S, 0, 1), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for i in range(len(ROWS)):
            for j in range(len(TARGETS)):
                if not np.isnan(V[i, j]):
                    ax.text(j, i, f"{V[i, j]:.2f}" + ("*" if R[i, j] else ""), ha="center", va="center", fontsize=6.4,
                            color=text_on(im.cmap(im.norm(np.clip(S[i, j], 0, 1)))))
        ax.set_xticks(range(len(TARGETS)))
        ax.set_xticklabels([t[1] for t in TARGETS], fontsize=7.2, rotation=30, ha="right")
        ax.set_title(title, fontsize=7.8)
        ax.tick_params(which="both", length=0)
        data[cs] = dict(values=V.tolist(), log10_over_floor=np.where(np.isnan(S), None, S).tolist(), resolved_vs_independent=R.tolist(),
                        floor={t: N[f"LCALNF.{cs}.pit_ks.{t}"]["value"] for t, _ in TARGETS})
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[1] for r in ROWS], fontsize=7.2)
    fig.suptitle(r"PIT calibration within cells: mean $\sqrt{n}\,$KS over cells (floor ≈ 0.87; color: value / floor, darkest ≥ ×10); "
                 r"* = resolved worse than independent ($t > 4.30$)", fontsize=7.2, color=INK2)
    _save(fig, "C24_calibration_cells", dict(ids="LCAL.<set>.pit_ks.<target>.<run>, LCALNF.<set>.pit_ks.<target>, LCALX.*",
                                             rows=[r[0] for r in ROWS], targets=[t[0] for t in TARGETS], sets=data), CMD)
    p.close(fig)


def fam9_oversampling(N) -> None:
    obs = (("y0", r"$p_T$ response", "-"), ("y3", r"ln($m/p_T$)", "-"), ("y2", r"$\Delta\phi$", "-"),
           ("jet_mass", "jet mass", "--"), ("jet_pt", r"jet $p_T$", "--"), ("jet_eta", r"jet $\eta$", "--"))
    ns = (2, 5, 10, 20, 50)
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1.1, 1]))
    a.plot([1, 50], [1, 50], ":", color=INK2, lw=0.9)
    a.text(30, 34, "naive (×N)", fontsize=7, color=INK2, rotation=33)
    data = {}
    for o, lab, ls in obs:
        g = [1.0] + [N[f"OS.gain.{o}.N{n}.cfm_MLP"]["value"] for n in ns]
        a.plot([1, *ns], g, ls, color=INK if ls == "-" else INK2, lw=1.2, marker="o", ms=2.8)
        a.text(52, g[-1], lab, fontsize=7, va="center", color=INK if ls == "-" else INK2)
        data[o] = dict(gain_cfm=g, gain_mdn=[1.0] + [N[f"OS.gain.{o}.N{n}.mdn_MLP"]["value"] for n in ns])
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(0.9, 140)
    a.set_xlabel("samples per parton N")
    a.set_ylabel("effective statistics gain\n(fold-aware variance ratio)", loc="center", fontsize=8.5)
    a.set_title("CFM MLP: what oversampling buys", fontsize=8)
    x = np.arange(len(obs))
    for k, (tag, lab, c, mk) in enumerate(CORE):
        for est, mk2, filled, dx, name in (("naive", "o", False, -0.22, "naive (Eq. 10)"), ("fold", "s", True, 0.0, "fold-aware (Eq. 12)"),
                                           ("parton", "^", True, 0.22, "per-parton variance")):
            v = [N[f"OS.obs_over_{est}.{o}.N50.{tag}"]["value"] for o, _, _ in obs]
            b.plot(x + dx + (k - 0.5) * 0.07, v, mk2, ms=4, color=c, mfc=c if filled else "white", mew=1.0, ls="none")
            if k == 0:
                b.plot([], [], mk2, ms=4, color=INK2, mfc=INK2 if filled else "white", mew=1.0, ls="none", label=name)
            data.setdefault("observed_over_estimate_N50", {}).setdefault(tag, {})[est] = v
    b.axhline(1, color=INK2, lw=0.9, ls=":")
    b.set_xticks(x)
    b.set_xticklabels([o[1] for o in obs], fontsize=7.5, rotation=25, ha="right")
    b.set_ylabel("observed spread / estimated error\n(N = 50, groups of 5,000 partons)", loc="center", fontsize=8.5)
    b.set_yscale("log")
    no_minor(b, "x")
    b.set_title("is the error estimate right?", fontsize=8)
    legend_top(fig, [b], rows=2, extra=[
        (Line2D([], [], color=INK, ls="-", lw=1.2), "solid: detector-dominated"),
        (Line2D([], [], color=INK2, ls="--", lw=1.2), "dashed: parton-dominated"),
        (Line2D([], [], marker="o", color=CORE[0][2], mew=0, ls="none"), "CFM MLP"),
        (Line2D([], [], marker="D", color=CORE[1][2], mew=0, ls="none"), "MDN MLP")])
    _save(fig, "Fam9_oversampling", dict(ids="OS.<stat>.<observable>.N<n>.<model>", **data), CMD)
    p.close(fig)


def _slices():
    return load_json(OUT / "extrapolation" / "extrapolation.json")


def x1_extrapolation(N) -> None:
    J = _slices()
    sl = [tuple(s) for s in J["slices"]]
    xc = [np.sqrt(lo * hi) for lo, hi in sl]
    p = plt()
    fig, axes = p.subplots(2, 1, figsize=(3.4, 4.9), layout="constrained", sharex=True)  # one column, panels stacked
    data = {}
    for ax, (t, lab) in zip(axes, (("log_pT_resp", r"$p_T$ response"), ("log_mass_frac", r"ln($m/p_T$)"))):
        ax.axvspan(50, 1000, fc=RANGE_FILL, ec="none", lw=0, zorder=0, label="training range")
        for tag, name, c, mk in CORE:
            v = [N[f"EXT.crps_ratio_{t}.pt{lo}_{hi}.{tag}"] for lo, hi in sl]
            for xi, e in zip(xc, v):
                ax.plot([xi] * len(e["per_seed"]), list(e["per_seed"].values()), mk, ms=3.4, mfc="white", mec=c, mew=0.9, ls="none", zorder=2)
            ax.plot(xc, [e["value"] for e in v], "-", color=c, lw=1.4, marker=mk, ms=4.2, label=name, zorder=3)
            data.setdefault(t, {})[tag] = [e["value"] for e in v]
        ax.axhline(1, color=INK2, lw=0.9, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        gev_axis(ax, ticks=(10, 100, 1000))
        ax.set_ylabel(f"CRPS / slice floor\n{lab}", loc="center")
    axes[1].set_xlabel(r"$p_T^{\rm parton}$ [GeV]")
    legend_top(fig, axes[0], extra=[(Line2D([], [], marker="o", mfc="white", mec=INK2, mew=0.9, ms=3.4, ls="none"), "single seed")])
    _save(fig, "X1_extrapolation", dict(ids="EXT.crps_ratio_<target>.<slice>.<model>", slices=sl, **data), CMD)
    p.close(fig)


def x2_extrapolation_bias(N) -> None:
    J = _slices()
    sl = [tuple(s) for s in J["slices"]]
    xc = [np.sqrt(lo * hi) for lo, hi in sl]
    p = plt()
    fig, axes = p.subplots(1, 3, figsize=(7.0, 2.6), layout="constrained", sharex=True)
    data = {}
    for ax, (q, lab, ref) in zip(axes, (("jes_bias_all", "median $p_T$ response\nmodel − truth [×10$^{-3}$]", 0),
                                        ("mass_bias_all", "median ln($m/p_T$)\nmodel − truth [×10$^{-3}$]", 0),
                                        ("jer_ratio_all", "response width\nmodel / truth", 1))):
        sc = 1e3 if ref == 0 else 1
        ax.axvspan(50, 1000, fc=RANGE_FILL, ec="none", lw=0, zorder=0, label="training range")
        ax.axhline(ref * sc if ref else 0, color=INK2, lw=0.9, ls=":", zorder=1)
        for tag, name, c, mk in CORE:
            v = [N[f"EXT.{q}.pt{lo}_{hi}.{tag}"] for lo, hi in sl]
            ax.plot(xc, [e["value"] * sc for e in v], "-", color=c, lw=1.4, marker=mk, ms=4, label=name, zorder=3)
            data.setdefault(q, {})[tag] = [e["value"] for e in v]
        ax.set_xscale("log")
        if ref == 0:
            ax.set_yscale("symlog", linthresh=20)
        else:
            ax.set_yscale("log")
        gev_axis(ax, ticks=(10, 100, 1000))
        ax.set_xlabel(r"$p_T^{\rm parton}$ [GeV]", loc="center")
        ax.set_title(lab, fontsize=8)
    legend_top(fig, axes[0])
    _save(fig, "X2_extrapolation_bias", dict(ids="EXT.<stat>.<slice>.<model>", slices=sl, **data), CMD)
    p.close(fig)


def x12_extrapolation_combined(N) -> None:
    """X1 and X2 in one figure: CRPS/floor (top) and bias (bottom) for the p_T response and the mass, width ratio on the right."""
    J = _slices()
    sl = [tuple(s) for s in J["slices"]]
    xc = [np.sqrt(lo * hi) for lo, hi in sl]
    p = plt()
    fig = p.figure(figsize=(7.0, 4.3), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    ax0 = fig.add_subplot(gs[0, 0])
    axes = {"crps_pt": ax0, "crps_m": fig.add_subplot(gs[0, 1], sharex=ax0), "bias_pt": fig.add_subplot(gs[1, 0], sharex=ax0),
            "bias_m": fig.add_subplot(gs[1, 1], sharex=ax0), "jer": fig.add_subplot(gs[:, 2], sharex=ax0)}
    data = {}
    for key, t, lab in (("crps_pt", "log_pT_resp", r"$p_T$ response"), ("crps_m", "log_mass_frac", r"ln($m/p_T$)")):
        ax = axes[key]
        ax.axvspan(50, 1000, fc=RANGE_FILL, ec="none", lw=0, zorder=0, label="training range")
        for tag, name, c, mk in CORE:
            v = [N[f"EXT.crps_ratio_{t}.pt{lo}_{hi}.{tag}"] for lo, hi in sl]
            for xi, e in zip(xc, v):
                ax.plot([xi] * len(e["per_seed"]), list(e["per_seed"].values()), mk, ms=3.2, mfc="white", mec=c, mew=0.9, ls="none", zorder=2)
            ax.plot(xc, [e["value"] for e in v], "-", color=c, lw=1.4, marker=mk, ms=4, label=name, zorder=3)
            data.setdefault(t, {})[tag] = [e["value"] for e in v]
        ax.axhline(1, color=INK2, lw=0.9, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(lab, fontsize=8)
        ax.tick_params(labelbottom=False)
    axes["crps_pt"].set_ylabel("CRPS / slice floor", loc="center")
    for key, q, lab, ref in (("bias_pt", "jes_bias_all", "median response\nmodel − truth [×10$^{-3}$]", 0),
                             ("bias_m", "mass_bias_all", "median ln($m/p_T$)\nmodel − truth [×10$^{-3}$]", 0),
                             ("jer", "jer_ratio_all", "response width\nmodel / truth", 1)):
        ax = axes[key]
        sc = 1e3 if ref == 0 else 1
        ax.axvspan(50, 1000, fc=RANGE_FILL, ec="none", lw=0, zorder=0)
        ax.axhline(ref * sc if ref else 0, color=INK2, lw=0.9, ls=":", zorder=1)
        for tag, name, c, mk in CORE:
            v = [N[f"EXT.{q}.pt{lo}_{hi}.{tag}"] for lo, hi in sl]
            ax.plot(xc, [e["value"] * sc for e in v], "-", color=c, lw=1.4, marker=mk, ms=4, label=name, zorder=3)
            data.setdefault(q, {})[tag] = [e["value"] for e in v]
        ax.set_xscale("log")
        if ref == 0:
            ax.set_yscale("symlog", linthresh=20)
        else:
            ax.set_yscale("log")
        ax.set_ylabel(lab, loc="center", fontsize=8)
        ax.set_xlabel(r"$p_T^{\rm parton}$ [GeV]", loc="center")
    for ax in axes.values():
        gev_axis(ax, ticks=(10, 100, 1000))
    legend_top(fig, axes["crps_pt"], extra=[(Line2D([], [], marker="o", mfc="white", mec=INK2, mew=0.9, ms=3.2, ls="none"), "single seed (CRPS)")])
    _save(fig, "X12_extrapolation_combined", dict(ids="EXT.<stat>.<slice>.<model>", slices=sl, **data), CMD)
    p.close(fig)


def _fmt(e, sc, d):
    return "—" if e is None else (f"{e['value'] * sc:.{d}f}" + ("" if e.get("sd") is None else f" ± {e['sd'] * sc:.{d}f}"))


def t_two_sample(N) -> None:
    runs = (("coupling:independent", "CFM MLP"), ("backbone_mdn:MLP", "MDN MLP"), ("reference:lookup", "LookupTable"),
            ("reference:marginal", "Marginal sampler"))
    rows = []
    for k, lab in runs:
        tk = _tag(k)
        rows.append([lab, _fmt(N.get(f"KS.mjj.{tk}"), 1e2, 2), _fmt(N.get(f"KS.mjj_ratio.{tk}"), 1e2, 2),
                     _fmt(N.get(f"SP.swd_y.{tk}"), 1e3, 2), _fmt(N.get(f"SPN.swd_y.{tk}"), 1e3, 2),
                     _fmt(N.get(f"SP.swd_joint.{tk}"), 1e3, 2), _fmt(N.get(f"SPN.swd_joint.{tk}"), 1e3, 2)])
    rows.append(["truth vs truth", _fmt(N.get("KSNF.mjj"), 1e2, 2), _fmt(N.get("KSNF.mjj_ratio"), 1e2, 2),
                 _fmt(N.get("SPT.swd_y"), 1e3, 2), "—", _fmt(N.get("SPT.swd_joint"), 1e3, 2), "—"])
    x = lambda q: N.get(f"{q}.backbone_mdn:MLP_vs_coupling:independent")  # noqa: E731
    cell = lambda e, sc: "—" if e is None else f"{e['value'] * sc:+.2f} ({e['t']:+.1f})"  # noqa: E731
    rows.append(["MDN − CFM (t)", cell(x("KSX.mjj"), 1e2), cell(x("KSX.mjj_ratio"), 1e2), cell(x("SPX.swd_y"), 1e3), "—",
                 cell(x("SPX.swd_joint"), 1e3), "—"])
    notes = ["KS: two-sample Kolmogorov-Smirnov distance ×10², events with exactly two matched jets, one sample per test jet; "
             "the truth-vs-truth row is the halves floor (test + validation truth split by event, 15 splits), an upper "
             "estimate because the halves differ in their partons.",
             "SWD: sliced Wasserstein distance ×10³ (mean 1-D W1 over 256 fixed directions, features standardised by the "
             "truth) on the first 50,000 test jets, mean of 5 draws; 'null' = the model against a second sample of itself on "
             "the same partons (the exact null of the comparison); the truth-vs-truth row compares the first 50,000 "
             "validation jets with the first 50,000 test jets (other partons). joint = (log p_T^parton, |η|, nTrueInt, targets).",
             "± is the seed SD (floors: SD over splits or seeds). MDN − CFM: paired by seed, t with df = 2 (|t| > 4.30 resolved); "
             "lower is better for every column.",
             "Units follow Turbo-Sim/OTUS (KS) and arXiv:2610.00569/OTUS (SWD); the values are not comparable across papers "
             "(different process, detector, selection and features)."]
    ids = [("KS m_jj", "KS.mjj.<run>, KSNF.mjj, KSX.mjj.*"), ("KS ratio", "KS.mjj_ratio.<run>, KSNF.mjj_ratio"),
           ("SWD y", "SP.swd_y.<run>, SPN.swd_y.<run>, SPT.swd_y, SPX.swd_y.*"), ("SWD joint", "SP.swd_joint.<run>, SPN.swd_joint.<run>, SPT.swd_joint")]
    _write("T_two_sample", "Two-sample distances in the literature's units",
           ["sampler", "KS m_jj ×10²", "KS m_jj/m_jj(partons) ×10²", "SWD targets ×10³", "null", "SWD joint ×10³", "null"],
           rows, notes, ids, cmd=CMD)


def t_zero_shot(N) -> None:
    cols = (("m_jj median [GeV]", "mjj.median", 1, 2), ("m_jj mode [GeV]", "mjj.mode", 1, 1),
            ("m_jj half-width [GeV]", "mjj.half_width", 1, 2), ("m_jj/m_qq median", "ratio.median", 1, 3),
            ("m_jj/m_qq half-width", "ratio.half_width", 1, 3), ("W1(m_jj)/median ×10²", "mjj.w1_rel", 1e2, 2))
    cell = lambda e, sc, d: "—" if e is None else f"{e['value'] * sc:+.{d}f} ({e['t']:+.1f})"  # noqa: E731
    rows = [["partons: m_qq (input)"] + [_fmt(N.get(f"Z.truth.mqq.{k.split('.')[1]}"), 1, 2) if k.startswith("mjj.") and k != "mjj.w1_rel"
                                          else "—" for _, k, _, _ in cols]]
    rows.append(["truth (reco jets)"] + [_fmt(N.get(f"Z.truth.{k}"), sc, d) if k != "mjj.w1_rel" else "—" for _, k, sc, d in cols])
    for tag, lab in (("cfm_MLP", "CFM MLP"), ("mdn_MLP", "MDN MLP")):
        rows.append([lab] + [_fmt(N.get(f"Z.{k}.{tag}"), sc, d) for _, k, sc, d in cols])
    rows.append(["MDN − CFM (t)"] + [cell(N.get(f"ZX.{k}.mdn_vs_cfm"), sc, d) for _, k, sc, d in cols])
    rows.append(["truth vs truth (floor)"] + ["—"] * 5 + [_fmt(N.get("ZNF.mjj.w1_rel"), 1e2, 2)])
    notes = ["Zero-shot transfer: the QCD-trained CFM MLP and MDN MLP (no training) on the Z → q q̄ sample (record 74912, "
             "HT 200–400 GeV), events with exactly two matched Z-decay jets; 5 samples per jet, statistics averaged over the draws.",
             "m_qq is the mass of the two Z-daughter partons (the model's input); m_jj is the mass of the two jets of an event. "
             "The mode is the centre of the highest 2 GeV bin (0.01 for the ratio), so it resolves 1 GeV (0.005) at best.",
             "Half-width = (84% − 16% quantile)/2. ± is the seed SD (3 seeds). MDN − CFM: paired by seed, t with df = 2 "
             "(|t| > 4.30 resolved).",
             "The floor is W1 between two random halves of the Z events (5 splits), mean of the 5."]
    ids = [("m_jj median", "Z.truth.mjj.median, Z.mjj.median.<run>, ZX.mjj.median.mdn_vs_cfm, Z.truth.mqq.median"),
           ("m_jj mode", "Z.truth.mjj.mode, Z.mjj.mode.<run>, ZX.mjj.mode.mdn_vs_cfm, Z.truth.mqq.mode"),
           ("m_jj half-width", "Z.truth.mjj.half_width, Z.mjj.half_width.<run>, ZX.mjj.half_width.mdn_vs_cfm, Z.truth.mqq.half_width"),
           ("ratio median", "Z.truth.ratio.median, Z.ratio.median.<run>, ZX.ratio.median.mdn_vs_cfm"),
           ("ratio half-width", "Z.truth.ratio.half_width, Z.ratio.half_width.<run>, ZX.ratio.half_width.mdn_vs_cfm"),
           ("W1", "Z.mjj.w1_rel.<run>, ZX.mjj.w1_rel.mdn_vs_cfm, ZNF.mjj.w1_rel")]
    _write("T_zero_shot", "Zero-shot Z → q q̄: peak position and width of the dijet mass", ["", *[c[0] for c in cols]],
           rows, notes, ids, cmd=CMD)


def item_extra_figures(numbers: Numbers) -> None:
    N = _n()
    for f in (c24_calibration_cells, fam9_oversampling, x1_extrapolation, x2_extrapolation_bias, x12_extrapolation_combined,
              t_two_sample, t_zero_shot):
        try:
            f(N)
            print(f"[extra_figures] {f.__name__}", flush=True)
        except (KeyError, FileNotFoundError) as e:
            print(f"[extra_figures] {f.__name__}: skipped, missing {e}", flush=True)
