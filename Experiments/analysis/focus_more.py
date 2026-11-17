"""
More focused figures from stored JSON only (no data load, no model), one question each.
Written to Results/analysis/figures/focus/ beside focus_figures.py's.

Task:      D3 flavour mix per p_T^parton x |eta| cell; D4 truth flavour response per cell.
Families:  Fam3 HDR coverage at matched size; Fam4 two-sample metrics in noise-floor units; Fam5 calibration
           summaries (PIT KS, coverage error); Fam6 flavour closure; Fam7 per-seed CRPS/floor (why paired SDs differ);
           Fam8 quality against sampling cost, CFM MLP over solver steps beside the MDN MLP.
Backbones: B1 gain vs training cost; B6 paired gains with seed dots; B7 likelihood-estimator stability; B8 sampling
           time per backbone; B3 SwiGLU hidden-state scale at initialisation; B9 the un-normalised SwiGLU's loss
           against the mean-velocity loss; B4 MDN NLL curves; B2 validation-probe gap per epoch; B10 per-seed CRPS/floor of the CFM backbones.
Couplings: C3 who the re-paired noise comes from; C7 residual mass loss by bin; C8 training time per epoch; C9 the
           beta scan (re-paired fraction and transport cost); C10 flavour closure; C11 per-flavour W1; C12 transport
           cost during training; C14 validation-probe CRPS/floor per epoch; C15 log-likelihood per coupling.
Solver:    V1 W1 against measured sampling time; V2 CRPS/floor against steps; V3 the W1 dphi gain against its floor.
Metrics:   M2 the Marginal sampler in noise-floor units; M3 compact detection matrix; M5 KPD vs FPD joint; M7 W1 in
           floor units per coupling; M8 fair vs plain CRPS; M9 coverage error per coupling.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .common import OUT, Numbers, load_json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .figstyle import (CPL_C, TARGET_C, EM3, EM4, FLAVOUR, FLAVOUR_MK, FLOOR_EDGE, FLOOR_FILL, GREY_LIGHT, GREY_MID, INK, INK2, W1, dodge, legend_top,
                       no_minor, plt, pts)
from .focus_figures import AQUA, BLUE, ORANGE, RED, TARGETS, VIOLET, YELLOW, _n, _per_seed, _save
from .tables import T_CRIT, handle_runs

GREY = INK2
MAGENTA = "#aa3377"  # second MDN series of the HDR figure (own size), apart from the CFM blue and the MDN orange
CPL = [("independent", "independent", CPL_C["independent"], "o"), ("minibatch OT", "minibatch_OT", CPL_C["minibatch_OT"], "s"),
       ("p_T^parton-binned OT", "pT-binned_OT", CPL_C["pT-binned_OT"], "D"), ("flavor-binned OT", "flavour-binned_OT", CPL_C["flavour-binned_OT"], "^"),
       ("flavor × p_T^parton OT", "flavour_×_pT-binned_OT", CPL_C["flavour_×_pT-binned_OT"], "v"),
       ("conditional OT β = 5", "conditional_OT_β=5", CPL_C["conditional_OT_β=5"], "o")]
CPL_LABEL = {"independent": "independent", "minibatch_OT": "minibatch OT", "pT-binned_OT": "pT-binned OT",
             "flavour-binned_OT": "flavour-binned OT", "flavour_×_pT-binned_OT": "flavour × pT-binned OT",
             "conditional_OT_β=5": "conditional OT β=5"}
BB = [("SwiGLU + LN", "SwiGLU_+_LN", BLUE, "s"), ("AdaLN-Zero", "AdaLN-Zero", ORANGE, "D"),
      ("AdaLN-Zero + SwiGLU", "AdaLN-Zero_+_SwiGLU", AQUA, "^"), ("+ bypass", "AdaLN-Zero_+_SwiGLU_+_bypass", YELLOW, "v"),
      ("squeeze–expand", "squeeze-expand", "#ee99aa", "P")]
T_RES = T_CRIT[2]


def mt(s: str) -> str:
    return s.replace("p_T^parton", r"$p_T^{\rm parton}$").replace("β", r"$\beta$")


@lru_cache(maxsize=None)
def _m(path: str) -> dict:
    return load_json(path)


def _metric(study, label, key, fname="metrics.json"):
    return np.array([_m(str(d / fname))[key] for _, d in sorted(handle_runs((study, label)).items())], dtype=float)


def _dot(ax, x, vals, c, mk, label=None, ms=6, hollow=False):
    vals = np.atleast_1d(vals)
    ax.plot([x] * len(vals), vals, mk, ms=ms * 0.6, mfc="none", mec=c, alpha=0.7, zorder=2)
    ax.plot([x], [vals.mean()], mk, ms=ms, color=c, mfc="white" if hollow else c, mec=c, label=label, zorder=3)


# ---------------------------------------------------------------------------- task and data
def d3_flavour_mix(N) -> None:
    q = load_json(OUT / "data" / "qcd_flavour_response_map.json")
    cells = q["pooled"]["cells"]
    p = plt()
    fig, ax = p.subplots(figsize=(7.0, 2.7), layout="constrained")
    labels, bottom = [], np.zeros(len(cells))
    for f, c in FLAVOUR.items():
        v = np.array([cell["flavours"][f]["p_flavour"] for cell in cells]) * 100
        ax.bar(range(len(cells)), v, bottom=bottom, color=c, label=f, width=0.8, edgecolor="white", lw=0.8)
        bottom += v
    for cell in cells:
        labels.append(f"{cell['pt_lo']:.0f}–{cell['pt_hi']:.0f}\n|η| {cell['abs_eta_lo']:g}–{cell['abs_eta_hi']:g}")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_xlim(-0.6, len(cells) - 0.4)
    ax.set_ylabel("share of jets [%]")
    ax.set_xlabel(mt(r"p_T^parton [GeV] and |η| cell (test jets, three seeds pooled)"), loc="center")
    ax.set_ylim(0, 100)
    no_minor(ax, "x")
    ax.tick_params(axis="x", top=False, length=2.5)
    legend_top(fig, ax)
    _save(fig, "D3_flavour_mix", dict(source="Results/analysis/data/qcd_flavour_response_map.json: pooled.cells", cells=cells))
    p.close(fig)


def d4_truth_flavour_response(N) -> None:
    q = load_json(OUT / "data" / "qcd_flavour_response_map.json")
    cells = [c for c in q["pooled"]["cells"] if c["abs_eta_lo"] == 0.0]
    x = [np.sqrt(c["pt_lo"] * c["pt_hi"]) for c in cells]
    p = plt()
    # stacked for a single journal column
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 4.6), layout="constrained", sharex=True)
    for f, c in FLAVOUR.items():
        for ax, key, sc in ((a, "mean_log_pt_resp", 1e3), (b, "mean_mass_frac", 1.0)):
            ax.plot(x, [cl["flavours"][f][key] * sc for cl in cells], "-", marker=FLAVOUR_MK[f], color=c, ms=4.2, lw=1.4, label=f)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c['pt_lo']:.0f}–{c['pt_hi']:.0f}" for c in cells], fontsize=7.5)
        ax.minorticks_off()
        ax.tick_params(axis="x", top=False)
    b.set_xlabel(mt("p_T^parton cell [GeV], |η| < 1"), loc="center")
    a.set_ylabel(r"mean $\ln(p_T^{\rm jet}/p_T^{\rm parton})$ [×10³]", loc="center", fontsize=8.5)
    b.set_ylabel(r"mean $m_{\rm jet}/p_T^{\rm jet}$", loc="center")
    legend_top(fig, a)
    _save(fig, "D4_truth_flavour_response", dict(source="qcd_flavour_response_map.json pooled cells, |eta| < 1", cells=cells))
    p.close(fig)


# ---------------------------------------------------------------------------- families
def fam3_hdr_matched(N) -> None:
    levels = np.arange(10, 100, 10)  # the stored levels are every 5%; every 10% keeps the figure readable
    p = plt()
    # one column, two stacked panels: the two families at the same size, then the MDN at two sizes
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 4.5), layout="constrained", sharex=True, sharey=True)
    data = {}
    sets = {"CFM, 20k × 20": ("backbone_cfm", "metrics.json", "", BLUE, "o", False),
            "MDN, 20k × 20": ("backbone_mdn", "hdr_matched.json", "metrics.", ORANGE, "D", False),
            "MDN, 100k × 50": ("backbone_mdn", "metrics.json", "", MAGENTA, "D", True)}
    stat = {}
    for lab, (study, fname, sub, c, mk, hollow) in sets.items():
        runs = handle_runs((study, "MLP"))
        dev = []
        for _, d in sorted(runs.items()):
            j = _m(str(d / fname))
            j = j["metrics"] if sub else j
            dev.append([j[f"hdr_coverage_{lv}"] - lv / 100 for lv in levels])
        dev = np.array(dev) * 100
        stat[lab] = (dev.mean(axis=0), dev.std(axis=0, ddof=1))
        data[lab] = dev.tolist()
    for ax, labs, title in ((a, ("CFM, 20k × 20", "MDN, 20k × 20"), "same size"), (b, ("MDN, 20k × 20", "MDN, 100k × 50"), "MDN at two sizes")):
        ax.axhline(0, color=INK, lw=0.9, zorder=1)
        for k, lab in enumerate(labs):
            _, _, _, c, mk, hollow = sets[lab]
            m, sd = stat[lab]
            xs = dodge(levels, k, 2, 1.6, log=False)
            ax.plot(xs, m, "-", color=c, lw=0.9, alpha=0.6, zorder=2)
            pts(ax, xs, m, sd, color=c, marker=mk, ms=4, lw=1.0, hollow=hollow, label=lab)
        ax.set_title(title, fontsize=8, color=INK2)
        ax.set_ylabel("empirical − nominal [%]", loc="center", fontsize=8.5)
        ax.set_xlim(0, 100)
    b.set_xlabel("nominal HDR level [%]")
    legend_top(fig, [a, b])
    _save(fig, "Fam3_hdr_matched", dict(note="mean ± seed SD, levels in steps of 10%", values=data))
    p.close(fig)


def fam4_floor_units(N) -> None:
    rows = [("CFM MLP", "backbone_cfm.MLP", BLUE), ("MDN MLP", "backbone_mdn.MLP", ORANGE),
            ("LookupTable", "reference.lookup", GREY_MID), ("Marginal sampler", "reference.marginal", GREY)]
    mets = [(f"w1_{t}", f"W1 {tl}") for t, tl in TARGETS] + [(f"kl_{t}", f"KL {tl}") for t, tl in TARGETS] + \
           [("fpd_target", "FPD target"), ("fpd_joint", "FPD joint")]
    p = plt()
    fig, ax = p.subplots(figsize=(7.0, 3.1), layout="constrained")
    data = {}
    w = 0.2
    ax.axhline(1, color=INK, lw=0.9, zorder=4)
    for k, (lab, key, c) in enumerate(rows):
        ys = np.array([N[f"NFX.{m}.{key}"]["value"] if f"NFX.{m}.{key}" in N else np.nan for m, _ in mets])
        # bars start at the floor (1): up for a statistic above it, down for one below it
        ax.bar(np.arange(len(mets)) + (k - 1.5) * w, ys - 1, bottom=1, width=w * 0.9, color=c, label=lab, zorder=3)
        data[lab] = dict(zip([m for m, _ in mets], ys.tolist()))
    for xv in (3.5, 7.5):
        ax.axvline(xv, color=INK2, lw=0.6, ls=(0, (1, 2)), alpha=0.7, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(0.6, 45)
    ax.set_xticks(range(len(mets)))
    ax.set_xticklabels([mt(l).replace("W1", W1) for _, l in mets], rotation=30, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(mets) - 0.4)
    ax.set_ylabel("metric / noise floor")
    ax.tick_params(axis="x", which="both", top=False)
    no_minor(ax, "x")
    legend_top(fig, ax, extra=[(Line2D([], [], color=INK, lw=0.9), "truth vs truth (= 1)")])
    _save(fig, "Fam4_floor_units", dict(ids="NFX.<metric>.<study>.<label>", values=data))
    p.close(fig)


def fam5_calibration(N) -> None:
    p = plt()
    fig, axes = p.subplots(1, 4, figsize=(7.4, 2.4), layout="constrained", sharey=False)
    data = {}
    for ax, (t, tl) in zip(axes, TARGETS):
        for k, (lab, study, c, mk) in enumerate((("CFM MLP", "backbone_cfm", BLUE, "o"), ("MDN MLP", "backbone_mdn", ORANGE, "D"))):
            for j, lvl in enumerate((50, 80, 90)):
                cov = _metric(study, "MLP", f"coverage_{t}_{lvl}")
                ideal = _metric(study, "MLP", f"coverage_ideal_M50_{lvl}")
                _dot(ax, j + (k - 0.5) * 0.25, (cov - ideal) * 100, c, mk, label=lab if j == 0 else None, ms=5)
                data.setdefault(lab, {})[f"{t}_{lvl}"] = ((cov - ideal) * 100).tolist()
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["50%", "80%", "90%"])
        ax.set_title(tl, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("coverage − finite-M ideal [%]")
    axes[0].legend(fontsize=6.3)
    _save(fig, "Fam5_interval_coverage", dict(note="central-interval coverage minus the ideal for M = 50 samples", values=data))
    p.close(fig)


def fam6_closure(N, stack=True) -> None:
    rows = [("truth", "truth", INK, "o"), ("CFM MLP", "coupling:independent", BLUE, "o"), ("MDN MLP", "backbone_mdn:MLP", ORANGE, "D"),
            ("LookupTable", "reference:lookup", GREY_MID, "s")]
    qs = [("logpt_resp_g_minus_uds", r"$g - uds$ mean response [×10³]", 1e3), ("logpt_resp_b_minus_uds", r"$b - uds$ mean response [×10³]", 1e3),
          ("mass_frac_ratio_g_uds", r"$g/uds$ $\langle m/p_T\rangle$", 1.0)]
    p = plt()
    # stacked: one column, three rows; otherwise three panels across the text width
    fig, axes = (p.subplots(3, 1, figsize=(3.4, 4.3), layout="constrained", sharey=True) if stack
                 else p.subplots(1, 3, figsize=(7.0, 2.3), layout="constrained", sharey=True))
    data = {}
    for ax, (q, ql, sc) in zip(axes, qs):
        tv = N[f"D3.truth.{q}"]
        lo, hi = (tv["value"] - tv["sd"]) * sc, (tv["value"] + tv["sd"]) * sc
        ax.axvspan(lo, hi, fc=FLOOR_FILL, ec="none", lw=0, zorder=0)
        for v in (lo, hi):
            ax.axvline(v, color=FLOOR_EDGE, lw=0.7, zorder=0)
        for i, (lab, key, c, mk) in enumerate(rows):
            e = N[f"D3.{key}.{q}"]
            pts(ax, [e["value"] * sc], [i], xerr=[e["sd"] * sc], color=c, marker=mk, ms=6, lw=1.4)
            data.setdefault(lab, {})[q] = dict(mean=e["value"] * sc, sd=e["sd"] * sc, seeds=(np.array(_per_seed(e)) * sc).tolist())
        ax.set_xlabel(ql, fontsize=8.5, loc="center")
        no_minor(ax, "y")
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
    legend_top(fig, axes[0], extra=[
        (Line2D([], [], marker="o", color=INK2, mew=0, ms=6, ls="-", lw=1.4), "mean ± seed SD"),
        (Patch(fc=FLOOR_FILL, ec=FLOOR_EDGE, lw=0.7), "truth ± seed SD")])
    _save(fig, "Fam6_flavour_closure", dict(ids="D3.<model>.<quantity>", band="truth ± seed SD", values=data))
    p.close(fig)


def fam7_per_seed(N) -> None:
    _per_seed_crps([("CFM MLP", "backbone_cfm", "MLP", BLUE), ("MDN MLP", "backbone_mdn", "MLP", ORANGE)], "Fam7_per_seed_crps",
                   "each seed has its own test split; the family difference is paired by seed")


def b10_per_seed_backbones(N) -> None:
    _per_seed_crps([("CFM MLP", "backbone_cfm", "MLP", GREY), ("CFM SwiGLU + LN", "backbone_cfm", "SwiGLU + LN", BB[0][2]),
                    ("CFM AdaLN-Zero", "backbone_cfm", "AdaLN-Zero", BB[1][2])],
                   "B10_per_seed_crps_backbones", "each seed has its own split; CFM variants move together (shared noise draws), "
                                                  "so their paired SD is small")


def _per_seed_crps(rows, name, note) -> None:
    p = plt()
    fig, ax = p.subplots(figsize=(4.0, 2.8), layout="constrained")
    data = {}
    for lab, st, l, c in rows:
        v = _metric(st, l, "crps_ratio_log_pT_resp")
        ax.plot([1, 2, 3], v, "-o", color=c, ms=4.5, label=lab, lw=1.3)
        data[lab] = v.tolist()
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["seed 1", "seed 2", "seed 3"])
    ax.set_ylabel(r"CRPS/floor, $p_T$ response")
    ax.legend(fontsize=6.5)
    ax.grid(axis="x", visible=False)
    _save(fig, name, dict(note=note, values=data))
    p.close(fig)


# ---------------------------------------------------------------------------- backbones
def b1_gain_vs_cost(N) -> None:
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    data = {}
    for lab, tag, c, mk in BB:
        x = N[f"TRAINX.cfm.{tag}_vs_cfm.MLP"]["value"]
        e = N[f"D2.crps_ratio.log_pT_resp.cfm.{tag}_vs_cfm.MLP"]
        avail = N["AVAIL.log_pT_resp"]["value"]
        a.errorbar(x, -e["value"] / avail * 100, yerr=e["ci95_halfwidth"] / avail * 100, fmt=mk, color=c, ms=6, capsize=0, label=lab)
        ll = N[f"LL.richardson.cfm.{tag}_vs_cfm.MLP"]
        b.errorbar(x, ll["value"] * 1e3, yerr=ll["ci95_halfwidth"] * 1e3, fmt=mk, color=c, ms=6, capsize=0)
        data[lab] = dict(train_ratio=x, gain_pct_skill=-e["value"] / avail * 100, ll_gain=ll["value"])
    for ax in (a, b):
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("training time / MLP")
    a.set_ylabel(r"$p_T$ CRPS gain [% of available skill]")
    b.set_ylabel(f"log-likelihood gain [{EM3} nats/jet]")
    a.legend(fontsize=6.3)
    _save(fig, "B1_gain_vs_cost", dict(note="bars: 95% CI (4.303·SD/√3)", values=data))
    p.close(fig)


def b6_paired_gains(N) -> None:
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained", sharey=True)
    data = {}
    for i, (lab, tag, c, mk) in enumerate(BB):
        e = N[f"D2.crps_ratio.log_pT_resp.cfm.{tag}_vs_cfm.MLP"]
        ll = N[f"LL.richardson.cfm.{tag}_vs_cfm.MLP"]
        a.plot(np.array(_per_seed(e)) * 1e3, [i] * 3, mk, ms=4, mfc="none", mec=c)
        a.plot([e["value"] * 1e3], [i], mk, ms=6, color=c)
        b.plot(np.array(_per_seed(ll)) * 1e3, [i] * 3, mk, ms=4, mfc="none", mec=c)
        b.plot([ll["value"] * 1e3], [i], mk, ms=6, color=c)
        data[lab] = dict(crps_pt=_per_seed(e), ll=_per_seed(ll))
    for ax in (a, b):
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="y", visible=False)
    a.set_yticks(range(len(BB)))
    a.set_yticklabels([r[0] for r in BB])
    a.invert_yaxis()
    a.set_xlabel("Δ CRPS/floor $p_T$ vs MLP [×10³]\n(− = better)")
    b.set_xlabel(f"Δ log-likelihood vs MLP [{EM3} nats]\n(+ = better)")
    _save(fig, "B6_paired_gains", dict(note="hollow = per-seed paired differences, filled = mean", values=data))
    p.close(fig)


def b7_ll_estimators(N) -> None:
    p = plt()
    fig, ax = p.subplots(figsize=(4.4, 2.8), layout="constrained")
    data = {}
    for lab, tag, c, mk in BB:
        ys = [N[f"LL.{e}.cfm.{tag}_vs_cfm.MLP"]["value"] * 1e3 for e in ("n", "2n", "richardson")]
        ax.plot([0, 1, 2], ys, "-", marker=mk, color=c, ms=5, label=lab)
        data[lab] = ys
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["100 steps", "200 steps", "Richardson"])
    ax.set_ylabel(f"Δ log-likelihood vs MLP [{EM3} nats]")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.3, loc="lower left")
    ax.grid(axis="x", visible=False)
    _save(fig, "B7_ll_estimator_stability", dict(ids="LL.{n,2n,richardson}.cfm.<bb>_vs_cfm.MLP", values=data))
    p.close(fig)


def b8_backbone_time(N) -> None:
    p = plt()
    fig, ax = p.subplots(figsize=(4.6, 2.6), layout="constrained")
    labs = ["MLP"] + [b[0] for b in BB]
    data = {}
    for k, steps in enumerate((10, 100)):
        vals = [N[f"TIME.cfm_mlp.cuda.b4096.s{steps}"]["value"]] + [N[f"TIME.cfm.{b[1]}.cuda.b4096.s{steps}"]["value"] for b in BB]
        ax.barh(np.arange(len(labs)) + (k - 0.5) * 0.38, vals, height=0.36, color=[AQUA, BLUE][k], label=f"{steps} steps")
        data[f"s{steps}"] = dict(zip(labs, vals))
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(["CFM " + l if l == "MLP" else l for l in labs])
    ax.invert_yaxis()
    ax.set_xlabel("GPU µs per jet (batch 4096)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", visible=False)
    _save(fig, "B8_backbone_sampling_time", dict(ids="TIME.cfm[_mlp].<bb>.cuda.b4096.s{10,100}", values=data))
    p.close(fig)


def b3_swiglu_init(N) -> None:
    sets = [("SwiGLU, no LN", "swiglu_no_ln", RED, "o"), ("SwiGLU, LN after every unit", "swiglu_ln_every_unit", BLUE, "s"),
            ("MLP", "mlp", GREY, "D")]
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.7), layout="constrained")
    data = {}
    for lab, key, c, mk in sets:
        ys = [N[f"SWIGLU.init.{key}.unit{u}.rms_input_dependent"]["value"] for u in range(7)]
        ax.plot(range(7), ys, "-", marker=mk, color=c, ms=5, label=lab)
        data[lab] = ys
    ax.set_yscale("log")
    ax.set_xlabel("unit (0 = input)")
    ax.set_ylabel("input-dependent RMS")
    ax.legend(fontsize=6.5, loc="lower left")
    _save(fig, "B3_swiglu_init_scale", dict(note="forward passes at the runs' initial weights; mean over seeds", values=data))
    p.close(fig)


def b9_swiglu_plateau(N) -> None:
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.6), layout="constrained")
    data = {}
    for lab, st, l, c in (("SwiGLU, no LN", "backbone_cfm_untrained", "SwiGLU (no LN)", RED),
                          ("SwiGLU + LN", "backbone_cfm", "SwiGLU + LN", BLUE), ("MLP", "backbone_cfm", "MLP", GREY)):
        for i, (_, d) in enumerate(sorted(handle_runs((st, l)).items())):
            tl = _m(str(d / "losses.json"))["train_losses"]
            ax.plot(range(1, len(tl) + 1), tl, color=c, lw=1.2, label=lab if i == 0 else None)
            data.setdefault(lab, []).append(tl)
    an = N["SWIGLU.plateau.analytic_train"]["value"]
    ax.axhline(an, color=INK, lw=0.8, ls=":")
    ax.text(100, an * 1.02, "mean-velocity loss", fontsize=6.5, ha="right", va="bottom", color=INK)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (MSE)")
    ax.legend(fontsize=6.5, loc="center right")
    _save(fig, "B9_swiglu_plateau", dict(note="three seeds each", analytic=an, values=data))
    p.close(fig)


def b4_mdn_curves(N) -> None:
    runs = load_json(OUT / "curves" / "curves.json")["runs"]
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    data = {}
    for lab, c in (("MDN MLP", GREY), ("MDN SwiGLU", ORANGE)):
        for i, r in enumerate([r for r in runs if r["label"] == lab]):
            ep = np.arange(1, len(r["val"]) + 1)
            a.plot(ep, r["train"], color=c, lw=1.1, label=lab if i == 0 else None)
            b.plot(ep, r["val"], color=c, lw=1.1)
            b.plot(r["best_epoch"], r["val"][r["best_epoch"] - 1], "o", color=c, ms=4, mec="white")
            data.setdefault(lab, []).append(dict(train=r["train"], val=r["val"], best=r["best_epoch"]))
    for ax, key, tl in ((a, "train", "training NLL"), (b, "val", "validation NLL")):
        vals = [v for lab in data for r in data[lab] for v in r[key][5:]]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_title(tl, fontsize=8.5)
        ax.set_xlabel("epoch")
    a.set_ylabel("NLL [nats/jet]")
    a.legend(fontsize=6.5)
    _save(fig, "B4_mdn_nll_curves", dict(note="dots: best validation epoch = evaluated checkpoint", values=data))
    p.close(fig)


def b2_probe_gap(N) -> None:
    runs = load_json(OUT / "curves" / "curves.json")["runs"]
    mlp = {r["seed"]: r for r in runs if r["study"] == "coupling" and r["label"] == "independent"}
    p = plt()
    fig, axes = p.subplots(1, 5, figsize=(7.4, 2.2), layout="constrained", sharey=True)
    data = {}
    for ax, (lab, tag, c, mk) in zip(axes, BB):
        name = "CFM " + lab.replace("+ bypass", "AdaLN-Zero + SwiGLU + bypass") if lab != "squeeze–expand" else "CFM squeeze–expand"
        diffs = np.array([np.asarray(r["val_crps_ratio"]["log_pT_resp"]) - np.asarray(mlp[r["seed"]]["val_crps_ratio"]["log_pT_resp"])
                          for r in runs if r["label"] == name]) * 1e3
        ep = np.arange(1, diffs.shape[1] + 1)
        ax.fill_between(ep[9:], (diffs.mean(0) - diffs.std(0, ddof=1))[9:], (diffs.mean(0) + diffs.std(0, ddof=1))[9:], color=c, alpha=0.2, lw=0)
        ax.plot(ep[9:], diffs.mean(0)[9:], color=c, lw=1.2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(lab, fontsize=7.5)
        ax.set_xlabel("epoch")
        data[lab] = diffs.tolist()
    axes[0].set_ylabel(r"probe CRPS/floor $p_T$, − MLP [×10³]")
    _save(fig, "B2_probe_gap", dict(note="validation probe: first 20,000 validation jets, m = 20, 20 steps; mean ± seed SD", values=data))
    p.close(fig)


# ---------------------------------------------------------------------------- couplings
def c3_partners(N) -> None:
    rows = [("minibatch OT", "minibatch_OT"), ("$p_T^{\\rm parton}$ bins", "pT-binned_OT"), ("flavor bins", "flavour-binned_OT"),
            ("flavor × $p_T^{\\rm parton}$ bins", "flavour_×_pT-binned_OT"), ("conditional OT β = 5", "conditional_OT_β=5")]
    p = plt()
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 3.7), layout="constrained")  # one column, panels stacked
    data = {}
    for i, (lab, tag) in enumerate(rows):
        c = CPL_C[tag]
        x1 = N[f"R10.repaired_cross_flavour_frac.{tag}"]
        x2 = N[f"R10.repaired_mean_abs_dlogpt.{tag}"]
        a.barh(i, x1["value"] * 100, xerr=(x1.get("sd") or 0) * 100, color=c, height=0.62, error_kw=dict(lw=1, ecolor=INK))
        b.barh(i, x2["value"], xerr=x2.get("sd") or 0, color=c, height=0.62, error_kw=dict(lw=1, ecolor=INK))
        data[lab] = dict(cross_flavour=x1["value"], dlogpt=x2["value"])
    ra, rb = N["R10.random_partner.cross_flavour_frac"]["value"] * 100, N["R10.random_partner.mean_abs_dlogpt"]["value"]
    a.axvline(ra, color=INK, ls=":", lw=1.1)
    b.axvline(rb, color=INK, ls=":", lw=1.1)
    a.text(ra - 1.5, len(rows) - 0.55, "random\npartner", fontsize=7, ha="right", va="bottom", color=INK2)
    for ax in (a, b):
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=8)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        no_minor(ax, "y")
    a.set_xlim(0, 62)
    b.set_xlim(0, 1.15)
    a.set_xlabel("re-paired noise from another flavor [%]", loc="center")
    b.set_xlabel(r"mean $|\Delta \ln p_T^{\rm parton}|$ to the partner", loc="center")
    _save(fig, "C3_partner_statistics", dict(note="± over 6 training batches of the seed-1 split; dotted: a uniformly random partner", values=data))
    p.close(fig)


def c7_residual_mass(N) -> None:
    groups = [("pt_parton", mt("p_T^parton [GeV]"), ["50-70", "70-100", "100-150", "150-250", "250-400", "400-1000"]),
              ("abs_eta", r"$|\eta_{\rm parton}|$", ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-2.7"]),
              ("nTrueInt", "nTrueInt (pileup)", ["0-15", "15-19", "19-23", "23-28", "28-100"])]
    p = plt()
    fig, axes = p.subplots(1, 3, figsize=(7.4, 2.5), layout="constrained", sharey=True)
    data = {}
    for ax, (var, xl, bins) in zip(axes, groups):
        r = [N[f"R12.retained_global_floor.{var}.{b}"] for b in bins]
        ax.errorbar(range(len(bins)), [e["value"] * 100 for e in r], yerr=[(e.get("sd") or 0) * 100 for e in r], fmt="o-",
                    color=YELLOW, ms=4.5, capsize=0)
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([b.replace("-", "–") for b in bins], fontsize=6.3, rotation=30)
        ax.set_xlabel(xl)
        ax.axhline(N["R12.mass_skill_retained.flavptot"]["value"] * 100, color=INK2, ls=":", lw=0.8)
        data[var] = {b: e["value"] for b, e in zip(bins, r)}
    axes[0].set_ylabel("mass skill retained [%]")
    _save(fig, "C7_residual_mass_loss", dict(note="flavour × pT-binned OT vs independent, global floor; dotted: overall", values=data))
    p.close(fig)


def c8_train_time(N) -> None:
    rows = [("independent", "independent"), ("minibatch OT", "minibatch_OT"), ("p_T^parton bins", "pT-binned_OT"),
            ("flavour bins", "flavour-binned_OT"), ("flavour × p_T^parton bins", "flavour_×_pT-binned_OT"),
            ("cond. OT β = 0.6 †", "conditional_OT_β=0.6"), ("cond. OT β = 5", "conditional_OT_β=5"),
            ("cond. OT β = 20 †", "conditional_OT_β=20"), ("cond. OT β = 65 †", "conditional_OT_β=65")]
    p = plt()
    fig, ax = p.subplots(figsize=(4.6, 2.8), layout="constrained")
    vals = [N[f"TIME.train_epoch_s.{t}"]["value"] for _, t in rows]
    ax.barh(range(len(rows)), vals, color=[GREY] + [VIOLET] * 4 + [BLUE] * 4, height=0.65)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f} s", va="center", fontsize=6.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([mt(r[0]) for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("training time per epoch [s] (525 steps, batch 16,384)")
    ax.grid(axis="y", visible=False)
    _save(fig, "C8_training_time_per_epoch", dict(ids="TIME.train_epoch_s.<c>", values=dict(zip([r[0] for r in rows], vals))))
    p.close(fig)


def c9_beta_scan(N) -> None:
    rows = load_json(OUT.parent / "cot_beta_calibration.json")["rows"]
    pos = [r for r in rows if r["beta"] > 0]
    p = plt()
    fig, ax = p.subplots(figsize=(4.6, 2.8), layout="constrained")
    x = [r["beta"] for r in pos]
    ax.plot(x, [r["repaired_frac"] * 100 for r in pos], "-", color=BLUE, lw=1.4, label="re-paired rows")
    ax.plot(x, [r["cost_over_identity"] * 100 for r in pos], "-", color=ORANGE, lw=1.4, label="transport cost (% of independent)")
    for b in (0.6, 5.0, 20.0, 65.0):
        r = min(pos, key=lambda r: abs(r["beta"] - b))
        ax.plot(b, r["repaired_frac"] * 100, "o", color=BLUE, ms=5)
        ax.plot(b, r["cost_over_identity"] * 100, "s", color=ORANGE, ms=5)
        ax.annotate(f"β = {b:g}", (b, r["repaired_frac"] * 100), xytext=(4, 4), textcoords="offset points", fontsize=6.3)
    ax.set_xscale("log")
    ax.set_xlabel("β (weight of the conditioner distance)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=6.5, loc="center left")
    _save(fig, "C9_beta_scan", dict(source="Results/cot_beta_calibration.json (6 training batches, seed-1 split)", rows=rows))
    p.close(fig)


def c10_closure_couplings(N) -> None:
    rows = [(l, t) for l, t, _, _ in CPL] + [("cond. OT β = 0.6 †", "conditional_OT_β=0.6"), ("cond. OT β = 20 †", "conditional_OT_β=20")]
    p = plt()
    # one column: the share of the g - uds split on top, the mass ratio below
    fig, (a, b) = p.subplots(2, 1, figsize=(3.4, 4.7), layout="constrained")
    data = {}
    tv = N["D3.truth.mass_frac_ratio_g_uds"]
    for i, (lab, tag) in enumerate(rows):
        c = CPL_C[tag]
        k = N[f"D3X.kept_g_uds.coupling:{tag}"]["value"] * 100
        mr = N[f"D3.coupling:{tag}.mass_frac_ratio_g_uds"]
        a.barh(i, k, color=c, height=0.62)
        a.text(k + 2, i, f"{k:.0f}%", va="center", fontsize=7.5)
        pts(b, [mr["value"]], [i], xerr=[mr["sd"]] if mr.get("sd") else None, color=c, marker="o", ms=5.5, lw=1.3)
        data[lab] = dict(kept_split=k, mass_ratio=mr["value"], sd=mr.get("sd"))
    b.axvspan(tv["value"] - tv["sd"], tv["value"] + tv["sd"], fc=FLOOR_FILL, ec="none", zorder=0, label="truth ± seed SD")
    b.axvline(tv["value"], color=FLOOR_EDGE, lw=0.8, zorder=0)
    for ax in (a, b):
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([mt(r[0]) for r in rows], fontsize=7.5)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        no_minor(ax, "y")
    a.set_xlim(0, 118)
    a.set_xlabel("g − uds response split kept [%]", loc="center")
    b.set_xlabel(r"g/uds $\langle m/p_T\rangle$", loc="center")
    legend_top(fig, [b])
    _save(fig, "C10_closure_couplings", dict(note="fiducial closure sample (90–110 GeV); bars: seed SD (three-seed rows)", values=data))
    p.close(fig)


def c11_per_flavour_w1(N) -> None:
    flav = ["d", "u", "s", "c", "b", "g"]
    sel = [CPL[0], CPL[1], CPL[2], CPL[3], CPL[4]]
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
    data = {}
    for ax, (t, tl) in zip(axes, (TARGETS[0], TARGETS[3])):
        for k, (lab, tag, c, mk) in enumerate(sel):
            v = np.array([[_m(str(d / "metrics.json"))[f"{f}/w1_{t}"] for f in flav]
                          for _, d in sorted(handle_runs(("coupling", CPL_LABEL[tag])).items())]) * 1e3
            ax.plot(np.arange(len(flav)) + (k - 2) * 0.14, v.mean(0), mk, ms=5, color=c, label=mt(lab), ls="none")
            data.setdefault(lab, {})[t] = v.tolist()
        ax.set_yscale("log")
        ax.set_xticks(range(len(flav)))
        ax.set_xticklabels(flav)
        ax.set_xlabel("parton flavour")
        ax.set_ylabel(f"W1, {tl} [×10³]")
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=5, fontsize=6.5)
    _save(fig, "C11_per_flavour_w1_couplings", dict(source="run metrics.json <flavour>/w1_<target>; seed means", values=data))
    p.close(fig)


def c12_training_histories(N) -> None:
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    data = {}
    for lab, tag, c, mk in CPL[1:]:
        for i, (_, d) in enumerate(sorted(handle_runs(("coupling", CPL_LABEL[tag])).items())):
            l = _m(str(d / "losses.json"))
            if l.get("transport_cost_history"):
                a.plot(range(1, len(l["transport_cost_history"]) + 1), l["transport_cost_history"], color=c, lw=1, label=mt(lab) if i == 0 else None)
            b.plot(range(1, len(l["val_losses"]) + 1), l["val_losses"], color=c, lw=1, label=mt(lab) if i == 0 else None)
            data.setdefault(lab, []).append(dict(cost=l.get("transport_cost_history"), val=l["val_losses"]))
    for i, (_, d) in enumerate(sorted(handle_runs(("coupling", "independent")).items())):
        l = _m(str(d / "losses.json"))
        b.plot(range(1, len(l["val_losses"]) + 1), l["val_losses"], color=GREY, lw=1.3, label="independent" if i == 0 else None)
    a.set_xlabel("epoch")
    a.set_ylabel("mean OT cost per batch\n(conditional OT: incl. the β term)")
    b.set_xlabel("epoch")
    b.set_ylabel("validation flow-matching loss")
    b.legend(fontsize=6, loc="upper right")
    _save(fig, "C12_training_histories", dict(note="validation loss is not comparable across couplings: OT lowers it by construction",
                                               values=data))
    p.close(fig)


def c14_probe_curves(N) -> None:
    runs = load_json(OUT / "curves" / "curves.json")["runs"]
    names = {"independent": "independent", "minibatch_OT": "minibatch OT", "pT-binned_OT": "p_T^parton-binned OT",
             "flavour-binned_OT": "flavour-binned OT", "flavour_×_pT-binned_OT": "flavour × p_T^parton-binned OT",
             "conditional_OT_β=5": "conditional OT β=5"}
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    data = {}
    for ax, (t, tl) in zip(axes, (TARGETS[0], TARGETS[3])):
        for lab, tag, c, mk in CPL:
            v = np.array([r["val_crps_ratio"][t] for r in runs if r["study"] == "coupling" and r["label"] == names[tag]])
            ax.plot(range(1, v.shape[1] + 1), v.mean(0), color=c, lw=1.4, label=mt(lab), zorder=3 if tag == "independent" else 2)
            data.setdefault(lab, {})[t] = v.tolist()
        ax.set_xlabel("epoch")
        ax.set_ylabel(f"probe CRPS/floor, {tl}", loc="center")
        ax.set_xlim(0, 100)
    axes[0].set_ylim(0.96, 1.005)   # the first epochs start above 1; the plateau is what matters
    legend_top(fig, axes[0])
    _save(fig, "C14_probe_curves_couplings", dict(note="validation probe, seed mean; the pT panel starts at 0.96, the first epochs lie above", values=data))
    p.close(fig)


def c15_ll_couplings(N) -> None:
    rows = [(l, t) for l, t, _, _ in CPL[1:]] + [("cond. OT β = 0.6 †", "conditional_OT_β=0.6"), ("cond. OT β = 20 †", "conditional_OT_β=20"),
                                                ("cond. OT β = 65 †", "conditional_OT_β=65")]
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 2.9), layout="constrained")
    data = {}
    for i, (lab, tag) in enumerate(rows):
        e = N[f"LL.richardson.coupling.{tag}_vs_cfm.MLP"]
        single = (e.get("n_seeds") or 0) < 3
        c = CPL_C[tag]
        v = e["value"] * 1e3
        ax.barh(i, v, color=c, height=0.62, alpha=0.4 if single else 1.0, edgecolor=c, lw=0.8)
        ax.text(v - 8 if v < 0 else v + 16, i, f"{v:+.1f}" + (" †" if single else ""), va="center", ha="right" if v < 0 else "left", fontsize=7.5)
        data[lab] = e["value"]
    ax.axvline(0, color=INK, lw=0.9, zorder=3)
    ax.set_xlim(-420, 75)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([mt(r[0]) for r in rows], fontsize=7.5)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlabel(f"Δ log-likelihood [{EM3} nats]", loc="center")
    no_minor(ax, "y")
    _save(fig, "C15_ll_couplings", dict(note="Richardson estimate; pale: single seed", values=data))
    p.close(fig)


# ---------------------------------------------------------------------------- solver steps
def f8_cost_quality(N) -> None:
    """Core cost-quality: the CFM MLP at 5-100 midpoint steps against the MDN MLP, on measured GPU time."""
    from matplotlib.ticker import FormatStrFormatter

    steps = [5, 10, 25, 50, 100]
    us = [N[f"TIME.cfm_mlp.cuda.b4096.s{s}"]["value"] for s in steps]
    mdn_us = N["TIME.mdn_mlp.cuda.b4096"]["value"]
    p = plt()
    fig, axes = p.subplots(2, 2, figsize=(7.0, 4.6), layout="constrained", sharex=True)
    data = {"cfm_us": us, "mdn_us": mdn_us}
    for j, (t, tl) in enumerate((TARGETS[0], TARGETS[3])):
        for i, (m, ml, sc) in enumerate((("crps_ratio", "CRPS/floor", 1.0), ("w1", f"{W1} [{EM3}]", 1e3))):
            ax = axes[i, j]
            if m == "w1":
                fl = N[f"NF.w1_{t}"]["value"] * sc
                ax.axhspan(0, fl, fc=FLOOR_FILL, ec="none", lw=0, zorder=0, label="truth-vs-truth floor")
                ax.axhline(fl, color=FLOOR_EDGE, lw=0.7, zorder=0)
            ys = [N[f"STEPS.{m}_{t}.s{s}.independent"]["value"] * sc for s in steps]
            ax.plot(us, ys, "-", marker="o", color=BLUE, ms=4.5, lw=1.4, label="CFM MLP, 5–100 steps", zorder=3)
            for u, y, s in zip(us, ys, steps):
                ax.annotate(str(s), (u, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=INK2)
            e = N[f"ABS.backbone_mdn.MLP.{m}_{t}"]
            ax.plot([mdn_us], [e["value"] * sc], "D", color=ORANGE, ms=6, label="MDN MLP", zorder=3)
            data[f"{m}_{t}"] = dict(cfm=ys, mdn=e["value"] * sc)
            ax.set_xscale("log")
            ax.set_ylabel(f"{ml}, {tl}" if m == "w1" else f"{ml}, {tl}", fontsize=8.5, loc="center")
            if m == "w1":
                ax.set_ylim(bottom=0)
                ax.set_xlabel("measured GPU time [µs per jet], batch 4096", loc="center")
            else:
                # the CRPS panels span less than 1e-3: plain tick labels, no offset text
                ax.ticklabel_format(axis="y", useOffset=False)
                lo, hi = ax.get_ylim()
                dec = max(3, int(np.ceil(-np.log10(max(hi - lo, 1e-9)))) + 1)
                ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{dec}f"))
    legend_top(fig, axes[1, 1], extra=[], rows=1)
    _save(fig, "Fam8_cost_vs_quality", dict(note="seed means (CFM at each midpoint step count, numbers next to the points); the family difference is "
                                                 "paired by seed in the D4 table, since each seed has its own split; "
                                                 "timing: seed-1 checkpoints, one GPU", ids="STEPS.<metric>_<t>.s<N>.independent, "
                                                 "ABS.backbone_mdn.MLP.<metric>_<t>, TIME.*", values=data))
    p.close(fig)


def v1_cost_quality(N) -> None:
    steps = [5, 10, 25, 50, 100]
    us = [N[f"TIME.cfm_mlp.cuda.b4096.s{s}"]["value"] for s in steps]
    sel = [CPL[0], CPL[4], CPL[5], CPL[2]]
    p = plt()
    fig, axes = p.subplots(2, 1, figsize=(3.4, 4.6), layout="constrained", sharex=True)  # one column, panels stacked
    data = {}
    for ax, (t, tl) in zip(axes, (TARGETS[0], TARGETS[3])):
        fl = N[f"NF.w1_{t}"]["value"] * 1e3
        ax.axhspan(0, fl, fc=FLOOR_FILL, ec="none", lw=0, zorder=0, label="truth vs truth floor")
        ax.axhline(fl, color=FLOOR_EDGE, lw=0.7, zorder=0)
        for lab, tag, c, mk in sel:
            ys = [N[f"STEPS.w1_{t}.s{s}.{tag}"]["value"] * 1e3 for s in steps]
            ax.plot(us, ys, "-", marker=mk, color=c, ms=4, lw=1.3, label=mt(lab), zorder=3)
            data.setdefault(lab, {})[t] = ys
        ax.set_xscale("log")
        ax.set_ylabel(f"{W1}, {tl} [{EM3}]", loc="center", fontsize=8.5)
        ax.set_ylim(bottom=0)
    axes[1].set_xticks(us)
    axes[1].set_xticklabels([f"{u:.1f}\n({s})" for u, s in zip(us, steps)], fontsize=7.5)
    axes[1].minorticks_off()
    axes[0].tick_params(axis="x", which="both", labelbottom=False)
    axes[1].set_xlabel("measured GPU time [µs per jet] (midpoint steps)", loc="center")
    legend_top(fig, axes[0], rows=2)
    _save(fig, "V1_cost_vs_quality", dict(note="band: truth-vs-truth W1 floor; the same CFM MLP timing for every coupling", us=us, values=data))
    p.close(fig)


def v2_crps_steps(N) -> None:
    steps = [5, 10, 25, 50, 100]
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    for ax, (t, tl) in zip(axes, (TARGETS[0], TARGETS[3])):
        for lab, tag, c, mk in CPL:
            ys = [N[f"STEPSD.crps_ratio_{t}.s{s}_vs_s100.{tag}"]["value"] * 1e4 if s != 100 else 0.0 for s in steps]
            ax.plot(steps, ys, "-", marker=mk, color=c, ms=4, label=mt(lab))
        ax.axhline(1, color=INK2, ls=":", lw=0.8)
        ax.axhline(-1, color=INK2, ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(steps)
        ax.set_xticklabels([str(s) for s in steps])
        ax.set_xlabel("midpoint steps")
        ax.set_ylabel(f"CRPS/floor − 100-step value, {tl} [{EM4}]")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=6, fontsize=6.3)
    _save(fig, "V2_crps_vs_steps", dict(note="dotted: the rule's 10⁻⁴ tolerance; seed means", ids="STEPSD.crps_ratio_<t>.s<N>_vs_s100.<c>"))
    p.close(fig)


def v3_dphi_gain(N) -> None:
    steps = [5, 10, 25, 50, 100]
    p = plt()
    fig, ax = p.subplots(figsize=(4.2, 2.6), layout="constrained")
    e = [N[f"MATCHED.w1_delta_phi.s{s}.flavour_×_pT-binned_OT"] for s in steps]
    ax.errorbar(steps, [x["value"] * 1e3 for x in e], yerr=[x["sd"] * 1e3 for x in e], fmt="o-", color=YELLOW, ms=5, capsize=0,
                label=mt("flavour × p_T^parton OT − independent"))
    fl = N["NF.w1_delta_phi"]["value"] * 1e3
    ax.axhspan(-fl, fl, color=GREY_LIGHT, lw=0, label="± truth-vs-truth W1 Δφ floor")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(steps)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("midpoint steps")
    ax.set_ylabel(r"Δ W1 $\Delta\phi$ [×10³]")
    ax.legend(fontsize=6.3, loc="lower right")
    _save(fig, "V3_dphi_gain_vs_floor", dict(ids="MATCHED.w1_delta_phi.s<N>.flavour_×_pT-binned_OT, NF.w1_delta_phi"))
    p.close(fig)


# ---------------------------------------------------------------------------- metrics
def m2_marginal_sampler(N) -> None:
    mets = [(f"w1_{t}", f"W1 {tl}") for t, tl in TARGETS] + [(f"kl_{t}", f"KL {tl}") for t, tl in TARGETS] + \
           [("fpd_target", "FPD target"), ("fpd_joint", "FPD joint")]
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained", gridspec_kw=dict(width_ratios=[2.4, 1]))
    vals = [N[f"NFX.{m}.reference.marginal"]["value"] for m, _ in mets]
    a.bar(range(len(mets)), vals, color=[GREY] * 8 + [GREY, RED], width=0.65)
    a.axhline(1, color=INK, ls=":", lw=0.9)
    a.set_yscale("log")
    a.set_xticks(range(len(mets)))
    a.set_xticklabels([mt(l) for _, l in mets], rotation=30, ha="right", fontsize=7)
    a.set_ylabel("Marginal sampler / noise floor")
    a.grid(axis="x", visible=False)
    auc = (("truth vs truth", None, "#bbbbbb"), ("CFM MLP", "backbone_cfm.MLP", BLUE), ("MDN MLP", "backbone_mdn.MLP", ORANGE),
           ("Marginal", "reference.marginal", RED))
    for i, (lab, key, c) in enumerate(auc):
        v = N["NF.clf_auc_conditional_test"]["value"] if key is None else N[f"ABS.{key}.clf_auc_conditional_test"]["value"]
        b.bar(i, v, color=c, width=0.6)
        b.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=6.5)
    b.set_ylim(0.45, 0.75)
    b.set_xticks(range(len(auc)))
    b.set_xticklabels([a[0] for a in auc], fontsize=6.5, rotation=20, ha="right")
    b.set_ylabel("conditional classifier AUC")
    b.grid(axis="x", visible=False)
    _save(fig, "M2_marginal_sampler", dict(ids="NFX.<metric>.reference.marginal, ABS.*.clf_auc_conditional_test, NF.clf_auc_conditional_test",
                                           values=dict(zip([m for m, _ in mets], vals))))
    p.close(fig)


def m3_detection_matrix(N) -> None:
    fams = [("CRPS/floor m", ["crps_ratio.log_mass_frac"]), ("log-likelihood", ["log_likelihood"]), ("FPD joint", ["fpd.joint"]),
            ("$W_{\\mathrm{1}}$ m", ["w1.log_mass_frac"]), ("AUC conditional", ["auc.conditional"]), ("AUC marginal", ["auc.marginal"]),
            ("collapse", ["collapse.m"]), ("closure g−uds", ["closure.logpt_resp_g_minus_uds"]),
            ("HDR (max dev., rank KS)", ["hdr.max_deviation", "hdr.rank_ks"]),
            ("PIT KS (any target)", [f"pit_ks.{t}" for t, _ in TARGETS]),
            ("90% coverage (any target)", [f"coverage_err.90.{t}" for t, _ in TARGETS])]
    cols = CPL[1:]
    T = np.zeros((len(fams), len(cols)))
    for i, (_, rows) in enumerate(fams):
        for j, (_, tag, _, _) in enumerate(cols):
            T[i, j] = max(N[f"D2.{r}.coupling.{tag}_vs_coupling.independent"]["t"] for r in rows)
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 3.7), layout="constrained")
    from matplotlib.colors import ListedColormap

    ax.imshow(T > T_RES, cmap=ListedColormap(["#efefef", RED]), aspect="auto", vmin=0, vmax=1)
    for i in range(len(fams)):
        for j in range(len(cols)):
            ax.text(j, i, f"{T[i, j]:+.1f}", ha="center", va="center", fontsize=6.8, color="white" if T[i, j] > T_RES else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["minibatch", "$p_T^{\\rm parton}$ bins", "flavor bins", "flavor ×\n$p_T^{\\rm parton}$", "cond. OT\nβ = 5"], rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f[0] for f in fams], fontsize=7.5)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
    _save(fig, "M3_detection_matrix", dict(note="paired t, + = coupling worse, max over the rows of a family; red: t > 4.30", t=T.tolist(),
                                           rows=[f[0] for f in fams], cols=[c[0] for c in cols]))
    p.close(fig)


def m5_kpd_vs_fpd(N) -> None:
    cols = CPL[1:]
    p = plt()
    fig, ax = p.subplots(figsize=(4.8, 2.6), layout="constrained")
    for k, (lab, key, c) in enumerate((("FPD joint", "D2.fpd.joint", BLUE), ("KPD joint", "PAIR.kpd.joint", ORANGE))):
        ts = [N[f"{key}.coupling.{tag}_vs_coupling.independent"]["t"] for _, tag, _, _ in cols]
        ax.bar(np.arange(len(cols)) + (k - 0.5) * 0.38, ts, width=0.36, color=c, label=lab)
    ax.axhline(T_RES, color=INK, ls=":", lw=0.9)
    ax.text(len(cols) - 0.5, T_RES + 0.5, "t = 4.30", fontsize=6.5, ha="right", va="bottom")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([mt(c[0]) for c in cols], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("paired t (+ = worse)")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    _save(fig, "M5_kpd_vs_fpd", dict(ids="D2.fpd.joint.*, PAIR.kpd.joint.*"))
    p.close(fig)


def m7_w1_floor_couplings(N) -> None:
    rows = [("independent", "coupling.independent"), ("conditional OT β = 5", "coupling.conditional_OT_β=5"),
            ("flavor × $p_T^{\\rm parton}$ OT", "coupling.flavour_×_pT-binned_OT"), ("$p_T^{\\rm parton}$-binned OT", "coupling.pT-binned_OT"),
            ("flavor-binned OT", "coupling.flavour-binned_OT"), ("minibatch OT", "coupling.minibatch_OT"),
            ("Marginal sampler", "reference.marginal")]
    p = plt()
    fig, ax = p.subplots(figsize=(3.4, 3.4), layout="constrained")
    ax.axvline(1, color=INK, ls=":", lw=1.0, zorder=1)
    for k, (t, tl) in enumerate(TARGETS):
        ax.plot([N[f"NFX.w1_{t}.{key}"]["value"] for _, key in rows], np.arange(len(rows)) + (k - 1.5) * 0.14, "o", ms=4.2,
                color=TARGET_C[t], label=tl, mew=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlabel(f"{W1} / truth-vs-truth floor", loc="center")
    no_minor(ax, "y")
    legend_top(fig, ax)
    _save(fig, "M7_w1_floor_units_couplings", dict(ids="NFX.w1_<target>.<study>.<label>"))
    p.close(fig)


def m8_fair_vs_plain(N) -> None:
    rows = [("Marginal sampler", "marginal"), ("LookupTable", "lookup"), ("CFM MLP", "independent")]
    p = plt()
    fig, ax = p.subplots(figsize=(4.6, 2.4), layout="constrained")
    for k, (est, c) in enumerate((("fair", BLUE), ("plain", ORANGE))):
        v = [N[f"CRPS.{key}.{est}.log_pT_resp"]["value"] for _, key in rows]
        ax.barh(np.arange(len(rows)) + (k - 0.5) * 0.38, v, height=0.36, color=c, label=f"{est} estimator")
    ax.axvline(1, color=INK, ls=":", lw=0.9)
    ax.set_xlim(0.95, 1.03)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(r"CRPS/floor, $p_T$ response (m = 50)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, "M8_fair_vs_plain_crps", dict(ids="CRPS.<model>.{fair,plain}.log_pT_resp", note="plain ≈ fair + 1/m for a marginal sampler"))
    p.close(fig)


def m9_coverage_couplings(N) -> None:
    p = plt()
    fig, axes = p.subplots(1, 4, figsize=(7.4, 2.5), layout="constrained", sharey=True)
    for ax, (t, tl) in zip(axes, TARGETS):
        for j, (lab, tag, c, mk) in enumerate(CPL):
            cov = _metric("coupling", CPL_LABEL[tag], f"coverage_{t}_90") - _metric("coupling", CPL_LABEL[tag], "coverage_ideal_M50_90")
            _dot(ax, j, cov * 100, c, mk, ms=5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(CPL)))
        ax.set_xticklabels(["indep.", "mb", "pT", "fl", "fl×pT", "β=5"], fontsize=6.3, rotation=40)
        ax.set_title(tl, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("90% coverage − ideal [%]")
    _save(fig, "M9_coverage_couplings", dict(note="nominal 90% central interval, ideal 0.866 for M = 50; hollow = seeds"))
    p.close(fig)


ALL = (d3_flavour_mix, d4_truth_flavour_response, fam3_hdr_matched, fam4_floor_units, fam5_calibration, fam6_closure, fam7_per_seed,
       f8_cost_quality, b10_per_seed_backbones,
       b1_gain_vs_cost, b6_paired_gains, b7_ll_estimators, b8_backbone_time, b3_swiglu_init, b9_swiglu_plateau, b4_mdn_curves,
       b2_probe_gap, c3_partners, c7_residual_mass, c8_train_time, c9_beta_scan, c10_closure_couplings, c11_per_flavour_w1,
       c12_training_histories, c14_probe_curves, c15_ll_couplings, v1_cost_quality, v2_crps_steps, v3_dphi_gain,
       m2_marginal_sampler, m3_detection_matrix, m5_kpd_vs_fpd, m7_w1_floor_couplings, m8_fair_vs_plain, m9_coverage_couplings)


def item_focus_more(numbers: Numbers) -> None:
    N = _n()
    failed = []
    for f in ALL:
        try:
            f(N)
        except Exception as ex:  # noqa: BLE001
            failed.append(f"{f.__name__}: {type(ex).__name__}: {ex}")
    print(f"[focus_more] {len(ALL) - len(failed)} of {len(ALL)} figures")
    for x in failed:
        print("  FAILED", x)
