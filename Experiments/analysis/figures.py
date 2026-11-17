"""
Figures from the JSON the analysis items write (no data load, no model):

F1 skill retained per coupling, p_T vs mass (D1 numbers), seed SD as bars, with a
   zoom on the near-independent couplings; A5 the same for Δη and Δφ;
F2 flavour closure against the truth band: the couplings and the reference samplers
   (F2_closure_couplings), and every model (F2_closure);
F3 W1 against midpoint steps for every 3-seed coupling, with the truth-vs-truth W1
   noise floor as a band, the converged step count in the legend and, on a top
   axis, the CFM MLP's measured GPU time per jet at those steps;
F4 the D2 sensitivity map: signed paired t (+ = variant worse), colour capped at
   ±20, cells with |t| > 4.30 (3 seeds) outlined; a reduced, grouped main version
   (F4_sensitivity_main) and every row (F4_d2_sensitivity);
A4 the conditional-OT β scan: re-paired fraction and transport cost against β
   (Results/cot_beta_calibration.json) and the seed-1 validation CRPS/floor excess
   that selected β (COT.* numbers).
A figure whose input is missing is skipped with a message.
"""

from __future__ import annotations

import numpy as np

from .common import NUMBERS, OUT, SEEDS, Numbers, load_json
from .figstyle import DIVERGING, FLOOR_EDGE, FLOOR_FILL, GREY_LIGHT, INK, INK2, W1, EM3, dodge, legend_top, plt, pts, save
from .tables import COUPLINGS, T_CRIT, TARGETS, TMD

CMD = "python Experiments/run_analysis.py --item figures"


def _plot_name(label: str) -> str:
    import compare_variants as cv

    d = cv.DISPLAY.get(label, (label,))
    return d[2] if len(d) > 2 else d[0]


def _mt(s: str) -> str:
    """Markdown display names in matplotlib: p_T^parton as mathtext."""
    return s.replace("p_T^parton", r"$p_T^{\rm parton}$")


def _color(label: str) -> str:
    from .figstyle import CPL_C

    tag = label.replace(" ", "_")
    if tag in CPL_C:
        return CPL_C[tag]
    import compare_variants as cv

    return cv.COLORS.get(label, cv.COT_COLOR)


def _marker(label: str) -> str:
    import compare_variants as cv

    return cv.MARKERS.get(label, cv.COT_MARKER)


def _skill_points(nums: dict, tx: str, ty: str) -> list:
    """(label, x %, y %, sd x, sd y, single seed, name) per coupling other than independent."""
    out = []
    for lab in COUPLINGS[1:]:
        tag = lab.replace(" ", "_")
        ex, ey = nums.get(f"D1.skill_retained.{tx}.{tag}"), nums.get(f"D1.skill_retained.{ty}.{tag}")
        if ex is None or ey is None:
            continue
        single = (ex.get("n_seeds") or 0) < 3
        name = _plot_name(lab) + (" †" if single else "")
        rep = nums.get(f"D1.repaired_frac.{tag}")
        if lab.startswith("conditional OT") and rep is not None:
            name += f", {rep['value'] * 100:.0f}% re-paired"
        out.append((lab, ex["value"] * 100, ey["value"] * 100, None if ex.get("sd") is None else ex["sd"] * 100,
                    None if ey.get("sd") is None else ey["sd"] * 100, single, name))
    return out


def _skill_panel(ax, pts, lim, labels: dict) -> None:
    ax.axhline(100, color=INK2, lw=0.8, zorder=1)
    ax.axvline(100, color=INK2, lw=0.8, zorder=1)
    ax.plot(lim, lim, color=INK2, lw=0.6, ls=":", zorder=1)
    for lab, x, y, xe, ye, single, name in pts:
        if not (lim[0] <= x <= lim[1] and lim[0] <= y <= lim[1]):
            continue
        c = _color(lab)
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=_marker(lab), ms=7, color=c, mfc="white" if single else c, mec=c,
                    mew=1.4, elinewidth=1.0, capsize=0, zorder=3)
        if lab in labels:
            dx, dy, ha = labels[lab]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK, ha=ha,
                        va="center")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)


def fig1_skill_retained(tx: str = "log_pT_resp", ty: str = "log_mass_frac", name: str = "F1_skill_retained") -> None:
    """Two panels: the whole range and a zoom on the couplings within a few % of independent coupling."""
    nums = {e["id"]: e for e in load_json(NUMBERS)["numbers"]} if NUMBERS.exists() else {}
    pts = _skill_points(nums, tx, ty)
    if not pts:
        print(f"[figures] {name} skipped: no D1 numbers")
        return
    p = plt()
    fig, (a, b) = p.subplots(1, 2, figsize=(7.4, 3.7), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1]))
    near = [q for q in pts if q[1] > 90 and q[2] > 90]
    lo = min([90.0] + [min(q[1], q[2]) - 1.0 for q in near])
    far = {q[0]: ((7, 0, "left") if q[1] < 55 else (-8, 0, "right")) for q in pts if q not in near}
    _skill_panel(a, pts, (0, 108), far)
    from matplotlib.patches import Rectangle

    a.add_patch(Rectangle((lo, lo), 101.5 - lo, 101.5 - lo, fill=False, lw=0.6, ec=INK2, ls="--", zorder=1))
    a.text(lo - 1, 104, "zoom →", fontsize=6.5, color=INK2, ha="right")
    # the zoom: points closer than 0.4 % on both axes share one label (β = 20 and 65 coincide at this scale)
    groups = []
    for q in sorted(near, key=lambda q: -q[2]):
        g = next((g for g in groups if abs(g[0][1] - q[1]) < 0.4 and abs(g[0][2] - q[2]) < 0.4), None)
        (g.append(q) if g else groups.append([q]))
    _skill_panel(b, near, (lo, 101.5), {})
    for k, g in enumerate(groups):
        x, y = np.mean([q[1] for q in g]), np.mean([q[2] for q in g])
        text = g[0][6] if len(g) == 1 else "; ".join(q[6] for q in g)
        if len(g) > 1:
            text = text.replace("; conditional OT ", ";\n  ")
        below = y < 97
        b.annotate(text, (x, y), xytext=(0, -14) if below else (-10, 10 if k == 0 else -10),
                   textcoords="offset points", fontsize=6.6, color=INK, ha="center" if below else "right",
                   va="top" if below else "center")
    tm = {"log_pT_resp": r"$p_T$ response", "log_mass_frac": "mass", "delta_eta": r"$\Delta\eta$", "delta_phi": r"$\Delta\phi$"}
    for ax in (a, b):
        ax.set_xlabel(f"skill retained, {tm[tx]} [% of independent]")
    a.set_ylabel(f"skill retained, {tm[ty]} [% of independent]")
    a.text(2, 101.5, "independent coupling = 100 %", fontsize=6.5, color=INK2, va="bottom")
    data = {q[0]: dict(retained_x_pct=q[1], retained_y_pct=q[2], sd_x_pct=q[3], sd_y_pct=q[4], single_seed=q[5])
            for q in pts}
    save(fig, name, dict(x=tx, y=ty, ids="D1.skill_retained.<target>.<coupling>, D1.repaired_frac.<coupling>",
                         error_bars="seed SD of the per-seed ratios (3-seed rows); none for single-seed rows (hollow)",
                         points=data), CMD)
    p.close(fig)


def fig2_closure(only_couplings: bool = False) -> None:
    path = OUT / "closure" / "closure.json"
    if not path.exists():
        print("[figures] 2 skipped: no closure.json")
        return
    from .reports import _name

    c = load_json(path)
    qs = [("logpt_resp_g_minus_uds", r"$\langle\ln R\rangle_g - \langle\ln R\rangle_{uds}$ [$\times10^3$]", 1e3),
          ("mass_frac_ratio_g_uds", r"$\langle m/p_T\rangle_g\,/\,\langle m/p_T\rangle_{uds}$", 1.0)]
    keys = [k for k in c["runs"] if not k.startswith("reference:")]
    if only_couplings:
        keys = [f"coupling:{lab}" for lab in COUPLINGS if f"coupling:{lab}" in c["runs"]]
    keys += [k for k in c["runs"] if k.startswith("reference:")]
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(7.4, 0.26 * len(keys) + 1.0), sharey=True, layout="constrained")
    data = {"truth": c["truth"], "runs": {}}
    for ax, (q, xlabel, sc) in zip(axes, qs):
        tv = np.array([c["truth"][str(s)][q] for s in SEEDS]) * sc
        lo, hi = tv.min(), tv.max()
        ax.axvspan(lo, hi, color=GREY_LIGHT, lw=0, zorder=0, label="truth (range over seeds)")
        ax.axvline(tv.mean(), color=INK2, lw=0.8, zorder=1)
        for i, k in enumerate(keys):
            vals = np.array([v[q] for v in c["runs"][k].values()]) * sc
            lab = k.split(":", 1)[1]
            col = INK2 if k.startswith("reference:") else _color(lab)
            if only_couplings and lab == "independent":
                col = INK
            ax.scatter(vals, np.full(len(vals), i), s=9, color=col, alpha=0.55, lw=0, zorder=2)
            ax.scatter([vals.mean()], [i], s=34, color=col, marker="|", lw=2.0, zorder=3)
            data["runs"].setdefault(k, {})[q] = vals.tolist()
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(keys)))
    axes[0].set_yticklabels([_mt(_name(k)) + ("" if len(c["runs"][k]) >= 3 else (" †" if len(c["runs"][k]) == 1 else " §"))
                             for k in keys], fontsize=7)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=6.5)
    fig.supxlabel("fiducial closure sample; dots = seeds, bar = seed mean; † one seed, § two seeds", fontsize=7,
                  color=INK2)
    save(fig, "F2_closure_couplings" if only_couplings else "F2_closure", data, CMD)
    p.close(fig)


def fig3_w1_steps() -> None:
    from .solver import STEPS, sweeps, w1_floor

    try:
        floor = w1_floor()
    except FileNotFoundError:
        print("[figures] 3 skipped: no noise floors")
        return
    timing = None
    tp = OUT.parent / "timing" / "timing.json"
    if tp.exists():
        t = load_json(tp)
        timing = {r["n_steps"]: r["us_per_sample"] for r in t["fm"]["rows"]
                  if r["device"] == "cuda" and r["batch"] == 4096}
    conv = {}
    cp = OUT / "solver" / "convergence.json"
    if cp.exists():
        conv = {lab: c.get("primary") for lab, c in load_json(cp)["couplings"].items()}
    short = {"independent": "independent", "minibatch OT": "minibatch OT", "pT-binned OT": r"$p_T^{\rm parton}$-binned OT",
             "flavour-binned OT": "flavor-binned OT", "flavour × pT-binned OT": r"flavor × $p_T^{\rm parton}$ OT",
             "conditional OT β=5": "cond. OT β = 5"}
    labs = [lab for lab in COUPLINGS if len(sweeps(lab)) >= 3]
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained")
    data = {"w1_noise_floor": floor, "converged_steps": conv, "timing_us_per_sample_gpu_b4096": timing, "couplings": {},
            "plotted": "3-seed couplings (seed means ± seed SD); single-seed conditional OT (β = 0.6, 20, 65) in couplings only"}
    xs0 = np.arange(len(STEPS), dtype=float)
    for ax, tgt in zip(axes, ("log_pT_resp", "log_mass_frac")):
        fl = floor[tgt] * 1e3
        ax.axhspan(0, fl, fc=FLOOR_FILL, ec="none", lw=0, zorder=0, label="truth vs truth floor")
        ax.axhline(fl, color=FLOOR_EDGE, lw=0.7, zorder=0)
        for k, lab in enumerate(labs):
            sw = sweeps(lab)
            ys = np.array([[sw[s][n][f"w1_{tgt}"] for n in STEPS] for s in sorted(sw)]) * 1e3
            data["couplings"].setdefault(lab, {})[tgt] = ys.tolist()
            c = _color(lab)
            xs = xs0 + (k - (len(labs) - 1) / 2) * 0.11
            ax.plot(xs, ys.mean(axis=0), "-", color=c, lw=0.9, alpha=0.55, zorder=2)
            pts(ax, xs, ys.mean(axis=0), ys.std(axis=0, ddof=1), color=c, marker=_marker(lab), ms=3.8, lw=0.9,
                label=f"{short.get(lab, lab)}: {conv[lab]}" if conv.get(lab) else short.get(lab, lab))
        ax.set_xticks(xs0)
        ax.set_xticklabels([f"{n}\n{timing[n]:.1f}" if timing and n in timing else str(n) for n in STEPS], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlim(-0.5, len(STEPS) - 0.5)
        ax.set_xlabel("midpoint steps (GPU time per jet [µs])", loc="center")
        ax.set_ylabel(f"{W1}, {'$p_T$ response' if tgt == 'log_pT_resp' else 'mass'} [{EM3}]", loc="center")
        ax.set_ylim(bottom=0)
    legend_top(fig, axes[0], fontsize=7, handlelength=1.3, columnspacing=1.0, handletextpad=0.4)
    save(fig, "F3_w1_vs_steps", data, CMD)
    p.close(fig)


MAIN_ROWS = ["crps_ratio.log_pT_resp", "crps_ratio.delta_eta", "crps_ratio.delta_phi", "crps_ratio.log_mass_frac",
             "log_likelihood", "w1.log_pT_resp", "w1.log_mass_frac", "kl.log_mass_frac", "fpd.target", "fpd.joint",
             "auc.marginal", "auc.conditional", "hdr.max_deviation", "hdr.rank_ks", "pit_ks.log_pT_resp",
             "pit_ks.log_mass_frac", "coverage_err.90.log_pT_resp", "coverage_err.90.log_mass_frac", "collapse.m",
             "closure.logpt_resp_g_minus_uds", "closure.mass_frac_ratio_g_uds"]


def fig4_d2_heatmap(main: bool = False) -> None:
    path = OUT / "d2" / "sensitivity.json"
    if not path.exists():
        print("[figures] 4 skipped: no sensitivity.json")
        return
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    d = load_json(path)
    rows, cols = d["rows"], d["columns"]
    if main:
        rows = [r for rid in MAIN_ROWS for r in rows if r["id"] == rid]
    T = np.full((len(rows), len(cols)), np.nan)
    resolved = np.zeros_like(T, dtype=bool)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            cell = d["cells"][r["id"]][c["id"]]
            if cell.get("applicable") and cell.get("t") is not None:
                T[i, j] = cell["t"]
                tcrit = T_CRIT.get(len(cell["seeds"]) - 1)
                resolved[i, j] = tcrit is not None and abs(cell["t"]) > tcrit
    cap = 20.0
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING, N=256)
    cmap.set_bad("white")
    bounds = [-cap, -10, -4.3027, -2, 2, 4.3027, 10, cap]
    norm = BoundaryNorm(bounds, cmap.N, extend="both")
    p = plt()
    fig, ax = p.subplots(figsize=(0.42 * len(cols) + 3.2, 0.2 * len(rows) + 1.6))
    im = ax.imshow(np.clip(T, -cap, cap), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isnan(T[i, j]):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", lw=0, color="#c8c8c8"))
            elif resolved[i, j]:
                ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, lw=1.0, ec=INK))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([_mt(f"{c['variant']} vs {c['reference']}") for c in cols], rotation=60, ha="right", fontsize=6.3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=6.3)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[-20, -10, -4.3, 0, 4.3, 10, 20])
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("signed paired t (+ = variant worse), capped at ±20", fontsize=7)
    ax.set_title("Outlined: |t| > 4.30 (3 seeds; 12.71 for 2). Hatched: not applicable.", fontsize=7.5, color=INK2,
                 pad=16)
    groups = [("CFM backbones vs MLP", lambda c: c["id"].startswith("cfm.")),
              ("couplings vs independent", lambda c: c["id"].startswith("coupling.")),
              ("MDN", lambda c: c["id"].startswith("mdn.")), ("references", lambda c: c["id"].startswith("reference."))]
    j0 = 0
    for gname, pred in groups:
        n = sum(1 for c in cols if pred(c))
        if not n:
            continue
        if j0:
            ax.axvline(j0 - 0.5, color=INK, lw=1.2)
        ax.text(j0 - 0.5 + n / 2, -0.9, gname, ha="center", va="bottom", fontsize=6.5, color=INK)
        j0 += n
    save(fig, "F4_sensitivity_main" if main else "F4_d2_sensitivity", dict(rows=[r["id"] for r in rows], columns=[c["id"] for c in cols],
                                        t=np.where(np.isnan(T), None, T).tolist(), resolved=resolved.tolist(), cap=cap),
         CMD)
    p.close(fig)


def figA4_beta_scan() -> None:
    cal_p = OUT.parent / "cot_beta_calibration.json"
    if not cal_p.exists():
        print("[figures] A4 skipped: no cot_beta_calibration.json")
        return
    nums = {e["id"]: e for e in load_json(NUMBERS)["numbers"]}
    rows = load_json(cal_p)["rows"]
    trained = (0.6, 5.0, 20.0, 65.0)
    p = plt()
    fig, axes = p.subplots(1, 3, figsize=(7.4, 2.6), layout="constrained")
    pos = [r for r in rows if r["beta"] > 0]
    zero = next((r for r in rows if r["beta"] == 0), None)
    for ax, key, lab in ((axes[0], "repaired_frac", "re-paired rows [%]"),
                         (axes[1], "cost_over_identity", "transport cost [% of independent]")):
        x = [r["beta"] for r in pos]
        ax.plot(x, [r[key] * 100 for r in pos], "-", color=INK2, lw=1.3, marker="o", ms=3, zorder=2)
        tr = [r for r in pos if any(abs(r["beta"] - b) < 1e-9 for b in trained)]
        ax.plot([r["beta"] for r in tr], [r[key] * 100 for r in tr], "o", ms=7, color=_color("conditional OT β=5"),
                mec="white", mew=0.8, zorder=3, label="trained β")
        if zero is not None:
            ax.axhline(zero[key] * 100, color=_color("minibatch OT"), lw=1.0, ls="--", label="β = 0 (minibatch OT)")
        ax.set_xscale("log")
        ax.set_xlabel("β")
        ax.set_ylabel(lab)
        ax.set_ylim(0, 105)
    axes[0].legend(loc="lower left", fontsize=6.5)
    tol = nums.get("COT.tolerance", {}).get("value")
    for t, mk, name in (("log_pT_resp", "o", r"$p_T$"), ("log_mass_frac", "s", "mass")):
        pts = sorted((float(k.split("β=")[1]), e["value"]) for k, e in nums.items() if k.startswith(f"COT.val_delta.{t}.β="))
        axes[2].plot([b for b, _ in pts], [v * 1e3 for _, v in pts], "-", marker=mk, ms=5, color=INK if t == "log_mass_frac" else INK2,
                     lw=1.2, label=name)
    if tol is not None:
        axes[2].axhline(tol * 1e3, color=INK2, lw=0.8, ls=":", label=f"tolerance {tol:g}")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    axes[2].set_xscale("log")
    axes[2].set_yscale("symlog", linthresh=1.0)
    axes[2].yaxis.set_major_locator(FixedLocator([0, 1, 2, 5, 10, 20, 50, 100]))
    axes[2].yaxis.set_major_formatter(ScalarFormatter())
    axes[2].yaxis.set_minor_formatter(NullFormatter())
    axes[2].set_ylim(-0.5, 120)
    axes[2].set_xlabel("β (trained values)")
    axes[2].set_ylabel("seed-1 val. CRPS/floor excess [×10³]")
    axes[2].legend(loc="upper right", fontsize=6.5)
    save(fig, "A4_beta_scan", dict(calibration=rows, trained=trained,
                                  selection={k: e["value"] for k, e in nums.items() if k.startswith("COT.")}), CMD)
    p.close(fig)


def item_figures(numbers: Numbers) -> None:
    from .common import catalogue

    catalogue()  # registers the conditional-OT display names (compare_variants.coupling_label) before any label is drawn
    fig1_skill_retained()
    fig1_skill_retained("delta_eta", "delta_phi", "A5_skill_retained_eta_phi")
    fig2_closure()
    fig2_closure(only_couplings=True)
    fig3_w1_steps()
    fig4_d2_heatmap()
    fig4_d2_heatmap(main=True)
    figA4_beta_scan()
