"""
Figure conventions of the analysis: PNG (200 dpi) + PDF, one data file per
figure (figures/data/<name>.json) with the command that made it.

Look: the house style of collider-experiment plots. Helvetica-type font (Liberation Sans, Arial metrics), a
closed frame with inward ticks on all four sides and minor ticks, no grid, the axis titles at the
end of the axes, one flat legend row above the panels, markers with bars (no caps) for a
statistic with a spread, and flat-topped bands drawn on the bin edges.

Colour: Paul Tol's print- and colour-blind-safe schemes (personal.sron.nl/~pault), neutral greys. Each group below
was checked pairwise in OKLab under normal vision and simulated protan, deutan and tritan vision (distance >= 15
normal, >= 8 CVD). CFM blue and MDN orange (Tol vibrant) are used for nothing else in a figure that shows the
models; flavours, couplings and targets take hues from Tol muted/bright. Truth is black; a truth-vs-truth floor is
the pale sand band; sequential maps are YlOrBr and diverging maps are Tol BuRd with a grey midpoint.
"""

from __future__ import annotations

import numpy as np

from .common import OUT, code_commit, write_json

FIG = OUT / "figures"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#555555", "#e4e4e4", "#ffffff"
GREY_MID, GREY_LIGHT = "#888888", "#d9d9d9"  # a second reference series; a pale bar or fill
SEQUENTIAL = "YlOrBr"  # Tol / ColorBrewer YlOrBr: magnitude maps (heatmaps of a deviation or a test statistic)
DIVERGING = ["#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b"]  # Tol BuRd
FLOOR_FILL, FLOOR_EDGE = "#f5edc8", "#ddaa33"  # truth-vs-truth floor band (pale sand, Tol yellow edge)
SPREAD_FILL, SPREAD_EDGE = "#dddddd", "#aaaaaa"  # the truth histogram fill; a distribution's own width (e.g. the truth 16-84% range)
RANGE_FILL = "#e6e6e6"  # the training range behind an extrapolation
RED = "#cc3311"  # Tol vibrant red: a failing variant (SwiGLU without LN) or a reference mark on a grey map
FONT = ["Liberation Sans", "Arial", "TeX Gyre Heros", "DejaVu Sans"]  # Arial-metric sans, embedded as TrueType (no CFF subsetting)
# series identity: the two surrogates are Tol vibrant blue/orange; parton flavours get hues of their own (Tol muted) so
# that "orange" never means both the MDN and the gluon (all pairs of the six pass; CFM vs uds is 7.5 for tritan only)
CFM_C, MDN_C = "#0077bb", "#ee7733"
FLAVOUR = {"uds": "#117733", "c": "#ddcc77", "b": "#882255", "g": "#332288"}
FLAVOUR_LS = {"uds": "-", "c": (0, (5, 1.5)), "b": (0, (1.2, 1.2)), "g": "-"}
# the couplings have hues of their own, apart from the flavors; independent pairing is the CFM MLP. The six
# main ones pass all pairs; conditional OT is a rose ramp in beta (only beta = 5 is drawn next to the others)
CPL_C = {"independent": CFM_C, "minibatch_OT": "#222222", "pT-binned_OT": "#aa3377", "flavour-binned_OT": "#999933",
         "flavour_×_pT-binned_OT": "#332288", "conditional_OT_β=5": "#ee99aa",
         "conditional_OT_β=0.6": "#f7cfd6", "conditional_OT_β=20": "#c25a6e", "conditional_OT_β=65": "#7e2a40"}
# the four targets (pT response, Δη, Δφ, mass): Tol muted indigo, teal, purple and Tol yellow (all pairs pass)
TARGET_C = {"log_pT_resp": "#332288", "delta_eta": "#44aa99", "delta_phi": "#aa4499", "log_mass_frac": "#ddaa33"}
MARK = {"CFM MLP": "o", "MDN MLP": "D"}
FLAVOUR_MK = {"uds": "s", "c": "^", "b": "v", "g": "o"}
# mathtext sets digits in italics; these keep them upright
W1 = r"$W_{\mathrm{1}}$"
E3 = r"$\times\mathrm{10^{3}}$"
EM3 = r"$\times\mathrm{10^{-3}}$"
EM4 = r"$\times\mathrm{10^{-4}}$"


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as p

    p.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        # type
        "font.family": "sans-serif", "font.sans-serif": FONT, "pdf.fonttype": 42, "font.size": 8.5,
        "mathtext.fontset": "custom", "mathtext.rm": FONT[0], "mathtext.it": f"{FONT[0]}:italic",
        "mathtext.bf": f"{FONT[0]}:bold", "mathtext.sf": FONT[0], "mathtext.tt": FONT[0],
        "mathtext.cal": FONT[0], "mathtext.default": "it", "mathtext.fallback": "stixsans",
        "axes.labelsize": 9.5, "axes.titlesize": 9, "axes.titlepad": 5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8,
        # frame and ticks: closed box, inward ticks on all sides, minor ticks, no grid
        "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.9, "axes.grid": False,
        "axes.spines.top": True, "axes.spines.right": True, "axes.axisbelow": False,
        "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.size": 4.5, "ytick.major.size": 4.5, "xtick.minor.size": 2.4, "ytick.minor.size": 2.4,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5,
        "xaxis.labellocation": "right", "yaxis.labellocation": "top",
        # marks
        "lines.linewidth": 1.5, "lines.solid_capstyle": "butt", "lines.markersize": 4.5, "lines.markeredgewidth": 0,
        "errorbar.capsize": 0, "patch.linewidth": 0.8,
        # legend: no frame
        "legend.frameon": False, "legend.handlelength": 1.9, "legend.handletextpad": 0.5, "legend.columnspacing": 1.6,
        "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
        "hatch.linewidth": 0.6,
    })
    return p


# --------------------------------------------------------------------------- helpers
def text_on(rgba) -> str:
    """Black (INK) or white text, whichever contrasts more with a cell of colour ``rgba`` (WCAG relative luminance)."""
    c = np.asarray(rgba[:3], float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return "white" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.179 else INK


def band(ax, edges, lo, hi, *, fc=FLOOR_FILL, ec=FLOOR_EDGE, label=None, zorder=0.5, lw=0.7):
    """A band flat over each bin (a staircase on the bin edges), with a thin outline on both sides."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax.stairs(hi, edges, baseline=lo, fill=True, fc=fc, ec="none", lw=0, zorder=zorder, label=label)
    if ec is not None:
        for v in (lo, hi):
            ax.stairs(v, edges, color=ec, lw=lw, zorder=zorder)


def floor_band(ax, edges, half, *, label=None, center=0.0, **kw):
    """The truth-vs-truth floor: centre +- half-width per bin."""
    half = np.asarray(half, float)
    band(ax, edges, center - half, center + half, label=label, **kw)


def pts(ax, x, y, yerr=None, *, color, marker="o", ms=4.5, label=None, lw=1.1, hollow=False, zorder=3, **kw):
    """Markers with vertical bars (no caps)."""
    mk = dict(mfc="white", mec=color, mew=1.0) if hollow else dict(mfc=color, mec=color, mew=0)
    return ax.errorbar(x, y, yerr=yerr, fmt=marker, ls="none", color=color, ms=ms, elinewidth=lw, capsize=0, label=label,
                       zorder=zorder, **mk, **kw)


def dodge(x, k, n, step=0.035, log=True):
    """Shift series k of n sideways so their bars do not sit on each other (a fraction `step` of the position)."""
    s = (k - (n - 1) / 2) * step
    x = np.asarray(x, float)
    return x * (1 + s) if log else x + s


def legend_top(fig, axes=None, *, ncol=None, rows=None, extra=(), **kw):
    """One legend for the whole figure in a flat row above the panels (needs layout='constrained'). Entries are
    collected from every axes (first one wins per label); ``extra`` appends (handle, label) pairs. In a figure narrower
    than 4 in the type and spacing are tightened; ``rows`` defaults to the fewest rows that fit the width."""
    axes = fig.axes if axes is None else (axes if hasattr(axes, "__iter__") else [axes])
    seen: dict = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l and not l.startswith("_") and l not in seen:
                seen[l] = h
    for h, l in extra:
        seen.setdefault(l, h)
    n = len(seen)
    if fig.get_figwidth() < 4.0:
        for k, v in dict(fontsize=7, handlelength=1.3, columnspacing=0.9, handletextpad=0.35).items():
            kw.setdefault(k, v)
    fs = kw.get("fontsize", 8)
    per_entry = (kw.get("handlelength", 1.9) + kw.get("handletextpad", 0.5) + kw.get("columnspacing", 1.6)) * fs / 72
    need = n * per_entry + sum(len(l) for l in seen) * 0.52 * fs / 72  # inches
    if rows is None:
        rows = max(1, int(np.ceil(need / max(fig.get_figwidth() * 0.96, 1.0))))
    ncol = ncol or int(np.ceil(n / rows))
    kw.setdefault("borderaxespad", 0.0)
    return fig.legend(list(seen.values()), list(seen.keys()), loc="outside upper center", ncol=ncol, **kw)


def kin_grid(fig):
    """Five (main, ratio) panel pairs for the five jet variables: three on the top row and two, wider, below (needs a figure of about 7 x 5 in)."""
    import numpy as _np
    gs = fig.add_gridspec(5, 6, height_ratios=[2.0, 1.0, 0.65, 2.0, 1.0])
    axes = _np.empty((2, 5), object)
    for j, (r, c0, c1) in enumerate([(0, 0, 2), (0, 2, 4), (0, 4, 6), (3, 0, 3), (3, 3, 6)]):
        axes[0, j] = fig.add_subplot(gs[r, c0:c1])
        axes[1, j] = fig.add_subplot(gs[r + 1, c0:c1], sharex=axes[0, j])
        axes[0, j].tick_params(labelbottom=False)
    return axes


def gev_axis(ax, which="x", ticks=(50, 100, 200, 500, 1000)):
    """A log p_T axis labelled with plain numbers (50 100 200 500 1000) and minor ticks in between."""
    import matplotlib.ticker as mt_

    a = ax.xaxis if which == "x" else ax.yaxis
    getattr(ax, f"set_{which}scale")("log")
    a.set_major_locator(mt_.FixedLocator(ticks))
    a.set_major_formatter(mt_.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(mt_.LogLocator(base=10, subs=np.arange(1, 10), numticks=30))
    a.set_minor_formatter(mt_.NullFormatter())


def no_minor(ax, which="both"):
    ax.tick_params(which="minor", **({"x": dict(bottom=False, top=False), "y": dict(left=False, right=False),
                                      "both": dict(bottom=False, top=False, left=False, right=False)}[which]))


def ratio_gap(fig, h_pad=0.0, hspace=0.0):
    """Let a ratio panel touch the panel above it."""
    fig.get_layout_engine().set(h_pad=h_pad, hspace=hspace)


def hoist_legends(fig) -> None:
    """Every figure gets its legend as one flat row above the panels: legends drawn inside an axes are removed and their
    entries (same handles, same labels) are collected into a figure legend, in as many rows as the width needs."""
    if fig.legends:  # already placed on purpose
        return
    seen: dict = {}
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None:
            continue
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l and not l.startswith("_") and l not in seen:
                seen[l] = h
        lg.remove()
    if not seen:
        return
    fs = 7.5
    n = len(seen)
    need = sum(len(l) for l in seen) * 0.056 * fs / 8 + 0.38 * n  # inches, rough
    rows = int(np.ceil(need / max(fig.get_figwidth() * 0.97, 1.0)))
    fig.legend(list(seen.values()), list(seen.keys()), loc="outside upper center", ncol=int(np.ceil(n / rows)), fontsize=fs,
               borderaxespad=0.0)


def save(fig, name: str, data: dict, command: str) -> list:
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "data").mkdir(parents=True, exist_ok=True)
    out = []
    hoist_legends(fig)
    for ext in ("png", "pdf"):
        path = FIG / f"{name}.{ext}"
        fig.savefig(path, dpi=200 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04,
                    metadata={"Creator": None} if ext == "pdf" else None)
        out.append(path)
    write_json(FIG / "data" / f"{name}.json", dict(figure=name, command=command, code_commit=code_commit(), data=data),
               allow_nan=True)
    return out
