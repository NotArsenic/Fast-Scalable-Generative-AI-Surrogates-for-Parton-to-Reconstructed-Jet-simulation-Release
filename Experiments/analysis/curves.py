"""
Training curves: per run and epoch, train loss, validation loss, validation
CRPS/floor (the training probe: first 20,000 validation jets, m = 20; CFM at 20
midpoint steps; floor = exact Gini of those validation targets) and the learning
rate at the end of the epoch. Derived per run: final / peak learning rate, best
validation epoch, slope (± SE) of the validation metrics over the last 10 epochs,
and for the MDN the validation − training NLL gap at the final epoch.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .common import OUT, SEEDS, Numbers, arrays, catalogue, load_json, losses, paired, rel, src, write_json
from .tables import TMD, display, handle_runs, write_table

TARGETS = ("log_pT_resp", "delta_eta", "delta_phi", "log_mass_frac")
LAST = 10


def _slope(y) -> tuple:
    """OLS slope per epoch of the last LAST values and its SE."""
    y = np.asarray(y[-LAST:], dtype=float)
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    b = float((x * (y - y.mean())).sum() / (x ** 2).sum())
    resid = y - y.mean() - b * x
    se = float(math.sqrt((resid ** 2).sum() / (len(y) - 2) / (x ** 2).sum()))
    return b, se


@lru_cache(maxsize=None)
def val_floor(seed: int, n: int) -> dict:
    from common.metrics import crps_unconditional_floor

    fl = crps_unconditional_floor(arrays(seed)["y"]["val"][:n])
    return {t: fl[f"crps_floor_{t}"] for t in TARGETS}


def run_curves(run_dir, seed: int) -> dict:
    L = losses(run_dir)
    n_ep = len(L["train_losses"])
    lr = np.asarray(L["lr_history"], dtype=float)
    spe = len(lr) // n_ep
    floor = val_floor(seed, L["val_crps_config"]["n_events"])
    vc = {t: [row[f"crps_{t}"] / floor[t] for row in L["val_crps_history"]] for t in TARGETS}
    return dict(epochs=n_ep, steps_per_epoch=spe, train=L["train_losses"], val=L["val_losses"],
                val_crps_ratio=vc, lr_epoch_end=lr[spe - 1::spe].tolist(), lr_peak=float(lr.max()),
                lr_final=float(lr[-1]), best_epoch=int(np.argmin(L["val_losses"])) + 1)


def item_curves(numbers: Numbers) -> None:
    numbers.clear_item("curves")
    per = {}
    for v in catalogue():
        for s, d in v["runs"].items():
            if d in per:
                continue
            c = run_curves(d, s)
            c.update(label=display((v["study"], v["label"])), study=v["study"], family=v["family"], seed=s,
                     run_dir=rel(d))
            c["slope_val_loss"] = _slope(c["val"])
            c["slope_val_crps_ratio"] = {t: _slope(c["val_crps_ratio"][t]) for t in TARGETS}
            if v["family"] == "mdn":
                c["gap_val_minus_train_final"] = c["val"][-1] - c["train"][-1]
                c["val_rise_best_to_final"] = c["val"][-1] - min(c["val"])
            per[d] = c
    write_json(OUT / "curves" / "curves.json", dict(
        note=("per epoch: train/val loss (CFM: flow-matching MSE; MDN: NLL, train at the annealed pi temperature, "
              "without the calibration penalty), validation CRPS/floor from the training probe, learning rate at "
              "the epoch's last step"), runs=list(per.values())), allow_nan=True)

    # (a) learning rate at the end
    ratio = [c["lr_final"] / c["lr_peak"] for c in per.values()]
    numbers.add("CURVE.lr_final_over_peak.max", max(ratio), item="curves", unit="fraction",
                sources=[src(OUT / "curves" / "curves.json", "runs[].lr_final / lr_peak")],
                note=f"largest over all {len(ratio)} runs; the schedule is cosine to 0 at the last step")
    # (b) slopes over the last 10 epochs
    rows = []
    groups = [("backbone_cfm", "MLP"), ("backbone_cfm", "SwiGLU + LN"), ("backbone_cfm", "AdaLN-Zero"),
              ("backbone_cfm", "AdaLN-Zero + SwiGLU"), ("backbone_cfm", "AdaLN-Zero + SwiGLU + bypass"),
              ("backbone_cfm", "squeeze-expand"), ("backbone_mdn", "MLP"), ("backbone_mdn", "SwiGLU"),
              ("backbone_mdn", "squeeze-expand")]
    for h in groups:
        cs = [per[d] for d in handle_runs(h).values()]
        cells = [display(h)]
        for t in ("log_pT_resp", "log_mass_frac"):
            sl = [c["slope_val_crps_ratio"][t][0] for c in cs]
            st = paired(sl)
            numbers.add(f"CURVE.slope_last10.val_crps_ratio.{t}.{display(h).replace(' ', '_')}", st["value"],
                        item="curves", sd=st["sd"], t=st["t"], p=st["p"], ci95_halfwidth=st["ci95_halfwidth"],
                        n_seeds=len(sl), per_seed={c["seed"]: c["slope_val_crps_ratio"][t][0] for c in cs},
                        per_seed_se={str(c["seed"]): c["slope_val_crps_ratio"][t][1] for c in cs},
                        unit="CRPS/floor per epoch", sources=[src(OUT / "curves" / "curves.json",
                                                                  f"runs[].slope_val_crps_ratio.{t}")],
                        note="OLS slope over epochs 91-100 of the validation probe; t over seeds")
            cells.append(f"{st['value'] * 1e5:+.2f} ± {st['sd'] * 1e5:.2f}" + (f" (t {st['t']:+.1f})" if st["t"] else ""))
        be = [c["best_epoch"] for c in cs]
        cells.append(", ".join(map(str, be)))
        if h[0] == "backbone_mdn":
            gap = [c["gap_val_minus_train_final"] for c in cs]
            rise = [c["val_rise_best_to_final"] for c in cs]
            numbers.add(f"CURVE.mdn_gap_val_minus_train_final.{h[1].replace(' ', '_')}", float(np.mean(gap)),
                        sd=float(np.std(gap, ddof=1)), n_seeds=3, per_seed={c["seed"]: c["gap_val_minus_train_final"] for c in cs},
                        item="curves", unit="nats per jet", sources=[src(OUT / "curves" / "curves.json", "runs[].gap_val_minus_train_final")])
            numbers.add(f"CURVE.mdn_val_rise_best_to_final.{h[1].replace(' ', '_')}", float(np.mean(rise)),
                        sd=float(np.std(rise, ddof=1)), n_seeds=3, per_seed={c["seed"]: c["val_rise_best_to_final"] for c in cs},
                        item="curves", unit="nats per jet", sources=[src(OUT / "curves" / "curves.json", "runs[].val_rise_best_to_final")])
            cells.append(f"{np.mean(gap):+.4f} / {np.mean(rise):+.4f}")
        else:
            cells.append("—")
        rows.append(cells)
    write_table("CURVE_summary", "Training curves: end-of-training slopes and best epochs",
                ["model", "slope val CRPS/floor pT ×10⁵/epoch", "slope val CRPS/floor m ×10⁵/epoch",
                 "best-val epochs (s1, s2, s3)", "MDN: val − train NLL at 100 / val rise best→100"],
                ["Model", "slope pT", "slope m", "best epochs", "MDN gap / rise"], rows, rows,
                ["Slope: OLS slope of the validation-probe CRPS/floor over epochs 91–100 (mean ± SD over seeds, t over "
                 "seeds); the learning rate is near zero there (CURVE.lr_final_over_peak.max).",
                 "Best-val epoch: minimum of the validation loss (the checkpoint every metric uses).",
                 "MDN: validation − training NLL at epoch 100 (nats/jet; training NLL at π temperature 1 after "
                 "epoch 50) and the rise of the validation NLL from its minimum to epoch 100."])
    _figures(per)


def _figures(per: dict) -> None:
    import compare_variants as cv

    from .figstyle import plt, save

    p = plt()
    # A1a: MDN MLP vs MDN SwiGLU, train and val NLL
    fig, axes = p.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    data = {}
    for ax, key, title in ((axes[0], "train", "training NLL"), (axes[1], "val", "validation NLL")):
        for lab, color, ls in (("MLP", cv.COLORS["MLP"], "-"), ("SwiGLU", cv.COLORS["SwiGLU"], "-")):
            for i, (s, d) in enumerate(sorted(handle_runs(("backbone_mdn", lab)).items())):
                c = per[d]
                ep = np.arange(1, c["epochs"] + 1)
                ax.plot(ep, c[key], color=color, lw=1.2, alpha=0.9, label=f"MDN {lab}" if i == 0 else None)
                if key == "val":
                    ax.plot(c["best_epoch"], c["val"][c["best_epoch"] - 1], "o", ms=4, color=color,
                            mec="white", mew=1.0)
                data.setdefault(f"MDN {lab}", {})[f"seed{s}_{key}"] = c[key]
        ax.set_title(title)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("NLL [nats / jet]")
    for ax, key in ((axes[0], "train"), (axes[1], "val")):  # each panel its own range (epochs 6-100)
        vals = [v for c in per.values() if c["family"] == "mdn" and c["label"] in ("MDN MLP", "MDN SwiGLU")
                for v in c[key][5:]]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo))
    axes[1].legend(loc="upper right")
    fig.supxlabel("Three seeds per model; dots: best validation epoch (the evaluated checkpoint). "
                  "Training NLL before epoch 50 is at the annealed π temperature.", fontsize=7, color="#52514e")
    save(fig, "A1a_training_mdn", data, "python Experiments/run_analysis.py --item curves")
    p.close(fig)
    # A1b: every CFM backbone's validation CRPS/floor as the same-seed difference to the MLP
    fig, axes = p.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    data = {}
    mlp = {s: per[d] for s, d in handle_runs(("backbone_cfm", "MLP")).items()}
    for ax, t in ((axes[0], "log_pT_resp"), (axes[1], "log_mass_frac")):
        ax.axhline(0, color="#52514e", lw=0.8, zorder=1)
        for lab in ("SwiGLU + LN", "AdaLN-Zero", "AdaLN-Zero + SwiGLU", "AdaLN-Zero + SwiGLU + bypass", "squeeze-expand"):
            runs = handle_runs(("backbone_cfm", lab))
            diffs = np.array([np.asarray(per[d]["val_crps_ratio"][t]) - np.asarray(mlp[s]["val_crps_ratio"][t])
                              for s, d in sorted(runs.items())]) * 1e3
            ep = np.arange(1, diffs.shape[1] + 1)
            m, sd = diffs.mean(axis=0), diffs.std(axis=0, ddof=1)
            ax.fill_between(ep[9:], (m - sd)[9:], (m + sd)[9:], color=cv.COLORS[lab], alpha=0.15, lw=0)
            ax.plot(ep[9:], m[9:], color=cv.COLORS[lab], lw=1.3, label=f"CFM {cv.DISPLAY.get(lab, (lab,))[0]}")
            data.setdefault(lab, {})[t] = diffs.tolist()
        ax.set_title(f"validation CRPS/floor {TMD[t]}: backbone − MLP [×10³]")
        ax.set_xlabel("epoch")
    axes[0].legend(loc="upper right", fontsize=6.5)
    fig.supxlabel("Same-seed difference to the CFM MLP, mean ± seed SD (3 seeds), epochs 10–100. Training probe: first "
                  "20,000 validation jets, m = 20, 20 midpoint steps, fixed noise.", fontsize=7, color="#52514e")
    save(fig, "A1b_training_cfm", data, "python Experiments/run_analysis.py --item curves")
    p.close(fig)
