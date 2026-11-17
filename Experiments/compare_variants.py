"""
Comparison tables and figures for every surrogate variant.

Every coupling and backbone variant is compared with its batch-16384 baseline,
mean +- SD over seeds, from each run's metrics.json, losses.json and the run
registry. Seeds share the data split (prepare_datasets(seed)), so a variant's
seed-s run is also compared with the baseline's seed-s run ("paired delta").

    python Experiments/compare_variants.py [--out Results/variants] [--no_figures]

Studies (configs under Experiments/configs/):
    coupling      CFM, MLP backbone:   coupling/* and coupling_cot/* (the
                                       conditional-OT beta sweep) vs baseline/fm_*
    backbone_cfm  CFM, independent:    backbone/fm_*     vs baseline/fm_*
    backbone_mdn  MDN:                 backbone/mdn_*    vs baseline/mdn_*
    backbone_ot   CFM, best OT:        backbone_ot/*     vs the matching coupling config
                  (only when backbone_ot/ has configs)

Each table compares variants of one model family only: HDR coverage uses a
different event and sample count for MDN and CFM, and the CFM log-likelihood
is an ODE estimate on a subset while the MDN one is exact.

A run "did not train" when its validation loss is flat over all epochs (range
below 0.1% of its mean). Such variants are marked with a double dagger in the
tables and left out of the figures, with the reason printed on the figure. A
dagger marks a variant with fewer seeds than the other rows (the conditional-OT
betas that only ran seed 1).

The coupling tables take the re-paired fraction and the transport cost relative
to independent pairing from Results/coupling_stats.json
(Experiments/coupling_stats.py, measured post hoc for every coupling). Each
table's notes (markdown) and "% Caption notes" (LaTeX) say what its columns
mean and what is left out: the pT -> m_jet collapse ratio and KPD.

Outputs (under --out):
    summary.json               per variant: settings, per-seed values, mean/SD,
                               paired delta vs baseline, for every scalar metric
    tables/<study>.md          all tables of a study, with notes
    tables/<study>_<t>.tex     booktabs tabulars (t = fidelity, hep, marginals,
                               cost, delta), for \\input
    figures/<study>_{crps_ratio,delta,hep,val_crps}.{pdf,png}
    figures/overview.{pdf,png}     every run of every study in one figure
    figures/all_figures.pdf        the overview and every study figure, one per page
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Experiments"))

from common import paths as _paths  # noqa: E402
from common.features import TARGET_NAMES  # noqa: E402
from common.provenance import write_json  # noqa: E402
from run_experiment import (  # noqa: E402
    identity_hash,
    load_registry,
    resolve_config,
    run_dir_for,
)

CONFIGS = _paths.CONFIGS
COUPLING_STATS = _paths.RESULTS / "coupling_stats.json"  # Experiments/coupling_stats.py
FLAT_VAL_LOSS_RTOL = 1e-3  # val-loss range / |mean| below this: the run did not train
BASELINES = {
    "fm": CONFIGS / "baseline" / "fm_parton2reco_b16384.json",
    "mdn": CONFIGS / "baseline" / "mdn_parton2reco_b16384.json",
}

# ---------------------------------------------------------------------------
# Variant labels, display names, fixed order and colours
# ---------------------------------------------------------------------------

COUPLING_LABELS = {
    "independent": "independent",
    "minibatch_ot": "minibatch OT",
    "ptbinned_ot": "pT-binned OT",
    "flavourbinned_ot": "flavour-binned OT",
    "flavourptbinned_ot": "flavour × pT-binned OT",
}

# label -> (markdown, LaTeX, matplotlib)
DISPLAY = {
    "independent": ("independent", "independent", "independent"),
    "minibatch OT": ("minibatch OT", "minibatch OT", "minibatch OT"),
    # Binned on the parton pT (conditioner column log_pt), not the event's pt_hat.
    "pT-binned OT": (
        "p_T^parton-binned OT",
        r"$p_T^{\mathrm{parton}}$-binned OT",
        r"$p_T^{\mathrm{parton}}$-binned OT",
    ),
    "flavour-binned OT": ("flavour-binned OT", "flavour-binned OT", "flavour-binned OT"),
    "flavour × pT-binned OT": (
        "flavour × p_T^parton-binned OT",
        r"flavour $\times$ $p_T^{\mathrm{parton}}$-binned OT",
        r"flavour $\times$ $p_T^{\mathrm{parton}}$-binned OT",
    ),
    "MLP": ("MLP", "MLP", "MLP"),
    "SwiGLU": ("SwiGLU", "SwiGLU", "SwiGLU"),
    "SwiGLU + LN": ("SwiGLU + LN", "SwiGLU + LN", "SwiGLU + LN"),
    "AdaLN-Zero": ("AdaLN-Zero", "AdaLN-Zero", "AdaLN-Zero"),
    "AdaLN-Zero + SwiGLU": ("AdaLN-Zero + SwiGLU", "AdaLN-Zero + SwiGLU", "AdaLN-Zero + SwiGLU"),
    "AdaLN-Zero + SwiGLU + bypass": (
        "AdaLN-Zero + SwiGLU + bypass",
        "AdaLN-Zero + SwiGLU + bypass",
        "AdaLN-Zero + SwiGLU + bypass",
    ),
    "squeeze-expand": ("squeeze–expand", "squeeze--expand", "squeeze–expand"),
}
ORDER = list(DISPLAY)

# Colour follows the variant in every figure. The baseline is neutral grey; the
# backbones take categorical slots 1-5 of the reference palette in fixed order
# and the OT couplings slots 7-8. Identity is never colour-only: variant names
# sit on the axes and markers / line styles differ.
BASELINE_GREY = "#52514e"
COLORS = {
    "independent": BASELINE_GREY,
    "MLP": BASELINE_GREY,
    "SwiGLU": "#2a78d6",
    "SwiGLU + LN": "#2a78d6",
    "AdaLN-Zero": "#eb6834",
    "AdaLN-Zero + SwiGLU": "#1baf7a",
    "AdaLN-Zero + SwiGLU + bypass": "#eda100",
    "squeeze-expand": "#e87ba4",
    "minibatch OT": "#4a3aa7",
    "pT-binned OT": "#e34948",
    "flavour-binned OT": "#1baf7a",
    "flavour × pT-binned OT": "#eda100",
}
COT_COLOR, COT_MARKER = "#2a78d6", "o"  # every conditional-OT beta (named on the axis)
MARKERS = {
    "independent": "o",
    "MLP": "o",
    "SwiGLU": "s",
    "SwiGLU + LN": "s",
    "AdaLN-Zero": "D",
    "AdaLN-Zero + SwiGLU": "^",
    "AdaLN-Zero + SwiGLU + bypass": "v",
    "squeeze-expand": "P",
    "minibatch OT": "s",
    "pT-binned OT": "D",
    "flavour-binned OT": "^",
    "flavour × pT-binned OT": "v",
}

FAMILY = {"fm": "CFM", "mdn": "MDN"}
TARGET_MD = {"log_pT_resp": "pT", "delta_eta": "Δη", "delta_phi": "Δφ", "log_mass_frac": "m"}
TARGET_TEX = {
    "log_pT_resp": r"$p_T$",
    "delta_eta": r"$\Delta\eta$",
    "delta_phi": r"$\Delta\phi$",
    "log_mass_frac": r"$m$",
}
TARGET_MPL = {
    "log_pT_resp": r"$\log p_T$ response",
    "delta_eta": r"$\Delta\eta$",
    "delta_phi": r"$\Delta\phi$",
    "log_mass_frac": r"$\log m$ fraction",
}


def coupling_label(s: dict) -> str:
    coupling = s.get("coupling", "independent")
    if coupling != "conditional_ot":
        return COUPLING_LABELS[coupling]
    beta = f"{float(s['ot_beta']):g}"
    full = s.get("ot_cond_features", "informative") == "all"
    label = f"conditional OT β={beta}" + (" (26-D)" if full else "")
    if label not in DISPLAY:  # one label per beta, registered on first sight
        tex = rf"conditional OT $\beta={beta}$" + (" (26-D)" if full else "")
        DISPLAY[label] = (label, tex, tex)
        COLORS[label], MARKERS[label] = COT_COLOR, COT_MARKER
    return label


def backbone_label(s: dict) -> str:
    act = s.get("activation", "silu")
    inj = s.get("cond_injection", "concat")
    block = s.get("block", "mlp")
    if block == "squeeze_expand":
        return "squeeze-expand" if act == "silu" else f"squeeze-expand ({act})"
    if inj == "adaln":
        label = "AdaLN-Zero + SwiGLU" if act == "swiglu" else "AdaLN-Zero"
        return label + (" + bypass" if s.get("physics_bypass") else "")
    if act == "swiglu":
        return "SwiGLU + LN" if s.get("hidden_norm", "none") == "layernorm" else "SwiGLU"
    return "MLP"


# ---------------------------------------------------------------------------
# Studies and runs
# ---------------------------------------------------------------------------


def _configs(directory: Path, model: str) -> list:
    if not directory.is_dir():
        return []
    out = []
    for path in sorted(directory.glob("*.json")):
        if json.loads(path.read_text()).get("model") == model:
            out.append(path)
    return out


def _backbone_ot_baseline(ot_configs: list) -> Path:
    """The coupling config whose OT settings the backbone_ot configs share."""
    keys = ("coupling", "ot_solver", "ot_batch_size", "ot_binning", "ot_pt_bin_edges")
    ref = json.loads(ot_configs[0].read_text())
    for path in _configs(CONFIGS / "coupling", "fm"):
        cfg = json.loads(path.read_text())
        if all(cfg.get(k) == ref.get(k) for k in keys):
            return path
    raise SystemExit(
        f"[compare_variants] no coupling config matches the OT settings of {ot_configs[0].name}"
    )


def study_specs() -> list:
    specs = [
        dict(key="coupling", title="CFM coupling (MLP backbone)", model="fm",
             axis=coupling_label, baseline=BASELINES["fm"],
             variants=_configs(CONFIGS / "coupling", "fm") + _configs(CONFIGS / "coupling_cot", "fm")),
        dict(key="backbone_cfm", title="CFM backbone (independent coupling)", model="fm",
             axis=backbone_label, baseline=BASELINES["fm"],
             variants=_configs(CONFIGS / "backbone", "fm")),
        dict(key="backbone_mdn", title="MDN backbone", model="mdn",
             axis=backbone_label, baseline=BASELINES["mdn"],
             variants=_configs(CONFIGS / "backbone", "mdn")),
    ]
    ot = _configs(CONFIGS / "backbone_ot", "fm")
    if ot:
        specs.append(dict(key="backbone_ot", title="CFM backbone (best OT coupling)", model="fm",
                          axis=backbone_label, baseline=_backbone_ot_baseline(ot), variants=ot))
    return [s for s in specs if s["variants"]]


def _registry_wall_times(registry: list) -> dict:
    """(run_dir, config_hash) -> wall time in s of the last successful launch."""
    out = {}
    for r in registry:
        if r.get("status") == "done" and r.get("returncode") == 0 and r.get("wall_time_s"):
            out[(r["run_dir"], r["config_hash"])] = float(r["wall_time_s"])
    return out


def did_train(val_losses) -> bool:
    """False when the validation loss is flat over all epochs. A curve needs at
    least two epochs to be told apart from a short (e.g. smoke) run."""
    val = np.asarray(val_losses, dtype=float)
    return bool(val.size < 2 or np.ptp(val) > FLAT_VAL_LOSS_RTOL * abs(val.mean()))


def _scalars(prefix: str, d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)) and math.isfinite(v):
            out[prefix + k] = float(v)
    return out


def load_run(run_dir: Path, config_hash: str, wall_times: dict) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(_paths.rel(metrics_path))
    m = json.loads(metrics_path.read_text())
    if m.get("config_hash") != config_hash:
        raise SystemExit(
            f"[compare_variants] {_paths.rel(metrics_path)} has config_hash "
            f"{m.get('config_hash')}, expected {config_hash}: stale run directory"
        )
    values = _scalars("", {k: v for k, v in m.items() if k not in ("seed", "n_steps")})
    values.update(_scalars("hep/", m.get("hep_metrics", {})))
    settings = m.get("model_settings", {})
    if "n_params" in settings:
        values["n_params"] = float(settings["n_params"])

    losses = json.loads((run_dir / "losses.json").read_text())
    values["epochs"] = float(len(losses.get("train_losses", [])))
    trained = did_train(losses.get("val_losses") or [])
    if losses.get("best_val_loss") is not None:
        values["best_val_loss"] = float(losses["best_val_loss"])
    tc = losses.get("transport_cost_history")
    if tc:
        values["transport_cost_last"] = float(tc[-1])
    rf = losses.get("repaired_frac_history")
    if rf:
        values["repaired_frac_last"] = float(rf[-1])
    val_crps = losses.get("val_crps_history") or []
    if val_crps:
        values.update(_scalars("val_crps_last/", val_crps[-1]))
    wall = wall_times.get((_paths.rel(run_dir), config_hash))
    if wall is not None:
        values["wall_time_min"] = wall / 60.0
    return dict(values=values, settings=settings, val_crps=val_crps, trained=trained,
                hdr=(m.get("hdr_n_events"), m.get("hdr_n_samples")),
                crps_floor_estimator=m.get("crps_floor_estimator"))


def load_variant(config_path: Path, axis, wall_times: dict) -> dict:
    # Resolve exactly as run_experiment.py did, including $DATA (run_all.sh sets
    # it; under SMOKE it points to the smoke parquet and changes the hash).
    model, stage, seeds, merged = resolve_config(config_path, data=os.environ.get("DATA"))
    config_hash = identity_hash(merged, model, stage)
    runs, missing = {}, []
    for seed in seeds:
        run_dir = run_dir_for(model, stage, merged, seed)
        try:
            runs[seed] = load_run(run_dir, config_hash, wall_times)
        except FileNotFoundError as e:
            missing.append(str(e))
    if not runs:
        raise SystemExit(f"[compare_variants] no finished run for {_paths.rel(config_path)}: {missing}")
    for path in missing:
        print(f"[compare_variants] WARNING missing {path}; {_paths.rel(config_path)} uses {len(runs)} seed(s)")
    first = runs[min(runs)]
    return dict(
        label=axis(first["settings"]),
        config=_paths.rel(config_path),
        config_hash=config_hash,
        settings=first["settings"],
        seeds=sorted(runs),
        runs=runs,
        missing=missing,
        untrained_seeds=sorted(s for s, r in runs.items() if not r["trained"]),
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def stat(values: list) -> dict:
    a = np.asarray(values, dtype=float)
    return dict(
        mean=float(a.mean()),
        sd=float(a.std(ddof=1)) if a.size > 1 else None,
        n=int(a.size),
        values=[float(v) for v in a],
    )


def aggregate(variant: dict) -> dict:
    keys = sorted(set().union(*(r["values"] for r in variant["runs"].values())))
    out = {}
    for k in keys:
        vals = [r["values"][k] for r in variant["runs"].values() if k in r["values"]]
        out[k] = stat(vals)
    return out


def paired_delta(variant: dict, baseline: dict) -> dict:
    seeds = sorted(set(variant["runs"]) & set(baseline["runs"]))
    out = {}
    for k in sorted(variant["metrics"]):
        diffs = [
            variant["runs"][s]["values"][k] - baseline["runs"][s]["values"][k]
            for s in seeds
            if k in variant["runs"][s]["values"] and k in baseline["runs"][s]["values"]
        ]
        if diffs:
            out[k] = dict(stat(diffs), seeds=seeds)
    return out


def add_coupling_stats(variants: list) -> None:
    """Re-paired fraction and transport cost relative to independent pairing,
    measured post hoc by Experiments/coupling_stats.py, matched to each variant
    by its effective coupling settings. One value per coupling (sd None)."""
    if not COUPLING_STATS.exists():
        print(f"[compare_variants] {_paths.rel(COUPLING_STATS)} missing (Experiments/coupling_stats.py); "
              "re-pairing and relative transport cost left blank")
        return
    doc = json.loads(COUPLING_STATS.read_text())
    defaults = doc["coupling_defaults"]  # runs trained before an option existed lack it
    for v in variants:
        effective = {k: v["settings"].get(k, d) for k, d in defaults.items()}
        row = next((r for r in doc["rows"] if r["settings"] == effective), None)
        if row is None:
            print(f"[compare_variants] WARNING no coupling_stats row for {v['config']}")
            continue
        for key in ("repaired_frac", "cost_rel_independent"):
            v["metrics"][f"coupling/{key}"] = dict(mean=row[key], sd=None, n=1, values=[row[key]])


def build_study(spec: dict, wall_times: dict) -> dict:
    baseline = load_variant(spec["baseline"], spec["axis"], wall_times)
    variants = [baseline] + [load_variant(p, spec["axis"], wall_times) for p in spec["variants"]]
    variants.sort(key=lambda v: (
        v is not baseline,
        ORDER.index(v["label"]) if v["label"] in ORDER else len(ORDER),
        float(v["settings"].get("ot_beta") or 0.0),
    ))
    labels = [v["label"] for v in variants]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"[compare_variants] {spec['key']}: duplicate variant labels {labels}")
    hdr = {r["hdr"] for v in variants for r in v["runs"].values()}
    if len(hdr) != 1:
        raise SystemExit(f"[compare_variants] {spec['key']}: HDR (n events, n samples) differ across runs: {hdr}")
    for v in variants:
        v["metrics"] = aggregate(v)
    if spec["key"] in ("coupling", "backbone_ot"):
        add_coupling_stats(variants)
    for v in variants:
        v["delta"] = paired_delta(v, baseline) if v is not baseline else {}
    return dict(
        key=spec["key"], title=spec["title"], model=spec["model"],
        baseline=baseline["label"], variants=variants,
        hdr_n_events=next(iter(hdr))[0], hdr_n_samples=next(iter(hdr))[1],
        crps_floor_estimator=sorted({str(r["crps_floor_estimator"]) for v in variants for r in v["runs"].values()}),
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _decimals(mean: float, sd):
    if sd is not None and sd > 0:
        return int(min(6, max(0, 1 - math.floor(math.log10(sd)))))
    if mean == 0:
        return 3
    return int(min(6, max(0, 2 - math.floor(math.log10(abs(mean))))))


def fmt(s, scale=1.0, tex=False, integer=False) -> str:
    if s is None:
        return "—" if not tex else "--"
    mean = s["mean"] * scale
    sd = None if s["sd"] is None else s["sd"] * scale
    if integer:
        return f"{mean:,.0f}".replace(",", "{,}" if tex else ",")
    d = _decimals(mean, sd)
    pm = r" \pm " if tex else " ± "
    body = f"{mean:.{d}f}" + ("" if sd is None else f"{pm}{sd:.{d}f}")
    return f"${body}$" if tex else body


def _col(key, md, tex, scale=1.0, integer=False, median=False):
    return dict(key=key, md=md, tex=tex, scale=scale, integer=integer, median=median)


def table_specs(study: dict) -> dict:
    t = TARGET_NAMES
    is_cfm = study["model"] == "fm"
    fidelity = [_col(f"crps_ratio_{x}", f"CRPS/floor {TARGET_MD[x]}", f"CRPS/floor {TARGET_TEX[x]}") for x in t]
    fidelity += [
        _col("mean_log_likelihood", "mean log-lik" + (" (ODE)" if is_cfm else ""), "mean log-lik"),
        _col("hdr_max_deviation", "HDR max dev ×10²", r"HDR max dev [$\times10^{2}$]", 1e2),
        _col("hdr_rank_ks", "HDR rank KS ×10²", r"HDR rank KS [$\times10^{2}$]", 1e2),
        # Only m -> m_jet: shuffling the pT response widens m_jet by only ~6% in
        # truth, so the pT -> m_jet ratio divides by a small number (see _collapse_note).
        _col("ci_test_log_mass_frac_jet_mass_collapse", "collapse m→m_jet ×10²",
             r"collapse $m\to m_\mathrm{jet}$ [$\times10^{2}$]", 1e2),
    ]
    # KPD is left out of the tables and figures (summary.json keeps it): see _kpd_note.
    hep = [
        _col("hep/fpd_target", "FPD target ×10⁴", r"FPD$_\mathrm{target}$ [$\times10^{4}$]", 1e4),
        _col("hep/fpd_joint", "FPD joint ×10⁴", r"FPD$_\mathrm{joint}$ [$\times10^{4}$]", 1e4),
        _col("hep/clf_auc_marginal_test", "AUC marginal", "AUC marginal"),
        _col("hep/clf_auc_conditional_test", "AUC conditional", "AUC conditional"),
    ]
    marginals = [_col(f"w1_{x}", f"W1 {TARGET_MD[x]} ×10³", f"W1 {TARGET_TEX[x]} [$\\times10^{{3}}$]", 1e3) for x in t]
    marginals += [_col(f"kl_{x}", f"KL {TARGET_MD[x]} ×10³", f"KL {TARGET_TEX[x]} [$\\times10^{{3}}$]", 1e3) for x in t]
    marginals += [_col(f"sampled_pit_ks_{x}", f"PIT KS {TARGET_MD[x]} ×10³",
                       f"PIT KS {TARGET_TEX[x]} [$\\times10^{{3}}$]", 1e3) for x in t]
    cost = [
        _col("n_params", "n_params", r"$n_\mathrm{params}$", integer=True),
        _col("wall_time_min", "wall time [min] (median)", r"wall time [min] (median)", median=True),
        _col("epochs", "epochs", "epochs", integer=True),
    ]
    if study["key"] in ("coupling", "backbone_ot"):
        cost.append(_col("coupling/repaired_frac", "re-paired [%]", r"re-paired [\%]", 1e2))
        cost.append(_col("coupling/cost_rel_independent", "transport cost [% of independent]",
                         r"transport cost [\% of independent]", 1e2))
    delta = [
        _col("crps_ratio_log_pT_resp", "Δ CRPS/floor pT ×10³", r"$\Delta$ CRPS/floor $p_T$ [$\times10^{3}$]", 1e3),
        _col("crps_ratio_log_mass_frac", "Δ CRPS/floor m ×10³", r"$\Delta$ CRPS/floor $m$ [$\times10^{3}$]", 1e3),
        _col("mean_log_likelihood", "Δ mean log-lik ×10³", r"$\Delta$ mean log-lik [$\times10^{3}$]", 1e3),
        _col("hep/fpd_joint", "Δ FPD joint ×10⁴", r"$\Delta$ FPD$_\mathrm{joint}$ [$\times10^{4}$]", 1e4),
        _col("hep/clf_auc_conditional_test", "Δ AUC conditional ×10³",
             r"$\Delta$ AUC conditional [$\times10^{3}$]", 1e3),
    ]
    return dict(fidelity=fidelity, hep=hep, marginals=marginals, cost=cost, delta=delta)


TABLE_CAPTIONS = {
    "fidelity": "Conditional fidelity (CRPS relative to the global floor; lower is better, 1 = floor)",
    "hep": "HEP generative metrics (FPD: lower is better; classifier AUC: 0.5 = indistinguishable)",
    "marginals": "Marginal distances per target (W1, KL, sampled-PIT KS)",
    "cost": "Size and cost",
    "delta": "Paired difference to the baseline (same seed, same data split), mean ± SD over seeds",
}
FEW_SEEDS = ("†", r"$^\dagger$")  # fewer seeds than the study's other rows
UNTRAINED = ("‡", r"$^\ddagger$")  # did not train in some seed


def _few_seeds(study: dict, v: dict) -> bool:
    return len(v["seeds"]) < max(len(w["seeds"]) for w in study["variants"])


def _marks(study: dict, v: dict, i: int) -> str:
    return (FEW_SEEDS[i] if _few_seeds(study, v) else "") + (UNTRAINED[i] if v["untrained_seeds"] else "")


def _name(v: dict, i: int) -> str:
    return DISPLAY.get(v["label"], (v["label"], v["label"]))[i]


def _cell(variant: dict, col: dict, table: str, tex: bool) -> str:
    source = variant["delta"] if table == "delta" else variant["metrics"]
    s = source.get(col["key"])
    if table == "delta" and not variant["delta"]:
        return "--" if tex else "—"
    if s is not None and col["median"]:
        s = dict(s, mean=float(np.median(s["values"])), sd=None)
    return fmt(s, col["scale"], tex=tex, integer=col["integer"])


def markdown_table(study: dict, table: str, cols: list) -> str:
    head = "| variant | seeds | " + " | ".join(c["md"] for c in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 2)
    rows = [head, sep]
    for v in study["variants"]:
        name = _name(v, 0)
        if v["label"] == study["baseline"]:
            name += " (baseline)"
        marks = _marks(study, v, 0)
        name += f" {marks}" if marks else ""
        rows.append(f"| {name} | {len(v['seeds'])} | " + " | ".join(_cell(v, c, table, False) for c in cols) + " |")
    return "\n".join(rows)


def latex_table(study: dict, table: str, cols: list, notes: list) -> str:
    lines = [r"% Generated by Experiments/compare_variants.py; do not edit by hand."]
    if notes:
        lines += ["% Caption notes:"] + [f"%   {n}" for n in notes]
    lines += [
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        "Variant & " + " & ".join(c["tex"] for c in cols) + r" \\",
        r"\midrule",
    ]
    for v in study["variants"]:
        lines.append(_name(v, 1) + _marks(study, v, 1) + " & "
                     + " & ".join(_cell(v, c, table, True) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def _mean_of(v: dict, key: str):
    s = v["metrics"].get(key)
    return None if s is None else s["mean"]


def _crps_note(study: dict) -> str:
    n = _mean_of(study["variants"][0], "crps_floor_n_events")
    jets = f"first {n:,.0f} test jets" if n else "the CRPS test jets"
    return ("CRPS/floor: CRPS relative to the global floor, i.e. the CRPS of a marginal-only sampler over "
            f"the whole test spectrum (exact Gini floor on the {jets}); it is not the within-bin "
            "(differential) floor. 1 = no information beyond the marginal; lower is better.")


def _hdr_note(study: dict, hdr_by_model: dict) -> str:
    own = (study["hdr_n_events"], study["hdr_n_samples"])
    density = "ODE density estimate" if study["model"] == "fm" else "exact density"
    others = {m: nm for m, nm in hdr_by_model.items() if m != study["model"]}
    other = "".join(
        f" The {FAMILY[m]} tables use {n:,} × {k}{' with an exact density' if m == 'mdn' else ' with an ODE density estimate'}."
        for m, (n, k) in others.items())
    return (f"HDR coverage: {own[0]:,} jets × {own[1]} samples, {density} (the same for every row here)."
            f"{other} HDR is not comparable across the CFM and MDN tables; compare the two families' "
            "calibration only at matched n and M (Experiments/hdr_matched.py, Results/hdr_matched/).")


def _collapse_note(study: dict) -> str:
    base = study["variants"][0]
    m_frac = _mean_of(base, "ci_test_log_mass_frac_jet_mass_decorr_inflation_frac")
    pt_frac = _mean_of(base, "ci_test_log_pT_resp_jet_mass_decorr_inflation_frac")
    note = ("Collapse m→m_jet = (σ_model − σ_truth) / (σ_shuffled − σ_truth) of the reconstructed jet mass, "
            "where the shuffled sample permutes the true log m fraction across jets: 0 = matches truth, "
            "1 = as decorrelated as a shuffled sample (it can exceed 1 or fall below 0).")
    vals = [v["metrics"]["ci_test_log_pT_resp_jet_mass_collapse"] for v in study["variants"]
            if "ci_test_log_pT_resp_jet_mass_collapse" in v["metrics"]]
    if pt_frac is not None and m_frac is not None and vals:
        worst = max(abs(s["mean"]) for s in vals)
        sds = [s["sd"] for s in vals if s["sd"] is not None]
        note += (f" The pT→m_jet version is not shown: shuffling the pT response widens m_jet by only "
                 f"{pt_frac:.1%} in truth (the mass fraction: {m_frac:.0%}), so that ratio divides by a small "
                 f"number (|mean| up to {worst:.2f} in this study"
                 + (f", seed SD up to {max(sds):.2f}" if sds else "") + "; summary.json keeps it).")
    return note


def _paired_t(v: dict, key: str):
    """t of the variant's same-seed differences to the baseline (None with one seed or zero spread)."""
    s = v["delta"].get(key)
    if not s or s["n"] < 2 or not s["sd"]:
        return None
    return s["mean"] / (s["sd"] / math.sqrt(s["n"]))


def _t_crit(n: int) -> float:
    from scipy import stats as st

    return float(st.t.ppf(0.975, n - 1))


def _kpd_note(study: dict):
    runs = [(v, r) for v in study["variants"] for r in v["runs"].values()]
    pairs = [(r["values"][f"hep/kpd_{x}"], r["values"].get(f"hep/kpd_{x}_err"))
             for _, r in runs for x in ("target", "joint") if f"hep/kpd_{x}" in r["values"]]
    pairs = [(k, e) for k, e in pairs if e is not None]
    if not pairs:
        return None
    ok = sum(abs(k) <= 2 * e for k, e in pairs)
    zero = ("every run's KPD (target and joint) is within twice its own error of zero" if ok == len(pairs)
            else f"{ok} of {len(pairs)} KPD values (target and joint, all runs) are within twice their own error of zero")
    note = "KPD is not shown (summary.json keeps it)."
    # What the paired (same-seed) differences resolve: KPD joint against FPD joint.
    multi = [v for v in study["variants"][1:] if len(v["seeds"]) > 1]
    if multi:
        kpd_t = {_name(v, 0): _paired_t(v, "hep/kpd_joint") for v in multi}
        fpd_t = {_name(v, 0): _paired_t(v, "hep/fpd_joint") for v in multi}
        crit = _t_crit(max(len(v["seeds"]) for v in multi))

        def resolved(ts):
            return [f"{name} (t = {t:+.1f})" for name, t in ts.items() if t is not None and abs(t) > crit]

        k, f = resolved(kpd_t), resolved(fpd_t)
        note += (f" Its paired differences to the baseline (same seed; resolved: |t| > {crit:.2f}) resolve "
                 + (f"{len(k)} of the {len(multi)} multi-seed variants: {', '.join(k)}" if k
                    else f"none of the {len(multi)} multi-seed variants")
                 + "; FPD joint resolves "
                 + (f"{len(f)} of {len(multi)}: {', '.join(f)}." if f else "none."))
    note += (f" On their own the values carry little: {zero} (error: half the 16–84% range over 10 batches of 5,000, "
             f"median {np.median([e for _, e in pairs]) * 1e4:.1f} ×10⁻⁴); negative values are expected from an "
             "unbiased estimator.")
    return note


def _coupling_note(study: dict):
    if not any("coupling/repaired_frac" in v["metrics"] for v in study["variants"]):
        return ("Re-paired fraction and relative transport cost: run Experiments/coupling_stats.py "
                "(Results/coupling_stats.json) to fill them in.")
    doc = json.loads(COUPLING_STATS.read_text())
    b = doc["batches"]
    note = ("Re-paired: fraction of rows whose noise x0 the coupling moves to another row. Transport cost: the "
            "noise–target pairing cost as a percentage of independent pairing's on the same batch (without the "
            "conditional-OT β term). Both are measured post hoc (Experiments/coupling_stats.py) on "
            f"{b['n_batches']} training batches of {b['batch_size']:,} (seed-{b['seed']} split, the same noise for "
            "every coupling); a coupling does not depend on the network, so this is what training would log.")
    diffs = [abs(v["metrics"]["coupling/repaired_frac"]["mean"] - v["metrics"]["repaired_frac_last"]["mean"])
             for v in study["variants"] if "coupling/repaired_frac" in v["metrics"] and "repaired_frac_last" in v["metrics"]]
    if diffs:
        note += (f" Where training logged the re-paired fraction ({len(diffs)} variants), its last-epoch value "
                 f"agrees within {max(diffs) * 1e2:.2f} percentage points.")
    return note


def table_notes(study: dict, table: str, hdr_by_model: dict) -> list:
    notes = []
    if table == "fidelity":
        notes += [_crps_note(study), _hdr_note(study, hdr_by_model), _collapse_note(study)]
    elif table == "hep":
        notes.append(_kpd_note(study))
    elif table == "cost" and study["key"] in ("coupling", "backbone_ot"):
        notes.append(_coupling_note(study))
    few = [v for v in study["variants"] if _few_seeds(study, v)]
    if few:
        notes.append(f"{FEW_SEEDS[0]} Fewer seeds than the other rows: " + "; ".join(
            f"{_name(v, 0)} (seed{'s' if len(v['seeds']) > 1 else ''} {', '.join(map(str, v['seeds']))})"
            for v in few) + ". With one seed there is no SD" + (
            ", and the paired difference is a single same-seed difference." if table == "delta" else "."))
    for v in study["variants"]:
        if v["untrained_seeds"]:
            notes.append(
                f"{UNTRAINED[0]} {_name(v, 0)} did not train in seed(s) {v['untrained_seeds']}: validation loss "
                f"flat over all epochs (range below {FLAT_VAL_LOSS_RTOL:.1%} of its mean). Its numbers describe "
                "an untrained model.")
    return [n for n in notes if n]


def write_tables(study: dict, out: Path, hdr_by_model: dict | None = None) -> list:
    hdr_by_model = hdr_by_model or {study["model"]: (study["hdr_n_events"], study["hdr_n_samples"])}
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    specs = table_specs(study)
    seeds = sorted({s for v in study["variants"] for s in v["seeds"]})
    md = [
        f"# {study['title']}",
        "",
        "Generated by `Experiments/compare_variants.py` from each run's metrics.json, losses.json "
        "and the run registry. Values are mean ± SD over seeds (sample SD, ddof = 1).",
        "",
        f"- Seeds: {seeds}. Baseline: {DISPLAY.get(study['baseline'], (study['baseline'],))[0]} "
        "(batch 16384, lr 6e-4, 100 epochs).",
        f"- CRPS floor estimator: {', '.join(study['crps_floor_estimator'])}.",
        "- Wall time is the median over seeds of the registry wall time (training + evaluation); "
        "a run resumed after a crash only records its resumed part.",
    ]
    if study["model"] == "fm":
        md.append("- CFM log-likelihood: ODE estimate on a test subset; only comparable within CFM.")
    if study["key"] in ("coupling", "backbone_ot"):
        md.append(
            "- Validation loss is not comparable across couplings (OT lowers it by construction); "
            "compare couplings on CRPS, W1 and the HEP metrics."
        )
    written = []
    for table, cols in specs.items():
        notes = table_notes(study, table, hdr_by_model)
        md += ["", f"## {TABLE_CAPTIONS[table]}", "", markdown_table(study, table, cols)]
        if notes:
            md += [""] + [f"- {n}" for n in notes]
        path = tdir / f"{study['key']}_{table}.tex"
        path.write_text(latex_table(study, table, cols, notes))
        written.append(path)
    path = tdir / f"{study['key']}.md"
    path.write_text("\n".join(md) + "\n")
    written.append(path)
    return written


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "savefig.dpi": 200, "pdf.fonttype": 42,
    })


def _plotted(study: dict) -> list:
    return [v for v in study["variants"] if not v["untrained_seeds"]]


def _excluded_note(study: dict) -> str:
    names = [DISPLAY.get(v["label"], (0, 0, v["label"]))[2] for v in study["variants"] if v["untrained_seeds"]]
    return f"\nnot shown (did not train): {', '.join(names)}" if names else ""


def _dot_panel(ax, study: dict, key: str, scale: float, xlabel: str, paired: bool = False):
    """One row per variant: per-seed values (hollow), mean ± SD (filled).

    ``paired``: plot each variant's same-seed difference to the baseline
    instead, with the baseline row dropped and a reference line at zero.
    """
    variants = _plotted(study)
    if paired:
        variants = [v for v in variants if v["label"] != study["baseline"]]
    ys = np.arange(len(variants))[::-1]
    if paired:
        ax.axvline(0.0, color=BASELINE_GREY, lw=1.0, ls="--", zorder=1)
    else:
        base = variants[0]["metrics"].get(key)
        if base is not None:
            ax.axvline(base["mean"] * scale, color=BASELINE_GREY, lw=1.0, ls="--", zorder=1)
    for y, v in zip(ys, variants):
        s = (v["delta"] if paired else v["metrics"]).get(key)
        if s is None:
            continue
        color, marker = COLORS.get(v["label"], "#0b0b0b"), MARKERS.get(v["label"], "o")
        vals = np.asarray(s["values"]) * scale
        ax.scatter(vals, np.full(vals.size, y), s=18, facecolors="none", edgecolors=color,
                   linewidths=1.0, marker=marker, zorder=2)
        sd = 0.0 if s["sd"] is None else s["sd"] * scale
        ax.errorbar(s["mean"] * scale, y, xerr=sd, fmt=marker, ms=6, color=color,
                    mec="white", mew=0.8, elinewidth=2, capsize=0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([DISPLAY.get(v["label"], (0, 0, v["label"]))[2] for v in variants])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.15)


def _save(fig, path_base: Path, pages=None) -> list:
    if pages is not None:
        pages.savefig(fig, bbox_inches="tight")
    out = []
    for ext in ("pdf", "png"):
        p = path_base.with_suffix("." + ext)
        fig.savefig(p, bbox_inches="tight", metadata={"Creator": None} if ext == "pdf" else None)
        out.append(p)
    return out


def write_figures(study: dict, out: Path, pages=None) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fdir = out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    n = len(_plotted(study))
    if n == 0:
        print(f"[compare_variants] {study['key']}: no variant trained; figures skipped")
        return []
    height = 0.45 * n + 1.1 + (0.2 if _excluded_note(study) else 0.0)
    written = []

    fig, axes = plt.subplots(1, 4, figsize=(11, height), sharey=True)
    for ax, t in zip(axes, TARGET_NAMES):
        _dot_panel(ax, study, f"crps_ratio_{t}", 1.0, "CRPS / floor")
        ax.set_title(TARGET_MPL[t])
    fig.suptitle(f"{study['title']}: conditional CRPS relative to the global floor "
                 "(dashed: baseline mean; hollow: seeds)" + _excluded_note(study), x=0.01, ha="left")
    fig.tight_layout()
    written += _save(fig, fdir / f"{study['key']}_crps_ratio", pages)
    plt.close(fig)

    variants_shown = [v for v in _plotted(study) if v["label"] != study["baseline"]]
    if variants_shown:
        deltas = [
            ("crps_ratio_log_pT_resp", 1e3, r"$\Delta$ CRPS/floor, $\log p_T$ [$\times10^{3}$]"),
            ("crps_ratio_log_mass_frac", 1e3, r"$\Delta$ CRPS/floor, $\log m$ [$\times10^{3}$]"),
            ("mean_log_likelihood", 1e3, r"$\Delta$ mean log-likelihood [$\times10^{3}$]"),
            ("hep/fpd_joint", 1e4, r"$\Delta$ FPD joint [$\times10^{4}$]"),
            ("hep/clf_auc_conditional_test", 1e3, r"$\Delta$ AUC conditional [$\times10^{3}$]"),
        ]
        h = 0.45 * len(variants_shown) + 1.1 + (0.2 if _excluded_note(study) else 0.0)
        fig, axes = plt.subplots(1, len(deltas), figsize=(13, h), sharey=True)
        for ax, (key, scale, label) in zip(axes, deltas):
            _dot_panel(ax, study, key, scale, label, paired=True)
        fig.suptitle(f"{study['title']}: paired difference to the baseline (same seed and data "
                     "split; dashed: no change; hollow: seeds)" + _excluded_note(study),
                     x=0.01, ha="left")
        fig.tight_layout()
        written += _save(fig, fdir / f"{study['key']}_delta", pages)
        plt.close(fig)

    panels = [  # KPD left out, as in the tables (_kpd_note)
        ("hep/fpd_target", 1e4, r"FPD target [$\times10^{4}$]"),
        ("hep/clf_auc_marginal_test", 1.0, "classifier AUC, marginal"),
        ("hep/fpd_joint", 1e4, r"FPD joint [$\times10^{4}$]"),
        ("hep/clf_auc_conditional_test", 1.0, "classifier AUC, conditional"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 2 * height), sharey=True)
    for ax, (key, scale, label) in zip(axes.ravel(), panels):
        _dot_panel(ax, study, key, scale, label)
        if "auc" in key:
            ax.axvline(0.5, color="#8a8984", lw=0.8, ls=":", zorder=0)
    fig.suptitle(f"{study['title']}: HEP metrics (top: targets only; bottom: joint with the "
                 "conditioning kinematics)" + _excluded_note(study), x=0.01, ha="left")
    fig.tight_layout()
    written += _save(fig, fdir / f"{study['key']}_hep", pages)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, t in zip(axes, TARGET_NAMES):
        for v in _plotted(study):
            curves = [
                [row[f"crps_{t}"] for row in r["val_crps"]]
                for r in v["runs"].values() if r["val_crps"]
            ]
            if not curves:
                continue
            n_ep = min(len(c) for c in curves)
            mean = np.mean([c[:n_ep] for c in curves], axis=0)
            is_base = v["label"] == study["baseline"]
            ax.plot(np.arange(1, n_ep + 1), mean, lw=2 if not is_base else 1.5,
                    ls="--" if is_base else "-", color=COLORS.get(v["label"], "#0b0b0b"),
                    marker=MARKERS.get(v["label"], "o"), markevery=max(1, n_ep // 5), ms=5,
                    mec="white", mew=0.8,
                    label=DISPLAY.get(v["label"], (0, 0, v["label"]))[2] + (" (baseline)" if is_base else ""))
        ax.set_title(TARGET_MPL[t])
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("validation CRPS (probe)")
    handles, labels = axes[0].get_legend_handles_labels()
    legend_rows = 1 + (len(labels) - 1) // 4
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{study['title']}: validation CRPS during training (mean over seeds)"
                 + _excluded_note(study), x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02 + 0.075 * legend_rows, 1, 1))
    written += _save(fig, fdir / f"{study['key']}_val_crps", pages)
    plt.close(fig)
    return written


OVERVIEW_PANELS = [
    ("crps_ratio_log_pT_resp", 1.0, r"CRPS/floor, $\log p_T$ response", "linear"),
    ("crps_ratio_log_mass_frac", 1.0, r"CRPS/floor, $\log m$ fraction", "linear"),
    ("hep/fpd_joint", 1e4, r"FPD joint [$\times10^{4}$] (log scale)", "log"),
    ("hep/clf_auc_conditional_test", 1.0, "classifier AUC, conditional", "linear"),
    ("ci_test_log_mass_frac_jet_mass_collapse", 1.0, r"collapse $m\to m_\mathrm{jet}$", "linear"),
    ("wall_time_min", 1.0, "wall time [min], train + eval", "linear"),
]


def write_overview(studies: list, out: Path, pages=None) -> list:
    """Every run of every study in one figure: one row per variant (baselines
    shared between studies appear once), grouped by model family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    rows, seen = [], set()
    for model in ("fm", "mdn"):
        for st in studies:
            if st["model"] != model:
                continue
            for v in st["variants"]:
                if v["config"] in seen:
                    continue
                seen.add(v["config"])
                s = v["settings"]
                label = backbone_label(s)
                if s.get("coupling", "independent") != "independent" or st["key"] == "coupling":
                    label = f"{label}, {DISPLAY[coupling_label(s)][2]}" if model == "fm" else label
                family = "CFM" if model == "fm" else "MDN"
                name = f"{family} · {label}"
                if v["label"] == st["baseline"] and st["key"] != "backbone_ot":
                    name += " (baseline)"
                if v["untrained_seeds"]:
                    name += " (did not train)"
                rows.append((name, v, model))
    ys = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, len(OVERVIEW_PANELS), figsize=(17, 0.42 * len(rows) + 1.4), sharey=True)
    for ax, (key, scale, xlabel, xscale) in zip(axes, OVERVIEW_PANELS):
        for y, (name, v, model) in zip(ys, rows):
            m = v["metrics"].get(key)
            if m is None:
                continue
            color, marker = COLORS.get(v["label"], "#0b0b0b"), MARKERS.get(v["label"], "o")
            vals = np.asarray(m["values"]) * scale
            ax.scatter(vals, np.full(vals.size, y), s=18, facecolors="none", edgecolors=color,
                       linewidths=1.0, marker=marker, zorder=2)
            ax.scatter([m["mean"] * scale], [y], s=40, color=color, marker=marker,
                       edgecolors="white", linewidths=0.8, zorder=3)
        n_cfm = sum(1 for r in rows if r[2] == "fm")
        if 0 < n_cfm < len(rows):
            ax.axhline(ys[n_cfm - 1] - 0.5, color="#8a8984", lw=0.8)
        if "auc" in key:
            ax.axvline(0.5, color="#8a8984", lw=0.8, ls=":", zorder=0)
        ax.set_xscale(xscale)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows])
    axes[0].margins(y=0.03)
    fig.suptitle("All runs: every variant and seed (filled: mean over seeds; hollow: seeds). "
                 "CRPS/floor (global floor) = 1 is the zero-information sampler; lower is better. "
                 "Wall time: a crash-resumed run records only its resumed part.",
                 x=0.01, ha="left")
    fig.tight_layout()
    fdir = out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    written = _save(fig, fdir / "overview", pages)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Summary JSON
# ---------------------------------------------------------------------------


def summary_json(studies: list) -> dict:
    out = {"generated_by": "Experiments/compare_variants.py", "studies": {}}
    for st in studies:
        out["studies"][st["key"]] = dict(
            title=st["title"],
            model=st["model"],
            baseline=st["baseline"],
            hdr_n_events=st["hdr_n_events"],
            hdr_n_samples=st["hdr_n_samples"],
            crps_floor_estimator=st["crps_floor_estimator"],
            variants=[
                dict(
                    label=v["label"],
                    config=v["config"],
                    config_hash=v["config_hash"],
                    seeds=v["seeds"],
                    missing=v["missing"],
                    untrained_seeds=v["untrained_seeds"],
                    settings=v["settings"],
                    metrics=v["metrics"],
                    delta_vs_baseline=v["delta"],
                )
                for v in st["variants"]
            ],
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(_paths.rel(_paths.RESULTS / "variants")),
                    help="repo-relative output directory (default: Results/variants)")
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args(argv)
    if Path(args.out).is_absolute():
        raise SystemExit("[compare_variants] --out must be repo-relative")
    out = _paths.REPO_ROOT / args.out

    wall_times = _registry_wall_times(load_registry())
    studies = [build_study(spec, wall_times) for spec in study_specs()]
    if not studies:
        raise SystemExit("[compare_variants] no study configs found")

    written = []
    pages = None
    if not args.no_figures:
        from matplotlib.backends.backend_pdf import PdfPages

        (out / "figures").mkdir(parents=True, exist_ok=True)
        pages = PdfPages(out / "figures" / "all_figures.pdf", metadata={"Creator": None})
        written += write_overview(studies, out, pages)
    hdr_by_model = {st["model"]: (st["hdr_n_events"], st["hdr_n_samples"]) for st in studies}
    for st in studies:
        written += write_tables(st, out, hdr_by_model)
        if not args.no_figures:
            written += write_figures(st, out, pages)
        print(f"[compare_variants] {st['key']}: " + ", ".join(
            f"{v['label']} ({len(v['seeds'])} seeds)" for v in st["variants"]))
    if pages is not None:
        pages.close()
        written.append(out / "figures" / "all_figures.pdf")
    path = out / "summary.json"
    write_json(path, summary_json(studies))
    written.append(path)
    for p in written:
        print(f"[compare_variants] wrote {_paths.rel(p)}")


if __name__ == "__main__":
    main()
