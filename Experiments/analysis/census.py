"""
Read-only census: the run inventory (configs, checkpoints, training times from the
pipeline log, compute), the data splits and the source record. No model is run.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np

from .common import (
    BASE_CONFIG, OUT, REPO, SEEDS, Numbers, _paths, baseline_of, catalogue, code_commit, filtered_frame,
    load_json, losses, metrics, rel, split, src, write_json,
)

TABLES = OUT / "tables"
LOG = _paths.ARTIFACTS / "logs" / "run_all.log"


def _md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _write_md(name: str, text: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"{name}.md"
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# Run inventory, compute, per-epoch times from the pipeline log
# ---------------------------------------------------------------------------

_BLOCK = re.compile(r"^\s+(FlowMatching_SingleStage_V2|MDN_V2) — seed (\d+)\s+stage=(\S+)")
_EPOCH = re.compile(r"^\s+Epoch\s+(\d+)/(\d+) \|.*\| Time ([\d.]+)s")
_RESUME = re.compile(r"^\[train\] Resuming (\S+) after epoch (\d+)/(\d+)")
_NPAR = re.compile(r"^\[train\] Model parameters: ([\d,]+)")
_COUP = re.compile(r"^\[train\] Coupling: (\{.*\})")
_BACK = re.compile(r"^\[train\] Backbone: (\{.*\})")


def parse_training_log(path: Path = LOG) -> list:
    """Training blocks of the pipeline log: family, seed, n_params, coupling and backbone
    settings, resume point and per-epoch training times (s)."""
    blocks, cur = [], None
    if not path.exists():
        return blocks
    for line in path.read_text(errors="replace").splitlines():
        m = _BLOCK.match(line)
        if m:
            cur = dict(family="fm" if m.group(1).startswith("Flow") else "mdn", seed=int(m.group(2)),
                       stage=m.group(3), n_params=None, coupling={}, backbone={}, resumed_after=None,
                       epochs={}, run_name=None)
            blocks.append(cur)
            continue
        if cur is None:
            continue
        if (m := _NPAR.match(line)):
            cur["n_params"] = int(m.group(1).replace(",", ""))
        elif (m := _COUP.match(line)):
            cur["coupling"] = ast.literal_eval(m.group(1))
        elif (m := _BACK.match(line)):
            cur["backbone"] = ast.literal_eval(m.group(1))
        elif (m := _RESUME.match(line)):
            cur["run_name"], cur["resumed_after"] = m.group(1), int(m.group(2))
        elif (m := _EPOCH.match(line)):
            cur["epochs"][int(m.group(1))] = float(m.group(3))
    return [b for b in blocks if b["epochs"]]


def _block_matches(b: dict, v: dict, seed: int, settings: dict) -> bool:
    if b["family"] != v["family"] or b["seed"] != seed or b["n_params"] != settings.get("n_params"):
        return False
    for d in (b["coupling"], b["backbone"]):
        for k, val in d.items():
            if k in settings and settings[k] != val and not (k == "ot_pt_bin_edges" and val is None):
                return False
    return True


def _diff_keys(merged: dict, ref: dict) -> dict:
    skip = {"seeds", "num_workers"}
    return {k: v for k, v in merged.items() if k not in skip and ref.get(k, "__absent__") != v}


def item_runs(numbers: Numbers) -> None:
    import torch

    from compare_variants import did_train

    base = load_json(BASE_CONFIG)
    registry = [json.loads(line) for line in _paths.REGISTRY_PATH.read_text().splitlines() if line.strip()]
    blocks = parse_training_log()
    # One row per run directory: the CFM MLP baseline is the baseline of two studies.
    by_dir = {}
    for v in catalogue():
        for seed, run_dir in v["runs"].items():
            by_dir.setdefault(run_dir, []).append((v, seed))
    rows, inventory = [], []
    total_wall, total_train = 0.0, 0.0
    epoch_median = {}  # config hash -> median epoch time over the run's complete logs
    pending = []
    for run_dir, uses in by_dir.items():
        v, seed = uses[0]
        labels = " / ".join(dict.fromkeys(u[0]["md"] for u in uses))
        studies = [u[0]["study"] for u in uses]
        ref = baseline_of(v)["merged"] if not v["is_baseline"] else base
        diff = _diff_keys(v["merged"], ref)
        m = metrics(run_dir)
        L = losses(run_dir)
        settings = m.get("model_settings", {})
        val = L.get("val_losses", [])
        best_epoch = int(np.argmin(val)) + 1 if val else None
        ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
        ckpt_epoch = int(ckpt["epoch"]) + 1
        reg = [r for r in registry if r.get("run_dir") == rel(run_dir) and r.get("status") == "done"]
        wall = reg[-1]["wall_time_s"] if reg else None
        mine = [b for b in blocks if _block_matches(b, v, seed, settings)]
        resumed = [b for b in mine if b["resumed_after"] is not None]
        epoch_times = {}
        for b in mine:  # a later attempt overrides an earlier one epoch by epoch
            epoch_times.update(b["epochs"])
        n_ep = len(L.get("train_losses", []))
        complete_log = sorted(epoch_times) == list(range(1, n_ep + 1))
        if complete_log:
            epoch_median.setdefault(v["config_hash"], []).append(float(np.median(list(epoch_times.values()))))
        trained = did_train(val)
        status = ("did not train ‡" if not trained else
                  f"resumed after epoch {resumed[-1]['resumed_after']}" if resumed else "complete")
        rec = dict(
            studies=studies, labels=[u[0]["label"] for u in uses], label_md=labels, seed=seed,
            config=v["config"] or v.get("resolved_config"), config_hash=v["config_hash"],
            config_keys_vs_reference=diff,
            reference=("base.json" if v["is_baseline"] else baseline_of(v)["config"]),
            status=status, trained=trained, epochs_completed=n_ep, best_val_epoch=best_epoch,
            checkpoint_epoch=ckpt_epoch, checkpoint_matches_best_val=(best_epoch == ckpt_epoch),
            wall_time_registry_s=wall, wall_time_includes_eval=True,
            epochs_in_log=len(epoch_times), train_time_from_log_s=(float(sum(epoch_times.values())) if complete_log else None),
            pre_crash_epochs=(resumed[-1]["resumed_after"] if resumed else 0),
            pre_crash_logged_s=float(sum(t for e, t in epoch_times.items() if resumed and e <= resumed[-1]["resumed_after"])),
            checkpoint=rel(run_dir / "best_model.pt"), metrics=rel(run_dir / "metrics.json"),
            losses=rel(run_dir / "losses.json"), n_params=settings.get("n_params"),
            checkpoint_sha256=m.get("checkpoint_sha256"), test_ids_sha256=m.get("test_ids_sha256"),
            metrics_config_hash=m.get("config_hash"),
            registry_git_sha=(reg[-1].get("git_sha", "")[:7] if reg else None),
            registry_timestamp=(reg[-1].get("timestamp") if reg else None),
        )
        pending.append((rec, epoch_times))
    for rec, epoch_times in pending:
        missing = rec["pre_crash_epochs"] - sum(1 for e in epoch_times if e <= rec["pre_crash_epochs"])
        est = missing * float(np.median(epoch_median.get(rec["config_hash"], [np.nan])))
        rec["pre_crash_estimated_s"] = est if missing else 0.0
        rec["pre_crash_note"] = (f"{missing} pre-crash epochs are not in the log (stdout lost when the process "
                                 "died); estimated at the median epoch time of this config's other seeds"
                                 if missing else "")
        if rec["train_time_from_log_s"] is None and rec["pre_crash_epochs"]:
            rec["train_time_estimate_s"] = float(sum(epoch_times.values())) + rec["pre_crash_estimated_s"]
        gpu_s = (rec["wall_time_registry_s"] or 0.0) + rec["pre_crash_logged_s"] + rec["pre_crash_estimated_s"]
        rec["gpu_time_s"] = gpu_s
        total_wall += gpu_s
        total_train += rec["train_time_from_log_s"] or rec.get("train_time_estimate_s") or 0.0
        inventory.append(rec)
        train_min = rec["train_time_from_log_s"] or rec.get("train_time_estimate_s")
        rows.append((rec["label_md"] + (" ‡" if not rec["trained"] else ""), rec["seed"], f"`{rec['config_hash']}`",
                     ", ".join(f"{k}={json.dumps(x)}" for k, x in rec["config_keys_vs_reference"].items()) or "—",
                     rec["status"], rec["epochs_completed"], f"{rec['best_val_epoch']} / {rec['checkpoint_epoch']}",
                     f"{rec['wall_time_registry_s'] / 60:.1f}" if rec["wall_time_registry_s"] else "—",
                     (f"{train_min / 60:.1f}" + ("*" if rec["pre_crash_estimated_s"] else "")) if train_min else "—",
                     f"{rec['n_params']:,}" if rec["n_params"] else "—", rec["registry_git_sha"] or "—"))
    write_json(OUT / "census" / "runs.json", dict(
        generated_by="Experiments/run_analysis.py --item census_runs", code_commit=code_commit(),
        note=("wall_time_registry_s: registry wall time of the launch that finished the run (training + "
              "evaluation in one process); a crash-resumed run records only its resumed part, and its "
              "pre-crash epochs are added from the pipeline log (pre_crash_train_s). train_time_from_log_s: "
              "sum of the per-epoch training times printed by train.py (logs/run_all.log)."),
        runs=inventory))
    header = ["variant", "seed", "config hash", "config keys vs reference", "status", "epochs",
              "best-val epoch / checkpoint epoch", "wall [min] (train+eval)", "train [min] (log)",
              "n_params", "trained at"]
    text = ("Reference for the config-key column: `base.json` for the two baselines, the family baseline "
            "for every other row. Paths: `<run_dir>/best_model.pt`, `metrics.json`, `losses.json` with "
            "`<run_dir>` = `Surrogates/Output/{CFM,MDN}/Experiments/<save_root>/seed_<s>_<run_tag>` "
            "(full paths in `census/runs.json`).\n\n")
    text += _md_table(header, rows)
    text += ("\nWall time: the registry time of the launch that finished the run (training and evaluation in "
             "one process); for a crash-resumed run it covers only the resumed part. Train time: the sum of "
             "the per-epoch times train.py prints (logs/run_all.log); * = includes pre-crash epochs that never "
             "reached the log, estimated at the median epoch time of the same config's other seeds.\n")
    _write_md("census_runs", text)

    # compute
    numbers.clear_item("census_runs")
    numbers.add("COMPUTE.gpu_hours.train_and_eval", total_wall / 3600, item="census_runs", unit="GPU-hours",
                sources=[src(_paths.REGISTRY_PATH, "wall_time_s (launch=train, status=done)"),
                         src(LOG, "Epoch lines before a resume")],
                note=f"{len(inventory)} runs; registry wall time (training + evaluation in one process) "
                     "plus the pre-crash epochs of resumed runs (estimated where the log lost them). "
                     "Excludes the post-hoc evaluations "
                     "(solver sweep, timing, matched HDR, coupling statistics).")
    numbers.add("COMPUTE.gpu_hours.train_only_from_log", total_train / 3600, item="census_runs",
                unit="GPU-hours", sources=[src(LOG, "Epoch ... | Time <s>s")],
                note="sum of per-epoch training times printed by train.py, every epoch of every run")
    numbers.add("COMPUTE.n_runs", len(inventory), item="census_runs", unit="runs",
                sources=[src(OUT / "census" / "runs.json", "runs")])
    for fam, name in (("fm", "cfm"), ("mdn", "mdn")):
        eps = [r["best_val_epoch"] for r in inventory if r["trained"]
               and (r["studies"][0] == "backbone_mdn") == (fam == "mdn")]
        for stat, val in (("min", min(eps)), ("max", max(eps))):
            numbers.add(f"RUN.best_val_epoch.{name}.{stat}", val, item="census_runs", unit="epoch (1-based)",
                        sources=[src(OUT / "census" / "runs.json", "runs[].best_val_epoch")],
                        note="over every trained run of the family; the checkpoint is saved at this epoch")
    numbers.add("RUN.checkpoint_is_best_val.all", all(r["checkpoint_matches_best_val"] for r in inventory),
                item="census_runs", sources=[src(OUT / "census" / "runs.json", "runs[].checkpoint_matches_best_val")])
    ref_run = next(r for r in inventory if r["config_hash"] == baseline_of(catalogue()[0])["config_hash"] and r["seed"] == 1)
    st = load_json(Path(REPO / ref_run["metrics"]).parent / "stats.json")
    bs = load_json(_paths.RESOLVED_CONFIGS / f"{ref_run['config_hash']}.json")["batch_size"]
    steps = st["n_train"] // bs
    numbers.add("TRAIN.steps_per_epoch.seed1", steps, item="census_runs", unit="optimizer steps",
                sources=[src(Path(REPO / ref_run["metrics"]).parent / "stats.json", "n_train", 1)],
                note=f"n_train // batch {bs} (drop_last)")
    numbers.add("TRAIN.warmup_epochs.seed1", min(2000, steps * 100 // 10) / steps, item="census_runs",
                unit="epochs", note="warm-up = min(2000, total_steps // 10) steps (train.py)")
    ss = load_json(_paths.RESULTS / "solver_steps" / "summary.json")
    numbers.add("SOLVER.reproduces_metrics.max_abs_diff", max(v["max_abs_diff_vs_metrics"] for v in ss["variants"]),
                item="census_runs", sources=[src(_paths.RESULTS / "solver_steps" / "summary.json",
                                                 "variants[].max_abs_diff_vs_metrics")],
                note=f"over {len(ss['variants'])} CFM coupling variants (every seed): the sweep's 100-step "
                     "samples reproduce metrics.json")
    m1 = metrics(Path(REPO / ref_run["metrics"]).parent)
    for lvl in (50, 80, 90, 95):
        numbers.add(f"EVAL.coverage_ideal_M50_{lvl}", m1[f"coverage_ideal_M50_{lvl}"], item="census_runs",
                    sources=[src(REPO / ref_run["metrics"], f"coverage_ideal_M50_{lvl}", 1)],
                    note="Monte Carlo finite-M ideal of the empirical-quantile interval (metrics._finite_M_coverage_reference)")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

FLAVOURS = {"d": [1], "u": [2], "s": [3], "c": [4], "b": [5], "g": [21]}
GROUPS = {"uds": [1, 2, 3], "c": [4], "b": [5], "g": [21]}


def item_data(numbers: Numbers) -> None:
    import polars as pl

    from common.provenance import event_set_sha256
    from common.settings import DATA_PATH, PT_MAX, PT_MIN

    numbers.clear_item("census_data")
    data = REPO / DATA_PATH
    lf = pl.scan_parquet(data)
    n_all = lf.select(pl.len()).collect().item()
    n_window = lf.filter((pl.col("parton_pt") >= PT_MIN) & (pl.col("parton_pt") < PT_MAX)).select(pl.len()).collect().item()
    df = filtered_frame()
    n_used = len(df)
    n_events = df.select(["run", "luminosityBlock", "event"]).unique().height
    S = [src(data, "rows")]
    numbers.add("DATA.n_pairs.parquet_all", n_all, item="census_data", unit="parton-jet pairs", sources=S,
                note="matched parton-jet pairs in the parquet (parton pT 10-8000 GeV, before the evaluation window)")
    pt_lo, pt_hi = lf.select(pl.col("parton_pt").min().alias("lo"), pl.col("parton_pt").max().alias("hi")).collect().row(0)
    numbers.add("DATA.parton_pt.parquet_min", float(pt_lo), item="census_data", unit="GeV", sources=[src(data, "parton_pt")],
                note="smallest matched parton pT in the parquet, before the evaluation window")
    numbers.add("DATA.parton_pt.parquet_max", float(pt_hi), item="census_data", unit="GeV", sources=[src(data, "parton_pt")],
                note="largest matched parton pT in the parquet, before the evaluation window")
    numbers.add("DATA.n_pairs.pt_window", n_window, item="census_data", unit="parton-jet pairs", sources=S,
                note=f"parton pT in [{PT_MIN:g}, {PT_MAX:g}) GeV")
    numbers.add("DATA.n_pairs.used", n_used, item="census_data", unit="parton-jet pairs", sources=S,
                note="after the pT window and the genjet_mass <= 0 drop (common.dataset.load_parquet): the dataset every model trains and evaluates on")
    numbers.add("DATA.n_events.used", n_events, item="census_data", unit="events", sources=S)
    numbers.add("DATA.n_dropped_genjet_mass", n_window - n_used, item="census_data", unit="pairs", sources=S)

    # generator weights and pT-hat
    w = df["generator_weight"].to_numpy().astype(np.float64)
    pth = df["pt_hat"].to_numpy().astype(np.float64)
    gw = dict(frac_negative=float(np.mean(w < 0)), frac_zero=float(np.mean(w == 0)),
              min=float(w.min()), max=float(w.max()), q01=float(np.quantile(w, 0.01)),
              median=float(np.median(w)), q99=float(np.quantile(w, 0.99)),
              max_over_median=float(w.max() / np.median(w)) if np.median(w) > 0 else None,
              pt_hat_min=float(pth.min()), pt_hat_max=float(pth.max()))
    # ranges
    ranges = dict(parton_abs_eta_max=float(np.abs(df["parton_eta"].to_numpy()).max()),
                  jet_abs_eta_max=float(np.abs(df["jet_eta"].to_numpy()).max()),
                  delta_R_max=float(df["delta_R"].to_numpy().max()),
                  jets_per_event=dict(zip(*[x.tolist() for x in np.unique(
                      df.group_by(["run", "luminosityBlock", "event"]).len()["len"].to_numpy(), return_counts=True)])))
    # pdgId sign: does the converter keep antiquarks?
    pdg = df["parton_pdgId"].to_numpy()
    ranges["frac_negative_pdgId"] = float(np.mean(pdg < 0))

    per_seed, rows_split, rows_flav, rows_pu = {}, [], [], []
    for seed in SEEDS:
        tr, va, te = split(seed)
        rec = {}
        for name, part in (("train", tr), ("val", va), ("test", te)):
            ev = part.select(["run", "luminosityBlock", "event"]).unique().height
            apdg = np.abs(part["parton_pdgId"].to_numpy())
            flav = {f: int(np.isin(apdg, ids).sum()) for f, ids in FLAVOURS.items()}
            grp = {f: int(np.isin(apdg, ids).sum()) for f, ids in GROUPS.items()}
            rec[name] = dict(jets=len(part), events=ev, flavour=flav, group=grp)
            for f, c in grp.items():
                numbers.add(f"DATA.flavour.seed{seed}.{name}.{f}", c, item="census_data", unit="jets",
                            sources=S, note="flavour = |parton_pdgId| of the matched hard-process parton")
            numbers.add(f"DATA.split.seed{seed}.{name}.jets", len(part), item="census_data", unit="jets", sources=S)
            numbers.add(f"DATA.split.seed{seed}.{name}.events", ev, item="census_data", unit="events", sources=S)
            rows_split.append((seed, name, f"{len(part):,}", f"{ev:,}"))
            rows_flav.append((seed, name) + tuple(f"{flav[f]:,}" for f in FLAVOURS) + tuple(f"{grp[f] / len(part):.4f}" for f in GROUPS))
        # checks against the runs
        test_ids = event_set_sha256(te["global_match_id"].to_numpy())
        first = {"crps_50k": te["global_match_id"].to_numpy()[:50_000], "hdr_20k": te["global_match_id"].to_numpy()[:20_000]}
        rec["test_ids_sha256"] = test_ids
        rec["first_50k_ordered_sha256"] = __import__("hashlib").sha256(first["crps_50k"].astype(np.int64).tobytes()).hexdigest()[:16]
        rec["first_20k_ordered_sha256"] = __import__("hashlib").sha256(first["hdr_20k"].astype(np.int64).tobytes()).hexdigest()[:16]
        rec["first_50k_flavour_group"] = {f: int(np.isin(np.abs(te["parton_pdgId"].to_numpy()[:50_000]), ids).sum()) for f, ids in GROUPS.items()}
        gid = te["global_match_id"].to_numpy().astype(np.int64)  # UInt32 in the parquet: diff would wrap
        rec["test_rows_sorted_by_global_id"] = bool(np.all(np.diff(gid) > 0))
        rec["first_50k_global_id_spearman_vs_position"] = float(np.corrcoef(
            np.argsort(np.argsort(first["crps_50k"])), np.arange(50_000))[0, 1])
        runs_seed = [(v, d) for v in catalogue() for s, d in v["runs"].items() if s == seed]
        agree = [metrics(d).get("test_ids_sha256") == test_ids for v, d in runs_seed]
        n_test_ok = [metrics(d).get("n_test") == len(te) for v, d in runs_seed]
        rec["runs_with_same_test_set"] = f"{sum(agree)}/{len(agree)}"
        rec["runs_with_same_n_test"] = f"{sum(n_test_ok)}/{len(n_test_ok)}"
        # pileup in the training split
        nti = tr["pileup_nTrueInt"].to_numpy().astype(np.float64)
        pu = {q: float(np.quantile(nti, x)) for q, x in (("min", 0.0), ("q01", 0.01), ("q50", 0.5), ("q99", 0.99), ("max", 1.0))}
        rec["train_pileup_nTrueInt"] = pu
        for q, val in pu.items():
            numbers.add(f"DATA.pileup.seed{seed}.train.{q}", val, item="census_data", unit="nTrueInt", sources=S)
        rows_pu.append((seed, *(f"{pu[q]:.2f}" for q in ("min", "q01", "q50", "q99", "max"))))
        per_seed[seed] = rec

    write_json(OUT / "census" / "data.json", dict(
        generated_by="Experiments/run_analysis.py --item census_data", code_commit=code_commit(),
        data=rel(data), n_pairs_parquet=n_all, n_pairs_pt_window=n_window, n_pairs_used=n_used,
        n_events_used=n_events, generator_weight=gw, ranges=ranges,
        per_seed={str(k): v for k, v in per_seed.items()}))

    text = (f"- Parquet: {n_all:,} matched parton–jet pairs; parton pT in [{PT_MIN:g}, {PT_MAX:g}) GeV: "
            f"{n_window:,}; after dropping {n_window - n_used:,} rows with a matched genjet of mass ≤ 0: "
            f"**{n_used:,} pairs in {n_events:,} events** (`DATA.n_pairs.used`, `DATA.n_events.used`).\n\n")
    text += "Split sizes (by event, 80/10/10, per seed):\n\n" + _md_table(["seed", "split", "jets", "events"], rows_split)
    text += "\nFlavour of the matched parton (|pdgId|) per split, counts and group fractions:\n\n"
    text += _md_table(["seed", "split", *FLAVOURS, *(f"frac {g}" for g in GROUPS)], rows_flav)
    text += "\nPileup (`Pileup_nTrueInt`) in the training split:\n\n"
    text += _md_table(["seed", "min", "1%", "50%", "99%", "max"], rows_pu)
    text += "\nTest-set checks per seed:\n\n" + _md_table(
        ["seed", "test_ids_sha256", "runs with this test set", "runs with this n_test",
         "test rows sorted by global id?", "rank corr(global id, position), first 50k",
         "first 50k: uds / c / b / g"],
        [(s, f"`{r['test_ids_sha256']}`", r["runs_with_same_test_set"], r["runs_with_same_n_test"],
          r["test_rows_sorted_by_global_id"], f"{r['first_50k_global_id_spearman_vs_position']:+.4f}",
          " / ".join(f"{r['first_50k_flavour_group'][g]:,}" for g in GROUPS)) for s, r in per_seed.items()])
    text += (f"\nGenerator weight (`generator_weight` = NanoAOD `Generator_weight`, stored but never read by "
             f"training or evaluation): fraction negative {gw['frac_negative']:.4f}, min {gw['min']:.4g}, "
             f"median {gw['median']:.4g}, max {gw['max']:.4g} (max/median {gw['max_over_median']:.3g}); "
             f"pt_hat in [{gw['pt_hat_min']:.1f}, {gw['pt_hat_max']:.1f}] GeV.\n")
    text += (f"\nRanges: max |η_parton| {ranges['parton_abs_eta_max']:.3f}, max |η_jet| {ranges['jet_abs_eta_max']:.3f}, "
             f"max ΔR(parton, jet) {ranges['delta_R_max']:.4f}; fraction of negative parton pdgId "
             f"{ranges['frac_negative_pdgId']:.4f}; jets per event (count: events) {ranges['jets_per_event']}.\n")
    _write_md("census_data", text)


# ---------------------------------------------------------------------------
# The source record (CERN Open Data API) and the files the parquet was built from
# ---------------------------------------------------------------------------


def fetch_record(recid: int) -> dict:
    """Metadata of a CERN Open Data record, cached under census/ (one GET, no download of data files)."""
    import urllib.request

    cache = OUT / "census" / f"record_{recid}_raw.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://opendata.cern.ch/api/records/{recid}",
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            cache.write_bytes(r.read())
    meta = json.loads(cache.read_text())["metadata"]
    title = meta["title"].strip("/").split("/")
    text = json.dumps(meta.get("methodology", {}))
    gts = sorted(set(re.findall(r"--conditions\s+([A-Za-z0-9_]+)", text)))
    files = []
    for idx in meta.get("_file_indices", []):
        for f in idx.get("files", []):
            files.append(dict(filename=f.get("filename"), size=f.get("size"), number_events=f.get("number_events")))
    return dict(recid=recid, primary_dataset=title[0], processed_dataset=title[1] if len(title) > 1 else None,
                data_tier=title[2] if len(title) > 2 else None, run_period=meta.get("run_period"),
                date_created=meta.get("date_created"), distribution=meta.get("distribution"),
                conditions_in_methodology=gts, n_file_index_entries=len(files), files=files,
                pileup_premix=[dict(recid=l.get("recid"), dataset=str(l.get("title", "")).strip("/"))
                               for l in (meta.get("pileup") or {}).get("links", [])],
                collision_information=meta.get("collision_information"))


def item_record(numbers: Numbers) -> None:
    import polars as pl

    from common.settings import DATA_PATH

    rec = fetch_record(63168)
    data = REPO / DATA_PATH
    per_file = (pl.scan_parquet(data).group_by("source_file").agg(pl.len().alias("pairs"))
                .sort("source_file").collect())
    rec["parquet_source_files"] = {r["source_file"]: r["pairs"] for r in per_file.iter_rows(named=True)}
    rec["n_parquet_source_files"] = len(per_file)
    names = {f["filename"] for f in rec["files"] if f.get("filename")}
    rec["parquet_files_in_record"] = sum(1 for n in rec["parquet_source_files"] if n in names)
    write_json(OUT / "census" / "record_63168.json", rec)
    numbers.clear_item("census_record")
    S = [src(OUT / "census" / "record_63168.json", "distribution")]
    d = rec["distribution"] or {}
    numbers.add("DATA.record63168.number_events", d.get("number_events"), item="census_record", unit="events", sources=S)
    numbers.add("DATA.record63168.number_files", d.get("number_files"), item="census_record", unit="files", sources=S)
    numbers.add("DATA.record63168.size_bytes", d.get("size"), item="census_record", unit="bytes", sources=S)
    numbers.add("DATA.parquet.n_source_files", rec["n_parquet_source_files"], item="census_record", unit="files",
                sources=[src(data, "source_file (unique)")])
    ev = [f["number_events"] for f in rec["files"] if f.get("number_events")]
    text = (f"- Record 63168 (CERN Open Data API, fetched by script): dataset "
            f"`/{rec['primary_dataset']}/{rec['processed_dataset']}/{rec['data_tier']}`, run period "
            f"{', '.join(rec['run_period'] or [])}; {d.get('number_files')} files, {d.get('number_events'):,} events, "
            f"{d.get('size', 0) / 1e9:.1f} GB. Conditions (global tag) named in the record's production "
            f"configuration: {', '.join(f'`{g}`' for g in rec['conditions_in_methodology']) or 'NOT FOUND'}.\n")
    text += (f"- The parquet was built from {rec['n_parquet_source_files']} ROOT files "
             f"({rec['parquet_files_in_record']} of them named in the record's file index); events read per "
             f"file are not stored by the converter (the ROOT files are no longer on disk)"
             + (f"; the record's file index lists {sum(ev):,} events over its files" if ev else "") + ".\n")
    _write_md("census_record", text)
