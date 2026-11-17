"""
Re-paired fraction and relative transport cost of every CFM coupling config,
measured post hoc on real training batches (no training, no checkpoints).

A coupling depends only on the noise, the targets and the conditioner, never on
the network, so these are the quantities training logs per epoch
(losses.json repaired_frac_history; transport_cost_history is the absolute
cost), measured the same way for every coupling. That fills in the runs trained
before re-pairing was logged (minibatch OT, p_T^parton-binned OT). Every config
sees the same batches and the same noise draws: seed-1 split, batch 16384,
x0 ~ N(mean, SD) of the train targets as in training.

    python Experiments/coupling_stats.py [--n_batches 6] [--force]

Writes Results/coupling_stats.json, one row per config (baseline/fm_* and
coupling/*, coupling_cot/*), with its effective coupling settings (which is how
Experiments/compare_variants.py matches rows to variants, so a backbone run
with the same coupling gets the same row): the re-paired fraction (rows whose x0 moved) and
the transport cost relative to independent pairing (cost / identity-pairing
cost on the same batch; the cost is the noise-target term only, without the
conditional-OT beta term). Among the re-paired rows it also reports who the
noise came from: the fraction whose partner row (the row the x0 was drawn for)
is of another flavour group (uds, c, b, g) and the mean |delta ln pT^parton|
between the row and its partner; ``random_partner`` gives both for a uniformly
random partner in the same batch. Configs already measured with the same config
hash and batch settings are kept.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Surrogates" / "CFM"))
sys.path.insert(0, str(REPO / "Experiments"))

from common import paths as _paths  # noqa: E402
from common.provenance import write_json  # noqa: E402
from common.settings import DATA_PATH  # noqa: E402
from compare_variants import BASELINES, CONFIGS, _configs, coupling_label  # noqa: E402
from coupling import COUPLING_DEFAULTS, FLAVOUR_GROUPS, Coupler  # noqa: E402
from run_experiment import identity_hash, resolve_config  # noqa: E402

OUT = _paths.RESULTS / "coupling_stats.json"


def coupling_configs() -> list:
    return [BASELINES["fm"]] + _configs(CONFIGS / "coupling", "fm") + _configs(CONFIGS / "coupling_cot", "fm")


def partner_of(x0: torch.Tensor, x0_new: torch.Tensor) -> np.ndarray:
    """perm with x0_new[i] == x0[perm[i]]: the row each row's noise was drawn for."""
    index = {row.tobytes(): i for i, row in enumerate(x0.numpy())}
    return np.fromiter((index[row.tobytes()] for row in x0_new.numpy()), dtype=np.int64, count=len(x0_new))


def flavour_group(c: torch.Tensor, cond_names: list) -> np.ndarray:
    ids = np.full(len(c), -1)
    for g, cols in enumerate(FLAVOUR_GROUPS.values()):
        ids[c[:, [cond_names.index(n) for n in cols]].sum(dim=1).numpy() > 0.5] = g
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.environ.get("DATA", str(DATA_PATH)))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_batches", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=16384)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    batch_settings = dict(seed=args.seed, n_batches=args.n_batches, batch_size=args.batch_size)

    todo, kept = [], []
    old = json.loads(OUT.read_text()) if OUT.exists() and not args.force else {}
    old_rows = {r["config"]: r for r in old.get("rows", [])} if old.get("batches") == batch_settings else {}
    for cfg_path in coupling_configs():
        model, stage, _seeds, merged = resolve_config(cfg_path, data=os.environ.get("DATA"))
        h = identity_hash(merged, model, stage)
        prev = old_rows.get(_paths.rel(cfg_path))
        if prev is not None and prev["config_hash"] == h and "repaired_cross_flavour_frac" in prev:
            kept.append(prev)
        else:
            todo.append((cfg_path, merged, h))
    if not todo:
        print(f"[coupling_stats] {_paths.rel(OUT)}: every config up to date")
        return

    from common.dataset import prepare_datasets

    datasets, stats, _ = prepare_datasets(args.data, seed=args.seed)
    X, Y = datasets["train"].X, datasets["train"].y
    loc, scale = Y.mean(dim=0), Y.std(dim=0)  # train.py's noise prior
    g = torch.Generator().manual_seed(0)
    batches = []
    for _ in range(args.n_batches):
        idx = torch.randperm(len(X), generator=g)[: args.batch_size]
        batches.append((idx, loc + scale * torch.randn(len(idx), Y.shape[1], generator=g)))

    cond_names = list(stats["cond_names"])
    log_pt_std = float(stats["log_pt_std"])  # column 0 is z-scored ln pT: |dz| * std = |d ln pT|
    groups = [flavour_group(X[idx], cond_names) for idx, _ in batches]
    log_pt = [X[idx][:, 0].numpy().astype(np.float64) * log_pt_std for idx, _ in batches]
    # a uniformly random partner in the same batch (what an uninformed re-pairing would do)
    rng = np.random.default_rng(0)
    rand_cross, rand_dlogpt = [], []
    for grp, lpt in zip(groups, log_pt):
        j = rng.permutation(len(grp))
        moved = j != np.arange(len(grp))
        rand_cross.append(float(np.mean(grp[j][moved] != grp[moved])))
        rand_dlogpt.append(float(np.mean(np.abs(lpt[j][moved] - lpt[moved]))))

    rows = list(kept)
    for cfg_path, merged, h in todo:
        coupler = Coupler(merged, scale, stats)
        settings = dict(coupler.settings)  # resolved (default pT edges filled in), as training records them
        repaired, cost_rel, cross, dlogpt = [], [], [], []
        for (idx, x0), grp, lpt in zip(batches, groups, log_pt):
            x0_new, info = coupler(x0, Y[idx], X[idx])
            if info is None:  # independent coupling: the identity pairing
                repaired.append(0.0)
                cost_rel.append(1.0)
                continue
            repaired.append(info["repaired_frac"])
            cost_rel.append(info["cost"] / info["cost_identity"])
            partner = partner_of(x0, x0_new)
            moved = partner != np.arange(len(partner))
            if moved.any():
                cross.append(float(np.mean(grp[partner][moved] != grp[moved])))
                dlogpt.append(float(np.mean(np.abs(lpt[partner][moved] - lpt[moved]))))

        def _mean_sd(v):
            return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (None, None)

        row = dict(
            config=_paths.rel(cfg_path), config_hash=h, label=coupling_label(settings), settings=settings,
            repaired_frac=float(np.mean(repaired)), repaired_frac_sd=float(np.std(repaired, ddof=1)),
            cost_rel_independent=float(np.mean(cost_rel)), cost_rel_independent_sd=float(np.std(cost_rel, ddof=1)),
            repaired_cross_flavour_frac=_mean_sd(cross)[0], repaired_cross_flavour_frac_sd=_mean_sd(cross)[1],
            repaired_mean_abs_dlogpt=_mean_sd(dlogpt)[0], repaired_mean_abs_dlogpt_sd=_mean_sd(dlogpt)[1],
        )
        rows.append(row)
        print(f"[coupling_stats] {row['label']:<28} re-paired {row['repaired_frac']:.4f}"
              f"  cost / independent {row['cost_rel_independent']:.4f}", flush=True)

    order = [_paths.rel(p) for p in coupling_configs()]
    rows.sort(key=lambda r: order.index(r["config"]) if r["config"] in order else len(order))
    write_json(OUT, dict(
        generated_by="Experiments/coupling_stats.py",
        batches=batch_settings,
        note="post hoc on real training batches; SDs are over batches, not seeds",
        coupling_defaults=COUPLING_DEFAULTS,  # an option a run's model_settings lacks has this value
        random_partner=dict(cross_flavour_frac=float(np.mean(rand_cross)),
                            mean_abs_dlogpt=float(np.mean(rand_dlogpt))),
        rows=rows,
    ))
    print(f"[coupling_stats] wrote {_paths.rel(OUT)}")


if __name__ == "__main__":
    main()
