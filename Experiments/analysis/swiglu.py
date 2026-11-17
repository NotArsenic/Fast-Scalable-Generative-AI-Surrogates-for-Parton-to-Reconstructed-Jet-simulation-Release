"""
The CFM SwiGLU without LayerNorm (did not train).

plateau: its training/validation loss against the analytic loss of predicting the
mean velocity. With x0 ~ N(mu, sigma^2) (mu, sigma = training-target mean and SD)
the best constant prediction of x1 - x0 is E[x1 - x0] = mean(y) - mu (= 0 on the
training split), and the flow-matching loss (MSE averaged over the 4 dimensions)
of that constant is (1/4) sum_d [ E(y_d - mu_d)^2 + sigma_d^2 ].
init: forward passes at initialisation (Surrogates/CFM/init_diagnostic.py, one
process per seed): hidden-state RMS and its input-dependent part after every unit.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from .common import OUT, REPO, SEEDS, Numbers, arrays, catalogue, losses, rel, src, write_json
from .tables import write_table

D = OUT / "swiglu"


def item_swiglu(numbers: Numbers) -> None:
    import torch

    numbers.clear_item("swiglu")
    v = next(v for v in catalogue() if v["study"] == "backbone_cfm_untrained")
    plateau = {}
    for s, d in sorted(v["runs"].items()):
        a = arrays(s)
        ytr = a["y"]["train"].astype(np.float64)
        yva = a["y"]["val"].astype(np.float64)
        mu = ytr.mean(axis=0)
        sigma = torch.from_numpy(a["y"]["train"]).std(dim=0).double().numpy()  # train.py: torch std (ddof 1)
        L0_train = float(np.mean(((ytr - mu) ** 2).mean(axis=0) + sigma ** 2))
        L0_val = float(np.mean(((yva - mu) ** 2).mean(axis=0) + sigma ** 2))
        L = losses(d)
        plateau[s] = dict(run_dir=rel(d), train_last10=float(np.mean(L["train_losses"][-10:])),
                          val_last10=float(np.mean(L["val_losses"][-10:])), val_min=float(min(L["val_losses"])),
                          val_max=float(max(L["val_losses"])), analytic_train=L0_train, analytic_val=L0_val)
        # one training batch for the init diagnostic
        g = np.random.default_rng(s)
        idx = g.choice(len(ytr), size=16384, replace=False)
        D.mkdir(parents=True, exist_ok=True)
        np.savez(D / f"batch_seed{s}.npz", X=a["X"]["train"][idx], y=a["y"]["train"][idx],
                 loc=mu.astype(np.float32), scale=sigma.astype(np.float32))
        subprocess.run([sys.executable, "Surrogates/CFM/init_diagnostic.py", "--batch", rel(D / f"batch_seed{s}.npz"),
                        "--seed", str(s), "--width", str(v["merged"]["width"]), "--out", rel(D / f"init_seed{s}.json")],
                       cwd=REPO, check=True)
    import json

    init = {s: json.loads((D / f"init_seed{s}.json").read_text()) for s in SEEDS}
    write_json(D / "plateau.json", dict(per_seed={str(k): x for k, x in plateau.items()}))
    for key in ("train_last10", "val_last10", "analytic_train", "analytic_val"):
        vals = {s: plateau[s][key] for s in SEEDS}
        numbers.add(f"SWIGLU.plateau.{key}", float(np.mean(list(vals.values()))), sd=float(np.std(list(vals.values()), ddof=1)),
                    n_seeds=3, per_seed=vals, item="swiglu", unit="FM loss (MSE per dimension)",
                    sources=[src(D / "plateau.json", f"per_seed.<s>.{key}")])
    # shrink factors of the input-dependent part per unit
    rows = []
    kinds = ("swiglu_no_ln", "swiglu_ln_head", "swiglu_ln_every_unit", "mlp")
    for kind in kinds:
        n_units = len([u for u in init[1]["variants"][kind]["units"] if isinstance(u["unit"], int)])
        for k in range(n_units):
            rid = [init[s]["variants"][kind]["units"][k]["rms_input_dependent"] for s in SEEDS]
            rb = [init[s]["variants"][kind]["units"][k]["rms_batch_mean"] for s in SEEDS]
            shrink = ([init[s]["variants"][kind]["units"][k - 1]["rms_input_dependent"] /
                       init[s]["variants"][kind]["units"][k]["rms_input_dependent"] for s in SEEDS] if k else None)
            numbers.add(f"SWIGLU.init.{kind}.unit{k}.rms_input_dependent", float(np.mean(rid)), item="swiglu",
                        per_seed=dict(zip(SEEDS, rid)), n_seeds=3, unit="hidden-state units",
                        sources=[src(D / f"init_seed{s}.json", f"variants.{kind}.units[{k}].rms_input_dependent") for s in SEEDS])
            if shrink:
                numbers.add(f"SWIGLU.init.{kind}.unit{k}.shrink", float(np.exp(np.mean(np.log(shrink)))), item="swiglu",
                            per_seed=dict(zip(SEEDS, shrink)), n_seeds=3, unit="factor (previous / this unit)",
                            sources=[src(D / f"init_seed{s}.json", f"variants.{kind}.units[{k}]") for s in SEEDS],
                            note="geometric mean over seeds of rms_input_dependent(unit k-1) / rms_input_dependent(unit k)")
            rows.append([kind, k, f"{np.mean(rid):.3g}", f"{np.mean(rb):.3g}",
                         "—" if not shrink else f"{np.exp(np.mean(np.log(shrink))):.3g}"])
        extra = [u for u in init[1]["variants"][kind]["units"] if not isinstance(u["unit"], int)]
        for u in extra:
            rid = [next(x for x in init[s]["variants"][kind]["units"] if x["unit"] == u["unit"])["rms_input_dependent"] for s in SEEDS]
            rb = [next(x for x in init[s]["variants"][kind]["units"] if x["unit"] == u["unit"])["rms_batch_mean"] for s in SEEDS]
            rows.append([kind, u["unit"], f"{np.mean(rid):.3g}", f"{np.mean(rb):.3g}", "—"])
    write_table("SWIGLU_init", "Hidden-state scale at initialisation (forward passes only)",
                ["variant", "unit", "RMS input-dependent", "RMS batch-mean pattern", "shrink vs previous unit"],
                ["Variant", "unit", "RMS input-dep.", "RMS batch mean", "shrink"], rows, rows,
                ["One training batch of 16,384 jets per seed (x_t at uniform t, noise from the training prior); nets "
                 "built right after torch.manual_seed(seed) as in train.py, i.e. the runs' initial weights; no "
                 "optimiser step. Unit 0 = the concatenated input (x_t, time embedding, conditioner). Input-dependent "
                 "part = RMS over features of the spread across the batch; batch-mean pattern = RMS of the batch mean. "
                 "Values are means over seeds 1–3; shrink = geometric mean over seeds.",
                 "swiglu_ln_head: the un-normalised SwiGLU with one parameter-free LayerNorm before the head (not a "
                 "trained variant; the last row is after that LayerNorm)."])
    _figure(init)


def _figure(init: dict) -> None:
    import compare_variants as cv

    from .figstyle import plt, save

    p = plt()
    fig, ax = p.subplots(figsize=(4.6, 3.0))
    labels = {"swiglu_no_ln": ("SwiGLU, no LN", cv.COLORS["SwiGLU"], "--"),
              "swiglu_ln_every_unit": ("SwiGLU + LN after every unit", cv.COLORS["SwiGLU + LN"], "-"),
              "mlp": ("MLP", cv.COLORS["MLP"], "-")}
    data = {}
    for kind, (lab, color, ls) in labels.items():
        for i, s in enumerate(SEEDS):
            u = [x for x in init[s]["variants"][kind]["units"] if isinstance(x["unit"], int)]
            ax.semilogy([x["unit"] for x in u], [x["rms_input_dependent"] for x in u], ls, color=color, lw=1.4,
                        marker="o", ms=3.5, mec="white", mew=0.6, label=lab if i == 0 else None)
            data.setdefault(kind, {})[f"seed{s}"] = [x["rms_input_dependent"] for x in u]
        if kind == "swiglu_no_ln":
            ub = [x for x in init[SEEDS[0]]["variants"][kind]["units"] if isinstance(x["unit"], int)]
            ax.semilogy([x["unit"] for x in ub], [x["rms_batch_mean"] for x in ub], ":", color=color, lw=1.2,
                        label="SwiGLU, no LN: batch-mean pattern")
    ax.set_xlabel("unit (0 = input)")
    ax.set_ylabel("RMS of the input-dependent part")
    ax.legend(loc="lower left", fontsize=6.5)
    save(fig, "A2_swiglu_init", data, "python Experiments/run_analysis.py --item swiglu")
    p.close(fig)
