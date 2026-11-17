"""
Optional Weights & Biases logging. Nothing here runs unless a W&B project is
given (``--wandb_project``); run_experiment.py passes it as an override, so it
never enters a config or the run identity hash.

Each run gets a deterministic W&B id (model, config hash, seed), so training, a
resumed training and the later evaluation all append to the same W&B run. Git
and code capture are off.
"""

import glob
import os
from pathlib import Path


def run_id(model: str, config_hash, seed: int) -> str:
    return f"{model}-{config_hash or 'nohash'}-s{seed}"


def run_name(model: str, stage: str, save_dir: str) -> str:
    """e.g. ``fm_parton2reco_seed_1_b16384`` (the seed directory carries the run tag)."""
    return f"{model}_{stage}_{Path(save_dir).name}"


def init(project, entity, model, config_hash, seed, name, config=None):
    import wandb

    return wandb.init(
        project=project,
        entity=entity,
        id=run_id(model, config_hash, seed),
        name=name,
        config=config,
        resume="allow",
        settings=wandb.Settings(disable_git=True, save_code=False),
    )


def _flatten(d: dict, prefix: str = ""):
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from _flatten(v, key)
        else:
            yield key, v


def log_eval(project, entity, model, config_hash, seed, name, metrics: dict, fig_dir=None) -> None:
    """Attach a finished evaluation to the run: every scalar of metrics.json as summary, figures as images."""
    import wandb

    run = init(project, entity, model, config_hash, seed, name)
    run.summary.update(
        {
            f"eval/{k}": v
            for k, v in _flatten(metrics)
            if isinstance(v, (bool, int, float, str))
        }
    )
    if fig_dir and os.path.isdir(fig_dir):
        images = {
            f"figures/{Path(p).stem}": wandb.Image(p)
            for p in sorted(glob.glob(os.path.join(fig_dir, "*.png")))
        }
        if images:
            run.log(images)
    run.finish()
