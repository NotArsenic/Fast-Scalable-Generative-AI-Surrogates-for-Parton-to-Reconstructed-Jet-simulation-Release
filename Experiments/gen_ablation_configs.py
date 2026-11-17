"""
Write ablation configs: a copy of a model's baseline config with one key changed.

    python Experiments/gen_ablation_configs.py --model mdn --param width --values 256 1024
    python Experiments/gen_ablation_configs.py --model fm --param conditioner_blocks \
        --values '["kinematics"]' '["kinematics","pileup"]'

Multi-key deltas (several keys at once, explicit save_root/run_tag/output):

    python Experiments/gen_ablation_configs.py --model fm --set batch_size=16384 lr=0.0006 \
        --save_root baseline --run_tag b16384 \
        --out Experiments/configs/baseline/fm_parton2reco_b16384.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))

from common import paths as _paths  # noqa: E402

MODEL_ONLY_PARAMS = {
    "n_components": "mdn",
    "lambda_calib": "mdn",
    "n_steps": "fm",
    "solver": "fm",
}
RESERVED = ("model", "stage", "seeds", "save_root", "run_tag")


def tag(value) -> str:
    if isinstance(value, list):
        return "+".join(str(x) for x in value)
    return str(value).replace(".", "p").replace("-", "m")


def _check_param(baseline: dict, param: str, value) -> None:
    if param in RESERVED:
        raise ValueError(f"cannot sweep {param!r}")
    owner = MODEL_ONLY_PARAMS.get(param)
    if owner is not None and owner != baseline["model"]:
        raise ValueError(f"{param!r} is a {owner}-only parameter")
    if param == "conditioner_blocks":
        if not isinstance(value, list) or "kinematics" not in value:
            raise ValueError(
                "conditioner_blocks must be a JSON list that contains 'kinematics'"
            )
        if "continuous" in value:
            raise ValueError(
                "use the fine-grained block names; 'continuous' is retired"
            )


def build_ablation_config(baseline: dict, param: str, value, seeds=(1, 2, 3)) -> dict:
    _check_param(baseline, param, value)
    cfg = dict(baseline)
    cfg[param] = value
    cfg["seeds"] = list(seeds)
    cfg["save_root"] = "ablation"
    cfg["run_tag"] = f"{param}{tag(value)}"
    return cfg


def build_delta_config(
    baseline: dict, updates: dict, save_root: str, run_tag: str, seeds=(1, 2, 3)
) -> dict:
    """The baseline config with several keys changed at once."""
    for param, value in updates.items():
        _check_param(baseline, param, value)
    cfg = dict(baseline)
    cfg.update(updates)
    cfg["seeds"] = list(seeds)
    cfg["save_root"] = save_root
    cfg["run_tag"] = run_tag
    return cfg


def _parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=["mdn", "fm"], required=True)
    ap.add_argument("--stage", default="parton2reco")
    ap.add_argument("--param")
    ap.add_argument("--values", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", dest="updates")
    ap.add_argument("--save_root")
    ap.add_argument("--run_tag")
    ap.add_argument("--out", help="repo-relative output path for --set")
    args = ap.parse_args(argv)

    baseline = json.loads(
        (_paths.CONFIGS / f"{args.model}_{args.stage}.json").read_text()
    )

    if args.updates:
        if args.param or args.values or not (args.save_root and args.run_tag and args.out):
            ap.error("--set needs --save_root, --run_tag and --out, and excludes --param/--values")
        updates = {}
        for kv in args.updates:
            key, _, raw = kv.partition("=")
            updates[key] = _parse_value(raw)
        cfg = build_delta_config(baseline, updates, args.save_root, args.run_tag, args.seeds)
        path = Path(args.out)
        if path.is_absolute():
            ap.error("--out must be repo-relative")
        path = _paths.REPO_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"[gen_ablation] wrote {_paths.rel(path)}")
        return

    if not (args.param and args.values):
        ap.error("give --param and --values (or --set for a multi-key delta)")
    out_dir = _paths.CONFIGS / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for raw in args.values:
        value = _parse_value(raw)
        cfg = build_ablation_config(baseline, args.param, value, args.seeds)
        path = out_dir / f"{args.model}_{args.stage}_{args.param}_{tag(value)}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"[gen_ablation] wrote {_paths.rel(path)}")


if __name__ == "__main__":
    main()
