"""
Per-sample generation time (seed-1 checkpoints, no training). Each checkpoint is
timed in its own process.

MLPs: the CFM MLP at 5, 10, 25, 50 and 100 midpoint steps and the MDN MLP, on the
GPU at batch sizes 1024-65536 and on the CPU (8 threads) at batch 4096.
Backbones: every CFM backbone at 10 and 100 steps and every MDN backbone, on the
GPU at batch 4096. GPU: 5 warm-up calls, then the median of 20 timed calls
(torch.cuda.synchronize around each); CPU: 1 warm-up call, the median of 3.
The conditioners are the first 65,536 seed-1 test jets, written once by the
driver (Results/timing/test_conditioners_seed1.npy), so no worker loads the data.
Time only on a quiet machine: the GPU's other compute processes are recorded.

    python Experiments/time_sampling.py [--steps N ...]

Writes Results/timing/{timing.json, timing.md}.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Surrogates"))
sys.path.insert(0, str(REPO / "Experiments"))

PY = sys.executable
GPU_BATCHES = (1024, 4096, 16384, 65536)
CPU_BATCH, CPU_THREADS = 4096, 8
STEPS = (5, 10, 25, 50, 100)
BACKBONE_STEPS, BACKBONE_BATCH = (10, 100), 4096
SUBDIR = {"fm": "CFM", "mdn": "MDN"}


# ---------------------------------------------------------------------------
# Worker: one model family per process
# ---------------------------------------------------------------------------


def _median_us_per_sample(fn, batch, n_warmup, n_timed, cuda):
    import torch

    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        times = []
        for _ in range(n_timed):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e6 / batch


def worker(model_key, checkpoint, conditioners, steps, gpu_batches, cpu, out):
    sys.path.insert(0, str(REPO / "Surrogates" / SUBDIR[model_key]))
    import numpy as np
    import torch
    from inference import load_checkpoint

    from common.precision import enforce_fp32
    from common.provenance import checkpoint_sha256, write_json

    enforce_fp32()
    torch.manual_seed(0)
    X_all = torch.from_numpy(np.load(conditioners))  # real conditioners, first test jets
    rows = []
    for device in ("cuda", "cpu"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        if device == "cpu":
            if not cpu:
                continue
            torch.set_num_threads(CPU_THREADS)
        model, _, _ = load_checkpoint(checkpoint, device)
        batches = gpu_batches if device == "cuda" else (CPU_BATCH,)
        n_warmup, n_timed = (5, 20) if device == "cuda" else (1, 3)
        for batch in batches:
            # Tile the real conditioners when there are fewer than the batch.
            X = X_all[torch.arange(batch) % len(X_all)].to(device)
            if model_key == "fm":
                from inference import midpoint_integrate

                for n in steps:
                    def fn(n=n):
                        x0 = model.noise_loc + model.noise_scale * torch.randn(batch, 4, device=device)
                        return midpoint_integrate(model, x0, X, n)

                    us = _median_us_per_sample(fn, batch, n_warmup, n_timed, device == "cuda")
                    rows.append(dict(device=device, batch=batch, n_steps=n, us_per_sample=us))
                    print(f"[time_sampling] fm {device} batch={batch} n_steps={n}: {us:.3f} us/sample", flush=True)
            else:
                us = _median_us_per_sample(lambda: model.sample(X, n_samples=1), batch,
                                           n_warmup, n_timed, device == "cuda")
                rows.append(dict(device=device, batch=batch, us_per_sample=us))
                print(f"[time_sampling] mdn {device} batch={batch}: {us:.3f} us/sample", flush=True)
    write_json(out, dict(
        model=model_key,
        checkpoint=str(Path(checkpoint)),
        checkpoint_sha256=checkpoint_sha256(checkpoint),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu_threads=CPU_THREADS,
        rows=rows,
    ))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _gpu_other_processes() -> int:
    """GPU processes holding more than 256 MiB (desktop apps hold ~50-100 MiB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return len([m for m in out.split() if m.strip().isdigit() and int(m) > 256])
    except (OSError, subprocess.CalledProcessError):
        return -1


def _conditioners(path: Path, seed: int) -> None:
    """The first max(GPU_BATCHES) test conditioners of the seed's split (the lean loader of
    Experiments/analysis, identical to prepare_datasets'), written once."""
    if path.exists():
        return
    import gc

    import numpy as np
    from analysis.common import arrays

    X = np.ascontiguousarray(arrays(seed)["X"]["test"][: max(GPU_BATCHES)])
    arrays.cache_clear()
    gc.collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, X)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, nargs="+", default=list(STEPS), help="CFM MLP midpoint steps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--worker", choices=tuple(SUBDIR))
    ap.add_argument("--checkpoint")
    ap.add_argument("--conditioners")
    ap.add_argument("--gpu_batches", type=int, nargs="+", default=list(GPU_BATCHES))
    ap.add_argument("--no_cpu", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.worker:
        worker(args.worker, args.checkpoint, args.conditioners, args.steps, args.gpu_batches,
               not args.no_cpu, args.out)
        return

    from common import paths as _paths
    from common.provenance import write_json
    from analysis.common import catalogue

    busy = _gpu_other_processes()
    if busy:
        print(f"[time_sampling] WARNING: {busy} other GPU compute process(es) running; timings are not clean")
    out_dir = _paths.RESULTS / "timing"
    cond = out_dir / f"test_conditioners_seed{args.seed}.npy"
    _conditioners(cond, args.seed)

    def run(key, run_dir, out, extra):
        cmd = [PY, "Experiments/time_sampling.py", "--worker", key,
               "--checkpoint", _paths.rel(run_dir / "best_model.pt"), "--conditioners", _paths.rel(cond),
               "--out", _paths.rel(out), *extra]
        print(f"[time_sampling] $ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
        return json.loads(out.read_text())

    variants = [v for v in catalogue() if v["study"] in ("backbone_cfm", "backbone_mdn") and args.seed in v["runs"]]
    results, backbones = {}, []
    for v in variants:
        if not v["is_baseline"]:
            continue
        key = v["family"]
        results[key] = run(key, v["runs"][args.seed], out_dir / f"{key}_raw.json", ["--steps", *map(str, args.steps)])
    for v in variants:
        if v["is_baseline"]:
            continue
        key = v["family"]
        r = run(key, v["runs"][args.seed], out_dir / f"{key}_{v['config_hash']}_raw.json",
                ["--steps", *map(str, BACKBONE_STEPS), "--gpu_batches", str(BACKBONE_BATCH), "--no_cpu"])
        backbones.append(dict(family=key, label=v["label"], display=v["md"], config=v["config"],
                              config_hash=v["config_hash"], **r))

    write_json(out_dir / "timing.json", dict(
        generated_by="Experiments/time_sampling.py", seed=args.seed, conditioners=_paths.rel(cond),
        cfm_steps=args.steps, backbone_steps=list(BACKBONE_STEPS), backbone_batch=BACKBONE_BATCH,
        other_gpu_processes_at_start=busy, fm=results["fm"], mdn=results["mdn"], backbones=backbones,
    ))
    md = ["# Per-sample generation time", "",
          f"Seed-{args.seed} checkpoints; median over timed calls. GPU: {results['fm']['gpu']}; "
          f"CPU: {CPU_THREADS} threads. Other GPU processes at start: {busy}.", "",
          "## CFM MLP vs MDN MLP", "",
          "| device | batch | CFM steps | NFE | CFM [µs/sample] | MDN [µs/sample] | CFM / MDN |",
          "|---|---|---|---|---|---|---|"]
    mdn = {(r["device"], r["batch"]): r["us_per_sample"] for r in results["mdn"]["rows"]}
    for r in results["fm"]["rows"]:
        m = mdn[(r["device"], r["batch"])]
        md.append(f"| {r['device']} | {r['batch']} | {r['n_steps']} | {2 * r['n_steps']} | {r['us_per_sample']:.3g} | {m:.3g} | "
                  f"{r['us_per_sample'] / m:.0f}× |")
    md += ["", f"## Backbones (GPU, batch {BACKBONE_BATCH})", "",
           "| model | backbone | CFM steps | NFE | µs/sample | / MLP |", "|---|---|---|---|---|---|"]
    mlp = {(key, r.get("n_steps")): r["us_per_sample"] for key in ("fm", "mdn") for r in results[key]["rows"]
           if r["device"] == "cuda" and r["batch"] == BACKBONE_BATCH}
    for b in backbones:
        for r in b["rows"]:
            base = mlp[(b["family"], r.get("n_steps"))]
            steps = r.get("n_steps")
            md.append(f"| {SUBDIR[b['family']]} | {b['display']} | {steps or '—'} | {2 * steps if steps else '—'} | "
                      f"{r['us_per_sample']:.3g} | {r['us_per_sample'] / base:.2f} |")
    (out_dir / "timing.md").write_text("\n".join(md) + "\n")
    print(f"[time_sampling] wrote {_paths.rel(out_dir)}")


if __name__ == "__main__":
    main()
