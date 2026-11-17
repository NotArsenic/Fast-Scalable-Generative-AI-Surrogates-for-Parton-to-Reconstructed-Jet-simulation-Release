#!/usr/bin/env bash
# Pipeline driver: trains and evaluates every run, then builds the comparison
# tables and figures. Safe to re-run after any interruption: finished runs are
# skipped (run registry), interrupted training resumes from last.pt, and a run
# whose training finished but whose evaluation did not is evaluated only.
#
#   WANDB_PROJECT=hep-surrogates bash Scripts/run_all.sh
#   PHASES="baselines" SEEDS="1" SMOKE=1 bash Scripts/run_all.sh
#
# Phases:
#   baselines    train + evaluate the MDN / CFM baselines (plain MLP, independent
#                coupling; batch 16384, lr 6e-4)
#   couplings    every config in Experiments/configs/coupling/ (CFM OT couplings)
#   cot          the conditional-OT beta sweep in Experiments/configs/coupling_cot/:
#                seed 1 for every beta, then the remaining SEEDS for the beta
#                Experiments/select_cot_beta.py picks
#   backbones    every config in Experiments/configs/backbone/ (CFM/MDN backbones)
#   backbone_ot  every config in Experiments/configs/backbone_ot/ (opt-in: the
#                backbone grid crossed with the best OT coupling; generate those
#                configs first with
#                'Scripts/gen_configs.sh --best_ot <minibatch_ot|ptbinned_ot>')
#   solver_steps CRPS/floor and W1 against midpoint steps for every CFM coupling
#                run (Experiments/solver_sweep.py; existing checkpoints)
#   timing       per-sample generation time, CFM MLP vs MDN MLP
#                (Experiments/time_sampling.py; needs a quiet GPU)
#   hdr          HDR calibration of both MLPs at the same n and M
#                (Experiments/hdr_matched.py)
#   tables       re-pairing / transport cost of every coupling (Experiments/coupling_stats.py,
#                post hoc, skips configs already measured), then the comparison tables and
#                figures (Experiments/compare_variants.py)
#                from the finished runs, into Results/variants/
#
# Default phases: baselines couplings cot backbones solver_steps timing hdr tables. backbone_ot is opt-in
# only (PHASES="... backbone_ot"), since it depends on the coupling study's
# result and its configs are not generated or committed by default.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PY="${PY:-python}"
PHASES="${PHASES:-baselines couplings cot backbones solver_steps timing hdr tables}"
SEEDS="${SEEDS:-1 2 3}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  export SMOKE=1
  export ARTIFACT_ROOT="${ARTIFACT_ROOT:-Smoke/run}"
  export DATA="${DATA:-Smoke/Data/dataset/smoke.parquet}"
else
  export DATA="${DATA:-Data/dataset/PJ_dataset_qcd_flat_15to7000.parquet}"
fi

# Overrides that never change a run's identity hash (wandb_* and num_workers).
OVERRIDES=()
[[ -n "${NUM_WORKERS:-}" ]] && OVERRIDES+=("num_workers=${NUM_WORKERS}")
[[ -n "${WANDB_PROJECT:-}" ]] && OVERRIDES+=("wandb_project=${WANDB_PROJECT}")
[[ -n "${WANDB_ENTITY:-}" ]] && OVERRIDES+=("wandb_entity=${WANDB_ENTITY}")
OVERRIDE_ARGS=()
(( ${#OVERRIDES[@]} )) && OVERRIDE_ARGS=(--override "${OVERRIDES[@]}")

have() { [[ " ${PHASES} " == *" $1 "* ]]; }
say()  { printf '\n[run_all %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
run()  { printf '[run_all] $ %s\n' "$*"; "$@"; }
experiment() {
  run "$PY" Experiments/run_experiment.py "$1" --seeds $SEEDS ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}
}

[[ -f "$DATA" ]] || { echo "[run_all] data not found: $DATA" >&2; exit 1; }

if have baselines; then
  say "baselines: MDN / CFM, plain MLP, independent coupling"
  for cfg in Experiments/configs/baseline/*.json; do
    experiment "$cfg"
  done
fi

if have couplings; then
  say "couplings: CFM coupling study (independent baseline vs. OT variants)"
  for cfg in Experiments/configs/coupling/*.json; do
    experiment "$cfg"
  done
fi

if have cot; then
  say "cot: conditional-OT beta sweep at seed 1, then the other seeds for the chosen beta"
  for cfg in Experiments/configs/coupling_cot/*.json; do
    run "$PY" Experiments/run_experiment.py "$cfg" --seeds 1 ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}
  done
  EXTRA_SEEDS=()
  for s in $SEEDS; do [[ "$s" != 1 ]] && EXTRA_SEEDS+=("$s"); done
  if (( ${#EXTRA_SEEDS[@]} )); then
    chosen="$("$PY" Experiments/select_cot_beta.py | tee /dev/stderr | tail -n 1)"
    say "cot: chosen $chosen"
    run "$PY" Experiments/run_experiment.py "$chosen" --seeds "${EXTRA_SEEDS[@]}" ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}
  fi
fi

if have backbones; then
  say "backbones: CFM / MDN backbone study"
  for cfg in Experiments/configs/backbone/*.json; do
    experiment "$cfg"
  done
fi

if have backbone_ot; then
  say "backbone_ot: backbone grid x best OT coupling"
  shopt -s nullglob
  ot_cfgs=(Experiments/configs/backbone_ot/*.json)
  shopt -u nullglob
  if (( ${#ot_cfgs[@]} == 0 )); then
    echo "[run_all] no configs under Experiments/configs/backbone_ot/; generate them first with 'Scripts/gen_configs.sh --best_ot <minibatch_ot|ptbinned_ot>'"
  else
    for cfg in "${ot_cfgs[@]}"; do
      experiment "$cfg"
    done
  fi
fi

if have solver_steps; then
  say "solver_steps: CRPS/floor and W1 against midpoint steps (CFM couplings)"
  run "$PY" Experiments/solver_sweep.py --seeds $SEEDS
fi

if have timing; then
  say "timing: per-sample generation time, CFM MLP vs MDN MLP"
  run "$PY" Experiments/time_sampling.py
fi

if have hdr; then
  say "hdr: HDR calibration of both MLPs at the same n and M"
  run "$PY" Experiments/hdr_matched.py --seeds $SEEDS
fi

if have tables; then
  say "tables: comparison tables and figures"
  run "$PY" Experiments/coupling_stats.py
  run "$PY" Experiments/compare_variants.py
fi

say "done"
