"""Fixed seed offsets, so evaluating or dumping a checkpoint is repeatable."""

import torch

EVAL_SINGLE = 1000  # single-sample draws (KL, W1)
EVAL_MULTI = 2000  # multi-sample CRPS ensemble
EVAL_HDR = 3000  # HDR-rank sampling
DUMP = 4000  # per-event dump sampling
EVAL_HEP = 5000  # FPD / KPD / classifier-AUC (common.hep_metrics)
EVAL_EXTRAP = 6000  # out-of-range p_T^parton draws ({CFM,MDN}/eval_extrapolation.py)


def seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
