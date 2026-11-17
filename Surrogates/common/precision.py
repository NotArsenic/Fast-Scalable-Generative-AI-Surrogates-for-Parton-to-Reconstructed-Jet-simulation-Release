"""
Training and evaluation run in strict FP32: no AMP, no bf16 and no TF32.

PyTorch already defaults to full-precision matmuls; this makes it explicit and
independent of the library defaults.
"""

import torch

FP32_SETTINGS = {"precision": "fp32", "tf32": False, "amp": False}


def enforce_fp32() -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return dict(FP32_SETTINGS)
