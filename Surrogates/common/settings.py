"""
Every constant the pipeline's analysis and evaluation depend on, in one place.
"""

import os

import numpy as np

SMOKE = os.environ.get("SMOKE", "0") == "1"

PT_MIN = 50.0
PT_MAX = 1000.0
N_PT_BINS = 14
PT_EDGES = np.logspace(np.log10(PT_MIN), np.log10(PT_MAX), N_PT_BINS + 1)
K_LADDER = (5, 10, 20, 50, 100)
CONES = (0.20, 0.15, 0.10)
SEEDS = (1, 2, 3)
DATA_PATH = os.environ.get("DATA", "Data/dataset/PJ_dataset_qcd_flat_15to7000.parquet")

CRPS_EVAL_EVENTS = 50_000  # main.py: multi-sample CRPS on the first N test events
FLOOR_ESTIMATOR = "gini_exact_all_pairs"

# FPD / KPD / classifier AUC (Kansal et al., PRD 107 076017, arXiv:2211.10295).
# FPD and KPD follow the JetNet reference defaults; the classifier follows the
# paper's Appendix D.1 FCN. Epochs, batch size, learning rate and the event cap
# are this repository's choices (the paper defers them to ParticleNet's scheme).
HEP_SEED = 42
HEP_KPD_DEGREE = 4
HEP_CLF_HIDDEN = (128, 128)
HEP_CLF_LEAKY_SLOPE = 0.2
HEP_CLF_VAL_FRAC = 0.3  # paper: 70/30 train/validation
HEP_CLF_TEST_FRAC = 1 / 3  # held out before the 70/30 split
HEP_CLF_LR = 1e-3
HEP_CLF_BATCH = 1024

if SMOKE:
    SCORING_EVENTS = 2_000
    MAX_TRAIN_PER_FLAVOUR = 20_000
    MIN_COUNT = 20
    OVERLAP_ROWS = 500
    DUMP_M = 20
    DUMP_SUBSET = 500
    HEP_FPD = dict(min_samples=1_000, max_samples=2_000, num_batches=5, num_points=4)
    HEP_KPD = dict(num_batches=5, batch_size=500)
    HEP_CLF_MAX_EVENTS = 2_000
    HEP_CLF_MAX_EPOCHS = 2
    HEP_CLF_PATIENCE = 1
    TRAIN_OVERRIDES = {
        "epochs": 1,
        "n_eval_samples": 5,
        "val_crps_events": 500,
        "n_hdr_events": 200,
    }
else:
    SCORING_EVENTS = 200_000
    MAX_TRAIN_PER_FLAVOUR = 400_000
    MIN_COUNT = 200
    OVERLAP_ROWS = 20_000
    DUMP_M = 200
    DUMP_SUBSET = 100_000
    HEP_FPD = dict(min_samples=20_000, max_samples=50_000, num_batches=20, num_points=10)
    HEP_KPD = dict(num_batches=10, batch_size=5_000)
    HEP_CLF_MAX_EVENTS = 200_000
    # Train until the validation AUC has not improved for PATIENCE epochs (the
    # paper reports the highest validation AUC reached); MAX_EPOCHS is a cap.
    HEP_CLF_MAX_EPOCHS = 200
    HEP_CLF_PATIENCE = 10
    TRAIN_OVERRIDES = {}
