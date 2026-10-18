"""
Central configuration for the capstone project.

Every "locked-in decision" from planning lives here, in one place, so that
every script imports the same values instead of re-deciding them.
Do not hardcode seeds / k / thresholds anywhere else — change them here.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "logs"

for d in (RESULTS_DIR, CHECKPOINTS_DIR, PLOTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
# Pin to a single GPU explicitly (shared machine - never grab whatever's free).
# GPU 0 was confirmed idle on lovegood at project start. Change here only if
# GPU 0 is busy when you check `nvidia-smi`.
CUDA_DEVICE_INDEX = 0
os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(CUDA_DEVICE_INDEX))
DEVICE = "cuda:0"  # after CUDA_VISIBLE_DEVICES is set, the visible GPU is always index 0

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# Single-model design (locked in after review): this project is not a
# model-vs-model comparison. The research question is "can gradient-based
# LAYER importance be trusted for selective fine-tuning", not "which model
# architecture is best" - so one well-characterized model is the correct
# scope, not a liability.
#
# BERT-large-uncased (24 layers, ~340M params) chosen because:
#   1. Tenney, Das & Pavlick (ACL 2019) - the paper behind the SST-2 / CoLA
#      pairing - report BERT-large as their primary model (they also include
#      BERT-base). Using BERT-large matches that setup, so the layer-role
#      expectations we check our importance signal against apply directly.
#   2. 24 layers makes the test harder to pass by chance: with a Top-k /
#      Bottom-k split of k=8 (~1/3 of layers), a ranking that genuinely
#      beats Random-k is a much stronger result than on 12 layers.
#   3. SlimFit (arXiv:2305.18513 / NAACL 2024) uses BERT-base-cased on the
#      same GLUE tasks, so our numbers are a sanity check against a published
#      range, not a like-for-like replication (different model size).
# Engineering note: full fine-tuning of BERT-large on a 16GB T4 needs mixed
# precision + a smaller per-step batch with gradient accumulation (see the
# Training section). The "before fine-tuning" evaluation is inference only
# and fits comfortably in fp32.
MODELS = {
    "bert-large": {
        "hf_name": "bert-large-uncased",
        "num_layers": 24,
        "top_k": 8,        # ~1/3 of layers
    },
}
PRIMARY_MODEL = "bert-large"

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
# HF dataset repo + config name, and which text/label fields to use.
DATASETS = {
    "sst2": {
        "hf_path": "nyu-mll/glue",
        "hf_config": "sst2",
        "text_fields": ("sentence",),
        "label_field": "label",
        "num_labels": 2,
        "needs_manual_val_split": False,   # GLUE ships a validation split
    },
    "mrpc": {
        "hf_path": "nyu-mll/glue",
        "hf_config": "mrpc",
        "text_fields": ("sentence1", "sentence2"),
        "label_field": "label",
        "num_labels": 2,
        "needs_manual_val_split": False,
    },
    "cola": {
        "hf_path": "nyu-mll/glue",
        "hf_config": "cola",
        "text_fields": ("sentence",),
        "label_field": "label",
        "num_labels": 2,
        "needs_manual_val_split": False,
        # CoLA is class-imbalanced; the standard metric in the literature is
        # Matthews Correlation Coefficient, not plain accuracy. See eval code.
        "eval_metric": "mcc",
    },
}
PRIMARY_DATASET = "sst2"
SECONDARY_DATASETS = ["mrpc", "cola"]

# Why SST-2 + CoLA (not just "common NLP benchmarks"):
# Tenney, Das & Pavlick (ACL 2019, "BERT Rediscovers the Classical NLP
# Pipeline") found BERT's lower layers specialize in SYNTAX and upper layers
# in SEMANTICS. SST-2 (sentiment) is a semantic task; CoLA (linguistic
# acceptability) is a syntactic task. This gives a falsifiable prediction:
# if our gradient-based importance signal is meaningful (not noise), SST-2's
# converged ranking should skew toward upper layers and CoLA's toward lower
# layers. MRPC is retained for direct comparison against SlimFit, which
# evaluated the identical task on the identical model family.

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 2024]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
MAX_SEQ_LENGTH = 128
TRAIN_BATCH_SIZE = 32          # effective batch size
# BERT-large on a 16GB T4: run micro-batches of TRAIN_BATCH_SIZE // GRAD_ACCUM_STEPS
# under mixed precision (fp16 autocast + GradScaler). Wired into data.py (micro
# batch size) and utils.train_epoch (used by every training script).
GRAD_ACCUM_STEPS = 2
USE_AMP = True
MICRO_BATCH_SIZE = TRAIN_BATCH_SIZE // GRAD_ACCUM_STEPS
EVAL_BATCH_SIZE = 64
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06

# ---------------------------------------------------------------------------
# Importance monitoring (Phase 1 / 2 / 3)
# ---------------------------------------------------------------------------
NUM_CHECKPOINTS = 20          # evenly spaced by % of total training steps, not fixed step count
GRADIENT_NORM_TYPE = 2        # L2 norm, as stated in the paper's I_l(t) definition

# Convergence detection: Spearman >= threshold held for CONSECUTIVE checkpoints in a row
CONVERGENCE_SPEARMAN_THRESHOLD = 0.9
CONVERGENCE_CONSECUTIVE_CHECKPOINTS = 3

# ---------------------------------------------------------------------------
# Utility validation (Phase 4)
# ---------------------------------------------------------------------------
# k for Top-k / Bottom-k comes from MODELS["bert-large"]["top_k"] above - kept
# in one place rather than hardcoded in utility_validation.py.

def get_output_dir(model_name: str, dataset_name: str, method: str, seed: int) -> Path:
    """Consistent path for anything produced by a given (model, dataset, method, seed) run."""
    d = RESULTS_DIR / model_name / dataset_name / method / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d
