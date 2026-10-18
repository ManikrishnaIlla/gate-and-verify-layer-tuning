#!/usr/bin/env bash
# Controls: warm-up at 15% then freeze (Top-8 vs middle-8). Same one-process-per-run pattern.
# usage: bash scripts/run_controls.sh mrpc 0
set -u
DS=${1:-mrpc}; GPU=${2:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for SEED in 42 123 2024; do
  for M in fixed_time_top_k_15 fixed_time_middle_k_15; do
    python -m gate_verify.experiments.run --dataset "$DS" --methods "$M" --seeds "$SEED" --device "cuda:$GPU" --out results_gv
  done
done
