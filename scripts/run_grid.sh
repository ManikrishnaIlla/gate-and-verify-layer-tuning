#!/usr/bin/env bash
# Main grid: 5 methods x 3 seeds x 1 dataset. One python process per run so GPU memory is freed between runs.
# usage: bash scripts/run_grid.sh mrpc 0      (dataset, GPU id)
set -u
DS=${1:-mrpc}; GPU=${2:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for SEED in 42 123 2024; do
  for M in gate_verify full_ft fixed_middle_k fixed_random_k fixed_time_top_k_25; do
    python -m gate_verify.experiments.run --dataset "$DS" --methods "$M" --seeds "$SEED" --device "cuda:$GPU" --out results_gv
  done
done
