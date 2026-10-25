#!/bin/bash
# Fresh-seed grid for one dataset. Picks the GPU with the most free memory and retries after a crash.
#   usage:  bash scripts/run_m3_grid.sh mrpc          (or cola, sst2)
# Settings (override from the shell, e.g.  SEEDS="1 2 3" OUT=results_x bash scripts/run_m3_grid.sh mrpc):
#   SEEDS    fresh seeds, written down BEFORE the runs (the first one is also the seed of the saved model)
#   OUT      results folder (must be new: never reuse results_gv)
#   METHODS  methods for this dataset (defaults below; SST-2 gets the reduced set because it is ~20x slower)
# The first seed's Gate-and-Verify run is made with --save-model: that is the model to upload.
DS=$1
[ -z "$DS" ] && { echo "usage: bash scripts/run_m3_grid.sh mrpc|cola|sst2"; exit 1; }
SEEDS=${SEEDS:-"1001 1002 1003 1004 1005"}
OUT=${OUT:-results_m3}
FIRST=${SEEDS%% *}
if [ "$DS" = "sst2" ]; then
  DEFAULT_METHODS="full_ft gate_verify fixed_time_top_k_15 fixed_time_middle_k_15"
else
  DEFAULT_METHODS="full_ft gate_verify fixed_time_top_k_15 fixed_time_middle_k_15 fixed_time_last_k_15 fixed_time_bottom_k_15 fixed_time_random_k_15 fixed_middle_k"
fi
METHODS=${METHODS:-$DEFAULT_METHODS}

pick_gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1; }

run() {  # run <extra args...>; retries until it succeeds
  until false; do
    GPU=$(pick_gpu)
    echo "$(date) $DS using GPU $GPU"
    python -m gate_verify.experiments.run --dataset "$DS" --out "$OUT" --device cuda:$GPU "$@" && break
    echo "$(date) crashed, retrying in 5 min"; sleep 300
  done
}

run --seeds $FIRST --methods gate_verify --save-model     # the saved model comes from this run
run --seeds $SEEDS --methods $METHODS                     # finished runs are skipped
echo "$(date) $DS done -> $OUT"
