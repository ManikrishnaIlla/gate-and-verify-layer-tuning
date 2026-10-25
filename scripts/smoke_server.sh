#!/bin/bash
# ~10 minute check on the server BEFORE the big grid: a tiny real run that must record memory, energy, curves,
# provenance and a saved model. Run it on a GPU with nothing else on it if you want the energy check to be clean.
#   usage: bash scripts/smoke_server.sh
set -e
OUT=results_smoke
rm -rf "$OUT"
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
echo "smoke run on GPU $GPU"
python -m gate_verify.experiments.run --dataset mrpc --seeds 1 --max-steps 60 --out "$OUT" --device cuda:$GPU \
    --methods gate_verify full_ft fixed_time_last_k_15 --energy
python -m gate_verify.experiments.run --dataset mrpc --seeds 1 --max-steps 60 --out "$OUT" --device cuda:$GPU \
    --methods gate_verify --save-model --force
for m in gate_verify full_ft fixed_time_last_k_15; do
  echo "--- $m"; python scripts/check_smoke_result.py "$OUT/bert-large/mrpc/$m/seed1/result.json" --energy
done
python scripts/check_smoke_result.py "$OUT/bert-large/mrpc/gate_verify/seed1/result.json" --model
python -m gate_verify.experiments.report_tables "$OUT"
echo "smoke OK. Delete $OUT (it holds a 1.3 GB model) when you have looked at it."
