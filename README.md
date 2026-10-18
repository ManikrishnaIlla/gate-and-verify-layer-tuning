# Layer Importance Reliability: Gate-and-Verify Layer Tuning

RIT capstone: *Assessing the Reliability of Layer Importance Estimates for Selective Fine-Tuning*
(Mani Krishna Illa, advisor Prof. Mustafa Rafique). This branch (`milestone2`) holds the Milestone 2 code.

## The idea in short

Selective fine-tuning trains only k layers (here 8 of 24 in BERT-large) and freezes the rest. Which layers?
A common answer is to rank layers by gradient norm early in training and keep the Top-k. The question of this
project is: **can that early ranking be trusted?**

Gate-and-Verify Layer Tuning only trusts the ranking after checking it:

1. **Warm-up.** Train all layers. Track each layer's share of the gradient norm (EMA).
2. **Gate.** Open only when the Top-8 set is stable (>= 7/8 overlap with the previous check, twice in a row).
   Forced at the first decision point at or after 30% of training.
3. **Verify.** Three short throwaway probes from the current weights, same batches and dropout seed:
   Top-8, middle-8, full fine-tuning. Commit the better of Top-8 / middle-8 only if it is within 5% of the
   full-FT dev loss. Otherwise fall back to full fine-tuning.
4. **Commit.** Freeze everything except the chosen 8 layers.
5. **Audit.** At each decision point a shadow forward/backward checks the committed set against the current
   Top-8. Overlap < 5/8 twice in a row reopens verify once, then falls back to full fine-tuning.

Flowchart: `docs/fig_flowchart.png`. General idea: `docs/fig_idea.png`.

## How the pieces fit

    POC (poc/)  ->  importance logs  ->  Simulation (simulate_v2.py, CPU only)
                                         tests the gate, audit and verify rule on the logs

    Algorithm (gate_verify/core)  ->  Real runs (run.py)  ->  results table

- **POC** (Milestone 1): fine-tune BERT-large with gradient monitoring and save per-layer importance logs.
- **Simulation**: replays those logs and the real probe results through the same tracker, gate, auditor and verifier classes used in real training. No training involved.
- **Real runs**: Gate-and-Verify and the baselines on MRPC, CoLA and SST-2, 3 seeds each.

## Repo walk-through

```
gate_verify/
  core/          pure Python, no torch: config, tracker (EMA ranking), gate, verifier, auditor, controller (state machine)
  training/      torch: trainer (probes, shadow pass), layer freezing helpers, evaluation
  baselines/     full FT, fixed middle-k / random-k / bottom-k, fixed-time Top-k / middle-k (all as policies)
  experiments/
    data.py             GLUE loaders (5% of train held out as probe dev set, never trained on)
    run.py              run one method / dataset / seed (writes result.json + events.jsonl)
    summarize.py        mean/std table over finished runs
    simulate_v2.py      offline simulation: replays POC logs + real probe results through the real classes
    export_stability.py ranking-stability curves to CSV (input for the paper figure)
poc/             Milestone 1 / phase-1 scripts that produce the importance logs the simulation replays
tests/           pytest: core on scripted numbers, trainer on a tiny BERT (CPU)
scripts/         run_grid.sh (5 methods x 3 seeds), run_controls.sh (warm-up-then-freeze controls)
figures/         scripts for the paper figures (flowchart, idea figure, stability chart)
docs/            figures
```

Start reading at `gate_verify/core/controller.py` (the whole algorithm is a state machine there), then
`gate.py`, `verifier.py`, `auditor.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp env.sh.example env.sh && source env.sh               # env.sh is git-ignored
python -m pytest -q tests                               # 30 tests, a few seconds + ~30 s for the tiny-BERT ones
```

## Reproduce

All commands run from the repo root. Results go to git-ignored folders.

**1. Importance logs (phase 1, GPU).** Needed only for the simulation.
```bash
cd poc
python train_with_monitoring.py --model bert-large --dataset mrpc --seed 42     # repeat for cola, sst2 and seeds 123, 2024
cd ..                                                                           # logs land in poc/results/
```

**2. Simulation (CPU, no training).**
```bash
python -m gate_verify.experiments.simulate_v2 --results-dir poc/results --gv-dir results_gv
```
Tests the gate against fixed-time commits, the audit with injected drift, and the verify rule on real probe results.
(The probe part needs step 3 finished; the gate and audit parts only need step 1.)

**3. Real experiments (GPU, BERT-large, one run per process).**
```bash
bash scripts/run_grid.sh mrpc 0        # dataset, GPU id: gate_verify, full_ft, fixed_middle_k, fixed_random_k, fixed_time_top_k_25
bash scripts/run_controls.sh mrpc 0    # fixed_time_top_k_15, fixed_time_middle_k_15
python -m gate_verify.experiments.summarize results_gv
```
Settings: batch 32 (16 x 2 accumulation), lr 2e-5, 3 epochs, max length 128, fp16, seeds 42 / 123 / 2024.
A small smoke test: `python -m gate_verify.experiments.run --dataset mrpc --methods gate_verify --seeds 42 --max-steps 60`.

**4. Figures.**
```bash
python -m gate_verify.experiments.export_stability --results-dir poc/results --out stability_curve.csv
python figures/plot_stability.py stability_curve.csv fig_stability.pdf fig_stability.png
python figures/make_figs.py
```

## Milestone 2 findings

- The ranking becomes stable early: successive Top-8 overlap reaches >= 7/8 from about 20% of training, and the Top-8
  at 15 to 45% agrees with the second-half Top-8 about as well as the second half agrees with itself (0.96 vs 0.95;
  chance is 0.33).
- Gate-and-Verify scores are close to full fine-tuning on MRPC, CoLA and SST-2 (3 seeds, BERT-large) and it never
  fell back to full FT in the 9 runs.
- Caveat: on MRPC and CoLA a middle-8 set frozen after the same 15% warm-up does as well as the Top-8. So the
  warm-up explains most of the result, not the ranking. This is the main open question for the next milestone.
- Frozen layers still run forward and backward, so compute saving is at most about 28%. The memory saving is larger.

Full tables and discussion are in the Milestone 2 report.

## Not in this repo

Results, logs, checkpoints, `env.sh`, credentials, virtual environments. They are git-ignored.
