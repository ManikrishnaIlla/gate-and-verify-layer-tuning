"""
Phase 4: Utility validation.

Tests whether the layers picked out as "important" by the gradient ranking
actually matter, by comparing four selection strategies:
    - Top-k       (layers the ranking says matter most)
    - Bottom-k    (layers the ranking says matter least)
    - Random-k    (k random layers, control condition)
    - Full FT     (every layer trainable, upper-bound reference)

Fairness discipline (locked in during planning - do not relax this):
  - Every condition starts from the SAME fresh pretrained checkpoint.
  - Every condition uses the SAME seed for anything not being tested
    (data order, weight init randomness elsewhere) so the only difference
    between conditions is which layers are frozen.
  - The ranking used for Top-k/Bottom-k comes from convergence_analysis.py's
    final_ranking for that (model, dataset, seed) - i.e. the ranking this
    project itself validated as stable, not a fresh one-off computation.

Usage:
    python utility_validation.py --model bert-large --dataset sst2 --seed 42
"""

import argparse
import random as pyrandom

import torch
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

import config
from data import get_dataloaders
from gradient_logger import freeze_all_except
from utils import (set_seed, timer, gpu_memory_mb, count_trainable_params, save_json, load_json,
                    evaluate_model, get_eval_metric_name, train_epoch)


def get_layer_selections(model_key: str, ranking: list, k: int, seed: int) -> dict:
    """Build the four layer-selection sets to compare. `ranking` is the
    validated final ranking from convergence_analysis.py (most -> least
    important). All layer indices for full_ft."""
    num_layers = config.MODELS[model_key]["num_layers"]
    all_layers = set(range(num_layers))

    top_k = set(ranking[:k])
    bottom_k = set(ranking[-k:])

    rng = pyrandom.Random(seed)  # deterministic, but independent of training seed's other uses
    random_k = set(rng.sample(sorted(all_layers), k))

    # Fixed, computation-free heuristic: the k layers in the middle of the stack.
    # If the gradient ranking cannot beat this, the ranking adds no value.
    start = (num_layers - k) // 2
    middle_k = set(range(start, start + k))

    return {
        "top_k": top_k,
        "bottom_k": bottom_k,
        "random_k": random_k,
        "middle_k": middle_k,
        "full_ft": all_layers,
    }


def train_one_condition(model_key, dataset_name, seed, condition_name, layers_to_keep_trainable):
    set_seed(seed)  # reset before EVERY condition so data shuffling etc. is identical across conditions
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    metric_name = get_eval_metric_name(dataset_name)

    train_loader, val_loader, num_labels = get_dataloaders(model_key, dataset_name)

    hf_name = config.MODELS[model_key]["hf_name"]
    model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=num_labels)
    model.to(device)

    freeze_all_except(model, model_key, layers_to_keep_trainable)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    total_steps = (len(train_loader) // config.GRAD_ACCUM_STEPS) * config.NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    use_amp = config.USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with timer() as t:
        for epoch in range(config.NUM_EPOCHS):
            train_epoch(model, optimizer, scheduler, scaler, train_loader, device,
                        config.GRAD_ACCUM_STEPS, use_amp)

    final_score = evaluate_model(model, val_loader, device, metric_name)
    result = {
        "condition": condition_name,
        "layers_trainable": sorted(layers_to_keep_trainable),
        "eval_metric": metric_name,
        "final_val_accuracy": final_score,  # field name kept for compatibility across scripts
        "training_time_seconds": t.elapsed,
        "peak_gpu_memory_mb": gpu_memory_mb(),
        "trainable_params": count_trainable_params(model),
    }
    print(f"  [{condition_name}] layers={sorted(layers_to_keep_trainable)} "
          f"{metric_name}={final_score:.4f} time={t.elapsed:.1f}s")
    return result


def run(model_key: str, dataset_name: str, seed: int, ranking_source: str = "final", only=None):
    k = config.MODELS[model_key]["top_k"]
    metric_name = get_eval_metric_name(dataset_name)

    conv_path = config.get_output_dir(model_key, dataset_name, "convergence_analysis", seed) / "convergence_result.json"
    if not conv_path.exists():
        raise FileNotFoundError(
            f"{conv_path} not found - run train_with_monitoring.py and "
            f"convergence_analysis.py for this (model, dataset, seed) first."
        )
    conv = load_json(conv_path)
    if ranking_source == "early":
        # The ranking the stability gate would have committed to (at the step
        # convergence was first detected), not the end-of-training one.
        if not conv.get("converged"):
            raise ValueError("Gate never fired for this run - no early ranking to test.")
        ranking = conv["ranking_at_convergence"]
    else:
        ranking = conv["final_ranking"]

    selections = get_layer_selections(model_key, ranking, k, seed)
    if only:
        # Run just these conditions (e.g. only middle_k) without repeating the others.
        unknown = set(only) - set(selections)
        if unknown:
            raise ValueError(f"Unknown condition(s): {sorted(unknown)}; choose from {sorted(selections)}")
        selections = {name: layers for name, layers in selections.items() if name in only}

    print(f"Utility validation for {model_key}/{dataset_name}/seed{seed}")
    print(f"Ranking used (most->least important): {ranking}, k={k}")

    results = {}
    for condition_name, layers in selections.items():
        results[condition_name] = train_one_condition(
            model_key, dataset_name, seed, condition_name, layers
        )

    # Performance retention vs Full FT. A ratio only makes sense for a 0-1
    # bounded metric like accuracy; MCC ranges -1..1, so a ratio there is not
    # interpretable as "% retained" (e.g. a small positive/negative full_ft
    # MCC would blow the ratio up or flip its sign meaninglessly). For MCC,
    # report the raw difference instead and label it accordingly.
    full_ft_score = results["full_ft"]["final_val_accuracy"] if "full_ft" in results else None
    for cond in results:
        score = results[cond]["final_val_accuracy"]
        if full_ft_score is None:
            # full_ft was not part of this run (--only), so no retention number
            results[cond]["performance_retention_vs_full_ft"] = None
            results[cond]["retention_type"] = "n/a"
        elif metric_name == "accuracy":
            results[cond]["performance_retention_vs_full_ft"] = (
                score / full_ft_score if full_ft_score > 0 else None
            )
            results[cond]["retention_type"] = "ratio"
        else:
            results[cond]["performance_retention_vs_full_ft"] = score - full_ft_score
            results[cond]["retention_type"] = "difference"

    # --only runs go to their own folder so they never overwrite the full comparison.
    tag = ranking_source if not only else f"{ranking_source}_{'-'.join(only)}"
    out_dir = config.get_output_dir(model_key, dataset_name, f"utility_validation_{tag}", seed)
    save_json({"ranking_used": ranking, "k": k, "results": results}, out_dir / "utility_result.json")

    print(f"\n=== Summary ({metric_name}) ===")
    for cond, r in results.items():
        retention_str = (f"retention={r['performance_retention_vs_full_ft']:.3f} ({r['retention_type']})"
                          if r['performance_retention_vs_full_ft'] is not None else "retention=N/A")
        print(f"{cond:10s} {metric_name}={r['final_val_accuracy']:.4f}  {retention_str}  "
              f"params={r['trainable_params']:,}  time={r['training_time_seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(config.MODELS.keys()), default=config.PRIMARY_MODEL)
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()), default=config.PRIMARY_DATASET)
    parser.add_argument("--seed", type=int, default=config.SEEDS[0])
    parser.add_argument("--ranking", choices=["final", "early"], default="final",
                         help="final = end-of-training ranking; early = ranking at the step the stability gate fired")
    parser.add_argument("--only", nargs="+", choices=["top_k", "bottom_k", "random_k", "middle_k", "full_ft"],
                         help="run only these conditions (saved separately), e.g. --only middle_k")
    args = parser.parse_args()
    run(args.model, args.dataset, args.seed, args.ranking, args.only)
