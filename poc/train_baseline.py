"""
Week 1 sanity check AND the project's core "before vs after" evidence:
vanilla full fine-tuning, no importance tracking.

Purpose (two things, both important for the defense):
  1. Confirm the whole pipeline (GPU access, data loading, model loading,
     training loop) actually works and produces a reasonable accuracy,
     BEFORE layering in gradient logging / convergence analysis on top of it.
  2. Record the model's score on the validation set BEFORE any fine-tuning
     happens (pre_finetune_score) alongside the score AFTER fine-tuning
     (post_finetune_score / final_val_accuracy). This is the direct
     "ask it N questions before, ask it the same N after" evidence: the
     pretrained model has never seen this task, so pre_finetune_score
     should be close to chance (~50% for a 2-class task); the gap to
     post_finetune_score is the concrete proof fine-tuning worked at all,
     before we get into which LAYERS deserve credit for that gap.

Usage:
    python train_baseline.py --model bert-large --dataset sst2 --seed 42
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

import config
from data import get_dataloaders
from utils import (set_seed, timer, gpu_memory_mb, count_trainable_params, save_json,
                    evaluate_model, get_eval_metric_name, train_epoch)


def run(model_key: str, dataset_name: str, seed: int):
    set_seed(seed)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, num_labels = get_dataloaders(model_key, dataset_name)
    metric_name = get_eval_metric_name(dataset_name)

    hf_name = config.MODELS[model_key]["hf_name"]
    model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=num_labels)
    model.to(device)

    # --- "Before" evaluation: score the freshly-loaded pretrained model on
    # the validation set BEFORE any fine-tuning step. The classification head
    # is randomly initialized and the encoder has never seen this task, so
    # this should land close to chance for a balanced task (e.g. ~50% for
    # SST-2's 2 classes). This is the direct evidence for "what does the
    # model do before vs after fine-tuning" - recorded once here, per
    # (dataset, seed), since it doesn't depend on training. ---
    print("Evaluating BEFORE fine-tuning (pretrained model, untrained head)...")
    pre_finetune_score = evaluate_model(model, val_loader, device, metric_name)
    print(f"Pre-fine-tune validation {metric_name}: {pre_finetune_score:.4f}")

    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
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

    print(f"Trainable params: {count_trainable_params(model):,}")
    print(f"Total training steps: {total_steps}")

    with timer() as t:
        for epoch in range(config.NUM_EPOCHS):
            train_epoch(model, optimizer, scheduler, scaler, train_loader, device,
                        config.GRAD_ACCUM_STEPS, use_amp)
            val_score = evaluate_model(model, val_loader, device, metric_name)
            print(f"[epoch {epoch}] validation {metric_name}: {val_score:.4f}")

    final_score = evaluate_model(model, val_loader, device, metric_name)
    mem_mb = gpu_memory_mb()

    out_dir = config.get_output_dir(model_key, dataset_name, "baseline_full_ft", seed)
    result = {
        "model": model_key,
        "dataset": dataset_name,
        "seed": seed,
        "eval_metric": metric_name,
        "pre_finetune_score": pre_finetune_score,   # BEFORE any fine-tuning (chance-level expected)
        "post_finetune_score": final_score,         # AFTER fine-tuning
        "improvement": final_score - pre_finetune_score,
        "final_val_accuracy": final_score,  # field name kept for compatibility with benchmark_compare.py
        "training_time_seconds": t.elapsed,
        "peak_gpu_memory_mb": mem_mb,
        "trainable_params": count_trainable_params(model),
    }
    save_json(result, out_dir / "result.json")
    print(f"\nDone. Pre-fine-tune {metric_name}: {pre_finetune_score:.4f}  "
          f"-> Post-fine-tune {metric_name}: {final_score:.4f}  "
          f"(improvement: {result['improvement']:+.4f})")
    print(f"Time: {t.elapsed:.1f}s  Peak GPU mem: {mem_mb:.1f}MB")
    print(f"Saved to {out_dir / 'result.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(config.MODELS.keys()), default=config.PRIMARY_MODEL)
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()), default=config.PRIMARY_DATASET)
    parser.add_argument("--seed", type=int, default=config.SEEDS[0])
    args = parser.parse_args()
    run(args.model, args.dataset, args.seed)
