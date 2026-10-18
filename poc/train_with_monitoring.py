"""
Phase 1: Fine-tune while logging layer-wise gradient importance at 20
evenly-spaced checkpoints (by % of total training steps, not fixed step
count - this makes short runs like CoLA and long runs like SST-2
comparable on the same 0-100% axis).

Usage:
    python train_with_monitoring.py --model bert-large --dataset sst2 --seed 42
    (repeat for each seed in config.SEEDS to get the seed-variance data
    convergence_analysis.py needs)
"""

import argparse

import torch
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

import config
from data import get_dataloaders
from gradient_logger import GradientLogger
from utils import (set_seed, timer, gpu_memory_mb, count_trainable_params, JsonLogger,
                    evaluate_model, get_eval_metric_name, save_json, train_epoch)


def run(model_key: str, dataset_name: str, seed: int):
    set_seed(seed)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, num_labels = get_dataloaders(model_key, dataset_name)
    metric_name = get_eval_metric_name(dataset_name)

    hf_name = config.MODELS[model_key]["hf_name"]
    model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=num_labels)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    # One optimizer step = GRAD_ACCUM_STEPS micro-batches, so steps are counted per optimizer step.
    total_steps = (len(train_loader) // config.GRAD_ACCUM_STEPS) * config.NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    grad_logger = GradientLogger(model, model_key)
    use_amp = config.USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Evenly-spaced checkpoint steps by % of total training, e.g. 20
    # checkpoints -> log at 5%, 10%, ..., 100% of total_steps.
    checkpoint_steps = sorted({
        max(1, round(total_steps * (i / config.NUM_CHECKPOINTS)))
        for i in range(1, config.NUM_CHECKPOINTS + 1)
    })

    out_dir = config.get_output_dir(model_key, dataset_name, "monitored", seed)
    importance_logger = JsonLogger(out_dir / "importance_log.jsonl")
    eval_logger = JsonLogger(out_dir / "eval_log.jsonl")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"Trainable params: {count_trainable_params(model):,}")
    print(f"Total training steps: {total_steps}, checkpoints at: {checkpoint_steps}")

    state = {"step": 0, "epoch": 0}

    def before_step(loss_value):
        """Runs once per optimizer step, AFTER AMP unscale and BEFORE the update,
        so the gradients here are true-sized and cover the whole effective batch."""
        state["step"] += 1
        step = state["step"]
        if step in checkpoint_steps:
            importance = grad_logger.compute_layer_importance()
            if importance is None:
                print(f"step {step}: non-finite gradients (AMP overflow) - checkpoint skipped")
            else:
                importance_logger.log({
                    "step": step,
                    "pct_of_training": round(100 * step / total_steps, 2),
                    "epoch": state["epoch"],
                    "loss": loss_value,
                    "importance": importance,
                    "ranking": GradientLogger.importance_to_ranking(importance),
                })
        if step % 50 == 0:
            print(f"epoch {state['epoch']} step {step}/{total_steps} loss {loss_value:.4f}")

    with timer() as t:
        for epoch in range(config.NUM_EPOCHS):
            state["epoch"] = epoch
            train_epoch(model, optimizer, scheduler, scaler, train_loader, device,
                        config.GRAD_ACCUM_STEPS, use_amp, on_before_step=before_step)

            val_score = evaluate_model(model, val_loader, device, metric_name)
            eval_logger.log({"epoch": epoch, "step": state["step"], "val_score": val_score, "metric": metric_name})
            print(f"[epoch {epoch}] validation {metric_name}: {val_score:.4f}")

    final_score = evaluate_model(model, val_loader, device, metric_name)
    mem_mb = gpu_memory_mb()

    summary = {
        "model": model_key,
        "dataset": dataset_name,
        "seed": seed,
        "eval_metric": metric_name,
        "final_val_accuracy": final_score,  # field name kept for compatibility across scripts
        "training_time_seconds": t.elapsed,
        "peak_gpu_memory_mb": mem_mb,
        "total_steps": total_steps,
        "checkpoint_steps": checkpoint_steps,
    }
    save_json(summary, out_dir / "summary.json")

    print(f"\nDone. Final val {metric_name}: {final_score:.4f}  Time: {t.elapsed:.1f}s")
    print(f"Importance log: {out_dir / 'importance_log.jsonl'}")
    print(f"Summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(config.MODELS.keys()), default=config.PRIMARY_MODEL)
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()), default=config.PRIMARY_DATASET)
    parser.add_argument("--seed", type=int, default=config.SEEDS[0])
    args = parser.parse_args()
    run(args.model, args.dataset, args.seed)
