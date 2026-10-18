"""
Shared helpers: seed control, metric logging, and small plotting utilities.
Every script should import from here rather than reimplementing these.
"""

import json
import random
import time
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef


def set_seed(seed: int) -> None:
    """Fix every source of randomness we control. Call this before building
    the model / dataloaders for any run that needs to be reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JsonLogger:
    """Append-only JSON-lines logger. One line per record, so a run that dies
    partway through still leaves readable, parseable output behind."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        record = {**record, "_logged_at": time.time()}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def read_all(self) -> list:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]


@contextmanager
def timer():
    """Usage: with timer() as t: ... ; print(t.elapsed)"""
    class _T:
        elapsed = None
    t = _T()
    start = time.time()
    yield t
    t.elapsed = time.time() - start


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def gpu_memory_mb() -> float:
    """Peak GPU memory allocated so far in this process, in MB. Reset with
    torch.cuda.reset_peak_memory_stats() at the start of a run you're timing."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def count_trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def train_epoch(model, optimizer, scheduler, scaler, train_loader, device,
                accum_steps: int, use_amp: bool, on_before_step=None):
    """One training epoch with mixed precision + gradient accumulation.
    Shared by every training script so they all train the same way.

    One OPTIMIZER step = `accum_steps` micro-batches (effective batch =
    micro-batch size x accum_steps). Gradients are un-scaled BEFORE
    `on_before_step` is called, so anything measured there (layer gradient
    norms) is in true units, not multiplied by the AMP loss scale.

    on_before_step(loss_value) is called once per optimizer step, after
    unscale and before the weights update. Returns the loss of the last step.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)  # drop leftovers from an incomplete accumulation group
    last_loss = None
    for i, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(**batch).loss / accum_steps
        scaler.scale(loss).backward()

        if (i + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            last_loss = loss.item() * accum_steps
            if on_before_step is not None:
                on_before_step(last_loss)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return last_loss


def evaluate_model(model, val_loader, device, metric: str = "accuracy") -> float:
    """Single shared eval loop used by every training script, so every
    script scores each dataset with the metric that's actually standard for
    it - not accuracy everywhere by default. CoLA is class-imbalanced, so
    its standard metric in the literature is Matthews Correlation
    Coefficient (MCC), not accuracy; set via config.DATASETS['cola']['eval_metric'].
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())
    model.train()

    if metric == "mcc":
        return matthews_corrcoef(all_labels, all_preds)
    # default: accuracy
    correct = sum(p == l for p, l in zip(all_preds, all_labels))
    return correct / len(all_labels)


def get_eval_metric_name(dataset_name: str) -> str:
    """Look up which metric a dataset should be scored with (config.py sets
    'eval_metric' per dataset; defaults to accuracy if not specified)."""
    import config
    return config.DATASETS[dataset_name].get("eval_metric", "accuracy")
