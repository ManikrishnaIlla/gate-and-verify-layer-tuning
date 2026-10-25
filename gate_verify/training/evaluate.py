from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


def _to(batch: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def mcc(preds, labels) -> float:
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den

def f1_binary(preds, labels) -> float:
    """F1 of the positive class (label 1). GLUE reports it for MRPC next to accuracy."""
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    return 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)


@torch.no_grad()
def evaluate(model, loader, device, metric: str = "accuracy", use_amp: bool = True) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    preds, labels, loss_sum, n = [], [], 0.0, 0
    for batch in loader:
        b = _to(batch, device)
        y = b.pop("labels")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            logits = model(**b).logits
        loss_sum += float(F.cross_entropy(logits.float(), y, reduction="sum"))
        n += y.numel()
        preds += logits.argmax(-1).tolist()
        labels += y.tolist()
    model.train(was_training)
    acc = sum(int(p == y) for p, y in zip(preds, labels)) / max(1, n)
    score = mcc(preds, labels) if metric == "mcc" else acc
    return {"metric": score, "accuracy": acc, "f1": f1_binary(preds, labels), "loss": loss_sum / max(1, n), "n": n}