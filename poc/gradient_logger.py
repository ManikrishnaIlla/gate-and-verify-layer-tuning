"""
Per-layer gradient norm logging - the core measurement of the whole project.

Implements I_l(t) = || grad_{theta_l} L(t) ||_2 from the paper: for each
transformer layer l, aggregate the gradients of ALL parameters belonging to
that layer (attention weights/biases, feed-forward weights/biases, and
LayerNorm parameters) into a single L2 norm.

Design decision (flagged during planning): a "layer" = one transformer block
as a whole, not individual sub-components. This matches the granularity used
throughout the project (Top-k LAYER selection, not parameter selection like
GPS), and keeps the definition of I_l(t) unambiguous.
"""

import math
import re
from collections import defaultdict

import torch


# Regex patterns that map a parameter name to its transformer layer index,
# for each model family. Add a new entry here if you add another model.
_LAYER_PATTERNS = {
    "bert-base": re.compile(r"bert\.encoder\.layer\.(\d+)\."),
    "bert-large": re.compile(r"bert\.encoder\.layer\.(\d+)\."),   # same naming, 24 layers
}


def get_layer_index(param_name: str, model_key: str):
    """Return the transformer layer index a parameter belongs to, or None if
    it's outside the transformer stack (embeddings, pooler, classifier head)."""
    pattern = _LAYER_PATTERNS[model_key]
    match = pattern.search(param_name)
    if match is None:
        return None
    return int(match.group(1))


class GradientLogger:
    """
    Usage:
        logger = GradientLogger(model, model_key="bert-large")
        ...
        loss.backward()
        importance = logger.compute_layer_importance()   # {layer_idx: norm}
        optimizer.step()
    """

    def __init__(self, model, model_key: str):
        self.model = model
        self.model_key = model_key
        self.num_layers = None  # inferred lazily from the model's named params

    def compute_layer_importance(self) -> dict:
        """Call AFTER loss.backward(), BEFORE optimizer.zero_grad().
        Returns {layer_idx: L2 norm of that layer's gradient}, aggregated
        across every parameter tensor belonging to that layer.
        """
        sq_sums = defaultdict(float)

        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            layer_idx = get_layer_index(name, self.model_key)
            if layer_idx is None:
                continue  # not part of the transformer stack - skip
            sq_sums[layer_idx] += torch.sum(param.grad.detach() ** 2).item()

        importance = {layer_idx: value ** 0.5 for layer_idx, value in sq_sums.items()}
        # AMP can produce inf/NaN gradients on a step (the GradScaler then skips
        # that update). A norm computed from them is meaningless, so report None
        # and let the caller skip this checkpoint instead of logging garbage.
        if not all(math.isfinite(v) for v in importance.values()):
            return None
        return dict(sorted(importance.items()))

    @staticmethod
    def importance_to_ranking(importance: dict) -> list:
        """Convert {layer_idx: norm} into a ranking (most important first),
        e.g. [7, 3, 0, 9, 2, ...] for BERT-base's 12 layers."""
        return [layer for layer, _ in sorted(importance.items(), key=lambda kv: kv[1], reverse=True)]


def freeze_all_except(model, model_key: str, layers_to_keep_trainable: set):
    """Freeze every transformer-layer parameter except those in
    `layers_to_keep_trainable`. Embeddings/classifier head are left trainable
    (standard practice - only the transformer stack is selectively frozen).
    Used by convergence_aware_finetune.py and utility_validation.py.
    """
    for name, param in model.named_parameters():
        layer_idx = get_layer_index(name, model_key)
        if layer_idx is None:
            continue  # leave embeddings / classifier head trainable
        param.requires_grad = layer_idx in layers_to_keep_trainable


if __name__ == "__main__":
    # Quick sanity check: run one forward/backward pass and print per-layer
    # gradient norms, confirming the layer-index mapping actually works.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import config

    model_key = "bert-large"
    hf_name = config.MODELS[model_key]["hf_name"]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2)

    batch = tokenizer(["this movie was great", "this movie was terrible"],
                       return_tensors="pt", padding=True)
    batch["labels"] = torch.tensor([1, 0])

    logger = GradientLogger(model, model_key)
    outputs = model(**batch)
    outputs.loss.backward()
    importance = logger.compute_layer_importance()
    print("Per-layer gradient norms:", importance)
    print("Ranking (most important first):", logger.importance_to_ranking(importance))
    assert len(importance) == config.MODELS[model_key]["num_layers"], \
        "Layer count mismatch - check the regex pattern for this model"
    print("OK - layer mapping matches expected layer count.")
