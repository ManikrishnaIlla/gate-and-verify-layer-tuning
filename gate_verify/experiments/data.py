"""GLUE data for the experiments. torch/datasets/transformers are imported here only,
so the core package and its tests never need them."""

from __future__ import annotations

from typing import Tuple

DATASETS = {
    "sst2": dict(path="nyu-mll/glue", name="sst2", fields=("sentence",), metric="accuracy"),
    "mrpc": dict(path="nyu-mll/glue", name="mrpc", fields=("sentence1", "sentence2"), metric="accuracy"),
    "cola": dict(path="nyu-mll/glue", name="cola", fields=("sentence",), metric="mcc"),
}
MODELS = {
    "bert-large": dict(hf="bert-large-uncased", layers=24),
    "bert-base": dict(hf="bert-base-uncased", layers=12),
    "distilbert": dict(hf="distilbert-base-uncased", layers=6),
}
MAX_LEN = 128


def build_loaders(model_key: str, dataset: str, micro_batch: int, eval_batch: int, split_seed: int = 42,
                  dev_frac: float = 0.05, dev_min: int = 256):
    """Returns (train, aux, dev, val). `dev` is carved out of the TRAIN split and never trained on by any
    method (so every method sees the same, smaller training set). `val` is the official GLUE validation
    split, used only for the final score."""
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoTokenizer

    spec = DATASETS[dataset]
    tok = AutoTokenizer.from_pretrained(MODELS[model_key]["hf"])
    raw = load_dataset(spec["path"], spec["name"])

    def enc(b):
        return tok(*[b[f] for f in spec["fields"]], truncation=True, max_length=MAX_LEN, padding="max_length")

    ds = raw.map(enc, batched=True)
    keep = {"input_ids", "attention_mask", "label"} | ({"token_type_ids"} if "token_type_ids" in ds["train"].column_names else set())
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in keep]).rename_column("label", "labels")
    ds.set_format(type="torch")

    n = len(ds["train"])
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_dev = max(dev_min, int(dev_frac * n))
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    train_ds, dev_ds = Subset(ds["train"], tr_idx), Subset(ds["train"], dev_idx)
    train = DataLoader(train_ds, batch_size=micro_batch, shuffle=True)
    aux = DataLoader(train_ds, batch_size=micro_batch, shuffle=True)
    dev = DataLoader(dev_ds, batch_size=eval_batch, shuffle=False)
    val = DataLoader(ds["validation"], batch_size=eval_batch, shuffle=False)
    return train, aux, dev, val
