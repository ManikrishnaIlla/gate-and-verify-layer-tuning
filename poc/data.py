"""
Dataset loading and tokenization.

Every script that needs data calls get_dataloaders(...) from here - this is
the single place that knows the exact HF dataset paths, the fallback manual
val-split logic (unused by the 3 current datasets, kept for any future
dataset without an official GLUE validation split), and the tokenization
logic. Never call load_dataset() elsewhere.
"""

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch

import config


# Fixed, dataset-agnostic fallback split - used only if a dataset with no
# official validation split is added later. All three current datasets
# (SST-2, MRPC, CoLA) ship an official GLUE validation split, so this path
# is currently unused, but kept generic rather than named after a dataset
# that's no longer in the project.
_MANUAL_VAL_FRACTION = 0.10
_MANUAL_VAL_SPLIT_SEED = 42


def _load_raw(dataset_name: str) -> DatasetDict:
    """Load the canonical HF dataset for one of our tasks, applying a manual
    validation split only for datasets that ship without an official one."""
    spec = config.DATASETS[dataset_name]

    if spec["hf_config"] is not None:
        raw = load_dataset(spec["hf_path"], spec["hf_config"])
    else:
        raw = load_dataset(spec["hf_path"])

    if spec["needs_manual_val_split"]:
        # Carve a fixed fraction out of train, fixed seed, reused identically
        # across every run so seed-variance in Phase 3 reflects training
        # randomness only, not different data splits.
        split = raw["train"].train_test_split(
            test_size=_MANUAL_VAL_FRACTION,
            seed=_MANUAL_VAL_SPLIT_SEED,
        )
        raw = DatasetDict(
            train=split["train"],
            validation=split["test"],
            test=raw["test"],
        )

    # IMPORTANT: GLUE's actual "test" split has masked labels (-1) - it's for
    # leaderboard submission only. We never train/eval on it. Everywhere in
    # this project "evaluation" means the "validation" split.
    return raw


def get_tokenizer(model_key: str):
    hf_name = config.MODELS[model_key]["hf_name"]
    return AutoTokenizer.from_pretrained(hf_name)


def get_dataloaders(model_key: str, dataset_name: str, batch_train=None, batch_eval=None):
    """Returns (train_loader, val_loader, num_labels)."""
    spec = config.DATASETS[dataset_name]
    tokenizer = get_tokenizer(model_key)
    raw = _load_raw(dataset_name)

    text_fields = spec["text_fields"]

    def tokenize_fn(batch):
        if len(text_fields) == 1:
            texts = (batch[text_fields[0]],)
        else:
            texts = (batch[text_fields[0]], batch[text_fields[1]])
        return tokenizer(
            *texts,
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
        )

    tokenized = raw.map(tokenize_fn, batched=True)

    keep_cols = ["input_ids", "attention_mask", spec["label_field"]]
    if "token_type_ids" in tokenized["train"].column_names:
        keep_cols.append("token_type_ids")

    tokenized = tokenized.remove_columns(
        [c for c in tokenized["train"].column_names if c not in keep_cols]
    )
    tokenized = tokenized.rename_column(spec["label_field"], "labels")
    tokenized.set_format(type="torch")

    train_loader = DataLoader(
        tokenized["train"],
        batch_size=batch_train or config.MICRO_BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        tokenized["validation"],
        batch_size=batch_eval or config.EVAL_BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader, spec["num_labels"]


if __name__ == "__main__":
    # Quick sanity check: run `python data.py` on lovegood to confirm every
    # dataset loads, tokenizes, and produces the expected label count.
    for ds_name in ["sst2", "mrpc", "cola"]:
        train_loader, val_loader, num_labels = get_dataloaders(config.PRIMARY_MODEL, ds_name)
        batch = next(iter(train_loader))
        print(f"[{ds_name}] train_batches={len(train_loader)} val_batches={len(val_loader)} "
              f"num_labels={num_labels} input_ids_shape={batch['input_ids'].shape} "
              f"labels_sample={batch['labels'][:5].tolist()}")
