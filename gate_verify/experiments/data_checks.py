"""
Cheap data-quality checks that need no GPU and no model: exact/near duplicates inside the training split and
between train and validation, label conflicts among duplicates, class balance, and truncation at the token limit.
The functions are pure (lists in, dicts out); scripts/data_check.py feeds them the real GLUE splits.

"Duplicate" here means the same text after lower-casing and removing everything except letters and digits, so
trivial differences (case, punctuation, spacing) do not hide a duplicate. For sentence-pair tasks (MRPC) the
two sentences are joined, so a duplicate is a duplicated PAIR.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Optional, Sequence

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def duplicate_report(train_texts: Sequence[str], val_texts: Sequence[str],
                     train_labels: Optional[Sequence[int]] = None) -> Dict:
    train_norm = [normalize(t) for t in train_texts]
    seen: Dict[str, int] = {}
    internal = 0
    for t in train_norm:
        if t in seen:
            internal += 1
        seen[t] = seen.get(t, 0) + 1
    train_set = set(train_norm)
    val_norm = [normalize(t) for t in val_texts]
    val_in_train = sum(1 for t in val_norm if t in train_set)
    conflicts = 0
    if train_labels is not None:
        labels_of = defaultdict(set)
        for t, y in zip(train_norm, train_labels):
            labels_of[t].add(int(y))
        conflicts = sum(1 for ys in labels_of.values() if len(ys) > 1)
    return {"train_size": len(train_norm), "val_size": len(val_norm),
            "train_internal_duplicates": internal, "val_in_train": val_in_train,
            "val_in_train_frac": val_in_train / max(1, len(val_norm)),
            "train_label_conflict_groups": conflicts}


def class_balance(labels: Sequence[int]) -> Dict:
    c = Counter(int(y) for y in labels)
    n = sum(c.values())
    return {"counts": {str(k): v for k, v in sorted(c.items())}, "n": n,
            "majority_frac": (max(c.values()) / n) if n else 0.0}


def truncation_stats(token_lengths: Sequence[int], max_len: int) -> Dict:
    n = len(token_lengths)
    cut = sum(1 for L in token_lengths if L > max_len)
    return {"n": n, "n_truncated": cut, "frac_truncated": cut / max(1, n),
            "max_length_seen": max(token_lengths) if n else 0, "limit": max_len}
