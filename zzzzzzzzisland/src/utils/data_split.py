from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _sample_labels(samples: Sequence) -> np.ndarray:
    return np.asarray([int(sample[-1]) for sample in samples], dtype=int)


def _build_group_to_indices(samples: Sequence, group_keys: Optional[Sequence] = None) -> Dict[str, List[int]]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    if group_keys is None:
        for idx, sample in enumerate(samples):
            grouped[str(sample[0])].append(idx)
    else:
        for idx, group_key in enumerate(group_keys):
            grouped[str(group_key)].append(idx)
    return grouped


def stratified_group_split_indices(
    samples: Sequence,
    group_keys: Optional[Sequence] = None,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[str], List[str]]:
    grouped = _build_group_to_indices(samples, group_keys=group_keys)
    rng = np.random.default_rng(seed)

    pos_groups = []
    neg_groups = []
    labels = _sample_labels(samples)
    for group_id, indices in grouped.items():
        group_label = int(round(labels[indices].mean()))
        if group_label == 1:
            pos_groups.append(group_id)
        else:
            neg_groups.append(group_id)

    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    n_train_pos = max(1, int(round(len(pos_groups) * train_ratio))) if pos_groups else 0
    n_train_neg = max(1, int(round(len(neg_groups) * train_ratio))) if neg_groups else 0

    train_group_ids = pos_groups[:n_train_pos] + neg_groups[:n_train_neg]
    val_group_ids = pos_groups[n_train_pos:] + neg_groups[n_train_neg:]

    if not val_group_ids:
        fallback = train_group_ids[-1:] if train_group_ids else []
        val_group_ids = fallback
        train_group_ids = train_group_ids[:-1] if fallback else train_group_ids

    train_set = set(train_group_ids)
    val_set = set(val_group_ids)
    train_indices = [idx for gid in train_group_ids for idx in grouped[gid]]
    val_indices = [idx for gid in val_group_ids for idx in grouped[gid]]

    if set(train_indices) & set(val_indices):
        raise RuntimeError("Grouped split produced overlapping train/val indices.")
    if len(train_set | val_set) != len(grouped):
        raise RuntimeError("Grouped split failed to cover all groups.")

    return train_indices, val_indices, train_group_ids, val_group_ids


def count_group_labels(
    samples: Sequence,
    group_keys: Optional[Sequence],
    selected_group_ids: Iterable[str],
) -> Tuple[int, int]:
    grouped = _build_group_to_indices(samples, group_keys=group_keys)
    labels = _sample_labels(samples)
    pos = 0
    neg = 0
    for group_id in selected_group_ids:
        indices = grouped.get(str(group_id), [])
        if not indices:
            continue
        group_label = int(round(labels[indices].mean()))
        if group_label == 1:
            pos += 1
        else:
            neg += 1
    return pos, neg
