"""Dataset, batching and collation — legacy §8. Imports torch."""

from __future__ import annotations

import numpy as np
import torch

from .preprocess import FEATURES_V2


class InkDataset(torch.utils.data.Dataset):
    """Flat fp16 feature store + token-id labels. Returns fp32 [T, FEATURES_V2] + id list."""

    def __init__(self, flat_feats, labels, ids, lengths):
        assert len(labels) == len(ids) == len(lengths)
        self.flat, self.labels, self.ids = flat_feats, labels, ids
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.flat[a:b].astype(np.float32), self.ids[i]


def make_batch_indices(n_total, lengths, batch_size, seed):
    """Jittered length-sort -> similar-length batches, in chunk order.

    The per-epoch seed re-jitters the sort, so batch MEMBERSHIP varies from epoch
    to epoch while sizes stay (batch_size, ..., remainder). Note this differs from
    the monolith, which also shuffled the batch ORDER; the refactor drops that
    shuffle (pinned by tests/test_dataset.py) — length-ordered batches also cut
    padding waste in the collate."""
    rng = np.random.default_rng(seed)
    order = np.argsort(np.asarray(lengths, dtype=np.float64) * rng.uniform(0.85, 1.15, size=n_total))
    return [order[i:i + batch_size] for i in range(0, n_total, batch_size)]


def collate(batch, features: int = FEATURES_V2):
    """Right-pads with valid=0 (channel 7), so the model's mask derives lengths from data."""
    pts_list, ids_list = zip(*batch)
    B = len(batch)
    T = max(len(p) for p in pts_list)
    points = np.zeros((B, T, features), dtype=np.float32)   # valid = 0 marks padding
    for i, p in enumerate(pts_list):
        points[i, :len(p)] = p
    seq_lens = torch.tensor([len(p) for p in pts_list], dtype=torch.long)
    target = torch.tensor(sum(ids_list, []), dtype=torch.long)
    target_lens = torch.tensor([len(x) for x in ids_list], dtype=torch.long)
    return torch.from_numpy(points), seq_lens, target, target_lens