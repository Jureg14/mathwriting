"""TrainState — the checkpoint's training position. Replaces the legacy string-keyed `st` dict."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

#: per-epoch counters kept in the checkpoint so a mid-epoch resume reports whole-epoch numbers
EP_FIELDS = ("ep_skipped", "ep_infeasible", "ep_clipped", "ep_gn_sum", "ep_samples")


@dataclass
class TrainState:
    epoch: int = 0
    batch_idx: int = 0                 # micro-batches of the current epoch already trained
    step: int = 0                      # optimiser steps (global)
    best_cer: float = math.inf
    loss_sum: float = 0.0              # epoch mean loss accumulator
    n_steps: int = 0                   # optimiser steps this epoch
    total_steps: int | None = None     # LR-schedule length the checkpoint was trained under
    eval_tag: str = ""                 # which valid subset the best-CER tracking used
    ep_skipped: int = 0
    ep_infeasible: int = 0
    ep_clipped: int = 0
    ep_gn_sum: float = 0.0
    ep_samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainState:
        known = {f for f in cls.__dataclass_fields__}
        missing = known - d.keys()
        if missing:
            raise ValueError(f"checkpoint state lacks {sorted(missing)} — not a schema-2 checkpoint")
        return cls(**{k: d[k] for k in known})

    def start_epoch(self, epoch: int) -> TrainState:
        """Advance to a fresh epoch: zero the per-epoch counters, keep global progress."""
        return replace(self, epoch=epoch, batch_idx=0, loss_sum=0.0, n_steps=0,
                       **{k: 0 for k in EP_FIELDS})


def aligned_skip(batch_idx: int, accum: int) -> int:
    """Checkpoint written with another GRAD_ACCUM: redo the partial accumulation group."""
    return batch_idx - batch_idx % max(1, accum)


def epoch_steps(n_samples: int, batch_size: int, accum: int) -> tuple[int, int]:
    """(micro-batches per epoch, optimiser steps per epoch)."""
    micro = -(-max(1, n_samples) // batch_size)
    return micro, -(-micro // max(1, accum))


def lr_schedule(warmup_steps: int, total_steps: int):
    """Linear warmup -> cosine decay to a 0.05 floor. Pure, testable."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return lr_lambda


def prepare_eval_subsets(cfg, n_valid: int, n_human: int):
    """Fixed seeded eval subsets (not 'first N'). The train subset comes from the
    HUMAN-written part only, so it is comparable to the valid subset."""
    import numpy as np

    eval_n = min(cfg.EVAL_SUBSET, n_valid)
    valid_idx = sorted(np.random.default_rng(cfg.SEED).choice(n_valid, eval_n,
                                                              replace=False).tolist())
    tr_n = min(cfg.TRAIN_EVAL_SUBSET, n_human)
    train_sub_idx = sorted(np.random.default_rng(cfg.SEED + 1).choice(n_human, tr_n,
                                                                      replace=False).tolist())
    return valid_idx, train_sub_idx, f"rand{eval_n}"