"""`ckpts` stage: what recipe do the checkpoint files on disk actually record?

A checkpoint carries the config of the run that SAVED it (`_payload` writes
`cfg.to_dict()`), so it is ground truth about the recipe behind those weights —
even when the file arrived via Kaggle's "attach a previous version's output",
where the notebook text in the current editor proves nothing about the run that
produced the attached files. Run this BEFORE `train` (the Kaggle driver has a
cell for it): a recipe mismatch then shows up here, before the dataset download,
instead of failing inside train after `preflight` + `data` already ran.
"""

from __future__ import annotations

from pathlib import Path


def run(cfg, paths, args) -> int:
    from ..training.checkpoint import describe_checkpoints  # lazy: torch

    target = getattr(args, "dir", None) or paths.ckpt_dir
    print(f"current recipe: LR={cfg.LR:g}, EFFECTIVE_BATCH={cfg.EFFECTIVE_BATCH}, "
          f"MAX_EPOCHS={cfg.MAX_EPOCHS}, SEED={cfg.SEED}")
    print(f"checkpoint files under {target}:")
    for line in describe_checkpoints(Path(target), cfg):
        print(f"  {line}")
    print("resume guard details: preflight -> [resume] row, or train's error message")
    return 0
