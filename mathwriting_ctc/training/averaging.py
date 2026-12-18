"""Checkpoint averaging — legacy §16. Picks the candidate with the lowest CER on the
SAME seeded valid subset train() used; ties keep the best single epoch."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from ..evaluation import eval_pass
from . import checkpoint as ckpt
from .state import prepare_eval_subsets

BEST_SINGLE = "ckpt_best_single.pt"


def average_checkpoints(model, cfg, paths, valid_ds, id2tok) -> str | None:
    snaps = ckpt.snapshot_files(paths.ckpt_dir)
    best_path = Path(paths.ckpt_dir, ckpt.BEST)
    if not cfg.CKPT_AVG_LAST:
        print("CKPT_AVG_LAST = 0 -> checkpoint averaging is off.")
        return None
    if len(snaps) < 2 or not best_path.exists():
        print(f"need >= 2 epoch snapshots and ckpt_best.pt for averaging "
              f"(found {len(snaps)} snapshot(s)) - skipping.")
        return None
    if int(snaps[-1].stem[len("ckpt_ep"):]) < cfg.MAX_EPOCHS - 1:
        print(f"training has not finished (newest snapshot is epoch "
              f"{int(snaps[-1].stem[len('ckpt_ep'):])} of {cfg.MAX_EPOCHS - 1}) - averaging a "
              "half-trained run is not useful.")
        return None

    single = Path(paths.ckpt_dir, BEST_SINGLE)
    if not single.exists():                       # keep the original best epoch; re-runs start from it
        shutil.copy2(best_path, single)
    base = torch.load(single, map_location="cpu", weights_only=False)
    valid_idx, _, _ = prepare_eval_subsets(cfg, len(valid_ds), n_human=1)  # same subset as train()
    cands = {f"best single epoch ({base['epoch']})": (base["model"], None)}
    for k in range(2, len(snaps) + 1):
        use = snaps[-k:]
        eps = [int(p.stem[len("ckpt_ep"):]) for p in use]
        cands[f"average of last {k} epochs {eps}"] = (ckpt.average_state_dicts(use), eps)

    print(f"scoring {len(cands)} candidates on {len(valid_idx):,} valid samples ...")
    res = {}
    for name, (sd, _eps) in cands.items():
        model.load_state_dict(sd)
        r = eval_pass(model, valid_ds, valid_idx, id2tok, cfg.FRONTEND_STRIDE)
        res[name] = r
        print(f"  {name:<44s} CER {r['cer'] * 100:6.3f}%  exact {r['exact'] * 100:5.1f}%  "
              f"loss {r['loss']:.4f}")
    win = min(res, key=lambda n: (res[n]["cer"], n != next(iter(res))))   # ties -> single epoch
    sd, eps = cands[win]
    if eps is None:
        print("-> no average beats the best single epoch; ckpt_best.pt is unchanged.")
        shutil.copy2(single, best_path)         # undo a promotion from an earlier run
    else:
        ckpt.atomic_save({"schema": ckpt.SCHEMA, "model": sd, "epoch": eps[-1],
                          "cer": res[win]["cer"], "averaged_from": eps,
                          "config": cfg.to_dict(), "vocab": base["vocab"]}, best_path)
        tlog_save(paths, valid_ds, valid_idx, res[win])
        print(f"-> promoted '{win}' to ckpt_best.pt  (valid-subset CER "
              f"{res[win]['cer'] * 100:.3f}% vs {res[next(iter(res))]['cer'] * 100:.3f}% for "
              "the best single epoch). The candidate was chosen on the same subset it is "
              "scored on, so the gain is slightly optimistic; the full valid/test numbers "
              "from the eval stage are the honest ones.")
    ckpt.load_best_weights(model, paths.ckpt_dir)
    return win


def tlog_save(paths, valid_ds, valid_idx, res) -> None:
    from . import logging as tlog
    tlog.save_predictions(paths.log_dir / tlog.PRED_BEST_NAME, valid_ds, valid_idx, res)