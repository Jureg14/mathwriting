"""CSV/JSONL logging. Schemas unchanged from the monolith (downstream reports parse them)."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

HISTORY_COLS = ["epoch", "train_loss", "train_sub_loss", "train_sub_cer", "train_sub_exact",
                "valid_loss", "valid_cer", "valid_exact", "lr_end", "grad_norm_mean",
                "clipped_frac", "skipped_steps", "infeasible_samples", "infeasible_frac", "eval_n"]
STEP_COLS = ["step", "epoch", "loss", "lr", "grad_norm_mean", "grad_norm_max", "clipped_frac",
             "scaler_scale", "skipped_steps", "infeasible_samples", "it_per_s"]

HISTORY_NAME = "training_history.csv"
STEP_NAME = "step_metrics.csv"
PRED_BEST_NAME = "val_predictions_best.jsonl"

_LOG_README = """# Performance logs

- training_history.csv — per epoch: train/valid loss & CER, LR, grad-norm, clip/skip counts
- step_metrics.csv — every 200 optimiser steps: loss, LR, grad-norm, scaler scale, it/s
- *.old.csv — previous run's files, kept when a fresh run starts
- val_predictions_best.jsonl — seeded valid subset, best (or averaged) checkpoint
- val_predictions_final.jsonl / test_predictions_final.jsonl — full splits (eval stage)
- eval_summary.json — full-split CER / exact / loss (eval stage)
- valid_error_analysis.json — confusion & bucket analysis (report stage)
- data_report.txt — preprocessing drops, OOV, CTC feasibility (data stage)
- training_diagnostics.png — loss/CER/LR/grad-norm curves (report stage)
"""


def write_log_readme(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "README.md").write_text(_LOG_README, encoding="utf-8")


def write_history_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def append_step_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=STEP_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def prune_step_csv(path: Path, max_step: int) -> None:
    """After a resume, rows beyond the checkpoint's step will be re-generated: drop them."""
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(float(r["step"])) <= max_step]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=STEP_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rotate_stale_csvs(log_dir: Path) -> list[str]:
    """Fresh run: keep an older run's logs, don't mix. Returns the rotated names."""
    rotated = []
    for name in (STEP_NAME, HISTORY_NAME):
        f = log_dir / name
        if f.exists():
            dst = f.with_name(f.stem + ".old" + f.suffix)
            f.replace(dst)
            rotated.append(f"{name} -> {dst.name}")
    return rotated


def save_predictions(path: Path, dataset, indices, res, extra=None) -> None:
    """Per-sample predictions as JSONL so every later analysis can run on CPU, no retraining.
    extra(i) -> dict of additional fields (e.g. the dataset file name for mining)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for k, i in enumerate(indices):
            row = {"i": int(i), "ref": res["refs"][k], "hyp": res["hyps"][k],
                   "ed": res["ed"][k], "loss": res["losses"][k],
                   "points": int(dataset.lengths[i])}
            if extra is not None:
                row.update(extra(int(i)))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)