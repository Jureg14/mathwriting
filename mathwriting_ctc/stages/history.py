"""`history` stage — read `training_history.csv` and tell you which fork to take.

The scorecard says WHERE the model fails; this stage says WHY it stopped where
it did. It prints the per-epoch curve (train vs valid CER, LR, infeasible
fraction) and a verdict from the slope of the last epochs:

  still improving  -> extend training: re-run `train` with a larger MAX_EPOCHS
                      (it resumes from ckpt_last; the LR schedule stretches with
                      a printed warning — a warm restart, which is fine)
  plateaued        -> extending alone will not fix it: change the recipe
                      (batch size / LR / augmentation / input frame budget)
  flattening       -> extension buys a little; queue the recipe probes anyway

Works without torch — it is a pure CSV read, so it is safe on any machine that
has the run's log dir (including after copying `runs/` off Kaggle).

    python -m mathwriting_ctc history --mode full
    python -m mathwriting_ctc history --run-dir /path/to/runs/full
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..training.logging import HISTORY_NAME

#: slope of valid CER (percentage points per epoch) that separates the forks
IMPROVING_PTS = -0.30      # at or below: still meaningful gains per epoch
PLATEAU_PTS = -0.10        # at or above: flat — extension alone is not the fix

COLUMNS = ("epoch", "train_loss", "valid_loss", "train_sub_cer", "valid_cer",
           "delta_valid", "lr_end", "grad_norm_mean", "infeasible_frac")


def read_history(path: Path) -> list[dict]:
    """Parse training_history.csv -> list of row dicts (numeric or None), sorted by epoch."""
    if not path.exists():
        raise SystemExit(f"no training history at {path} — run the train stage first "
                         "(or point --run-dir at the run that has one)")
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: dict = {}
            for k, v in raw.items():
                if k == "epoch":
                    row[k] = int(float(v)) if v else None
                elif k in COLUMNS:
                    row[k] = float(v) if v not in ("", None) else None
            if row.get("epoch") is None:
                continue
            rows.append(row)
    rows.sort(key=lambda r: r["epoch"])
    if not rows:
        raise SystemExit(f"training history at {path} has no rows")
    return rows


def verdict(rows: list[dict]) -> str:
    """The fork decision from the last (up to) 3 epochs with a valid CER."""
    pts = [(r["epoch"], r["valid_cer"]) for r in rows if r.get("valid_cer") is not None]
    if len(pts) < 2:
        return ("not enough epochs with a valid CER yet — run at least two epochs "
                "before trusting a fork decision")
    (e0, c0), (e1, c1) = (pts[-3] if len(pts) >= 3 else pts[0]), pts[-1]
    span = max(1, e1 - e0)
    slope = (c1 - c0) / span * 100                       # CER pts per epoch
    best = min(c for _, c in pts)
    tail = f"last {e1 - e0 + 1} epochs" if e1 > e0 else "last epoch"
    if slope <= IMPROVING_PTS:
        return (f"still improving ({slope:+.2f} CER pts/epoch over the {tail}, "
                f"best {best * 100:.2f}%) -> EXTEND TRAINING: re-run the train stage with "
                "a larger MAX_EPOCHS (it resumes from ckpt_last; the LR schedule "
                "stretches — a warm restart, expected and fine)")
    if slope >= PLATEAU_PTS:
        return (f"plateaued ({slope:+.2f} CER pts/epoch over the {tail}, best "
                f"{best * 100:.2f}%) -> training longer alone will NOT fix this: change "
                "the recipe (batch/LR to match the paper, augmentation ablation, "
                "input frame budget) and probe on short runs")
    return (f"flattening ({slope:+.2f} CER pts/epoch over the {tail}, best "
            f"{best * 100:.2f}%) -> extending buys a little; queue the recipe probes anyway")


def _fmt(v, spec) -> str:
    return format(v, spec) if isinstance(v, float) else "—" if v is None else str(v)


def run(cfg, paths, args) -> int:
    rows = read_history(paths.log_dir / HISTORY_NAME)
    for r in rows:                                       # delta vs previous epoch
        prev = next((p["valid_cer"] for p in rows if p["epoch"] == r["epoch"] - 1), None)
        r["delta_valid"] = (r["valid_cer"] - prev) if (r["valid_cer"] is not None
                                                       and prev is not None) else None
    shown = rows[-int(getattr(args, "last", 0) or 0):] or rows
    print(f"training history: {paths.log_dir / HISTORY_NAME}  "
          f"({len(rows)} epochs" + (f", showing last {len(shown)}" if shown is not rows
                                     else "") + ")\n")
    header = f"{'ep':>3} {'train_loss':>10} {'valid_loss':>10} {'train_cer':>9} " \
             f"{'valid_cer':>9} {'delta':>7} {'lr_end':>9} {'grad_norm':>9} {'infeas':>7}"
    print(header)
    print("-" * len(header))
    for r in shown:
        print(f"{r['epoch']:>3} {_fmt(r['train_loss'], '10.4f')} "
              f"{_fmt(r['valid_loss'], '10.4f')} {_fmt(r['train_sub_cer'], '9.4f')} "
              f"{_fmt(r['valid_cer'], '9.4f')} {_fmt(r['delta_valid'], '+7.4f')} "
              f"{_fmt(r['lr_end'], '9.2e')} {_fmt(r['grad_norm_mean'], '9.3f')} "
              f"{_fmt(r['infeasible_frac'], '7.4f')}")
    v = verdict(rows)
    print(f"\nverdict: {v}")
    if getattr(args, "json", False):
        print(json.dumps({"rows": rows, "verdict": v}, ensure_ascii=False, indent=2))
    return 0
