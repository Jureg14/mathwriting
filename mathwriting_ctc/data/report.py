"""Data report — legacy §9. Pure text builder; the `data` stage writes it to logs/."""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..metrics import is_matrixlike, matrix_entries_plain, min_frames_needed
from .cache import LoadedData


def _q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def report_split(name, labels, lens, max_points) -> list[str]:
    lens = np.asarray(lens)
    n = len(labels)
    if n == 0:
        return [f"{name:<10} (empty)"]
    L = np.array([len(t) for t in labels])
    thinned = int((lens >= max_points).sum())
    infeasible = sum(1 for t, T in zip(labels, lens) if T < min_frames_needed(t))
    mx = [t for t in labels if is_matrixlike(t)]
    mx_plain = sum(1 for t in mx if matrix_entries_plain(t))
    return [
        f"{name:<10} n={n:>8,} | points med/p95/p99 = {_q(lens, 50):.0f}/{_q(lens, 95):.0f}/"
        f"{_q(lens, 99):.0f} | thinned (>= {max_points} pts): {thinned:,} ({thinned / n * 100:.2f}%)",
        f"{'':<10} tokens med/p95/max = {_q(L, 50):.0f}/{_q(L, 95):.0f}/{L.max()} "
        f"| CTC-infeasible (T < L + repeats): {infeasible:,}",
        f"{'':<10} matrix-like: {len(mx):,} (digits-only entries {mx_plain:,}, "
        f"compound entries {len(mx) - mx_plain:,})"
        + (f" | their tokens med/max = {np.median([len(t) for t in mx]):.0f}/"
           f"{max(len(t) for t in mx)}" if mx else ""),
    ]


def data_report(loaded: LoadedData, tok2id: dict, cfg) -> str:
    splits = [("train", loaded.train), ("synthetic", loaded.synthetic)]
    if loaded.symbols is not None:
        splits.append(("symbols", loaded.symbols))
    splits += [("valid", loaded.valid), ("test", loaded.test)]

    out = ["=== samples kept, per split ==="]
    for name, sd in splits:
        out += report_split(name, sd.labels, sd.lengths, cfg.MAX_POINTS)

    out.append("\n=== samples DROPPED by load_split (not in train, and not in valid/test CER either) ===")
    for name, sd in splits:
        if sd.skips is None:
            out.append(f"{name:<10} not recorded (cache built before skip logging; "
                       "delete that cache file to record)")
        else:
            out.append(f"{name:<10} " + ", ".join(f"{k}={v:,}" for k, v in sd.skips.items()))
    out.append("NOTE: valid/test pass through the same filters, so reported CER excludes those "
               "samples and is not directly comparable to the paper's.")

    out.append("\n=== out-of-vocabulary tokens (vocab is built from train+symbols only; "
               "synthetic-only tokens map to <unk>) ===")
    for name, sd in splits:
        tot = sum(len(t) for t in sd.labels)
        oov = Counter(tok for t in sd.labels for tok in t if tok not in tok2id)
        n_oov = sum(oov.values())
        samples = sum(1 for t in sd.labels if any(tok not in tok2id for tok in t))
        out.append(f"{name:<9} OOV tokens {n_oov:,}/{tot:,} ({n_oov / max(1, tot) * 100:.3f}%) | "
                   f"samples affected {samples:,}/{len(sd.labels):,} | top: {oov.most_common(8)}")
    return "\n".join(out) + "\n"