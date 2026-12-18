"""Mining-driven oversampling — legacy §8 hook, as a function.

Same schema as tools/mine_hard_negatives.mjs and the `eval` stage's hard-sample
mining write:
    {"hardSamples": [{"file": ..., "edits": N, "families": [...]}, ...]}
(a plain [{"file": ..., "times": K}, ...] also works; an explicit "times" wins).
Each named train-store sample is repeated max(1, min(max_times, times)) times —
scaled by its edit count, so the worst reads get the most ink. Names must hit the
train/synthetic/symbols store; a bench-export list (mined on test-split ink)
matches nothing here BY DESIGN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import InkDataset


def apply_oversampling(ds: InkDataset, files: list[str], hard_doc, max_times: int):
    """Returns (new InkDataset, {"extra", "hit", "miss"})."""
    os_list = hard_doc.get("hardSamples") if isinstance(hard_doc, dict) else hard_doc
    if not isinstance(os_list, list):
        raise ValueError("oversampling input has no 'hardSamples' list")
    if not files or len(files) != len(ds):
        raise AssertionError(
            "train store has no per-sample file names — delete the train/synthetic/symbols "
            "cache metas once to record them")
    idx = {n: i for i, n in enumerate(files)}
    repeats = [1] * len(ds)
    hit = miss = 0
    for h in os_list:
        i = idx.get(Path(str(h.get("file", ""))).name)
        if i is None:
            miss += 1
            continue
        hit += 1
        times = h.get("times") or 1 + int(h.get("edits", 1)) // 8
        repeats[i] = max(repeats[i], max(1, min(max_times, int(times))))
    parts, labels2, ids2, lens2 = [], [], [], []
    for i, k in enumerate(repeats):
        a, b = int(ds.offsets[i]), int(ds.offsets[i + 1])
        for _ in range(k):
            parts.append(ds.flat[a:b])
            labels2.append(ds.labels[i])
            ids2.append(ds.ids[i])
            lens2.append(ds.lengths[i])
    new = InkDataset(np.concatenate(parts, 0), labels2, ids2, lens2)
    return new, dict(extra=sum(repeats) - len(repeats), hit=hit, miss=miss)