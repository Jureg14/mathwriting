"""Split loading + fp16 feature cache — legacy §6 `load_split`, format preserved.

Cache layout (MUST stay compatible with monolith caches):
    {tag}.features.fp16.npy   flat float16 store, [sum_T, FEATURES_V2]
    {tag}.meta.json           {"labels", "lengths", "skips", "files"}
    tag = "{split}_{limit|all}_hz{HZ}_mp{MAX_POINTS}_ml{MAX_LABEL_TOKENS}_f{FEATURES_V2}"

New caches additionally record "schema"/"gap_clip" keys that old readers ignore.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config
from .inkml import read_inkml_file
from .preprocess import FEATURES_V2, preprocess_ink


@dataclass
class SplitData:
    flat: np.ndarray            # float16 [sum_T, FEATURES_V2]
    labels: list                # token strings per sample
    lengths: list               # points per sample
    skips: dict | None          # skip reasons; None = cache predates skip logging
    files: list | None          # file names in store order; None = older cache


@dataclass
class LoadedData:
    train: SplitData
    synthetic: SplitData
    symbols: SplitData | None
    valid: SplitData
    test: SplitData

    def label_lists(self) -> list[list]:
        ls = [self.train.labels, self.synthetic.labels]
        if self.symbols is not None:
            ls.append(self.symbols.labels)
        return ls


def _cache_paths(cache_dir: Path, split: str, cfg: Config, limit) -> tuple[Path, Path]:
    # The feature count is part of the cache key: v1 caches can never satisfy a v2 run.
    tag = (f"{split}_{limit if limit else 'all'}_hz{cfg.HZ}_mp{cfg.MAX_POINTS}"
           f"_ml{cfg.MAX_LABEL_TOKENS}_f{cfg.FEATURES_V2}")
    return cache_dir / f"{tag}.features.fp16.npy", cache_dir / f"{tag}.meta.json"


def load_split(root: Path, split: str, cfg: Config, cache_dir: Path,
               limit=None, label_key: str = "normalizedLabel") -> SplitData:
    """Parse (or load cached) features + token labels for one split directory."""
    from .inkml import tokenize_expression          # local import keeps the module light

    cache_dir.mkdir(parents=True, exist_ok=True)
    f_cache, l_cache = _cache_paths(cache_dir, split, cfg, limit)
    if f_cache.exists() and l_cache.exists():
        meta = json.loads(l_cache.read_text())
        if not meta.get("labels"):
            # A zero-sample cache means a previous run stored nothing (missing dataset,
            # wrong root, or the old 'files' clobber bug). Trusting it poisons every
            # later run — delete it and do a real parse instead.
            print(f"[{split}] cache holds 0 samples — stale cache from a run that stored "
                  f"nothing; deleting it and re-parsing {root}/{split}")
            f_cache.unlink(missing_ok=True)
            l_cache.unlink(missing_ok=True)
        else:
            flat = np.load(f_cache)
            assert flat.shape[1] == cfg.FEATURES_V2, (
                f"cache {f_cache.name} holds {flat.shape[1]} channels but "
                f"cfg.FEATURES_V2={cfg.FEATURES_V2}")
            files = meta.get("files")
            if files is None:
                print(f"[{split}] cache has no per-sample file names — oversampling needs "
                      "them; delete this split's meta cache once to record them")
            print(f"[{split}] cache hit: {len(meta['labels']):,} samples")
            return SplitData(flat, meta["labels"], meta["lengths"], meta.get("skips"), files)

    files = sorted(Path(root, split).glob("*.inkml"))
    if not files:
        # The data itself is missing. 'parsed 0 samples' must never be cached.
        raise RuntimeError(
            f"[{split}] no *.inkml files under {root}/{split} — the dataset is missing or "
            f"not extracted yet. The `data` stage downloads/extracts it and prints per-split "
            f"file counts; those counts are the ground truth — compare them with the dataset "
            f"root ({root!r}). NO cache was written: fix the data and re-run.")
    if limit:
        stride = max(1, len(files) // limit)
        files = files[::stride][:limit]

    feats, labels, lengths, kept = [], [], [], []   # 'kept' records names for the cache;
    # must NOT clobber the glob list (old P2 bug)
    skipped = 0
    skips = dict(empty_label=0, label_too_long=0, label_too_long_matrix=0,
                 ink_unusable=0, too_few_points=0)
    t0 = time.time()
    for i, path in enumerate(files):
        if i and i % 20000 == 0:
            print(f"  [{split}] {i:,}/{len(files):,} files ({time.time() - t0:.0f}s)")
        ink = read_inkml_file(path)
        label = ink.annotations.get(label_key) or ink.annotations.get("label") or ""
        tokens = tokenize_expression(label)
        if not (1 <= len(tokens) <= cfg.MAX_LABEL_TOKENS):
            skipped += 1
            if not tokens:
                skips["empty_label"] += 1
            else:
                skips["label_too_long"] += 1
                if "matrix" in "".join(tokens):
                    skips["label_too_long_matrix"] += 1
            continue
        f = preprocess_ink(ink, cfg.HZ, cfg.MAX_POINTS, gap_clip=cfg.GAP_CLIP)
        if f is None:
            skipped += 1; skips["ink_unusable"] += 1
            continue
        if len(f) < len(tokens) + 2:                       # CTC needs T >= L (+ margin)
            skipped += 1; skips["too_few_points"] += 1
            continue
        feats.append(f.astype(np.float16))
        labels.append(tokens)
        lengths.append(len(f))
        kept.append(path.name)

    flat = np.concatenate(feats, 0) if feats else np.zeros((0, cfg.FEATURES_V2), np.float16)
    np.save(f_cache, flat)
    l_cache.write_text(json.dumps({"schema": 2, "gap_clip": cfg.GAP_CLIP,
                                   "labels": labels, "lengths": lengths,
                                   "skips": skips, "files": kept}))
    print(f"[{split}] parsed {len(labels):,} samples in {time.time() - t0:.0f}s "
          f"(skipped {skipped}: {skips})")
    return SplitData(flat, labels, lengths, skips, kept)


def load_all_splits(cfg: Config, paths) -> LoadedData:
    root, cache = paths.dataset_root, paths.cache_dir
    return LoadedData(
        train=load_split(root, "train", cfg, cache, limit=cfg.TRAIN_LIMIT),
        synthetic=load_split(root, "synthetic", cfg, cache, limit=cfg.SYNTHETIC_LIMIT),
        symbols=(load_split(root, "symbols", cfg, cache, limit=None, label_key="label")
                 if cfg.INCLUDE_SYMBOLS else None),
        valid=load_split(root, "valid", cfg, cache, limit=cfg.VALID_LIMIT),
        test=load_split(root, "test", cfg, cache, limit=cfg.TEST_LIMIT),
    )