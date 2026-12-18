"""`train` stage: caches -> datasets -> model -> resumable training -> averaging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..data.augment import AugInkDataset, verify_augmentation
from ..data.cache import load_all_splits
from ..data.dataset import InkDataset
from ..data.oversample import apply_oversampling
from ..data.vocab import encode, load_vocab, make_maps
from ..model import CTCTransformer
from ..paths import RunPaths
from ..training import averaging
from ..training.loop import train


def run(cfg: Config, paths: RunPaths, args) -> int:
    import torch                                       # stage-local: keep the CLI light

    paths.ensure()
    if not paths.vocab.exists():
        raise SystemExit(f"no vocab at {paths.vocab} — run the `data` stage first")
    vocab = load_vocab(paths.vocab)
    tok2id, id2tok = make_maps(vocab)

    loaded = load_all_splits(cfg, paths)
    parts = [(loaded.train, "train"), (loaded.synthetic, "synthetic")]
    if loaded.symbols is not None:
        parts.append((loaded.symbols, "symbols"))
    feats = np.concatenate([sd.flat for sd, _ in parts], 0)
    labels = [t for sd, _ in parts for t in sd.labels]
    ids = [encode(t, tok2id) for t in labels]
    lens = [l for sd, _ in parts for l in sd.lengths]
    train_ds = InkDataset(feats, labels, ids, lens)

    if cfg.OVERSAMPLE_JSON:
        files = [n for sd, _ in parts for n in (sd.files or [])]
        doc = json.loads(Path(cfg.OVERSAMPLE_JSON).read_text())
        train_ds, stats = apply_oversampling(train_ds, files, doc, cfg.OVERSAMPLE_MAX_TIMES)
        print(f"oversampled: {stats['extra']} extra copies from "
              f"{Path(cfg.OVERSAMPLE_JSON).name} ({stats['hit']} hard samples hit, "
              f"{stats['miss']} names not in the train store — valid/test-split names match "
              "nothing by design)")

    valid_ds = InkDataset(loaded.valid.flat, loaded.valid.labels,
                          [encode(t, tok2id) for t in loaded.valid.labels], loaded.valid.lengths)
    train_loader_ds = AugInkDataset(train_ds, cfg, cfg.SEED) if cfg.AUG else train_ds
    print(f"train {len(train_ds):,} | valid {len(valid_ds):,}")
    if cfg.AUG:
        verify_augmentation(train_ds, train_loader_ds, cfg)

    if getattr(args, "check_multigpu", False):
        from ..training.multigpu_check import multigpu_check
        ok = multigpu_check(cfg, train_ds, len(vocab))
        return 0 if ok else 1

    model = CTCTransformer(cfg, len(vocab))           # fresh model; train() resumes from ckpt
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params / 1e6:.1f}M  (Google baseline: ~35M)")
    result = train(model, cfg, paths, train_ds, valid_ds, train_loader_ds,
                   n_human=len(loaded.train.labels), vocab=vocab, id2tok=id2tok)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    averaging.average_checkpoints(model, cfg, paths, valid_ds, id2tok)
    print(f"train stage done ({result.reason}) — final step {result.state.step}, "
          f"best valid-subset CER {result.state.best_cer:.4f}")
    return 0