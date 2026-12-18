"""`parity` stage: fixtures + Node harnesses. A mismatch aborts — do not ship."""

from __future__ import annotations

from .. import jsassets
from ..config import Config
from ..parity import (run_harness, write_decoder_fixtures, write_feature_fixtures,
                      write_harnesses)
from ..data.vocab import load_vocab, make_maps
from ..paths import RunPaths


def run(cfg: Config, paths: RunPaths, args) -> int:
    paths.ensure()
    if not paths.vocab.exists():
        raise SystemExit(f"no vocab at {paths.vocab} — run the `data` stage first")
    vocab = load_vocab(paths.vocab)
    tok2id, _ = make_maps(vocab)

    src_dir = jsassets.canonical_dir()
    write_harnesses(cfg, paths.parity_dir, src_dir)
    fix = write_feature_fixtures(cfg, paths.parity_dir)

    synthetic_only = bool(getattr(args, "synthetic_only", False))
    if synthetic_only:
        rows = write_decoder_fixtures(cfg=cfg, vocab=vocab, tok2id=tok2id,
                                      parity_dir=paths.parity_dir)
        print(f"fixtures: {len(rows)} synthetic cases (no model) + {len(fix)} feature cases")
    else:
        import torch

        from ..data.cache import load_split
        from ..data.dataset import InkDataset
        from ..data.vocab import encode
        from ..model import CTCTransformer
        from ..training.checkpoint import BEST, load_best_weights

        if not (paths.ckpt_dir / BEST).exists():
            raise SystemExit(f"no {BEST} in {paths.ckpt_dir} — run `train` first, "
                             "or use --synthetic-only for the decoder-only fixtures")
        valid = load_split(paths.dataset_root, "valid", cfg, paths.cache_dir, limit=cfg.VALID_LIMIT)
        valid_ds = InkDataset(valid.flat, valid.labels,
                              [encode(t, tok2id) for t in valid.labels], valid.lengths)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CTCTransformer(cfg, len(vocab))
        load_best_weights(model, paths.ckpt_dir)
        model.to(device).eval()
        rows = write_decoder_fixtures(cfg=cfg, vocab=vocab, tok2id=tok2id,
                                      parity_dir=paths.parity_dir, model=model, dataset=valid_ds)
        print(f"fixtures: {len(rows)} decoder cases ({cfg.PARITY_N} real + synthetic) "
              f"+ {len(fix)} feature cases -> {paths.parity_dir}/")

    ok = True
    for name in ("parity_check.mjs", "feature_check.mjs"):
        r = run_harness(paths.parity_dir / name)
        if r is None:
            print(f"Node.js not found. Fixtures are written; install Node and run:\n"
                  f"    node {paths.parity_dir / name}")
            return 2
        print(r.stdout, end="")
        if r.stderr:
            print(r.stderr, end="")
        if r.returncode != 0:
            print(f"FAILED: {name} — JS does not match Python. Do not ship.")
            ok = False
        else:
            print(f"PASS: {name}")
    if ok:
        print("PARITY OK — JS decoder and JS preprocessing match Python")
    return 0 if ok else 1