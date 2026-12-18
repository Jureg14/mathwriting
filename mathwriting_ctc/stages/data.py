"""`data` stage: download -> parse -> cache -> vocab -> §7b scan -> data report.

Torch-free; runs on CPU. Resume-by-rerun: every input is cached, so re-running
skips straight to whatever is missing.
"""

from __future__ import annotations

from ..config import Config
from ..data import cache as data_cache
from ..data.download import ensure_dataset, split_counts
from ..data.report import data_report
from ..data.scan import required_opener_scan
from ..data.vocab import build_vocab, make_maps, save_vocab
from ..paths import RunPaths


def run(cfg: Config, paths: RunPaths, args) -> int:
    paths.ensure()
    root = ensure_dataset(cfg, paths)
    for split, n in split_counts(root).items():
        print(f"  {split:10s} {n:>7,} inkml files")

    loaded = data_cache.load_all_splits(cfg, paths)
    sym_labels = loaded.symbols.labels if loaded.symbols is not None else []
    vocab, counter = build_vocab(loaded.train.labels, sym_labels, cfg.MIN_TOKEN_COUNT)
    tok2id, _ = make_maps(vocab)
    save_vocab(paths.vocab, vocab)
    print(f"vocab size: {len(vocab)} (incl. blank + unk)")
    print("most common tokens:", counter.most_common(15))

    # §7b: hard gate on full data, report on smoke (an excerpt legitimately lacks evidence)
    scan = required_opener_scan(loaded.label_lists(), strict=not cfg.smoke)
    print(scan.render())

    text = data_report(loaded, tok2id, cfg)
    (paths.log_dir / "data_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print("saved:", paths.log_dir / "data_report.txt", "| vocab:", paths.vocab)
    return 0