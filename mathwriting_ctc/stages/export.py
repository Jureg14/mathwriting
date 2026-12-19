"""`export` stage: best checkpoint -> ONNX fp32/int8 + canonical JS copies in artifacts/."""

from __future__ import annotations

import json

from ..config import Config
from ..data.cache import load_split
from ..data.dataset import InkDataset
from ..data.vocab import encode, load_vocab, make_maps
from ..export import export_onnx
from ..jsassets import emit
from ..model import CTCTransformer
from ..paths import RunPaths
from ..runtime import environment
from ..training.checkpoint import BEST


def run(cfg: Config, paths: RunPaths, args) -> int:

    paths.ensure()
    if not paths.vocab.exists():
        raise SystemExit(f"no vocab at {paths.vocab} — run the `data` stage first")
    if not (paths.ckpt_dir / BEST).exists():
        raise SystemExit(f"no {BEST} in {paths.ckpt_dir} — run the `train` stage first")

    vocab = load_vocab(paths.vocab)
    tok2id, _ = make_maps(vocab)
    test = load_split(paths.dataset_root, "test", cfg, paths.cache_dir, limit=cfg.TEST_LIMIT)
    test_ds = InkDataset(test.flat, test.labels,
                         [encode(t, tok2id) for t in test.labels], test.lengths)

    model = CTCTransformer(cfg, len(vocab))
    from ..training.checkpoint import load_best_weights
    load_best_weights(model, paths.ckpt_dir)
    model.to("cpu").eval()                            # §22 exports from CPU

    from ..data.dataset import collate
    sample = collate([test_ds[i] for i in range(min(4, len(test_ds)))])
    report = export_onnx(model, sample, cfg, paths.artifacts_dir)
    js = emit(cfg, paths)

    doc = dict(export=report, js=js, environment=environment(paths), config=cfg.to_dict())
    (paths.artifacts_dir / "export_report.json").write_text(json.dumps(doc, indent=2),
                                                            encoding="utf-8")
    print("saved:", paths.artifacts_dir / "export_report.json")
    print("artifacts:", ", ".join(sorted(js)), "| vocab:", paths.vocab)
    return 0