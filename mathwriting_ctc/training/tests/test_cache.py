from pathlib import Path

import numpy as np
import pytest

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.cache import load_split

INKML = ('<inkml xmlns="http://www.w3.org/2003/InkML">'
         '{traces}<annotation type="{key}">{label}</annotation></inkml>')


def _trace(xs, ys, ts):
    return "<trace>" + ",".join(f"{x} {y} {t}" for x, y, t in zip(xs, ys, ts)) + "</trace>"


STROKE = _trace([0, 3, 6, 9, 12], [0, 1, 0, 1, 0], [0, 20, 40, 60, 80])
STROKE2 = _trace([30, 33, 36], [5, 6, 5], [300, 320, 340])


def write_split(root: Path, split: str, names_labels, key="normalizedLabel"):
    d = root / split
    d.mkdir(parents=True, exist_ok=True)
    for name, label in names_labels:
        (d / name).write_text(INKML.format(traces=STROKE + STROKE2, key=key, label=label),
                              encoding="utf-8")


@pytest.fixture()
def cfg():
    return Config.build("smoke", n_gpu=1)


def test_parse_cache_roundtrip_and_format(tmp_path, cfg):
    write_split(tmp_path, "train", [(f"f{i}.inkml", "x") for i in range(4)])
    cache = tmp_path / "cache"
    a = load_split(tmp_path, "train", cfg, cache)
    assert len(a.labels) == 4 and a.flat.dtype == np.float16
    assert a.flat.shape[1] == cfg.FEATURES_V2
    assert a.files == [f"f{i}.inkml" for i in range(4)]       # sorted, store order
    assert a.skips == dict(empty_label=0, label_too_long=0, label_too_long_matrix=0,
                           ink_unusable=0, too_few_points=0)
    tag = f"train_all_hz{cfg.HZ}_mp{cfg.MAX_POINTS}_ml{cfg.MAX_LABEL_TOKENS}_f{cfg.FEATURES_V2}"
    assert (cache / f"{tag}.features.fp16.npy").exists() and (cache / f"{tag}.meta.json").exists()
    b = load_split(tmp_path, "train", cfg, cache)             # cache hit
    assert np.array_equal(a.flat, b.flat) and a.labels == b.labels and a.lengths == b.lengths


def test_zero_sample_cache_is_stale_and_repaired(tmp_path, cfg):
    write_split(tmp_path, "train", [("a.inkml", "x")])
    cache = tmp_path / "cache"
    load_split(tmp_path, "train", cfg, cache)
    meta = next(cache.glob("*.meta.json"))
    import json
    doc = json.loads(meta.read_text(encoding="utf-8"))
    doc.update(labels=[], lengths=[], files=[])
    meta.write_text(json.dumps(doc), encoding="utf-8")
    out = load_split(tmp_path, "train", cfg, cache)           # deletes + re-parses
    assert len(out.labels) == 1


def test_missing_split_fails_loudly_and_writes_no_cache(tmp_path, cfg):
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="no \\*.inkml files"):
        load_split(tmp_path, "valid", cfg, cache)
    assert not list(cache.glob("valid_*"))


def test_limit_uses_stride_selection(tmp_path, cfg):
    write_split(tmp_path, "train", [(f"f{i:02d}.inkml", "x") for i in range(10)])
    out = load_split(tmp_path, "train", cfg, tmp_path / "cache", limit=3)
    names = sorted(f"f{i:02d}.inkml" for i in range(10))
    assert out.files == names[::3][:3]                        # legacy stride sampling
    assert len(out.labels) == 3


def test_skip_reasons(tmp_path, cfg):
    write_split(tmp_path, "train", [
        ("good.inkml", "x"),
        ("empty.inkml", ""),
        ("long.inkml", "+".join(["x"] * (cfg.MAX_LABEL_TOKENS + 1))),
    ])
    out = load_split(tmp_path, "train", cfg, tmp_path / "cache")
    assert len(out.labels) == 1
    assert out.skips["empty_label"] == 1 and out.skips["label_too_long"] == 1


def test_too_few_points_is_skipped(tmp_path, cfg):
    d = tmp_path / "train"
    d.mkdir()
    tiny = _trace([0, 1, 2], [0, 1, 0], [0, 20, 40])          # resamples to 2 points
    (d / "tiny.inkml").write_text(INKML.format(traces=tiny, key="normalizedLabel",
                                               label="x^{2}+1"), encoding="utf-8")   # 7 tokens > 2 - 2
    out = load_split(tmp_path, "train", cfg, tmp_path / "cache")
    assert len(out.labels) == 0 and out.skips["too_few_points"] == 1


def test_symbols_use_the_label_key(tmp_path, cfg):
    write_split(tmp_path, "symbols", [("s0.inkml", "\\odot")], key="label")
    out = load_split(tmp_path, "symbols", cfg, tmp_path / "cache", label_key="label")
    assert out.labels == [["\\odot"]]