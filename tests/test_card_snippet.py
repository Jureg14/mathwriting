"""The model card's Python preprocessing snippet must be bit-identical to data.preprocess.
This is the gate the monolith never had (the snippet was a third, untested copy)."""

import numpy as np
import pytest

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.inkml import ink_from_app
from mathwriting_ctc.data.preprocess import preprocess_ink
from mathwriting_ctc.report.card import PREPROCESS_PY


def _snippet_fn(cfg):
    src = (PREPROCESS_PY.replace("@HZ@", str(cfg.HZ)).replace("@MAXP@", str(cfg.MAX_POINTS))
                        .replace("@GAPCLIP@", str(cfg.GAP_CLIP)))
    ns = {"np": np}
    exec(src, ns)                                     # defines preprocess() only — no ort, no I/O
    return ns["preprocess"]


def _cases(seed=7):
    rng = np.random.default_rng(seed)
    def walk(n, t0, dt):
        t = t0 + np.cumsum(rng.integers(dt - 3, dt + 4, n)).astype(float)
        return (np.cumsum(rng.standard_normal(n)) * 2).tolist(), \
               np.cumsum(rng.standard_normal(n)).tolist(), t.tolist()
    x1, y1, t1 = walk(14, 0, 20)
    x2, y2, t2 = walk(9, t1[-1] + 240, 25)           # 240 ms gap
    x3, y3, t3 = walk(6, t2[-1] + 1500, 30)          # >1 s gap (clamp path)
    normal = [{"x": x1, "y": y1, "t": t1}, {"x": x2, "y": y2, "t": t2}, {"x": x3, "y": y3, "t": t3}]
    big = [{"x": (np.cumsum(rng.standard_normal(2500)) * 2).tolist(),
            "y": np.cumsum(rng.standard_normal(2500)).tolist(),
            "t": np.cumsum(rng.integers(8, 14, 2500)).astype(float).tolist()}]
    return [("normal", normal), ("cap", big)]


@pytest.mark.parametrize("mode", ["full", "smoke"])
def test_snippet_matches_preprocess_ink_bit_for_bit(mode):
    cfg = Config.build(mode, n_gpu=1)
    fn = _snippet_fn(cfg)
    for name, strokes in _cases():
        want = preprocess_ink(ink_from_app(strokes), cfg.HZ, cfg.MAX_POINTS, gap_clip=cfg.GAP_CLIP)
        got = fn(strokes)
        assert got.shape == (1,) + want.shape, name
        assert np.array_equal(got[0], want), f"{name}: card snippet drifted from preprocess_ink"


def test_snippet_caps_at_max_points():
    cfg = Config.build("smoke", n_gpu=1)
    fn = _snippet_fn(cfg)
    got = fn(_cases()[1][1])
    assert got.shape[1] <= cfg.MAX_POINTS