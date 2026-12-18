import dataclasses

import numpy as np
import pytest

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.augment import augment_ink
from mathwriting_ctc.data.preprocess import PEN_CH, preprocess_ink
from mathwriting_ctc.data.inkml import ink_from_app
from mathwriting_ctc.metrics import ctc_min_len

IDS = [2, 3, 4, 5, 6]                      # x ^ { 2 } — ids are irrelevant to the transforms


def _pts(seed=0):
    rng = np.random.default_rng(seed)
    strokes, t0 = [], 0.0
    for _ in range(3):
        n = int(rng.integers(12, 20))
        t = t0 + np.cumsum(rng.integers(8, 16, n)).astype(float)
        strokes.append({"x": (np.cumsum(rng.standard_normal(n)) * 2).tolist(),
                        "y": np.cumsum(rng.standard_normal(n)).tolist(),
                        "t": t.tolist()})
        t0 = t[-1] + 250
    f = preprocess_ink(ink_from_app(strokes), 50, 1200)
    assert f is not None
    return f


@pytest.fixture(scope="module")
def cfg():
    return Config.build("smoke", n_gpu=1)


def test_deterministic_per_seed_epoch_index(cfg):
    pts = _pts(0)
    for ep in (0, 3):
        a = augment_ink(pts, IDS, np.random.default_rng((42, ep, 7)), cfg)
        b = augment_ink(pts, IDS, np.random.default_rng((42, ep, 7)), cfg)
        assert np.array_equal(a, b)


def test_sanity_battery_from_legacy_section_8(cfg):
    # the §8 checks, on synthetic v2 inks instead of the train store
    n_changed = 0
    for i in range(60):
        a = _pts(i)
        b = augment_ink(a, IDS, np.random.default_rng((42, 0, i)), cfg)
        assert b.shape[1] == cfg.FEATURES_V2 and np.isfinite(b).all(), "augmented ink is malformed"
        assert b[0, PEN_CH] == 1.0 and b[:, PEN_CH].sum() == a[:, PEN_CH].sum(), \
            "stroke-start pens must survive augmentation"
        assert len(b) >= min(len(a), ctc_min_len(IDS) + 2), "augmentation broke CTC feasibility"
        lo, hi = b[:, :2].min(0), b[:, :2].max(0)
        assert np.allclose((lo + hi) / 2, 0, atol=1e-3) and abs(float(max(hi - lo)) - 1) < 1e-3, \
            "augmented ink is not isotropically re-normalised"
        if not np.array_equal(a, b):
            n_changed += 1
    assert n_changed > 0, "augmentation never perturbed anything"


def test_epoch_changes_the_perturbation(cfg):
    pts = _pts(1)
    outs = {ep: augment_ink(pts, IDS, np.random.default_rng((42, ep, 5)), cfg) for ep in range(6)}
    assert any(not np.array_equal(outs[0], outs[e]) for e in range(1, 6))


def test_order_shuffle_is_a_permutation_of_strokes(cfg):
    cfg_o = dataclasses.replace(cfg, AUG_ORDER_P=1.0, AUG_PROB=0.0)
    pts = _pts(2)
    b = augment_ink(pts, IDS, np.random.default_rng((42, 0, 9)), cfg_o)
    assert len(b) == len(pts)
    assert b[:, PEN_CH].sum() == pts[:, PEN_CH].sum()
    sa = np.lexsort((pts[:, 1], pts[:, 0]))
    sb = np.lexsort((b[:, 1], b[:, 0]))
    assert np.allclose(pts[sa, :2], b[sb, :2])                # same point multiset
    assert np.allclose(np.sort(pts[:, 6]), np.sort(b[:, 6]))  # gaps travel with their strokes
    assert not np.array_equal(pts, b)


def test_disabled_augmentation_is_identity(cfg):
    cfg_off = dataclasses.replace(cfg, AUG_PROB=0.0, AUG_ORDER_P=0.0)
    pts = _pts(3)
    out = augment_ink(pts, IDS, np.random.default_rng((42, 0, 1)), cfg_off)
    assert out is pts                                          # untouched object returned