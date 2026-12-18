import math

import numpy as np
import pytest

from mathwriting_ctc.data.preprocess import (
    FEATURES_V2,
    GAP_CLIP,
    baseline_y,
    ink_from_app,
    isotropic_norm,
    preprocess_ink,
    preprocess_ink_v1,
    resample_stroke,
)


def _ink(strokes):
    return ink_from_app(strokes)


def test_resample_target_count_50hz():
    # a stroke with enough points gets thinned to the 50 Hz target: 1 s -> 50 points
    n = 100
    xs = np.linspace(0.0, 10.0, n); ys = np.zeros(n); ts = np.linspace(0.0, 1000.0, n)
    x, _ = resample_stroke(xs, ys, ts, 50)
    assert len(x) == 50                       # 1 s at 50 Hz


def test_resample_never_upsamples_short_strokes():
    xs = np.array([0.0, 1.0]); ys = np.array([0.0, 1.0]); ts = np.array([0.0, 5000.0])
    x, y = resample_stroke(xs, ys, ts, 50)
    assert len(x) == 2                        # min(n, ...) caps at the original count


def test_resample_monotonic_guard():
    xs = np.array([0.0, 2.0, 4.0]); ys = np.zeros(3)
    ts = np.array([50.0, 40.0, 45.0])         # non-monotonic
    x, _ = resample_stroke(xs, ys, ts, 50)
    assert np.isfinite(x).all()


def test_v1_flags_and_standardisation():
    f = preprocess_ink_v1(_ink([
        {"x": [0, 3, 6], "y": [0, 1, 0], "t": [0, 20, 40]},
        {"x": [30, 33], "y": [5, 6], "t": [300, 320]},
    ]), 50, 1200)
    assert f.dtype == np.float32 and f.shape[1] == 3
    assert f[0, 2] == 1.0                     # first point starts a stroke
    assert f[:, 2].sum() == 2.0               # two stroke starts
    assert abs(f[:, 0].mean()) < 1e-6 and abs(f[:, 1].std() - 1) < 1e-3


def test_v1_empty_returns_none():
    assert preprocess_ink_v1(_ink([]), 50, 1200) is None


def test_v2_layout_and_contracts():
    f = preprocess_ink(_ink([
        {"x": [0, 3, 6, 9], "y": [0, 1, 0, 1], "t": [0, 20, 40, 60]},
        {"x": [30, 33, 36], "y": [5, 6, 5], "t": [300, 320, 340]},   # 240 ms gap
    ]), 50, 1200)
    assert f.dtype == np.float32 and f.shape[1] == FEATURES_V2
    assert (f[:, 7] == 1.0).all()                                   # valid
    assert f[:, 5].sum() == 2.0                                     # pen starts
    starts = f[:, 5] > 0.5
    assert (f[starts, 3] == 0).all() and (f[starts, 4] == 0).all()  # deltas zero at starts
    gap_row = f[f[:, 5] > 0.5][1]
    assert gap_row[6] == pytest.approx(math.log1p(240.0), rel=1e-6) # gap from ORIGINAL stamps
    lo, hi = f[:, :2].min(0), f[:, :2].max(0)
    assert np.allclose((lo + hi) / 2, 0, atol=1e-6)                 # isotropic: bbox centred
    assert float(max(hi - lo)) == pytest.approx(1.0, rel=1e-6)      # larger side == 1


def test_v2_gap_clamps_at_one_second():
    f = preprocess_ink(_ink([
        {"x": [0, 1], "y": [0, 1], "t": [0, 20]},
        {"x": [5, 6], "y": [2, 3], "t": [5000, 5020]},
    ]), 50, 1200)
    assert f[f[:, 5] > 0.5][1][6] == pytest.approx(GAP_CLIP)


def test_v2_cap_keeps_at_most_max_points():
    rng = np.random.default_rng(0)
    n = 3000
    t = np.cumsum(rng.integers(8, 14, n)).astype(float)
    f = preprocess_ink(_ink([{"x": (np.cumsum(rng.standard_normal(n)) * 2).tolist(),
                              "y": np.cumsum(rng.standard_normal(n)).tolist(),
                              "t": t.tolist()}]), 50, 1200)
    assert len(f) <= 1200


def test_baseline_is_median_of_longest_stroke():
    pts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0],   # longest (4 pts)
                    [5.0, 100.0]])                                    # decoy, 1 pt
    sid = np.array([0, 0, 0, 0, 1])
    assert baseline_y(pts, sid) == pytest.approx((2.0 + 4.0) / 2)     # even count -> mean of middle two


def test_isotropic_floor_on_degenerate_bbox():
    pts = np.array([[4.0, 7.0], [4.0, 7.0]])
    X = isotropic_norm(pts)
    assert np.isfinite(X).all() and abs(X).max() == 0.0