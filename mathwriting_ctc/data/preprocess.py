"""Input representation v1 + v2 — legacy §6, exact port. Pure numpy, no torch, no I/O.

Pipeline: resample -> concatenate -> cap -> isotropic normalise -> v2 features.
`preprocess_ink_v1()` keeps the SHIPPED v1 behaviour byte-compatible: the parity
fixtures (§24b and the repo harness) pin both representations side by side.

Numerics contract (do not change without a plan): every transform computes in
float64 and stores to float32 exactly ONCE at the end — the JS mirror makes the
same single Float32Array store, which is what makes the bit-for-bit parity gate
possible at all.

Channel layout v2 (FEATURES_V2 = 8): 0 x, 1 y (isotropic), 2 yb, 3 dx, 4 dy,
5 pen, 6 gap, 7 valid. PEN_CH / PAD_CH index into it for augment / collate /
masking code.
"""

from __future__ import annotations

import math

import numpy as np

from .inkml import Ink, ink_from_app  # noqa: F401  (ink_from_app re-exported)

FEATURES_V2 = 8
PEN_CH = 5        # v2 channel indices; §10 (model) and §8 (augment) re-assert them
PAD_CH = 7
GAP_CLIP = 6.9088  # log1p(1000 ms): inter-stroke gaps saturate ~1 s (Config default)


def resample_stroke(xs, ys, ts, hz):
    """Resample one stroke to ~hz points/second by linear interpolation in time."""
    n = len(xs)
    if n <= 2:
        return xs, ys
    ts = np.maximum.accumulate(ts)                 # guard non-monotonic stamps
    dur = ts[-1] - ts[0]
    if dur <= 0:
        return xs, ys
    target = max(2, min(n, int(round(dur / 1000.0 * hz))))
    if target == n:
        return xs, ys
    tt = np.linspace(ts[0], ts[-1], target)
    return np.interp(tt, ts, xs), np.interp(tt, ts, ys)


def preprocess_ink_v1(ink: Ink, hz, max_points):
    """v1 (shipped model): Ink -> float32 array [T, 3] of (x_hat, y_hat, flag); None if unusable."""
    resampled = []
    for s in ink.strokes:
        if s.shape[1] == 0:
            continue
        x, y = resample_stroke(s[0], s[1], s[2], hz)
        resampled.append((x, y))
    if not resampled:
        return None

    pts = np.concatenate([np.stack([x, y], 1) for x, y in resampled], 0)     # [T, 2]
    sid = np.concatenate([np.full(len(x), i, dtype=np.int32) for i, (x, _) in enumerate(resampled)])
    T = len(pts)
    if T == 0:
        return None
    if T > max_points:
        keep = np.unique(np.linspace(0, T - 1, max_points).round().astype(int))
        pts, sid = pts[keep], sid[keep]
        T = len(pts)

    flag = np.zeros(T, dtype=np.float32)
    flag[0] = 1.0
    flag[1:] = (sid[1:] != sid[:-1]).astype(np.float32)

    mean = pts.mean(0)
    std = pts.std(0)
    std[std < 1e-6] = 1.0
    pts = (pts - mean) / std

    return np.concatenate([pts, flag[:, None]], 1).astype(np.float32)


def isotropic_norm(pts):
    """3a: [T,2] coords -> centred on the bbox midpoint, scaled so the LARGER side
    is 1.0 (aspect ratio survives). Floor rule identical to v1: side < 1e-6 -> 1.0."""
    lo = pts.min(0)
    hi = pts.max(0)
    c = (lo + hi) / 2.0
    s = max(hi[0] - lo[0], hi[1] - lo[1])
    if s < 1e-6:
        s = 1.0
    return (pts - c) / s


def baseline_y(pts_norm, sid):
    """Median normalised y of the longest present stroke (earliest on ties)."""
    best_si, best_n = -1, -1
    for si in np.unique(sid):
        n = int((sid == si).sum())
        if n > best_n:
            best_si, best_n = int(si), n
    ys = np.sort(pts_norm[sid == best_si, 1])
    m = len(ys) // 2
    return float(ys[m] if len(ys) % 2 else (ys[m - 1] + ys[m]) / 2.0)


def features_v2(pts, sid, gaps, gap_clip: float = GAP_CLIP):
    """[T,2] raw pixel coords (float64) + per-stroke gap values -> float32 [T, FEATURES_V2].
    Channels: 0 x, 1 y (isotropic), 2 yb, 3 dx, 4 dy, 5 pen, 6 gap, 7 valid.
    All arithmetic is float64; the float32 store happens exactly once at the end,
    mirroring the JS mirror's single Float32Array store."""
    X = isotropic_norm(pts)
    Y = X[:, 1]
    T = len(X)
    yb = Y - baseline_y(X, sid)
    dx = np.zeros(T)
    dy = np.zeros(T)
    dx[1:] = X[1:, 0] - X[:-1, 0]
    dy[1:] = Y[1:] - Y[:-1]
    start = np.zeros(T, bool)
    start[0] = True
    start[1:] = sid[1:] != sid[:-1]
    dx[start] = 0.0
    dy[start] = 0.0
    gap = np.where(start, gaps[sid], 0.0)
    pen = start.astype(np.float64)
    out = np.stack([X[:, 0], Y, yb, dx, dy, pen, gap, np.ones(T)], 1)
    return out.astype(np.float32)


def preprocess_ink(ink: Ink, hz, max_points, gap_clip: float = GAP_CLIP):
    """Ink -> float32 [T, FEATURES_V2]; None if unusable (input representation v2)."""
    resampled, spans = [], []
    for s in ink.strokes:
        if s.shape[1] == 0:
            continue
        ts = np.maximum.accumulate(s[2])
        spans.append((float(ts[0]), float(ts[-1])))
        x, y = resample_stroke(s[0], s[1], s[2], hz)
        resampled.append((x, y))
    if not resampled:
        return None

    pts = np.concatenate([np.stack([x, y], 1) for x, y in resampled], 0)     # [T, 2]
    sid = np.concatenate([np.full(len(x), i, dtype=np.int32) for i, (x, _) in enumerate(resampled)])
    if len(pts) == 0:
        return None
    if len(pts) > max_points:
        keep = np.unique(np.linspace(0, len(pts) - 1, max_points).round().astype(int))
        pts, sid = pts[keep], sid[keep]

    # Inter-stroke gaps from the ORIGINAL stamps (a stroke the cap removes simply
    # never contributes its gap row; first stroke: gap 0).
    gaps = np.zeros(len(resampled))
    for k in range(1, len(resampled)):
        g = max(0.0, spans[k][0] - spans[k - 1][1])
        gaps[k] = min(gap_clip, math.log1p(g))

    return features_v2(pts.astype(np.float64), sid.astype(np.int64), gaps, gap_clip)
