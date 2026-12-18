"""Online augmentation (training only) — legacy §8, exact port.

Works on the cached v2 features. Geometric transforms act on the coordinate
channels; the derived channels (dx, dy, yb) are REBUILT afterwards from the
transformed coords, exactly like preprocess_ink() does, so an augmented sample
is always a valid input-v2 sample. Isotropic re-normalisation keeps the input
statistics identical to training.

RNG contract: AugInkDataset seeds each sample by (seed, epoch, index), so a
mid-epoch resume reproduces exactly the same augmented samples.
"""

from __future__ import annotations

import numpy as np

from ..metrics import ctc_min_len
from .dataset import InkDataset
from .preprocess import PEN_CH, baseline_y, isotropic_norm


def _sid_from_pen(pen):
    """Stroke id per point recovered from the pen channel (starts marked 1)."""
    return (np.cumsum(pen > 0.5) - 1).astype(np.int64)


def rebuild_v2_channels(xy, sid, pen, gap):
    """Transformed coords (normalised space, float64 [T,2]) -> isotropic re-norm +
    derived channels, exactly like features_v2(). pen / gap / valid survive."""
    xy = isotropic_norm(xy)
    T = len(xy)
    yb = xy[:, 1] - baseline_y(xy, sid)
    dx = np.zeros(T)
    dy = np.zeros(T)
    dx[1:] = xy[1:, 0] - xy[:-1, 0]
    dy[1:] = xy[1:, 1] - xy[:-1, 1]
    start = np.zeros(T, bool)
    start[0] = True
    start[1:] = sid[1:] != sid[:-1]
    dx[start] = 0.0
    dy[start] = 0.0
    out = np.stack([xy[:, 0], xy[:, 1], yb, dx, dy, pen.astype(np.float64), gap, np.ones(T)], 1)
    return out.astype(np.float32)


def augment_ink(pts, ids, rng, cfg):
    """pts: float32 [T, FEATURES_V2]. Geometric transforms edit the coordinate channels
    only; deltas / baseline offset are rebuilt from the transformed coords (pen / gap /
    valid survive; stroke starts are never dropped)."""
    xy, pen, gap = pts[:, :2].astype(np.float64), pts[:, PEN_CH], pts[:, PEN_CH + 1]
    T, min_T, changed = len(xy), ctc_min_len(ids) + 2, False
    if rng.random() < cfg.AUG_ORDER_P:                                 # 0) stroke-order shuffle
        # Real writers are not strictly left-to-right (fractions bottom-up, matrix
        # columns, return sweeps). Shuffling whole stroke blocks makes the encoder
        # order-robust. The permutation keeps every point inside its stroke, so T (and
        # CTC feasibility) is untouched; each block carries its own pen start and the
        # gap that preceded it in writing time; derived channels are rebuilt below.
        _sid = _sid_from_pen(pen)
        if int(_sid[-1]) + 1 > 1:
            _perm = rng.permutation(int(_sid[-1]) + 1)
            _order = np.concatenate([np.flatnonzero(_sid == p) for p in _perm])
            xy, pen, gap = xy[_order], pen[_order], gap[_order]
            changed = True
    if rng.random() < cfg.AUG_PROB and T > min_T:                      # 1) random point dropout
        keep = (rng.random(T) >= rng.uniform(0.0, cfg.AUG_DROP_MAX)) | (pen > 0.5)
        if keep.sum() >= min_T and not keep.all():
            xy, pen, gap, changed = xy[keep], pen[keep], gap[keep], True
    if rng.random() < cfg.AUG_PROB:                                    # 2) small rotation + slant
        th = np.deg2rad(rng.uniform(-cfg.AUG_ROTATE_DEG, cfg.AUG_ROTATE_DEG))
        k = rng.uniform(-cfg.AUG_SHEAR, cfg.AUG_SHEAR)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        xy, changed = xy @ (R @ np.array([[1.0, k], [0.0, 1.0]])).T, True
    if rng.random() < cfg.AUG_PROB:                                    # 3) pen jitter
        xy, changed = xy + rng.normal(0.0, cfg.AUG_JITTER, xy.shape), True
    if not changed:
        return pts
    return rebuild_v2_channels(xy, _sid_from_pen(pen), pen, gap)

def verify_augmentation(base_ds, aug_ds, cfg, n: int = 300, seed: int = 0) -> int:
    """The legacy §8 fail-loud battery, run before training starts. Returns the number
    of perturbed samples; raises AssertionError on any contract violation."""
    rs = np.random.default_rng(seed)
    idx = rs.choice(len(base_ds), min(n, len(base_ds)), replace=False)
    n_changed = 0
    for i in idx:
        a, ids = base_ds[int(i)]
        aug_ds.epoch = 0
        b, _ = aug_ds[int(i)]
        assert b.shape[1] == cfg.FEATURES_V2 and np.isfinite(b).all(), "augmented ink is malformed"
        assert b[0, PEN_CH] == 1.0 and b[:, PEN_CH].sum() == a[:, PEN_CH].sum(), \
            "stroke-start pens must survive augmentation"
        assert len(b) >= min(len(a), ctc_min_len(ids) + 2), "augmentation broke CTC feasibility"
        if not np.array_equal(a, b):
            n_changed += 1
        lo, hi = b[:, :2].min(0), b[:, :2].max(0)
        assert np.allclose((lo + hi) / 2, 0, atol=1e-3) and abs(float(max(hi - lo)) - 1) < 1e-3, \
            "augmented ink is not isotropically re-normalised"
    aug_ds.epoch = 0
    i0 = int(idx[0])
    first = aug_ds[i0][0]
    assert np.array_equal(first, aug_ds[i0][0]), "augmentation is not deterministic per (epoch, index)"
    print(f"augmentation OK: {n_changed}/{len(idx)} sampled inks perturbed, flags/CTC-length/"
          f"standardisation verified, deterministic per (epoch, index) — order shuffle "
          f"p={cfg.AUG_ORDER_P}")
    return n_changed

class AugInkDataset(InkDataset):
    """Same data as `base`, but every __getitem__ returns a randomly perturbed copy.
    The RNG is seeded by (seed, epoch, index): a mid-epoch resume therefore reproduces
    exactly the same augmented samples. Evaluation always uses the clean InkDataset;
    only the training DataLoader gets this one."""

    def __init__(self, base, cfg, seed):
        super().__init__(base.flat, base.labels, base.ids, base.lengths)
        self.cfg, self.seed, self.epoch = cfg, seed, 0

    def __getitem__(self, i):
        pts, ids = super().__getitem__(i)
        return augment_ink(pts, ids, np.random.default_rng((self.seed, self.epoch, int(i))),
                           self.cfg), ids