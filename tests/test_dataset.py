import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mathwriting_ctc.data.dataset import InkDataset, collate, make_batch_indices
from mathwriting_ctc.data.preprocess import PAD_CH


def _ds():
    flat = np.concatenate([np.full((2, 8), 1, np.float16), np.full((3, 8), 2, np.float16)])
    return InkDataset(flat, [["x"], ["y", "z"]], [[2], [3, 4]], [2, 3])


def test_getitem_slices_and_upcasts():
    ds = _ds()
    pts, ids = ds[1]
    assert pts.dtype == np.float32 and pts.shape == (3, 8) and (pts == 2).all()
    assert ids == [3, 4]
    assert ds.offsets.tolist() == [0, 2, 5]


def test_batch_indices_partition_and_determinism():
    lengths = np.arange(20) + 5
    a = make_batch_indices(20, lengths, 6, seed=42)
    flat = np.concatenate(a)
    assert sorted(flat.tolist()) == list(range(20))           # exact partition
    assert [len(b) for b in a] == [6, 6, 6, 2]
    assert [b.tolist() for b in make_batch_indices(20, lengths, 6, seed=42)] == [b.tolist() for b in a]
    assert [b.tolist() for b in make_batch_indices(20, lengths, 6, seed=43)] != [b.tolist() for b in a]


def test_collate_pads_with_valid_zero():
    ds = _ds()
    pts, sl, tg, tl = collate([ds[0], ds[1]])
    assert pts.shape == (2, 3, 8)
    assert (pts[0, 2:, PAD_CH] == 0).all()          # padding rows of the shorter sample
    assert (pts[:, :2, PAD_CH] != 0).all()          # data rows stay marked valid
    assert sl.tolist() == [2, 3] and tg.tolist() == [2, 3, 4] and tl.tolist() == [1, 2]