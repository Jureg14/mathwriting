import numpy as np
import pytest

from mathwriting_ctc.data.dataset import InkDataset
from mathwriting_ctc.data.oversample import apply_oversampling


def _store():
    flat = np.concatenate([np.full((4, 8), 1, np.float16),
                           np.full((5, 8), 2, np.float16),
                           np.full((6, 8), 3, np.float16)])
    ds = InkDataset(flat, [["x"], ["y"], ["z"]], [[2], [3], [4]], [4, 5, 6])
    return ds, ["a.inkml", "b.inkml", "c.inkml"]


def test_edits_scale_times_and_explicit_wins():
    ds, files = _store()
    doc = {"hardSamples": [
        {"file": "sub/a.inkml", "edits": 16},          # 1 + 16//8 = 3 copies
        {"file": "b.inkml", "times": 2},
        {"file": "not-in-store.inkml", "edits": 40},   # bench/test-split names miss by design
    ]}
    new, stats = apply_oversampling(ds, files, doc, max_times=4)
    assert stats == dict(extra=3, hit=2, miss=1)
    assert len(new) == 6
    assert [l for l in new.labels] == [["x"]] * 3 + [["y"]] * 2 + [["z"]]
    assert int(new.lengths.sum()) == 3 * 4 + 2 * 5 + 6


def test_max_times_caps_repeats():
    ds, files = _store()
    new, stats = apply_oversampling(ds, files, [{"file": "c.inkml", "times": 99}], max_times=4)
    assert len(new) == 1 + 1 + 4 and stats["extra"] == 3


def test_plain_list_schema_and_missing_names_guard():
    ds, files = _store()
    with pytest.raises(AssertionError, match="file names"):
        apply_oversampling(ds, [], [{"file": "a.inkml"}], 4)
    with pytest.raises(ValueError, match="hardSamples"):
        apply_oversampling(ds, files, {"nope": 1}, 4)