import numpy as np

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.cache import LoadedData, SplitData
from mathwriting_ctc.data.report import data_report


def _sd(labels, lens, skips):
    return SplitData(np.zeros((sum(lens), 8), np.float16), labels, lens, skips,
                     [f"f{i}.inkml" for i in range(len(labels))])


def test_report_sections():
    train = _sd([["x", "{", "}"], ["\\frac", "{", "1", "}", "{", "2", "}"]], [30, 40],
                dict(empty_label=1, label_too_long=0, label_too_long_matrix=0,
                     ink_unusable=0, too_few_points=0))
    empty = _sd([], [], dict(empty_label=0, label_too_long=0, label_too_long_matrix=0,
                             ink_unusable=0, too_few_points=0))
    loaded = LoadedData(train, empty, None, empty, empty)
    cfg = Config.build("smoke", n_gpu=1)
    tok2id = {"x": 2, "{": 3, "}": 4, "1": 5, "2": 6}           # \\frac is OOV
    text = data_report(loaded, tok2id, cfg)
    assert "=== samples kept, per split ===" in text
    assert "CTC-infeasible" in text and "empty_label=1" in text
    assert "OOV tokens 1/10" in text                            # \\frac once, 10 ref tokens
    assert "not directly comparable to the paper's" in text