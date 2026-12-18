import numpy as np
import pytest

from mathwriting_ctc.report.analysis import (
    analyse, bootstrap_ci, coverage, family, flip_analysis, mine_hard_samples,
)


def test_analyse_core_numbers():
    refs = [["x", "{", "}"], ["1"]]
    hyps = [["x", "{", "}"], ["2"]]
    summ, ed, rl = analyse(refs, hyps, [30, 10], max_points=1200)
    assert summ["cer"] == 1 / 4 and summ["exact"] == 0.5
    assert summ["ed_hist"] == [1, 1, 0, 0, 0, 0]
    assert summ["ops"] == {"ok": 3, "sub": 1, "del": 0, "ins": 0}
    cats = {g["category"] for g in summ["groups"]}
    assert {"all", "tokens 1-5", "points <=200"} <= cats
    assert summ["brace_balanced_pred"] == 1.0


def test_bootstrap_ci_orders_and_is_seeded():
    ed = np.array([0, 1, 2, 0, 3]); rl = np.array([4, 4, 4, 4, 4])
    lo, hi = bootstrap_ci(ed, rl, B=300, seed=0)
    assert lo <= hi and 0 <= lo and hi <= 1
    assert bootstrap_ci(ed, rl, B=300, seed=0) == (lo, hi)


def test_family_taxonomy():
    assert family("sub", "x", "y") == "sub"
    assert family("sub", "X", "x") == "case"
    assert family("sub", "{", "}") == "structure"
    assert family("sub", "\\begin{matrix}", "x") == "matrix"
    assert family("ins", None, "|") == "bar-notation"
    assert family("sub", ".", "\\cdot") == "dot-cdot"
    assert family("del", "{", None) == "structure"


def test_mining_is_worst_first_and_schema_stable():
    refs = [["x", "y"], ["{"], ["a"]]
    hyps = [["x", "z"], ["}"], ["a"]]
    doc = mine_hard_samples(refs, hyps, ["f1.inkml", "f2.inkml", "f3.inkml"])
    assert doc["failingSamples"] == 2 and doc["totalOps"] == 2
    assert doc["hardSamples"][0]["file"] in ("f1.inkml", "f2.inkml")
    assert all({"file", "gt", "pred", "edits", "families"} <= set(h) for h in doc["hardSamples"])


def test_flip_analysis_counts():
    greedy = {0: {"i": 0, "ref": ["x"], "hyp": ["y"], "ed": 1},
              1: {"i": 1, "ref": ["a"], "hyp": ["a"], "ed": 0},
              2: {"i": 2, "ref": ["{"], "hyp": ["{"], "ed": 0}}
    beam = [{"i": 0, "ref": ["x"], "hyp": ["x"], "ed": 0},      # fixed
            {"i": 1, "ref": ["a"], "hyp": ["b"], "ed": 1},      # broke
            {"i": 2, "ref": ["{"], "hyp": ["{", "}"], "ed": 1}] # broke (also balances)
    fl = flip_analysis(greedy, beam)
    assert fl["fixed"] == 1 and fl["broke"] == 2
    assert fl["balanced_beam"] > fl["balanced_greedy"]
    assert 0 <= fl["sign_test_p"] <= 1


def test_coverage_counts_dropped_samples_as_misses(tmp_path):
    from mathwriting_ctc.report.analysis import split_files_for
    from tests.test_cache import write_split          # reuse the InkML writer
    write_split(tmp_path, "valid", [("a.inkml", "x"), ("b.inkml", "1")])
    files = split_files_for(tmp_path, "valid", None)
    assert len(files) == 2
    c = coverage(tmp_path, "valid", None, kept_refs=[["x"]], ed_sum=0)
    assert c["files"] == 2 and c["kept"] == 1 and c["tokens_all"] == 2
    assert c["cer_whole_split_conservative"] == 0.5   # dropped sample counted as all-wrong
    assert coverage(tmp_path / "nope", "valid", None, [["x"]], 0) is None