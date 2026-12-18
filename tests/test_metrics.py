from mathwriting_ctc.data.inkml import tokenize_expression
from mathwriting_ctc.metrics import (
    align_ops,
    ctc_min_len,
    is_balanced,
    is_matrixlike,
    levenshtein,
    matrix_entries_plain,
    pts_bucket,
    seeded_subset,
    tok_bucket,
    token_cer,
)


def test_levenshtein():
    assert levenshtein([], []) == 0
    assert levenshtein(list("abc"), list("abc")) == 0
    assert levenshtein(list("abc"), list("axc")) == 1
    assert levenshtein(list("abc"), []) == 3
    assert levenshtein(list("kitten"), list("sitting")) == 3


def test_token_cer_matches_the_legacy_selfcheck():
    pairs = [(r"\frac{1}{2}", r"\frac{1}{2}"), (r"x^{2}+1", r"x^{2}+2"), (r"\alpha", "a")]
    refs = [tokenize_expression(t) for t, _ in pairs]
    hyps = [tokenize_expression(h) for _, h in pairs]
    assert token_cer(refs, hyps) == 2 / 15            # edits 0+1+1 over 7+7+1 tokens


def test_align_ops_roundtrip_and_distance():
    ref = list("a{b}c")
    hyp = list("a{xc}")
    ops, ed = align_ops(ref, hyp)
    assert ed == levenshtein(ref, hyp) == 3
    rebuilt = [h for op, _, h in ops if op in ("ok", "sub", "ins")]
    assert rebuilt == hyp
    assert sum(op in ("sub", "del", "ins") for op, _, _ in ops) == ed


def test_is_balanced():
    assert is_balanced(["{", "x", "}"])
    assert not is_balanced(["}", "x"])
    assert not is_balanced(["{", "x"])
    assert is_balanced(["{", "{", "}", "}"])
    assert not is_balanced(["{", "}", "}"])


def test_ctc_min_len_counts_equal_neighbours():
    assert ctc_min_len([1, 1, 2]) == 4
    assert ctc_min_len([1, 2, 3]) == 3


def test_buckets_boundaries():
    assert tok_bucket(5) == "tokens 1-5"
    assert tok_bucket(81) == "tokens 81+"
    assert pts_bucket(1200, 1200) == "points >= 1200 (thinned)"
    assert pts_bucket(801, 1200) == "points 801-1199"
    assert pts_bucket(200, 1200) == "points <=200"


def test_matrix_helpers():
    assert is_matrixlike(tokenize_expression(r"\begin{matrix}1&2\end{matrix}"))
    assert matrix_entries_plain(tokenize_expression(r"\begin{matrix}1&2\\3&4\end{matrix}"))
    assert not matrix_entries_plain(tokenize_expression(r"\begin{matrix}x&y\end{matrix}"))


def test_seeded_subset_deterministic_and_salt_separates():
    a = seeded_subset(10, 1000, seed=42)
    assert a == seeded_subset(10, 1000, seed=42)
    assert a == sorted(a) and len(a) == 10
    assert seeded_subset(10, 1000, seed=42, salt=7) != a
    assert seeded_subset(5000, 100, seed=1) == list(range(100))   # n clamps