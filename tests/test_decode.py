import numpy as np
import pytest
from decode_helpers import CARET, N_ID, TOK2ID, VOCAB, A, B, C, E, L, O, P, R, bal, brute_force_labels, mk

from mathwriting_ctc.decode import build_bracket_maps, build_grammar, ctc_beam_decode, stack_of


@pytest.fixture(scope="module")
def G():
    return {"legacy": build_grammar(TOK2ID, kind="legacy"), "v2": build_grammar(TOK2ID, kind="v2")}


def test_bracket_maps(G):
    legacy = build_bracket_maps(TOK2ID)
    assert legacy[O] == C and legacy[B] == E and L not in legacy
    assert G["v2"]["open"][L] == R                                  # v2 adds langle pairing
    assert set(G["v2"]["required"]) == {TOK2ID["^"], TOK2ID["_"], TOK2ID["\\frac"]}


def test_1_plain_beam_exact_vs_brute_force(G):
    rng = np.random.default_rng(0)
    lp = rng.standard_normal((4, 4))
    lp -= np.log(np.exp(lp).sum(-1, keepdims=True))
    true = brute_force_labels(lp)
    got = ctc_beam_decode(lp, beam=512, topk=0, blank_thresh=1.0, use_stack=False,
                          grammar=G["legacy"], return_hyps=True)
    assert set(true) <= set(got)
    assert all(abs(got[k] - s) < 1e-8 for k, s in true.items())


def test_2_classic_greedy_failure(G):
    import math
    NEG = -1e30
    lp = np.array([[math.log(.6), math.log(.4), NEG, NEG]] * 2)
    assert ctc_beam_decode(lp, beam=8, topk=0, blank_thresh=1.0, use_stack=False,
                           grammar=G["legacy"]) == [1]


def test_3_trailing_closer_rescued(G):
    lp = mk([{"{": .95}, {"x": .95}, {"}": .20}])
    assert ctc_beam_decode(lp, use_stack=False, grammar=G["v2"]) == [O, A]
    assert ctc_beam_decode(lp, use_stack=True, autoclose=False, grammar=G["legacy"]) == [O, A, C]
    assert ctc_beam_decode(lp, grammar=G["v2"]) == [O, A, C]


def test_4_stray_closer_blocked(G):
    lp = mk([{"}": .9}, {"x": .9}])
    assert C in ctc_beam_decode(lp, use_stack=False, grammar=G["v2"])
    assert C not in ctc_beam_decode(lp, grammar=G["v2"])


def test_5_env_closed_before_outer_brace(G):
    lp = mk([{"{": .9}, {"\\begin{matrix}": .9}, {"x": .9}])
    assert ctc_beam_decode(lp, stack_pen=1.0, grammar=G["v2"]) == [O, B, A, E, C]


def test_6_escaped_braces_are_literals(G):
    lp = mk([{"\\{": .9}, {"x": .9}, {"\\}": .9}])
    out = ctc_beam_decode(lp, grammar=G["v2"])
    assert out == [TOK2ID["\\{"], A, TOK2ID["\\}"]]
    assert stack_of(out, G["legacy"]) == ()


def test_7_repeat_opener_via_blank_pushes_twice(G):
    lp = mk([{"{": .9}, {}, {"{": .9}, {"x": .9}])
    assert ctc_beam_decode(lp, stack_pen=1.0, grammar=G["v2"]) == [O, O, A, C, C]


def test_7b_high_stack_pen_can_outvote_acoustics(G):
    lp = mk([{"{": .9}, {"\\begin{matrix}": .9}, {"x": .9}])
    assert ctc_beam_decode(lp, stack_pen=3.0, grammar=G["v2"]) == [A]
    assert ctc_beam_decode(lp, stack_pen=1.0, grammar=G["v2"]) == [O, B, A, E, C]


def test_8_random_logits_always_balanced(G):
    bias = np.full(len(VOCAB), -6.0)
    for t in ("{", "}", "x", "1", "^", "\\frac", "\\begin{matrix}", "\\end{matrix}"):
        bias[TOK2ID[t]] = 2.0
    ns = nv2 = nb = 0
    for s in range(12):
        lp = np.random.default_rng(s).standard_normal((40, len(VOCAB))) + bias
        lp -= np.log(np.exp(lp).sum(-1, keepdims=True))
        ns += bal(ctc_beam_decode(lp, use_stack=True, grammar=G["legacy"]))
        nv2 += bal(ctc_beam_decode(lp, use_stack=True, grammar=G["v2"]))
        nb += bal(ctc_beam_decode(lp, use_stack=False, grammar=G["v2"]))
    assert ns == 12 and nv2 == 12 and nb < 12


def test_9_deterministic(G):
    lp = mk([{"{": .95}, {"x": .95}, {"}": .20}])
    assert ctc_beam_decode(lp, grammar=G["v2"]) == ctc_beam_decode(lp, grammar=G["v2"])


def test_v2_1_dropped_brace_after_caret_repaired(G):
    lp = mk([{"^": .9}, {"x": .8}, {"{": .9}, {"x": .9}, {}])
    assert ctc_beam_decode(lp, grammar=G["v2"]) == [CARET, O, A, C]
    assert ctc_beam_decode(lp, grammar=G["legacy"]) != [CARET, O, A, C]


@pytest.mark.skipif(N_ID is None, reason="vocab lacks 'N'")
def test_v2_2_frac_second_group_forced(G):
    lp = mk([{"\\frac": .99}, {"{": .9}, {"N": .9}, {"}": .8}, {"{": .6}, {"N": .9}, {}])
    assert ctc_beam_decode(lp, grammar=G["v2"]) == [TOK2ID["\\frac"], O, N_ID, C, O, N_ID, C]


def test_v2_3_frac_at_eos_repairs_to_renderable(G):
    lp = mk([{"\\frac": .9}, {"{": .9}, {"x": .9}, {"}": .3}])
    got = ctc_beam_decode(lp, grammar=G["v2"])
    assert got == [TOK2ID["\\frac"], O, A, C, O, C] and bal(got)


def test_v2_4_langle_pairing_and_ket_bar(G):
    assert ctc_beam_decode(mk([{"\\langle": .9}, {"x": .9}]), stack_pen=1.0, grammar=G["v2"]) == [L, A, R]
    assert ctc_beam_decode(mk([{"|": .9}, {"\\rangle": .9}, {"x": .9}]), grammar=G["v2"]) == [P, R, A]
    assert R not in ctc_beam_decode(mk([{"\\rangle": .9}, {"x": .9}]), grammar=G["v2"])


def test_v2_5_caret_caret_illegal_and_repaired(G):
    lp = mk([{"^": .9}, {}, {"^": .9}, {}])
    assert ctc_beam_decode(lp, grammar=G["v2"]) == [CARET, O, C]
    assert ctc_beam_decode(lp, grammar=G["legacy"]) == [CARET, CARET]


def test_nbest_dedupes_after_autoclose(G):
    # stack_pen=1.0: the unclosed '{x' prefix must out-rank the stack-free 'x'
    # (with the default pen 3.0 the documented test-7b tradeoff prefers 'x')
    lp = mk([{"{": .9}, {"x": .9}])
    out = ctc_beam_decode(lp, grammar=G["v2"], nbest=4, stack_pen=1.0)
    assert len(out) >= 1 and out[0]["ids"][-1] == C
    keys = [tuple(c["ids"]) for c in out]
    assert len(keys) == len(set(keys))


def test_grammar_is_required():
    with pytest.raises(ValueError, match="grammar"):
        ctc_beam_decode(np.zeros((2, 3)))