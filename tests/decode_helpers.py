"""Shared fixtures for tests/test_decode.py — the §12 self-test vocabulary, fixed.

The monolith's self-tests ran against the run's global vocab; the package tests
need a deterministic one. This vocab contains every token the grammar tests
touch (brackets, script openers, \frac, matrix env, langle pairing, letters),
so all fixture branches are exercised regardless of any dataset.
"""

import itertools
import math

import numpy as np

_TOKENS = ["{", "}", "x", "1", "^", "_", "\\frac", "\\begin{matrix}", "\\end{matrix}",
           "\\{", "\\}", "\\langle", "\\rangle", "|", "N"]

VOCAB = ["<blank>", "<unk>"] + sorted(_TOKENS)
TOK2ID = {t: i for i, t in enumerate(VOCAB)}

NEG = -1e30

O = TOK2ID["{"]
C = TOK2ID["}"]
A = TOK2ID["x"]
B = TOK2ID["\\begin{matrix}"]
E = TOK2ID["\\end{matrix}"]
CARET = TOK2ID["^"]
L = TOK2ID["\\langle"]
R = TOK2ID["\\rangle"]
P = TOK2ID["|"]
N_ID = TOK2ID["N"]          # present by construction; tests skip when a vocab lacks it


def mk(frames):
    """frames: list of {token_str: prob}; leftover mass -> blank. Legacy _mk."""
    lp = np.full((len(frames), len(VOCAB)), NEG)
    for t, d in enumerate(frames):
        rest = 1.0
        for k, p in d.items():
            lp[t, TOK2ID[k]] = math.log(p)
            rest -= p
        lp[t, 0] = math.log(max(rest, 1e-300))
    return lp


def bal(ids):
    """Balanced-brace check over token ids (the §12 _bal helper)."""
    o, c = TOK2ID.get("{"), TOK2ID.get("}")
    d = 0
    for i in ids:
        if i == o:
            d += 1
        elif i == c:
            d -= 1
            if d < 0:
                return False
    return d == 0


def _lse(a, b):
    # same log-sum-exp as mathwriting_ctc.decode._lse (exact match on the NEG shortcut)
    if a < b:
        a, b = b, a
    if a - b > 36.0:
        return a
    return a + math.log1p(math.exp(b - a))


def brute_force_labels(logp, blank=0):
    """Exact CTC label posteriors by enumerating every frame path (tiny T/V only)."""
    T, V = logp.shape
    scores = {}
    for path in itertools.product(range(V), repeat=T):
        s = float(sum(logp[t, c] for t, c in enumerate(path)))
        out, prev = [], -1
        for c in path:
            if c != prev and c != blank:
                out.append(c)
            prev = c
        k = tuple(out)
        scores[k] = _lse(scores.get(k, NEG), s)
    return scores
