"""Shared evaluation helpers — legacy §11 plus the §19/§25/§28 duplicates, deduped.

One definition each of Levenshtein, alignment, balance, buckets and seeded
subsets. Cells that must score the SAME samples call seeded_subset with the
same (seed, salt) — §25 and §26 both use salt=7.
"""

from __future__ import annotations

import numpy as np


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def token_cer(refs, hyps) -> float:
    total_ed = sum(levenshtein(r, h) for r, h in zip(refs, hyps))
    total_len = sum(len(r) for r in refs)
    return total_ed / max(1, total_len)


def align_ops(ref, hyp):
    """Levenshtein alignment -> (list of (op, ref_tok, hyp_tok), edit_distance)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1])); i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1])); j -= 1
    return ops[::-1], d[n][m]


def is_balanced(tokens) -> bool:
    """True iff every '{' has a matching later '}' in nesting order (token strings, not ids)."""
    depth = 0
    for t in tokens:
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def seeded_subset(n: int, total: int, seed: int, salt: int = 0) -> list[int]:
    """Seeded random subset (sorted) of range(total)."""
    n = min(n, total)
    return sorted(np.random.default_rng(seed + salt).choice(total, n, replace=False).tolist())


def ctc_min_len(ids) -> int:
    """Shortest input CTC can align to this label: one frame per token + one blank
    between equal neighbours."""
    return len(ids) + sum(1 for a, b in zip(ids[:-1], ids[1:]) if a == b)


def min_frames_needed(tokens) -> int:
    return ctc_min_len(tokens)


def is_matrixlike(tokens) -> bool:
    return "matrix" in "".join(tokens)            # matrix / pmatrix / bmatrix / vmatrix ...


def matrix_entries_plain(tokens) -> bool:
    """True if, after removing environment/separator tokens, only digits / sign / decimal remain."""
    def noise(t):
        return ("matrix" in t) or t in ("\\begin", "\\end", "{", "}", "&", "\\\\")
    rest = [t for t in tokens if not noise(t)]
    return all(t.isdigit() or t in ("-", ".", ",") for t in rest)


_TOK_B = ((5, "1-5"), (10, "6-10"), (20, "11-20"), (40, "21-40"), (80, "41-80"))
_PTS_B = ((200, "<=200"), (400, "201-400"), (800, "401-800"))
TOK_ORDER = [f"tokens {nm}" for _, nm in _TOK_B] + ["tokens 81+"]


def pts_order(max_points: int) -> list[str]:
    return [f"points {nm}" for _, nm in _PTS_B] + [
        f"points 801-{max_points - 1}", f"points >= {max_points} (thinned)"]


def tok_bucket(n: int) -> str:
    for hi, name in _TOK_B:
        if n <= hi:
            return f"tokens {name}"
    return "tokens 81+"


def pts_bucket(T: int, max_points: int) -> str:
    if T >= max_points:
        return f"points >= {max_points} (thinned)"
    for hi, name in _PTS_B:
        if T <= hi:
            return f"points {name}"
    return f"points 801-{max_points - 1}"