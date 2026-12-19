"""Baseline scorecard — the three weakness cuts, as pure functions.

This module classifies, counts and renders; the stage (`stages/scorecard.py`)
runs the model / ONNX and feeds it refs + hyps. Everything is token-level, the
same currency as `metrics.token_cer` / `align_ops`, so the numbers here compose
with every existing eval artifact (eval_summary.json, onnx_decoder_eval.json).

Cut (a) confusion pairs   : top (op, ref->hyp) edit pairs over `align_ops`.
Cut (b) class CER         : CER per expression class decided from the REFERENCE
                            (matrix > fraction > sqrt > sup_sub > braced > simple),
                            so every model is graded on identical groups.
Cut (c) deltas            : computed by the stage from the variant rows; the
                            verdict thresholds live here (`quant_verdicts`) so
                            tests and the markdown renderer agree on them.
"""

from __future__ import annotations

from collections import Counter

from .metrics import align_ops, is_matrixlike, levenshtein, tok_bucket

#: Tokens whose edits are "structural" — the mis-nesting / missing-group failure
#: mode the MathWriting paper calls out, as opposed to plain symbol confusion.
STRUCT_TOKENS = frozenset(("{", "}", "^", "_", "\\frac", "\\sqrt", "&", "\\\\"))

CLASS_ORDER = ("simple", "sup_sub", "braced", "sqrt_root", "fraction", "matrix")


def classify_expression(tokens) -> str:
    """Expression class from the REFERENCE token list. Precedence fixed: a sample
    with \\frac and ^ counts as fraction (the harder class) — the goal is groups
    that are stable across models, not mutually exclusive grammars."""
    if is_matrixlike(tokens) or "&" in tokens or "\\\\" in tokens:
        return "matrix"
    if "\\frac" in tokens:
        return "fraction"
    if "\\sqrt" in tokens:
        return "sqrt_root"
    if "^" in tokens or "_" in tokens:
        return "sup_sub"
    if "{" in tokens or "}" in tokens:
        return "braced"
    return "simple"


def confusion_pairs(refs, hyps, top: int = 20) -> tuple[list[dict], int]:
    """Top `top` edit pairs aggregated over all samples.

    Returns (rows, total_edits) where each row is
    {op, ref, hyp, count, share}: sub = ref->hyp substitution, del = ref->None
    (dropped), ins = None->hyp (hallucinated). share is of total edits.
    """
    c: Counter = Counter()
    total_ed = 0
    for r, h in zip(refs, hyps):
        ops, ed = align_ops(r, h)
        total_ed += ed
        for op, a, b in ops:
            if op != "ok":
                c[(op, a, b)] += 1
    rows = [dict(op=op, ref=a, hyp=b, count=n, share=round(n / max(1, total_ed), 4))
            for (op, a, b), n in c.most_common(top)]
    return rows, total_ed


def struct_edit_share(refs, hyps) -> float:
    """Fraction of all edits with a structural token on either side ({ } ^ _ \\frac
    \\sqrt & \\\\). High share == structure is the weakness, not symbol confusion."""
    total, struct = 0, 0
    for r, h in zip(refs, hyps):
        ops, ed = align_ops(r, h)
        total += ed
        struct += sum(1 for op, a, b in ops
                      if op != "ok" and (a in STRUCT_TOKENS or b in STRUCT_TOKENS))
    return struct / max(1, total)


def class_breakdown(refs, hyps, classes=None) -> list[dict]:
    """CER / exact / edit composition per expression class (class from the refs).
    CER is computed within class (edits / ref tokens of that class), so classes
    with few samples still have a meaningful rate."""
    classes = classes or [classify_expression(r) for r in refs]
    per: dict[str, dict] = {}
    for r, h, cl in zip(refs, hyps, classes):
        d = per.setdefault(cl, dict(n=0, ed=0, ref_len=0, exact=0, sub=0, dele=0, ins=0))
        d["n"] += 1
        d["ref_len"] += len(r)
        d["exact"] += r == h
        ops, ed = align_ops(r, h)
        d["ed"] += ed
        for op, _, _ in ops:
            if op == "del":            # align_ops names it "del"; the row key is "dele"
                d["dele"] += 1
            elif op in ("sub", "ins"):
                d[op] += 1
    out = []
    for cl in CLASS_ORDER:
        if cl not in per:
            continue
        d = per[cl]
        rl = max(1, d["ref_len"])
        out.append(dict(cls=cl, n=d["n"], cer=d["ed"] / rl, exact=d["exact"] / d["n"],
                        sub=d["sub"] / rl, dele=d["dele"] / rl, ins=d["ins"] / rl))
    return out


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: max(1, n - 3)] + "..."


def worst_samples(refs, hyps, k: int = 12, points=None,
                  max_chars: int = 90) -> list[dict]:
    """The `k` worst samples with their ref/hyp side by side — the "what exactly
    fails" cut behind the aggregate tables. Samples with zero edits are excluded;
    ordering is by token CER, then absolute edit count, then position.
    `points` (optional) carries each sample's input point count, so starved
    inputs (few points for many tokens) are visible directly in the table."""
    rows = []
    for i, (r, h) in enumerate(zip(refs, hyps)):
        ed = levenshtein(r, h)
        if ed == 0:
            continue
        rows.append(dict(
            i=i, n_tokens=len(r),
            n_points=int(points[i]) if points is not None else None,
            ed=ed, cer=ed / max(1, len(r)),
            ref=_trunc(" ".join(r), max_chars),
            hyp=_trunc(" ".join(h), max_chars),
        ))
    rows.sort(key=lambda d: (-d["cer"], -d["ed"], d["i"]))
    return rows[: max(0, k)]


def bucket_breakdown(refs, hyps, n_points=None) -> list[dict]:
    """CER per reference-token-count bucket (the tok_bucket bins, reused from
    metrics so the numbers match the report stage's length figure)."""
    per: dict[str, dict] = {}
    for i, (r, h) in enumerate(zip(refs, hyps)):
        b = tok_bucket(len(r))
        d = per.setdefault(b, dict(n=0, ed=0, ref_len=0))
        d["n"] += 1
        d["ref_len"] += len(r)
        d["ed"] += levenshtein(r, h)
        if n_points is not None:
            d.setdefault("points", []).append(int(n_points[i]))
    return [dict(bucket=b, n=d["n"], cer=d["ed"] / max(1, d["ref_len"]))
            for b, d in per.items()]


#: A quantisation gap above this (fraction, i.e. 0.005 = 0.5 CER pts) is flagged:
#: int8 should cost ~nothing on a transformer this size — a bigger gap is a
#: quantisation problem (calibration/per-channel), not a modelling one.
QUANT_LIMIT = 0.005


def quant_verdicts(rows: list[dict]) -> list[dict]:
    """Cut (c) verdicts from variant rows {source, decoder, cer}. One verdict per
    decoder present for both onnx_fp32 and onnx_int8, plus the greedy->beam effect
    per source. flags[] carries human-readable conclusions."""
    by = {(r["source"], r["decoder"]): r["cer"] for r in rows}
    out = []
    for dec in sorted({r["decoder"] for r in rows}):
        a, b = by.get(("onnx_fp32", dec)), by.get(("onnx_int8", dec))
        if a is None or b is None:
            continue
        gap = b - a
        flags = []
        if gap > QUANT_LIMIT:
            flags.append(f"int8 costs {gap * 100:.2f} CER pts (> {QUANT_LIMIT * 100:.1f}) "
                         "— treat as a quantisation problem: recalibrate / per-channel QDQ, "
                         "do not chase it with model changes")
        else:
            flags.append(f"int8 costs {gap * 100:+.2f} CER pts — within tolerance")
        out.append(dict(kind="quantisation", decoder=dec, base=a, after=b,
                        delta=gap, flags=flags))
    for src in sorted({r["source"] for r in rows}):
        a, b = by.get((src, "greedy")), by.get((src, "beam+stack"))
        if a is None or b is None:
            continue
        out.append(dict(kind="decoder_effect", source=src, base=a, after=b,
                        delta=b - a,
                        flags=[f"beam+stack {'helps' if b < a else 'HURTS'} on {src} "
                               f"({(b - a) * 100:+.2f} CER pts)"
                               + ("" if b < a else " — check blank_thresh/stack_pen before blaming the model")]))
    return out


def _md_cell(s: str) -> str:
    """Labels can contain the table pipe token itself (del | is a real confusion
    pair) — escape it so the markdown table survives."""
    return s.replace("|", "\\|")


def render_markdown(rep: dict) -> str:
    """Human-readable one-pager. Pure formatting — the JSON is the artifact."""
    L: list[str] = []
    p = rep["meta"]
    L.append(f"# Baseline scorecard — {p['ckpt_name']}")
    L.append("")
    src = f" ({p['ckpt_source']})" if p["ckpt_source"] == "monolith" else ""
    ep = f", epoch {p['epoch']}" if p.get("epoch") is not None else ""
    L.append(f"*checkpoint*: `{p['ckpt_path']}`{src}{ep}  \n"
             f"*split*: {p['split']}, {p['n']} samples / {p['ref_tokens']:,} ref tokens "
             f"(seed {p['seed']}), {p['vocab_size']} vocab, "
             f"{p['params_m']:.1f}M params, device {p['device']}")
    if p.get("warnings"):
        L.append(f"*warnings*: {'; '.join(p['warnings'])}")
    L.append("")
    L.append("## Variants")
    L.append("")
    L.append("| source | decoder | CER | exact | sub | del | ins | balanced |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rep["variants"]:
        L.append(f"| {r['source']} | {r['decoder']} | {r['cer'] * 100:.2f}% | "
                 f"{r['exact'] * 100:.1f}% | {r['sub']:.3f} | {r['dele']:.3f} | "
                 f"{r['ins']:.3f} | {r['balanced'] * 100:.1f}% |")
    L.append("")
    for v in rep.get("verdicts", []):
        for f in v["flags"]:
            L.append(f"- **{v['kind']}** [{v.get('decoder') or v.get('source')}]: {f}")
    L.append("")
    for v in rep["cuts"]:
        title = {"confusion": "Top confusion pairs", "classes": "CER by expression class",
                 "buckets": "CER by length bucket",
                 "worst": "Worst samples"}[v["cut"]]
        L.append(f"## {title} — {v['source']} / {v['decoder']}")
        L.append("")
        if v["cut"] == "confusion":
            L.append("| op | ref | hyp | count | share of edits |")
            L.append("|---|---|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['op']} | `{r['ref'] or 'Ø'}` | `{r['hyp'] or 'Ø'}` | "
                         f"{r['count']} | {r['share'] * 100:.1f}% |")
            L.append("")
            L.append(f"structural edit share: **{v['struct_share'] * 100:.1f}%** of all edits "
                     "touch { } ^ _ \\frac \\sqrt & \\\\")
        elif v["cut"] == "classes":
            L.append("| class | n | CER | exact | sub | del | ins |")
            L.append("|---|---|---|---|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['cls']} | {r['n']} | {r['cer'] * 100:.2f}% | "
                         f"{r['exact'] * 100:.1f}% | {r['sub']:.3f} | {r['dele']:.3f} | "
                         f"{r['ins']:.3f} |")
        elif v["cut"] == "worst":
            L.append("| # | tokens | points | edits | CER | ref | hyp |")
            L.append("|---|---|---|---|---|---|---|")
            for j, r in enumerate(v["rows"], 1):
                pts = "—" if r.get("n_points") is None else str(r["n_points"])
                L.append(f"| {j} | {r['n_tokens']} | {pts} | {r['ed']} | "
                         f"{r['cer'] * 100:.0f}% | `{_md_cell(r['ref'])}` | "
                         f"`{_md_cell(r['hyp'])}` |")
        else:
            L.append("| bucket | n | CER |")
            L.append("|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['bucket']} | {r['n']} | {r['cer'] * 100:.2f}% |")
        L.append("")
    return "\n".join(L)
