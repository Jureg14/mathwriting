"""Error analysis, bootstrap CIs, coverage and hard-sample mining — the cores of
legacy §19, §19b and §25. Pure python/numpy over token lists; no model, no GPU."""

from __future__ import annotations

import collections
import math
from pathlib import Path

import numpy as np

from ..data.inkml import read_annotation_label, tokenize_expression
from ..metrics import align_ops, is_balanced, pts_bucket, tok_bucket


# --------------------------------------------------------------------------- §25 analyse
def analyse(refs, hyps, point_lens, max_points: int):
    """Corpus-level token CER + breakdowns. Returns (summary, per-sample ed, ref lengths)."""
    n = len(refs)
    ed = np.zeros(n, dtype=np.int64)
    ref_len = np.array([len(r) for r in refs], dtype=np.int64)
    ops_c = collections.Counter()
    subs, dels, inss = collections.Counter(), collections.Counter(), collections.Counter()
    tok_tot, tok_err = collections.Counter(), collections.Counter()
    grp = collections.defaultdict(lambda: [0, 0, 0, 0])      # name -> [ed, ref tokens, samples, exact]
    n_unk = n_bal_hyp = n_bal_ref = 0
    for k, (r, h) in enumerate(zip(refs, hyps)):
        if r == h:
            ops, d = [("ok", t, t) for t in r], 0
        else:
            ops, d = align_ops(r, h)
        ed[k] = d
        s = "".join(r)
        names = ["all", tok_bucket(len(r)), pts_bucket(int(point_lens[k]), max_points)]
        if "\\frac" in s:
            names.append("contains \\frac")
        if "_" in s or "^" in s:
            names.append("contains sub/superscript")
        if "matrix" in s:
            names.append("matrix-like")
        for nm in names:
            g = grp[nm]; g[0] += d; g[1] += len(r); g[2] += 1; g[3] += int(d == 0)
        for op, a, b in ops:
            ops_c[op] += 1
            if a is not None:
                tok_tot[a] += 1
            if op == "sub":
                subs[(a, b)] += 1; tok_err[a] += 1
            elif op == "del":
                dels[a] += 1; tok_err[a] += 1
            elif op == "ins":
                inss[b] += 1
        n_unk += sum(1 for t in h if t == "<unk>")
        n_bal_hyp += is_balanced(h); n_bal_ref += is_balanced(r)
    tot = int(ref_len.sum())
    worst = sorted(((tok_err[t] / c, t, c) for t, c in tok_tot.items() if c >= 50),
                   reverse=True)[:15]
    summ = dict(
        samples=n, ref_tokens=tot,
        cer=float(ed.sum() / max(1, tot)),
        sub_rate=ops_c["sub"] / max(1, tot), del_rate=ops_c["del"] / max(1, tot),
        ins_rate=ops_c["ins"] / max(1, tot),
        ops={k: int(ops_c[k]) for k in ("ok", "sub", "del", "ins")},
        exact=float((ed == 0).mean()), within1=float((ed <= 1).mean()), within2=float((ed <= 2).mean()),
        ed_hist=[int((ed == k).sum()) for k in range(5)] + [int((ed >= 5).sum())],
        unk_in_predictions=int(n_unk),
        brace_balanced_pred=n_bal_hyp / max(1, n), brace_balanced_ref=n_bal_ref / max(1, n),
        groups=[dict(category=nm, samples=g[2], tokens=g[1], cer=g[0] / max(1, g[1]),
                     exact=g[3] / max(1, g[2])) for nm, g in grp.items()],
        top_substitutions=[dict(ref=a, hyp=b, count=c) for (a, b), c in subs.most_common(15)],
        most_deleted=[dict(token=t, count=c) for t, c in dels.most_common(10)],
        most_inserted=[dict(token=t, count=c) for t, c in inss.most_common(10)],
        worst_tokens=[dict(token=t, error_rate=r_, support=c) for r_, t, c in worst],
    )
    return summ, ed, ref_len


def bootstrap_ci(ed, ref_len, B: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(ed)
    cers = np.empty(B)
    for b0 in range(0, B, 100):                       # chunked to keep memory small
        k = min(100, B - b0)
        idx = rng.integers(0, n, size=(k, n), dtype=np.int32)
        cers[b0:b0 + k] = ed[idx].sum(1) / np.maximum(1, ref_len[idx].sum(1))
    return float(np.percentile(cers, 2.5)), float(np.percentile(cers, 97.5))


# --------------------------------------------------------------------------- coverage (§25)
def split_files_for(dataset_root: Path, split: str, limit):
    """Mirrors load_split's file selection (sorted, stride-sampled)."""
    files = sorted(Path(dataset_root, split).glob("*.inkml"))
    if limit:
        stride = max(1, len(files) // limit)
        files = files[::stride][:limit]
    return files


def coverage(dataset_root: Path, split: str, limit, kept_refs, ed_sum: int):
    """Samples removed by the preprocessing filters never reach the model. Counting them as
    total misses gives a conservative 'whole official split' CER. None if the dataset is gone."""
    if not Path(dataset_root, split).exists():
        return None
    files = split_files_for(dataset_root, split, limit)
    tok_all = sum(len(tokenize_expression(read_annotation_label(p))) for p in files)
    tok_kept = sum(len(r) for r in kept_refs)
    return dict(files=len(files), kept=len(kept_refs), kept_pct=len(kept_refs) / max(1, len(files)),
                tokens_all=int(tok_all), tokens_dropped=int(tok_all - tok_kept),
                cer_whole_split_conservative=float((ed_sum + (tok_all - tok_kept)) / max(1, tok_all)))


# --------------------------------------------------------------------------- §19b mining
_STRUCT = {"{", "}", "_", "^"}
_MATRIX = {"\\begin{matrix}", "\\end{matrix}", "&", "\\\\"}


def family(op, r, h):
    """Same taxonomy as tools/mine_hard_negatives.mjs (coarse families drive oversampling)."""
    toks = [t for t in (r, h) if t is not None]
    if any(t in _MATRIX for t in toks):
        return "matrix"
    if "|" in toks:
        return "bar-notation"
    if r is not None and h is not None and {r, h} == {".", "\\cdot"}:
        return "dot-cdot"
    if op == "sub":
        if r is not None and h is not None and r.lower() == h.lower() and r != h:
            return "case"
        if any(t in _STRUCT for t in toks):
            return "structure"
        return "sub"
    if any(t in _STRUCT for t in toks):
        return "structure"
    return op


def mine_hard_samples(refs, hyps, files) -> dict:
    """The valid reads the checkpoint got wrong, token-aligned, bucketed, worst first."""
    hard = []
    for k, (ref, hyp) in enumerate(zip(refs, hyps)):
        if ref == hyp:
            continue
        ops, _ = align_ops(ref, hyp)
        bad = [o for o in ops if o[0] != "ok"]
        if not bad:
            continue
        hard.append({"file": files[k], "gt": "".join(ref), "pred": "".join(hyp),
                     "edits": len(bad),
                     "families": sorted({family(op, r, h) for op, r, h in bad})})
    hard.sort(key=lambda x: (-x["edits"], x["file"]))
    return {"source": "eval stage hard-sample mining (valid split)", "split": "valid",
            "samples": len(refs), "failingSamples": len(hard),
            "totalOps": int(sum(x["edits"] for x in hard)), "hardSamples": hard}


# --------------------------------------------------------------------------- §21 flip analysis
def flip_analysis(greedy_by_i: dict, beam_rows: list) -> dict:
    """Paired beam-vs-greedy comparison on the same samples (the two prediction JSONLs)."""
    pairs = []
    for b in beam_rows:
        g = greedy_by_i.get(b["i"])
        if g is None:
            continue
        if g["ref"] != b["ref"]:
            raise ValueError("greedy/beam files used different preprocessing - regenerate")
        pairs.append((g, b))

    def errs(ref, hyp):
        ops, _ = align_ops(ref, hyp)
        return collections.Counter((op, r if op != "ins" else h) for op, r, h in ops if op != "ok")

    n = len(pairs)
    tot = sum(len(g["ref"]) for g, _ in pairs)
    eg = sum(g["ed"] for g, _ in pairs); eb = sum(b["ed"] for _, b in pairs)
    fx = [(g, b) for g, b in pairs if b["ed"] < g["ed"]]
    bk = [(g, b) for g, b in pairs if b["ed"] > g["ed"]]
    tie = sum(1 for g, b in pairs if b["ed"] == g["ed"] and g["hyp"] != b["hyp"])
    z = (len(fx) - len(bk)) / math.sqrt(max(1, len(fx) + len(bk)))
    rem, add = collections.Counter(), collections.Counter()
    for g, b in fx:
        rem.update(errs(g["ref"], g["hyp"]) - errs(g["ref"], b["hyp"]))
    for g, b in bk:
        add.update(errs(g["ref"], b["hyp"]) - errs(g["ref"], g["hyp"]))
    return dict(n=n, ref_tokens=tot, greedy_errors=eg, beam_errors=eb,
                fixed=len(fx), broke=len(bk), tied_but_different=tie,
                sign_test_p=math.erfc(abs(z) / math.sqrt(2)),
                balanced_greedy=sum(is_balanced(g["hyp"]) for g, _ in pairs),
                balanced_beam=sum(is_balanced(b["hyp"]) for _, b in pairs),
                unbal_to_bal=sum(1 for g, b in pairs
                                 if not is_balanced(g["hyp"]) and is_balanced(b["hyp"])),
                bal_to_unbal=sum(1 for g, b in pairs
                                 if is_balanced(g["hyp"]) and not is_balanced(b["hyp"])),
                errors_removed=rem.most_common(8), errors_added=add.most_common(8),
                examples_fixed=[{"ref": "".join(g["ref"]), "greedy": "".join(g["hyp"]),
                                 "beam": "".join(b["hyp"])} for g, b in fx[:4]],
                examples_broke=[{"ref": "".join(g["ref"]), "greedy": "".join(g["hyp"]),
                                 "beam": "".join(b["hyp"])} for g, b in bk[:4]])