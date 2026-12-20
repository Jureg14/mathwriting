#!/usr/bin/env python3
"""Check prompts.json against the vocabulary a checkpoint can actually emit.

The collector saves each prompt's label verbatim; `einktest` tokenizes it and
scores the model against it. A label containing a token outside the model's
vocabulary (or a token sequence the model never saw in training, like a space
after a digit) is a guaranteed, misleading CER penalty. Run this BEFORE
collecting:

    python tools/eink_collector/check_prompts.py                # prompts.json + vocab.json
    python tools/eink_collector/check_prompts.py --vocab runs/full/artifacts/vocab.json
    python tools/eink_collector/check_prompts.py --ckpt runs/full/checkpoints/ckpt_best.pt
    python tools/eink_collector/check_prompts.py --prompts other.json --ckpt model.pt

vocab.json (the file `data` writes, `release` ships, and the checkpoint embeds
under its "vocab" key) is the ground truth: it contains exactly the tokens the
model can predict. Standard library only; torch is used only when --ckpt is a
.pt file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Exact port of the official MathWriting tokenizer (google-research
# mathwriting_code_examples.ipynb) — the same one data.inkml and einktest use.
_COMMAND_RE = re.compile(
    r"\\(mathbb{[a-zA-Z]}|begin{[a-z]+}|end{[a-z]+}|operatorname\*|[a-zA-Z]+|.)")


def tokenize_expression(s: str) -> list[str]:
    tokens: list[str] = []
    while s:
        if s[0] == "\\":
            tokens.append(_COMMAND_RE.match(s).group(0))
        else:
            tokens.append(s[0])
        s = s[len(tokens[-1]):]
    return tokens


MAX_LABEL_TOKENS = 128          # config.MAX_LABEL_TOKENS
MAX_LABEL_CHARS = 300           # collector limit
FALLBACK_KEYS = {"{", "}", "%", "_", "^", "~"}   # collector DISPLAY_FALLBACKS

# Constructs that MathWriting's normalized labels never contain (canonical
# spellings: \overline not \bar, \le not \leq, \frac not \dfrac, letters not
# \sin/\mathrm/\text, \backslash not \setminus, ... ). Substring check; the
# vocab check is the real gate, this catches in-vocab oddities.
NON_CANONICAL = [
    "\\leq", "\\geq", "\\neq", "\\implies", "\\land", "\\lor",
    "\\varnothing", "\\setminus", "\\nexists", "\\therefore", "\\because",
    "\\bot", "\\doteq", "\\ast", "\\star", "\\ell", "\\Re", "\\Im", "\\mid",
    "\\parallel", "\\cdots", "\\ldots", "\\ddots", "\\ddot", "\\mathring",
    "\\overbrace", "\\underbrace", "\\overrightarrow", "\\overleftarrow",
    "\\widehat", "\\widetilde", "\\bar{", "\\mathcal", "\\mathfrak", "\\mathbf",
    "\\mathsf", "\\boldsymbol", "\\mathrm", "\\text", "\\operatorname",
    "\\binom", "\\overset", "\\stackrel", "\\pmod", "\\bmod", "\\dfrac",
    "\\tfrac", "\\cfrac", "\\lg", "\\uparrow", "\\downarrow", "\\nearrow",
    "\\searrow", "\\xrightarrow", "\\begin{p", "\\begin{b", "\\begin{v",
    "\\begin{c", "\\begin{a", "\\qquad", "\\;", "\\!", "\\,", "'", "{,}",
]
# no "\\to"/"\\left" entries: they are substrings of the legal \\top /
# \\leftarrow tokens; the vocab check flags bare \\to / \\left anyway (both OOV).


def load_vocab(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    doc = json.loads(text)
    if not isinstance(doc, list) or not doc:
        raise SystemExit(f"{path}: expected a JSON list of tokens")
    return doc


def load_ckpt_vocab(path: Path) -> list[str]:
    try:
        import torch
    except ImportError:
        raise SystemExit("--ckpt needs torch installed (or pass --vocab instead)")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vocab = ck.get("vocab") if isinstance(ck, dict) else None
    if not isinstance(vocab, list) or not vocab:
        raise SystemExit(f"{path}: no vocab list inside this checkpoint")
    return vocab


def check_label(label: str, where: str, vocab_set: set[str]) -> list[str]:
    errs: list[str] = []
    toks = tokenize_expression(label)
    oov = sorted({t for t in toks if t not in vocab_set})
    if oov:
        errs.append(f"{where}: OOV (never predictable) tokens: {oov}")
    if len(toks) > MAX_LABEL_TOKENS:
        errs.append(f"{where}: {len(toks)} tokens > MAX_LABEL_TOKENS={MAX_LABEL_TOKENS}")
    if len(label) > MAX_LABEL_CHARS:
        errs.append(f"{where}: label longer than the collector's {MAX_LABEL_CHARS}-char cap")
    if label != label.strip():
        errs.append(f"{where}: leading/trailing whitespace (the collector strips it on "
                    "save, but it breaks DISPLAY_FALLBACKS' exact match on the page)")
    if label in FALLBACK_KEYS:
        pass                                   # exact match -> page renders fine
    for pat in NON_CANONICAL:
        if pat in label:
            errs.append(f"{where}: non-canonical construct {pat!r} "
                        "(MathWriting normalized labels use other spellings)")
    # Canonical space rules (MathWriting normalized labels): a space token only
    # (a) after the \\ row break, or (b) between a \command and a following
    # LETTER that would otherwise glue onto the command name.
    for i, t in enumerate(toks):
        if t != " ":
            continue
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        ok = (prev == "\\\\"
              or (isinstance(prev, str) and prev.startswith("\\") and len(prev) > 1
                  and prev != "\\\\" and isinstance(nxt, str) and len(nxt) == 1
                  and nxt.isalpha()))
        if not ok:
            errs.append(f"{where}: non-canonical space at token index {i} "
                        f"(prev={prev!r}, next={nxt!r}) — MathWriting labels only "
                        "space after \\\\ or between \\command and a letter")
    return errs


def build_vocab_set(vocab: list[str]) -> set[str]:
    """<blank>/<unk> are real ids but never targets; everything else counts."""
    return {t for t in vocab if t not in ("<blank>", "<unk>")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = Path(__file__).resolve().parent
    ap.add_argument("--prompts", type=Path, default=here / "prompts.json")
    ap.add_argument("--vocab", type=Path, default=None,
                    help="vocab.json (default: ../..//runs/full/artifacts/vocab.json)")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="checkpoint (.pt) — reads the vocab embedded in it")
    ap.add_argument("--max-issues", type=int, default=40)
    args = ap.parse_args()

    vocab_path = args.vocab
    if vocab_path is None and args.ckpt is None:
        guess = here.parents[1] / "runs" / "full" / "artifacts" / "vocab.json"
        vocab_path = guess if guess.is_file() else None
    if args.ckpt is not None:
        vocab = load_ckpt_vocab(args.ckpt)
        src = f"checkpoint {args.ckpt.name}"
    elif vocab_path is not None and Path(vocab_path).is_file():
        vocab = load_vocab(Path(vocab_path))
        src = str(vocab_path)
    else:
        raise SystemExit("no vocabulary found — pass --vocab runs/<mode>/artifacts/"
                         "vocab.json or --ckpt runs/<mode>/checkpoints/ckpt_best.pt")
    vocab_set = build_vocab_set(vocab)

    raw = json.loads(args.prompts.read_text(encoding="utf-8"))
    sections = [(None, raw)] if isinstance(raw, list) else list(raw.items())
    labels: list[tuple[str, str]] = []
    for name, arr in sections:
        for entry in arr:
            label = entry.get("label") if isinstance(entry, dict) else entry
            if label and str(label).strip():
                labels.append((str(name), str(label).strip()))

    errs: list[str] = []
    for group, label in labels:
        errs += check_label(label, f"[{group or '-'}] {label!r}", vocab_set)
    dups = {k: v for k, v in Counter(lb for _, lb in labels).items() if v > 1}
    if dups:
        errs.append(f"duplicate labels (informational): {dups}")

    print(f"prompts: {len(labels)} | vocab: {len(vocab)} tokens from {src}")
    if not errs:
        print("OK — every label tokenizes into vocabulary tokens with canonical spacing")
        return 0
    print(f"{len(errs)} issue(s):")
    for e in errs[:args.max_issues]:
        print(" -", e)
    if len(errs) > args.max_issues:
        print(f" ... and {len(errs) - args.max_issues} more")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
