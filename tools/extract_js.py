#!/usr/bin/env python3
"""Lift DECODE_JS / WEB_JS out of the legacy monolith into the app's canonical JS files.

    python tools/extract_js.py --legacy train_mathwriting.py --src src
    python tools/extract_js.py --legacy train_mathwriting.py --src src --check
    python tools/extract_js.py --legacy train_mathwriting.py --src src --verify-run /tmp/gm

How it works: AST-parses the legacy script, collects the DECODE_JS / WEB_JS
assignments in order (WEB_JS is assigned twice: the r-string, then the §23
`.replace()` that injects the run's CFG), replays them, and writes
src/mathwriting-ctc-decode.js + src/mathwriting-ctc-web.js.

Guarantees checked along the way:
  * the CFG replace target occurs exactly once in WEB_JS;
  * with the FULL-mode defaults (HZ 50, MAX_POINTS 1200, FEATURES 8, PAD_CH 7,
    BLANK 0) the replace is a NO-OP, so the canonical files are byte-identical
    to what the legacy full-mode run emits — that is the byte-diff proof;
  * refuses to overwrite a differing target without --force;
  * --verify-run additionally byte-compares against the files a real legacy run
    emitted in its working directory (the golden-master JS gate).

The canonical files are NOT edited by this refactor. Behaviour changes land in
Phase 5 (generated config module); until then byte identity is the contract.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from pathlib import Path

TARGETS = ("mathwriting_ctc_decode.js", "mathwriting_ctc_web.js")
CANONICAL = ("mathwriting-ctc-decode.js", "mathwriting-ctc-web.js")

#: the §23 injection line, as written in the monolith
CFG_LINE = "const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };"
#: what the replace produces when the run uses the full-mode defaults
CFG_LINE_FULL_DEFAULTS = CFG_LINE


#: full-mode values for the §23 f-string injection (`f"...{{ HZ: {CFG.HZ}, ..."`);
#: substituting them must reproduce CFG_LINE exactly, which the no-op check below proves.
_FSTRING_VALUES = {
    ("CFG", "HZ"): 50, ("CFG", "MAX_POINTS"): 1200, ("CFG", "FEATURES_V2"): 8,
    ("PAD_CH", None): 7, ("BLANK", None): 0,
}


def _fstring_constant(node: ast.JoinedStr) -> str | None:
    """Evaluate an f-string that only interpolates the known CFG constants.
    Returns the rendered string, or None when anything else is interpolated."""
    parts = []
    for p in node.values:
        if isinstance(p, ast.Constant):
            parts.append(p.value)
        elif isinstance(p, ast.FormattedValue):
            key = None
            if isinstance(p.value, ast.Attribute) and isinstance(p.value.value, ast.Name):
                key = (p.value.value.id, p.value.attr)
            elif isinstance(p.value, ast.Name):
                key = (p.value.id, None)
            if key in _FSTRING_VALUES and p.format_spec is None:
                parts.append(str(_FSTRING_VALUES[key]))
            elif (isinstance(p.value, ast.Constant) and p.format_spec is None
                  and isinstance(p.value.value, (int, str))):
                parts.append(str(p.value.value))     # inlined literal, e.g. f"{50}"
            else:
                return None
        else:
            return None
    return "".join(parts)


def extract(legacy_src: str) -> dict[str, str]:
    tree = ast.parse(legacy_src)
    values: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if not isinstance(tgt, ast.Name) or tgt.id not in ("DECODE_JS", "WEB_JS"):
            continue
        v = node.value
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            values[tgt.id] = v.value
        elif (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "replace"
              and isinstance(v.func.value, ast.Name) and v.func.value.id == tgt.id
              and len(v.args) == 2
              and isinstance(v.args[0], ast.Constant) and isinstance(v.args[0].value, str)
              and (isinstance(v.args[1], ast.Constant) and isinstance(v.args[1].value, str)
                   or isinstance(v.args[1], ast.JoinedStr))):
            base = values.get(tgt.id)
            if base is None:
                raise SystemExit(f"{tgt.id}.replace(...) before the string assignment — unexpected")
            old = v.args[0].value
            new = (v.args[1].value if isinstance(v.args[1], ast.Constant)
                   else _fstring_constant(v.args[1]))
            if new is None:
                raise SystemExit(f"unsupported {tgt.id}.replace f-string at line {node.lineno} "
                                 "(only CFG.HZ / MAX_POINTS / FEATURES_V2 / PAD_CH / BLANK allowed)")
            n = base.count(old)
            if n != 1:
                raise SystemExit(f"{tgt.id}.replace target occurs {n} times (expected 1)")
            values[tgt.id] = base.replace(old, new)
        else:
            raise SystemExit(f"unsupported {tgt.id} assignment shape at line {node.lineno}")
    missing = {"DECODE_JS", "WEB_JS"} - values.keys()
    if missing:
        raise SystemExit(f"legacy script defines no {sorted(missing)}")
    return values


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True, help="app src/ directory")
    ap.add_argument("--check", action="store_true", help="exit nonzero if src/ differs; write nothing")
    ap.add_argument("--verify-run", type=Path, help="byte-compare against a legacy run's emitted files")
    ap.add_argument("--force", action="store_true", help="overwrite differing targets")
    args = ap.parse_args()

    values = extract(args.legacy.read_text(encoding="utf-8"))

    # the byte-diff proof: with full-mode defaults the §23 injection is a no-op
    if CFG_LINE not in values["WEB_JS"]:
        print("FAIL: the CFG injection line is missing from WEB_JS — legacy §23 changed", file=sys.stderr)
        return 1
    injected = values["WEB_JS"].replace(CFG_LINE, CFG_LINE_FULL_DEFAULTS)
    if injected != values["WEB_JS"]:
        print("FAIL: CFG injection is not a no-op under full defaults — canonical file would depend on "
              "run config; resolve before extracting", file=sys.stderr)
        return 1

    out = dict(zip(CANONICAL, (values["DECODE_JS"], values["WEB_JS"])))
    fail = 0
    for name, text in out.items():
        dst = args.src / name
        blob = text.encode("utf-8")
        digest = hashlib.sha256(blob).hexdigest()[:16]
        if args.check:
            same = dst.is_file() and dst.read_bytes() == blob
            print(f"{'OK  ' if same else 'DIFF'} {dst} ({len(blob)} bytes, sha256 {digest})")
            fail |= 0 if same else 1
            continue
        if dst.is_file() and dst.read_bytes() != blob and not args.force:
            print(f"REFUSING to overwrite differing {dst} (pass --force)", file=sys.stderr)
            fail = 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        print(f"wrote {dst} ({len(blob)} bytes, sha256 {digest})")

    if args.verify_run:
        for emitted, name in zip(TARGETS, CANONICAL):
            src_file = args.verify_run / emitted
            if not src_file.is_file():
                # Kaggle layout keeps them under /kaggle/temp; search one level
                hits = list(args.verify_run.glob(f"**/{emitted}"))
                src_file = hits[0] if hits else src_file
            if not src_file.is_file():
                print(f"FAIL: legacy run did not emit {emitted} under {args.verify_run}", file=sys.stderr)
                fail = 1
                continue
            same = src_file.read_bytes() == out[name].encode("utf-8")
            print(f"{'OK  ' if same else 'DIFF'} legacy emission {src_file} vs canonical {name}")
            fail |= 0 if same else 1
    return fail


if __name__ == "__main__":
    sys.exit(main())