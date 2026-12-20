"""E-ink collected-sample testing — pure helpers.

The collector (`tools/eink_collector/collector.py`) stores one JSON per sample
(`{"id", "label", "strokes": [[{"x","y","t","p"}, ...], ...], "group", ...}`)
plus a `manifest.jsonl` line each. This module converts those records into the
app-format ink that `data.preprocess.preprocess_ink` consumes (the pressure
channel is dropped — the v2 layout x y yb dx dy pen gap valid has no pressure),
discovers samples in a collector output directory, breaks results down by
prompt group, and renders the markdown one-pager.

The stage (`stages/einktest.py`) loads the checkpoint, runs pytorch/ONNX and
the decoders and feeds refs + hyps — the same split of concerns as
`scorecard.py` / `stages/scorecard.py`. Everything here runs without torch.
"""

from __future__ import annotations

import json
from pathlib import Path

from .data.inkml import tokenize_expression
from .metrics import levenshtein


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def record_to_app_ink(record: dict) -> list[dict] | None:
    """Collector record -> app-format ink columns for `data.inkml.ink_from_app`.

    The collector saves per-POINT strokes (`[[{x, y, t, p}, ...], ...]`); the
    preprocessing entry point wants per-stroke COLUMN dicts (`{"x": [...],
    "y": [...], "t": [...]}`). Non-finite x/y points are dropped (the JS wrapper
    does the same), missing per-point `t` falls back to i*8 ms (same rule as
    `ink_from_app` and the wrapper). Returns None when nothing usable remains.
    """
    app: list[dict] = []
    for stroke in record.get("strokes") or []:
        if not isinstance(stroke, list):
            continue
        pts = [p for p in stroke
               if isinstance(p, dict) and _finite(p.get("x")) and _finite(p.get("y"))]
        if not pts:
            continue
        app.append({
            "x": [float(p["x"]) for p in pts],
            "y": [float(p["y"]) for p in pts],
            "t": [float(p["t"]) if _finite(p.get("t")) else i * 8.0
                  for i, p in enumerate(pts)],
        })
    return app or None


# --------------------------------------------------------------------------- discovery
def discover_samples(src: Path) -> tuple[list[Path], Path]:
    """Find collector sample JSONs. Accepts a collector output directory (with
    `samples/*.json`), the `samples/` directory itself, or one sample JSON file.
    Returns (sorted paths, base dir for relative display). Raises SystemExit with
    guidance when nothing is found."""
    src = Path(src)
    if src.is_file():
        if src.suffix != ".json":
            raise SystemExit(f"--samples expects collector JSON, got {src.name}")
        return [src], src.parent
    samples_dir = src / "samples"
    if not samples_dir.is_dir():
        samples_dir = src
    found = sorted(samples_dir.glob("*.json"))
    if not found:
        raise SystemExit(
            f"no sample JSONs under {src} — pass the collector output directory "
            "(the one containing manifest.jsonl and samples/*.json), the samples/ "
            "directory, or one sample file")
    return found, src


def load_records(paths: list[Path], label_filter: str = "", limit: int = 0
                 ) -> tuple[list[dict], list[str]]:
    """Read sample files into flat records; skips unreadable files with an error
    string each. `label_filter` keeps samples whose label contains it
    (case-insensitive, like the in-page viewer); `limit` caps the count AFTER
    filtering. Records carry everything the report needs — strokes stay raw."""
    records, errors = [], []
    needle = label_filter.strip().lower()
    for path in paths:
        try:
            rec = json.loads(Path(path).read_text(encoding="utf-8"))
            label = str(rec.get("label", "")).strip()
            strokes = rec.get("strokes")
            if not label:
                raise ValueError("empty label")
            if not isinstance(strokes, list) or not strokes:
                raise ValueError("no strokes")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{Path(path).name}: {exc}")
            continue
        if needle and needle not in label.lower():
            continue
        records.append(dict(
            id=str(rec.get("id", Path(path).stem)),
            label=label,
            group=rec.get("group"),
            strokes=strokes,
            n_strokes=len(strokes),
            n_points=sum(len(s) for s in strokes if isinstance(s, list)),
            pointer_type=(rec.get("device") or {}).get("pointer_type"),
            duration_ms=rec.get("duration_ms"),
            collected_at=rec.get("collected_at"),
            file=str(path),
        ))
        if limit and len(records) >= limit:
            break
    return records, errors


def ref_report(label: str, tok2id: dict, max_label_tokens: int = 0) -> dict:
    """Reference tokens for a collected label + health flags.

    `oov` — tokens the checkpoint's vocab has never seen (they can never be
    predicted; the sample still counts toward CER at token level). `over` — the
    label is longer than MAX_LABEL_TOKENS, i.e. longer than anything the model
    was trained on (the data stage filters those targets out)."""
    ref = tokenize_expression(label)
    return dict(ref=ref,
                oov=[t for t in ref if t not in tok2id],
                over=bool(max_label_tokens and len(ref) > max_label_tokens))


# --------------------------------------------------------------------------- cuts
def group_breakdown(refs, hyps, groups) -> list[dict]:
    """CER / exact per collector prompt group (digits, greek, expressions, ...).
    Samples from a flat prompts.json land in "(none)". Rows are sorted by group
    name so the table is stable across runs."""
    per: dict[str, dict] = {}
    for r, h, g in zip(refs, hyps, groups):
        key = str(g) if g else "(none)"
        d = per.setdefault(key, dict(n=0, ed=0, ref_len=0, exact=0))
        d["n"] += 1
        d["ref_len"] += len(r)
        d["exact"] += r == h
        d["ed"] += levenshtein(r, h)
    return [dict(group=g, n=d["n"], cer=d["ed"] / max(1, d["ref_len"]),
                 exact=d["exact"] / d["n"]) for g, d in sorted(per.items())]


def _cell(s: str) -> str:
    """Labels can contain the markdown pipe itself (the | operator is a real
    prompt) — escape it so tables survive."""
    return s.replace("|", "\\|")


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: max(1, n - 3)] + "..."


# --------------------------------------------------------------------------- markdown
def render_markdown(rep: dict) -> str:
    """Human-readable one-pager, same style as the scorecard's. Pure formatting —
    the JSON artifact carries everything."""
    L: list[str] = []
    p = rep["meta"]
    L.append(f"# E-ink check — {p['ckpt_name']}")
    L.append("")
    ep = f", epoch {p['epoch']}" if p.get("epoch") is not None else ""
    src = f" ({p['ckpt_source']})" if p.get("ckpt_source") == "monolith" else ""
    L.append(f"*checkpoint*: `{p['ckpt_path']}`{src}{ep}  ")
    L.append(f"*samples*: `{p['samples_dir']}` — {p['n_decoded']} decoded / "
             f"{p['n_samples']} kept ({p['n_skipped']} skipped), "
             f"{p['ref_tokens']:,} ref tokens, {p['oov_tokens']} OOV, "
             f"{p['over_max']} over MAX_LABEL_TOKENS  ")
    L.append(f"*model*: {p['vocab_size']} vocab, {p['params_m']:.1f}M params, "
             f"device {p['device']}")
    if p.get("warnings"):
        L.append(f"*warnings*: {'; '.join(p['warnings'])}")
    L.append("")
    L.append("## Variants")
    L.append("")
    L.append("| source | decoder | CER | exact | sub | del | ins | balanced | ms med |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in rep["variants"]:
        L.append(f"| {r['source']} | {r['decoder']} | {r['cer'] * 100:.2f}% | "
                 f"{r['exact'] * 100:.1f}% | {r['sub']:.3f} | {r['dele']:.3f} | "
                 f"{r['ins']:.3f} | {r['balanced'] * 100:.1f}% | {r['ms_med']:.0f} |")
    L.append("")
    if rep.get("groups"):
        L.append("## CER by prompt group")
        L.append("")
        L.append("| group | n | CER | exact |")
        L.append("|---|---|---|---|")
        for r in rep["groups"]:
            L.append(f"| {r['group']} | {r['n']} | {r['cer'] * 100:.2f}% | "
                     f"{r['exact'] * 100:.1f}% |")
        L.append("")
    for v in rep.get("cuts", []):
        title = {"confusion": "Top confusion pairs", "classes": "CER by expression class",
                 "buckets": "CER by length bucket",
                 "worst": "Worst samples"}[v["cut"]]
        L.append(f"## {title} — {v['source']} / {v['decoder']}")
        L.append("")
        if v["cut"] == "confusion":
            L.append("| op | ref | hyp | count | share of edits |")
            L.append("|---|---|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['op']} | `{_cell(r['ref'] or 'Ø')}` | "
                         f"`{_cell(r['hyp'] or 'Ø')}` | {r['count']} | "
                         f"{r['share'] * 100:.1f}% |")
            L.append("")
            L.append(f"structural edit share: **{v['struct_share'] * 100:.1f}%** of all edits "
                     "touch { } ^ _ \\frac \\sqrt & \\\\")
        elif v["cut"] in ("classes",):
            L.append("| class | n | CER | exact |")
            L.append("|---|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['cls']} | {r['n']} | {r['cer'] * 100:.2f}% | "
                         f"{r['exact'] * 100:.1f}% |")
        elif v["cut"] == "buckets":
            L.append("| bucket | n | CER |")
            L.append("|---|---|---|")
            for r in v["rows"]:
                L.append(f"| {r['bucket']} | {r['n']} | {r['cer'] * 100:.2f}% |")
        elif v["cut"] == "worst":
            L.append("| # | tokens | points | edits | CER | label | prediction |")
            L.append("|---|---|---|---|---|---|---|")
            for j, r in enumerate(v["rows"], 1):
                pts = "—" if r.get("n_points") is None else str(r["n_points"])
                L.append(f"| {j} | {r['n_tokens']} | {pts} | {r['ed']} | "
                         f"{r['cer'] * 100:.0f}% | `{_cell(_trunc(r['ref'], 44))}` | "
                         f"`{_cell(_trunc(r['hyp'], 44))}` |")
        L.append("")
    return "\n".join(L)
