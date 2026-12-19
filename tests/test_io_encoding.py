"""Windows-portability guard: every text write/read of OUR artifacts must pin
encoding='utf-8'. Without it, Path.write_text/read_text fall back to the locale
codec (cp1252 on Windows), which silently corrupts non-ASCII content — the Ø in
scorecard tables, em-dashes in verdict flags, any non-ASCII vocab token — and
the file then fails to parse as UTF-8 on every other machine. Seen in the wild:
scorecard.json written on Windows was unreadable by json.load(..., 'utf-8').

write_text: ALL calls in the package must carry encoding=.
json.loads(x.read_text(...)): the JSON files we emit and re-read (cache meta,
vocab, metrics, eval summaries, beam_full, oversample, --config) must be read
back as utf-8; system files like /proc/cpuinfo stay unguarded (ASCII, locale
read is fine), which the json.loads restriction achieves."""

import ast
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "mathwriting_ctc"
PY_FILES = sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def _call_nodes(tree):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _attr_name(node):
    return node.func.attr if isinstance(node.func, ast.Attribute) else None


def _has_encoding_kw(call) -> bool:
    return any(kw.arg == "encoding" for kw in call.keywords)


def test_every_write_text_pins_utf8():
    offenders = []
    for f in PY_FILES:
        for node in _call_nodes(ast.parse(f.read_text(encoding="utf-8"))):
            if _attr_name(node) == "write_text" and not _has_encoding_kw(node):
                offenders.append(f"{f.relative_to(PKG.parent)}:{node.lineno}")
    assert not offenders, (
        "write_text() without encoding= breaks on Windows: the cp1252 locale codec "
        "silently mangles non-ASCII (Ø, —, vocab tokens) and the artifact stops "
        "parsing as UTF-8 elsewhere. Offenders: " + ", ".join(offenders))


def test_json_reads_of_our_artifacts_pin_utf8():
    # json.loads(<expr>.read_text()) — the read must carry encoding, so a cache or
    # metrics file written on one OS parses on every other.
    offenders = []
    for f in PY_FILES:
        for node in _call_nodes(ast.parse(f.read_text(encoding="utf-8"))):
            is_json_loads = (isinstance(node.func, ast.Attribute)
                             and node.func.attr == "loads"
                             and isinstance(node.func.value, ast.Name)
                             and node.func.value.id == "json")
            if not is_json_loads or not node.args:
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Call) and _attr_name(arg) == "read_text" \
                    and not _has_encoding_kw(arg):
                offenders.append(f"{f.relative_to(PKG.parent)}:{node.lineno}")
    assert not offenders, (
        "json.loads(...read_text()) without encoding= re-reads our own artifacts "
        "through the locale codec — pin encoding='utf-8'. Offenders: "
        + ", ".join(offenders))


def test_round_trip_of_non_ascii_json_is_stable():
    # the concrete failure: Ø (scorecard tables) and — (verdict flags) survive a
    # utf-8 write + utf-8 read byte-for-byte
    import tempfile
    doc = {"ref": "Ø", "flag": "int8 costs +0.06 CER pts — within tolerance"}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        assert json.loads(p.read_text(encoding="utf-8")) == doc
