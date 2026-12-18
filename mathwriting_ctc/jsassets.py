"""Canonical JS handling. The app repo's src/ files are the single source of truth;
the pipeline copies and verifies them — it never edits or re-templates them.

Legacy §23 replayed a `.replace()` to bake the run's CFG into the wrapper. That made
the emitted file depend on run config (a smoke run shipped MAX_POINTS: 400). The rule
now: the SHIPPED wrapper always carries the full-mode constants; run-specific constants
are injected only into the parity stub copy (see parity.write_harnesses).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Config
from .data.preprocess import PAD_CH
from .data.vocab import BLANK

#: canonical names in the app's src/ -> names the release bundle uses
CANONICAL = ("mathwriting-ctc-decode.js", "mathwriting-ctc-web.js")
EMITTED = ("mathwriting_ctc_decode.js", "mathwriting_ctc_web.js")


def canonical_dir(start: Path | None = None) -> Path:
    """<repo>/src — one level above this package (mathwriting_ctc/...). Editable
    install required: a copied site-packages install has no repo src/ next to it."""
    base = Path(start) if start else Path(__file__).resolve()
    return base.parents[1] / "src"


def cfg_line(cfg: Config) -> str:
    return (f"const CFG = {{ HZ: {cfg.HZ}, MAX_POINTS: {cfg.MAX_POINTS}, "
            f"FEATURES: {cfg.FEATURES_V2}, PAD_CH: {PAD_CH}, BLANK: {BLANK} }};")


def full_cfg_line() -> str:
    """The constants the shipped wrapper must carry (the full-mode recipe)."""
    return cfg_line(Config(**{**Config().to_dict(), "MODE": "full"}))


def verify_canonical(src_dir: Path) -> None:
    decode_p, web_p = src_dir / CANONICAL[0], src_dir / CANONICAL[1]
    if not decode_p.is_file() or not web_p.is_file():
        raise FileNotFoundError(
            f"canonical JS missing under {src_dir} ({[p.name for p in (decode_p, web_p) if not p.is_file()]}). "
            "They live in the app repo; if this is a fresh checkout of the monolith era, lift them with "
            "`python tools/extract_js.py --legacy train_mathwriting.py --src src`.")
    decode = decode_p.read_text(encoding="utf-8")
    web = web_p.read_text(encoding="utf-8")
    if "ctcBeamDecode" not in decode:
        raise ValueError(f"{decode_p.name} does not look like the decoder module")
    line = full_cfg_line()
    if web.count(line) != 1:
        raise RuntimeError(
            f"the canonical wrapper's CFG line is missing or duplicated — expected exactly one "
            f"{line!r}. The wrapper and the training constants drifted apart; reconcile "
            f"(tools/extract_js.py --check against a legacy full-mode emission) before exporting.")


def emit(cfg: Config, paths, src_dir: Path | None = None) -> dict:
    """Copy the canonical decoder + wrapper into artifacts/ under their shipped names.
    Byte-identical to src/ by construction; verified afterwards. Returns a report."""
    src_dir = Path(src_dir) if src_dir else canonical_dir()
    verify_canonical(src_dir)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for canon, emitted in zip(CANONICAL, EMITTED):
        blob = (src_dir / canon).read_bytes()
        dst = paths.artifacts_dir / emitted
        dst.write_bytes(blob)
        assert dst.read_bytes() == blob, f"{emitted}: copy differs from canonical {canon}"
        report[emitted] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    note = ""
    if cfg.smoke:
        note = ("smoke run: the emitted wrapper keeps the full-mode constants on purpose — "
                "the parity stub, not the shipped file, carries smoke values")
    report["note"] = note
    return report