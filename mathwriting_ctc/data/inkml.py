"""InkML reader and LaTeX tokenizer — legacy §5, verbatim.

The tokenizer is the official MathWriting implementation; it defines what a
"token" is everywhere else (vocab, CER, the decoder grammars). Do not edit
without re-running the §7b scan and regenerating the JS parity fixtures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


@dataclass
class Ink:
    """A single ink: list of strokes, each an array of shape (3, N) = (x, y, t)."""

    strokes: list
    annotations: dict


def read_inkml_file(filename) -> Ink:
    """Reader for MathWriting's InkML files (official implementation)."""
    with open(filename) as f:
        root = ElementTree.fromstring(f.read())
    strokes, annotations = [], {}
    for element in root:
        tag = element.tag.removeprefix("{http://www.w3.org/2003/InkML}")
        if tag == "annotation":
            annotations[element.attrib.get("type")] = element.text
        elif tag == "trace":
            sx, sy, st = [], [], []
            for point in element.text.split(","):
                x, y, t = point.split(" ")
                sx.append(float(x)); sy.append(float(y)); st.append(float(t))
            strokes.append(np.array((sx, sy, st)))
    return Ink(strokes=strokes, annotations=annotations)


_COMMAND_RE = re.compile(r"\\(mathbb{[a-zA-Z]}|begin{[a-z]+}|end{[a-z]+}|operatorname\*|[a-zA-Z]+|.)")


def tokenize_expression(s: str) -> list[str]:
    r"""Split a LaTeX math string into tokens (official implementation).

    >>> tokenize_expression(r"\frac{1}{2}")
    ['\\frac', '{', '1', '}', '{', '2', '}']
    """
    tokens = []
    while s:
        if s[0] == "\\":
            tokens.append(_COMMAND_RE.match(s).group(0))
        else:
            tokens.append(s[0])
        s = s[len(tokens[-1]):]
    return tokens


def read_annotation_label(path: Path, label_key: str = "normalizedLabel") -> str:
    """Label text only (cheap coverage counting without building an Ink)."""
    ann = {}
    for el in ElementTree.parse(path).getroot():
        if el.tag.removeprefix("{http://www.w3.org/2003/InkML}") == "annotation":
            ann[el.attrib.get("type")] = el.text
    return ann.get(label_key) or ann.get("label") or ""


def ink_from_app(strokes, synth_dt: float = 8.0) -> Ink:
    """App-format strokes (dicts of x/y/t lists; t optional) -> an Ink object.

    The missing-timestamp synthesis (t = i * synth_dt) matches the JS wrapper.
    Used by the parity fixtures and the model-card snippet tests, which replay
    browser-side ink through the exact Python preprocessing."""
    arrs = []
    for s in strokes:
        xs = np.asarray(s["x"], dtype=np.float64)
        ys = np.asarray(s["y"], dtype=np.float64)
        if "t" in s and s["t"] is not None and len(s["t"]):
            ts = np.asarray(s["t"], dtype=np.float64)
        else:
            ts = np.arange(len(xs), dtype=np.float64) * synth_dt
        arrs.append(np.stack([xs, ys, ts]))
    return Ink(strokes=arrs, annotations={})