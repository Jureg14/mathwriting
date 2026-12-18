#!/usr/bin/env python3
"""Convert collected JSON samples into MathWriting-style InkML.

Input : <src>/samples/*.json  (written by collector.py)
Output: <dst>/<id>.inkml      (same trace format as the MathWriting dataset:
                               "X Y T" points separated by commas, label in
                               an <annotation type="label">)

Usage:
    python export_inkml.py                          # defaults shown below
    python export_inkml.py --src collected_samples --dst collected_samples/inkml

After exporting, point your data pipeline at the output folder (it globs
*.inkml per split directory, same as the MathWriting dataset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

INKML_TEMPLATE = """<ink xmlns="http://www.w3.org/2003/InkML">
  <annotation type="label">{label}</annotation>
  <annotation type="normalizedLabel">{normalized}</annotation>
  <annotation type="splitTagOriginal">collected</annotation>
  <annotation type="inkCreationMethod">human</annotation>
  <annotation type="sampleId">{sid}</annotation>
  <traceFormat>
    <channel name="X" type="decimal" />
    <channel name="Y" type="decimal" />
    <channel name="T" type="decimal" units="ms" />
  </traceFormat>
{traces}</ink>
"""


def sample_to_inkml(rec: dict) -> str:
    traces = []
    for i, stroke in enumerate(rec.get("strokes", [])):
        pts = ",".join(f"{p['x']:.2f} {p['y']:.2f} {p['t']:.1f}" for p in stroke)
        traces.append(f'  <trace id="{i}">{escape(pts)}</trace>\n')
    return INKML_TEMPLATE.format(
        label=escape(rec.get("label", "")),
        # The prompts are already written in MathWriting's canonical notation,
        # so the normalized label equals the label.
        normalized=escape(rec.get("label", "")),
        sid=escape(rec.get("id", "")),
        traces="".join(traces),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="collected_samples",
                    help="collector output directory (default: ./collected_samples)")
    ap.add_argument("--dst", default=None,
                    help="output directory (default: <src>/inkml)")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst) if args.dst else src / "inkml"
    samples_dir = src / "samples"
    if not samples_dir.is_dir():
        raise SystemExit(f"no samples directory at {samples_dir} -- run collector.py first")

    dst.mkdir(parents=True, exist_ok=True)
    n_ok = n_bad = 0
    for path in sorted(samples_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            strokes = rec.get("strokes") or []
            if not strokes:
                raise ValueError("empty strokes")
            (dst / f"{rec.get('id', path.stem)}.inkml").write_text(
                sample_to_inkml(rec), encoding="utf-8")
            n_ok += 1
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            print(f"[skip] {path.name}: {exc}")
            n_bad += 1
    print(f"exported {n_ok} inkml file(s) -> {dst}"
          + (f" ({n_bad} skipped)" if n_bad else ""))


if __name__ == "__main__":
    main()
