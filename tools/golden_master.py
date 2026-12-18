#!/usr/bin/env python3
"""Golden master for the monolith -> package refactor.

    # 1. BEFORE any edits: run the legacy script in smoke mode and snapshot it
    python tools/golden_master.py capture --run-dir /tmp/gm --run \
        --legacy ../train_mathwriting.py --out golden/smoke.json

    # 2. after each phase: snapshot the new run and diff
    python tools/golden_master.py compare --run-dir runs/smoke --golden golden/smoke.json

Comparison rule: floats are measurements (tolerance), everything else is a
contract (exact). ONNX and checkpoint BYTES are deliberately not captured —
they are not stable across torch/onnx versions; their decoded outputs are.

Use --allow-hardware-drift when comparing across machines: mismatches in the
model-derived decoder fixtures become warnings (the synthetic fixtures stay hard).
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

MANIFEST_VERSION = 1
FLOAT_KEYS_SKIP = {"seconds", "decode_s", "ms_med", "ms_p95", "it_per_s", "approx_hours",
                   "preprocessMs", "decodeMs", "median", "p95", "generated_utc"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _jsha(obj) -> str:
    return _sha(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode())


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _find(run_dir: Path, *rel: str) -> Path | None:
    """Artifacts moved between layouts; look in the known homes."""
    for r in rel:
        for cand in (run_dir / r, *run_dir.glob(f"*/{r}"), *run_dir.glob(f"*/*/{r}")):
            if cand.is_file():
                return cand
    return None


def snapshot(run_dir: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    snap: dict = {"manifest_version": MANIFEST_VERSION, "run_dir_name": run_dir.name}

    vocab = _find(run_dir, "vocab.json")
    if vocab:
        v = _read_json(vocab)
        snap["vocab"] = {"n": len(v), "sha256": _jsha(v), "head": v[:12], "tail": v[-12:]}

    fx = _find(run_dir, "parity/feature_fixtures.json")
    if fx:
        cases = _read_json(fx)
        snap["feature_fixtures"] = {
            c["name"]: {
                "T": c["T"],
                "v1_sha": _sha(base64.b64decode(c["expectedV1"]["f32"])),
                "v2_sha": _sha(base64.b64decode(c["expectedV2"]["f32"])),
            } for c in cases
        }

    pi = _find(run_dir, "parity/parity_index.json")
    if pi:
        idx = _read_json(pi)
        snap["decoder_fixtures"] = {
            s["name"]: {"T": s["T"], "cfg": s["cfg"], "expected": s["expected"],
                        "greedy": s.get("greedy"), "model_derived": s["name"].startswith("valid#")}
            for s in idx["samples"]
        }
        snap["parity_base"] = idx["base"]

    hist = _find(run_dir, "logs/training_history.csv", "training_history.csv")
    if hist:
        with hist.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        snap["history"] = [
            {k: (float(v) if k not in ("epoch", "eval_n", "skipped_steps", "infeasible_samples")
                 and v not in ("", None) else int(float(v)) if v not in ("", None) else None)
             for k, v in r.items()}
            for r in sorted(rows, key=lambda r: int(float(r["epoch"])))
        ]

    for key, names in (("eval_summary", ("logs/eval_summary.json", "eval_summary.json")),
                       ("beam_summary", ("logs/beam_eval_summary.json", "beam_eval_summary.json")),
                       ("onnx_decoder_eval", ("logs/onnx_decoder_eval.json", "onnx_decoder_eval.json"))):
        doc = _read_json(_find(run_dir, *names)) if _find(run_dir, *names) else None
        if doc is not None:
            snap[key] = doc

    cache = {}
    for meta in sorted(run_dir.glob("**/cache*/*.meta.json")):
        m = _read_json(meta)
        cache[meta.name] = {
            "n": len(m.get("labels", [])),
            "sum_lengths": int(sum(m.get("lengths", []))),
            "skips": m.get("skips"),
            "labels_sha": _jsha(m.get("labels")),
            "files_sha": _jsha(m.get("files")),
        }
    if cache:
        snap["cache_meta"] = cache
    return snap


def _walk(a, b, path, diffs, tol, drift_ok):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                diffs.append(("added", f"{path}.{k}", None, b[k]))
            elif k not in b:
                diffs.append(("missing", f"{path}.{k}", a[k], None))
            else:
                _walk(a[k], b[k], f"{path}.{k}", diffs, tol, drift_ok)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(("length", path, len(a), len(b)))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", diffs, tol, drift_ok)
        return
    leaf = path.rsplit(".", 1)[-1].split("[")[0]
    if leaf in FLOAT_KEYS_SKIP:
        return
    if isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            diffs.append(("type", path, a, b))
            return
        if math.isnan(fa) and math.isnan(fb):
            return
        if not math.isclose(fa, fb, rel_tol=tol, abs_tol=tol):
            diffs.append(("float", path, fa, fb))
        return
    if a != b:
        kind = "drift" if (drift_ok and ".decoder_fixtures." in path) else "exact"
        diffs.append((kind, path, a, b))


def compare(golden: dict, current: dict, tol: float, drift_ok: bool) -> int:
    diffs: list[tuple] = []
    for key in sorted(set(golden) | set(current)):
        if key in ("manifest_version", "run_dir_name"):
            continue
        if key not in current:
            diffs.append(("missing-section", key, "present", "absent"))
        elif key not in golden:
            diffs.append(("new-section", key, "absent", "present"))
        else:
            _walk(golden[key], current[key], key, diffs, tol, drift_ok)

    hard = [d for d in diffs if d[0] not in ("drift", "new-section")]
    soft = [d for d in diffs if d[0] in ("drift", "new-section")]
    for kind, path, a, b in soft:
        print(f"  {kind:<14} {path}\n    golden: {a}\n    current: {b}")
    for kind, path, a, b in hard:
        print(f"  MISMATCH ({kind}) {path}\n    golden:  {a}\n    current: {b}")
    print(f"\n{len(hard)} mismatch(es), {len(soft)} warning(s)")
    if not hard:
        print("GOLDEN MASTER OK")
    return 1 if hard else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture", help="snapshot a completed run")
    c.add_argument("--run-dir", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--run", action="store_true", help="run the legacy script first")
    c.add_argument("--legacy", type=Path, help="path to train_mathwriting.py")
    c.add_argument("--mode", default="smoke", choices=("smoke", "full"))

    d = sub.add_parser("compare", help="diff a run against the golden master")
    d.add_argument("--run-dir", type=Path, required=True)
    d.add_argument("--golden", type=Path, required=True)
    d.add_argument("--tol", type=float, default=1e-6)
    d.add_argument("--allow-hardware-drift", action="store_true")

    args = ap.parse_args()
    if args.cmd == "capture":
        if args.run:
            if not args.legacy or not args.legacy.is_file():
                print("--run needs --legacy pointing at train_mathwriting.py", file=sys.stderr)
                return 2
            args.run_dir.mkdir(parents=True, exist_ok=True)
            print(f"running legacy {args.legacy} --mode {args.mode} in {args.run_dir} ...")
            r = subprocess.run([sys.executable, str(args.legacy.resolve()), "--mode", args.mode],
                               cwd=args.run_dir)
            if r.returncode != 0:
                print("legacy run failed; not capturing", file=sys.stderr)
                return r.returncode
        snap = snapshot(args.run_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(snap, indent=2, sort_keys=True), encoding="utf-8")
        print(f"captured {len(snap) - 2} section(s) -> {args.out}")
        return 0

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    return compare(golden, snapshot(args.run_dir), args.tol, args.allow_hardware_drift)


if __name__ == "__main__":
    raise SystemExit(main())