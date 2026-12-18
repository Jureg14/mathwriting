#!/usr/bin/env python3
"""E-ink handwriting sample collector.

A tiny zero-dependency tool for collecting (prompt text, handwritten ink) pairs
with a USB drawing tablet (or any pointer device: pen / mouse / touch).

Run it, open the printed URL in a browser, write the shown prompt on the
whiteboard, press Enter. Every accepted sample is stored as one JSON file plus
a line in manifest.jsonl, so prompt text and ink always stay matched.

Standard library only -- no pip installs needed. Python 3.8+.

Usage:
    python collector.py                     # serve on http://127.0.0.1:8765
    python collector.py --port 3000
    python collector.py --host 0.0.0.0      # also reachable from an e-ink
                                            # tablet on the same Wi-Fi/LAN
    python collector.py --out D:\\data\\eink_samples
    python collector.py --no-browser
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.sax.saxutils import escape  # noqa: F401  (re-exported for export_inkml)

SCRIPT_DIR = Path(__file__).resolve().parent
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB is far beyond any realistic sample
MAX_STROKES = 500
MAX_POINTS_TOTAL = 50_000
MAX_LABEL_CHARS = 300

# ---------------------------------------------------------------------------
# Default prompt list. Written to prompts.json on first start; edit that file
# afterwards (server re-reads it on every page load / refresh).
# Groups are flattened top-to-bottom; the UI shows the group name as a tag.
# Use MathWriting-style ground-truth notation so saved labels can be fed to
# the recognizer as CTC targets without any conversion.
# ---------------------------------------------------------------------------
DEFAULT_PROMPTS = {
    "digits": [str(d) for d in range(10)],
    "lowercase": list("abcdefghijklmnopqrstuvwxyz"),
    "uppercase": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "greek": [
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon",
        "\\theta", "\\lambda", "\\mu", "\\pi",
        "\\rho", "\\sigma", "\\tau", "\\phi", "\\varphi", "\\omega",
        "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Sigma", "\\Phi", "\\Omega",
    ],
    "operators": ["+", "-", "=", "<", ">", "(", ")", "[", "]", "{", "}",
                  ",", ".", "/", "!", "|", "%", "~", "^", "_"],
    "expressions": [
        "1+1=2", "2+3=5", "7-4=3", "3\\times4=12", "6/2=3",
        "x+y=7", "y=2x+1", "y=mx+b",
        "x^{2}", "2^{n}", "e^{x}", "x^{2}+y^{2}=z^{2}", "a^{2}+b^{2}=c^{2}",
        "a_{1}+a_{2}", "t_{0}", "x_{i}^{2}",
        "\\frac{1}{2}", "\\frac{a}{b}", "\\frac{x^{2}}{2}", "\\frac{dy}{dx}",
        "sqrt(2)", "sqrt(x+1)", "\\sqrt{2}", "\\sqrt{x+1}",
        "sin(x)", "cos(\\theta)", "tan(x)", "ln(x)", "log(x)",
        "f(x)=x^{2}", "\\pi\\approx3.14", "45^{\\circ}", "50\\%",
        "n>0", "x\\leq5", "a\\neqb", "a\\rightarrowb", "p\\propto1/s",
        "\\hat{x}", "\\bar{x}", "\\dot{x}", "\\vec{v}",
        "|x|", "\\alpha+\\beta=\\gamma",
        "\\sum_{i=1}^{n}x_{i}", "\\int_{0}^{1}xdx",
    ],
}


def load_prompts(path: Path) -> tuple[list[str], list[dict]]:
    """Load prompts.json. Returns (flat_prompts, groups) where groups is
    [{'name': str, 'start': int, 'count': int}, ...] (empty for flat lists)."""
    if not path.exists():
        path.write_text(
            json.dumps(DEFAULT_PROMPTS, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[prompts] created default prompt list at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    groups: list[dict] = []
    flat: list[str] = []
    if isinstance(raw, list):
        items = [(None, raw)]
    elif isinstance(raw, dict):
        items = list(raw.items())
    else:
        raise ValueError("prompts.json must be a list or a {group: [items]} object")
    for name, arr in items:
        if not isinstance(arr, list):
            raise ValueError(f"prompt group {name!r} must be a list of strings")
        strs = [str(x) for x in arr if str(x).strip()]
        if name is not None and strs:
            groups.append({"name": name, "start": len(flat), "count": len(strs)})
        flat.extend(strs)
    if not flat:
        raise ValueError("prompts.json contains no prompts")
    return flat, groups


def slugify(label: str) -> str:
    """ASCII-safe, filename-friendly slug of the label (best effort)."""
    s = label.strip()
    try:
        s = s.encode("ascii", "ignore").decode("ascii")
    except Exception:
        s = ""
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9+\-^_={}().,]", "", s)
    s = s.strip("._")[:24]
    return s or "sample"


class Collector:
    """Thread-safe sample store: JSON files + manifest.jsonl."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.samples_dir = out_dir / "samples"
        self.manifest = out_dir / "manifest.jsonl"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.seq = 0

    # -- writing ------------------------------------------------------------
    def next_id(self, label: str) -> str:
        with self.lock:
            self.seq += 1
            seq = self.seq
        now = datetime.now()
        ms = now.microsecond // 1000
        return f"{now:%Y%m%d_%H%M%S}_{ms:03d}_{seq:05d}_{slugify(label)}"

    def save(self, record: dict) -> tuple[str, int]:
        sample_id = record["id"]
        n_strokes = len(record["strokes"])
        n_points = sum(len(s) for s in record["strokes"])
        line = {
            "file": f"samples/{sample_id}.json",
            "id": sample_id,
            "label": record["label"],
            "n_strokes": n_strokes,
            "n_points": n_points,
            "duration_ms": record.get("duration_ms"),
            "pointer_type": record.get("device", {}).get("pointer_type"),
            "session_id": record.get("session_id"),
            "saved_at": record.get("collected_at"),
        }
        with self.lock:
            path = self.samples_dir / f"{sample_id}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False)
                f.write("\n")
            with open(self.manifest, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            total = sum(1 for _ in open(self.manifest, encoding="utf-8"))
        return line["file"], total

    # -- reading ------------------------------------------------------------
    def stats(self) -> dict:
        total = 0
        per_label: dict[str, int] = {}
        if self.manifest.exists():
            with open(self.manifest, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    total += 1
                    per_label[row.get("label", "?")] = (
                        per_label.get(row.get("label", "?"), 0) + 1
                    )
        return {"total": total, "per_label": per_label}


def validate_sample(body: dict) -> tuple[dict, str | None]:
    """Validate the JSON posted by the page; returns (record, error)."""
    if not isinstance(body, dict):
        return {}, "body must be a JSON object"
    label = body.get("label")
    if not isinstance(label, str) or not label.strip():
        return {}, "label must be a non-empty string"
    label = label.strip()[:MAX_LABEL_CHARS]
    strokes = body.get("strokes")
    if not isinstance(strokes, list) or not strokes:
        return {}, "strokes must be a non-empty list"
    if len(strokes) > MAX_STROKES:
        return {}, f"too many strokes (max {MAX_STROKES})"
    total_points = 0
    cleaned_strokes: list[list[dict]] = []
    for si, stroke in enumerate(strokes):
        if not isinstance(stroke, list) or not stroke:
            return {}, f"stroke {si} must be a non-empty list of points"
        cleaned: list[dict] = []
        for pi, pt in enumerate(stroke):
            if not isinstance(pt, dict):
                return {}, f"point {pi} of stroke {si} must be an object"
            try:
                x = float(pt["x"]); y = float(pt["y"]); t = float(pt["t"])
            except (KeyError, TypeError, ValueError):
                return {}, f"point {pi} of stroke {si} needs numeric x, y, t"
            if not (abs(x) < 1e6 and abs(y) < 1e6 and abs(t) < 1e9):
                return {}, f"point {pi} of stroke {si} out of range"
            p = pt.get("p")
            p = round(float(p), 3) if isinstance(p, (int, float)) else 0.0
            cleaned.append({"x": round(x, 2), "y": round(y, 2),
                            "t": round(t, 1), "p": p})
        total_points += len(cleaned)
        cleaned_strokes.append(cleaned)
    if total_points > MAX_POINTS_TOTAL:
        return {}, f"too many points in total (max {MAX_POINTS_TOTAL})"

    canvas = body.get("canvas") or {}
    try:
        canvas = {"width": round(float(canvas.get("width", 0)), 1),
                  "height": round(float(canvas.get("height", 0)), 1)}
    except (TypeError, ValueError):
        return {}, "canvas.width/height must be numbers"

    device = body.get("device") or {}
    if not isinstance(device, dict):
        device = {}
    device = {
        "pointer_type": str(device.get("pointer_type", "unknown"))[:20],
        "max_pressure": device.get("max_pressure"),
        "dpr": device.get("dpr"),
        "user_agent": str(device.get("user_agent", ""))[:300],
    }

    duration = body.get("duration_ms")
    duration = round(float(duration), 1) if isinstance(duration, (int, float)) else None
    prompt_index = body.get("prompt_index")
    if not isinstance(prompt_index, int):
        prompt_index = None
    session_id = str(body.get("session_id", ""))[:64]

    record = {
        "format_version": 1,
        "id": "",  # filled by Collector.save()/next_id
        "label": label,
        "prompt_index": prompt_index,
        "strokes": cleaned_strokes,
        "canvas": canvas,
        "device": device,
        "duration_ms": duration,
        "n_points": total_points,
        "session_id": session_id,
        "collected_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
    }
    return record, None


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


class Handler(BaseHTTPRequestHandler):
    collector: Collector
    prompts: list[str]
    groups: list[dict]
    index_html: bytes

    # -- helpers ------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        sys.stderr.write("[http] %s\n" % (fmt % args))

    # -- routes -------------------------------------------------------------
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/", "/index.html"):
            self._send(200, self.index_html, "text/html; charset=utf-8")
        elif path == "/api/prompts":
            self._json(200, {"prompts": self.prompts, "groups": self.groups})
        elif path == "/api/stats":
            self._json(200, self.collector.stats())
        elif path == "/api/health":
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/save":
            self._json(404, {"error": f"not found: {path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(413, {"error": "invalid or oversized request body"})
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": f"bad JSON: {exc}"})
            return
        record, err = validate_sample(body)
        if err:
            self._json(400, {"error": err})
            return
        record["id"] = self.collector.next_id(record["label"])
        file_rel, total = self.collector.save(record)
        print(f"[saved] {file_rel}  label={record['label']!r} "
              f"strokes={len(record['strokes'])} points={record['n_points']} "
              f"(total {total})")
        self._json(200, {"ok": True, "file": file_rel, "id": record["id"],
                         "total": total})


def build_server(args: argparse.Namespace) -> ThreadingHTTPServer:
    out_dir = Path(args.out).resolve()
    collector = Collector(out_dir)
    prompts, groups = load_prompts(SCRIPT_DIR / "prompts.json")

    Handler.collector = collector
    Handler.prompts = prompts
    Handler.groups = groups
    Handler.index_html = (SCRIPT_DIR / "index.html").read_bytes()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    print("=" * 62)
    print("E-ink handwriting sample collector")
    print("-" * 62)
    print(f"  open:        http://{'127.0.0.1' if args.host == '127.0.0.1' else args.host}:{args.port}/")
    if args.host == "0.0.0.0":
        ip = lan_ip()
        if ip:
            print(f"  on the LAN:  http://{ip}:{args.port}/   (e.g. from an e-ink tablet)")
    print(f"  prompts:     {len(prompts)} in {SCRIPT_DIR / 'prompts.json'}"
          f"  ({len(groups)} groups)" if groups else
          f"  prompts:     {len(prompts)} in {SCRIPT_DIR / 'prompts.json'}")
    print(f"  samples to:  {out_dir}")
    print("  keys:        Enter = done   R = retry   S = skip   Ctrl+Z = undo stroke")
    print("  stop:        Ctrl+C")
    print("=" * 62)
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect (text, ink) pairs locally.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (use 0.0.0.0 to serve on the LAN)")
    ap.add_argument("--out", default="collected_samples",
                    help="output directory (default: ./collected_samples)")
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the browser automatically")
    args = ap.parse_args()

    server = build_server(args)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(
            f"http://127.0.0.1:{args.port}/")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[stop] bye")
        server.server_close()


if __name__ == "__main__":
    main()
