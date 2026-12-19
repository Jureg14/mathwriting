"""Parity gates — legacy §24 (JS decoder == Python decoder) and §24b (JS preprocessing ==
Python §6, bit-for-bit). The contract that decides whether a build may ship.

Fixture formats are unchanged (golden-master compatible). Two intentional fixes:
  1. parity_check.mjs builds the v2 grammar (buildGrammar) — the Python expectations
     were always computed with grammar="v2"; the legacy harness ran the LEGACY maps
     against v2 expectations and passed only because the fixtures dodged v2-only paths.
  2. the wrapper stub gets the RUN's CFG injected (smoke: MAX_POINTS 400) while the
     shipped wrapper keeps the full-mode constants — see jsassets.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .config import Config
from .data.vocab import BLANK
from .decode import build_grammar, ctc_beam_decode
from .runtime import node_path

NEG = -1e30

#: python kwarg name -> JS option name (the only spellings that differ)
_JS_KEY = {"blank_thresh": "blankThresh", "use_stack": "useStack", "stack_pen": "stackPen",
           "autoclose": "autoclose", "max_depth": "maxDepth", "beam": "beam", "topk": "topk"}


def _js_names(d: dict) -> dict:
    return {_JS_KEY[k]: v for k, v in d.items() if k in _JS_KEY}


def synthetic_logp(frames: list[dict], tok2id: dict, blank: int = BLANK) -> np.ndarray:
    """frames: list of {token_str: prob}; leftover mass -> blank. Legacy `_mk`."""
    import math

    lp = np.full((len(frames), len(tok2id)), NEG)
    for t, d in enumerate(frames):
        rest = 1.0
        for k, p in d.items():
            lp[t, tok2id[k]] = math.log(p); rest -= p
        lp[t, blank] = math.log(max(rest, 1e-300))
    return lp


def fixture_specs(tok2id: dict):
    """The synthetic grammar cases from §12. Bracket fixtures are included only when the
    vocab actually has those tokens (the excerpt may not). Legacy `_FIXTURES`."""
    specs = [
        ("trailing closer", [{"{": .95}, {"x": .95}, {"}": .20}], {}),
        ("stray closer", [{"}": .9}, {"x": .9}], {}),
    ]
    if "\\begin{matrix}" in tok2id:
        specs.append(("env nesting", [{"{": .9}, {"\\begin{matrix}": .9}, {"x": .9}],
                      {"stack_pen": 1.0}))
    if "\\{" in tok2id and "\\}" in tok2id:
        specs.append(("escaped braces", [{"\\{": .9}, {"x": .9}, {"\\}": .9}], {}))
    if "\\begin{matrix}" in tok2id:
        # stack-pressure case: only fixture-relevant when the vocab has an environment
        # to nest (a minimal excerpt vocab degenerates it into the trailing-closer case)
        specs.append(("double opener", [{"{": .9}, {}, {"{": .9}, {"x": .9}], {"stack_pen": 1.0}))
    return specs


def write_decoder_fixtures(*, cfg: Config, vocab, tok2id, parity_dir: Path,
                           model=None, dataset=None) -> list[dict]:
    """Writes parity_logp.f64 / parity_logits.f32 / parity_index.json (legacy schema).
    With model=None only the synthetic cases are written (no torch needed)."""
    parity_dir = Path(parity_dir)
    parity_dir.mkdir(parents=True, exist_ok=True)
    V = len(vocab)
    base_py = dict(cfg.decode_kwargs())                       # python names; grammar is a kind string
    grammar = build_grammar(tok2id, kind=base_py.pop("grammar"))
    base_js = _js_names(base_py)

    lp_chunks, lg_chunks, rows = [], [], []
    lp_off = lg_off = 0

    def add(name, lp64, override=None, lg32=None, greedy=None):
        nonlocal lp_off, lg_off
        T = int(lp64.shape[0])
        py = {**base_py, "grammar": grammar, **(override or {})}
        row = dict(name=name, T=T, off=lp_off, cfg=dict(override or {}),
                   expected=ctc_beam_decode(lp64, **py))
        lp_chunks.append(np.ascontiguousarray(lp64, np.float64).ravel())
        lp_off += T * V
        if lg32 is not None:
            row.update(hasLogits=True, logitsOff=lg_off, greedy=greedy)
            lg_chunks.append(np.ascontiguousarray(lg32, np.float32).ravel())
            lg_off += T * V
        else:
            row.update(hasLogits=False)
        rows.append(row)

    if model is not None and dataset is not None:
        # real validation samples — logits from the model, log-probs computed exactly as in eval
        import torch

        from .data.dataset import collate
        from .decode import greedy_decode_batch
        from .model import ctc_input_lengths

        pidx = sorted(np.random.default_rng(cfg.SEED + 11)
                      .choice(len(dataset), cfg.PARITY_N, replace=False).tolist())
        dev = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            for i in pidx:
                pts, sl, _, _ = collate([dataset[i]])
                lg = model(pts.to(dev)).float().cpu()
                T = int(ctc_input_lengths(sl, cfg.FRONTEND_STRIDE)[0])   # frontend frames
                lg32 = lg[0, :T].numpy().astype(np.float32)
                lp64 = torch.from_numpy(lg32).double().log_softmax(-1).numpy()
                g = greedy_decode_batch(torch.from_numpy(lg32)[None], torch.tensor([T]), V)[0]
                add(f"valid#{i}", lp64, None, lg32, g)

    for name, frames, override in fixture_specs(tok2id):
        add(name, synthetic_logp(frames, tok2id), override)

    np.concatenate(lp_chunks).astype("<f8").tofile(parity_dir / "parity_logp.f64")
    (np.concatenate(lg_chunks) if lg_chunks else np.zeros(0, np.float32)).astype("<f4").tofile(
        parity_dir / "parity_logits.f32")
    js_rows = [dict(r, cfg=_js_names(r["cfg"])) for r in rows]
    (parity_dir / "parity_index.json").write_text(json.dumps(
        dict(V=V, blank=BLANK, vocab=vocab, base=base_js, samples=js_rows),
        ensure_ascii=False), encoding="utf-8")
    return rows


# --------------------------------------------------------------------------- feature fixtures
def _feature_cases():
    """Deterministic synthetic ink exercising EVERY preprocessing path. Do not edit
    casually: the repo fixture file is generated from this exact code. (Legacy §24b.)"""
    rng = np.random.default_rng(4950)
    cases = []
    add = cases.append
    add(("single point", [{"x": [10.0], "y": [5.0], "t": [0.0]}]))
    add(("two points no t", [{"x": [0.0, 7.0], "y": [1.0, 2.5]}]))
    add(("multi-stroke gaps", [
        {"x": [0, 3, 6, 9, 12, 15, 18, 21], "y": [0, 1, 0, 1, 0, 1, 0, 1],
         "t": [0, 20, 40, 60, 80, 100, 120, 140]},
        {"x": [30, 33, 36, 39, 42, 45], "y": [5, 6, 5, 6, 5, 6],
         "t": [300, 320, 340, 360, 380, 400]},                       # 160 ms gap
        {"x": [50, 53, 56], "y": [9, 8, 9], "t": [800, 830, 860]},   # 400 ms gap
    ]))
    add(("longest-stroke tie", [
        {"x": [0, 1, 2, 3], "y": [0, 5, 0, 5], "t": [0, 10, 20, 30]},
        {"x": [10, 11, 12, 13], "y": [2, 7, 2, 7], "t": [100, 110, 120, 130]},
    ]))
    add(("non-monotonic t", [{"x": [0, 2, 4, 6], "y": [0, 1, 2, 3], "t": [50, 40, 45, 30]}]))
    add(("zero-duration strokes", [
        {"x": [1, 2, 3], "y": [4, 5, 6], "t": [10, 10, 10]},
        {"x": [8, 9], "y": [1, 2], "t": [99, 99]},
    ]))
    add(("degenerate bbox", [{"x": [4, 4, 4], "y": [7, 7, 7], "t": [0, 5, 10]}]))
    add(("tall aspect", [{"x": [5, 5.2, 4.8, 5.1], "y": [0, 12, 24, 36], "t": [0, 9, 18, 27]}]))
    add(("gap clamp > 1 s", [
        {"x": [0, 1], "y": [0, 1], "t": [0, 20]},
        {"x": [5, 6], "y": [2, 3], "t": [5000, 5020]},
    ]))
    add(("mixed sub-2-point strokes", [
        {"x": [3], "y": [8], "t": [5]},
        {"x": [6, 7], "y": [2, 3], "t": [60, 70]},
        {"x": [10], "y": [1], "t": [130]},
    ]))
    walk = np.cumsum(rng.standard_normal((400, 2)), 0) * 3.0
    add(("random walk no t", [{"x": walk[:, 0].tolist(), "y": walk[:, 1].tolist()}]))
    long_t = np.cumsum(rng.integers(8, 14, 3000)).tolist()
    lw = np.cumsum(rng.standard_normal((3000, 2)), 0)
    add(("cap 3000 -> 1200", [{"x": (lw[:, 0] * 2).tolist(), "y": lw[:, 1].tolist(), "t": long_t}]))
    return cases


def write_feature_fixtures(cfg: Config, parity_dir: Path) -> list[dict]:
    from .data.inkml import ink_from_app
    from .data.preprocess import preprocess_ink, preprocess_ink_v1

    parity_dir = Path(parity_dir)
    parity_dir.mkdir(parents=True, exist_ok=True)
    fix = []
    for name, strokes in _feature_cases():
        ink = ink_from_app(strokes)
        f1 = preprocess_ink_v1(ink, cfg.HZ, cfg.MAX_POINTS)
        f2 = preprocess_ink(ink, cfg.HZ, cfg.MAX_POINTS, gap_clip=cfg.GAP_CLIP)
        assert f1 is not None and f2 is not None and len(f1) == len(f2), name
        assert f2.shape[1] == cfg.FEATURES_V2 and np.isfinite(f2).all(), name
        fix.append(dict(name=name, strokes=strokes, T=int(len(f2)),
                        expectedV1=dict(T=int(len(f1)),
                                        f32=base64.b64encode(np.ascontiguousarray(f1, np.float32).tobytes()).decode()),
                        expectedV2=dict(T=int(len(f2)),
                                        f32=base64.b64encode(np.ascontiguousarray(f2, np.float32).tobytes()).decode())))
    (parity_dir / "feature_fixtures.json").write_text(json.dumps(fix, indent=1),
                                                      encoding="utf-8")
    return fix


# --------------------------------------------------------------------------- harnesses
_ORT_IMPORT_RE = re.compile(r"^import \* as ort from 'onnxruntime-web';[ \t]*$", re.M)

DECODER_HARNESS = r'''import fs from 'node:fs';
import { buildGrammar, logSoftmax, ctcBeamDecode, greedyDecode } from './mathwriting_ctc_decode.js';
const here = new URL('./', import.meta.url);
const idx  = JSON.parse(fs.readFileSync(new URL('parity_index.json', here), 'utf8'));
const b64  = fs.readFileSync(new URL('parity_logp.f64', here));
const lp   = new Float64Array(b64.buffer.slice(b64.byteOffset, b64.byteOffset + b64.byteLength));
const b32  = fs.readFileSync(new URL('parity_logits.f32', here));
const lg   = new Float32Array(b32.buffer.slice(b32.byteOffset, b32.byteOffset + b32.byteLength));
// FIX (refactor phase 5): the legacy harness built buildBracketMaps (LEGACY maps) while the
// Python expectations were computed with grammar="v2" — like-with-unlike. Expectations are v2,
// so the harness must run the v2 grammar.
const V = idx.V, G = buildGrammar(idx.vocab);
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
let fail = 0, smax = 0; const times = [];
console.log(`bracket pairs: ${[...G.open].map(([o, c]) => idx.vocab[o] + '->' + idx.vocab[c]).join(', ')}`);
for (const s of idx.samples) {
  const cfg = { ...idx.base, ...s.cfg, blank: idx.blank };
  const ref = lp.subarray(s.off, s.off + s.T * V);
  const got = ctcBeamDecode(ref, s.T, V, G, cfg);
  if (!eq(got, s.expected)) { fail++; console.log(`FAIL beam   ${s.name}\npy: ${s.expected}\njs: ${got}`); }
  if (!s.hasLogits) continue;
  const ls   = lg.subarray(s.logitsOff, s.logitsOff + s.T * V);
  const mine = logSoftmax(ls, s.T, V);
  for (let i = 0; i < mine.length; i++) smax = Math.max(smax, Math.abs(mine[i] - ref[i]));
  if (!eq(greedyDecode(ls, s.T, V, idx.blank), s.greedy)) { fail++; console.log(`FAIL greedy ${s.name}`); }
  if (!eq(ctcBeamDecode(mine, s.T, V, G, cfg), s.expected)) { fail++; console.log(`FAIL e2e    ${s.name}`); }
  const ts = [];
  for (let r = 0; r < 5; r++) { const t0 = performance.now(); ctcBeamDecode(mine, s.T, V, G, cfg); ts.push(performance.now() - t0); }
  ts.sort((a, b) => a - b); times.push({ T: s.T, ms: ts[2] });
}
console.log(`\nsamples ${idx.samples.length} | failures ${fail}`);
console.log(`log-softmax max |delta| vs torch: ${smax.toExponential(2)}  (expect < 1e-12)`);
if (times.length) {
  const ms = times.map(t => t.ms).sort((a, b) => a - b);
  console.log(`decode ms (Node, median of 5): median ${ms[ms.length >> 1].toFixed(1)} | max ${ms[ms.length - 1].toFixed(1)}`);
  console.log('per sample: ' + times.map(t => `T=${t.T}:${t.ms.toFixed(1)}`).join('  '));
}
process.exit(fail ? 1 : 0);
'''

FEATURE_HARNESS = r'''import fs from 'node:fs';
import { preprocessForModel } from './mathwriting_ctc_web_noort.js';
const idx = JSON.parse(fs.readFileSync(new URL('feature_fixtures.json', import.meta.url), 'utf8'));
let fail = 0, smax = 0;
for (const s of idx) {
  const prep = preprocessForModel(s.strokes.map(st => ({
    points: st.x.map((x, i) => (st.t == null ? { x, y: st.y[i] }
                                               : { x, y: st.y[i], t: st.t[i] })),
  })));
  if (!prep || prep.seqLen !== s.expectedV2.T) { fail++; console.log(`FAIL T      ${s.name}`); continue; }
  const got = new Uint8Array(prep.points.buffer, prep.points.byteOffset, prep.points.byteLength);
  const want = Buffer.from(s.expectedV2.f32, 'base64');
  const g32 = new Float32Array(got.buffer, got.byteOffset, got.byteLength / 4);
  const w32 = new Float32Array(want.buffer, want.byteOffset, want.byteLength / 4);
  if (Buffer.from(got).compare(want) !== 0) {
    fail++;
    let worst = 0;
    for (let i = 0; i < w32.length; i++) worst = Math.max(worst, Math.abs(g32[i] - w32[i]));
    smax = Math.max(smax, worst);
    console.log(`FAIL bits   ${s.name} (max |delta| ${worst.toExponential(2)})`);
  }
}
console.log(`feature parity: ${idx.length} cases, failures ${fail}` +
            (smax ? `, max |delta| ${smax.toExponential(2)}` : ''));
process.exit(fail ? 1 : 0);
'''


def write_harnesses(cfg: Config, parity_dir: Path, src_dir: Path) -> None:
    """Copies the canonical decoder next to the harnesses, builds the ort-stubbed wrapper
    copy (with the RUN's CFG injected), and writes both .mjs harnesses."""
    from . import jsassets

    parity_dir = Path(parity_dir)
    parity_dir.mkdir(parents=True, exist_ok=True)
    (parity_dir / "mathwriting_ctc_decode.js").write_text(
        (src_dir / jsassets.CANONICAL[0]).read_text(encoding="utf-8"), encoding="utf-8")
    web = (src_dir / jsassets.CANONICAL[1]).read_text(encoding="utf-8")
    stub, n = _ORT_IMPORT_RE.subn("const ort = null;  // stub for the Node parity test only",
                                  web, count=1)
    assert n == 1, "could not find the onnxruntime-web import in the canonical wrapper"
    full_line, run_line = jsassets.full_cfg_line(), jsassets.cfg_line(cfg)
    if stub.count(full_line) != 1:
        raise RuntimeError("canonical wrapper CFG line drifted — run tools/extract_js.py --check")
    if run_line != full_line:
        stub = stub.replace(full_line, run_line)     # smoke constants, stub copy ONLY
    (parity_dir / "mathwriting_ctc_web_noort.js").write_text(stub, encoding="utf-8")
    (parity_dir / "parity_check.mjs").write_text(DECODER_HARNESS, encoding="utf-8")
    (parity_dir / "feature_check.mjs").write_text(FEATURE_HARNESS, encoding="utf-8")


def run_harness(harness: Path):
    """Returns CompletedProcess, or None when node is absent."""
    node = node_path()
    if node is None:
        return None
    return subprocess.run([node, str(harness)], capture_output=True, text=True)