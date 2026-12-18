
// mathwriting_ctc_web.js - browser wrapper for the MathWriting CTC Transformer.
// Preprocessing mirrors the training notebook exactly — input representation v2:
// HZ=50 time resample, MAX_POINTS cap, ISOTROPIC normalisation (aspect ratio
// survives), motion deltas, baseline offset, inter-stroke time gaps, and a
// valid channel (1 = real frame). The model's strided conv frontend HALVES the
// frame rate: logits carry ceil(T/2) frames, so decoding runs on logits.dims[1],
// never on the input point count.
// Decoding = CTC prefix beam search + grammar stack (required script/fracs
// openers, \frac group arity, \langle/\rangle + ket-bar pairing).
// Point timestamps `t` must be in MILLISECONDS.
//
//   const session = await loadModel('/models/mathwriting/mathwriting_ctc_fp32.onnx');
//   const vocab   = await (await fetch('/models/mathwriting/vocab.json')).json();
//   const latex   = await recognizeLatex(session, strokes, vocab);
//   const info    = await recognize(session, strokes, vocab);   // + ids, timings, balanced

import * as ort from 'onnxruntime-web';
import { buildGrammar, logSoftmax, ctcBeamDecode, greedyDecode, isBalanced,
         tokensToLatex, selectRenderable } from './mathwriting_ctc_decode.js';

const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };
const DECODE_DEFAULTS = { beam: 16, topk: 12, blankThresh: 0.999,
                          useStack: true, stackPen: 3.0, autoclose: true, maxDepth: 12 };

export async function loadModel(modelPath) {
  return ort.InferenceSession.create(modelPath, {
    executionProviders: ['webgpu', 'wasm'],   // falls back automatically
    graphOptimizationLevel: 'all',
  });
}

const _grammars = new WeakMap();
function grammarFor(vocab) {
  let g = _grammars.get(vocab);
  if (!g) { g = buildGrammar(vocab); _grammars.set(vocab, g); }
  return g;
}

// Python's round() rounds .5 to the nearest EVEN integer, Math.round() rounds it up: match training exactly.
function roundHalfEven(v) {
  const r = Math.round(v);
  return (Math.abs(v - Math.trunc(v)) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

function resampleStroke(points, hz) {
  if (points.length <= 2) return points.slice();
  let last = -Infinity;
  const ts = points.map(p => { last = Math.max(last, p.t); return last; });
  const dur = ts[ts.length - 1] - ts[0];
  if (dur <= 0) return points.slice();
  const n = Math.max(2, Math.min(points.length, roundHalfEven(dur / 1000 * hz)));
  if (n === points.length) return points.slice();
  const out = [];
  for (let i = 0; i < n; i++) {
    const tt = ts[0] + dur * i / (n - 1);
    let j = 1;
    while (j < ts.length - 1 && ts[j] < tt) j++;
    const f = (tt - ts[j - 1]) / Math.max(1e-9, ts[j] - ts[j - 1]);
    out.push({ x: points[j - 1].x + f * (points[j].x - points[j - 1].x),
               y: points[j - 1].y + f * (points[j].y - points[j - 1].y) });
  }
  return out;
}

// GAP_CLIP = log1p(1000 ms) rounded to 4 decimals — gaps saturate at ~1 s.
const GAP_CLIP = 6.9088;

// Input representation v2 — channels: 0 x, 1 y (isotropic), 2 yb (baseline
// offset), 3 dx, 4 dy, 5 pen, 6 gap, 7 valid. Returns
// { points: Float32Array(T*FEATURES), seqLen: T } or null for empty ink.
// Mirrors notebook §6 preprocess_ink() + features_v2() exactly.
export function preprocessForModel(strokes) {
  const t0 = performance.now();
  const resampled = [];
  const spans = [];                       // [tFirst, tLast] of each stroke's ORIGINAL stamps
  for (const s of strokes || []) {
    const pts = (s.points || []).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
    if (pts.length === 0) continue;
    const withT = pts.map((p, i) => ({ x: p.x, y: p.y, t: Number.isFinite(p.t) ? p.t : i * 8 }));
    let last = -Infinity, tA = Infinity, tB = -Infinity;
    for (const p of withT) {
      const tt = Math.max(last, p.t);     // same monotonic guard resampleStroke applies
      last = tt;
      if (tt < tA) tA = tt;
      if (tt > tB) tB = tt;
    }
    spans.push([tA, tB]);
    resampled.push(resampleStroke(withT, CFG.HZ));
  }
  if (resampled.length === 0) return null;

  let pts = [];
  const sid = [];
  resampled.forEach((s, si) => { s.forEach(p => { pts.push([p.x, p.y]); sid.push(si); }); });
  if (pts.length === 0) return null;

  if (pts.length > CFG.MAX_POINTS) {
    const keep = new Set();
    for (let i = 0; i < CFG.MAX_POINTS; i++) {
      keep.add(roundHalfEven(i * (pts.length - 1) / (CFG.MAX_POINTS - 1)));
    }
    const p2 = [], s2 = [];
    pts.forEach((p, i) => { if (keep.has(i)) { p2.push(p); s2.push(sid[i]); } });
    pts = p2; sid.length = 0; sid.push(...s2);
  }

  // per-stroke gaps, indexed by ORIGINAL stroke id
  const gaps = new Array(resampled.length).fill(0);
  for (let k = 1; k < resampled.length; k++) {
    const g = Math.max(0, spans[k][0] - spans[k - 1][1]);
    gaps[k] = Math.min(GAP_CLIP, Math.log1p(g));
  }

  const T = pts.length;

  // isotropic normalisation: centre the bbox, divide by its LARGER side
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  let sc = Math.max(maxX - minX, maxY - minY);
  if (sc < 1e-6) sc = 1;

  // baseline: median normalised y of the longest present stroke (earliest on ties)
  const counts = new Map();
  for (const si of sid) counts.set(si, (counts.get(si) || 0) + 1);
  let bestSi = -1, bestN = -1;
  for (const [si, n] of counts) { if (n > bestN) { bestN = n; bestSi = si; } }
  const ys = [];
  for (let i = 0; i < T; i++) { if (sid[i] === bestSi) ys.push((pts[i][1] - cy) / sc); }
  ys.sort((a, b) => a - b);
  const mid = ys.length >> 1;
  const baseline = ys.length % 2 ? ys[mid] : (ys[mid - 1] + ys[mid]) / 2;

  const data = new Float32Array(T * CFG.FEATURES);
  let prevX = 0, prevY = 0, prevSid = -1;
  for (let i = 0; i < T; i++) {
    const X = (pts[i][0] - cx) / sc;
    const Y = (pts[i][1] - cy) / sc;
    const start = sid[i] !== prevSid;
    const o = i * CFG.FEATURES;
    data[o]     = X;
    data[o + 1] = Y;
    data[o + 2] = Y - baseline;
    data[o + 3] = start ? 0 : X - prevX;
    data[o + 4] = start ? 0 : Y - prevY;
    data[o + 5] = start ? 1 : 0;
    data[o + 6] = start ? gaps[sid[i]] : 0;
    data[o + 7] = 1;
    prevX = X; prevY = Y; prevSid = sid[i];
  }
  return { points: data, seqLen: T, preprocessMs: performance.now() - t0 };
}

export async function recognize(session, strokes, vocab, opts = {}) {
  const prep = preprocessForModel(strokes);
  if (!prep || prep.seqLen < 2)
    return { latex: '', latexRaw: '', tokens: [], ids: [], seqLen: 0, preprocessMs: 0,
             decodeMs: 0, balanced: true, rank: 0, tried: 0, renderable: null };
  const T = prep.seqLen;
  const tensor = new ort.Tensor('float32', prep.points, [1, T, CFG.FEATURES]);
  const { logits } = await session.run({ points: tensor });
  const TF = logits.dims[1];              // frames after the strided conv frontend
  const V = logits.dims[2];

  const t0 = performance.now();
  const pack = (ids, extra = {}) => {
    const tokens = ids.map(i => vocab[i] ?? '');
    return { latex: tokensToLatex(tokens), latexRaw: tokens.join(''), tokens, ids,
             rank: 0, tried: 0, renderable: null, ...extra };
  };

  let out;
  if ((opts.decode ?? 'beam') === 'greedy') {
    out = pack(greedyDecode(logits.data, TF, V, CFG.BLANK));
  } else {
    const lp = logSoftmax(logits.data, TF, V);
    const cfg = { ...DECODE_DEFAULTS, ...opts, blank: CFG.BLANK };
    const nbest = opts.parses ? (opts.nbest ?? 8) : 1;
    if (nbest > 1) {
      const cands = ctcBeamDecode(lp, TF, V, grammarFor(vocab), { ...cfg, nbest });
      const sel = selectRenderable(cands, vocab, opts.parses, { maxTry: opts.maxTry ?? nbest });
      out = pack(sel.ids, { rank: sel.rank, tried: sel.tried, renderable: sel.ok });
    } else {
      out = pack(ctcBeamDecode(lp, TF, V, grammarFor(vocab), cfg));
    }
  }
  out.decodeMs = performance.now() - t0;
  out.seqLen = T;                          // input points (frames = logits.dims[1])
  out.preprocessMs = prep.preprocessMs;
  out.balanced = isBalanced(out.tokens);
  return out;
}

// Back-compatible string API.
export async function recognizeLatex(session, strokes, vocab, opts = {}) {
  return (await recognize(session, strokes, vocab, opts)).latex;
}


