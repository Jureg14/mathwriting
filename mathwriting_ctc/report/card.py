"""Model card assembly — legacy §28. The Python quick-start snippet is split so its
preprocessing half can be parity-tested against data.preprocess (tests/test_card_snippet.py)."""

from __future__ import annotations

import hashlib
from pathlib import Path

#: MathWriting paper, Table 1, CTC Transformer (35M) — reference constants, not config.
PAPER_CER = {"valid": 4.41, "test": 5.56}

PREPROCESS_PY = '''def preprocess(strokes, hz=@HZ@, max_points=@MAXP@):
    """strokes: [{"x": [...], "y": [...], "t": [...]}, ...] in writing order, t in milliseconds.
    Input representation v2: channels 0:x 1:y (isotropic) 2:yb 3:dx 4:dy 5:pen 6:gap 7:valid."""
    resampled, sid, spans = [], [], []
    for i, s in enumerate(strokes):
        x, y, t = (np.asarray(s[k], dtype=np.float64) for k in ("x", "y", "t"))
        if len(x) == 0:
            continue
        t = np.maximum.accumulate(t)
        spans.append((t[0], t[-1]))
        if len(x) > 2:
            dur = t[-1] - t[0]
            m = max(2, min(len(x), int(round(dur / 1000 * hz))))
            if dur > 0 and m != len(x):
                tt = np.linspace(t[0], t[-1], m)
                x, y = np.interp(tt, t, x), np.interp(tt, t, y)
        resampled.append(np.stack([x, y], 1)); sid.append(np.full(len(x), i))
    pts = np.concatenate(resampled, 0); sid = np.concatenate(sid)
    if len(pts) > max_points:
        keep = np.unique(np.linspace(0, len(pts) - 1, max_points).round().astype(int))
        pts, sid = pts[keep], sid[keep]
    gaps = np.zeros(len(resampled))
    for k in range(1, len(resampled)):
        gaps[k] = min(@GAPCLIP@, np.log1p(max(0.0, spans[k][0] - spans[k - 1][1])))
    lo, hi = pts.min(0), pts.max(0)
    c, sc = (lo + hi) / 2, max(hi[0] - lo[0], hi[1] - lo[1])
    if sc < 1e-6: sc = 1.0
    X = (pts - c) / sc; Y = X[:, 1]
    counts = [(int((sid == s).sum()), s) for s in np.unique(sid)]
    base = np.median(X[sid == min(counts, key=lambda t: (-t[0], t[1]))[1], 1])
    dx = np.zeros(len(X)); dy = np.zeros(len(X))
    dx[1:] = np.diff(X[:, 0]); dy[1:] = np.diff(Y)
    start = np.zeros(len(X), bool); start[0] = True; start[1:] = sid[1:] != sid[:-1]
    dx[start] = 0; dy[start] = 0
    out = np.stack([X[:, 0], Y, Y - base, dx, dy, start.astype(float),
                    np.where(start, gaps[sid], 0.0), np.ones(len(X))], 1)
    return out.astype(np.float32)[None]                                          # [1, T, 8]
'''

RECOGNIZE_PY = '''vocab = json.load(open("vocab.json"))
sess = ort.InferenceSession("@INT8@", providers=["CPUExecutionProvider"])

def recognize(strokes):
    ids = sess.run(None, {"points": preprocess(strokes)})[0][0].argmax(-1)
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0 and i < len(vocab):
            out.append(vocab[i])
        prev = i
    return "".join(out)'''


def fill_snippet(cfg, int8_name: str) -> str:
    body = ("import json, numpy as np, onnxruntime as ort\n" + PREPROCESS_PY + RECOGNIZE_PY)
    return (body.replace("@INT8@", int8_name).replace("@HZ@", str(cfg.HZ))
                .replace("@MAXP@", str(cfg.MAX_POINTS)).replace("@GAPCLIP@", str(cfg.GAP_CLIP)))


# --------------------------------------------------------------------------- helpers
def pct(x, d=2):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def size_mb(p):
    return f"{Path(p).stat().st_size / 1e6:.1f} MB"


def code(tok):
    return "`" + str(tok).replace("|", "\\|").replace("`", "'") + "`"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- card
def build_card(ctx: dict) -> str:
    """ctx keys: REPORT, cfg-dict C, fp32/int8 paths + names, opset, js_parity,
    dec_eval, beam_full, figures (list of file names)."""
    R, C = ctx["REPORT"], ctx["C"]
    E, O, M, D, T = R["eval"], R["onnx_eval"], R["model"], R["data"], R["training"]
    fp32_name, int8_name = ctx["fp32_name"], ctx["int8_name"]
    fp32_dst, int8_dst = ctx["fp32_dst"], ctx["int8_dst"]
    BEAM_CFG = ctx["beam_cfg"]
    JS_PARITY, DEC_EVAL, BEAM_FULL = ctx["js_parity"], ctx["dec_eval"], ctx["beam_full"]
    FIGURES = ctx["figures"]

    yaml_header = """---
license: cc-by-nc-sa-4.0
library_name: onnx
tags:
- onnx
- onnxruntime-web
- handwriting-recognition
- handwritten-math
- latex
- ctc
- online-handwriting
metrics:
- cer
---"""

    if BEAM_FULL:
        _bt, _bv = BEAM_FULL["test"], BEAM_FULL["valid"]
        headline = (f"**Headline (MathWriting test split, token-level CER): {pct(_bt['cer'])}** with the "
                    f"beam + bracket-stack decoder used by the browser wrapper (95 % bootstrap CI "
                    f"{pct(_bt['cer_ci95'][0])} - {pct(_bt['cer_ci95'][1])}); validation {pct(_bv['cer'])}. "
                    f"{pct(_bt['exact'], 1)} of test expressions are transcribed exactly. With plain greedy "
                    f"CTC decoding the same weights score {pct(E['test']['cer'])} (test) / "
                    f"{pct(E['valid']['cer'])} (validation).")
    else:
        headline = (f"**Headline (MathWriting test split, token-level CER, greedy CTC decoding): "
                    f"{pct(E['test']['cer'])}** (95 % bootstrap CI {pct(E['test']['cer_ci95'][0])} - "
                    f"{pct(E['test']['cer_ci95'][1])}); validation {pct(E['valid']['cer'])}. "
                    f"{pct(E['test']['exact'], 1)} of test expressions are transcribed exactly and "
                    f"{pct(E['test']['within1'], 1)} are within one token of the reference. The browser "
                    "wrapper uses a beam + bracket-stack decoder - see *Decoding*.")

    intro = f"""# MathWriting CTC Transformer (ONNX)
Recognises **handwritten mathematical expressions from pen trajectories** (online ink: pen-trajectory feature channels — isotropic x/y, motion deltas, baseline offset, stroke gaps — *not* images) and outputs **LaTeX**. It follows the CTC-Transformer baseline of the [MathWriting paper](https://arxiv.org/abs/2404.10690): a Transformer encoder over the ink points with a CTC head, so decoding is a single non-autoregressive pass - well suited to `onnxruntime-web` (WebGPU / WASM) and native `onnxruntime`.
{headline}"""

    files_tbl = md_table(
        ["File", "Size", "Use"],
        [[f"`{fp32_name}`", size_mb(fp32_dst), "full precision - best for WebGPU and for accuracy"],
         [f"`{int8_name}`", size_mb(int8_dst), "int8 dynamic quantisation - best for WASM / CPU"],
         ["`vocab.json`", size_mb(ctx["vocab_dst"]),
          f"id -> LaTeX token ({M['vocab_size']} entries; id 0 = CTC blank, id 1 = `<unk>`)"],
         ["`mathwriting_ctc_web.js`", "-",
          "browser wrapper: preprocessing, onnxruntime-web session, decoding (imports the decoder module)"],
         ["`mathwriting_ctc_decode.js`", "-",
          "dependency-free decoders: greedy and CTC prefix beam search with a bracket stack"],
         ["`metrics.json`, `eval/`", "-", "all numbers on this card, per-sample test predictions, decoder evaluation"]])

    io_spec = f"""## Model details
| | |
|---|---|
| Architecture | pre-norm Transformer encoder, {M['layers']} layers, d_model {M['d_model']}, {M['heads']} heads, FFN {M['d_ff']}, GELU, sinusoidal positions, linear CTC head |
| Parameters | {M['parameters'] / 1e6:.1f} M |
| Output vocabulary | {M['vocab_size']} LaTeX tokens (tokens seen >= {C['MIN_TOKEN_COUNT']} times in training; rarer ones map to `<unk>`) |
| ONNX opset | {ctx['opset']} |
| Weights | {M['weights']} |
**Input** `points`: `float32 [batch, time, 8]` with dynamic batch and time axes — input representation v2. Per point: `(x, y, yb, dx, dy, pen, gap, valid)`: isotropic-normalised coordinates (bbox centred, divided by its larger side), baseline offset (median y of the longest stroke), within-stroke motion deltas, stroke-start flag, log inter-stroke time gap, and a valid flag (`0` on padding rows — the graph derives its attention mask from it).
**Output** `logits`: `float32 [batch, ceil(time/2), {M['logit_dim']}]` — the strided conv frontend halves the frame rate. Greedy decoding: arg-max per frame, collapse repeats, drop id 0 (blank), map ids through `vocab.json`. The browser wrapper defaults to a beam search with a bracket stack instead (see *Decoding*).
**Preprocessing must match training exactly:** (1) resample every stroke to **{C['HZ']} points/second** by linear interpolation in time (timestamps in **milliseconds**; strokes are only ever thinned, never up-sampled); (2) concatenate strokes in writing order and, above **{C['MAX_POINTS']} points**, subsample uniformly; (3) isotropically normalise (bbox centred, divided by its LARGER side — the aspect ratio survives); (4) emit the v2 channels `x y yb dx dy pen gap valid` (within-stroke deltas, baseline offset, log inter-stroke gap, valid flag)."""

    usage = f"""## Quick start
**Python (onnxruntime) - greedy decoding**
```python
{ctx['py_snippet']}