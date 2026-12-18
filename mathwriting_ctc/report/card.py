"""Model card assembly — legacy §28. The Python quick-start snippet is split so its
preprocessing half can be parity-tested against data.preprocess (tests/test_card_snippet.py)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..metrics import TOK_ORDER, pts_order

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
```

**Browser (onnxruntime-web)**
```js
import {{ loadModel, recognize, recognizeLatex }} from './mathwriting_ctc_web.js';

const session = await loadModel('./{int8_name}');          // use the fp32 file with the WebGPU provider
const vocab   = await (await fetch('./vocab.json')).json();
// strokes in writing order; t = timestamp in MILLISECONDS
const strokes = [{{ points: [{{ x: 10, y: 20, t: 0 }}, {{ x: 12, y: 24, t: 16 }}] }}];
const latex  = await recognizeLatex(session, strokes, vocab);   // beam + bracket stack by default
const result = await recognize(session, strokes, vocab, {{ decode: 'greedy' }});   // {{ latex, tokens, balanced, decodeMs, ... }}
```"""

    # ---- evaluation -----------------------------------------------------------------------------------------
    res_rows = [[s, f"{E[s]['samples']:,}", f"{E[s]['ref_tokens']:,}", pct(E[s]["cer"]),
                 f"{pct(E[s]['cer_ci95'][0])} - {pct(E[s]['cer_ci95'][1])}", pct(E[s]["exact"], 1),
                 pct(E[s]["within1"], 1), f"{R['paper_cer_pct'][s]:.2f}%"] for s in ("valid", "test")]
    res_tbl = md_table(["Split", "Expressions", "Reference tokens", "Token CER", "95% CI", "Exact match",
                        "<= 1 token error", "Paper (CTC Transformer, 35M)"], res_rows)

    def coverage_line(split):
        c = E[split]["coverage"]
        if c is None:
            return f"- **{split}**: coverage not computed (dataset folder was not available)."
        if c["kept"] == c["files"]:
            return f"- **{split}**: all {c['files']:,} official samples were evaluated (none dropped by the preprocessing filters)."
        return (f"- **{split}**: {c['kept']:,} of {c['files']:,} official samples evaluated ({pct(c['kept_pct'], 1)}); the rest were "
                f"removed by the preprocessing filters (label > {C['MAX_LABEL_TOKENS']} tokens, unusable ink, or fewer points than tokens). "
                f"Scoring the removed samples as complete misses gives a conservative whole-split CER of **{pct(c['cer_whole_split_conservative'])}**.")

    err_tbl = md_table(
        ["Split", "Substitutions", "Deletions", "Insertions", "Braces balanced in prediction", "`<unk>` emitted"],
        [[s, pct(E[s]["sub_rate"]), pct(E[s]["del_rate"]), pct(E[s]["ins_rate"]),
          pct(E[s]["brace_balanced_pred"], 1), f"{E[s]['unk_in_predictions']:,}"] for s in ("valid", "test")])

    _g = {x["category"]: x for x in E["test"]["groups"]}
    _order = (["all"] + TOK_ORDER + pts_order(C["MAX_POINTS"])
              + [c for c in _g if c.startswith(("contains", "matrix"))])
    grp_tbl = md_table(["Test subset", "Expressions", "Token CER", "Exact match"],
                       [[c, f"{_g[c]['samples']:,}", pct(_g[c]["cer"]), pct(_g[c]["exact"], 1)]
                        for c in _order if c in _g])

    sub_tbl = md_table(["Reference token", "Predicted as", "Count (test)"],
                       [[code(x["ref"]), code(x["hyp"]), x["count"]] for x in E["test"]["top_substitutions"][:10]])
    worst_tbl = md_table(["Token", "Error rate (test)", "Occurrences"],
                         [[code(x["token"]), pct(x["error_rate"], 1), f"{x['support']:,}"]
                          for x in E["test"]["worst_tokens"][:10]])

    onnx_section = ""
    if O:
        sp = next(iter(O))
        r = O[sp]
        _LAT = R["latency_ms_batch1"]
        tkeys = sorted(int(k) for k in _LAT["fp32"])     # keys are str after the metrics.json round-trip
        t_ref = max([k for k in tkeys if k <= 300] or tkeys[:1])
        lat = lambda k: _LAT[k][str(t_ref)]
        onnx_tbl = md_table(
            ["Artifact", "Size", f"Token CER ({sp}, {r['samples']:,} samples)", "Exact match",
             "Same output as PyTorch", f"Latency, T={t_ref}, batch 1, CPU"],
            [["PyTorch (reference)", "-", pct(r["pytorch"]["cer"]), pct(r["pytorch"]["exact"], 1), "-", "-"],
             [f"`{fp32_name}`", size_mb(fp32_dst), pct(r["fp32"]["cer"]), pct(r["fp32"]["exact"], 1),
              pct(r["fp32"]["agree_with_pytorch"], 1), f"{lat('fp32')['median']:.0f} ms"],
             [f"`{int8_name}`", size_mb(int8_dst), pct(r["int8"]["cer"]), pct(r["int8"]["exact"], 1),
              pct(r["int8"]["agree_with_pytorch"], 1), f"{lat('int8')['median']:.0f} ms"]])
        lat_tbl = md_table(
            ["Ink length (points)", "fp32 median / p95", "int8 median / p95"],
            [[T_, f"{R['latency_ms_batch1']['fp32'][T_]['median']:.0f} / {R['latency_ms_batch1']['fp32'][T_]['p95']:.0f} ms",
              f"{R['latency_ms_batch1']['int8'][T_]['median']:.0f} / {R['latency_ms_batch1']['int8'][T_]['p95']:.0f} ms"]
             for T_ in R["latency_ms_batch1"]["fp32"]])
        onnx_section = f"""### The shipped ONNX files, scored directly

The numbers above are for the PyTorch model. The files you download were scored separately with `onnxruntime` (CPU) on the **same** {r['samples']:,} randomly chosen {sp} samples (seeded), so the rows are directly comparable:

{onnx_tbl}

Native CPU latency for one ink ({R['environment']['cpu']}, {R['environment']['cpu_count']} logical CPUs, onnxruntime {R['environment']['onnxruntime']}). **Browser latency (WebGPU / WASM) was not measured** and will differ.

{lat_tbl}"""

    evaluation = f"""## Evaluation

**Metric.** Token-level character error rate: Levenshtein distance between the predicted and reference LaTeX *token* sequences (the MathWriting benchmark's tokenisation of the `normalizedLabel`), summed over the split and divided by the number of reference tokens. The tables in this section use **greedy CTC decoding** (no language model); the beam + bracket-stack decoder used by the browser wrapper is evaluated in *Decoding*.

{res_tbl}

{coverage_line('valid')}
{coverage_line('test')}

The paper's figures are quoted for orientation only. This is an independent re-implementation trained with a different data mix and compute budget (see *Training*), so it is not a reproduction claim. Checkpoint selection used only a seeded subset of the validation split; the test split was used for the final numbers only.

{onnx_section}

### Where the errors come from

{err_tbl}

Substitutions are symbol confusions; deletions and insertions point to structure / alignment problems. "Braces balanced" is the share of predictions whose `{{` `}}` nest correctly - greedy CTC decoding cannot guarantee valid LaTeX.

Most frequent confusions (test):

{sub_tbl}

Tokens with the highest error rate (test, >= 50 occurrences):

{worst_tbl}

### Accuracy by expression type and length (test)

{grp_tbl}

""" + "\n".join(f"![{n}](figures/{n})" for n in FIGURES)

    # ---- training / limitations / license -----------------------------------------------------------------------
    _t = T
    train_lines = [
        f"- **Data:** MathWriting 2024 - {D['train_human']:,} human-written inks + {D['train_synthetic']:,} synthetic inks"
        + (f" + {D['train_symbols']:,} isolated symbols" if D["train_symbols"] else "")
        + f" = {D['train_total']:,} training samples (after filtering).",
        f"- **Optimiser:** AdamW (betas 0.9 / 0.98), peak LR {C['LR']}, weight decay {C['WEIGHT_DECAY']}, "
        f"{C['WARMUP_STEPS']} warm-up steps then cosine decay, "
        f"effective batch size {C['BATCH_SIZE'] * C['GRAD_ACCUM']} ({C.get('N_GPU', 1)} GPU(s) x "
        f"{-(-C['BATCH_SIZE'] // C.get('N_GPU', 1))} samples x {C['GRAD_ACCUM']} accumulation step(s)), "
        f"gradient clipping {C['GRAD_CLIP']}, fp16 mixed precision, CTC loss.",
        "- **Epochs:** " + (f"{_t['epochs_completed']} completed (configured: {C['MAX_EPOCHS']}); "
                            f"best single epoch {_t['best_epoch']}"
                            + (f"; released weights = average of epochs {', '.join(map(str, _t['averaged_epochs']))}"
                               if _t.get("averaged_epochs") else "")
                            if _t.get("epochs_completed") else "not recorded") + ".",
        ("- **Steps / compute:** " + f"{_t['steps']:,} optimiser steps" +
         (f" (about {_t['approx_hours']:.1f} h of pure training time)" if _t.get("approx_hours") else "") + ".")
        if _t.get("steps") else "",
        f"- **Hardware:** {R['environment']['train_gpu']}.",
        f"- **Preprocessing:** {C['HZ']} Hz time-resampling, <= {C['MAX_POINTS']} points, "
        f"labels <= {C['MAX_LABEL_TOKENS']} tokens, "
        + ((f"online augmentation (p={C['AUG_PROB']} each: point dropout up to {C['AUG_DROP_MAX']:.0%}, "
            f"rotation +-{C['AUG_ROTATE_DEG']} deg, shear +-{C['AUG_SHEAR']}, jitter {C['AUG_JITTER']}).")
           if C.get("AUG") else "no data augmentation."),
        f"- **Seed:** {C['SEED']}. Full configuration and environment versions are in `metrics.json`.",
    ]
    training = "## Training\n\n" + "\n".join(x for x in train_lines if x)

    _hard = ", ".join(code(x["token"]) for x in E["test"]["worst_tokens"][:5])
    limitations = f"""## Limitations

- **Input is ink, not images.** You need pen trajectories (stroke order, ideally timestamps in ms). Timestamps matter: the {C['HZ']} Hz resampling is driven by them.
- **In-distribution evaluation only.** All numbers are on MathWriting's own valid/test splits. Other devices, writing styles, languages, or non-math content were not evaluated.
- **No language model.** Greedy output has {pct(1 - E['test']['brace_balanced_pred'], 1)} of test predictions with unbalanced braces. The beam + bracket-stack decoder in the browser wrapper makes braces balanced by construction, but balanced is not the same as valid LaTeX (e.g. `\\frac{{1}}` without a denominator or a bare `\\sqrt` can still occur). Validate before rendering.
- **Closed vocabulary.** Rare symbols map to `<unk>`. Hardest tokens on the test split: {_hard or 'n/a'}.
- **Length cap.** Inks longer than {C['MAX_POINTS']} points are uniformly subsampled; labels above {C['MAX_LABEL_TOKENS']} tokens were excluded from training.
- **int8 file:** quantisation can change predictions - see the ONNX table above for the measured effect.
- **Latency figures are native-CPU, batch 1**, not browser measurements."""

    license_sec = """## License and attribution

- The model is trained on **MathWriting** (Gervais et al., Google), licensed **CC BY-NC-SA 4.0** (attribution, **non-commercial**, share-alike). The weights are released under the same terms, **CC BY-NC-SA 4.0**. Commercial use would need separate permission from the dataset's rights holders. This is not legal advice.
- Parser / tokeniser / metric code is adapted from Google's official `mathwriting_code_examples` notebook (Apache-2.0).
- This is an independent implementation and is not affiliated with or endorsed by Google."""

    citation = """## Citation

```bibtex
@misc{gervais2024mathwriting,
  title         = {MathWriting: A Dataset For Handwritten Mathematical Expression Recognition},
  author        = {Gervais, Philippe and Fadeeva, Anastasiia and Maksai, Andrii},
  year          = {2024},
  eprint        = {2404.10690},
  archivePrefix = {arXiv}
}
```"""

    # ---- decoding section ----------------------------------------------------------------------------------------
    _dl = ["## Decoding", ""]
    _dl.append("The network outputs per-frame CTC logits. `mathwriting_ctc_decode.js` (no dependencies, "
               "the same code runs in Node and in browsers) implements two decoders:")
    _dl.append("")
    _dl.append("- **greedy** - arg-max per frame, collapse repeats, drop the blank.")
    _dl.append(f"- **beam + bracket stack** (default in `mathwriting_ctc_web.js`) - CTC prefix beam search "
               f"with {BEAM_CFG['beam']} beams and the top-{BEAM_CFG['topk']} tokens per frame "
               f"(frames with p(blank) > {BEAM_CFG['blank_thresh']} take a fast path). "
               "A stack tracks `{ ... }` and `\\begin{X} ... \\end{X}` nesting: a closer is only allowed "
               "when it matches the top of the stack, "
               f"and at the end of the sequence every unclosed group costs {BEAM_CFG['stack_pen']} nats; "
               "`autoclose` then appends any missing closers, so **the output has balanced braces by "
               "construction**. Balanced is not the same as valid LaTeX.")
    _dl.append("")
    _dl.append("Settings: `" + ", ".join(f"{k}={v}" for k, v in BEAM_CFG.items()) + "`.")
    if JS_PARITY["checked"]:
        _dl.append(f"Parity: the JS decoder was checked against the Python reference decoder on saved "
                   f"fixtures at release time ({'passed' if JS_PARITY['passed'] else 'FAILED'}).")
    else:
        _dl.append("Parity between the JS and Python decoders was **not** verified when this card was generated.")
    if BEAM_FULL:
        _rows = []
        for _s in ("valid", "test"):
            _rows.append([_s, "greedy", f"{E[_s]['samples']:,}", pct(E[_s]["cer"]),
                          f"{pct(E[_s]['cer_ci95'][0])} - {pct(E[_s]['cer_ci95'][1])}",
                          pct(E[_s]["exact"], 1), pct(E[_s]["brace_balanced_pred"], 1)])
            _rows.append([_s, "beam + stack", f"{BEAM_FULL[_s]['samples']:,}", pct(BEAM_FULL[_s]["cer"]),
                          f"{pct(BEAM_FULL[_s]['cer_ci95'][0])} - {pct(BEAM_FULL[_s]['cer_ci95'][1])}",
                          pct(BEAM_FULL[_s]["exact"], 1), pct(BEAM_FULL[_s]["balanced"], 1)])
        _dl += ["", "### Full validation / test splits (PyTorch weights)", "",
                md_table(["Split", "Decoder", "Expressions", "Token CER", "95% CI", "Exact match",
                          "Braces balanced"], _rows)]
    if DEC_EVAL:
        _names = {"pytorch": "PyTorch", "onnx_fp32": f"`{fp32_name}`", "onnx_int8": f"`{int8_name}`"}
        _rows = [[_names.get(r["source"], r["source"]), r["decoder"], pct(r["cer"]), pct(r["exact"], 1),
                  pct(r["balanced"], 1), pct(r.get("agree_torch"), 1), f"{r['ms_med']:.0f} / {r['ms_p95']:.0f}"]
                 for r in DEC_EVAL["rows"]]
        _dl += ["", f"### The shipped ONNX files with each decoder ({DEC_EVAL['split']}, {DEC_EVAL['n']:,} random samples)",
                "", md_table(["Weights", "Decoder", "Token CER", "Exact match", "Braces balanced",
                              "Same output as PyTorch", "Decode ms/ink (median / p95)"], _rows), "",
                "Decode time is measured with the Python reference decoder on CPU; the JS decoder is a "
                "line-for-line port and browser decode time was not measured."]
        _G = {(r["source"], r["decoder"]): r for r in DEC_EVAL["rows"]}
        _cost = []
        for _d in ("greedy", "beam+stack"):
            if ("onnx_fp32", _d) in _G and ("onnx_int8", _d) in _G:
                _cost.append(f"{_d}: {100 * (_G[('onnx_int8', _d)]['cer'] - _G[('onnx_fp32', _d)]['cer']):+.2f} CER points")
        if _cost:
            _dl += ["", "Cost of int8 quantisation versus fp32 on this subset - " + "; ".join(_cost) + "."]
    decoding_sec = "\n".join(_dl)

    return "\n\n".join([yaml_header, intro, "## Files\n\n" + files_tbl, io_spec, usage, evaluation,
                        decoding_sec, training, limitations, license_sec, citation]) + "\n"