"""`release` stage — §28: assemble hf_release/, run the gates, write the model card.
Refuses to publish when the JS parity gate fails or copies don't hash-verify."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..config import Config
from ..export import FP32_NAME, INT8_NAME, make_session, merge_external_data
from ..parity import run_harness
from ..paths import RunPaths
from ..report.card import build_card, fill_snippet, sha256_file

JS_FILES = ("mathwriting_ctc_web.js", "mathwriting_ctc_decode.js")


def run(cfg: Config, paths: RunPaths, args) -> int:
    import numpy as np

    rel = paths.release_dir
    metrics_p = rel / "metrics.json"
    if not metrics_p.exists():
        raise SystemExit(f"missing {metrics_p} — run the `report` stage first")
    REPORT = json.loads(metrics_p.read_text(encoding="utf-8"))

    # ---- 1) artifacts -> release folder (self-contained, hash-verified) -------------------
    fp32_src, int8_src = paths.artifacts_dir / FP32_NAME, paths.artifacts_dir / INT8_NAME
    vocab_src = paths.vocab
    for p in (fp32_src, int8_src, vocab_src, *(paths.artifacts_dir / f for f in JS_FILES)):
        if not p.exists():
            raise SystemExit(f"missing {p} — run the `data` / `export` stages first")
    fp32_dst, int8_dst = rel / FP32_NAME, rel / INT8_NAME
    sides = [q for q in fp32_src.parent.glob(FP32_NAME + "*") if q.suffix == ".data"]
    if sides:
        print(f"fp32 export keeps its weights in {[q.name for q in sides]} -> merging into one self-contained file")
        merge_external_data(fp32_src)          # merges in place inside artifacts/
    shutil.copy2(fp32_src, fp32_dst)
    shutil.copy2(int8_src, int8_dst)
    shutil.copy2(vocab_src, rel / "vocab.json")
    for f in JS_FILES:
        src = paths.artifacts_dir / f
        shutil.copy2(src, rel / f)
        assert sha256_file(src) == sha256_file(rel / f), f"{f}: the release copy differs from the tested file"

    # ---- wrapper sanity (the app-side contract) ---------------------------------------------
    import re
    web = (rel / "mathwriting_ctc_web.js").read_text(encoding="utf-8")
    if web.count("resampleStroke(") < 2:
        print("WARNING: mathwriting_ctc_web.js defines resampleStroke() but never calls it — the browser "
              f"would skip the {cfg.HZ} Hz time-resampling used in training.")
    if not re.search(r"^\s*import\s+.*onnxruntime-web", web, re.M):
        print("WARNING: mathwriting_ctc_web.js uses `ort` but never imports it.")
    if not re.search(r"from\s+['\"]\./mathwriting_ctc_decode\.js['\"]", web):
        print("WARNING: mathwriting_ctc_web.js does not import ./mathwriting_ctc_decode.js.")

    # ---- parity gate on the shipped decoder ---------------------------------------------------
    harness = paths.parity_dir / "parity_check.mjs"
    js_parity = {"checked": False, "passed": None}
    if harness.exists():
        r = run_harness(harness)
        if r is None:
            print("WARNING: JS decoder parity NOT verified (node not found).")
        else:
            js_parity = {"checked": True, "passed": r.returncode == 0}
            print("JS <-> Python decoder parity:", "PASS" if r.returncode == 0 else "FAIL")
            if r.returncode != 0:
                print((r.stdout + r.stderr)[-1500:])
                raise AssertionError("mathwriting_ctc_decode.js does NOT match the Python decoder — do not publish. "
                                     "Re-run the `parity` stage after fixing.")
    else:
        print("WARNING: JS decoder parity NOT verified (parity/parity_check.mjs missing - run the `parity` stage).")

    # ---- shipped files load and reproduce the export -------------------------------------------
    probe = np.random.default_rng(1).standard_normal((1, 120, cfg.FEATURES_V2)).astype(np.float32)
    probe[:, :, 7] = 1.0
    probe[:, ::20, 5] = 1.0
    ref_out = make_session(fp32_src).run(None, {"points": probe})[0]
    chk = make_session(fp32_dst).run(None, {"points": probe})[0]
    assert float(np.abs(ref_out - chk).max()) < 1e-4, "shipped fp32 file does not reproduce the exported model"
    make_session(int8_dst).run(None, {"points": probe})
    print("release files load and run: OK")

    # ---- decoder results for the card ------------------------------------------------------------
    beam_cfg = cfg.decode_kwargs()                       # what the JS wrapper ships (single source)
    dec_eval = None
    dj = paths.log_dir / "onnx_decoder_eval.json"
    if dj.exists():
        dec_eval = json.loads(dj.read_text(encoding="utf-8"))
        w = dec_eval.get("winner") or {}
        if any(w.get(k) != v for k, v in beam_cfg.items()):
            print(f"WARNING: the eval stage scored different decoder settings than the shipped ones: {w} vs {beam_cfg}")
    else:
        print("note: run the `eval` stage to add the per-artifact (pytorch / fp32 / int8) x (greedy / beam+stack) table.")

    beam_full = None
    bf_path = paths.log_dir / "beam_full_splits.json"
    if bf_path.exists():
        beam_full = json.loads(bf_path.read_text(encoding="utf-8"))
        if beam_full.get("config") != beam_cfg:
            print("WARNING: beam_full_splits.json was made with a different decoder config - ignoring it.")
            beam_full = None
    if beam_full is None and cfg.FULL_SPLIT_BEAM:
        beam_full = _compute_beam_full(cfg, paths, beam_cfg)     # optional GPU path
        if beam_full is not None:
            bf_path.write_text(json.dumps(beam_full, indent=2), encoding="utf-8")

    # ---- card + final metrics -------------------------------------------------------------------
    import onnx
    opset = next((o.version for o in onnx.load(str(int8_dst), load_external_data=False).opset_import
                  if o.domain in ("", "ai.onnx")), None)
    REPORT["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p))
                       for p in (fp32_dst, int8_dst)}
    REPORT["decoder"] = dict(shipped_config=beam_cfg, full_splits=beam_full,
                             onnx_eval=dec_eval, js_parity=js_parity)
    for name in ("onnx_decoder_eval.json", "beam_full_splits.json"):
        p = paths.log_dir / name
        if p.exists():
            shutil.copy2(p, rel / "eval" / name)

    figures = [p.name for p in sorted((rel / "figures").glob("*.png"))] if (rel / "figures").exists() else []
    card = build_card(dict(REPORT=REPORT, C=REPORT["config"], fp32_name=FP32_NAME, int8_name=INT8_NAME,
                           fp32_dst=fp32_dst, int8_dst=int8_dst, vocab_dst=rel / "vocab.json",
                           opset=opset, js_parity=js_parity, dec_eval=dec_eval, beam_full=beam_full,
                           beam_cfg=beam_cfg, figures=figures,
                           py_snippet=fill_snippet(cfg, INT8_NAME)))
    (rel / "README.md").write_text(card, encoding="utf-8")

    def _jd(o):
        import numpy as _np
        if isinstance(o, _np.integer): return int(o)
        if isinstance(o, _np.floating): return float(o)
        if isinstance(o, _np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        raise TypeError(type(o))

    metrics_p.write_text(json.dumps(REPORT, indent=2, default=_jd, ensure_ascii=False),
                         encoding="utf-8")

    print("\nrelease folder:", rel)
    print("JS decoder parity:", "PASS" if js_parity["passed"] else
          ("not verified" if not js_parity["checked"] else "FAIL"),
          "| beam results on the card:", ("full splits" if beam_full else "-"), "+",
          ("per-artifact table" if dec_eval else "-"))
    for p in sorted(rel.rglob("*")):
        if p.is_file():
            print(f"  {str(p.relative_to(rel)):<42s} {p.stat().st_size / 1e6:8.2f} MB")
    print(f"""
Review README.md (especially 'Limitations' and 'License'), then publish:
    from huggingface_hub import login, HfApi
    login()
    api = HfApi()
    api.create_repo("{cfg.HF_REPO_ID}", repo_type="model", exist_ok=True)
    api.upload_folder(folder_path="{rel}", repo_id="{cfg.HF_REPO_ID}", repo_type="model")
""")
    return 0


def _compute_beam_full(cfg, paths, beam_cfg):
    """Optional full-split beam scoring (needs torch + the datasets; cached afterwards)."""
    import time
    from functools import partial

    import numpy as np
    import torch

    from ..data.cache import load_split
    from ..data.dataset import InkDataset
    from ..data.vocab import encode, load_vocab, make_maps
    from ..decode import beam_decode_batch, build_grammar
    from ..evaluation import model_predict_tokens
    from ..metrics import levenshtein
    from ..model import CTCTransformer
    from ..report.analysis import bootstrap_ci
    from ..training.checkpoint import BEST, load_best_weights

    if not (paths.ckpt_dir / BEST).exists():
        print("note: FULL_SPLIT_BEAM=True but no ckpt_best.pt — skipping full-split beam numbers.")
        return None
    vocab = load_vocab(paths.vocab)
    tok2id, _ = make_maps(vocab)
    grammar = build_grammar(tok2id, kind=beam_cfg["grammar"])
    kw = {k: v for k, v in beam_cfg.items() if k != "grammar"}
    fn = partial(beam_decode_batch, grammar=grammar, **kw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CTCTransformer(cfg, len(vocab))
    load_best_weights(model, paths.ckpt_dir)
    model.to(device)
    out = dict(config=dict(beam_cfg))
    from ..metrics import is_balanced
    for name, lim in (("valid", cfg.VALID_LIMIT), ("test", cfg.TEST_LIMIT)):
        sd = load_split(paths.dataset_root, name, cfg, paths.cache_dir, limit=lim)
        ds = InkDataset(sd.flat, sd.labels, [encode(t, tok2id) for t in sd.labels], sd.lengths)
        print(f"[{name}] beam + stack over {len(ds):,} inks ...", flush=True)
        t0 = time.time()
        hy = model_predict_tokens(model, ds, list(range(len(ds))), {i: t for t, i in tok2id.items()},
                                  cfg.FRONTEND_STRIDE, batch_size=48, decode_fn=fn)
        ed = np.array([levenshtein(r, h) for r, h in zip(sd.labels, hy)])
        rl = np.array([len(r) for r in sd.labels])
        out[name] = dict(samples=len(sd.labels), cer=float(ed.sum() / rl.sum()),
                         cer_ci95=list(bootstrap_ci(ed, rl)), exact=float((ed == 0).mean()),
                         within1=float((ed <= 1).mean()),
                         balanced=float(np.mean([is_balanced(h) for h in hy])),
                         seconds=round(time.time() - t0))
        print(f"   CER {out[name]['cer'] * 100:.2f}%  exact {out[name]['exact'] * 100:.1f}%  "
              f"({out[name]['seconds']}s)")
    return out