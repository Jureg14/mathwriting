"""`eval` stage — every model forward lives here (GPU): §18 full splits, §20 decoder A/B,
§26 pytorch/fp32/int8 x greedy/beam on one seeded subset. Writes JSONL + summary JSONs
the `report` stage consumes on CPU."""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

from ..config import Config
from ..data.cache import load_split
from ..data.dataset import InkDataset
from ..data.vocab import encode, load_vocab, make_maps
from ..evaluation import eval_pass, model_predict_tokens
from ..metrics import align_ops, is_balanced, seeded_subset, token_cer
from ..model import CTCTransformer, ctc_input_lengths
from ..paths import RunPaths
from ..training.checkpoint import BEST, load_best_weights
from ..training.logging import save_predictions

#: §20 A/B recipe (analysis, not run config); the SHIPPED decoder is cfg.decode_kwargs().
BEAM_CONFIGS = {
    "beam16":           dict(beam=16, topk=12, blank_thresh=0.999, use_stack=False),
    "stack pen0.5":     dict(beam=16, topk=12, blank_thresh=0.999, use_stack=True, stack_pen=0.5, autoclose=True),
    "stack pen1.5":     dict(beam=16, topk=12, blank_thresh=0.999, use_stack=True, stack_pen=1.5, autoclose=True),
    "stack pen3":       dict(beam=16, topk=12, blank_thresh=0.999, use_stack=True, stack_pen=3.0, autoclose=True),
    "stack pen3 norep": dict(beam=16, topk=12, blank_thresh=0.999, use_stack=True, stack_pen=3.0, autoclose=False),
}
ONNX_EVAL_SPLIT = "test"          # §26 subset split
SEED_OFF = 7                      # same salt as §25/report -> identical subset


def _load(cfg, paths):
    vocab = load_vocab(paths.vocab)
    tok2id, id2tok = make_maps(vocab)
    valid = load_split(paths.dataset_root, "valid", cfg, paths.cache_dir, limit=cfg.VALID_LIMIT)
    test = load_split(paths.dataset_root, "test", cfg, paths.cache_dir, limit=cfg.TEST_LIMIT)
    valid_ds = InkDataset(valid.flat, valid.labels, [encode(t, tok2id) for t in valid.labels], valid.lengths)
    test_ds = InkDataset(test.flat, test.labels, [encode(t, tok2id) for t in test.labels], test.lengths)
    return vocab, tok2id, id2tok, valid, test, valid_ds, test_ds


# --------------------------------------------------------------------------- §20
def _composition(refs, hyps):
    from collections import Counter
    c = Counter()
    for r, h in zip(refs, hyps):
        ops, _ = align_ops(r, h)
        for op, _, _ in ops:
            c[op] += 1
    tot = max(1, sum(len(r) for r in refs))
    return {k: c[k] / tot for k in ("sub", "del", "ins")}


def _row(name, res, secs):
    comp = _composition(res["refs"], res["hyps"])
    bal = sum(is_balanced(h) for h in res["hyps"]) / max(1, len(res["hyps"]))
    return dict(decoder=name, cer=res["cer"], exact=res["exact"],
                sub=comp["sub"], dele=comp["del"], ins=comp["ins"],
                balanced=bal, seconds=round(secs, 1))


def run_beam_ab(model, cfg, paths, valid_ds, test_ds, tok2id, id2tok):
    import pandas as pd

    from ..decode import beam_decode_batch, build_grammar

    grammar = build_grammar(tok2id, kind=cfg.DECODE_GRAMMAR)
    stride = cfg.FRONTEND_STRIDE
    bidx = seeded_subset(min(cfg.BEAM_EVAL_N, len(valid_ds)), len(valid_ds), cfg.SEED)
    rows, beam_results = [], {}
    t0 = time.time()
    g = eval_pass(model, valid_ds, bidx, id2tok, stride, batch_size=48)
    rows.append(_row("greedy", g, time.time() - t0))
    print(f"greedy done ({rows[-1]['seconds']}s)", flush=True)
    for name, kw in BEAM_CONFIGS.items():
        fn = partial(beam_decode_batch, grammar=grammar, **kw)
        t0 = time.time()
        r = eval_pass(model, valid_ds, bidx, id2tok, stride, batch_size=48, decode_fn=fn)
        rows.append(_row(name, r, time.time() - t0)); beam_results[name] = r
        print(f"{name} done ({rows[-1]['seconds']}s)", flush=True)
    print(f"\n--- decoder A/B on {len(bidx):,} valid samples ---")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    bw = min(beam_results, key=lambda k: beam_results[k]["cer"])
    best = beam_results[bw]
    print(f"\nbest by CER: {bw}  (delta {100 * (best['cer'] - g['cer']):+.3f} pts vs greedy)")
    fixed = [k for k in range(len(bidx)) if g["refs"][k] != g["hyps"][k] and g["refs"][k] == best["hyps"][k]]
    broken = [k for k in range(len(bidx)) if g["refs"][k] == g["hyps"][k] and g["refs"][k] != best["hyps"][k]]
    print(f"fixed {len(fixed)} samples, broke {len(broken)}")
    for k in fixed[:6]:
        print(f"  FIXED  {''.join(g['refs'][k])[:48]:<50} | greedy: {''.join(g['hyps'][k])[:48]} | "
              f"beam: {''.join(best['hyps'][k])[:48]}")
    for k in broken[:3]:
        print(f"  BROKE  {''.join(g['refs'][k])[:48]:<50} | beam: {''.join(best['hyps'][k])[:48]}")
    save_predictions(paths.log_dir / "val_predictions_beam.jsonl", valid_ds, bidx, best,
                     extra=lambda i: {"decoder": bw})
    (paths.log_dir / "beam_eval_summary.json").write_text(json.dumps(
        {"n": len(bidx), "configs": BEAM_CONFIGS, "rows": rows, "best": bw}, indent=2),
        encoding="utf-8")
    print("saved:", paths.log_dir / "val_predictions_beam.jsonl", "and beam_eval_summary.json")

    if cfg.FULL_SPLIT_BEAM:
        fn = partial(beam_decode_batch, grammar=grammar, **BEAM_CONFIGS[bw])
        print(f"\n--- FULL splits with '{bw}' ---")
        t0 = time.time()
        vb = eval_pass(model, valid_ds, list(range(len(valid_ds))), id2tok, stride, batch_size=48, decode_fn=fn)
        print(f"FULL valid CER {vb['cer'] * 100:.2f}%  exact {vb['exact'] * 100:.1f}%  "
              f"balanced {sum(is_balanced(h) for h in vb['hyps']) / len(vb['hyps']) * 100:.2f}%  "
              f"({time.time() - t0:.0f}s)")
        t0 = time.time()
        tb = model_predict_tokens(model, test_ds, list(range(len(test_ds))), id2tok, stride,
                                  batch_size=48, decode_fn=fn)
        print(f"FULL test  CER {token_cer(test_ds.labels, tb) * 100:.2f}%  "
              f"balanced {sum(is_balanced(h) for h in tb) / len(tb) * 100:.2f}%  ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- §26
def _find_onnx(paths, model, name: str, min_mb: float) -> Path:
    param_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    for c in (paths.artifacts_dir / name, paths.ckpt_dir / "model" / name,
              paths.release_dir / name):
        if c.is_file():
            assert c.stat().st_size > min_mb * 1e6, (
                f"{c} is only {c.stat().st_size / 1e6:.1f} MB - looks like a graph stub; "
                "the weights are in a .onnx.data side file. Re-run the export stage to merge.")
            print(f"  {name}: {c} ({c.stat().st_size / 1e6:.1f} MB)")
            return c
    raise FileNotFoundError(f"{name} not found under {paths.artifacts_dir} - run the export stage "
                            f"(theoretical fp32 size {param_mb:.1f} MB)")


def run_onnx_decoder_eval(cfg, paths, model, test_ds, tok2id, id2tok, vocab):
    import numpy as np
    import torch

    from ..decode import beam_decode_batch, build_grammar, greedy_decode_batch
    from ..export import FP32_NAME, INT8_NAME, make_session

    param_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    sources = {"pytorch": None,
               "onnx_fp32": _find_onnx(paths, model, FP32_NAME, max(0.5, param_mb * 0.8)),
               "onnx_int8": _find_onnx(paths, model, INT8_NAME, max(0.2, param_mb * 0.2))}
    idx = seeded_subset(min(cfg.ONNX_EVAL_N, len(test_ds)), len(test_ds), cfg.SEED, salt=SEED_OFF)
    refs = [test_ds.labels[i] for i in idx]
    tot = max(1, sum(len(r) for r in refs))
    print(f"{ONNX_EVAL_SPLIT}: {len(idx):,} samples, {tot:,} reference tokens (seed {cfg.SEED + SEED_OFF})")

    cache_dir = paths.log_dir / "onnx_eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stride = cfg.FRONTEND_STRIDE
    V = len(vocab)
    winner = cfg.decode_kwargs()                       # ONE source of truth (was §26's WINNER copy)
    grammar = build_grammar(tok2id, kind=winner.pop("grammar"))

    def logits_for(tag, path):
        sig = int((path or Path(paths.ckpt_dir, BEST)).stat().st_mtime)
        f = cache_dir / f"{ONNX_EVAL_SPLIT}_{len(idx)}_{cfg.SEED + SEED_OFF}_{tag}_{sig}.npz"
        if f.exists():
            z = np.load(f)
            if np.array_equal(z["idx"], np.array(idx)):
                print(f"[{tag}] logit cache hit ({z['flat'].nbytes / 1e6:.0f} MB)")
                return z["flat"], z["offs"], z["order"]
        order = sorted(range(len(idx)), key=lambda k: int(test_ds.lengths[idx[k]]))
        sess = make_session(path) if path else None
        iname = sess.get_inputs()[0].name if sess else None
        if sess is None:
            model.eval()
        mdev = next(model.parameters()).device          # device from the MODEL, never a global
        chunks, lens, t0 = [], [], time.time()
        with torch.no_grad():
            for a in range(0, len(order), cfg.ONNX_EVAL_BS):
                ks = order[a:a + cfg.ONNX_EVAL_BS]
                from ..data.dataset import collate
                pts, sl, _, _ = collate([test_ds[idx[k]] for k in ks])
                lg = sess.run(None, {iname: pts.numpy()})[0] if sess else \
                    model(pts.to(mdev)).float().cpu().numpy()
                assert lg.shape[-1] == V, f"logit dim {lg.shape[-1]} != vocab {V}"
                for j, _k in enumerate(ks):
                    T2 = int(ctc_input_lengths(sl, stride)[j])
                    chunks.append(lg[j, :T2].astype(np.float32)); lens.append(T2)
                if (a // cfg.ONNX_EVAL_BS) % 25 == 0:
                    print(f"  [{tag}] {a}/{len(idx)} ({time.time() - t0:.0f}s)", flush=True)
        flat = np.concatenate(chunks, 0)
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.savez(f, flat=flat, offs=offs, order=np.array(order), idx=np.array(idx))
        print(f"[{tag}] inference {time.time() - t0:.0f}s -> {flat.nbytes / 1e6:.0f} MB")
        return flat, offs, np.array(order)

    def run_decoder(flat, offs, order, fn):
        import torch as _t
        out, times = [None] * len(idx), []
        for j in range(len(order)):
            lg = _t.from_numpy(flat[offs[j]:offs[j + 1]][None])
            sl = _t.tensor([lg.shape[1]], dtype=_t.long)
            t0 = time.perf_counter()
            ids = fn(lg, sl)[0]
            times.append((time.perf_counter() - t0) * 1000)
            out[int(order[j])] = [id2tok[i] for i in ids]
        return out, times

    def metrics_of(hyps):
        from collections import Counter
        ops, ed = Counter(), 0
        for r, h in zip(refs, hyps):
            o, d = align_ops(r, h); ed += d
            for op, _, _ in o:
                ops[op] += 1
        return dict(cer=ed / tot, exact=sum(r == h for r, h in zip(refs, hyps)) / len(refs),
                    sub=ops["sub"] / tot, dele=ops["del"] / tot, ins=ops["ins"] / tot,
                    balanced=sum(is_balanced(h) for h in hyps) / len(hyps))

    decoders = {"greedy": lambda lg, sl: greedy_decode_batch(lg, sl, V),
                "beam+stack": partial(beam_decode_batch, grammar=grammar, **winner)}
    rows, H = [], {}
    for tag, path in sources.items():
        flat, offs, order = logits_for(tag, path)
        for dname, fn in decoders.items():
            t0 = time.time()
            hyps, times = run_decoder(flat, offs, order, fn)
            m = metrics_of(hyps)
            m.update(source=tag, decoder=dname, decode_s=round(time.time() - t0, 1),
                     ms_med=round(float(np.median(times)), 1),
                     ms_p95=round(float(np.percentile(times, 95)), 1))
            rows.append(m); H[(tag, dname)] = hyps
            print(f"  {tag} / {dname}: CER {m['cer'] * 100:.2f}%  ({m['decode_s']}s)", flush=True)
    for r in rows:
        ref = H[("pytorch", r["decoder"])]
        r["agree_torch"] = sum(a == b for a, b in zip(H[(r["source"], r["decoder"])], ref)) / len(refs)

    import pandas as pd
    cols = ["source", "decoder", "cer", "exact", "sub", "dele", "ins", "balanced",
            "agree_torch", "ms_med", "ms_p95"]
    print(f"\n--- {ONNX_EVAL_SPLIT} subset, {len(idx):,} samples, {tot:,} reference tokens ---")
    print(pd.DataFrame(rows)[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    G = {(r["source"], r["decoder"]): r for r in rows}
    print("\n--- decoder effect (greedy -> beam+stack), per source ---")
    for s in sources:
        a, b = G[(s, "greedy")], G[(s, "beam+stack")]
        print(f"  {s:10s} CER {a['cer'] * 100:5.2f}% -> {b['cer'] * 100:5.2f}% "
              f"({100 * (b['cer'] - a['cer']):+.2f} pts) | exact {a['exact'] * 100:4.1f}% -> "
              f"{b['exact'] * 100:4.1f}% | balanced {a['balanced'] * 100:5.1f}% -> {b['balanced'] * 100:5.1f}%")
    print("\n--- quantisation cost (fp32 -> int8), per decoder ---")
    for d in decoders:
        a, b = G[("onnx_fp32", d)], G[("onnx_int8", d)]
        print(f"  {d:11s} {a['cer'] * 100:5.2f}% -> {b['cer'] * 100:5.2f}% "
              f"({100 * (b['cer'] - a['cer']):+.2f} pts)")
    gg = G[("onnx_int8", "greedy")]["cer"] - G[("onnx_fp32", "greedy")]["cer"]
    gs = G[("onnx_int8", "beam+stack")]["cer"] - G[("onnx_fp32", "beam+stack")]["cer"]
    print(f"  quantisation gap: greedy {100 * gg:+.2f} pts -> beam+stack {100 * gs:+.2f} pts "
          f"({'NARROWED' if gs < gg - 1e-4 else 'unchanged/wider'})")
    hg, hs = H[("onnx_int8", "greedy")], H[("onnx_int8", "beam+stack")]
    fx = sum(1 for r, a, b in zip(refs, hg, hs) if a != r and b == r)
    bk = sum(1 for r, a, b in zip(refs, hg, hs) if a == r and b != r)
    ub = sum(1 for a, b in zip(hg, hs) if not is_balanced(a) and is_balanced(b))
    bu = sum(1 for a, b in zip(hg, hs) if is_balanced(a) and not is_balanced(b))
    print(f"\nint8 flips: fixed {fx} | broke {bk} | unbalanced->balanced {ub} | balanced->unbalanced {bu}")
    print(f"\nsanity: pytorch/greedy CER {G[('pytorch', 'greedy')]['cer'] * 100:.2f}%")
    print(f"beam+stack decode cost: median {G[('onnx_fp32', 'beam+stack')]['ms_med']:.1f} ms, "
          f"p95 {G[('onnx_fp32', 'beam+stack')]['ms_p95']:.1f} ms  <- the JS-comparable number")
    (paths.log_dir / "onnx_decoder_eval.json").write_text(json.dumps(
        dict(split=ONNX_EVAL_SPLIT, n=len(idx), ref_tokens=tot, seed=cfg.SEED + SEED_OFF,
             winner=cfg.decode_kwargs(), rows=rows), indent=2), encoding="utf-8")
    print("saved:", paths.log_dir / "onnx_decoder_eval.json")


# --------------------------------------------------------------------------- stage
def run(cfg: Config, paths: RunPaths, args) -> int:
    import torch

    paths.ensure()
    if not paths.vocab.exists():
        raise SystemExit(f"no vocab at {paths.vocab} — run the `data` stage first")
    if not (paths.ckpt_dir / BEST).exists():
        raise SystemExit(f"no {BEST} in {paths.ckpt_dir} — run the `train` stage first")

    vocab, tok2id, id2tok, valid, test, valid_ds, test_ds = _load(cfg, paths)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CTCTransformer(cfg, len(vocab))
    load_best_weights(model, paths.ckpt_dir)
    model.to(device)
    stride = cfg.FRONTEND_STRIDE

    # ---- §18 full valid (with per-sample loss) + full test (predictions only) ----
    v = eval_pass(model, valid_ds, list(range(len(valid_ds))), id2tok, stride, batch_size=48)
    print(f"valid CER: {v['cer'] * 100:.2f}%   exact match {v['exact'] * 100:.1f}%   "
          f"loss {v['loss']:.4f}   ({len(v['refs']):,} samples)")
    save_predictions(paths.log_dir / "val_predictions_final.jsonl", valid_ds,
                     list(range(len(valid_ds))), v,
                     extra=(lambda i: {"file": valid.files[i]}) if valid.files else None)
    print("saved:", paths.log_dir / "val_predictions_final.jsonl")

    t_hyps = model_predict_tokens(model, test_ds, list(range(len(test_ds))), id2tok, stride, batch_size=48)
    test_cer = token_cer(test_ds.labels, t_hyps)
    print(f"test CER: {test_cer * 100:.2f}%   ({len(test_ds):,} samples)")
    from ..metrics import levenshtein
    with open(paths.log_dir / "test_predictions_final.jsonl", "w", encoding="utf-8") as f:
        for i, (r, h, T) in enumerate(zip(test_ds.labels, t_hyps, test_ds.lengths)):
            f.write(json.dumps({"i": i, "ref": r, "hyp": h, "ed": levenshtein(r, h),
                                "points": int(T)}, ensure_ascii=False) + "\n")
    exact_t = sum(r == h for r, h in zip(test_ds.labels, t_hyps)) / max(1, len(test_ds))
    (paths.log_dir / "eval_summary.json").write_text(json.dumps({
        "valid": {"cer": v["cer"], "exact": v["exact"], "loss": v["loss"], "samples": len(v["refs"])},
        "test": {"cer": test_cer, "samples": len(test_ds), "exact": exact_t},
    }, indent=2), encoding="utf-8")
    print("saved:", paths.log_dir / "test_predictions_final.jsonl", "and eval_summary.json")
    print("\n— sample predictions on valid (truth | prediction) —")
    for i in range(min(8, len(v["refs"]))):
        mark = "ok " if v["refs"][i] == v["hyps"][i] else ">>>"
        print(f" {mark} {''.join(v['refs'][i]):<50} | {''.join(v['hyps'][i])}")

    run_beam_ab(model, cfg, paths, valid_ds, test_ds, tok2id, id2tok)
    run_onnx_decoder_eval(cfg, paths, model, test_ds, tok2id, id2tok, vocab)
    return 0