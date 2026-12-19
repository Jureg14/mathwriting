"""`scorecard` stage — the baseline-weakness cuts, offline, CPU by default.

Loads ANY checkpoint (v2 or notebook-era monolith — see
`training.checkpoint.load_for_inference`), scores it under ITS OWN stored config
(preprocessing + model shape), and produces:

  variants      {pytorch, onnx_fp32, onnx_int8} x {greedy, beam+stack}
  cut (a)       top-20 confusion pairs + structural-edit share
  cut (b)       CER by expression class (simple/sup_sub/braced/sqrt/fraction/matrix)
  cut (c)       fp32->int8 and greedy->beam deltas with verdicts
                (int8 gap > 0.5 CER pts = quantisation problem, not modelling)

Outputs `scorecard.json` + `scorecard.md` in the run's log dir and prints the
tables. Reuses the §26 npz logit cache when split/seed/subset match, so a second
run (or a re-run after tweaking --decoders) is pure decoding, no forward passes.
"""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

from ..config import Config
from ..data.cache import load_split
from ..data.dataset import InkDataset, collate
from ..data.vocab import encode, make_maps
from ..metrics import align_ops, is_balanced, seeded_subset
from ..model import CTCTransformer, ctc_input_lengths
from ..paths import RunPaths
from ..scorecard import (
    bucket_breakdown,
    class_breakdown,
    confusion_pairs,
    quant_verdicts,
    render_markdown,
    struct_edit_share,
    worst_samples,
)
from ..training.checkpoint import BEST, load_for_inference

SEED_OFF = 7                       # same salt as the §26 eval stage -> shared caches
PRIMARY_ORDER = (("onnx_int8", "beam+stack"), ("pytorch", "beam+stack"),
                 ("onnx_int8", "greedy"), ("pytorch", "greedy"))


def _ensure_split_available(cfg: Config, paths: RunPaths, split: str) -> None:
    """The scorecard needs only ONE split on disk. When it is missing (first run on
    a fresh machine, or a --mode switch to an extraction that isn't there), run
    the download/extract step right here instead of failing: it fetches the
    archive matching THIS mode (full = ~2.9 GB, one-time; smoke = the ~MB
    excerpt), extracts it and validates the layout. A leftover archive from the
    other mode is detected and re-fetched by download_and_extract itself."""
    split_dir = paths.dataset_root / split
    if split_dir.is_dir() and any(split_dir.glob("*.inkml")):
        return
    from ..data.download import ensure_dataset
    print(f"[data] no *.inkml under {split_dir} — running the download/extract step "
          f"({cfg.data_url}; one-time — later runs are fully offline)")
    ensure_dataset(cfg, paths)


def _find_onnx_tolerant(paths: RunPaths, name: str) -> Path | None:
    for c in (paths.artifacts_dir / name, paths.ckpt_dir / "model" / name,
              paths.release_dir / name):
        if c.is_file() and c.stat().st_size > 0.2e6:
            return c
    return None


def _export_onnx(model, ds, eval_cfg, out_dir: Path, n: int = 4) -> tuple[Path, Path] | None:
    """Export fp32+int8 for the loaded model (used when scoring an old checkpoint
    whose run never exported). Returns (fp32, int8) or None on any failure."""
    try:
        from ..export import FP32_NAME, INT8_NAME, export_onnx
        sample = collate([ds[i] for i in range(min(n, len(ds)))])   # (pts, lens, tg, tl)
        out_dir.mkdir(parents=True, exist_ok=True)
        export_onnx(model, sample, eval_cfg, out_dir)
        return out_dir / FP32_NAME, out_dir / INT8_NAME
    except Exception as e:                                        # noqa: BLE001
        print(f"  [onnx] on-the-fly export failed ({e}) — scoring pytorch only")
        return None


def run(cfg: Config, paths: RunPaths, args) -> int:
    import numpy as np
    import torch

    from ..decode import beam_decode_batch, build_grammar, greedy_decode_batch

    paths.ensure()
    ckpt = Path(args.ckpt) if args.ckpt else paths.ckpt_dir / BEST
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}\n"
                         "pass --ckpt /path/to/ckpt_best.pt (old notebook checkpoints work too)")
    ck = load_for_inference(ckpt)
    try:
        eval_cfg, unknown = Config.from_checkpoint_dict(ck["config"])
    except Exception as e:                                        # noqa: BLE001
        raise SystemExit(
            f"the checkpoint's config is not compatible with this package: {e}\n"
            "(e.g. a FEATURES_V2 != 8 checkpoint predates the current channel layout "
            "and cannot be scored)") from e

    for w in ck["warnings"]:
        print(f"note: {w}")
    if unknown:
        print(f"note: {len(unknown)} checkpoint config key(s) not used by this version: "
              f"{', '.join(unknown)}")
    if (eval_cfg.HZ, eval_cfg.MAX_POINTS, eval_cfg.MAX_LABEL_TOKENS) != \
            (cfg.HZ, cfg.MAX_POINTS, cfg.MAX_LABEL_TOKENS):
        print(f"note: scoring under the CHECKPOINT's preprocessing "
              f"(hz={eval_cfg.HZ} max_points={eval_cfg.MAX_POINTS} "
              f"max_label_tokens={eval_cfg.MAX_LABEL_TOKENS}), not the CLI mode's")

    # ---- model (CPU by default; ONNX paths are independent of this) -------------
    vocab, (tok2id, id2tok) = ck["vocab"], make_maps(ck["vocab"])
    model = CTCTransformer(eval_cfg, len(vocab))
    model.load_state_dict(ck["model"])
    model.eval()
    if args.device == "cuda":
        model.to("cuda")
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {params_m:.2f}M params, vocab {len(vocab)}, source {ck['source']}"
          + (f", stored valid CER {ck['cer'] * 100:.2f}%" if isinstance(ck["cer"], float) else ""))

    # ---- dataset: cache hit is fully offline; a miss parses inkml from disk ------
    split = args.split
    _ensure_split_available(cfg, paths, split)
    sd = load_split(paths.dataset_root, split, eval_cfg, paths.cache_dir,
                    limit=getattr(eval_cfg, f"{split.upper()}_LIMIT", None))
    ds = InkDataset(sd.flat, sd.labels, [encode(t, tok2id) for t in sd.labels], sd.lengths)
    if not len(ds):
        raise SystemExit(f"split '{split}' is empty — run the data stage first")
    n = min(args.n, len(ds)) if args.n else min(eval_cfg.ONNX_EVAL_N, len(ds))
    idx = seeded_subset(n, len(ds), eval_cfg.SEED, salt=SEED_OFF)
    refs = [ds.labels[i] for i in idx]
    tot = max(1, sum(len(r) for r in refs))
    print(f"{split}: {len(idx):,}/{len(ds):,} samples, {tot:,} ref tokens "
          f"(seed {eval_cfg.SEED + SEED_OFF}, salt {SEED_OFF} — same subset as the eval stage)")

    # ---- sources: pytorch always; onnx auto-exported when absent ------------------
    sources: dict[str, Path | None] = {"pytorch": None}
    want_onnx = "onnx" in args.sources or "auto" in args.sources
    if want_onnx:
        f32, i8 = _find_onnx_tolerant(paths, "mathwriting_ctc_fp32.onnx"), \
            _find_onnx_tolerant(paths, "mathwriting_ctc_int8.onnx")
        if f32 is None or i8 is None:
            print("[onnx] export missing — exporting on the fly (torch >= 2.6 needed)")
            made = _export_onnx(model, ds, eval_cfg, paths.artifacts_dir)
            if made:
                f32, i8 = made
        if f32 and i8:
            sources["onnx_fp32"], sources["onnx_int8"] = f32, i8
        else:
            print("[onnx] unavailable — variant rows are pytorch-only")

    # ---- logits (npz-cached, §26-compatible names so caches are shared) -----------
    cache_dir = paths.log_dir / "onnx_eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stride = eval_cfg.FRONTEND_STRIDE
    V = len(vocab)
    bs = eval_cfg.ONNX_EVAL_BS

    def logits_for(tag: str, path: Path | None):
        sig = int((path or ckpt).stat().st_mtime)
        f = cache_dir / f"{split}_{len(idx)}_{eval_cfg.SEED + SEED_OFF}_{tag}_{sig}.npz"
        if f.exists():
            z = np.load(f)
            if np.array_equal(z["idx"], np.array(idx)):
                print(f"[{tag}] logit cache hit ({z['flat'].nbytes / 1e6:.0f} MB)")
                return z["flat"], z["offs"], z["order"]
        order = sorted(range(len(idx)), key=lambda k: int(ds.lengths[idx[k]]))
        sess = None
        if path is not None:
            from ..export import make_session
            sess = make_session(path)
        chunks, lens, t0 = [], [], time.time()
        with torch.no_grad():
            for a in range(0, len(order), bs):
                ks = order[a:a + bs]
                pts, sl, _, _ = collate([ds[idx[k]] for k in ks])
                lg = sess.run(None, {sess.get_inputs()[0].name: pts.numpy()})[0] if sess \
                    else model(pts.to(next(model.parameters()).device)).float().cpu().numpy()
                assert lg.shape[-1] == V, f"logit dim {lg.shape[-1]} != vocab {V}"
                for j, _k in enumerate(ks):
                    T2 = int(ctc_input_lengths(sl, stride)[j])
                    chunks.append(lg[j, :T2].astype(np.float32))
                    lens.append(T2)
        flat = np.concatenate(chunks, 0)
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.savez(f, flat=flat, offs=offs, order=np.array(order), idx=np.array(idx))
        print(f"[{tag}] inference {time.time() - t0:.0f}s -> {flat.nbytes / 1e6:.0f} MB (cached)")
        return flat, offs, np.array(order)

    # ---- decoders ----------------------------------------------------------------
    winner = eval_cfg.decode_kwargs()
    grammar = build_grammar(tok2id, kind=winner.pop("grammar"))
    decoders = {"greedy": lambda lg, sl: greedy_decode_batch(lg, sl, V)}
    if "beam" in args.decoders:
        decoders["beam+stack"] = partial(beam_decode_batch, grammar=grammar, **winner)

    def run_decoder(flat, offs, order, fn):
        out, times = [None] * len(idx), []
        for j in range(len(order)):
            lg = torch.from_numpy(flat[offs[j]:offs[j + 1]][None])
            sl = torch.tensor([lg.shape[1]], dtype=torch.long)
            t0 = time.perf_counter()
            ids = fn(lg, sl)[0]
            times.append((time.perf_counter() - t0) * 1000)
            out[int(order[j])] = [id2tok[i] for i in ids]
        return out, times

    from collections import Counter
    rows, H, TIMES, cuts = [], {}, {}, []
    for tag, path in sources.items():
        flat, offs, order = logits_for(tag, path)
        for dname, fn in decoders.items():
            hyps, times = run_decoder(flat, offs, order, fn)
            H[(tag, dname)] = hyps
            TIMES[(tag, dname)] = times
            print(f"  {tag}/{dname}: decoded ({float(np.median(times)):.0f} ms median)",
                  flush=True)

    # one alignment pass per variant: CER, composition, balanced, confusion pairs
    first_hyps: dict[str, list] = {}          # decoder -> hyps of its first source
    for (tag, dname), hyps in H.items():
        c, ed = Counter(), 0
        for r, h in zip(refs, hyps):
            o, d = align_ops(r, h)
            ed += d
            for op, _, _ in o:
                c[op] += 1
        t = TIMES[(tag, dname)]
        rows.append(dict(source=tag, decoder=dname, cer=ed / tot,
                         exact=sum(r == h for r, h in zip(refs, hyps)) / len(refs),
                         sub=c["sub"] / tot, dele=c["del"] / tot, ins=c["ins"] / tot,
                         balanced=sum(is_balanced(h) for h in hyps) / len(hyps),
                         ms_med=round(float(np.median(t)), 1),
                         ms_p95=round(float(np.percentile(t, 95)), 1)))
        print(f"  {tag}/{dname}: CER {rows[-1]['cer'] * 100:.2f}%  balanced "
              f"{rows[-1]['balanced'] * 100:.1f}%", flush=True)
        # identical hypothesis lists produce identical tables — keep the first only
        if first_hyps.setdefault(dname, hyps) is not hyps and first_hyps[dname] == hyps:
            continue
        cp, ted = confusion_pairs(refs, hyps, top=args.top_pairs)
        cuts.append(dict(cut="confusion", source=tag, decoder=dname,
                         rows=cp, total_edits=ted, struct_share=struct_edit_share(refs, hyps)))

    # ---- cut (b): class + bucket breakdown on the primary + the greedy baseline --
    available = {(r["source"], r["decoder"]) for r in rows}
    primary = next(k for k in PRIMARY_ORDER if k in available)
    for key in (primary, ("pytorch", "greedy")):
        if key not in available:
            continue
        hyps = H[key]
        cuts.append(dict(cut="classes", source=key[0], decoder=key[1],
                         rows=class_breakdown(refs, hyps)))
        cuts.append(dict(cut="buckets", source=key[0], decoder=key[1],
                         rows=bucket_breakdown(refs, hyps)))

    # ---- cut (d): the k worst samples of the primary variant, ref vs hyp ---------
    # ds.lengths holds each sample's INPUT point count — a tiny point count next
    # to a long ref in this table is the frame-starvation signature.
    k_worst = int(getattr(args, "worst_n", 12) or 0)
    if k_worst > 0:
        cuts.append(dict(cut="worst", source=primary[0], decoder=primary[1],
                         rows=worst_samples(refs, H[primary], k=k_worst,
                                            points=[int(ds.lengths[i]) for i in idx])))

    report = dict(
        meta=dict(ckpt_path=str(ckpt), ckpt_name=ckpt.name, ckpt_source=ck["source"],
                  epoch=ck["epoch"], stored_cer=ck["cer"], warnings=ck["warnings"],
                  split=split, n=len(idx), ref_tokens=tot,
                  seed=eval_cfg.SEED + SEED_OFF, vocab_size=V, params_m=params_m,
                  device=args.device,
                  eval_config={k: eval_cfg.to_dict()[k] for k in
                               ("HZ", "MAX_POINTS", "MAX_LABEL_TOKENS", "FEATURES_V2",
                                "D_MODEL", "N_LAYERS", "N_HEADS", "D_FF",
                                "FRONTEND_STRIDE")}),
        variants=rows, verdicts=quant_verdicts(rows), cuts=cuts)

    out_json = Path(args.out) if args.out else paths.log_dir / "scorecard.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = out_json.with_suffix(".md")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print("\n--- scorecard ---")
    for r in rows:
        print(f"  {r['source']:<11} {r['decoder']:<11} CER {r['cer'] * 100:6.2f}%  "
              f"exact {r['exact'] * 100:5.1f}%  balanced {r['balanced'] * 100:5.1f}%")
    for v in report["verdicts"]:
        for f in v["flags"]:
            print(f"  [{v['kind']}] {f}")
    pc = next(c for c in cuts if c["cut"] == "confusion"
              and (c["source"], c["decoder"]) == primary)
    print(f"\ntop-10 confusion pairs ({primary[0]}/{primary[1]}), "
          f"structural edit share {pc['struct_share'] * 100:.1f}%:")
    for r in pc["rows"][:10]:
        print(f"  {r['op']:<3} {r['ref'] or 'Ø':<10} -> {r['hyp'] or 'Ø':<10} {r['count']:<6} "
              f"({r['share'] * 100:.1f}% of edits)")
    cls_rows = next((c for c in cuts if c["cut"] == "classes"
                     and (c["source"], c["decoder"]) == primary), None)
    if cls_rows:
        print("\nCER by expression class:")
        for r in cls_rows["rows"]:
            print(f"  {r['cls']:<10} n={r['n']:<5} CER {r['cer'] * 100:6.2f}%  "
                  f"exact {r['exact'] * 100:5.1f}%")
    worst = next((c for c in cuts if c["cut"] == "worst"), None)
    if worst and worst["rows"]:
        print(f"\nworst samples ({primary[0]}/{primary[1]}) — token CER, ref vs hyp:")
        for r in worst["rows"][:5]:
            pts = "?" if r["n_points"] is None else str(r["n_points"])
            print(f"  #{r['i']}  CER {r['cer'] * 100:4.0f}%  ({r['ed']}/{r['n_tokens']} tok, "
                  f"{pts} pts)")
            print(f"      ref: {r['ref']}")
            print(f"      hyp: {r['hyp']}")
    print("\nsaved:", out_json, "and", out_md)
    return 0
