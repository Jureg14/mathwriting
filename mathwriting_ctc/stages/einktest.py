"""`einktest` stage — score ANY checkpoint against e-ink samples collected with
`tools/eink_collector/collector.py`.

This is the missing bridge between the collector and the training pipeline: the
labels saved by the collector are already in MathWriting ground-truth notation,
so each sample's prompt tokenizes straight into CTC-target tokens and can be
compared token-for-token with what the model decodes.

Loads ANY checkpoint (v2 or notebook-era monolith — see
`training.checkpoint.load_for_inference`), scores it under ITS OWN stored config
(preprocessing + model shape), and produces:

  variants      {pytorch, onnx_fp32, onnx_int8} x {greedy, beam+stack}
  cuts          confusion pairs, CER by expression class, CER by length bucket,
                CER by collector prompt group (digits / greek / expressions / ...),
                worst samples — all reused from the scorecard pure functions
  per-sample    label vs prediction for every kept sample (console + JSONL)

Unlike `eval`/`scorecard` this stage needs NO dataset and NO cache: the ink
comes from the collector's JSON files and is preprocessed per sample with the
same `data.preprocess.preprocess_ink` the training pipeline (and the JS parity
gate) uses. OOV reference tokens and labels over MAX_LABEL_TOKENS are flagged
instead of filtered — they are model-domain signals, not bad data.

Outputs `eink_test.json`, `eink_test.md`, `eink_test_predictions.jsonl` (and
`eink_test.png` with `--render N`) in the run's log dir, prints the tables.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

from ..config import Config
from ..data.inkml import ink_from_app
from ..data.preprocess import preprocess_ink
from ..data.vocab import make_maps
from ..eink import (
    discover_samples,
    group_breakdown,
    load_records,
    record_to_app_ink,
    ref_report,
    render_markdown,
)
from ..metrics import align_ops, is_balanced, levenshtein
from ..model import CTCTransformer, ctc_input_lengths
from ..paths import RunPaths
from ..scorecard import (
    bucket_breakdown,
    class_breakdown,
    confusion_pairs,
    struct_edit_share,
    worst_samples,
)
from ..training.checkpoint import BEST, load_for_inference

PRIMARY_ORDER = (("onnx_int8", "beam+stack"), ("pytorch", "beam+stack"),
                 ("onnx_int8", "greedy"), ("pytorch", "greedy"))
SOURCES_KNOWN = ("pytorch", "onnx", "onnx_fp32", "onnx_int8", "auto")
DECODERS_KNOWN = ("greedy", "beam")


def _find_onnx(paths: RunPaths, name: str) -> Path | None:
    """Same tolerant search as the scorecard: artifacts dir, ckpt_dir/model, release."""
    for c in (paths.artifacts_dir / name, paths.ckpt_dir / "model" / name,
              paths.release_dir / name):
        if c.is_file() and c.stat().st_size > 0.2e6:
            return c
    return None


def _export_sample(prepared):
    """One hand-built collated sample for the on-the-fly ONNX export (the export
    only reads pts/sl — no targets needed). None when every sample is tiny."""
    import torch

    for _rec, feats, _rr in prepared:
        if len(feats) >= 2:
            return torch.from_numpy(feats)[None], torch.tensor([len(feats)]), None, None
    return None


def _export_onnx(model, sample, eval_cfg, out_dir: Path) -> tuple[Path, Path] | None:
    """Export fp32+int8 for the loaded model (the run never exported). Returns
    (fp32, int8) or None on any failure — ONNX is optional here."""
    try:
        from ..export import FP32_NAME, INT8_NAME, export_onnx

        out_dir.mkdir(parents=True, exist_ok=True)
        export_onnx(model, sample, eval_cfg, out_dir)
        return out_dir / FP32_NAME, out_dir / INT8_NAME
    except Exception as e:                                        # noqa: BLE001
        print(f"  [onnx] on-the-fly export failed ({e}) — testing pytorch only",
              file=sys.stderr)
        return None


def _render_preview(primary_out, n: int, png_path: Path) -> None:
    """Contact sheet of the worst decoded samples: ink vs (label -> prediction).
    Opt-in via --render N; failures must never kill the run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    order = []
    for i, (_rec, rr, o) in enumerate(primary_out):
        ed = levenshtein(rr["ref"], o["hyp"])
        if ed == 0:
            continue
        order.append((ed / max(1, len(rr["ref"])), ed, i))
    order.sort(key=lambda t: (-t[0], -t[1], t[2]))
    order = order[:n]
    if not order:
        print("[preview] nothing to render — every kept sample matched its label",
              file=sys.stderr)
        return
    cols = min(4, len(order))
    nrows = -(-len(order) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.0 * cols, 3.6 * nrows),
                             constrained_layout=True, squeeze=False)
    flat = list(axes.ravel())
    for ax in flat:
        ax.axis("off")
    for (cer, _ed, i), ax in zip(order, flat):
        rec, _rr, o = primary_out[i]           # entries are (rec, ref-report, decode info)
        app = record_to_app_ink(rec)
        for st in app:
            ax.plot(st["x"], -np.asarray(st["y"]), lw=1.1, color="black")
        ax.set_title(f"{rec['label'][:24]}\n-> {''.join(o['hyp'])[:24]} ({cer * 100:.0f}%)",
                     fontsize=8)
    fig.savefig(png_path, dpi=130)


def run(cfg: Config, paths: RunPaths, args) -> int:
    import numpy as np
    import torch

    from ..decode import beam_decode_batch, build_grammar, greedy_decode_batch

    # --json contract (same as preflight): the report JSON is the ONLY thing on
    # stdout; every progress/note line moves to stderr.
    json_out = bool(getattr(args, "json", False))

    def say(*parts: str) -> None:
        print(*parts, file=sys.stderr if json_out else sys.stdout, flush=True)

    paths.ensure()
    ckpt = Path(args.ckpt) if args.ckpt else paths.ckpt_dir / BEST
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}\n"
                         "pass --ckpt /path/to/ckpt_best.pt (old notebook checkpoints work too)")
    ck = load_for_inference(ckpt)
    eval_cfg, unknown = Config.from_checkpoint_dict(ck["config"])
    for w in ck["warnings"]:
        say(f"note: {w}")
    if unknown:
        say(f"note: {len(unknown)} checkpoint config key(s) not used by this version: "
            f"{', '.join(unknown)}")
    if (eval_cfg.HZ, eval_cfg.MAX_POINTS, eval_cfg.MAX_LABEL_TOKENS) != \
            (cfg.HZ, cfg.MAX_POINTS, cfg.MAX_LABEL_TOKENS):
        say(f"note: testing under the CHECKPOINT's preprocessing "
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
    say(f"model: {params_m:.2f}M params, vocab {len(vocab)}, source {ck['source']}"
        + (f", stored valid CER {ck['cer'] * 100:.2f}%" if isinstance(ck["cer"], float) else ""))

    # ---- samples: collector JSONs -> prepared (record, features, ref) -----------
    found, base = discover_samples(args.samples)
    records, errors = load_records(found, getattr(args, "filter", "") or "",
                                   int(getattr(args, "limit", 0) or 0))
    for e in errors:
        say(f"[skip] {e}")
    if not records:
        raise SystemExit("no usable samples — collect some first with "
                         "tools/eink_collector/collector.py")
    say(f"e-ink: {len(records)} sample(s) from {base}"
        + (f", label filter {getattr(args, 'filter', '')!r}" if getattr(args, "filter", "")
           else ""))

    stride = eval_cfg.FRONTEND_STRIDE
    prepared, skipped = [], []
    for rec in records:
        app = record_to_app_ink(rec)
        feats = None
        if app is not None:
            try:
                feats = preprocess_ink(ink_from_app(app), eval_cfg.HZ, eval_cfg.MAX_POINTS,
                                       gap_clip=eval_cfg.GAP_CLIP)
            except Exception as exc:                              # noqa: BLE001
                skipped.append(f"{rec['id']}: preprocessing failed ({exc})")
                continue
        if feats is None:
            skipped.append(f"{rec['id']}: no usable ink after preprocessing")
            continue
        prepared.append((rec, feats, ref_report(rec["label"], tok2id, eval_cfg.MAX_LABEL_TOKENS)))
    for s in skipped:
        say(f"[skip] {s}")
    if not prepared:
        raise SystemExit("every sample failed preprocessing — nothing to score")

    refs = [rr["ref"] for _rec, _feats, rr in prepared]
    tot = max(1, sum(len(r) for r in refs))
    oov_tokens = sum(len(rr["oov"]) for _rec, _feats, rr in prepared)
    n_over = sum(1 for _rec, _feats, rr in prepared if rr["over"])
    if oov_tokens:
        counts = Counter(t for _rec, _feats, rr in prepared for t in rr["oov"])
        top = ", ".join(f"{t!r} x{n}" for t, n in counts.most_common(8))
        say(f"note: {oov_tokens} reference token(s) not in this checkpoint's vocab — they "
            f"can never be predicted: {top}")
    if n_over:
        say(f"note: {n_over} label(s) exceed MAX_LABEL_TOKENS="
            f"{eval_cfg.MAX_LABEL_TOKENS} — longer than any training target")
    say(f"scoring {len(prepared)} sample(s), {tot:,} ref tokens "
        f"(frames = ceil(T/{stride}))")

    # ---- sources: pytorch always; onnx found or exported on the fly --------------
    wanted = list(args.sources)
    bad = [s for s in wanted if s not in SOURCES_KNOWN]
    if bad:
        raise SystemExit(f"unknown --sources entries: {', '.join(bad)} "
                         f"(known: {', '.join(SOURCES_KNOWN)})")
    want_pt = "pytorch" in wanted or "auto" in wanted
    want_onnx = any(s in wanted for s in ("onnx", "onnx_fp32", "onnx_int8", "auto"))
    sources: dict[str, Path | None] = {}
    if want_pt:
        sources["pytorch"] = None
    if want_onnx:
        from ..export import FP32_NAME, INT8_NAME

        f32, i8 = _find_onnx(paths, FP32_NAME), _find_onnx(paths, INT8_NAME)
        if f32 is None or i8 is None:
            say("[onnx] export missing — exporting on the fly (torch >= 2.6 needed)")
            made = _export_onnx(model, _export_sample(prepared), eval_cfg, paths.artifacts_dir)
            f32 = f32 or (made[0] if made else None)
            i8 = i8 or (made[1] if made else None)
        if f32 and ("onnx" in wanted or "onnx_fp32" in wanted or "auto" in wanted):
            sources["onnx_fp32"] = f32
        if i8 and ("onnx" in wanted or "onnx_int8" in wanted or "auto" in wanted):
            sources["onnx_int8"] = i8
        if f32 is None and i8 is None:
            say("[onnx] unavailable — variant rows are pytorch-only")
    if not sources:
        raise SystemExit("no usable model sources for the given --sources")

    # ---- decoding ----------------------------------------------------------------
    bad_d = [d for d in args.decoders if d not in DECODERS_KNOWN]
    if bad_d or not args.decoders:
        raise SystemExit(f"--decoders must be a comma list from: {', '.join(DECODERS_KNOWN)}")
    winner = eval_cfg.decode_kwargs()
    grammar = build_grammar(tok2id, kind=winner.pop("grammar"))
    decoders = {"greedy": lambda lg, sl: greedy_decode_batch(lg, sl, len(vocab))}
    if "beam" in args.decoders:
        decoders["beam+stack"] = partial(beam_decode_batch, grammar=grammar, **winner)

    V = len(vocab)
    results: dict[tuple[str, str], list[tuple]] = {}
    for tag, path in sources.items():
        sess = None
        if path is not None:
            from ..export import make_session

            sess = make_session(path)
        iname = sess.get_inputs()[0].name if sess else None
        mdev = next(model.parameters()).device
        for dname, fn in decoders.items():
            out, t0 = [], time.time()
            with torch.no_grad():
                for rec, feats, rr in prepared:
                    pts = torch.from_numpy(feats)[None].to(mdev)
                    fw0 = time.perf_counter()
                    lg = sess.run(None, {iname: pts.numpy()})[0] if sess \
                        else model(pts).float().cpu().numpy()
                    assert lg.shape[-1] == V, f"logit dim {lg.shape[-1]} != vocab {V}"
                    fw_ms = (time.perf_counter() - fw0) * 1000
                    frames = int(ctc_input_lengths(torch.tensor([len(feats)]), stride)[0])
                    lg1 = torch.from_numpy(np.ascontiguousarray(lg[0, :frames]))[None]
                    d0 = time.perf_counter()
                    ids = fn(lg1, torch.tensor([frames]))[0]
                    o = dict(T=int(len(feats)), frames=frames, hyp=[id2tok[i] for i in ids],
                             fw_ms=fw_ms, dec_ms=(time.perf_counter() - d0) * 1000)
                    out.append((rec, rr, o))
            results[(tag, dname)] = out
            say(f"  {tag}/{dname}: decoded {len(out)} sample(s) ({time.time() - t0:.1f}s)")

    # ---- one alignment pass per variant ------------------------------------------
    rows = []
    for (tag, dname), out in results.items():
        hyps = [o["hyp"] for _rec, _rr, o in out]
        c, ed = Counter(), 0
        for r, h in zip(refs, hyps):
            o, d = align_ops(r, h)
            ed += d
            for op, _, _ in o:
                c[op] += 1
        dec_ms = [o["dec_ms"] for _rec, _rr, o in out]
        rows.append(dict(source=tag, decoder=dname, cer=ed / tot,
                         exact=sum(r == h for r, h in zip(refs, hyps)) / len(refs),
                         sub=c["sub"] / tot, dele=c["del"] / tot, ins=c["ins"] / tot,
                         balanced=sum(is_balanced(h) for h in hyps) / len(hyps),
                         ms_med=round(float(np.median(dec_ms)), 1),
                         ms_p95=round(float(np.percentile(dec_ms, 95)), 1)))
        say(f"  {tag}/{dname}: CER {rows[-1]['cer'] * 100:.2f}%  exact "
            f"{rows[-1]['exact'] * 100:.1f}%  balanced {rows[-1]['balanced'] * 100:.1f}%")

    available = {(r["source"], r["decoder"]) for r in rows}
    primary = next(k for k in PRIMARY_ORDER if k in available)
    hp, hd = primary
    hyps_p = [o["hyp"] for _rec, _rr, o in results[primary]]
    groups = [rec["group"] for rec, _feats, _rr in prepared]
    group_rows = group_breakdown(refs, hyps_p, groups)

    # ---- cuts (same pure functions as the scorecard) ------------------------------
    cp, ted = confusion_pairs(refs, hyps_p, top=args.top_pairs)
    cuts = [dict(cut="confusion", source=hp, decoder=hd, rows=cp, total_edits=ted,
                 struct_share=struct_edit_share(refs, hyps_p)),
            dict(cut="classes", source=hp, decoder=hd, rows=class_breakdown(refs, hyps_p)),
            dict(cut="buckets", source=hp, decoder=hd, rows=bucket_breakdown(refs, hyps_p))]
    k_worst = int(getattr(args, "worst_n", 12) or 0)
    if k_worst > 0:
        cuts.append(dict(cut="worst", source=hp, decoder=hd,
                         rows=worst_samples(refs, hyps_p, k=k_worst,
                                            points=[o["T"] for _rec, _rr, o
                                                    in results[primary]])))

    # ---- artifacts ----------------------------------------------------------------
    out_json = Path(args.out) if args.out else paths.log_dir / "eink_test.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md = out_json.with_suffix(".md")
    out_jsonl = out_json.with_name(out_json.stem + "_predictions.jsonl")

    per_sample = []
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec, rr, o in results[primary]:
            hyp = o["hyp"]
            ed = levenshtein(rr["ref"], hyp)
            line = dict(id=rec["id"], file=rec["file"], label=rec["label"],
                        group=rec["group"], ref=rr["ref"], hyp=hyp, ed=ed,
                        cer=ed / max(1, len(rr["ref"])), exact=rr["ref"] == hyp,
                        balanced=is_balanced(hyp), oov=rr["oov"], over=rr["over"],
                        n_points=rec["n_points"], n_points_model=o["T"],
                        n_frames=o["frames"], n_strokes=rec["n_strokes"],
                        pointer_type=rec["pointer_type"], duration_ms=rec["duration_ms"],
                        forward_ms=round(o["fw_ms"], 1), decode_ms=round(o["dec_ms"], 1),
                        source=hp, decoder=hd)
            per_sample.append(line)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    report = dict(
        meta=dict(ckpt_path=str(ckpt), ckpt_name=ckpt.name, ckpt_source=ck["source"],
                  epoch=ck["epoch"], stored_cer=ck["cer"], warnings=ck["warnings"],
                  samples_dir=str(base), n_samples=len(records), n_decoded=len(prepared),
                  n_skipped=len(records) - len(prepared) + len(errors),
                  ref_tokens=tot, oov_tokens=oov_tokens, over_max=n_over,
                  vocab_size=V, params_m=params_m, device=args.device,
                  decode=dict(eval_cfg.decode_kwargs()),
                  eval_config={k: eval_cfg.to_dict()[k] for k in
                               ("HZ", "MAX_POINTS", "MAX_LABEL_TOKENS", "FEATURES_V2",
                                "D_MODEL", "N_LAYERS", "N_HEADS", "D_FF",
                                "FRONTEND_STRIDE")}),
        variants=rows, cuts=cuts, groups=group_rows,
        per_sample=per_sample)   # no quant verdicts: quant A/B lives in the scorecard stage

    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("saved:", out_json, file=sys.stderr)
        return 0

    # ---- console ------------------------------------------------------------------
    show = getattr(args, "show", "auto")
    if show == "all" or (show == "auto" and len(prepared) <= 40):
        say(f"\n— per-sample ({hp}/{hd}, truth | prediction) —")
        for _rec, rr, o in results[primary]:
            mark = "ok " if rr["ref"] == o["hyp"] else ">>>"
            say(f" {mark} {''.join(rr['ref'])[:48]:<50} | {''.join(o['hyp'])}")
    say("\n--- e-ink scorecard ---")
    for r in rows:
        say(f"  {r['source']:<11} {r['decoder']:<11} CER {r['cer'] * 100:6.2f}%  "
            f"exact {r['exact'] * 100:5.1f}%  balanced {r['balanced'] * 100:5.1f}%")
    say(f"\nby prompt group ({hp}/{hd}):")
    for r in group_rows:
        say(f"  {r['group']:<14} n={r['n']:<4} CER {r['cer'] * 100:6.2f}%  "
            f"exact {r['exact'] * 100:5.1f}%")
    pc = cuts[0]
    say(f"\ntop-10 confusion pairs ({hp}/{hd}), "
        f"structural edit share {pc['struct_share'] * 100:.1f}%:")
    for r in pc["rows"][:10]:
        say(f"  {r['op']:<3} {r['ref'] or 'Ø':<10} -> {r['hyp'] or 'Ø':<10} {r['count']:<6} "
            f"({r['share'] * 100:.1f}% of edits)")
    worst = next((c for c in cuts if c["cut"] == "worst"), None)
    if worst and worst["rows"]:
        say(f"\nworst samples ({hp}/{hd}) — token CER, label vs prediction:")
        for r in worst["rows"][:5]:
            pts = "?" if r["n_points"] is None else str(r["n_points"])
            say(f"  #{r['i']}  CER {r['cer'] * 100:4.0f}%  ({r['ed']}/{r['n_tokens']} tok, "
                f"{pts} pts)")
            say(f"      ref: {r['ref']}")
            say(f"      hyp: {r['hyp']}")
    n_render = int(getattr(args, "render", 0) or 0)
    if n_render > 0:
        png = out_json.with_suffix(".png")
        try:
            _render_preview(results[primary], n_render, png)
            say("preview:", png)
        except Exception as exc:                                  # noqa: BLE001
            say(f"[preview] failed ({exc}) — continuing")
    say("\nsaved:", out_json, "and", out_md)
    say("saved:", out_jsonl)
    return 0