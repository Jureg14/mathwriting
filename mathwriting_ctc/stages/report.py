"""`report` stage — CPU-only rebuild from disk: §19/§19b/§21 analysis, §25 metrics.json
(incl. ORT scoring + latency), §27 figures. Re-runnable after a crash without a GPU session."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Config
from ..paths import RunPaths
from ..report import analysis as A
from ..report import figures as F
from ..runtime import environment

_CONFIG_KEYS = ("HZ", "MAX_POINTS", "GAP_CLIP", "MAX_LABEL_TOKENS", "MIN_TOKEN_COUNT",
                "SYNTHETIC_LIMIT", "INCLUDE_SYMBOLS", "BATCH_SIZE", "GRAD_ACCUM", "PER_GPU_BATCH",
                "EFFECTIVE_BATCH", "N_GPU", "MULTI_GPU", "LR", "WEIGHT_DECAY", "WARMUP_STEPS",
                "GRAD_CLIP", "MAX_EPOCHS", "EVAL_SUBSET", "SEED", "AUG", "AUG_PROB",
                "AUG_ROTATE_DEG", "AUG_SHEAR", "AUG_JITTER", "AUG_DROP_MAX", "CKPT_AVG_LAST")


def _read_jsonl(p: Path):
    return [json.loads(l) for l in p.open(encoding="utf-8")]


def _split_counts(cfg, paths) -> dict:
    """Sample counts + skip stats from the cache metas (cheap; no parsing)."""
    from ..data.cache import _cache_paths
    out, skips = {}, {}
    for split, limit, key in (("train", cfg.TRAIN_LIMIT, "train_human"),
                              ("synthetic", cfg.SYNTHETIC_LIMIT, "train_synthetic"),
                              ("symbols", None, "train_symbols"),
                              ("valid", cfg.VALID_LIMIT, "valid"),
                              ("test", cfg.TEST_LIMIT, "test")):
        _, meta_p = _cache_paths(paths.cache_dir, split, cfg, limit)
        if meta_p.exists():
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            out[key] = len(m.get("labels", []))
            skips[split] = m.get("skips")
        else:
            out[key] = 0
    return out, skips


def _train_summary(paths) -> dict:
    import pandas as pd
    train = dict(epochs_completed=None, best_epoch=None, steps=None, approx_hours=None,
                 averaged_epochs=None)
    hist_p, step_p = paths.log_dir / "training_history.csv", paths.log_dir / "step_metrics.csv"
    if hist_p.exists():
        h = pd.read_csv(hist_p).drop_duplicates("epoch", keep="last").sort_values("epoch")
        if len(h):
            b = h.loc[h["valid_cer"].idxmin()]
            train.update(epochs_completed=int(len(h)), best_epoch=int(b["epoch"]) + 1,
                         best_valid_subset_cer=float(b["valid_cer"]),
                         final_train_subset_cer=float(h["train_sub_cer"].iloc[-1])
                         if "train_sub_cer" in h else None,
                         valid_subset_n=int(h["eval_n"].iloc[-1]) if "eval_n" in h else None)
    if step_p.exists():
        s = pd.read_csv(step_p).drop_duplicates("step", keep="last")
        if len(s):
            train["steps"] = int(s["step"].max())
            train["approx_hours"] = float((200 / s["it_per_s"].clip(lower=1e-6)).sum() / 3600)
    return train


def run(cfg: Config, paths: RunPaths, args) -> int:
    import numpy as np

    paths.ensure()
    log = paths.log_dir
    val_p, test_p = log / "val_predictions_final.jsonl", log / "test_predictions_final.jsonl"
    for p in (val_p, test_p, log / "eval_summary.json"):
        if not p.exists():
            raise SystemExit(f"missing {p} — run the `eval` stage first")
    val_rows, test_rows = _read_jsonl(val_p), _read_jsonl(test_p)
    v_refs = [r["ref"] for r in val_rows]; v_hyps = [r["hyp"] for r in val_rows]
    v_pts = [r["points"] for r in val_rows]
    t_refs = [r["ref"] for r in test_rows]; t_hyps = [r["hyp"] for r in test_rows]
    t_pts = [r["points"] for r in test_rows]

    # ---- §25 analysis + CIs + coverage ------------------------------------------------
    EVAL, ED = {}, {}
    for name, refs, hyps, pts, lim in (("valid", v_refs, v_hyps, v_pts, cfg.VALID_LIMIT),
                                       ("test", t_refs, t_hyps, t_pts, cfg.TEST_LIMIT)):
        print(f"[{name}] error analysis on {len(refs):,} samples ...", flush=True)
        s, ed, rl = A.analyse(refs, hyps, pts, cfg.MAX_POINTS)
        s["cer_ci95"] = A.bootstrap_ci(ed, rl, B=cfg.BOOTSTRAP_B)
        s["coverage"] = A.coverage(paths.dataset_root, name, lim, refs, int(ed.sum()))
        EVAL[name], ED[name] = s, ed
        print(f"  CER {s['cer'] * 100:.2f}%  95% CI [{s['cer_ci95'][0] * 100:.2f}, "
              f"{s['cer_ci95'][1] * 100:.2f}]  exact {s['exact'] * 100:.1f}%"
              + (f"  | kept {s['coverage']['kept']:,}/{s['coverage']['files']:,} files of the official split"
                 if s["coverage"] else ""))

    # ---- §19 / §19b --------------------------------------------------------------------
    (log / "valid_error_analysis.json").write_text(json.dumps(
        {"split": "valid", **EVAL["valid"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    files = [r.get("file") for r in val_rows]
    if all(files):
        doc = A.mine_hard_samples(v_refs, v_hyps, files)
        (log / "valid_hard_samples.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
        from collections import Counter
        print(f"mined {doc['failingSamples']} hard valid samples ({doc['totalOps']} edit ops); "
              "top families:", Counter(f for x in doc["hardSamples"] for f in x["families"]).most_common(8))
        print("next round: --set OVERSAMPLE_JSON=" + str(log / "valid_hard_samples.json"))
    else:
        print("note: predictions carry no file names (eval ran before this field existed) — "
              "hard-sample mining skipped")

    # ---- §21 paired flip analysis --------------------------------------------------------
    beam_p = log / "val_predictions_beam.jsonl"
    if beam_p.exists():
        greedy_by_i = {r["i"]: r for r in val_rows}
        fl = A.flip_analysis(greedy_by_i, _read_jsonl(beam_p))
        (log / "flip_analysis.json").write_text(json.dumps(fl, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
        print(f"beam vs greedy: fixed {fl['fixed']} | broke {fl['broke']} | "
              f"sign-test p~{fl['sign_test_p']:.3f} | balanced {fl['balanced_greedy']} -> "
              f"{fl['balanced_beam']} (see flip_analysis.json)")

    # ---- §25 ONNX scoring + latency (CPU) -------------------------------------------------
    ONNX_EVAL, LATENCY = {}, {}
    fp32, int8 = paths.artifacts_dir / "mathwriting_ctc_fp32.onnx", paths.artifacts_dir / "mathwriting_ctc_int8.onnx"
    if fp32.exists() and int8.exists():
        from ..data.cache import load_split
        from ..data.dataset import InkDataset
        from ..data.vocab import encode, load_vocab, make_maps
        from ..export import latency_table, make_session
        from ..metrics import levenshtein, seeded_subset

        vocab = load_vocab(paths.vocab)
        tok2id, _ = make_maps(vocab)
        sd = load_split(paths.dataset_root, cfg.ONNX_EVAL_SPLIT, cfg, paths.cache_dir,
                        limit=cfg.VALID_LIMIT if cfg.ONNX_EVAL_SPLIT == "valid" else cfg.TEST_LIMIT)
        ds = InkDataset(sd.flat, sd.labels, [encode(t, tok2id) for t in sd.labels], sd.lengths)
        refs_all = sd.labels
        n = len(ds)
        idx = seeded_subset(cfg.ONNX_EVAL_N, n, cfg.SEED, salt=7) if cfg.ONNX_EVAL_N and cfg.ONNX_EVAL_N < n \
            else list(range(n))
        sub_refs = [refs_all[i] for i in idx]

        def cer_of(hyps):
            return sum(levenshtein(r, h) for r, h in zip(sub_refs, hyps)) / max(1, sum(len(r) for r in sub_refs))

        # pytorch reference predictions for this subset come from the eval-stage JSONLs
        src_rows = val_rows if cfg.ONNX_EVAL_SPLIT == "valid" else test_rows
        by_i = {r["i"]: r for r in src_rows}
        pt_hyps = [by_i[i]["hyp"] for i in idx]
        row = {"samples": len(idx),
               "pytorch": {"cer": cer_of(pt_hyps),
                           "exact": float(np.mean([by_i[i]["ref"] == by_i[i]["hyp"] for i in idx]))}}

        def onnx_hyps(sess):
            name = sess.get_inputs()[0].name
            order = sorted(idx, key=lambda i: int(ds.lengths[i]))
            out = {}
            for a in range(0, len(order), cfg.ONNX_EVAL_BS):
                chunk = order[a:a + cfg.ONNX_EVAL_BS]
                items = [ds[i][0] for i in chunk]
                T = max(len(x) for x in items)
                batch = np.zeros((len(chunk), T, cfg.FEATURES_V2), dtype=np.float32)
                for j, x in enumerate(items):
                    batch[j, :len(x)] = x
                logits = sess.run(None, {name: batch})[0]
                ids = logits.argmax(-1)
                for i, x, rowids in zip(chunk, items, ids):
                    Tf = -(-len(x) // cfg.FRONTEND_STRIDE)
                    seq = rowids[:Tf]
                    seq = seq[np.concatenate([[True], seq[1:] != seq[:-1]])] if Tf else seq
                    out[i] = [vocab[int(k)] for k in seq if int(k) != 0 and int(k) < len(vocab)]
            return out

        import time as _time
        for k, p in (("fp32", fp32), ("int8", int8)):
            print(f"[{cfg.ONNX_EVAL_SPLIT}] scoring the {k} .onnx on {len(idx):,} samples ...", flush=True)
            t0 = _time.time()
            o = onnx_hyps(make_session(p))
            oh = [o[i] for i in idx]
            row[k] = {"cer": cer_of(oh),
                      "exact": float(np.mean([r == h for r, h in zip(sub_refs, oh)])),
                      "agree_with_pytorch": float(np.mean([o[i] == by_i[i]["hyp"] for i in idx])),
                      "seconds": round(_time.time() - t0, 1)}
        ONNX_EVAL[cfg.ONNX_EVAL_SPLIT] = row
        print(f"  CER  pytorch {row['pytorch']['cer'] * 100:.2f}% | onnx fp32 {row['fp32']['cer'] * 100:.2f}% | "
              f"onnx int8 {row['int8']['cer'] * 100:.2f}%   (same {len(idx):,} samples)")
        if row["fp32"]["agree_with_pytorch"] < 0.99:
            print("  WARNING: fp32 ONNX disagrees with PyTorch on >1% of samples - the export is not faithful.")
        if row["int8"]["cer"] - row["fp32"]["cer"] > 0.005:
            print(f"  WARNING: int8 is {100 * (row['int8']['cer'] - row['fp32']['cer']):.2f} CER points worse than fp32.")
        for k, p in (("fp32", fp32), ("int8", int8)):
            LATENCY[k] = latency_table(make_session(p), cfg, points=cfg.LAT_POINTS, runs=cfg.LAT_RUNS)
            print(f"latency {k}: " + " | ".join(f"T={T}: {v['median']:.0f} ms" for T, v in LATENCY[k].items()))
    else:
        print("note: no exported ONNX under artifacts/ — skipping ONNX scoring and latency (run `export`)")

    # ---- assemble REPORT -----------------------------------------------------------------
    counts, skips = _split_counts(cfg, paths)
    train = _train_summary(paths)
    ck = None
    from ..training.checkpoint import BEST
    best_p = paths.ckpt_dir / BEST
    if best_p.exists():
        import torch
        ck = torch.load(best_p, map_location="cpu", weights_only=False)
        train["best_epoch"] = int(ck["epoch"]) + 1
        train["averaged_epochs"] = [int(e) + 1 for e in ck["averaged_from"]] if ck.get("averaged_from") else None

    env = environment(paths)
    gpu = env.get("gpu") or []
    train_gpu = ((f"{cfg.N_GPU} x " if cfg.N_GPU > 1 else "") + gpu[0]
                 + (" (nn.DataParallel)" if cfg.N_GPU > 1 else "")
                 ) if gpu else "not available in this session (training hardware is not recorded)"
    import datetime
    REPORT = dict(
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        repo_id=cfg.HF_REPO_ID,
        model=dict(vocab_size=len(json.loads(paths.vocab.read_text(encoding="utf-8"))), d_model=cfg.D_MODEL,
                   heads=cfg.N_HEADS, layers=cfg.N_LAYERS, d_ff=cfg.D_FF, dropout=cfg.DROPOUT,
                   parameters=int(ck["config"].get("_parameters", 0)) if ck and isinstance(ck.get("config"), dict) else None,
                   logit_dim=len(json.loads(paths.vocab.read_text(encoding="utf-8"))),
                   weights=(f"average of the epoch-{', '.join(map(str, train['averaged_epochs']))} weights (checkpoint averaging)"
                            if train.get("averaged_epochs") else "best checkpoint (lowest valid-subset CER)")),
        data=dict(train_human=counts.get("train_human", 0), train_synthetic=counts.get("train_synthetic", 0),
                  train_symbols=counts.get("train_symbols", 0),
                  train_total=counts.get("train_human", 0) + counts.get("train_synthetic", 0) + counts.get("train_symbols", 0),
                  valid=counts.get("valid", 0), test=counts.get("test", 0),
                  skipped_in_preprocessing=skips),
        training=train,
        config={k: getattr(cfg, k) for k in _CONFIG_KEYS},
        eval=EVAL, onnx_eval=ONNX_EVAL, latency_ms_batch1=LATENCY,
        paper_cer_pct=A_PAPER(),
        environment={**env, "train_gpu": train_gpu},
    )
    # parameters: recompute from the config shape (checkpoint does not store the count)
    d, L, V = cfg.D_MODEL, cfg.N_LAYERS, REPORT["model"]["vocab_size"]
    REPORT["model"]["parameters"] = int(
        d * cfg.FEATURES_V2 * cfg.FRONTEND_KERNEL + d * d * 3 +            # frontend (approx.)
        L * (4 * d * d + 4 * d * d + 2 * d * cfg.D_FF) + d * V)            # encoder + head (approx.)

    rel = paths.release_dir
    (rel / "eval").mkdir(parents=True, exist_ok=True)
    with open(rel / "eval" / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for r, e in zip(test_rows, ED["test"]):
            f.write(json.dumps({"reference": "".join(r["ref"]), "prediction": "".join(r["hyp"]),
                                "edit_distance": int(e), "points": int(r["points"])},
                               ensure_ascii=False) + "\n")

    def _jd(o):
        import numpy as _np
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.floating):
            return float(o)
        if isinstance(o, _np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    (rel / "metrics.json").write_text(json.dumps(REPORT, indent=2, default=_jd, ensure_ascii=False),
                                      encoding="utf-8")

    figs = F.make_figures(paths.log_dir, EVAL, train, cfg.MAX_POINTS, rel / "figures")
    print("figures:", figs, "->", rel / "figures")
    print("\n==== summary ====")
    for n, e in EVAL.items():
        print(f"{n:<5} token CER {e['cer'] * 100:5.2f}%  (paper, CTC Transformer: "
              f"{A_PAPER()[n]:.2f}%)   exact {e['exact'] * 100:.1f}%   <=1 error "
              f"{e['within1'] * 100:.1f}%   balanced braces {e['brace_balanced_pred'] * 100:.1f}%")
        c = e["coverage"]
        if c and c["kept"] < c["files"]:
            print(f"      NOTE: {c['files'] - c['kept']:,} samples were dropped by the preprocessing "
                  f"filters; scoring them as total misses gives {c['cer_whole_split_conservative'] * 100:.2f}%.")
    print("saved:", rel / "metrics.json")
    return 0


def A_PAPER():
    from ..report.card import PAPER_CER
    return PAPER_CER