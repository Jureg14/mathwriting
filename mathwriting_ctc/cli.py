"""Stage CLI. Each stage is a separate process reading/writing disk artifacts, so a
dead session resumes by re-running one command (and `train` resumes from ckpt_last).

    python -m mathwriting_ctc preflight --mode full
    python -m mathwriting_ctc train --mode full --set MAX_EPOCHS=6
    python -m mathwriting_ctc smoke

--mode / --set keep their legacy spellings. $MODE / $OVERRIDES are gone (clean break).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .config import Config, ConfigError
from .paths import adopt_kaggle_input, resolve
from .runtime import environment, gpu_count, preflight

# stage -> phase that ports it. None = available now.
STAGES: dict[str, int | None] = {
    "preflight": None,
    "config": None,
    "data": None,
    "train": None,
    "eval": None,
    "export": None,
    "parity": None,
    "report": None,
    "release": None,
    "smoke": None,
    "scorecard": None,
    "history": None,
    "ckpts": None,
    "einktest": None,
}
ORDER = ["data", "train", "eval", "export", "parity", "report", "release"]


class NotPorted(RuntimeError):
    def __init__(self, stage: str, phase: int):
        super().__init__(
            f"stage '{stage}' is not ported yet — it lands in phase {phase}. "
            f"Available today: {', '.join(s for s, p in STAGES.items() if p is None)}."
        )


def _overrides(args) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if args.config:
        doc = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ConfigError("--config must be a JSON object of config keys")
        out += list(doc.items())
    for item in args.set or []:
        if "=" not in item:
            raise ConfigError(f"--set {item!r} is not KEY=VALUE")
        k, v = item.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mode", "-m", choices=("smoke", "full"), default="full")
    common.add_argument("--set", "-s", action="append", metavar="KEY=VALUE",
                        help="override a config field (repeatable)")
    common.add_argument("--config", metavar="FILE", help="JSON object of overrides")
    common.add_argument("--run-dir", type=Path, help="local runs root (default ./runs/<mode>)")
    common.add_argument("--data-dir", type=Path, help="dataset + cache root (default ./data)")
    common.add_argument("--dataset-root", type=Path, help="existing extraction / attached Kaggle dataset")
    common.add_argument("--platform", choices=("local", "colab", "kaggle"), help="override detection")
    common.add_argument("--json", action="store_true", help="machine-readable output")

    p = argparse.ArgumentParser(prog="mathwriting-ctc", parents=[common],
                                description="MathWriting CTC training / export / release pipeline")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage, phase in STAGES.items():
        help_text = "run the whole pipeline on the excerpt" if stage == "smoke" else stage
        if phase is not None:
            help_text += f" (phase {phase} — not ported yet)"
        sp = sub.add_parser(stage, parents=[common], help=help_text)
        if stage == "preflight":
            sp.add_argument("--skip-internet", action="store_true")
        if stage == "train":
            sp.add_argument("--check-multigpu", action="store_true",
                            help="run the §14 gradient/speed check on all GPUs, then exit")
        if stage == "parity":
            sp.add_argument("--synthetic-only", action="store_true",
                            help="skip the model-derived fixtures (no checkpoint needed)")
        if stage == "scorecard":
            sp.add_argument("--ckpt", type=Path,
                            help="checkpoint to score (default: <run-dir>/checkpoints/ckpt_best.pt; "
                                 "old notebook-era checkpoints are loaded for scoring too)")
            sp.add_argument("--split", default="test", choices=("test", "valid"))
            sp.add_argument("--n", type=int, help="subset size (default: ONNX_EVAL_N, capped by split; "
                                                  "same seed as the eval stage so caches are shared)")
            sp.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
            sp.add_argument("--sources", default="auto",
                            help="comma list: pytorch,onnx_fp32,onnx_int8 or 'auto' (onnx exported "
                                 "on the fly when missing)")
            sp.add_argument("--decoders", default="greedy,beam", help="comma list: greedy,beam")
            sp.add_argument("--top-pairs", type=int, default=20)
            sp.add_argument("--worst-n", type=int, default=12,
                            help="how many worst samples to dump (0 disables the cut)")
            sp.add_argument("--out", type=Path, help="scorecard.json path (default <log-dir>/scorecard.json)")
        if stage == "history":
            sp.add_argument("--last", type=int, default=0,
                            help="print only the last N epochs")
        if stage == "ckpts":
            sp.add_argument("--dir", type=Path,
                            help="checkpoint directory or a single .pt file to inspect "
                                 "(default: this run's checkpoint dir; on Kaggle point it "
                                 "at /kaggle/input/.../checkpoints BEFORE relying on it)")
        if stage == "einktest":
            sp.add_argument("--samples", type=Path, required=True,
                            help="eink_collector output directory (manifest.jsonl + samples/), "
                                 "the samples/ dir, or one sample JSON")
            sp.add_argument("--ckpt", type=Path,
                            help="checkpoint to test (default: <run-dir>/checkpoints/ckpt_best.pt; "
                                 "old notebook-era checkpoints are loaded for scoring too)")
            sp.add_argument("--filter", default="",
                            help="only samples whose label contains this substring "
                                 "(case-insensitive, like the collector's viewer)")
            sp.add_argument("--limit", type=int,
                            help="cap the number of samples (after --filter)")
            sp.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
            sp.add_argument("--sources", default="auto",
                            help="comma list: pytorch,onnx,onnx_fp32,onnx_int8 or 'auto' "
                                 "(pytorch + ONNX, exported on the fly when missing)")
            sp.add_argument("--decoders", default="greedy,beam", help="comma list: greedy,beam")
            sp.add_argument("--top-pairs", type=int, default=20)
            sp.add_argument("--worst-n", type=int, default=12,
                            help="how many worst samples to dump (0 disables the cut)")
            sp.add_argument("--show", default="auto", choices=("auto", "all", "none"),
                            help="per-sample truth|prediction lines (auto = all when <=40 samples)")
            sp.add_argument("--render", type=int, default=0,
                            help="render a PNG contact sheet of the N worst samples (0 = off)")
            sp.add_argument("--out", type=Path,
                            help="eink_test.json path (default <log-dir>/eink_test.json)")


    return p


def _resolve(args):
    mode = "smoke" if args.stage == "smoke" else args.mode
    if not args.mode_was_given and os.environ.get("MODE"):
        print("note: $MODE is ignored in v2; pass --mode instead", file=sys.stderr)
    cfg = Config.build(mode, _overrides(args), n_gpu=max(1, gpu_count()))
    paths, cfg, notes = resolve(
        cfg, run_dir=args.run_dir, data_dir=args.data_dir,
        dataset_root=args.dataset_root, platform=args.platform,
    )
    return cfg, paths, notes


def _stage_preflight(cfg, paths, notes, args) -> int:
    paths.ensure()
    adopted = adopt_kaggle_input(paths)
    report = preflight(cfg, paths, skip_internet=getattr(args, "skip_internet", False))
    try:
        from .training.checkpoint import resume_check  # lazy: torch
        status, detail = resume_check(paths.ckpt_dir, cfg)
    except ImportError:                                 # torch-less environment
        status, detail = "warn", "torch not installed - the checkpoint cannot be read here"
    report.add("resume", status, detail)
    if args.json:
        print(json.dumps({
            "ok": report.ok,
            "checks": [vars(c) for c in report.checks],
            "notes": notes + ([adopted] if adopted else []),
            "config": cfg.to_dict(),
            "paths": paths.as_dict(),
            "environment": environment(paths),
        }, indent=2))
    else:
        print(report.render())
        for n in notes + ([adopted] if adopted else []):
            print(f"  note: {n}")
    return 0 if report.ok else 1


def _stage_config(cfg, paths, notes, args) -> int:
    if args.json:
        print(json.dumps({"config": cfg.to_dict(), "paths": paths.as_dict(),
                          "decode_js": cfg.js_decode_config(),
                          "preprocess_js": cfg.js_preprocess_config()}, indent=2))
        return 0
    d = cfg.to_dict()
    width = max(len(k) for k in d)
    for k, v in d.items():
        tag = " (derived)" if k in ("N_GPU", "BATCH_SIZE", "GRAD_ACCUM") else ""
        print(f"{k:<{width}}  {v!r}{tag}")
    print("\npaths:")
    for k, v in paths.as_dict().items():
        print(f"  {k:<14} {v}")
    for n in notes:
        print(f"  note: {n}")
    return 0

def _stage_data(cfg, paths, notes, args) -> int:
    from .stages import data as data_stage  # lazy: keeps `preflight` import-light
    for n in notes:
        print(f"note: {n}")
    return data_stage.run(cfg, paths, args)

def _stage_train(cfg, paths, notes, args) -> int:
    from .stages import train as train_stage
    for n in notes:
        print(f"note: {n}")
    adopted = adopt_kaggle_input(paths)
    if adopted:
        print(adopted)
    return train_stage.run(cfg, paths, args)

def _stage_export(cfg, paths, notes, args) -> int:
    from .stages import export as export_stage
    for n in notes:
        print(f"note: {n}")
    return export_stage.run(cfg, paths, args)

def _stage_parity(cfg, paths, notes, args) -> int:
    from .stages import parity as parity_stage
    for n in notes:
        print(f"note: {n}")
    return parity_stage.run(cfg, paths, args)

def _stage_eval(cfg, paths, notes, args) -> int:
    from .stages import eval as eval_stage
    for n in notes: print(f"note: {n}")
    return eval_stage.run(cfg, paths, args)

def _stage_report(cfg, paths, notes, args) -> int:
    from .stages import report as report_stage
    for n in notes: print(f"note: {n}")
    return report_stage.run(cfg, paths, args)

def _stage_release(cfg, paths, notes, args) -> int:
    from .stages import release as release_stage
    for n in notes: print(f"note: {n}")
    return release_stage.run(cfg, paths, args)

def _stage_smoke(cfg, paths, notes, args) -> int:
    from .stages import smoke as smoke_stage
    for n in notes:
        print(f"note: {n}")
    return smoke_stage.run(cfg, paths, args)

def _stage_scorecard(cfg, paths, notes, args) -> int:
    from .stages import scorecard as scorecard_stage
    for n in notes:
        print(f"note: {n}")
    args.sources = [s.strip() for s in args.sources.split(",")]
    args.decoders = [d.strip() for d in args.decoders.split(",")]
    return scorecard_stage.run(cfg, paths, args)

def _stage_history(cfg, paths, notes, args) -> int:
    from .stages import history as history_stage
    for n in notes:
        print(f"note: {n}")
    return history_stage.run(cfg, paths, args)

def _stage_ckpts(cfg, paths, notes, args) -> int:
    from .stages import ckpts as ckpts_stage
    for n in notes:
        print(f"note: {n}")
    return ckpts_stage.run(cfg, paths, args)

def _stage_einktest(cfg, paths, notes, args) -> int:
    from .stages import einktest as einktest_stage
    for n in notes:
        print(f"note: {n}")
    args.sources = [s.strip() for s in args.sources.split(",")]
    args.decoders = [d.strip() for d in args.decoders.split(",")]
    return einktest_stage.run(cfg, paths, args)

def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args.mode_was_given = any(a == "--mode" or a.startswith("--mode=") or a in ("-m",) for a in argv)

    try:
        cfg, paths, notes = _resolve(args)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    phase = STAGES[args.stage]
    if phase is not None:
        print(NotPorted(args.stage, phase), file=sys.stderr)
        return 2

    handler = {"preflight": _stage_preflight, "config": _stage_config, "data": _stage_data,
           "train": _stage_train, "export": _stage_export, "parity": _stage_parity,
           "eval": _stage_eval, "report": _stage_report, "release": _stage_release,
           "smoke": _stage_smoke, "scorecard": _stage_scorecard,
           "history": _stage_history, "ckpts": _stage_ckpts, "einktest": _stage_einktest}[args.stage]
    try:
        return handler(cfg, paths, notes, args)
    except Exception as e:                                       # noqa: BLE001
        print(f"{args.stage} failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())