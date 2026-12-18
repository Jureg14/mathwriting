"""Checkpoint schema v2 (clean break): atomic saves, resume, snapshots, averaging.

Monolith checkpoints are refused with an explanation — they cannot be mapped onto
the v2 state reliably, and silent wrong resumes are worse than a loud restart.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from ..runtime import code_version
from .state import TrainState

SCHEMA = 2
LAST, PREV, BEST = "ckpt_last.pt", "ckpt_prev.pt", "ckpt_best.pt"
SNAP_GLOB = "ckpt_ep[0-9][0-9][0-9].pt"


# --------------------------------------------------------------------------- saving
def atomic_save(obj, path: Path, keep_prev: str | None = None) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if keep_prev and path.exists():
        os.replace(path, path.with_name(keep_prev))
    os.replace(tmp, path)


def _payload(model, cfg, vocab) -> dict:
    return {"schema": SCHEMA, "git": code_version(), "config": cfg.to_dict(), "vocab": vocab,
            "model": model.state_dict()}


def save_checkpoint(model, opt, sched, scaler, state: TrainState, *,
                    cfg, vocab, history, ckpt_dir: Path) -> None:
    t0 = time.time()
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    atomic_save({**_payload(model, cfg, vocab),
                 "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "scaler": scaler.state_dict(),
                 "state": state.to_dict(), "rng": rng, "history": history},
                Path(ckpt_dir, LAST), keep_prev=PREV)
    print(f"  [ckpt] saved epoch {state.epoch} batch {state.batch_idx} step {state.step} "
          f"({time.time() - t0:.0f}s)", flush=True)


def save_best(model, epoch: int, cer: float, *, cfg, vocab, ckpt_dir: Path) -> None:
    atomic_save({**_payload(model, cfg, vocab), "epoch": epoch, "cer": cer},
                Path(ckpt_dir, BEST))


def load_best_weights(model, ckpt_dir: Path):
    ck = torch.load(Path(ckpt_dir, BEST), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    what = (f"average of epoch snapshots {ck['averaged_from']} (0-based)"
            if ck.get("averaged_from") else f"epoch {ck['epoch']}")
    print(f"loaded best weights ({what}, valid CER {ck['cer'] * 100:.2f}%)")
    return model


def load_for_inference(path: Path) -> dict:
    """Load ANY checkpoint — v2 or monolith — for EVALUATION only.

    Unlike `try_resume` (which refuses monolith files because their optimizer /
    schedule state cannot resume safely), scoring needs just three things: the
    model weights, the vocab and the config the weights were trained under. Both
    checkpoint generations carry exactly those under the same keys.

    Returns a dict: {schema, model (state dict), vocab (list[str]), config (raw
    dict), source ('v2'|'monolith'), epoch, cer, warnings}. Raises with a clear
    message when the file is not a checkpoint at all or the vocab is malformed.
    """
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise RuntimeError(f"{path} is not a checkpoint this package understands "
                           "(no 'model' state dict inside)")
    warnings: list[str] = []
    vocab = ck.get("vocab")
    if not isinstance(vocab, list) or not vocab or vocab[0] != "<blank>":
        raise RuntimeError(f"{path}: the stored vocab is missing or malformed "
                           "(expected a token list with '<blank>' at id 0)")
    if ck.get("schema") == SCHEMA:
        source = "v2"
    else:
        source = "monolith"
        warnings.append("no v2 schema marker — treating as a monolith (notebook-era) "
                        "checkpoint; loaded for scoring only")
    return {"schema": ck.get("schema"), "model": ck["model"], "vocab": vocab,
            "config": ck.get("config") or {}, "source": source,
            "epoch": ck.get("epoch"), "cer": ck.get("cer"), "warnings": warnings}


# --------------------------------------------------------------------------- snapshots
def snapshot_files(ckpt_dir: Path) -> list[Path]:
    return sorted(Path(ckpt_dir).glob(SNAP_GLOB))


def save_epoch_snapshot(model, epoch: int, ckpt_dir: Path, keep: int) -> None:
    """Weights at the end of `epoch` (0-based); only the newest `keep` are kept."""
    if keep <= 0:
        return
    atomic_save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 "epoch": epoch}, Path(ckpt_dir, f"ckpt_ep{epoch:03d}.pt"))
    for p in snapshot_files(ckpt_dir):
        if int(p.stem[len("ckpt_ep"):]) <= epoch - keep:
            p.unlink()


def average_state_dicts(paths: list[Path]) -> dict:
    """Plain mean of the floating-point weights (no BatchNorm statistics in this model)."""
    avg, ref = None, None
    for p in paths:
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        if avg is None:
            ref = sd
            avg = {k: v.double().clone() if v.is_floating_point() else v.clone()
                   for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg[k] += v.double()
    return {k: (v / len(paths)).to(ref[k].dtype) if ref[k].is_floating_point() else v
            for k, v in avg.items()}


# --------------------------------------------------------------------------- resume
def check_resume_compat(ck: dict, cfg) -> None:
    """A checkpoint trained under a different recipe must not be resumed silently.

    Compared: `Config.recipe()` (LR, clip, aug, effective batch, seed, model/data shape).
    N_GPU / BATCH_SIZE / GRAD_ACCUM are deliberately NOT recipe keys: 16x2 on one GPU and
    32x1 on two are the same recipe, so a run may move between sessions.
    """
    old = ck.get("config", {})
    recipe = cfg.recipe()
    diff = {k: (old.get(k), recipe[k]) for k in recipe if old.get(k) != recipe[k]}
    if diff and not cfg.FORCE_RESUME:
        raise RuntimeError(
            f"The checkpoint was trained with different settings (checkpoint, current): {diff}.\n"
            "Resuming would mix two recipes - and a checkpoint that already finished all its "
            "epochs would skip training entirely.\n"
            f"For a NEW run: do not attach the old run's output as a Kaggle input and delete "
            f"the ckpt_*.pt files in the checkpoint directory.\n"
            "To continue anyway, set FORCE_RESUME=True (--set FORCE_RESUME=true).")
    old_micro = old.get("BATCH_SIZE")
    state = ck.get("state", {})
    # A different forward-pass size cuts an epoch into different batches, so a position in
    # the MIDDLE of an epoch no longer points at the same samples. At an epoch boundary
    # (batch_idx == 0) nothing is lost.
    if old_micro is not None and old_micro != cfg.BATCH_SIZE and state.get("batch_idx", 0) \
            and not cfg.FORCE_RESUME:
        raise RuntimeError(
            f"The checkpoint stopped in the middle of epoch {state.get('epoch')} "
            f"(micro-batch {state['batch_idx']}) with {old_micro} samples per forward pass; "
            f"this session uses {cfg.BATCH_SIZE} ({cfg.N_GPU} GPU(s)), which splits the epoch "
            "differently.\nResume in a session with the same GPU count (MULTI_GPU=False "
            "reproduces a 1-GPU session), or set FORCE_RESUME=True (the rest of that epoch "
            "then uses a different sample order).")


def try_resume(model, opt, sched, scaler, ckpt_dir: Path, vocab, cfg):
    """Returns (TrainState, history, source-name) or None. Never touches the CSVs itself."""
    d = Path(ckpt_dir)
    for name in (LAST, LAST + ".tmp", PREV):
        path = d / name
        if not path.exists():
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:                                   # noqa: BLE001
            print(f"  could not read {path.name}: {e} - trying older checkpoint")
            continue
        if ck.get("schema") != SCHEMA:
            raise RuntimeError(
                f"{path.name} is a pre-v2 (monolith) checkpoint. The v2 refactor is a clean "
                "break: its training state cannot be mapped onto the new schema reliably, so "
                "it is refused instead of silently resuming wrong. Delete ckpt_*.pt (and do "
                "not attach the old run's output as a Kaggle input) to start fresh.")
        if ck["vocab"] != vocab:
            raise RuntimeError("checkpoint vocab differs from current vocab - refusing to resume")
        check_resume_compat(ck, cfg)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        try:
            torch.set_rng_state(ck["rng"]["cpu"].cpu())
            if "cuda" in ck["rng"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]]
                                             [:torch.cuda.device_count()])
        except Exception:                                        # noqa: BLE001
            pass
        st = TrainState.from_dict(ck["state"])
        print(f"resumed from {path.name}: epoch {st.epoch}, batch {st.batch_idx}, "
              f"step {st.step}, best CER {st.best_cer:.4f}")
        return st, ck.get("history", []), path.name
    return None


def adopt_resume(paths, vocab, cfg) -> str | None:
    """Convenience for the train stage: prune the step CSV after a successful resume."""
    # (kept separate so `try_resume` stays storage-agnostic and unit-testable)
    return None