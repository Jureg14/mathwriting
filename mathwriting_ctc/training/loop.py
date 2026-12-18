"""The training loop — legacy §13, exact behavior, explicit dependencies.

No globals: datasets, vocab and paths are parameters; all mutable progress lives in
a TrainState that is saved atomically with the RNG state, so a mid-epoch resume
reproduces the run bit-for-bit.
"""

from __future__ import annotations

import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import collate, make_batch_indices
from ..data.vocab import BLANK
from ..evaluation import eval_pass
from ..model import ctc_input_lengths
from . import checkpoint as ckpt
from . import logging as tlog
from .state import TrainState, aligned_skip, epoch_steps, lr_schedule, prepare_eval_subsets


@dataclass
class TrainResult:
    model: nn.Module
    state: TrainState
    history: list[dict]
    reason: str                       # "complete" | "stopped:<why>"


class StopFlag:
    """SIGINT/SIGTERM -> polite request: finish the current step, save, exit.
    A 2nd signal raises KeyboardInterrupt immediately (escape hatch)."""

    def __init__(self):
        self.requested, self.reason, self._old = False, "", {}

    def _handler(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested, self.reason = True, signal.Signals(signum).name
        print(f"\n[{self.reason}] stop requested - finishing current step and saving ...",
              flush=True)

    def __enter__(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                self._old[s] = signal.signal(s, self._handler)
            except ValueError:
                pass
        return self

    def __exit__(self, *exc):
        for s, h in self._old.items():
            signal.signal(s, h)
        return False


class _AmpForward(nn.Module):
    """Wrapper DataParallel replicates. Autocast state is THREAD-local and DataParallel
    runs every replica in its own thread, so autocast is entered inside the replica's
    forward. Owns no parameters: gradients land on the wrapped model's (GPU 0) params,
    and checkpoints/snapshots/export keep using the plain model (no 'module.' prefix)."""

    def __init__(self, module, amp):
        super().__init__()
        self.module, self.amp = module, amp

    def forward(self, x):
        if not self.amp:
            return self.module(x)
        with torch.autocast("cuda", dtype=torch.float16):
            return self.module(x)


def _new_window():
    return dict(n=0, loss=0.0, gn=0.0, gnmax=0.0, clip=0, skip=0, inf=0, t0=time.time())


def train(model, cfg, paths, train_ds, valid_ds, train_loader_ds, n_human: int,
          vocab: list[str], id2tok: dict) -> TrainResult:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths.ensure()
    tlog.write_log_readme(paths.log_dir)
    print("checkpoints ->", paths.ckpt_dir, "| logs ->", paths.log_dir, "| device:", device)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR,
                            betas=(0.9, 0.98), weight_decay=cfg.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))
    accum = max(1, int(cfg.GRAD_ACCUM))
    micro_per_epoch, steps_per_epoch = epoch_steps(len(train_ds), cfg.BATCH_SIZE, accum)
    total_steps = steps_per_epoch * cfg.MAX_EPOCHS
    print(f"batch {cfg.BATCH_SIZE} x accumulation {accum} = effective "
          f"{cfg.BATCH_SIZE * accum} | {steps_per_epoch:,} optimiser steps/epoch, "
          f"{total_steps:,} total | augmentation {'ON' if cfg.AUG else 'off'}")

    n_gpu = max(1, int(cfg.N_GPU))
    run_model = model                       # what the loop calls; `model` stays the plain module
    if n_gpu > 1:
        run_model = torch.nn.DataParallel(_AmpForward(model, device == "cuda"),
                                          device_ids=list(range(n_gpu)))
        names = (", ".join(torch.cuda.get_device_name(i) for i in range(n_gpu))
                 if device == "cuda" else "cpu (test)")
        print(f"nn.DataParallel on {n_gpu} GPUs ({names}): "
              f"~{-(-cfg.BATCH_SIZE // n_gpu)} samples per GPU per forward pass")

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule(cfg.WARMUP_STEPS, total_steps))
    valid_idx, train_sub_idx, eval_tag = prepare_eval_subsets(cfg, len(valid_ds), n_human)

    resumed = ckpt.try_resume(model, opt, sched, scaler, paths.ckpt_dir, vocab, cfg)
    if resumed is not None:
        st, history, _src = resumed
        tlog.prune_step_csv(paths.log_dir / tlog.STEP_NAME, st.step)
    else:
        st, history = TrainState(eval_tag=eval_tag), []
        for note in tlog.rotate_stale_csvs(paths.log_dir):
            print(f"fresh run: moved old {note}")
    if st.eval_tag != eval_tag:
        print(f"NOTE: valid subset changed ('{st.eval_tag or 'first-N'}' -> '{eval_tag}'): "
              "earlier CERs are not comparable, so best-CER tracking restarts from here.")
        st = TrainState(**{**st.to_dict(), "best_cer": math.inf, "eval_tag": eval_tag})
        # inf: the first eval always records a best (tiny smoke runs can score > 1.0 CER)
    if st.total_steps not in (None, total_steps):
        print(f"WARNING: LR schedule length changed ({st.total_steps} -> {total_steps} steps). "
              "LR will jump.")
    st.total_steps = total_steps

    amp_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    t_start = last_save = time.time()
    save_every = cfg.SAVE_EVERY_MIN * 60

    def over_budget():
        return (time.time() - t_start) > cfg.TIME_BUDGET_H * 3600 and not cfg.smoke

    with StopFlag() as stop:
        for epoch in range(st.epoch, cfg.MAX_EPOCHS):
            batches = make_batch_indices(len(train_ds), train_ds.lengths, cfg.BATCH_SIZE,
                                         seed=cfg.SEED + epoch)   # deterministic per epoch
            nb = len(batches)
            if epoch != st.epoch:
                st = st.start_epoch(epoch)
            skip = aligned_skip(st.batch_idx, accum)
            st.batch_idx = skip
            if skip:
                print(f"epoch {epoch}: skipping {skip}/{nb} micro-batches already trained",
                      flush=True)

            stopping = False
            if skip < nb:
                if cfg.AUG:
                    # set BEFORE the loader starts its workers: augmentation is seeded
                    # by (seed, epoch, index)
                    train_loader_ds.epoch = epoch
                loader = torch.utils.data.DataLoader(
                    train_loader_ds, batch_sampler=batches[skip:], collate_fn=collate,
                    num_workers=cfg.NUM_WORKERS, pin_memory=(device == "cuda"))
                model.train()
                win = _new_window()
                opt.zero_grad(set_to_none=True)
                g_len = min(accum, nb - skip)          # micro-batches in this accumulation group
                g_n, g_loss, g_inf, g_samples = 0, 0.0, 0, 0
                for pts, sl, tg, tl in loader:
                    pts, sl = pts.to(device, non_blocking=True), sl.to(device)
                    tg, tl = tg.to(device), tl.to(device)
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        logits = run_model(pts)
                    log_probs = logits.log_softmax(-1).float()          # CTC in fp32
                    sl_in = ctc_input_lengths(sl, cfg.FRONTEND_STRIDE)
                    # per-sample loss so infeasible alignments can be COUNTED. Identical to
                    # reduction="mean": per-sample loss / target length, then batch mean.
                    l_each = F.ctc_loss(log_probs.transpose(0, 1), tg, sl_in, tl, blank=BLANK,
                                        reduction="none", zero_infinity=True)
                    l_each = l_each / tl.clamp(min=1)
                    loss = l_each.mean()
                    n_inf = int(((l_each <= 0) & (tl > 0)).sum().item())   # zero_infinity
                    scaler.scale(loss / g_len).backward()               # group MEAN loss
                    g_loss += loss.item() / g_len
                    g_inf += n_inf; g_samples += int(tl.numel()); g_n += 1
                    st.batch_idx += 1
                    if g_n < g_len:
                        continue                                        # keep accumulating
                    # ---- one optimiser step on the accumulated gradient ----
                    scale_before = scaler.get_scale()
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP))
                    scaler.step(opt)
                    scaler.update()
                    skipped = int(scaler.get_scale() < scale_before)    # fp16 overflow
                    if not skipped:
                        sched.step()        # advance LR only when the optimiser really stepped
                    opt.zero_grad(set_to_none=True)
                    lv = g_loss
                    finite = math.isfinite(gn)
                    st.step += 1; st.n_steps += 1
                    st.loss_sum += lv
                    st.ep_samples += g_samples; st.ep_infeasible += g_inf
                    st.ep_skipped += skipped
                    win["n"] += 1; win["loss"] += lv; win["skip"] += skipped; win["inf"] += g_inf
                    if finite:
                        st.ep_gn_sum += gn; st.ep_clipped += int(gn > cfg.GRAD_CLIP)
                        win["gn"] += gn; win["gnmax"] = max(win["gnmax"], gn)
                        win["clip"] += int(gn > cfg.GRAD_CLIP)
                    g_len = min(accum, nb - st.batch_idx)   # next group (shorter tail possible)
                    g_n, g_loss, g_inf, g_samples = 0, 0.0, 0, 0
                    if st.step % 200 == 0:
                        dt = time.time() - win["t0"]
                        ips = win["n"] / max(dt, 1e-9)
                        tlog.append_step_row(paths.log_dir / tlog.STEP_NAME, dict(
                            step=st.step, epoch=epoch, loss=win["loss"] / win["n"],
                            lr=sched.get_last_lr()[0],
                            grad_norm_mean=win["gn"] / max(1, win["n"] - win["skip"]),
                            grad_norm_max=win["gnmax"], clipped_frac=win["clip"] / win["n"],
                            scaler_scale=scaler.get_scale(), skipped_steps=win["skip"],
                            infeasible_samples=win["inf"], it_per_s=ips))
                        eta = math.ceil((nb - st.batch_idx) / accum) / max(ips, 1e-9) / 60
                        print(f"  epoch {epoch} step {st.step}/{total_steps} "
                              f"loss {st.loss_sum / st.n_steps:.4f} "
                              f"lr {sched.get_last_lr()[0]:.2e} "
                              f"gnorm {win['gn'] / max(1, win['n'] - win['skip']):.2f} "
                              f"skipped {win['skip']} infeasible {win['inf']} "
                              f"{ips:.2f} it/s ({ips * cfg.BATCH_SIZE * accum:.0f} samples/s) "
                              f"ETA {eta:.0f} min", flush=True)
                        win = _new_window()
                    budget = over_budget()
                    if stop.requested or budget or (time.time() - last_save) > save_every:
                        ckpt.save_checkpoint(model, opt, sched, scaler, st, cfg=cfg,
                                             vocab=vocab, history=history,
                                             ckpt_dir=paths.ckpt_dir)
                        last_save = time.time()
                    if stop.requested or budget:
                        stopping = True
                        break
                del loader
            if stopping:
                why = stop.reason or f"time budget {cfg.TIME_BUDGET_H}h"
                print(f"stopped ({why}). Re-run the train stage to resume from "
                      f"epoch {st.epoch} micro-batch {st.batch_idx}.")
                return TrainResult(model, st, history, f"stopped:{why}")

            # ---- epoch finished (or resumed with nothing left to train): evaluate ----
            tr = eval_pass(model, train_ds, train_sub_idx, id2tok, cfg.FRONTEND_STRIDE)
            va = eval_pass(model, valid_ds, valid_idx, id2tok, cfg.FRONTEND_STRIDE)
            avg_loss = st.loss_sum / max(1, st.n_steps)
            n_ok = max(1, st.n_steps - st.ep_skipped)
            print(f"== epoch {epoch}: train loss {avg_loss:.4f} (dropout + augmentation on, "
                  f"epoch mean) | train-subset loss {tr['loss']:.4f} CER {tr['cer'] * 100:.2f}% | "
                  f"valid loss {va['loss']:.4f} CER {va['cer'] * 100:.2f}% "
                  f"exact {va['exact'] * 100:.1f}% | CER gap (valid - train) "
                  f"{(va['cer'] - tr['cer']) * 100:+.2f} pts", flush=True)
            row = dict(epoch=epoch, train_loss=avg_loss, train_sub_loss=tr["loss"],
                       train_sub_cer=tr["cer"], train_sub_exact=tr["exact"],
                       valid_loss=va["loss"], valid_cer=va["cer"], valid_exact=va["exact"],
                       lr_end=sched.get_last_lr()[0], grad_norm_mean=st.ep_gn_sum / n_ok,
                       clipped_frac=st.ep_clipped / max(1, st.n_steps),
                       skipped_steps=st.ep_skipped, infeasible_samples=st.ep_infeasible,
                       infeasible_frac=st.ep_infeasible / max(1, st.ep_samples),
                       eval_n=len(valid_idx))
            history = [r for r in history if r.get("epoch") != epoch] + [row]   # no duplicates
            tlog.write_history_csv(paths.log_dir / tlog.HISTORY_NAME, history)
            if va["cer"] < st.best_cer:
                st.best_cer = va["cer"]
                ckpt.save_best(model, epoch, va["cer"], cfg=cfg, vocab=vocab,
                               ckpt_dir=paths.ckpt_dir)
                tlog.save_predictions(paths.log_dir / tlog.PRED_BEST_NAME,
                                      valid_ds, valid_idx, va)
            # BEFORE the epoch counter advances: a crash in between just redoes this step
            ckpt.save_epoch_snapshot(model, epoch, paths.ckpt_dir, cfg.CKPT_AVG_LAST)
            st = st.start_epoch(epoch + 1)
            ckpt.save_checkpoint(model, opt, sched, scaler, st, cfg=cfg, vocab=vocab,
                                 history=history, ckpt_dir=paths.ckpt_dir)
            last_save = time.time()
            if stop.requested or over_budget():
                print("stopped after epoch checkpoint. Re-run the train stage to continue.")
                return TrainResult(model, st, history, "stopped after epoch checkpoint")

    print("training complete.")
    return TrainResult(model, st, history, "complete")