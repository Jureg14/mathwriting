"""Optional multi-GPU gradient/speed check — legacy §14 (train --check-multigpu)."""

from __future__ import annotations

import gc
import time

import torch
import torch.nn.functional as F

from ..data.dataset import collate, make_batch_indices
from ..data.vocab import BLANK
from ..model import CTCTransformer, ctc_input_lengths
from .loop import _AmpForward


def multigpu_check(cfg, train_ds, vocab_size: int) -> bool:
    if cfg.N_GPU < 2:
        print(f"single GPU / CPU session: nothing to check (N_GPU = {cfg.N_GPU}).")
        return True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = CTCTransformer(cfg, vocab_size).to(device)
    dp_fp32 = torch.nn.DataParallel(_AmpForward(m, False), device_ids=list(range(cfg.N_GPU)))
    dp_amp = torch.nn.DataParallel(_AmpForward(m, device == "cuda"),
                                   device_ids=list(range(cfg.N_GPU)))
    pb = cfg.PER_GPU_BATCH
    bs = make_batch_indices(len(train_ds), train_ds.lengths, cfg.BATCH_SIZE, seed=0)[:10]
    to = lambda t: tuple(x.to(device) for x in t)
    full = [to(collate([train_ds[int(i)] for i in b])) for b in bs]
    split = [[to(collate([train_ds[int(i)] for i in b[a:a + pb]])) for a in range(0, len(b), pb)]
             for b in bs]
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    def step(run, pts, sl, tg, tl, amp):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(amp and device.type == "cuda")):
            lp = run(pts).log_softmax(-1).float()
        l = (F.ctc_loss(lp.transpose(0, 1), tg, ctc_input_lengths(sl, cfg.FRONTEND_STRIDE), tl,
                        blank=BLANK, reduction="none", zero_infinity=True)
             / tl.clamp(min=1)).mean()
        l.backward()

    def grad():
        return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]).clone()

    m.eval()                                        # (1) same gradients? fp32, dropout off
    m.zero_grad(set_to_none=True); step(m, *full[0], False); g1 = grad()
    m.zero_grad(set_to_none=True); step(dp_fp32, *full[0], False); g2 = grad()
    rel = float((g1 - g2).norm() / g1.norm().clamp(min=1e-12))
    ok = rel < 1e-3
    print(f"gradient check (fp32, dropout off): relative difference single GPU vs DataParallel "
          f"= {rel:.2e}  ->  " + ("OK" if ok else "MISMATCH - do not train with MULTI_GPU"))

    m.train()                                       # (2) speed, fp16 + dropout on
    def bench(fn):
        for k in range(2):
            fn(k)
        sync(); t0 = time.time(); n = 0
        for k in range(2, len(bs)):
            fn(k); n += len(bs[k])
        sync()
        return n / (time.time() - t0)

    def single(k):
        m.zero_grad(set_to_none=True)
        for d in split[k]:
            step(m, *d, True)

    def multi(k):
        m.zero_grad(set_to_none=True)
        step(dp_amp, *full[k], True)

    s1, s2 = bench(single), bench(multi)
    print(f"speed: 1 GPU {s1:.0f} samples/s | DataParallel x{cfg.N_GPU} {s2:.0f} samples/s | "
          f"speed-up x{s2 / s1:.2f}")
    if device.type == "cuda":
        print("peak memory per GPU (GB):",
              [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(cfg.N_GPU)])
    # drop the references so empty_cache can actually return memory; the closures
    # above keep their cells but nothing calls them past this point
    dp_fp32 = dp_amp = None
    m = full = split = None
    del g1, g2
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ok