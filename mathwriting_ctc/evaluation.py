"""Pluggable-decoder evaluation passes — legacy §11, shared by the training loop and
the `eval` stage. decode_fn contract: (logits_cpu_float [B,T,V], seq_lens_cpu) -> ids."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data.dataset import collate
from .data.vocab import BLANK, UNK
from .decode import greedy_decode_batch
from .metrics import levenshtein
from .model import ctc_input_lengths


def greedy_decode_fn(vocab_size: int):
    return lambda logits, seq_lens: greedy_decode_batch(logits, seq_lens, vocab_size,
                                                        blank=BLANK, unk=UNK)


@torch.no_grad()
def eval_pass(model, dataset, indices, id2tok, stride, batch_size=32, decode_fn=None):
    """Per-sample CTC loss normalised by target length + decoded hypotheses."""
    decode = decode_fn or greedy_decode_fn(len(id2tok))
    model.eval()
    dev = next(model.parameters()).device
    indices = list(indices)
    order = sorted(range(len(indices)), key=lambda k: int(dataset.lengths[indices[k]]))
    hyps, losses = [None] * len(indices), [0.0] * len(indices)
    for a in range(0, len(order), batch_size):
        ks = order[a:a + batch_size]
        pts, sl, tg, tl = collate([dataset[indices[k]] for k in ks])
        pts, sl, tg, tl = pts.to(dev), sl.to(dev), tg.to(dev), tl.to(dev)
        logits = model(pts).float()
        sl_in = ctc_input_lengths(sl, stride)                    # frames after the frontend
        l = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), tg, sl_in, tl,
                       blank=BLANK, reduction="none", zero_infinity=True)
        l = (l / tl.clamp(min=1)).cpu().tolist()
        for k, li, ids in zip(ks, l, decode(logits.cpu(), sl_in.cpu())):
            hyps[k] = [id2tok[i] for i in ids]
            losses[k] = li
    refs = [dataset.labels[i] for i in indices]
    ed = [levenshtein(r, h) for r, h in zip(refs, hyps)]
    return dict(cer=sum(ed) / max(1, sum(len(r) for r in refs)),
                loss=float(np.mean(losses)) if losses else float("nan"),
                exact=sum(1 for r, h in zip(refs, hyps) if r == h) / max(1, len(refs)),
                refs=refs, hyps=hyps, losses=losses, ed=ed)


@torch.no_grad()
def model_predict_tokens(model, dataset, indices, id2tok, stride, batch_size=32, decode_fn=None):
    """Hypotheses only (no loss) — the fast path for full-split scoring."""
    decode = decode_fn or greedy_decode_fn(len(id2tok))
    model.eval()
    dev = next(model.parameters()).device
    hyps = []
    for a in range(0, len(indices), batch_size):
        chunk = indices[a:a + batch_size]
        pts, sl, _, _ = collate([dataset[i] for i in chunk])
        pts, sl = pts.to(dev), sl.to(dev)
        logits = model(pts)
        for ids in decode(logits.float().cpu(), ctc_input_lengths(sl, stride).cpu()):
            hyps.append([id2tok[i] for i in ids])
    return hyps