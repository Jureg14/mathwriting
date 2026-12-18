"""CTC Transformer — legacy §10. Imports torch; importing `mathwriting_ctc` does not.

The ONE frame contract: the strided conv frontend halves the sequence
(T -> ceil(T / FRONTEND_STRIDE)). Every consumer of logit frames — ctc_loss
input_lengths, decode slicing, parity harnesses, the JS wrapper — must map
lengths through ctc_input_lengths(); feeding the input T reads padding frames.
"""

from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn

from .data.preprocess import PAD_CH

#: torch >= 2.16 removed `enable_nested_tensors`; older builds warn when it is left
#: True. Pass it only where the installed torch still accepts it.
_ENCODER_KWARGS = (
    {"enable_nested_tensors": False}
    if "enable_nested_tensors" in inspect.signature(nn.TransformerEncoder.__init__).parameters
    else {}
)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)   # [1, max_len, d]

    def forward(self, x):                       # x: [B, T, D]
        return x + self.pe[:, : x.size(1)]


class ConvFrontend(nn.Module):
    """Strided conv frontend over the v2 input channels. k/s then k=3/s=1: the sequence
    halves (T -> ceil(T/stride)), every surviving encoder frame aggregates >= 5 input
    points, and the CTC frame rate drops to a level where monotonic alignments are
    easier to learn (fewer blank-only frames)."""

    def __init__(self, f_in, d, kernel=5, stride=2):
        super().__init__()
        self.stride = stride
        self.net = nn.Sequential(
            nn.Conv1d(f_in, d, kernel, stride=stride, padding=kernel // 2), nn.GELU(),
            nn.Conv1d(d, d, 3, stride=1, padding=1), nn.GELU(),
        )

    def forward(self, x):                       # [B, T, F] -> [B, ceil(T/stride), D]
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def ctc_input_lengths(sl, stride: int):
    """Input-frame count -> CTC frame count after the strided frontend: ceil(T / stride)."""
    return (sl + 1) // stride


class CTCTransformer(nn.Module):
    def __init__(self, cfg, vocab_size: int):
        """vocab_size = len(vocab) and ALREADY includes the CTC blank at id 0.
        The old `vocab_size + 1` created a phantom class with no vocab entry."""
        super().__init__()
        d = cfg.D_MODEL
        self.d_model = d
        self.stride = cfg.FRONTEND_STRIDE
        self.frontend = ConvFrontend(cfg.FEATURES_V2, d,
                                     kernel=cfg.FRONTEND_KERNEL, stride=cfg.FRONTEND_STRIDE)
        self.pos = PositionalEncoding(d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.N_HEADS, dim_feedforward=cfg.D_FF,
            dropout=cfg.DROPOUT, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.N_LAYERS,
                                             norm=nn.LayerNorm(d), **_ENCODER_KWARGS)
        self.head = nn.Linear(d, vocab_size)                # V classes, CTC blank = id 0

    def forward(self, points):
        """points [B, T, FEATURES_V2] (valid channel = 0 on padding)
        -> logits [B, ceil(T/FRONTEND_STRIDE), V], V = len(vocab)."""
        h = self.frontend(points)
        # Rebuild the padding mask at the frontend's frame rate (the v4 bug was
        # masking at input width while the encoder sees ceil(T/stride) frames).
        _in_lens = (points[:, :, PAD_CH] >= 0.5).sum(1)     # valid input points per sample
        _out_lens = ctc_input_lengths(_in_lens, self.stride)
        pad_mask = torch.arange(h.shape[1], device=h.device)[None, :] >= _out_lens[:, None]
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.head(h)