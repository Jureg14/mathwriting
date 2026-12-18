"""Every knob, in one place. Replaces notebook §2 and the generated SCRIPT SEAM.

Pure: no torch import, no I/O, no seeding, no printing. The GPU count is *injected*
into `with_batching`, so the whole module is testable without torch installed.

Field names keep the legacy §2 spellings so `--set MAX_EPOCHS=3` still works.
Knobs that used to hide as module-level constants in §20/§25/§26/§28 are now
fields too (DECODE_*, ONNX_EVAL_*, ...), which is what lets the JS config, the
Python decoder defaults and the model card share ONE definition.
"""

from __future__ import annotations

import json
import types
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

SCHEMA_VERSION = 2

#: Fields computed by `with_batching`; never settable via --set.
DERIVED = ("N_GPU", "BATCH_SIZE", "GRAD_ACCUM")

#: A checkpoint trained with different values for these must not be resumed silently.
#: N_GPU / BATCH_SIZE / GRAD_ACCUM are deliberately absent: 16x2 on one GPU and 32x1
#: on two are the same recipe, so a run may move between sessions.
RESUME_KEYS = (
    "LR", "GRAD_CLIP", "AUG", "EFFECTIVE_BATCH", "SEED",
    "D_MODEL", "N_HEADS", "N_LAYERS", "D_FF",
    "FEATURES_V2", "FRONTEND_STRIDE", "HZ", "MAX_POINTS", "GAP_CLIP",
)


class ConfigError(ValueError):
    """Invalid or unknown configuration."""


@dataclass(frozen=True)
class Config:
    # --- mode ------------------------------------------------------------------
    MODE: str = "full"                            # "smoke" | "full"

    # --- data ------------------------------------------------------------------
    DATA_URL_FULL: str = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"
    DATA_URL_EXCERPT: str = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz"
    TRAIN_LIMIT: int | None = None
    SYNTHETIC_LIMIT: int | None = 396_014
    INCLUDE_SYMBOLS: bool = True
    VALID_LIMIT: int | None = None
    TEST_LIMIT: int | None = None

    # --- preprocessing (mirrored bit-for-bit by the JS wrapper) ------------------
    HZ: int = 50
    MAX_POINTS: int = 1200
    MAX_LABEL_TOKENS: int = 128
    MIN_TOKEN_COUNT: int = 3
    FEATURES_V2: int = 8                          # x y yb dx dy pen gap valid
    FRONTEND_KERNEL: int = 5
    FRONTEND_STRIDE: int = 2                      # CTC frames = ceil(T / stride)
    GAP_CLIP: float = 6.9088                      # log1p(1000 ms)

    # --- model -----------------------------------------------------------------
    D_MODEL: int = 512
    N_HEADS: int = 8
    N_LAYERS: int = 11
    D_FF: int = 2048
    DROPOUT: float = 0.1

    # --- training --------------------------------------------------------------
    MULTI_GPU: bool = True
    PER_GPU_BATCH: int = 16
    EFFECTIVE_BATCH: int = 32
    LR: float = 4e-4
    WEIGHT_DECAY: float = 0.01
    WARMUP_STEPS: int = 1000
    GRAD_CLIP: float = 2.0
    MAX_EPOCHS: int = 8
    TIME_BUDGET_H: float = 9.5
    EVAL_SUBSET: int = 3000
    TRAIN_EVAL_SUBSET: int = 1000
    NUM_WORKERS: int = 2
    SEED: int = 42
    SAVE_EVERY_MIN: float = 10.0
    USE_DRIVE: bool = False
    FORCE_RESUME: bool = False
    CKPT_AVG_LAST: int = 3

    # --- augmentation (training only) --------------------------------------------
    AUG: bool = True
    AUG_PROB: float = 0.5
    AUG_ROTATE_DEG: float = 6.0
    AUG_SHEAR: float = 0.15
    AUG_JITTER: float = 0.01
    AUG_DROP_MAX: float = 0.20
    AUG_ORDER_P: float = 0.25

    # --- mining-driven oversampling ------------------------------------------------
    OVERSAMPLE_JSON: str | None = None
    OVERSAMPLE_MAX_TIMES: int = 4

    # --- decoding: ONE definition for Python, the emitted JS config and the card ----
    DECODE_GRAMMAR: str = "v2"
    DECODE_BEAM: int = 16
    DECODE_TOPK: int = 12
    DECODE_BLANK_THRESH: float = 0.999
    DECODE_USE_STACK: bool = True
    DECODE_STACK_PEN: float = 3.0
    DECODE_AUTOCLOSE: bool = True
    DECODE_MAX_DEPTH: int = 12

    # --- evaluation / report ---------------------------------------------------------
    BEAM_EVAL_N: int = 3000
    ONNX_EVAL_SPLIT: str = "test"
    ONNX_EVAL_N: int = 1000
    ONNX_EVAL_BS: int = 8
    ONNX_EVAL_CACHE: bool = True
    LAT_POINTS: tuple[int, ...] = (50, 150, 300, 600, 1200)
    LAT_RUNS: int = 15
    BOOTSTRAP_B: int = 1000
    FULL_SPLIT_BEAM: bool = False
    PARITY_N: int = 12
    HF_REPO_ID: str = "your-username/mathwriting-ctc-transformer"

    # --- derived (see with_batching) ---------------------------------------------------
    N_GPU: int = 1
    BATCH_SIZE: int = 16
    GRAD_ACCUM: int = 2

    def __post_init__(self) -> None:
        _validate(self)

    # -- conveniences -------------------------------------------------------------
    @property
    def smoke(self) -> bool:
        return self.MODE == "smoke"

    @property
    def data_url(self) -> str:
        return self.DATA_URL_EXCERPT if self.smoke else self.DATA_URL_FULL

    @property
    def dataset_name(self) -> str:
        return "mathwriting-2024-excerpt" if self.smoke else "mathwriting-2024"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def recipe(self) -> dict[str, Any]:
        """The subset a checkpoint must agree with to be resumable."""
        return {k: getattr(self, k) for k in RESUME_KEYS}

    def decode_kwargs(self) -> dict[str, Any]:
        """Kwargs for the Python beam decoder (Phase 2 `decode.py`)."""
        return dict(
            beam=self.DECODE_BEAM, topk=self.DECODE_TOPK,
            blank_thresh=self.DECODE_BLANK_THRESH, use_stack=self.DECODE_USE_STACK,
            stack_pen=self.DECODE_STACK_PEN, autoclose=self.DECODE_AUTOCLOSE,
            max_depth=self.DECODE_MAX_DEPTH, grammar=self.DECODE_GRAMMAR,
        )

    def js_decode_config(self) -> dict[str, Any]:
        """The same settings under their JS names — emitted into the generated config."""
        return dict(
            beam=self.DECODE_BEAM, topk=self.DECODE_TOPK,
            blankThresh=self.DECODE_BLANK_THRESH, useStack=self.DECODE_USE_STACK,
            stackPen=self.DECODE_STACK_PEN, autoclose=self.DECODE_AUTOCLOSE,
            maxDepth=self.DECODE_MAX_DEPTH, grammar=self.DECODE_GRAMMAR,
        )

    def js_preprocess_config(self) -> dict[str, Any]:
        return dict(HZ=self.HZ, MAX_POINTS=self.MAX_POINTS, FEATURES=self.FEATURES_V2,
                    GAP_CLIP=self.GAP_CLIP, PAD_CH=7, BLANK=0)

    # -- construction ---------------------------------------------------------------
    def with_batching(self, n_gpu: int) -> Config:
        """Derive BATCH_SIZE / GRAD_ACCUM exactly as legacy `configure_batching`.

        DataParallel splits a forward pass across GPUs, so samples per pass grow with
        the GPU count while the EFFECTIVE batch (samples per optimiser step) is fixed:
        same optimiser steps, same LR schedule, same recipe on 1, 2 or 4 GPUs.
        """
        n = max(1, int(n_gpu)) if self.MULTI_GPU else 1
        cap = min(self.PER_GPU_BATCH * n, self.EFFECTIVE_BATCH)
        if cap < 1:
            raise ConfigError("PER_GPU_BATCH and EFFECTIVE_BATCH must both be >= 1")
        bs = max(d for d in range(1, cap + 1) if self.EFFECTIVE_BATCH % d == 0)
        return replace(self, N_GPU=n, BATCH_SIZE=bs, GRAD_ACCUM=self.EFFECTIVE_BATCH // bs)

    @classmethod
    def build(cls, mode: str = "full", overrides: Any = (), n_gpu: int = 1) -> Config:
        """preset -> overrides -> derive -> validate. The one and only config path."""
        if mode not in PRESETS:
            raise ConfigError(f"unknown mode {mode!r} (expected one of {sorted(PRESETS)})")
        values: dict[str, Any] = {"MODE": mode, **PRESETS[mode]}
        for key, raw in overrides:
            values[key] = coerce(key, raw)
        return cls(**values).with_batching(n_gpu)

    @classmethod
    def from_checkpoint_dict(cls, d: dict) -> tuple[Config, list[str]]:
        """Config from a checkpoint's stored config dict — for EVALUATION only.

        Accepts both the v2 payload (`cfg.to_dict()`) and the monolith's
        `{k: getattr(CFG, k) for k in dir(CFG) if k.isupper()}` dump: same legacy
        spellings by design, so old checkpoints score under their own preprocessing
        and model shape (HZ, MAX_POINTS, D_MODEL, ...). Unknown keys are skipped and
        returned so the caller can show them; derived fields are re-derived for one
        device. Raises ConfigError (e.g. FEATURES_V2 != 8) exactly like build().
        """
        unknown = sorted(k for k in d if k not in _NAMES)
        vals = {k: coerce(k, d[k]) for k in d if k in _NAMES and k not in DERIVED}
        return cls(**vals).with_batching(1), unknown


_HINTS = get_type_hints(Config)
_NAMES = {f.name for f in fields(Config)}


def coerce(key: str, raw: Any) -> Any:
    """Typed `--set KEY=VALUE` parsing. Unknown and derived keys fail loudly."""
    if key in DERIVED:
        raise ConfigError(f"{key} is derived — set PER_GPU_BATCH / EFFECTIVE_BATCH instead")
    if key not in _NAMES:
        raise ConfigError(f"unknown config key {key!r}")
    if not isinstance(raw, str):                      # already typed (JSON config file)
        return tuple(raw) if isinstance(raw, list) else raw

    hint = _HINTS[key]
    text = raw.strip()
    if get_origin(hint) in (Union, types.UnionType):
        if text.lower() in ("none", "null", ""):
            return None
        hint = next(a for a in get_args(hint) if a is not type(None))

    if hint is bool:
        low = text.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ConfigError(f"{key} is a bool, got {raw!r}")
    if hint is int:
        try:
            return int(text)
        except ValueError:
            raise ConfigError(f"{key} is an int, got {raw!r}") from None
    if hint is float:
        try:
            return float(text)
        except ValueError:
            raise ConfigError(f"{key} is a float, got {raw!r}") from None
    if get_origin(hint) is tuple:
        return tuple(json.loads(text))
    if hint is str:
        return text
    try:
        return json.loads(text)
    except Exception:
        return text


def _validate(c: Config) -> None:
    def bad(msg: str) -> None:
        raise ConfigError(msg)

    if c.MODE not in ("smoke", "full"):
        bad(f"MODE must be smoke|full, got {c.MODE!r}")
    if c.FEATURES_V2 != 8:
        bad("the v2 channel layout is fixed at 8 (x y yb dx dy pen gap valid); "
            "changing it means a new representation, not a config edit")
    if c.D_MODEL % c.N_HEADS:
        bad(f"D_MODEL ({c.D_MODEL}) must be divisible by N_HEADS ({c.N_HEADS})")
    if c.FRONTEND_STRIDE < 1 or c.FRONTEND_KERNEL < 1:
        bad("FRONTEND_KERNEL / FRONTEND_STRIDE must be >= 1")
    if c.PER_GPU_BATCH < 1 or c.EFFECTIVE_BATCH < 1:
        bad("PER_GPU_BATCH / EFFECTIVE_BATCH must be >= 1")
    if c.MAX_EPOCHS < 1:
        bad("MAX_EPOCHS must be >= 1")
    if c.MAX_POINTS < 2:
        bad("MAX_POINTS must be >= 2")
    if c.MAX_LABEL_TOKENS < 1 or c.MIN_TOKEN_COUNT < 1:
        bad("MAX_LABEL_TOKENS / MIN_TOKEN_COUNT must be >= 1")
    if c.HZ < 1:
        bad("HZ must be >= 1")
    if not 0.0 <= c.DROPOUT < 1.0:
        bad("DROPOUT must be in [0, 1)")
    for k in ("AUG_PROB", "AUG_ORDER_P", "AUG_DROP_MAX"):
        if not 0.0 <= getattr(c, k) <= 1.0:
            bad(f"{k} must be a probability in [0, 1]")
    if not 0.0 < c.DECODE_BLANK_THRESH <= 1.0:
        bad("DECODE_BLANK_THRESH must be in (0, 1]")
    if c.DECODE_GRAMMAR not in ("legacy", "v2"):
        bad("DECODE_GRAMMAR must be legacy|v2")
    if c.DECODE_BEAM < 1 or c.DECODE_MAX_DEPTH < 1:
        bad("DECODE_BEAM / DECODE_MAX_DEPTH must be >= 1")
    if c.CKPT_AVG_LAST < 0 or c.NUM_WORKERS < 0 or c.OVERSAMPLE_MAX_TIMES < 1:
        bad("CKPT_AVG_LAST >= 0, NUM_WORKERS >= 0, OVERSAMPLE_MAX_TIMES >= 1 required")
    if c.TIME_BUDGET_H <= 0 or c.SAVE_EVERY_MIN <= 0:
        bad("TIME_BUDGET_H / SAVE_EVERY_MIN must be > 0")
    if c.EVAL_SUBSET < 1 or c.TRAIN_EVAL_SUBSET < 1:
        bad("EVAL_SUBSET / TRAIN_EVAL_SUBSET must be >= 1")
    if c.ONNX_EVAL_SPLIT not in ("valid", "test"):
        bad("ONNX_EVAL_SPLIT must be valid|test")
    for k in ("TRAIN_LIMIT", "SYNTHETIC_LIMIT", "VALID_LIMIT", "TEST_LIMIT"):
        v = getattr(c, k)
        if v is not None and v < 1:
            bad(f"{k} must be >= 1 or None")
    if c.OVERSAMPLE_JSON is not None and not Path(c.OVERSAMPLE_JSON).is_file():
        bad(f"OVERSAMPLE_JSON not found: {c.OVERSAMPLE_JSON}")


#: The legacy `if CFG.SMOKE:` block, verbatim (ROOT moved to RunPaths.dataset_root).
#: One copy — the generated `_SMOKE_PRESET` duplicate and the seam are gone.
SMOKE_PRESET: dict[str, Any] = {
    "TRAIN_LIMIT": 400, "SYNTHETIC_LIMIT": 100, "VALID_LIMIT": 60, "TEST_LIMIT": 60,
    "D_MODEL": 64, "N_HEADS": 4, "N_LAYERS": 2, "D_FF": 128,
    "PER_GPU_BATCH": 8, "EFFECTIVE_BATCH": 16,
    "WARMUP_STEPS": 10, "CKPT_AVG_LAST": 2, "MAX_EPOCHS": 1, "TIME_BUDGET_H": 0.2,
    "NUM_WORKERS": 0, "MAX_POINTS": 400, "EVAL_SUBSET": 30, "TRAIN_EVAL_SUBSET": 30,
    "SAVE_EVERY_MIN": 0.05,
}

PRESETS: dict[str, dict[str, Any]] = {"full": {}, "smoke": SMOKE_PRESET}