"""Where everything lives. Replaces notebook §3 — without `os.chdir`.

Every path is absolute and derived once; nothing mutates process state. Kaggle
keeps its split layout: throw-away data on /kaggle/temp, everything worth
committing on /kaggle/working.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .config import Config

KAGGLE_WORK = Path("/kaggle/working")
KAGGLE_TEMP = Path("/kaggle/temp")
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_TIME_BUDGET_H = 8.5   # download+parse ~0.5 h + training + eval/export/report ~0.5 h < 12 h
COLAB_DRIVE = Path("/content/drive/MyDrive")


def detect_platform() -> str:
    if KAGGLE_WORK.exists() and ("KAGGLE_KERNEL_RUN_TYPE" in os.environ or KAGGLE_INPUT.exists()):
        return "kaggle"
    try:
        # find_spec("google.colab") raises ModuleNotFoundError (not None) when the parent
        # `google` package is absent — the common case on a clean local machine.
        colab = importlib.util.find_spec("google.colab") is not None
    except ImportError:
        colab = False
    if colab:
        return "colab"
    return "local"


@dataclass(frozen=True)
class RunPaths:
    platform: str
    mode: str
    data_dir: Path          # archive + extracted dataset (throw-away on Kaggle)
    dataset_root: Path
    archive: Path
    cache_dir: Path
    ckpt_dir: Path
    log_dir: Path
    artifacts_dir: Path     # onnx, vocab, emitted JS, parity fixtures — worth keeping
    release_dir: Path

    @property
    def vocab(self) -> Path:
        return self.artifacts_dir / "vocab.json"

    @property
    def parity_dir(self) -> Path:
        return self.artifacts_dir / "parity"

    def ensure(self) -> RunPaths:
        for d in (self.data_dir, self.cache_dir, self.ckpt_dir, self.log_dir,
                  self.artifacts_dir, self.release_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def as_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in asdict(self).items()}


def resolve(
    cfg: Config,
    *,
    run_dir: Path | None = None,
    data_dir: Path | None = None,
    dataset_root: Path | None = None,
    platform: str | None = None,
) -> tuple[RunPaths, Config, list[str]]:
    """Pure: computes locations and platform policy, creates nothing.

    Returns (paths, possibly-adjusted config, human-readable notes).
    `dataset_root` may point at an existing extraction or an attached Kaggle
    dataset, which skips the download entirely.
    """
    plat = platform or detect_platform()
    notes: list[str] = []
    suffix = "_smoke" if cfg.smoke else ""

    if plat == "kaggle":
        data = (data_dir or KAGGLE_TEMP).resolve()
        ckpt = (KAGGLE_WORK / f"checkpoints{suffix}").resolve()
        paths = RunPaths(
            platform=plat, mode=cfg.MODE,
            data_dir=data,
            dataset_root=(dataset_root or data / cfg.dataset_name).resolve(),
            archive=data / "mathwriting_data.tgz",
            cache_dir=(data / f"cache{suffix}").resolve(),
            ckpt_dir=ckpt,
            log_dir=ckpt / "logs",
            artifacts_dir=(KAGGLE_WORK / f"artifacts{suffix}").resolve(),
            release_dir=ckpt / "hf_release",
        )
        if not cfg.smoke and cfg.TIME_BUDGET_H > KAGGLE_TIME_BUDGET_H:
            cfg = replace(cfg, TIME_BUDGET_H=KAGGLE_TIME_BUDGET_H)
            notes.append(f"time budget clamped to {KAGGLE_TIME_BUDGET_H} h so the whole "
                         "commit finishes inside Kaggle's 12 h limit")
        if cfg.USE_DRIVE:
            notes.append("USE_DRIVE is a Colab flag and is ignored on Kaggle")

    elif plat == "colab" and cfg.USE_DRIVE:
        base = (COLAB_DRIVE / f"mathwriting_ctc{suffix}").resolve()
        data = (data_dir or Path("/content/data")).resolve()
        paths = RunPaths(
            platform=plat, mode=cfg.MODE,
            data_dir=data,
            dataset_root=(dataset_root or data / cfg.dataset_name).resolve(),
            archive=data / "mathwriting_data.tgz",
            cache_dir=base / "cache",          # persists with the checkpoints, as before
            ckpt_dir=base,
            log_dir=base / "logs",
            artifacts_dir=base / "artifacts",
            release_dir=base / "hf_release",
        )
        notes.append("checkpoints/cache/artifacts on Google Drive; dataset stays on local disk")

    else:
        run = (run_dir or Path("runs") / cfg.MODE).resolve()
        data = (data_dir or Path("data")).resolve()   # shared: the 2.9 GB download is mode-independent
        paths = RunPaths(
            platform=plat, mode=cfg.MODE,
            data_dir=data,
            dataset_root=(dataset_root or data / cfg.dataset_name).resolve(),
            archive=data / "mathwriting_data.tgz",
            cache_dir=data / "cache",                 # cache tags already encode mode-specific params
            ckpt_dir=run / "checkpoints",
            log_dir=run / "checkpoints" / "logs",
            artifacts_dir=run / "artifacts",
            release_dir=run / "hf_release",
        )
        if plat == "colab":
            notes.append("Colab with USE_DRIVE=False: artifacts live on ephemeral disk")

    if dataset_root is not None:
        notes.append(f"using the supplied dataset root {paths.dataset_root} (no download)")
    return paths, cfg, notes


def _ckpt_recipe_note(path: Path) -> str | None:
    """One-line summary of the recipe recorded inside ckpt_last.pt, or None.

    torch is imported lazily (paths.py stays light); any read failure degrades to a
    plain note. Surfacing the RECORDED recipe here means a recipe mismatch is visible
    in the very log line that adopted the files - not minutes later inside train.
    """
    try:
        import torch
    except ImportError:
        return None
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck.get("config") or {}
        st = ck.get("state") or {}
        bits = [f"{k}={c[k]}" for k in ("LR", "EFFECTIVE_BATCH", "MAX_EPOCHS") if k in c]
        if st.get("epoch") is not None:
            bits.append(f"epoch {st['epoch']}")
        if ck.get("git"):
            bits.append(f"code {ck['git']}")
        return "recorded recipe: " + ", ".join(bits) if bits else None
    except Exception:                                            # noqa: BLE001
        return None


def adopt_kaggle_input(paths: RunPaths) -> str | None:
    """Continue from a previous version's output attached as a Kaggle input.

    Add data -> Notebook Output -> pick the earlier version. Explicit call, never
    import-time. Returns a description of what was adopted, or None.
    """
    if paths.platform != "kaggle" or paths.mode == "smoke":
        return None
    if (paths.ckpt_dir / "ckpt_last.pt").exists():
        return None

    hits: list[Path] = []
    for depth in range(1, 5):
        for name in ("ckpt_last.pt", "ckpt_prev.pt"):
            pattern = "/".join(["*"] * depth + [name])
            hits += [p.parent for p in KAGGLE_INPUT.glob(pattern) if "_smoke" not in str(p)]
    if not hits:
        return None

    src = max(hits, key=lambda d: max(f.stat().st_mtime for f in d.glob("ckpt_*.pt")))
    paths.ensure()
    copied = 0
    for f in src.glob("ckpt_*.pt"):
        dst = paths.ckpt_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
            copied += 1
    if (src / "logs").is_dir():
        shutil.copytree(src / "logs", paths.log_dir, dirs_exist_ok=True)
    note = f"adopted {copied} checkpoint file(s) from {src}"
    recipe = _ckpt_recipe_note(paths.ckpt_dir / "ckpt_last.pt")
    return f"{note} ({recipe})" if recipe else note