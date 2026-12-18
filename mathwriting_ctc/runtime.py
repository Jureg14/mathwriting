"""Environment probing, preflight checks and run provenance.

torch is imported lazily inside functions: `import mathwriting_ctc` must stay
cheap and side-effect free, and the config tests must run without torch.
"""

from __future__ import annotations

import os
import platform as _platform
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .config import Config
from .paths import RunPaths

MIN_TORCH_FOR_EXPORT = (2, 6)


# --------------------------------------------------------------------------- probing
def torch_module():
    try:
        import torch
        return torch
    except ImportError:
        return None


def gpu_count() -> int:
    torch = torch_module()
    if torch is None or not torch.cuda.is_available():
        return 0
    return torch.cuda.device_count()


def probe_gpus(n: int) -> list[str]:
    """Actually run a fp16 matmul on every GPU DataParallel would use.

    Some torch builds do not support every accelerator Kaggle offers (P100).
    """
    torch = torch_module()
    errors: list[str] = []
    if torch is None:
        return ["torch is not installed"]
    for i in range(max(1, n)):
        try:
            t = torch.randn(64, 64, device=f"cuda:{i}")
            with torch.autocast("cuda", dtype=torch.float16):
                (t @ t).sum().item()
        except Exception as e:                                   # noqa: BLE001
            errors.append(f"cuda:{i}: {e}")
    return errors


def internet_ok(url: str, timeout: int = 20) -> tuple[bool, str]:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout).close()
        return True, "reachable"
    except Exception as e:                                       # noqa: BLE001
        return False, str(e)


def node_path() -> str | None:
    return shutil.which("node")


def code_version() -> str:
    """git sha of the checkout this package lives in, or 'unknown'. Never raises."""
    root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=5)
        return sha.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:                                            # noqa: BLE001
        return "unknown"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return _platform.processor() or _platform.machine()


def environment(paths: RunPaths | None = None) -> dict:
    """Recorded in checkpoints and metrics.json so a number can always be traced."""
    env: dict = {
        "package": __version__,
        "code_version": code_version(),
        "python": _platform.python_version(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "platform": paths.platform if paths else _platform.system(),
    }
    torch = torch_module()
    env["torch"] = torch.__version__ if torch else None
    if torch is not None and torch.cuda.is_available():
        env["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    else:
        env["gpu"] = []
    for name in ("numpy", "onnx", "onnxruntime", "jiwer"):
        try:
            env[name] = __import__(name).__version__
        except Exception:                                        # noqa: BLE001
            env[name] = None
    return env


# --------------------------------------------------------------------------- preflight
@dataclass
class Check:
    name: str
    status: str            # ok | warn | fail
    detail: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append(Check(name, status, detail))

    @property
    def ok(self) -> bool:
        return all(c.status != "fail" for c in self.checks)

    def render(self) -> str:
        mark = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
        return "\n".join(f"[{mark[c.status]}] {c.name:<22} {c.detail}" for c in self.checks)


def preflight(cfg: Config, paths: RunPaths, *, skip_internet: bool = False) -> Report:
    r = Report()
    r.add("platform", "ok", f"{paths.platform} | mode {cfg.MODE}")
    r.add("paths", "ok", f"ckpt {paths.ckpt_dir} | data {paths.data_dir}")
    r.add("code version", "ok", code_version())

    torch = torch_module()
    if torch is None:
        r.add("torch", "fail", "not installed — pip install -e '.[train]' "
                               "(Kaggle/Colab provide it in the image)")
    else:
        ver = tuple(int(x) for x in torch.__version__.split(".")[:2])
        r.add("torch", "ok", torch.__version__)
        if ver < MIN_TORCH_FOR_EXPORT:
            r.add("onnx exporter", "warn",
                  f"torch {torch.__version__} has no dynamo exporter; the export stage needs "
                  f">= {'.'.join(map(str, MIN_TORCH_FOR_EXPORT))} (the TorchScript tracer bakes "
                  "in the trace-time length and breaks in the browser)")
        else:
            r.add("onnx exporter", "ok", "dynamo available")

    if skip_internet:
        r.add("internet", "ok", "skipped")
    elif paths.dataset_root.exists():
        r.add("internet", "ok", f"dataset already present at {paths.dataset_root}")
    else:
        ok, detail = internet_ok(cfg.data_url)
        r.add("internet", "ok" if ok else "fail",
              detail if ok else
              f"cannot reach the dataset host ({detail}). On Kaggle: Settings -> Internet -> On "
              "(requires a phone-verified account), or attach the dataset as an input and pass "
              "--dataset-root.")

    n = gpu_count()
    if n == 0:
        r.add("gpu", "warn" if cfg.smoke else "fail",
              "no GPU — fine for smoke; the full run would take days on CPU. "
              "Kaggle: Session options -> Accelerator -> GPU T4 x2")
    else:
        errors = probe_gpus(cfg.N_GPU if cfg.MULTI_GPU else 1)
        if errors:
            r.add("gpu", "fail", "; ".join(errors) +
                  " -> choose 'GPU T4 x2' under Session options and restart")
        else:
            names = ", ".join(torch.cuda.get_device_name(i) for i in range(n))
            r.add("gpu", "ok", f"{names} (x{n})")
            if "P100" in names:
                r.add("gpu note", "warn", "P100 has no tensor cores; fp16 gains little, T4 is faster")
            if n > 1 and not cfg.MULTI_GPU:
                r.add("gpu note", "warn", "MULTI_GPU=False: only GPU 0 is used, the rest idle")

    r.add("batching", "ok",
          f"{cfg.BATCH_SIZE} x {cfg.GRAD_ACCUM} = effective {cfg.EFFECTIVE_BATCH} "
          f"on {cfg.N_GPU} GPU(s)")
    r.add("time budget", "ok", f"{cfg.TIME_BUDGET_H} h")
    r.add("node", "ok" if node_path() else "warn",
          node_path() or "not found — the parity gates cannot run, and release will refuse")

    free_gb = shutil.disk_usage(paths.data_dir if paths.data_dir.exists() else Path(".")).free / 1e9
    need = 1.0 if cfg.smoke else 12.0
    r.add("disk", "ok" if free_gb >= need else "warn",
          f"{free_gb:.1f} GB free on {paths.data_dir} (want ~{need:.0f} GB)")
    return r