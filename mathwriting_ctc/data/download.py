"""Dataset download & extraction — legacy §4, without the cwd assumption."""

from __future__ import annotations

import tarfile
import time
import urllib.request
from pathlib import Path

from ..config import Config
from ..paths import RunPaths

_SPLITS = ("train", "valid", "test", "synthetic", "symbols")


def download_and_extract(url: str, archive: Path, extract_to: Path,
                         expected: Path | None = None) -> Path:
    """Download (if needed) + extract; returns the dataset root directory."""
    if expected is not None and expected.exists():
        print(f"Found existing dataset at {expected} — skipping download.")
        return expected
    extract_to.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {url} ...")
        t0 = time.time()
        urllib.request.urlretrieve(url, archive)
        print(f"  done in {time.time() - t0:.0f}s ({archive.stat().st_size / 1e9:.2f} GB)")
    with tarfile.open(archive) as tf:
        first = tf.next().name.split("/")[0]
        try:
            tf.extractall(extract_to, filter="data")
        except TypeError:                                    # Python < 3.12
            tf.extractall(extract_to)
    root = extract_to / first
    if expected is not None and root.resolve() != expected.resolve():
        print(f"note: extracted root {root} differs from the configured {expected}")
    return root


def ensure_dataset(cfg: Config, paths: RunPaths) -> Path:
    return download_and_extract(cfg.data_url, paths.archive, paths.data_dir,
                                expected=paths.dataset_root)


def split_counts(root: Path) -> dict[str, int]:
    out = {}
    for split in _SPLITS:
        d = root / split
        out[split] = len(list(d.glob("*.inkml"))) if d.exists() else 0
    return out