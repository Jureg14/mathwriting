"""Dataset download & extraction — legacy §4, without the cwd assumption."""

from __future__ import annotations

import tarfile
import time
import urllib.request
from pathlib import Path

from ..config import Config
from ..paths import RunPaths

_SPLITS = ("train", "valid", "test", "synthetic", "symbols")


def _peek_root(archive: Path) -> str | None:
    """First top-level directory inside the tgz, or None if it can't be read.

    The archive path is shared by both modes (`data/mathwriting_data.tgz`), so a
    smoke run leaves the ~MB excerpt tgz there. Reusing it for a full run would
    extract `mathwriting-2024-excerpt` where `mathwriting-2024` was asked for —
    the mismatch that later shows up as 'no *.inkml files under .../train'.
    Callers therefore peek before trusting an on-disk archive.
    """
    try:
        with tarfile.open(archive) as tf:
            first = tf.next()
            return first.name.split("/")[0] if first is not None else None
    except (tarfile.TarError, OSError):
        return None


def download_and_extract(url: str, archive: Path, extract_to: Path,
                         expected: Path | None = None) -> Path:
    """Download (if needed) + extract; returns the dataset root directory.

    An existing archive is only trusted when its first top-level directory
    matches `expected`'s name — otherwise (smoke excerpt while this run needs
    `mathwriting-2024`, or an unreadable/truncated tgz) it is deleted and the
    URL is fetched again.
    """
    if expected is not None and expected.exists():
        print(f"Found existing dataset at {expected} — skipping download.")
        return expected
    extract_to.mkdir(parents=True, exist_ok=True)
    if archive.exists() and expected is not None:
        have = _peek_root(archive)
        if have != expected.name:
            size_mb = archive.stat().st_size / 1e6
            why = "is not a readable tgz" if have is None else f"holds '{have}'"
            print(f"note: {archive.name} on disk ({size_mb:.1f} MB) {why}, but this "
                  f"run needs '{expected.name}' — deleting it and re-downloading")
            archive.unlink()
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
        raise RuntimeError(
            f"extracted root {root} does not match the configured dataset root {expected} — "
            f"delete {archive} and re-run (it will then fetch the matching archive), or pass "
            f"`--dataset-root {root}` to score against the extraction that is on disk")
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