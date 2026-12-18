"""download_and_extract: the archive path (data/mathwriting_data.tgz) is shared by
both modes, so an archive left by a smoke run (the excerpt) must NEVER satisfy a
full run — it has to be detected and re-fetched. Regression for the local failure
'note: extracted root .../mathwriting-2024-excerpt differs from the configured
.../mathwriting-2024' followed by '[train] no *.inkml files under ...'."""

import tarfile
import urllib.request
from pathlib import Path

from mathwriting_ctc.data.download import download_and_extract, split_counts

FULL, EXCERPT = "mathwriting-2024", "mathwriting-2024-excerpt"


def _make_tgz(out: Path, root_name: str, n_train: int = 2) -> None:
    src = out.parent / f"_{root_name}_src"
    (src / "train").mkdir(parents=True, exist_ok=True)
    for i in range(n_train):
        (src / "train" / f"train_{i}.inkml").write_text("<inkml/>", encoding="utf-8")
    with tarfile.open(out, "w:gz") as tf:
        tf.add(src, arcname=root_name)


def _spy_downloader(calls: list, root_name: str):
    def fake_urlretrieve(url, dest):
        calls.append(url)
        _make_tgz(Path(dest), root_name)
    return fake_urlretrieve


def _layout(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    return data, data / "mathwriting_data.tgz", data / FULL


def test_excerpt_archive_is_replaced_for_a_full_run(tmp_path, monkeypatch):
    data, archive, expected = _layout(tmp_path)
    _make_tgz(archive, EXCERPT)                       # left behind by `smoke`
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlretrieve",
                        _spy_downloader(calls, FULL))
    root = download_and_extract("http://example/full.tgz", archive, data,
                                expected=expected)
    assert root == expected
    assert calls == ["http://example/full.tgz"]       # the stale archive was re-fetched
    assert split_counts(root)["train"] == 2
    assert split_counts(root)["test"] == 0            # the excerpt tree was not extracted


def test_matching_archive_is_reused_without_download(tmp_path, monkeypatch):
    data, archive, expected = _layout(tmp_path)
    _make_tgz(archive, FULL)
    def no_download(url, dest):
        raise AssertionError("download attempted although the archive matches the mode")
    monkeypatch.setattr(urllib.request, "urlretrieve", no_download)
    root = download_and_extract("http://example/full.tgz", archive, data,
                                expected=expected)
    assert root == expected and split_counts(root)["train"] == 2


def test_existing_dataset_root_short_circuits_everything(tmp_path, monkeypatch):
    data, archive, expected = _layout(tmp_path)
    (expected / "train").mkdir(parents=True)
    (expected / "train" / "x.inkml").write_text("<inkml/>", encoding="utf-8")
    def no_download(url, dest):
        raise AssertionError("download attempted although the dataset root exists")
    monkeypatch.setattr(urllib.request, "urlretrieve", no_download)
    assert download_and_extract("http://example/full.tgz", archive, data,
                                expected=expected) == expected
    assert not archive.exists()                       # untouched, nothing fetched


def test_corrupt_archive_is_redownloaded(tmp_path, monkeypatch):
    data, archive, expected = _layout(tmp_path)
    archive.write_bytes(b"this is not a tgz")
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlretrieve",
                        _spy_downloader(calls, FULL))
    root = download_and_extract("http://example/full.tgz", archive, data,
                                expected=expected)
    assert root == expected and calls and split_counts(root)["train"] == 2


def test_without_expected_keeps_legacy_behaviour(tmp_path, monkeypatch):
    # expected=None (never the case via ensure_dataset, kept for compatibility):
    # extract whatever the archive holds, no root validation
    data, archive, expected = _layout(tmp_path)
    _make_tgz(archive, EXCERPT)
    def no_download(url, dest):
        raise AssertionError("download attempted although an archive exists")
    monkeypatch.setattr(urllib.request, "urlretrieve", no_download)
    root = download_and_extract("http://example/full.tgz", archive, data,
                                expected=None)
    assert root.name == EXCERPT and split_counts(root)["train"] == 2
