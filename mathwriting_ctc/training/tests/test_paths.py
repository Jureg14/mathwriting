import os
import time

import pytest

from mathwriting_ctc import paths as P
from mathwriting_ctc.config import Config


def test_local_layout_creates_nothing_and_never_chdirs(tmp_path):
    cwd = os.getcwd()
    cfg = Config.build("smoke")
    paths, cfg2, _ = P.resolve(cfg, run_dir=tmp_path / "runs" / "smoke",
                               data_dir=tmp_path / "data", platform="local")
    assert os.getcwd() == cwd                       # no os.chdir, ever
    assert not (tmp_path / "runs").exists()         # resolve is pure
    assert paths.ckpt_dir == tmp_path / "runs" / "smoke" / "checkpoints"
    assert paths.log_dir == paths.ckpt_dir / "logs"
    assert paths.dataset_root == tmp_path / "data" / "mathwriting-2024-excerpt"
    assert paths.vocab == paths.artifacts_dir / "vocab.json"
    assert cfg2 == cfg
    paths.ensure()
    assert paths.log_dir.is_dir() and paths.release_dir.is_dir()


def test_kaggle_splits_temp_from_working(tmp_path, monkeypatch):
    work, temp = tmp_path / "working", tmp_path / "temp"
    work.mkdir(); temp.mkdir()
    monkeypatch.setattr(P, "KAGGLE_WORK", work)
    monkeypatch.setattr(P, "KAGGLE_TEMP", temp)
    monkeypatch.setattr(P, "KAGGLE_INPUT", tmp_path / "input")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert P.detect_platform() == "kaggle"

    full = Config.build("full")
    paths, cfg, notes = P.resolve(full, platform="kaggle")
    assert paths.ckpt_dir == work / "checkpoints"
    assert paths.artifacts_dir == work / "artifacts"      # survives the commit
    assert paths.cache_dir == temp / "cache"              # rebuilt each session
    assert paths.dataset_root == temp / "mathwriting-2024"
    assert cfg.TIME_BUDGET_H == P.KAGGLE_TIME_BUDGET_H
    assert any("clamped" in n for n in notes)

    smoke = Config.build("smoke")
    sp, sc, _ = P.resolve(smoke, platform="kaggle")
    assert sp.ckpt_dir == work / "checkpoints_smoke"      # never resumed by the real run
    assert sp.cache_dir == temp / "cache_smoke"
    assert sc.TIME_BUDGET_H == smoke.TIME_BUDGET_H        # no clamp in smoke


def test_explicit_dataset_root_skips_the_download(tmp_path):
    paths, _, notes = P.resolve(Config.build("full"), platform="local",
                                run_dir=tmp_path / "r", dataset_root=tmp_path / "attached")
    assert paths.dataset_root == tmp_path / "attached"
    assert any("no download" in n for n in notes)


def _touch(p, mtime):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    os.utime(p, (mtime, mtime))


def test_adopt_kaggle_input_picks_newest_and_ignores_smoke(tmp_path, monkeypatch):
    work, inp = tmp_path / "working", tmp_path / "input"
    work.mkdir(); inp.mkdir()
    monkeypatch.setattr(P, "KAGGLE_WORK", work)
    monkeypatch.setattr(P, "KAGGLE_TEMP", tmp_path / "temp")
    monkeypatch.setattr(P, "KAGGLE_INPUT", inp)

    now = time.time()
    _touch(inp / "old" / "checkpoints" / "ckpt_last.pt", now - 100)
    _touch(inp / "new" / "checkpoints" / "ckpt_last.pt", now)
    _touch(inp / "new" / "checkpoints" / "ckpt_prev.pt", now)
    _touch(inp / "tiny" / "checkpoints_smoke" / "ckpt_last.pt", now + 100)
    (inp / "new" / "checkpoints" / "logs").mkdir()
    (inp / "new" / "checkpoints" / "logs" / "training_history.csv").write_text("epoch\n",
                                                                                  encoding="utf-8")

    paths, _, _ = P.resolve(Config.build("full"), platform="kaggle")
    msg = P.adopt_kaggle_input(paths)
    assert msg and "new" in msg
    assert (paths.ckpt_dir / "ckpt_last.pt").exists()
    assert (paths.ckpt_dir / "ckpt_prev.pt").exists()
    assert (paths.log_dir / "training_history.csv").exists()
    assert P.adopt_kaggle_input(paths) is None            # idempotent


def test_smoke_never_adopts_a_full_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "KAGGLE_WORK", tmp_path / "w")
    monkeypatch.setattr(P, "KAGGLE_INPUT", tmp_path / "i")
    (tmp_path / "w").mkdir(); (tmp_path / "i").mkdir()
    paths, _, _ = P.resolve(Config.build("smoke"), platform="kaggle")
    assert P.adopt_kaggle_input(paths) is None


def test_adopt_note_includes_the_recorded_recipe(tmp_path, monkeypatch):
    """The mismatch that bit the Kaggle run must be visible in the adoption log line:
    a defaults-recipe ckpt_last.pt reads back as 'recorded recipe: LR=0.0004, ...'."""
    torch = pytest.importorskip("torch")
    work, inp = tmp_path / "working", tmp_path / "input"
    work.mkdir(); inp.mkdir()
    monkeypatch.setattr(P, "KAGGLE_WORK", work)
    monkeypatch.setattr(P, "KAGGLE_TEMP", tmp_path / "temp")
    monkeypatch.setattr(P, "KAGGLE_INPUT", inp)
    src = inp / "v1" / "checkpoints"
    src.mkdir(parents=True)
    torch.save({"schema": 2, "git": "abc1234",
                "config": {"LR": 4e-4, "EFFECTIVE_BATCH": 32, "MAX_EPOCHS": 8},
                "state": {"epoch": 7, "batch_idx": 0, "step": 999}, "model": {}},
               src / "ckpt_last.pt")
    paths, _, _ = P.resolve(Config.build("full"), platform="kaggle")
    msg = P.adopt_kaggle_input(paths)
    assert msg and "adopted 1 checkpoint file(s)" in msg
    assert "recorded recipe: LR=0.0004, EFFECTIVE_BATCH=32, MAX_EPOCHS=8" in msg
    assert "epoch 7" in msg and "code abc1234" in msg


def test_adopt_note_survives_an_unreadable_checkpoint(tmp_path, monkeypatch):
    # torch present but ckpt_last.pt is garbage -> plain note, no crash
    pytest.importorskip("torch")
    work, inp = tmp_path / "working", tmp_path / "input"
    work.mkdir(); inp.mkdir()
    monkeypatch.setattr(P, "KAGGLE_WORK", work)
    monkeypatch.setattr(P, "KAGGLE_TEMP", tmp_path / "temp")
    monkeypatch.setattr(P, "KAGGLE_INPUT", inp)
    _touch(inp / "v1" / "checkpoints" / "ckpt_last.pt", time.time())
    paths, _, _ = P.resolve(Config.build("full"), platform="kaggle")
    msg = P.adopt_kaggle_input(paths)
    assert msg and "recorded recipe" not in msg


def test_detect_platform_survives_a_missing_google_package(tmp_path, monkeypatch):
    """find_spec("google.colab") RAISES when the parent `google` package is absent —
    which used to crash every CLI invocation on a clean local machine."""
    import importlib.util

    def boom(name, *a, **k):
        if name == "google.colab":
            raise ModuleNotFoundError("No module named 'google'")
        return None

    monkeypatch.setattr(importlib.util, "find_spec", boom)
    monkeypatch.setattr(P, "KAGGLE_WORK", tmp_path / "missing")   # not created -> not kaggle
    assert P.detect_platform() == "local"