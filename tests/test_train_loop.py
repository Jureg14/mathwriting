"""Tiny end-to-end training on CPU: fresh run -> artifacts -> resume -> no-op."""

import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.dataset import InkDataset
from mathwriting_ctc.paths import resolve
from mathwriting_ctc.training import checkpoint as cp
from mathwriting_ctc.training.loop import train

VOCAB = ["<blank>", "<unk>", "x", "1", "{", "}"]
ID2TOK = {i: t for i, t in enumerate(VOCAB)}


def _cfg():
    return Config.build("smoke", [
        ("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"), ("D_FF", "64"),
        ("MAX_EPOCHS", "1"), ("EVAL_SUBSET", "4"), ("TRAIN_EVAL_SUBSET", "4"),
        ("SAVE_EVERY_MIN", "60"), ("NUM_WORKERS", "0"), ("AUG", "false"),
        ("MULTI_GPU", "false"), ("TIME_BUDGET_H", "1"),
    ], n_gpu=1)


_RNG0 = np.random.default_rng(0)


def _datasets(rng=_RNG0):
    n, labels = 24, [["x", "1"], ["{", "}"], ["x"], ["1", "x"]]
    ids = [[VOCAB.index(t) for t in l] for l in labels]
    lens = [int(rng.integers(24, 40)) for _ in range(n)]
    flat = rng.standard_normal((sum(lens), 8)).astype(np.float16)
    flat[:, 7] = 1.0
    train_ds = InkDataset(flat, labels * (n // 4), ids * (n // 4), lens)
    valid_ds = InkDataset(flat[:sum(lens[:8])], (labels * 2)[:8], (ids * 2)[:8], lens[:8])
    return train_ds, valid_ds


def test_fresh_run_writes_artifacts_then_resume_is_a_noop(tmp_path):
    cfg = _cfg()
    paths, cfg, _ = resolve(cfg, run_dir=tmp_path / "run", data_dir=tmp_path / "data",
                            platform="local")
    paths.ensure()
    train_ds, valid_ds = _datasets()
    from mathwriting_ctc.model import CTCTransformer
    model = CTCTransformer(cfg, len(VOCAB))

    r1 = train(model, cfg, paths, train_ds, valid_ds, train_ds,
               n_human=len(train_ds), vocab=VOCAB, id2tok=ID2TOK)
    assert r1.reason == "complete" and r1.state.epoch == 1
    assert (paths.ckpt_dir / cp.LAST).exists() and (paths.ckpt_dir / cp.BEST).exists()
    assert (paths.ckpt_dir / "ckpt_ep000.pt").exists()
    hist = list(csv.DictReader((paths.log_dir / "training_history.csv").open()))
    assert len(hist) == 1 and hist[0]["epoch"] == "0"
    n_steps = r1.state.step
    assert n_steps > 0

    r2 = train(CTCTransformer(cfg, len(VOCAB)), cfg, paths, train_ds, valid_ds, train_ds,
               n_human=len(train_ds), vocab=VOCAB, id2tok=ID2TOK)
    assert r2.reason == "complete"
    assert r2.state.step == n_steps                    # nothing new trained
    assert len(list(csv.DictReader((paths.log_dir / "training_history.csv").open()))) == 1


def test_stopflag_and_budget_helpers_exist():
    from mathwriting_ctc.training.loop import StopFlag, _AmpForward
    with StopFlag() as s:
        assert s.requested is False
    m = _AmpForward(torch.nn.Linear(2, 2), False)
    assert m(torch.zeros(1, 2)).shape == (1, 2)