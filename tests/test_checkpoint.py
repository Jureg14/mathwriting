import pytest

torch = pytest.importorskip("torch")

from mathwriting_ctc.config import Config
from mathwriting_ctc.training import checkpoint as cp
from mathwriting_ctc.training.state import TrainState

VOCAB = ["<blank>", "<unk>", "x", "y"]


@pytest.fixture()
def rig(tmp_path):
    cfg = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                 ("D_FF", "64")], n_gpu=1)
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return cfg, model, opt, sched, scaler, tmp_path


def _save(rig, state, history=(("row"),), vocab=VOCAB):
    cfg, model, opt, sched, scaler, d = rig
    cp.save_checkpoint(model, opt, sched, scaler, state, cfg=cfg, vocab=list(vocab),
                       history=list(history), ckpt_dir=d)


def _save_under(rig, state, cfg, vocab=VOCAB):
    """Save with an arbitrary recipe in the payload (model size is irrelevant here)."""
    _, model, opt, sched, scaler, d = rig
    cp.save_checkpoint(model, opt, sched, scaler, state, cfg=cfg, vocab=list(vocab),
                       history=[], ckpt_dir=d)


def test_save_and_resume_roundtrip(rig):
    st = TrainState(epoch=1, batch_idx=3, step=42, best_cer=0.25, eval_tag="rand30")
    _save(rig, st)
    assert (rig[5] / cp.LAST).exists()
    _save(rig, TrainState(epoch=2, step=84))
    assert (rig[5] / cp.PREV).exists()                  # rotation on second save

    cfg, model, opt, sched, scaler, d = rig
    model2 = torch.nn.Linear(4, 4)
    out = cp.try_resume(model2, opt, sched, scaler, d, VOCAB, cfg)
    assert out is not None
    st2, hist, src = out
    assert (st2.epoch, st2.step, src) == (2, 84, cp.LAST)
    assert hist == ["row"]


def test_pre_v2_checkpoint_is_refused_with_the_clean_break_message(rig, tmp_path):
    torch.save({"model": {}, "epoch": 1, "vocab": VOCAB}, tmp_path / "other.pt")
    p = rig[5] / cp.LAST
    torch.save({"schema": 1, "model": rig[1].state_dict(), "vocab": VOCAB}, p)
    cfg, model, opt, sched, scaler, d = rig
    with pytest.raises(RuntimeError, match="pre-v2 .* clean break"):
        cp.try_resume(model, opt, sched, scaler, d, VOCAB, cfg)


def test_vocab_mismatch_is_refused(rig):
    _save(rig, TrainState(), vocab=["<blank>", "<unk>", "q"])
    cfg, model, opt, sched, scaler, d = rig
    with pytest.raises(RuntimeError, match="vocab differs"):
        cp.try_resume(model, opt, sched, scaler, d, VOCAB, cfg)


def test_recipe_drift_is_refused_unless_forced(rig):
    cfg, model, opt, sched, scaler, d = rig
    _save(rig, TrainState())
    other = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                   ("D_FF", "64"), ("LR", "1e-3")], n_gpu=1)
    with pytest.raises(RuntimeError, match="different settings"):
        cp.try_resume(torch.nn.Linear(4, 4), opt, sched, scaler, d, VOCAB, other)
    forced = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                    ("D_FF", "64"), ("LR", "1e-3"), ("FORCE_RESUME", "true")],
                          n_gpu=1)
    assert cp.try_resume(torch.nn.Linear(4, 4), opt, sched, scaler, d, VOCAB, forced) is not None


def test_mid_epoch_batch_split_change_is_refused(rig):
    cfg, model, opt, sched, scaler, d = rig
    _save(rig, TrainState(epoch=0, batch_idx=5))
    other = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                   ("D_FF", "64"), ("PER_GPU_BATCH", "4")], n_gpu=1)
    with pytest.raises(RuntimeError, match="middle of epoch"):
        cp.try_resume(torch.nn.Linear(4, 4), opt, sched, scaler, d, VOCAB, other)
    # ...but at an epoch boundary the same change is fine
    _save(rig, TrainState(epoch=1, batch_idx=0))
    assert cp.try_resume(torch.nn.Linear(4, 4), opt, sched, scaler, d, VOCAB, other) is not None


def test_snapshot_retention_and_averaging(rig):
    cfg, model, *_ , d = rig
    with torch.no_grad():
        model.weight.fill_(2.0)
    cp.save_epoch_snapshot(model, 0, d, keep=2)
    with torch.no_grad():
        model.weight.fill_(4.0)
    cp.save_epoch_snapshot(model, 1, d, keep=2)
    with torch.no_grad():
        model.weight.fill_(6.0)
    cp.save_epoch_snapshot(model, 2, d, keep=2)
    snaps = cp.snapshot_files(d)
    assert [p.name for p in snaps] == ["ckpt_ep001.pt", "ckpt_ep002.pt"]   # epoch 0 pruned
    avg = cp.average_state_dicts(snaps)
    assert float(avg["weight"].mean()) == pytest.approx(5.0)                # (4 + 6) / 2


# --------------------------------------------------------------------- inspection
def test_the_reported_kaggle_mismatch_names_the_recorded_recipe(rig):
    """The failure from the Kaggle log: a checkpoint saved under the package defaults
    (LR=4e-4, EFFECTIVE_BATCH=32) meets a run launched with --set LR=1e-3
    EFFECTIVE_BATCH=256 MAX_EPOCHS=32 on two GPUs."""
    cfg, model, opt, sched, scaler, d = rig
    old_run = Config.build("full")                       # defaults: LR 4e-4, EFFECTIVE_BATCH 32
    _save_under(rig, TrainState(epoch=7, batch_idx=0, step=10_000, best_cer=0.2), old_run)
    new_run = Config.build("full", [("MAX_EPOCHS", "32"), ("EFFECTIVE_BATCH", "256"),
                                    ("LR", "1e-3")], n_gpu=2)
    assert new_run.BATCH_SIZE == 32 and new_run.GRAD_ACCUM == 8      # ~16 samples per GPU
    with pytest.raises(RuntimeError, match="different settings") as ei:
        cp.try_resume(torch.nn.Linear(4, 4), opt, sched, scaler, d, VOCAB, new_run)
    msg = str(ei.value)
    assert "'LR': (0.0004, 0.001)" in msg and "'EFFECTIVE_BATCH': (32, 256)" in msg
    assert "ckpts" in msg                                            # points at the inspector
    # recipe_diff is the single comparison the error, preflight and ckpts all share
    ck = torch.load(d / cp.LAST, map_location="cpu", weights_only=False)
    assert cp.recipe_diff(ck, new_run) == {"LR": (0.0004, 0.001), "EFFECTIVE_BATCH": (32, 256)}
    lines = "\n".join(cp.describe_checkpoints(d, new_run))
    assert "INCOMPATIBLE" in lines and "epoch 7" in lines


def test_resume_check_mirrors_try_resume_verdicts(rig):
    cfg, model, opt, sched, scaler, d = rig
    assert cp.resume_check(d, cfg) == ("ok", "no ckpt_last.pt - train starts fresh")
    _save(rig, TrainState(epoch=0, batch_idx=0))
    status, detail = cp.resume_check(d, cfg)
    assert status == "ok" and "epoch 0" in detail
    # recipe drift -> fail with the offending keys, unless FORCE_RESUME is set
    other = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                   ("D_FF", "64"), ("LR", "1e-3")], n_gpu=1)
    status, detail = cp.resume_check(d, other)
    assert status == "fail" and "recipe mismatch" in detail and "'LR'" in detail
    forced = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                    ("D_FF", "64"), ("LR", "1e-3"), ("FORCE_RESUME", "true")],
                          n_gpu=1)
    status, detail = cp.resume_check(d, forced)
    assert status == "warn" and "FORCE_RESUME" in detail
    # a finished checkpoint would silently skip -> warn
    _save(rig, TrainState(epoch=cfg.MAX_EPOCHS, batch_idx=0))
    status, detail = cp.resume_check(d, cfg)
    assert status == "warn" and "skip training entirely" in detail


def test_describe_checkpoints_labels_every_file_kind(rig):
    cfg, model, opt, sched, scaler, d = rig
    _save(rig, TrainState(epoch=1, batch_idx=0))
    cp.save_epoch_snapshot(model, 3, d, keep=2)
    torch.save({"model": {}, "epoch": 1, "vocab": VOCAB}, d / "ckpt_monolith.pt")
    torch.save({"oops": 1}, d / "ckpt_junk.pt")

    lines = {ln.split(":")[0]: ln for ln in cp.describe_checkpoints(d, cfg)}
    assert "matches the current recipe" in lines["ckpt_last.pt"]
    assert "epoch snapshot" in lines["ckpt_ep003.pt"]
    assert "monolith" in lines["ckpt_monolith.pt"] and "refuses" in lines["ckpt_monolith.pt"]
    assert "not a checkpoint" in lines["ckpt_junk.pt"]

    # single-file mode and a foreign recipe both work
    (one,) = cp.describe_checkpoints(d / cp.LAST, cfg)
    assert "ckpt_last.pt" in one and "matches" in one
    other = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"), ("N_LAYERS", "1"),
                                   ("D_FF", "64"), ("LR", "1e-3")], n_gpu=1)
    (line,) = cp.describe_checkpoints(d / cp.LAST, other)
    assert "INCOMPATIBLE" in line and "'LR': (0.0004, 0.001)" in line