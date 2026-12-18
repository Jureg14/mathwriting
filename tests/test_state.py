
from mathwriting_ctc.config import Config
from mathwriting_ctc.training.state import (
    TrainState,
    aligned_skip,
    epoch_steps,
    lr_schedule,
    prepare_eval_subsets,
)


def test_roundtrip_and_epoch_reset():
    st = TrainState(epoch=2, batch_idx=5, step=1234, best_cer=0.1, ep_skipped=3, ep_samples=99)
    st2 = TrainState.from_dict(st.to_dict())
    assert st2 == st
    nxt = st.start_epoch(3)
    assert (nxt.epoch, nxt.batch_idx, nxt.step, nxt.best_cer) == (3, 0, 1234, 0.1)
    assert nxt.ep_skipped == 0 and nxt.ep_samples == 0 and nxt.n_steps == 0


def test_aligned_skip_redoes_partial_groups():
    assert aligned_skip(5, 2) == 4
    assert aligned_skip(4, 2) == 4
    assert aligned_skip(7, 3) == 6
    assert aligned_skip(0, 2) == 0


def test_epoch_steps():
    micro, steps = epoch_steps(1000, 16, 2)
    assert micro == 63 and steps == 32                # ceil(63/2)
    assert epoch_steps(32, 16, 1) == (2, 2)


def test_lr_schedule_shape():
    f = lr_schedule(warmup_steps=10, total_steps=110)
    assert f(0) == 0.0
    assert abs(f(10) - 1.0) < 1e-12
    assert abs(f(110) - 0.05) < 1e-9
    assert f(200) == f(110)                            # floor holds past the end
    mid = f(60)
    assert f(30) > mid > f(90) > 0.05                  # monotone decay after warmup


def test_eval_subsets_are_seeded_sorted_and_disjoint_in_salt():
    cfg = Config.build("smoke", n_gpu=1)
    v1, t1, tag = prepare_eval_subsets(cfg, n_valid=60, n_human=400)
    v2, t2, tag2 = prepare_eval_subsets(cfg, n_valid=60, n_human=400)
    assert v1 == v2 and t1 == t2 and tag == tag2 == f"rand{len(v1)}"
    assert v1 == sorted(v1) and t1 == sorted(t1)
    assert len(v1) == min(cfg.EVAL_SUBSET, 60) and len(t1) == min(cfg.TRAIN_EVAL_SUBSET, 400)