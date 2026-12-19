"""`history` stage: parse training_history.csv, fork decision from the slope.

Pure CSV + arithmetic — no torch, no model, so these tests run anywhere.
"""

import pytest

from mathwriting_ctc.stages.history import read_history, verdict


def _write_history(tmp_path, rows, name="training_history.csv"):
    cols = ["epoch", "train_loss", "train_sub_cer", "valid_loss", "valid_cer",
            "valid_exact", "lr_end", "grad_norm_mean", "clipped_frac",
            "skipped_steps", "infeasible_samples", "infeasible_frac"]
    p = tmp_path / name
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------------ read_history
def test_read_history_missing_file_raises(tmp_path):
    with pytest.raises(SystemExit):
        read_history(tmp_path / "nope.csv")


def test_read_history_sorts_and_keeps_blanks_as_none(tmp_path):
    p = _write_history(tmp_path, [
        {"epoch": 2, "valid_cer": 0.21, "lr_end": 4e-4},
        {"epoch": 1, "valid_cer": 0.30, "grad_norm_mean": ""},   # blank -> None
        {"epoch": 3},                                            # crashed epoch row
    ])
    rows = read_history(p)
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert rows[0]["valid_cer"] == 0.30 and rows[0]["grad_norm_mean"] is None
    assert rows[2]["valid_cer"] is None


def test_read_history_rejects_header_only_file(tmp_path):
    (tmp_path / "training_history.csv").write_text("epoch,valid_cer\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        read_history(tmp_path / "training_history.csv")


# ---------------------------------------------------------------------- verdict
def _rows(cers):
    return [{"epoch": i + 1, "valid_cer": c} for i, c in enumerate(cers)]


def test_verdict_still_improving_when_slope_is_steep():
    v = verdict(_rows([0.30, 0.26, 0.22]))        # -4 pts/epoch
    assert "EXTEND TRAINING" in v


def test_verdict_plateaued_when_slope_is_flat():
    v = verdict(_rows([0.20, 0.201, 0.202]))      # +0.1 pts/epoch
    assert "plateaued" in v and "will NOT fix" in v


def test_verdict_flattening_in_between():
    v = verdict(_rows([0.20, 0.19, 0.185]))       # -0.75 pts over 2 epochs -> -0.375... 
    # (-0.015 over 2 epochs = -0.75 pts/epoch -> still improving band)
    assert "EXTEND" in v or "flattening" in v


def test_verdict_needs_two_valid_epochs():
    assert "not enough" in verdict(_rows([0.30]))
    assert "not enough" in verdict([{"epoch": 1, "valid_cer": None},
                                    {"epoch": 2, "valid_cer": None}])


def test_verdict_uses_last_three_epochs_only():
    # big gains early, flat tail -> plateau verdict, not "still improving"
    v = verdict(_rows([0.60, 0.30, 0.20, 0.20, 0.20]))
    assert "plateaued" in v


# ------------------------------------------------------------------------- run()
def test_run_prints_table_and_verdict(tmp_path, capsys):
    from types import SimpleNamespace

    from mathwriting_ctc.stages.history import run
    _write_history(tmp_path, [
        {"epoch": 1, "train_loss": 1.5, "valid_loss": 1.1, "train_sub_cer": 0.40,
         "valid_cer": 0.30, "lr_end": 4e-4, "grad_norm_mean": 2.0, "infeasible_frac": 0.01},
        {"epoch": 2, "train_loss": 1.0, "valid_loss": 0.9, "train_sub_cer": 0.30,
         "valid_cer": 0.26, "lr_end": 3e-4, "grad_norm_mean": 1.8, "infeasible_frac": 0.01},
        {"epoch": 3, "train_loss": 0.8, "valid_loss": 0.85, "train_sub_cer": 0.25,
         "valid_cer": 0.22, "lr_end": 1e-4, "grad_norm_mean": 1.7, "infeasible_frac": 0.02},
    ])
    rc = run(None, SimpleNamespace(log_dir=tmp_path), SimpleNamespace(json=False, last=0))
    out = capsys.readouterr().out
    assert rc == 0
    assert "  1" in out and "  3" in out and "-0.0400" in out      # delta ep2->ep3
    assert "EXTEND TRAINING" in out


def test_run_last_flag_limits_table(tmp_path, capsys):
    from types import SimpleNamespace

    from mathwriting_ctc.stages.history import run
    _write_history(tmp_path, [{"epoch": e, "valid_cer": 0.30 - e * 0.05}
                              for e in range(1, 6)])
    run(None, SimpleNamespace(log_dir=tmp_path), SimpleNamespace(json=False, last=2))
    out = capsys.readouterr().out
    assert "showing last 2" in out
    data_lines = [l for l in out.splitlines() if l.strip() and l.strip()[0].isdigit()]
    assert len(data_lines) == 2
    assert all(l.startswith("  4") or l.startswith("  5") for l in data_lines)
