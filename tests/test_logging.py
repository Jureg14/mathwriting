import csv

from mathwriting_ctc.training.logging import (
    HISTORY_COLS,
    STEP_COLS,
    append_step_row,
    prune_step_csv,
    rotate_stale_csvs,
    save_predictions,
    write_history_csv,
)


def test_history_and_step_roundtrip(tmp_path):
    h = tmp_path / "training_history.csv"
    write_history_csv(h, [{"epoch": 0, "train_loss": 1.2, "valid_cer": 0.5}])
    rows = list(csv.DictReader(h.open()))
    assert rows[0]["epoch"] == "0" and rows[0]["valid_cer"] == "0.5"
    assert list(rows[0].keys()) == HISTORY_COLS

    s = tmp_path / "step_metrics.csv"
    append_step_row(s, {"step": 200, "epoch": 0, "loss": 1.1, "lr": 1e-4})
    append_step_row(s, {"step": 400, "epoch": 0, "loss": 1.0, "lr": 1e-4})
    prune_step_csv(s, 200)
    steps = [r["step"] for r in csv.DictReader(s.open())]
    assert steps == ["200"]
    assert csv.DictReader(s.open()).fieldnames == STEP_COLS


def test_rotate_stale_csvs(tmp_path):
    (tmp_path / "step_metrics.csv").write_text("x")
    notes = rotate_stale_csvs(tmp_path)
    assert notes == ["step_metrics.csv -> step_metrics.old.csv"]
    assert (tmp_path / "step_metrics.old.csv").exists()
    assert rotate_stale_csvs(tmp_path) == []


class _DS:
    lengths = {7: 2, 9: 3}          # lengths indexed by SAMPLE id (like InkDataset)


def test_save_predictions_jsonl(tmp_path):
    res = dict(refs=[["x"], ["y", "z"]], hyps=[["x"], ["y"]], ed=[0, 1], losses=[0.1, 0.4])
    p = tmp_path / "preds.jsonl"
    save_predictions(p, _DS(), [7, 9], res)
    import json
    rows = [json.loads(l) for l in p.open()]
    assert rows[0] == {"i": 7, "ref": ["x"], "hyp": ["x"], "ed": 0, "loss": 0.1, "points": 2}
    assert rows[1]["points"] == 3