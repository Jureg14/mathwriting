"""The einktest stage: collector-JSON -> app ink conversion, sample discovery,
group cuts, markdown, plus the torch end-to-end over a tiny checkpoint and a
fake collector directory (auto-skips without torch)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mathwriting_ctc.data.inkml import tokenize_expression
from mathwriting_ctc.eink import (
    discover_samples,
    group_breakdown,
    load_records,
    record_to_app_ink,
    ref_report,
    render_markdown,
)


def _rec(strokes, label="x+2", group="expressions"):
    return dict(id="20261219_000000_000_00001_x", label=label, group=group,
                strokes=strokes, n_strokes=len(strokes), n_points=sum(map(len, strokes)),
                pointer_type="pen", duration_ms=1000.0,
                collected_at="2026-12-19T00:00:00.000-03:00")


def _stroke(xys, t0=0.0, dt=40.0):
    return [{"x": float(x), "y": float(y), "t": t0 + i * dt, "p": 0.2}
            for i, (x, y) in enumerate(xys)]


# ---------------------------------------------------------------- record -> ink
def test_record_to_app_ink_columns_drops_pressure():
    app = record_to_app_ink(_rec([_stroke([(0, 1), (3, 1), (6, 0)]),
                                  _stroke([(30, 5)], t0=300.0)]))
    assert len(app) == 2
    assert app[0] == {"x": [0.0, 3.0, 6.0], "y": [1.0, 1.0, 0.0],
                      "t": [0.0, 40.0, 80.0]}
    assert app[1] == {"x": [30.0], "y": [5.0], "t": [300.0]}


def test_record_to_app_ink_synthesizes_missing_t():
    strokes = [[{"x": 0.0, "y": 1.0, "t": None}, {"x": 3.0, "y": 2.0}]]
    app = record_to_app_ink(_rec(strokes))
    assert app[0]["t"] == [0.0, 8.0]          # i*8 ms, same rule as ink_from_app/JS


def test_record_to_app_ink_skips_junk_and_returns_none():
    strokes = [[], [{"x": "bad", "y": 2.0, "t": 0.0}], [{"x": 1.0, "y": 2.0, "t": 5.0}]]
    app = record_to_app_ink(_rec(strokes))
    assert len(app) == 1                       # only the well-formed stroke survives
    assert record_to_app_ink(_rec([])) is None
    assert record_to_app_ink(_rec([["nope"]])) is None


# ---------------------------------------------------------------- discovery/load
def _mk_collector_dir(tmp_path: Path, n=3):
    samples = tmp_path / "samples"
    samples.mkdir(parents=True)
    for i in range(n):
        doc = dict(id=f"s{i}", label="x+2" if i % 2 else "G",
                   group="expressions" if i % 2 else "uppercase",
                   strokes=[_stroke([(0, 0), (10, 10)])])
        (samples / f"s{i}.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text("", encoding="utf-8")
    return tmp_path


def test_discover_samples_accepts_collector_dir_samples_dir_and_file(tmp_path):
    root = _mk_collector_dir(tmp_path)
    paths, base = discover_samples(root)
    assert len(paths) == 3 and base == root and paths[0].name == "s0.json"
    paths2, base2 = discover_samples(root / "samples")
    assert [p.name for p in paths2] == [p.name for p in paths] and base2 == root / "samples"
    one, base3 = discover_samples(paths[0])
    assert [p.name for p in one] == ["s0.json"] and base3 == root / "samples"
    with pytest.raises(SystemExit):
        discover_samples(tmp_path / "nowhere")


def test_load_records_filter_limit_errors(tmp_path):
    root = _mk_collector_dir(tmp_path, n=4)
    paths, _ = discover_samples(root)
    recs, errs = load_records(paths)
    assert len(recs) == 4 and errs == []
    assert {r["label"] for r in recs} == {"x+2", "G"}
    recs, _ = load_records(paths, label_filter="X+2")      # case-insensitive substring
    assert len(recs) == 2 and all(r["label"] == "x+2" for r in recs)
    recs, _ = load_records(paths, limit=3)
    assert len(recs) == 3
    (root / "samples" / "bad.json").write_text("{not json", encoding="utf-8")
    (root / "samples" / "empty.json").write_text(json.dumps({"label": "", "strokes": []}),
                                                 encoding="utf-8")
    recs, errs = load_records(discover_samples(root)[0])
    assert len(recs) == 4 and len(errs) == 2               # bad + empty skipped with a reason


# ---------------------------------------------------------------- ref report
def test_ref_report_flags_oov_and_over():
    tok2id = {"<blank>": 0, "x": 2, "+": 3, "2": 4}
    rr = ref_report("x+2", tok2id, max_label_tokens=0)
    assert rr["ref"] == ["x", "+", "2"] and rr["oov"] == [] and rr["over"] is False
    rr = ref_report("y=2x+1", tok2id, max_label_tokens=3)
    assert rr["oov"] == ["y", "=", "1"] and rr["over"] is True
    assert ref_report("", tok2id)["ref"] == []


# ---------------------------------------------------------------- group cut
def test_group_breakdown_math_and_sorting():
    refs = [tokenize_expression("x+1"), tokenize_expression("\\alpha"),
            tokenize_expression("x+2")]
    hyps = [tokenize_expression("x+2"), tokenize_expression("\\alpha"),
            tokenize_expression("x+2")]
    rows = group_breakdown(refs, hyps, ["expressions", "greek", "expressions"])
    assert [r["group"] for r in rows] == ["expressions", "greek"]      # sorted, stable
    by = {r["group"]: r for r in rows}
    assert by["expressions"]["n"] == 2
    assert by["expressions"]["cer"] == pytest.approx(1 / 6)            # one sub over 6 tokens
    assert by["expressions"]["exact"] == pytest.approx(0.5)
    assert by["greek"]["cer"] == 0.0 and by["greek"]["exact"] == 1.0
    rows = group_breakdown(refs, hyps, [None, "greek", None])          # flat prompts.json
    assert rows[0]["group"] == "(none)"


# ---------------------------------------------------------------- markdown
def test_render_markdown_contains_the_tables():
    rep = dict(meta=dict(ckpt_path="x.pt", ckpt_name="x.pt", ckpt_source="v2", epoch=2,
                         stored_cer=0.3, warnings=[], samples_dir="collected",
                         n_samples=3, n_decoded=3, n_skipped=0, ref_tokens=10,
                         oov_tokens=1, over_max=0, vocab_size=6, params_m=0.1,
                         device="cpu"),
               variants=[dict(source="pytorch", decoder="greedy", cer=0.2, exact=0.5,
                              sub=0.1, dele=0.05, ins=0.05, balanced=0.9, ms_med=3.2,
                              ms_p95=5.0)],
               groups=[dict(group="digits", n=2, cer=0.1, exact=0.5)],
               cuts=[dict(cut="confusion", source="pytorch", decoder="greedy",
                          rows=[dict(op="sub", ref="x", hyp="2", count=1, share=0.5)],
                          total_edits=2, struct_share=0.0),
                     dict(cut="worst", source="pytorch", decoder="greedy",
                          rows=[dict(i=1, n_tokens=5, n_points=90, ed=1, cer=0.2,
                                     ref="x + 2", hyp="x + 3")])])
    md = render_markdown(rep)
    assert "# E-ink check — x.pt" in md
    assert "3 decoded / 3 kept (0 skipped)" in md and "1 OOV" in md
    assert "| pytorch | greedy | 20.00% |" in md
    assert "## CER by prompt group" in md and "| digits | 2 |" in md
    assert "Top confusion pairs" in md and "`x` | `2`" in md
    assert "Worst samples" in md and "`x + 2`" in md


# ---------------------------------------------------------------- stage e2e (torch)
def _tiny_checkpoint(tmp_path: Path):
    torch = pytest.importorskip("torch")

    from mathwriting_ctc.config import Config
    from mathwriting_ctc.model import CTCTransformer

    cfg = Config.build("smoke")
    vocab = ["<blank>", "<unk>", "x", "2", "+", "{", "}"]
    model = CTCTransformer(cfg, len(vocab))
    ckpt = tmp_path / "ckpt_best.pt"
    torch.save({"schema": 2, "config": cfg.to_dict(), "vocab": vocab,
                "model": model.state_dict(), "epoch": 1, "cer": 0.5}, ckpt)
    return ckpt, vocab


def _fake_samples(tmp_path: Path):
    """Collector-format records: in-vocab labels, an OOV label, a single-point tap."""
    root = tmp_path / "collected"
    samples = root / "samples"
    samples.mkdir(parents=True)
    docs = [
        dict(id="a", label="x+2", group="expressions",
             strokes=[_stroke([(0, 0), (5, 6), (10, 0)]), _stroke([(20, 8), (30, 2)],
                                                                 t0=200.0)]),
        dict(id="b", label="y=2x+1", group="expressions",       # y = 1 are OOV for the vocab
             strokes=[_stroke([(0, 10), (10, 0), (20, 10)])]),
        dict(id="c", label="{x}", group="operators",
             strokes=[_stroke([(0, 0), (3, 5), (6, 0), (9, 5), (12, 0)]),
                      _stroke([(30, 0), (30, 10), (33, 10)], t0=300.0)]),
    ]
    for d in docs:
        (samples / f"{d['id']}.json").write_text(json.dumps(d), encoding="utf-8")
    return root


def _stage_args(root, ckpt, **over):
    d = dict(samples=root, ckpt=ckpt, filter="", limit=0, device="cpu",
             sources=["auto"], decoders=["greedy", "beam"], top_pairs=10, worst_n=5,
             show="all", render=0, out=None, json=False)
    d.update(over)
    return SimpleNamespace(**d)


def test_einktest_stage_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    from mathwriting_ctc.config import Config
    from mathwriting_ctc.paths import resolve
    from mathwriting_ctc.stages import einktest

    ckpt, vocab = _tiny_checkpoint(tmp_path)
    root = _fake_samples(tmp_path)
    cfg = Config.build("smoke")
    paths, _cfg, _notes = resolve(cfg, run_dir=tmp_path / "runs", data_dir=tmp_path / "data")

    rc = einktest.run(cfg, paths, _stage_args(root, ckpt, render=2))
    assert rc == 0

    out_json = paths.log_dir / "eink_test.json"
    out_md = paths.log_dir / "eink_test.md"
    out_jsonl = paths.log_dir / "eink_test_predictions.jsonl"
    for p in (out_json, out_md, out_jsonl, paths.log_dir / "eink_test.png"):
        assert p.exists() and p.stat().st_size > 0, p

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["meta"]["n_decoded"] == 3 and rep["meta"]["n_samples"] == 3
    assert rep["meta"]["oov_tokens"] >= 2                     # y = 1 from the "y=2x+1" label
    assert rep["meta"]["vocab_size"] == len(vocab)
    keys = {(r["source"], r["decoder"]) for r in rep["variants"]}
    assert ("pytorch", "greedy") in keys and ("pytorch", "beam+stack") in keys
    assert all(r["source"] == "pytorch" for r in rep["variants"])   # onnx absent -> skipped
    assert len(rep["per_sample"]) == 3
    by_id = {row["id"]: row for row in rep["per_sample"]}
    assert by_id["a"]["ref"] == tokenize_expression("x+2")
    assert by_id["a"]["oov"] == [] and by_id["b"]["oov"]
    assert by_id["c"]["n_frames"] == -(-by_id["c"]["n_points_model"] // 2)  # ceil(T/stride)
    assert all("hyp" in row and isinstance(row["exact"], bool) for row in rep["per_sample"])
    assert {r["cut"] for r in rep["cuts"]} >= {"confusion", "classes", "buckets", "worst"}
    assert {r["group"] for r in rep["groups"]} == {"expressions", "operators"}
    assert "E-ink check" in out_md.read_text(encoding="utf-8")
    lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3 and lines[0]["source"] == "pytorch"


def test_einktest_stage_filter_limit_and_pytorch_only(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)

    from mathwriting_ctc.config import Config
    from mathwriting_ctc.paths import resolve
    from mathwriting_ctc.stages import einktest

    ckpt, _vocab = _tiny_checkpoint(tmp_path)
    root = _fake_samples(tmp_path)
    cfg = Config.build("smoke")
    paths, _cfg, _notes = resolve(cfg, run_dir=tmp_path / "runs", data_dir=tmp_path / "data")

    args = _stage_args(root, ckpt, sources=["pytorch"], decoders=["greedy"],
                       filter="x", limit=1, show="none", worst_n=0)
    assert einktest.run(cfg, paths, args) == 0
    rep = json.loads((paths.log_dir / "eink_test.json").read_text(encoding="utf-8"))
    assert rep["meta"]["n_samples"] == 1                      # filter -> x+2 and x? "x+2" matches
    assert [r["decoder"] for r in rep["variants"]] == ["greedy"]
    assert not any(c["cut"] == "worst" for c in rep["cuts"])   # worst_n=0 disables the cut


def test_einktest_stage_rejects_bad_sources_and_missing_ckpt(tmp_path):
    pytest.importorskip("torch")

    from mathwriting_ctc.config import Config
    from mathwriting_ctc.paths import resolve
    from mathwriting_ctc.stages import einktest

    ckpt, _vocab = _tiny_checkpoint(tmp_path)
    root = _fake_samples(tmp_path)
    cfg = Config.build("smoke")
    paths, _cfg, _notes = resolve(cfg, run_dir=tmp_path / "runs", data_dir=tmp_path / "data")

    with pytest.raises(SystemExit):
        einktest.run(cfg, paths, _stage_args(root, ckpt, sources=["tpu"]))
    with pytest.raises(SystemExit):
        einktest.run(cfg, paths, _stage_args(root, tmp_path / "nope.pt"))
    with pytest.raises(SystemExit):
        einktest.run(cfg, paths, _stage_args(tmp_path / "collected_empty", ckpt))
    (tmp_path / "collected_empty").mkdir()
