"""Scorecard cuts: classification, confusion pairs, class CER, verdicts — plus the
checkpoint-compat layer (Config.from_checkpoint_dict, load_for_inference) that lets
an old notebook-era checkpoint be scored."""

import pytest

torch = pytest.importorskip("torch")

from mathwriting_ctc.config import Config, ConfigError
from mathwriting_ctc.data.inkml import tokenize_expression
from mathwriting_ctc.data.vocab import BLANK, make_maps
from mathwriting_ctc.model import CTCTransformer
from mathwriting_ctc.scorecard import (
    CLASS_ORDER,
    bucket_breakdown,
    class_breakdown,
    classify_expression,
    confusion_pairs,
    quant_verdicts,
    render_markdown,
    struct_edit_share,
    worst_samples,
)
from mathwriting_ctc.training.checkpoint import load_for_inference

toks = tokenize_expression


# --------------------------------------------------------------------------- cut (b)
def test_classify_expression_precedence():
    assert classify_expression(toks("x+1")) == "simple"
    assert classify_expression(toks("x^{2}")) == "sup_sub"
    assert classify_expression(toks("a_{i}")) == "sup_sub"
    assert classify_expression(toks("{x}")) == "braced"
    assert classify_expression(toks("\\sqrt{2}")) == "sqrt_root"
    assert classify_expression(toks("\\frac{1}{2}")) == "fraction"
    # fraction beats sup_sub: the harder class wins the sample
    assert classify_expression(toks("\\frac{x^{2}}{y_{i}}")) == "fraction"
    assert classify_expression(toks("\\begin{matrix}1&2\\\\3&4\\end{matrix}")) == "matrix"


def test_class_breakdown_cer_math():
    refs = [toks("x+1"), toks("\\frac{1}{2}")]
    hyps = [toks("x+2"), toks("\\frac{1}{2}")]
    rows = class_breakdown(refs, hyps)
    by = {r["cls"]: r for r in rows}
    assert by["simple"]["n"] == 1 and by["simple"]["cer"] == 1 / 3
    assert by["fraction"]["n"] == 1 and by["fraction"]["cer"] == 0.0
    # every sample lands in exactly one known class
    assert set(by) <= set(CLASS_ORDER)


def test_class_breakdown_matches_global_cer():
    refs = [toks(s) for s in ("x+1", "\\frac{a}{b}", "y_{2}")]
    hyps = [toks("x+2"), toks("\\frac{a}{c}"), toks("y_{2}")]
    rows = class_breakdown(refs, hyps)
    assert rows, "got no class rows"
    # per-class edits sum to the global token_cer
    from mathwriting_ctc.metrics import token_cer
    ref_len = sum(len(t) for t in refs)
    weighted = sum(r["cer"] * sum(len(t) for t in refs if classify_expression(t) == r["cls"])
                   for r in rows) / ref_len
    assert abs(weighted - token_cer(refs, hyps)) < 1e-9


def test_class_breakdown_counts_deletions():
    # regression: the class table counted ops named "del" into a key called
    # "dele", so the del column was ALWAYS 0.000 (the user's v2 scorecard shows
    # del 0.111 globally but 0.000 in every class row).
    refs = [toks("x^{2}"), toks("y+z")]
    hyps = [toks("x2"), toks("y+z")]     # x^{2} (5 tok) loses ^ { } -> 3 dels
    rows = class_breakdown(refs, hyps)
    by = {r["cls"]: r for r in rows}
    assert by["sup_sub"]["dele"] == pytest.approx(3 / 5)
    assert by["sup_sub"]["cer"] == pytest.approx(3 / 5)
    assert by["simple"]["cer"] == 0.0 and by["simple"]["dele"] == 0.0
    # composition sums back to the class CER
    r = by["sup_sub"]
    assert abs((r["sub"] + r["dele"] + r["ins"]) - r["cer"]) < 1e-9


# ----------------------------------------------------------------- worst samples
def test_worst_samples_orders_and_skips_perfect():
    refs = [toks("a+b"), toks("\\frac{a}{b}"), toks("z")]
    hyps = [toks("a+c"), [], toks("z")]
    rows = worst_samples(refs, hyps, k=5, points=[100, 200, 50])
    assert [r["i"] for r in rows] == [1, 0]              # perfect sample excluded
    assert rows[0]["cer"] == 1.0 and rows[0]["n_points"] == 200
    assert rows[0]["ref"].startswith("\\frac { a")       # token-joined, readable
    assert rows[1]["cer"] == pytest.approx(1 / 3)


def test_worst_samples_truncates_long_labels():
    r = list("abcdefghij") * 20
    rows = worst_samples([r], [[]], k=1, max_chars=30)
    assert len(rows[0]["ref"]) == 30 and rows[0]["ref"].endswith("...")


def test_render_markdown_worst_cut_escapes_pipes():
    rep = dict(meta=dict(ckpt_path="x.pt", ckpt_name="x.pt", ckpt_source="v2",
                         epoch=3, stored_cer=0.4, warnings=[], split="test",
                         n=2, ref_tokens=10, seed=49, vocab_size=5, params_m=0.1,
                         device="cpu"),
               variants=[dict(source="pytorch", decoder="greedy", cer=0.2, exact=0.5,
                              sub=0.1, dele=0.05, ins=0.05, balanced=0.9)],
               verdicts=[], cuts=[dict(cut="worst", source="pytorch", decoder="greedy",
                                       rows=[dict(i=3, n_tokens=5, n_points=120, ed=2,
                                                  cer=0.4, ref="a | b", hyp="a b")])])
    md = render_markdown(rep)
    assert "Worst samples" in md and "a \\| b" in md and "120" in md


# --------------------------------------------------------------------------- cut (a)
def test_confusion_pairs_counts_and_share():
    refs = [list("z2l("), list("z2l(")]
    hyps = [list("22l["), list("22l[")]
    rows, total = confusion_pairs(refs, hyps, top=5)
    assert total == 4                                   # two z->2 subs, two (->[ subs
    by = {(r["op"], r["ref"], r["hyp"]): r for r in rows}
    assert by[("sub", "z", "2")]["count"] == 2
    assert by[("sub", "(", "[")]["count"] == 2
    assert all(abs(r["share"] - r["count"] / total) < 1e-9 for r in rows)


def test_confusion_pairs_del_and_ins_are_named():
    rows, total = confusion_pairs([list("ab")], [[]], top=10)
    assert total == 2
    assert {r["ref"] for r in rows} == {"a", "b"} and all(r["op"] == "del" for r in rows)
    rows, total = confusion_pairs([[]], [list("xy")], top=10)
    assert {r["hyp"] for r in rows} == {"x", "y"} and all(r["op"] == "ins" for r in rows)


def test_struct_edit_share():
    refs = [toks("x^{2}"), toks("zz")]
    hyps = [toks("x^{3}"), toks("22")]
    # edits: ^->^? no: x^{2} vs x^{3} -> one sub (2,3), not structural; zz vs 22 -> two subs
    share = struct_edit_share(refs, hyps)
    assert share == 0.0
    refs = [toks("\\frac{1}{2}")]
    hyps = [toks("12")]          # dropped \frac, {, }, {, } -> 5 structural dels
    assert struct_edit_share(refs, hyps) == 1.0


# --------------------------------------------------------------------------- cut (c)
def _row(source, decoder, cer):
    return dict(source=source, decoder=decoder, cer=cer)


def test_quant_verdict_flags_only_above_limit():
    rows = [_row("onnx_fp32", "greedy", 0.100), _row("onnx_int8", "greedy", 0.102),
            _row("onnx_fp32", "beam+stack", 0.090), _row("onnx_int8", "beam+stack", 0.088)]
    vs = quant_verdicts(rows)
    by = {v["kind"] + str(v.get("decoder") or v.get("source")): v for v in vs}
    q = by["quantisationgreedy"]
    assert q["delta"] == pytest.approx(0.002) and "within tolerance" in q["flags"][0]
    q2 = by["quantisationbeam+stack"]
    assert q2["delta"] < 0 and "within tolerance" in q2["flags"][0]
    d = by["decoder_effectonnx_fp32"]
    assert d["delta"] < 0 and "helps" in d["flags"][0]


def test_quant_verdict_flags_big_gap_as_quantisation_problem():
    rows = [_row("onnx_fp32", "greedy", 0.100), _row("onnx_int8", "greedy", 0.160)]
    vs = quant_verdicts(rows)
    assert len(vs) == 1 and "quantisation problem" in vs[0]["flags"][0]


def test_decoder_verdict_warns_when_beam_hurts():
    rows = [_row("pytorch", "greedy", 0.10), _row("pytorch", "beam+stack", 0.11)]
    vs = quant_verdicts(rows)
    assert any("HURTS" in v["flags"][0] and "blank_thresh" in v["flags"][0] for v in vs)


# --------------------------------------------------------------------------- render
def test_render_markdown_contains_the_cuts():
    rep = dict(meta=dict(ckpt_path="x.pt", ckpt_name="x.pt", ckpt_source="monolith",
                         epoch=3, stored_cer=0.4, warnings=["w1"], split="test",
                         n=2, ref_tokens=10, seed=49, vocab_size=5, params_m=0.1,
                         device="cpu"),
               variants=[_row("pytorch", "greedy", 0.2) | dict(exact=0.5, sub=0.1,
                                                               dele=0.05, ins=0.05,
                                                               balanced=0.9)],
               verdicts=[], cuts=[
                   dict(cut="confusion", source="pytorch", decoder="greedy",
                        rows=[dict(op="sub", ref="z", hyp="2", count=3, share=0.5)],
                        total_edits=6, struct_share=0.25),
                   dict(cut="classes", source="pytorch", decoder="greedy",
                        rows=[dict(cls="simple", n=2, cer=0.2, exact=0.5, sub=0.1,
                                   dele=0.05, ins=0.05)]),
                   dict(cut="buckets", source="pytorch", decoder="greedy",
                        rows=[dict(bucket="tokens 1-5", n=2, cer=0.2)])])
    md = render_markdown(rep)
    assert "monolith" in md and "Top confusion pairs" in md
    assert "CER by expression class" in md and "CER by length bucket" in md
    assert "`z` | `2`" in md and "structural edit share: **25.0%**" in md


# --------------------------------------------------------------------------- ckpt compat
def _tiny_v2_state():
    cfg = Config.build("smoke")
    vocab = ["<blank>", "<unk>", "x", "2", "+", "{", "}"]
    tok2id, _ = make_maps(vocab)
    model = CTCTransformer(cfg, len(vocab))
    return cfg, vocab, tok2id, model


def test_from_checkpoint_dict_accepts_monolith_dump():
    legacy = {"D_MODEL": 64, "N_HEADS": 4, "N_LAYERS": 2, "D_FF": 128, "HZ": 50,
              "MAX_POINTS": 400, "FEATURES_V2": 8, "SMOKE": True,       # unknown -> skipped
              "CKPT_DIR": "/old/path", "LR": 4e-4}
    cfg, unknown = Config.from_checkpoint_dict(legacy)
    assert cfg.D_MODEL == 64 and cfg.HZ == 50 and cfg.MAX_POINTS == 400
    assert cfg.N_GPU == 1 and cfg.BATCH_SIZE == 16 and cfg.GRAD_ACCUM == 2  # 1-device derivation
    assert "SMOKE" in unknown and "CKPT_DIR" in unknown
    # monolith-era dicts lack the decode knobs -> the shipped §12 defaults apply
    assert cfg.DECODE_BEAM == 16 and cfg.DECODE_GRAMMAR == "v2"


def test_from_checkpoint_dict_accepts_v2_payload():
    cfg0 = Config.build("smoke")
    cfg, unknown = Config.from_checkpoint_dict(cfg0.to_dict())
    assert cfg == cfg0 and unknown == []


def test_from_checkpoint_dict_rejects_v1_features():
    with pytest.raises(ConfigError):
        Config.from_checkpoint_dict({"FEATURES_V2": 7, "D_MODEL": 64})


def test_load_for_inference_reads_monolith_checkpoint(tmp_path):
    cfg, vocab, tok2id, model = _tiny_v2_state()
    p = tmp_path / "ckpt_last.pt"
    torch.save({"model": model.state_dict(), "opt": {"dummy": 1}, "sched": {},
                "epoch": 7, "batch_idx": 0, "step": 99, "best_cer": 0.5,
                "config": {k: getattr(cfg, k) for k in
                           ("D_MODEL", "N_HEADS", "N_LAYERS", "D_FF", "HZ",
                            "MAX_POINTS", "MAX_LABEL_TOKENS", "FEATURES_V2",
                            "FRONTEND_STRIDE", "GAP_CLIP", "SEED")},
                "vocab": vocab, "epoch_history": []}, p)
    ck = load_for_inference(p)
    assert ck["source"] == "monolith" and ck["epoch"] == 7 and ck["warnings"]
    # the weights must fit THIS package's model exactly (key-for-key)
    fresh = CTCTransformer(cfg, len(vocab))
    fresh.load_state_dict(ck["model"])
    assert tok2id["x"] == 2 and vocab[BLANK] == "<blank>"


def test_load_for_inference_rejects_garbage(tmp_path):
    p = tmp_path / "not_a_ckpt.pt"
    torch.save({"hello": "world"}, p)
    with pytest.raises(RuntimeError):
        load_for_inference(p)
    p2 = tmp_path / "bad_vocab.pt"
    torch.save({"model": {}, "vocab": [], "config": {}}, p2)
    with pytest.raises(RuntimeError):
        load_for_inference(p2)


def test_bucket_breakdown_sums_to_global_cer():
    from mathwriting_ctc.metrics import tok_bucket, token_cer
    refs = [toks("x+1"), toks("\\frac{a}{b}+c^{2}"), toks("y")]
    hyps = [toks("x+2"), toks("\\frac{a}{b}+c^{3}"), toks("y")]
    rows = bucket_breakdown(refs, hyps)
    ref_len = sum(len(t) for t in refs)
    weighted = sum(r["cer"] * sum(len(t) for t in refs if len(t) <= 5) for r in rows
                   if r["bucket"] == "tokens 1-5")
    # weighted mix of buckets == global token_cer
    total = 0
    for r in rows:
        members = [t for t in refs if tok_bucket(len(t)) == r["bucket"]]
        total += r["cer"] * sum(len(t) for t in members)
    assert abs(total / ref_len - token_cer(refs, hyps)) < 1e-9
    assert weighted >= 0


# --------------------------------------------------------------------------- data self-heal
def _scorecard_paths(root):
    from types import SimpleNamespace
    return SimpleNamespace(dataset_root=root)


def test_ensure_split_available_downloads_when_split_missing(tmp_path, monkeypatch):
    import mathwriting_ctc.data.download as dl
    from mathwriting_ctc.stages.scorecard import _ensure_split_available
    calls = []
    monkeypatch.setattr(dl, "ensure_dataset",
                        lambda cfg, p: calls.append(p.dataset_root))
    paths = _scorecard_paths(tmp_path / "data" / "mathwriting-2024")
    _ensure_split_available(Config.build("smoke"), paths, "test")
    assert calls == [paths.dataset_root]


def test_ensure_split_available_noop_when_split_on_disk(tmp_path, monkeypatch):
    import mathwriting_ctc.data.download as dl
    from mathwriting_ctc.stages.scorecard import _ensure_split_available
    def no_ensure(cfg, p):
        raise AssertionError("ensure_dataset called although the split is on disk")
    monkeypatch.setattr(dl, "ensure_dataset", no_ensure)
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "a.inkml").write_text("<inkml/>", encoding="utf-8")
    _ensure_split_available(Config.build("smoke"), _scorecard_paths(tmp_path), "test")


def test_ensure_split_available_empty_split_dir_still_downloads(tmp_path, monkeypatch):
    # a test/ directory without *.inkml (the failure the user hit) must NOT count
    # as "dataset present"
    import mathwriting_ctc.data.download as dl
    from mathwriting_ctc.stages.scorecard import _ensure_split_available
    calls = []
    monkeypatch.setattr(dl, "ensure_dataset",
                        lambda cfg, p: calls.append(p.dataset_root))
    (tmp_path / "test").mkdir()
    _ensure_split_available(Config.build("smoke"), _scorecard_paths(tmp_path), "test")
    assert calls == [tmp_path]
