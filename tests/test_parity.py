import base64
import json

import numpy as np
import pytest

from mathwriting_ctc.config import Config
from mathwriting_ctc import jsassets
from mathwriting_ctc.parity import (_feature_cases, fixture_specs, run_harness,
                                    synthetic_logp, write_decoder_fixtures,
                                    write_feature_fixtures, write_harnesses)

VOCAB = ["<blank>", "<unk>", "{", "}", "x", "\\begin{matrix}", "\\end{matrix}", "\\{", "\\}"]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}


def test_synthetic_logp_is_a_distribution():
    lp = synthetic_logp([{"{": .95}, {"x": .95}, {"}": .20}], TOK2ID)
    assert lp.shape == (3, len(VOCAB))
    assert np.allclose(np.exp(lp).sum(1), 1.0)


def test_fixture_specs_follow_vocab_membership():
    assert [n for n, _, _ in fixture_specs(TOK2ID)] == \
        ["trailing closer", "stray closer", "env nesting", "escaped braces", "double opener"]
    minimal = {t: i for i, t in enumerate(["<blank>", "<unk>", "{", "}", "x"])}
    assert [n for n, _, _ in fixture_specs(minimal)] == ["trailing closer", "stray closer"]


def test_decoder_fixtures_synthetic_only(tmp_path):
    cfg = Config.build("smoke", n_gpu=1)
    rows = write_decoder_fixtures(cfg=cfg, vocab=VOCAB, tok2id=TOK2ID, parity_dir=tmp_path)
    assert len(rows) == 5
    idx = json.loads((tmp_path / "parity_index.json").read_text())
    assert idx["V"] == len(VOCAB) and idx["blank"] == 0 and idx["vocab"] == VOCAB
    assert set(idx["base"]) == {"beam", "topk", "blankThresh", "useStack",
                                "stackPen", "autoclose", "maxDepth"}
    s = idx["samples"][0]
    assert {"name", "T", "off", "cfg", "expected", "hasLogits"} <= set(s)
    assert all(isinstance(i, int) for i in s["expected"])
    f64 = np.fromfile(tmp_path / "parity_logp.f64", dtype="<f8")
    assert f64.size == sum(r["T"] for r in idx["samples"]) * idx["V"]
    # expectations are balanced where the grammar says so
    nesting = next(r for r in rows if r["name"] == "env nesting")
    assert nesting["expected"].count(TOK2ID["{"]) == nesting["expected"].count(TOK2ID["}"])


def test_feature_cases_are_the_legacy_twelve():
    names = [n for n, _ in _feature_cases()]
    assert len(names) == 12 and names[0] == "single point" and names[-1] == "cap 3000 -> 1200"


def test_feature_fixtures_match_v1_and_v2_shapes(tmp_path):
    cfg = Config.build("smoke", n_gpu=1)
    fix = write_feature_fixtures(cfg, tmp_path)
    assert len(fix) == 12
    for c in fix:
        assert c["T"] == c["expectedV2"]["T"] == c["expectedV1"]["T"]
        arr = np.frombuffer(base64.b64decode(c["expectedV2"]["f32"]), dtype="<f4")
        assert arr.size == c["T"] * cfg.FEATURES_V2 and np.isfinite(arr).all()


def test_harness_stub_gets_run_cfg_but_shipped_file_does_not(tmp_path):
    full = Config.build("full", n_gpu=1)
    smoke = Config.build("smoke", n_gpu=1)
    src = tmp_path / "src"
    src.mkdir()
    web = ("import * as ort from 'onnxruntime-web';\n"
           f"{jsassets.full_cfg_line()}\nexport function preprocessForModel() {{}}\n")
    (src / jsassets.CANONICAL[0]).write_text("export function ctcBeamDecode() {}\n")
    (src / jsassets.CANONICAL[1]).write_text(web)

    write_harnesses(smoke, tmp_path / "parity", src)
    stub = (tmp_path / "parity" / "mathwriting_ctc_web_noort.js").read_text()
    assert "const ort = null;" in stub
    assert jsassets.cfg_line(smoke) in stub                    # smoke constants in the stub...
    assert jsassets.full_cfg_line() not in stub
    write_harnesses(full, tmp_path / "parity_full", src)
    stub_full = (tmp_path / "parity_full" / "mathwriting_ctc_web_noort.js").read_text()
    assert jsassets.full_cfg_line() in stub_full               # ...full run: no-op
    assert (tmp_path / "parity" / "parity_check.mjs").read_text().count("buildGrammar(idx.vocab)") == 1


def test_run_harness_reports_missing_node_gracefully(tmp_path):
    # whatever the environment has: the function must return a result or None, never raise
    r = run_harness(tmp_path / "does_not_exist.mjs")
    assert r is None or r.returncode != 0