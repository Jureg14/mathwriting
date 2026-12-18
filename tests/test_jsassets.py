import pytest

from mathwriting_ctc import jsassets
from mathwriting_ctc.config import Config
from mathwriting_ctc.paths import resolve

FULL_LINE = jsassets.full_cfg_line()
WEB = ("import * as ort from 'onnxruntime-web';\n"
       f"{FULL_LINE}\nexport async function recognize() {{}}\n")
DECODE = "export function ctcBeamDecode() {}\n"


@pytest.fixture()
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / jsassets.CANONICAL[0]).write_text(DECODE)
    (d / jsassets.CANONICAL[1]).write_text(WEB)
    return d


def _paths(tmp_path):
    paths, _, _ = resolve(Config.build("smoke"), run_dir=tmp_path / "run",
                          data_dir=tmp_path / "data", platform="local")
    return paths


def test_emit_is_byte_identical_to_canonical(src, tmp_path):
    for mode in ("full", "smoke"):
        paths = _paths(tmp_path / mode)
        rep = jsassets.emit(Config.build(mode), paths, src_dir=src)
        assert rep["mathwriting_ctc_decode.js"]["bytes"] == len(DECODE)
        got = (paths.artifacts_dir / "mathwriting_ctc_web.js").read_text()
        assert got == WEB                                   # wrapper never re-templated...
        assert "MAX_POINTS: 1200" in got                    # ...even in smoke
    assert rep["note"]                                      # smoke explains why


def test_drifted_cfg_line_is_refused(src, tmp_path):
    (src / jsassets.CANONICAL[1]).write_text(WEB.replace("MAX_POINTS: 1200", "MAX_POINTS: 999"))
    with pytest.raises(RuntimeError, match="drifted"):
        jsassets.emit(Config.build("full"), _paths(tmp_path), src_dir=src)


def test_missing_canonical_points_at_extract_js(tmp_path):
    with pytest.raises(FileNotFoundError, match="extract_js"):
        jsassets.verify_canonical(tmp_path / "nope")