import textwrap

import pytest

from tools.extract_js import extract


def _fake_legacy(decode_js="export const x = 1;\n", web_js_body=None):
    web = web_js_body or "const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };\nrest\n"
    return textwrap.dedent(f"""
        DECODE_JS = r'''{decode_js}'''
        WEB_JS = r'''{web}'''
        WEB_JS = WEB_JS.replace(
            "const CFG = {{ HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 }};",
            f"const CFG = {{ HZ: {{50}}, MAX_POINTS: {{1200}}, FEATURES: {{8}}, PAD_CH: {{7}}, BLANK: {{0}} }};")
    """)


def test_extract_and_replay_replace(tmp_path):
    src = _fake_legacy()
    vals = extract(src)
    assert vals["DECODE_JS"] == "export const x = 1;\n"
    # full defaults make the injection a no-op, so replay == original
    assert "const CFG = { HZ: 50" in vals["WEB_JS"]


def test_extract_rejects_missing_targets():
    with pytest.raises(SystemExit):
        extract("X = 1\n")