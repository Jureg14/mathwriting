import pytest

from tools.extract_js import extract


def _fake_legacy(decode_js="export const x = 1;\n", web_js_body=None):
    """A miniature monolith: WEB_JS assigned, then the §23 f-string injection.
    The f-string interpolates plain constants — under full defaults it must render
    the CFG line byte-identically (the no-op replay contract)."""
    web = web_js_body or "const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };\nrest\n"
    return ("DECODE_JS = r'''@D@'''\n"
            "WEB_JS = r'''@W@'''\n"
            "WEB_JS = WEB_JS.replace(\n"
            '    "const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };",\n'
            '    f"const CFG = {{ HZ: {50}, MAX_POINTS: {1200}, FEATURES: {8}, PAD_CH: {7}, BLANK: {0} }};");\n'
            ).replace("@D@", decode_js).replace("@W@", web)


def test_extract_and_replay_replace(tmp_path):
    vals = extract(_fake_legacy())
    assert vals["DECODE_JS"] == "export const x = 1;\n"
    # full defaults make the injection a no-op, so replay == original
    assert "const CFG = { HZ: 50" in vals["WEB_JS"]
    assert vals["WEB_JS"].count("{50}") == 0


def test_extract_fstring_with_cfg_attributes(tmp_path):
    # the real monolith templates CFG.HZ / CFG.MAX_POINTS / CFG.FEATURES_V2 / PAD_CH / BLANK
    src = (
        "DECODE_JS = 'd'\n"
        "WEB_JS = 'const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };'\n"
        "WEB_JS = WEB_JS.replace(\n"
        '    "const CFG = { HZ: 50, MAX_POINTS: 1200, FEATURES: 8, PAD_CH: 7, BLANK: 0 };",\n'
        '    f"const CFG = {{ HZ: {CFG.HZ}, MAX_POINTS: {CFG.MAX_POINTS}, FEATURES: {CFG.FEATURES_V2}, '
        'PAD_CH: {PAD_CH}, BLANK: {BLANK} }};");\n'
    )
    vals = extract(src)
    assert vals["WEB_JS"].count("{ HZ: 50") == 1


def test_extract_rejects_unknown_fstring_field():
    src = (
        "DECODE_JS = 'd'\n"
        "WEB_JS = 'x'\n"
        "WEB_JS = WEB_JS.replace('x', f'{OTHER}');\n"
    )
    with pytest.raises(SystemExit, match="f-string"):
        extract(src)


def test_extract_rejects_missing_targets():
    with pytest.raises(SystemExit):
        extract("X = 1\n")