import pytest

from mathwriting_ctc.data.scan import CORE, required_opener_scan

GOOD = [["x", "^", "{", "2", "}"],
        ["\\frac", "{", "1", "}", "{", "2", "}"],
        ["a", "_", "{", "i", "}"]]


def test_core_invariants_pass():
    res = required_opener_scan([GOOD], strict=True)
    assert not res.issues
    assert "^" in CORE and res.uses["^"] == 1


def test_safe_list_needs_support():
    res = required_opener_scan([GOOD], strict=True, min_support=1)
    assert res.safe == sorted(["^", "_", "\\frac"])
    res30 = required_opener_scan([GOOD], strict=True)          # default support 30
    assert res30.safe == []


def test_violation_raises_in_strict_mode():
    with pytest.raises(AssertionError, match="REMOVE it from DEFAULT_REQUIRED_NEXT"):
        required_opener_scan([[ "^", "x"]], strict=True)


def test_violation_is_a_report_in_smoke_mode():
    res = required_opener_scan([["^", "x"]], strict=False)
    assert any("REMOVE" in m for m in res.issues)


def test_zero_use_core_token():
    with pytest.raises(AssertionError, match="data problem"):
        required_opener_scan([[["x"]][0]], strict=True)          # no ^ _ \frac at all
    res = required_opener_scan([["x"]], strict=False)
    assert len(res.issues) == len(CORE)


def test_empty_labels_strict():
    with pytest.raises(AssertionError, match="scanned 0 tokens"):
        required_opener_scan([[]], strict=True)


def test_render_contains_the_paste_ready_list():
    text = required_opener_scan([GOOD], strict=True, min_support=1).render()
    assert "authoritative required-opener list" in text and '"^"' in text