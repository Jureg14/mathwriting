from mathwriting_ctc.data.inkml import tokenize_expression


def test_frac():
    assert tokenize_expression(r"\frac{1}{2}") == ["\\frac", "{", "1", "}", "{", "2", "}"]


def test_notebook_selftest_expression():
    # legacy §5 self-test string, fully expanded
    got = tokenize_expression(r"\frac{\alpha}{2}\begin{matrix}1&0\\0&1\end{matrix}\notin\mathbb{R}")
    assert got == ["\\frac", "{", "\\alpha", "}", "{", "2", "}",
                   "\\begin{matrix}", "1", "&", "0", "\\", "\\", "0", "&", "1",
                   "\\end{matrix}", "\\notin", "\\mathbb{R}"]


def test_nth_root_keeps_bracket_free():
    assert tokenize_expression(r"\sqrt[3]{x}") == ["\\sqrt", "[", "3", "]", "{", "x", "}"]


def test_empty():
    assert tokenize_expression("") == []