from mathwriting_ctc.data.vocab import BLANK, UNK, build_vocab, encode, make_maps


def test_min_count_and_order():
    labels = [["x", "x", "y"], ["y", "z"], ["\\frac", "\\frac", "\\frac"]]
    vocab, counter = build_vocab(labels, min_token_count=2)
    assert vocab[:2] == ["<blank>", "<unk>"]
    assert vocab[2:] == sorted(["x", "y", "\\frac"])          # sorted tail, z dropped
    assert counter["z"] == 1


def test_symbols_extend_the_vocab():
    vocab, _ = build_vocab([["x", "x"]], symbol_labels=[["\\odot"]], min_token_count=1)
    assert "\\odot" in vocab


def test_maps_and_encode():
    vocab = ["<blank>", "<unk>", "x", "y"]
    tok2id, id2tok = make_maps(vocab)
    assert tok2id["<blank>"] == BLANK == 0 and tok2id["<unk>"] == UNK == 1
    assert encode(["x", "q", "y"], tok2id) == [2, UNK, 3]     # OOV -> <unk>