"""Vocabulary construction — legacy §7. blank=0, unk=1, sorted token tail."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BLANK, UNK = 0, 1


def build_vocab(train_labels, symbol_labels=(), min_token_count: int = 3):
    """Returns (vocab list, Counter). Tokens seen >= min_token_count in train (+symbols)."""
    counter = Counter(t for toks in train_labels for t in toks)
    counter.update(t for toks in symbol_labels for t in toks)
    vocab = ["<blank>", "<unk>"] + sorted(t for t, c in counter.items() if c >= min_token_count)
    return vocab, counter


def make_maps(vocab) -> tuple[dict, dict]:
    tok2id = {t: i for i, t in enumerate(vocab)}
    id2tok = {i: t for i, t in enumerate(vocab)}
    assert len(id2tok) == len(vocab) and max(id2tok) == len(vocab) - 1
    assert vocab[BLANK] == "<blank>", "CTC blank must be vocab id 0"
    return tok2id, id2tok


def encode(tokens, tok2id, unk: int = UNK) -> list[int]:
    return [tok2id.get(t, unk) for t in tokens]


def save_vocab(path: Path, vocab) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, ensure_ascii=False))


def load_vocab(path: Path) -> list[str]:
    return json.loads(Path(path).read_text())