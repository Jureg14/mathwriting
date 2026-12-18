"""Required-opener invariant scan — legacy §7b, as a report instead of inline asserts.

The decoder skips tokens absent from the vocab, so a tiny excerpt legitimately has
no evidence for the core invariants; `strict=False` (smoke) collects issues instead
of raising. On full data the gate stays hard: a violated invariant means
DEFAULT_REQUIRED_NEXT must change in BOTH decode.py and the JS decoder.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

#: '\\sqrt' out: followed by '[' in \\sqrt[n]{...} (3.7% of uses)
CORE = ["^", "_", "\\frac"]

_ZERO_TOKENS = ("scanned 0 tokens across {n:,} sequences — the label lists are empty. "
                "This is a data-loading problem (wrong dataset root, stale zero-sample "
                "cache, missing dataset), not a grammar violation: fix the data and re-run "
                "the data stage. Nothing here indicts DEFAULT_REQUIRED_NEXT.")
_ZERO_USE = ("{t!r}: 0 uses in the loaded labels — nothing to verify. Do NOT remove it "
             "from DEFAULT_REQUIRED_NEXT on this evidence: the decoder skips tokens absent "
             "from the vocab, and the committed full-data scan shows the core invariants "
             "hold ('^': 458,273 uses, '{{': 100.0%; '_': 640,500; '\\frac': 328,901). "
             "This is a data problem — re-run the data stage on the full training mix.")
_FOLLOWERS = ("{t!r} ({n:,} uses) is followed by {f} in the training labels — REMOVE it "
              "from DEFAULT_REQUIRED_NEXT (decode.py AND src/mathwriting-ctc-decode.js)")


@dataclass
class ScanResult:
    uses: collections.Counter
    followers: dict
    safe: list[str]
    issues: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def render(self) -> str:
        out = list(self.lines)
        out.append("\nauthoritative required-opener list (support >= min, always followed by '{'):")
        import json
        out.append(json.dumps(self.safe))
        out.append("\nPaste into src/mathwriting-ctc-decode.js DEFAULT_REQUIRED_NEXT (and keep")
        out.append("decode.py's DEFAULT_REQUIRED_NEXT identical). The JS ships the conservative")
        out.append("core; this scan is the authority — run it on every vocabulary change.")
        for msg in self.issues:
            out.append(f"SCAN ISSUE: {msg}")
        return "\n".join(out)


#: tokens that CLOSE a construct must never become required openers, even when a
#: local corpus always happens to follow them with '{' (e.g. '}{' across rows)
_CLOSERS = {"}", "]", "\\}", "\\rangle"}


def required_opener_scan(label_lists, *, strict: bool = True, min_support: int = 30) -> ScanResult:
    followers = collections.defaultdict(collections.Counter)
    uses = collections.Counter()
    for split in label_lists:
        if split is None:
            continue
        for toks in split:
            uses.update(toks)
            for a, b in zip(toks, toks[1:]):
                followers[a][b] += 1

    res = ScanResult(uses=uses, followers=followers, safe=[])
    total_tokens = sum(uses.values())
    if total_tokens == 0:
        msg = _ZERO_TOKENS.format(n=sum(len(s) for s in label_lists if s))
        if strict:
            raise AssertionError(msg)
        res.issues.append(msg)
        return res

    res.lines.append(f"{'token':<16} {'uses':>9}  follower distribution")
    for t in CORE + sorted(k for k in followers
                           if k.startswith("\\") and k not in CORE and uses[k] >= min_support):
        f = followers.get(t)
        if not f:
            res.lines.append(f"{t:<16} {uses.get(t, 0):>9}  (never followed by anything)")
            continue
        total = sum(f.values())
        dist = ", ".join(f"{k!r}: {v * 100 / total:.1f}%" for k, v in f.most_common(4))
        res.lines.append(f"{t:<16} {uses[t]:>9}  {dist}")

    for t in CORE:
        f = followers.get(t, collections.Counter())
        n = uses.get(t, 0)
        if n == 0:
            msg = _ZERO_USE.format(t=t)
            if strict:
                raise AssertionError(msg)
            res.issues.append(msg)
        elif set(f) != {"{"}:
            msg = _FOLLOWERS.format(t=t, n=n, f=sorted(set(f)))
            if strict:
                raise AssertionError(msg)
            res.issues.append(msg)

    res.safe = sorted(t for t, f in followers.items()
                      if uses[t] >= min_support and set(f) == {"{"}
                      and t not in _CLOSERS and not t.startswith("\\begin"))
    return res