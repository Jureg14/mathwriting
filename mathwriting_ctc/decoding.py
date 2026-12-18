"""CTC prefix beam search + stack constraint — legacy §12, exact port.

Per prefix we keep p_blank / p_nonblank (log space) so repeated tokens are
handled correctly. Transitions per frame: blank | repeat-collapse |
repeat-via-blank | new token.

grammar kind "legacy": '{'->'}' and '\\begin{X}'->'\\end{X}' only (the v3.2 contract).
grammar kind "v2"    : + required '{' after '^' '_' '\\frac' (§7b scan), \\frac group
                       arity (phases 0..3), and \\langle/\\rangle pairing with a ket-bar rule.
  * a closer may only be emitted if it equals the stack top          (hard block)
  * an opener may only be emitted below max_depth                    (hard block)
  * the expected closer / required opener is ALWAYS a candidate      (rescues low-conf mass)
  * at EOS: score -= stack_pen * len(stack); autoclose appends missing closers
use_stack=False -> plain prefix beam search (no grammar).

Unlike the notebook there is NO global vocab: build the grammar once from the
run's tok2id (`build_grammar`) and pass it to every decode call. The JS module
mirrors this: buildBracketMaps (legacy) / buildGrammar (v2).

Preserved legacy quirk, deliberately: Python's "legacy" grammar dict carries
the \\langle/\\rangle pair and the required table (G_LEGACY == G_V2 in §12);
only the step machine differs between the kinds. The JS legacy maps do not —
the parity harness must therefore compare like with like (fixed in Phase 5).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

NEG = -1e30

#: §7b scan is the authority — keep in sync with the JS DEFAULT_REQUIRED_NEXT.
#: '\\sqrt' is NOT required-opener-safe: it precedes '[' in \\sqrt[n]{...} (3.7% of uses).
DEFAULT_REQUIRED_NEXT = ["^", "_", "\\frac"]

K_GROUP, K_ENV, K_LANGLE, K_FRAC = 0, 1, 2, 3            # frame kinds (mirror of the JS module)


def _lse(a, b):
    if a < b:
        a, b = b, a
    if a - b > 36.0:
        return a
    return a + math.log1p(math.exp(b - a))


# --------------------------------------------------------------------------- grammars
def build_bracket_maps(tok2id) -> dict:
    """Legacy pairs: '{' -> '}' and '\\begin{X}' -> '\\end{X}'."""
    openers = {}
    if "{" in tok2id and "}" in tok2id:
        openers[tok2id["{"]] = tok2id["}"]
    for t, i in tok2id.items():
        if t.startswith("\\begin{") and t.endswith("}"):
            end = "\\end{" + t[len("\\begin{"):-1] + "}"
            if end in tok2id:
                openers[i] = tok2id[end]
    return openers


def build_grammar(tok2id, required_next=None, kind: str = "v2") -> dict:
    """Full grammar dict. kind is carried so ctc_beam_decode can select the step machine."""
    if kind not in ("legacy", "v2"):
        raise ValueError(f"grammar kind must be legacy|v2, got {kind!r}")
    openers = dict(build_bracket_maps(tok2id))
    if "\\langle" in tok2id and "\\rangle" in tok2id:
        openers[tok2id["\\langle"]] = tok2id["\\rangle"]
    brace_o = tok2id.get("{", -1)
    required = {}
    if brace_o >= 0:
        for t in (DEFAULT_REQUIRED_NEXT if required_next is None else required_next):
            if t in tok2id:
                required[tok2id[t]] = brace_o
    return {"kind": kind, "open": openers, "closers": set(openers.values()), "required": required,
            "brace_o": brace_o, "brace_c": tok2id.get("}", -1),
            "frac": tok2id.get("\\frac", -1), "pipe": tok2id.get("|", -1),
            "langle": tok2id.get("\\langle", -1), "rangle": tok2id.get("\\rangle", -1)}


# --------------------------------------------------------------------------- step machines
def _legal(stack, c, max_depth, OPEN, CLOSERS):
    if c in CLOSERS:
        return bool(stack) and stack[-1] == c
    if c in OPEN:
        return len(stack) < max_depth
    return True


def _after(stack, c, OPEN):
    if c in OPEN:
        return stack + (OPEN[c],)
    return stack[:-1] if c in set(OPEN.values()) else stack


def _v2_step(st, pend, pipes, c, G, max_depth):
    """st: tuple of (kind, closer, phase, nested); pend: None | (tok, is_frac); pipes: int."""
    if pend is not None and c != pend[0]:
        return None
    top = st[-1] if st else None
    if c == G["pipe"]:
        return st, None, pipes + 1
    if c == G["rangle"]:
        if top is not None and top[0] == K_LANGLE:
            return st[:-1], None, pipes
        if pipes > 0:
            return st, None, pipes - 1
        return None
    if c == G["frac"]:
        if len(st) >= max_depth:
            return None
        p = (G["brace_o"], True) if G["brace_o"] >= 0 else None
        return st + ((K_FRAC, -1, 0, 0),), p, pipes
    if c in G["required"]:
        return st, (G["required"][c], False), pipes
    if c == G["brace_o"]:
        if pend is not None and pend[1] and top is not None and top[0] == K_FRAC and top[2] in (0, 2):
            return st[:-1] + ((K_FRAC, -1, top[2] + 1, 0),), None, pipes
        if len(st) >= max_depth:
            return None
        return st + ((K_GROUP, G["brace_c"], -1, 0),), None, pipes
    if c == G["brace_c"]:
        if top is None:
            return None
        if top[0] == K_FRAC:
            if top[3] > 0:
                return st[:-1] + ((K_FRAC, -1, top[2], top[3] - 1),), None, pipes
            if top[2] == 1:
                p = (G["brace_o"], True) if G["brace_o"] >= 0 else None
                return st[:-1] + ((K_FRAC, -1, 2, 0),), p, pipes
            if top[2] == 3:
                return st[:-1], None, pipes
            return None
        if top[0] == K_GROUP and top[1] == c:
            return st[:-1], None, pipes
        return None
    if c in G["closers"] and c != G["brace_c"] and c != G["rangle"]:
        if top is not None and top[0] == K_ENV and top[1] == c:
            return st[:-1], None, pipes
        return None
    if c == G["langle"]:          # BEFORE the env-opener branch: \\langle is in G["open"]
        if len(st) >= max_depth:
            return None
        return st + ((K_LANGLE, G["rangle"], -1, 0),), None, pipes
    if c in G["open"]:
        if len(st) >= max_depth:
            return None
        return st + ((K_ENV, G["open"][c], -1, 0),), None, pipes
    return st, None, pipes


def _v2_autoclose(ids, st, pend, G):
    out = list(ids)
    frames = list(st)
    if pend is not None and pend[0] >= 0:
        out.append(pend[0])
        top = frames[-1] if frames else None
        if pend[1] and top is not None and top[0] == K_FRAC and top[2] == 0:
            frames[-1] = (K_FRAC, -1, 1, 0)
        elif pend[1] and top is not None and top[0] == K_FRAC and top[2] == 2:
            frames[-1] = (K_FRAC, -1, 3, 0)
        else:
            frames.append((K_GROUP, G["brace_c"], -1, 0))
    for f in reversed(frames):
        if f[0] == K_FRAC:
            out.extend([G["brace_c"]] * f[3])
            if f[2] <= 1:
                out.extend([G["brace_c"], G["brace_o"], G["brace_c"]])
            else:
                out.append(G["brace_c"])
        else:
            out.append(f[1])
    return out


def stack_of(ids, grammar, max_depth: int = 99) -> tuple:
    """Debug/test helper (legacy step machine): the (legal) stack a token-id sequence leaves open."""
    OPEN, CLOSERS = grammar["open"], grammar["closers"]
    s = ()
    for c in ids:
        if _legal(s, c, max_depth, OPEN, CLOSERS):
            s = _after(s, c, OPEN)
    return s


# --------------------------------------------------------------------------- beam search
def ctc_beam_decode(logp, beam=16, topk=12, blank=0, blank_thresh=0.999,
                    use_stack=True, stack_pen=3.0, autoclose=True, max_depth=12,
                    grammar=None, return_hyps=False, nbest=1):
    """logp: [T, V] log-probs (float64) -> list of token ids.

    grammar: a dict from build_grammar() (kind selects the step machine).
    topk=0 -> all tokens; blank_thresh=1.0 -> exact.
    return_hyps=True -> {prefix: final score}; nbest>1 -> ranked, deduped after autoclose.
    """
    if grammar is None:
        raise ValueError("ctc_beam_decode needs a grammar built from the run's tok2id "
                         "(build_grammar); there is no global vocab anymore")
    logp = np.asarray(logp, dtype=np.float64)
    T, V = logp.shape
    G = grammar
    is_v2 = G["kind"] == "v2"
    OPEN, CLOSERS = G["open"], G["closers"]
    thresh = math.log(blank_thresh)
    H = {(): (0.0, NEG, (), None, 0)}          # ids -> (pb, pnb, st, pend, pipes)
    for t in range(T):
        pt = logp[t]
        row = pt.tolist()
        if topk and topk < V - 1:
            cand = (np.lexsort((np.arange(1, V), -pt[1:]))[:topk] + 1).tolist()
        else:
            cand = list(range(1, V))
        cand_set = set(cand)
        NH = {}

        def put(ids, pb, pnb, st, pend, pipes):
            h = NH.get(ids)
            if h is None:
                NH[ids] = [pb, pnb, st, pend, pipes]
            else:
                h[0] = _lse(h[0], pb)
                h[1] = _lse(h[1], pnb)

        if row[blank] > thresh:
            for ids, (pb, pnb, st, pend, pipes) in H.items():
                NH[ids] = [_lse(pb, pnb) + row[blank], NEG, st, pend, pipes]
        else:
            lb = row[blank]
            for ids, (pb, pnb, st, pend, pipes) in H.items():
                ptot = _lse(pb, pnb)
                cs = cand
                if use_stack:
                    extra = []
                    if is_v2:
                        top = st[-1] if st else None
                        if top is not None and top[0] != K_FRAC and top[1] >= 0:
                            extra.append(top[1])
                        if pend is not None:
                            extra.append(pend[0])
                    elif st:
                        extra.append(st[-1])
                    for e in extra:
                        if e not in cand_set and e not in cs:
                            cs = cs + [e]
                put(ids, ptot + lb, NEG, st, pend, pipes)                  # 1) blank
                if ids:
                    last = ids[-1]
                    put(ids, NEG, pnb + row[last], st, pend, pipes)        # 2) repeat collapses
                    if not use_stack:                                      # 3) repeat via blank
                        put(ids + (last,), NEG, pb + row[last], (), None, 0)
                    elif is_v2:
                        s2 = _v2_step(st, pend, pipes, last, G, max_depth)
                        if s2 is not None:
                            put(ids + (last,), NEG, pb + row[last], s2[0], s2[1], s2[2])
                    elif _legal(st, last, max_depth, OPEN, CLOSERS):
                        put(ids + (last,), NEG, pb + row[last], _after(st, last, OPEN), None, 0)
                for c in cs:                                               # 4) extend
                    if ids and c == ids[-1]:
                        continue
                    if not use_stack:
                        put(ids + (c,), NEG, ptot + row[c], (), None, 0)
                    elif is_v2:
                        s2 = _v2_step(st, pend, pipes, c, G, max_depth)
                        if s2 is not None:
                            put(ids + (c,), NEG, ptot + row[c], s2[0], s2[1], s2[2])
                    elif _legal(st, c, max_depth, OPEN, CLOSERS):
                        put(ids + (c,), NEG, ptot + row[c], _after(st, c, OPEN), None, 0)
        H = dict(sorted(NH.items(), key=lambda kv: (-_lse(kv[1][0], kv[1][1]), kv[0]))[:beam])

    def final(pb, pnb, st):
        s = _lse(pb, pnb)
        return s - stack_pen * len(st) if use_stack else s

    if return_hyps:
        return {ids: final(pb, pnb, st) for ids, (pb, pnb, st, _pd, _pp) in H.items()}

    def _closed(ids, st, pend):
        if not use_stack or not autoclose:
            return list(ids)
        if is_v2:
            return _v2_autoclose(ids, st, pend, G)
        return list(ids) + list(st[::-1])

    if nbest and nbest > 1:
        ranked = sorted(((final(pb, pnb, st), ids, st, pend)
                         for ids, (pb, pnb, st, pend, _pp) in H.items()),
                        key=lambda x: (-x[0], x[1]))
        seen, out = set(), []
        for s, ids, st, pend in ranked:
            key = tuple(_closed(ids, st, pend))
            if key in seen:
                continue
            seen.add(key)
            out.append(dict(ids=list(key), score=s, raw=list(ids)))
            if len(out) >= nbest:
                break
        return out

    best_ids, best_score, best_st, best_pend = (), NEG, (), None
    for ids, (pb, pnb, st, pend, _pp) in H.items():
        s = final(pb, pnb, st)
        if s > best_score:
            best_ids, best_score, best_st, best_pend = ids, s, st, pend
    return _closed(best_ids, best_st, best_pend)


# --------------------------------------------------------------------------- batch helpers (torch lazy)
def greedy_decode_batch(logits, seq_lens, vocab_size, blank=0, unk=1):
    """logits [B, T, V], seq_lens [B] -> list of token-id lists (collapsed, no blank)."""
    import torch

    ids = logits.argmax(-1)
    ids = torch.where(ids < vocab_size, ids, torch.full_like(ids, unk))
    out = []
    for b in range(ids.size(0)):
        seq = ids[b, : int(seq_lens[b])].tolist()
        seq = [k for k, _ in itertools.groupby(seq)]
        out.append([i for i in seq if i != blank])
    return out


def beam_decode_batch(logits, seq_lens, grammar, beam=16, topk=12, blank=0, blank_thresh=0.999,
                      use_stack=True, stack_pen=3.0, autoclose=True, max_depth=12):
    """Same calling shape as greedy_decode_batch -> usable as decode_fn everywhere."""
    import torch

    lp = logits.detach().to("cpu", torch.float64).log_softmax(-1).numpy()
    return [ctc_beam_decode(lp[b, : int(seq_lens[b])], beam=beam, topk=topk, blank=blank,
                            blank_thresh=blank_thresh, use_stack=use_stack,
                            stack_pen=stack_pen, autoclose=autoclose, max_depth=max_depth,
                            grammar=grammar)
            for b in range(lp.shape[0])]