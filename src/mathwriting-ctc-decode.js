
// mathwriting_ctc_decode.js - pure CTC decoders for the MathWriting model.
// No onnxruntime / DOM dependency: runs in the browser AND in Node (parity_check.mjs).
// Exact port of the notebook's Python decoder:
//   greedy_decode_batch()                                   -> greedyDecode()
//   ctc_beam_decode(use_stack=True, stack_pen=3, autoclose)  -> ctcBeamDecode()
// Verified identical to the Python decoder by §24 (parity_check.mjs) - re-run it after ANY edit here.
//
// Two stack grammars (pick with buildBracketMaps / buildGrammar, A/B via
// opts.grammar === "legacy" on the bridge):
//
//   legacy (v3.2) - '{' -> '}' and '\begin{X}' -> '\end{X}' only. Hard-blocks
//       stray closers, always offers the expected one, autocloses at EOS.
//
//   v2 (v0.49) - everything legacy does, plus the label grammar of MathWriting's
//       normalised training targets:
//     1. Required openers: '^', '_', '\frac' are ALWAYS followed by '{'
//        in the labels (§7b invariant scan proves it over the full training set).
//        '\sqrt' is deliberately absent: it precedes '[' in the \sqrt[n]{...}
//        nth-root form (3.7% of its uses), so '{' must stay free after it.
//        After such a token the beam makes '{' the only legal continuation and
//        offers it even outside the top-k - the dropped-brace failure mode
//        ("x^2" decoded as x^2, "\frac{a}b" with the second '{' lost) is
//        repaired from the acoustic mass the greedy argmax used to discard.
//     2. \frac arity: the frame tracks group1/group2 as phases, so at EOS
//        "\frac{a}" autocloses to the RENDERABLE "\frac{a}{}" instead of the
//        KaTeX-rejected "\frac{a}".
//     3. \langle / \rangle pairing (like begin/end), and a bare '\rangle' is
//        only legal when a '|' (ket bar) is open on the same path.
//
// NOT constrained (deliberately): '\{' / '\}' are literal braces; '\left' /
// '\right' do not exist in this vocab (MathWriting strips them); '(' ')' '['
// ']' and '|' as absolute-value bars stay free — '|' only acts as ket state
// for '\rangle' legality. The authoritative required-opener list comes from the
// §7b invariant scan (run it whenever the vocabulary changes).

export const NEG = -1e30;

// logaddexp - identical to the Python _lse, including the 36-nat shortcut.
export function lse(a, b) {
  if (a < b) { const t = a; a = b; b = t; }
  if (a - b > 36.0) return a;
  return a + Math.log1p(Math.exp(b - a));
}

// ---------------------------------------------------------------------------
// Grammar builders
// ---------------------------------------------------------------------------

// legacy (v3.2): '{' -> '}' and '\begin{X}' -> '\end{X}' (atomic tokens in this
// tokenizer). '\{' / '\}' are LITERAL braces and deliberately never touch the
// stack. Kept byte-compatible with the shipped v3.2 behaviour so the A/B and
// the §12/§24 batteries can pin the baseline.
export function buildBracketMaps(vocab) {
  const id = new Map();
  for (let i = 0; i < vocab.length; i++) if (!id.has(vocab[i])) id.set(vocab[i], i);
  const open = new Map();
  if (id.has('{') && id.has('}')) open.set(id.get('{'), id.get('}'));
  for (const [tok, i] of id) {
    if (tok.startsWith('\\begin{') && tok.endsWith('}')) {
      const end = '\\end{' + tok.slice(7, -1) + '}';
      if (id.has(end)) open.set(i, id.get(end));
    }
  }
  return { kind: "legacy", open, closers: new Set(open.values()) };
}

// Tokens that are ALWAYS followed by '{' in the normalised training labels.
// '^' / '_' / '\frac' are guaranteed by the MathWriting label normalisation
// (§5: "sub/superscripts braced and ordered"). '\sqrt' is deliberately NOT
// here: the §7b scan over the full 630k training labels shows it is followed
// by '[' in 3.7% of uses (the \sqrt[n]{...} nth-root form), so '{' must stay
// free after it. The §7b invariant scan is the authority: it prints the safe
// list as a paste-ready snippet. Extend here, never inline.
export const DEFAULT_REQUIRED_NEXT = ["^", "_", "\\frac"];

// Frame kinds for the v2 stack.
const K_GROUP = 0; // '{'        -> closer '}'
const K_ENV = 1; //   \begin{X}  -> closer \end{X}
const K_LANGLE = 2; // \langle    -> closer \rangle
const K_FRAC = 3; //  \frac      -> phases: 0 expect '{'g1, 1 in g1(n nested),
//                  2 expect '{'g2, 3 in g2(n nested)

// v2 grammar: legacy pairs + \langle/\rangle + the required-opener table +
// the ids the step machine needs. Works on any vocab (missing tokens simply
// don't constrain).
export function buildGrammar(vocab, opts = {}) {
  const id = new Map();
  for (let i = 0; i < vocab.length; i++) if (!id.has(vocab[i])) id.set(vocab[i], i);
  const open = new Map();
  if (id.has('{') && id.has('}')) open.set(id.get('{'), id.get('}'));
  for (const [tok, i] of id) {
    if (tok.startsWith('\\begin{') && tok.endsWith('}')) {
      const end = '\\end{' + tok.slice(7, -1) + '}';
      if (id.has(end)) open.set(i, id.get(end));
    }
  }
  if (id.has('\\langle') && id.has('\\rangle')) {
    open.set(id.get('\\langle'), id.get('\\rangle'));
  }
  const closers = new Set(open.values());

  const braceO = id.has('{') ? id.get('{') : -1;
  const braceC = id.has('}') ? id.get('}') : -1;
  const requiredNext = new Map();
  if (braceO >= 0) {
    for (const tok of opts.requiredNext ?? DEFAULT_REQUIRED_NEXT) {
      if (id.has(tok)) requiredNext.set(id.get(tok), braceO);
    }
  }
  return {
    kind: "v2",
    open,
    closers,
    requiredNext,
    braceO,
    braceC,
    frac: id.has('\\frac') ? id.get('\\frac') : -1,
    pipe: id.has('|') ? id.get('|') : -1,
    langle: id.has('\\langle') ? id.get('\\langle') : -1,
    rangle: id.has('\\rangle') ? id.get('\\rangle') : -1,
  };
}

// [T,V] logits -> [T,V] float64 log-probs (same formula as torch.log_softmax).
export function logSoftmax(logits, T, V) {
  const out = new Float64Array(T * V);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let mx = -Infinity;
    for (let c = 0; c < V; c++) if (logits[o + c] > mx) mx = logits[o + c];
    let s = 0;
    for (let c = 0; c < V; c++) s += Math.exp(logits[o + c] - mx);
    const lz = mx + Math.log(s);
    for (let c = 0; c < V; c++) out[o + c] = logits[o + c] - lz;
  }
  return out;
}

// argmax -> collapse repeats -> drop blank. Fast fallback / A-B baseline.
export function greedyDecode(logits, T, V, blank = 0) {
  const out = [];
  let prev = -1;
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let best = 0, bestv = -Infinity;
    for (let c = 0; c < V; c++) { const v = logits[o + c]; if (v > bestv) { bestv = v; best = c; } }
    if (best !== prev && best !== blank) out.push(best);
    prev = best;
  }
  return out;
}

// lexicographic comparison, matching Python's tuple ordering (shorter prefix first).
function cmpIds(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  return a.length - b.length;
}

// ---------------------------------------------------------------------------
// v2 step machine: one emitted token -> next stack state, or null if illegal.
// st: array of frames {k, c, ph, n}; pend: null | {tok, frac}; pipes: int.
// ---------------------------------------------------------------------------
function v2Step(st, pend, pipes, c, G, maxDepth) {
  if (pend && c !== pend.tok) return null; // required opener pending: c must be '{'
  const top = st.length ? st[st.length - 1] : null;

  if (c === G.pipe) return { st, pend: null, pipes: pipes + 1 };

  if (c === G.rangle) {
    if (top && top.k === K_LANGLE) return { st: st.slice(0, -1), pend: null, pipes };
    if (pipes > 0) return { st, pend: null, pipes: pipes - 1 }; // |x> bar consumed
    return null; // stray \rangle with nothing open
  }

  if (c === G.frac) {
    if (st.length >= maxDepth) return null;
    const n = st.slice();
    n.push({ k: K_FRAC, c: -1, ph: 0, n: 0 });
    return { st: n, pend: G.braceO >= 0 ? { tok: G.braceO, frac: true } : null, pipes };
  }

  if (G.requiredNext.has(c)) return { st, pend: { tok: G.requiredNext.get(c), frac: false }, pipes };

  if (c === G.braceO) {
    // \frac's own group braces are absorbed by the frac frame; every other '{'
    // (wrapper args, nested groups) pushes a group frame.
    if (pend && pend.frac && top && top.k === K_FRAC && (top.ph === 0 || top.ph === 2)) {
      const n = st.slice();
      n[n.length - 1] = { k: K_FRAC, c: -1, ph: top.ph + 1, n: 0 };
      return { st: n, pend: null, pipes };
    }
    if (st.length >= maxDepth) return null;
    const n = st.slice();
    n.push({ k: K_GROUP, c: G.braceC, ph: -1, n: 0 });
    return { st: n, pend: null, pipes };
  }

  if (c === G.braceC) {
    if (!top) return null;
    if (top.k === K_FRAC) {
      if (top.n > 0) {
        const n = st.slice();
        n[n.length - 1] = { k: K_FRAC, c: -1, ph: top.ph, n: top.n - 1 };
        return { st: n, pend: null, pipes };
      }
      if (top.ph === 1) {
        const n = st.slice();
        n[n.length - 1] = { k: K_FRAC, c: -1, ph: 2, n: 0 };
        // group1 closed: group2's '{' is now the required next token
        return { st: n, pend: G.braceO >= 0 ? { tok: G.braceO, frac: true } : null, pipes };
      }
      if (top.ph === 3) return { st: st.slice(0, -1), pend: null, pipes }; // frac complete
      return null; // '}' with no open group inside \frac
    }
    if (top.k === K_GROUP && top.c === c) return { st: st.slice(0, -1), pend: null, pipes };
    return null; // env/langle on top: '}' has no matching frame
  }

  if (G.closers.has(c)) {
    // remaining closers are environment ends (\end{X})
    if (top && top.k === K_ENV && top.c === c) return { st: st.slice(0, -1), pend: null, pipes };
    return null;
  }

  if (c === G.langle) {
    // must be tested BEFORE the generic env-opener branch: \langle is in the
    // open map (so \rangle counts as a closer) but pushes a K_LANGLE frame.
    if (st.length >= maxDepth) return null;
    const n = st.slice();
    n.push({ k: K_LANGLE, c: G.rangle, ph: -1, n: 0 });
    return { st: n, pend: null, pipes };
  }

  if (G.open.has(c)) {
    if (st.length >= maxDepth) return null;
    const n = st.slice();
    n.push({ k: K_ENV, c: G.open.get(c), ph: -1, n: 0 });
    return { st: n, pend: null, pipes };
  }

  return { st, pend: null, pipes }; // plain token: clears any (impossible) pend
}

// v2 EOS autoclose: the pending '{', then per-frame closers innermost-first.
// A \frac frame contributes its nested closers, then the missing group(s) —
// so "\frac{a}" repairs to the renderable "\frac{a}{}" rather than the
// KaTeX-rejected "\frac{a}".
function v2Autoclose(ids, st, pend, G) {
  const out = ids.slice();
  const frames = st.slice();
  if (pend && pend.tok >= 0) {
    out.push(pend.tok);
    const top = frames[frames.length - 1];
    if (pend.frac && top && top.k === K_FRAC && top.ph === 0) {
      frames[frames.length - 1] = { k: K_FRAC, c: -1, ph: 1, n: 0 }; // pend '{' opened group1
    } else if (pend.frac && top && top.k === K_FRAC && top.ph === 2) {
      frames[frames.length - 1] = { k: K_FRAC, c: -1, ph: 3, n: 0 }; // pend '{' opened group2
    } else {
      frames.push({ k: K_GROUP, c: G.braceC, ph: -1, n: 0 }); // virtual innermost group
    }
  }
  for (let i = frames.length - 1; i >= 0; i--) {
    const f = frames[i];
    if (f.k === K_FRAC) {
      for (let j = 0; j < f.n; j++) out.push(G.braceC);
      if (f.ph <= 1) out.push(G.braceC, G.braceO, G.braceC); // close g1, emit empty g2
      else out.push(G.braceC); // ph 2 (pend '{' already pushed) or ph 3
    } else {
      out.push(f.c); // group '}', env '\end{X}', langle '\rangle'
    }
  }
  return out;
}

// CTC prefix beam search + stack constraint.
//   logp: Float64Array [T*V];  grammar: buildBracketMaps (legacy) | buildGrammar (v2)
export function ctcBeamDecode(logp, T, V, grammar, opts = {}) {
  const beam        = opts.beam        ?? 16;
  const topk        = opts.topk        ?? 12;
  const blank       = opts.blank       ?? 0;
  const blankThresh = opts.blankThresh ?? 0.999;
  const useStack    = opts.useStack    ?? true;
  const stackPen    = opts.stackPen    ?? 3.0;
  const autoclose   = opts.autoclose   ?? true;
  const maxDepth    = opts.maxDepth    ?? 12;
  const v2 = useStack && grammar.kind === "v2";
  const OPEN = grammar.open, CLOSERS = grammar.closers;
  const thresh = Math.log(blankThresh);

  // --- legacy strategy (byte-compatible with v3.2) ---
  const legacyLegal = (st, c) => {
    if (CLOSERS.has(c)) return st.length > 0 && st[st.length - 1] === c;
    if (OPEN.has(c))    return st.length < maxDepth;
    return true;
  };
  const legacyAfter = (st, c) => {
    if (OPEN.has(c))    { const n = st.slice(); n.push(OPEN.get(c)); return n; }
    if (CLOSERS.has(c)) return st.slice(0, -1);
    return st;
  };

  // --- v2 strategy ---
  const v2Emit = (st, pend, pipes, c) =>
    v2Step(st, pend, pipes, c, grammar, maxDepth);
  const v2Expected = (st, pend) => {
    // tokens to offer even outside the top-k: the expected closer of the top
    // frame (never for \frac — its pend covers it) and the pending '{'.
    const extra = [];
    const top = st.length ? st[st.length - 1] : null;
    if (top && top.k !== K_FRAC && top.c >= 0) extra.push(top.c);
    if (pend) extra.push(pend.tok);
    return extra;
  };
  const v2Closed = (ids, st, pend) =>
    autoclose ? v2Autoclose(ids, st, pend, grammar) : ids.slice();

  // key = ids.join(','), built incrementally (much cheaper than re-joining).
  let H = new Map([['', { ids: [], key: '', pb: 0.0, pnb: NEG, st: [], pend: null, pipes: 0, score: 0 }]]);

  for (let t = 0; t < T; t++) {
    const o = t * V;
    const lb = logp[o + blank];
    const NH = new Map();

    if (lb > thresh) {
      // blank-dominated frame: only the blank transition survives pruning
      for (const h of H.values()) {
        NH.set(h.key, { ids: h.ids, key: h.key, pb: lse(h.pb, h.pnb) + lb,
                        pnb: NEG, st: h.st, pend: h.pend, pipes: h.pipes, score: 0 });
      }
    } else {
      let cand;
      if (topk && topk < V - 1) {
        const all = new Array(V - 1);
        for (let c = 1; c < V; c++) all[c - 1] = c;
        all.sort((a, b) => { const d = logp[o + b] - logp[o + a]; return d !== 0 ? d : a - b; });
        cand = all.slice(0, topk);
      } else {
        cand = new Array(V - 1);
        for (let c = 1; c < V; c++) cand[c - 1] = c;
      }
      const candSet = new Set(cand);
      const put = (ids, key, pb, pnb, st, pend, pipes) => {
        const h = NH.get(key);
        if (h === undefined) NH.set(key, { ids, key, pb, pnb, st, pend, pipes, score: 0 });
        else { h.pb = lse(h.pb, pb); h.pnb = lse(h.pnb, pnb); }
      };

      for (const h of H.values()) {
        const ids = h.ids, key = h.key, pb = h.pb, pnb = h.pnb;
        const st = h.st, pend = h.pend, pipes = h.pipes;
        const ptot = lse(pb, pnb);
        let cs = cand;
        if (useStack) {
          const extra = v2 ? v2Expected(st, pend)
                           : (st.length ? [st[st.length - 1]] : []);
          for (const e of extra) {
            if (!candSet.has(e) && !cs.includes(e)) cs = cs.concat([e]); // always offer
          }
        }
        put(ids, key, ptot + lb, NEG, st, pend, pipes);            // 1) blank
        if (ids.length) {
          const last = ids[ids.length - 1];
          put(ids, key, NEG, pnb + logp[o + last], st, pend, pipes);          // 2) repeat collapses
          // 3) repeat via blank — re-emit `last`; the grammar gates it identically
          if (!useStack) {
            put(ids.concat([last]), key + ',' + last, NEG, pb + logp[o + last], []);
          } else if (v2) {
            const s2 = v2Emit(st, pend, pipes, last);
            if (s2) put(ids.concat([last]), key + ',' + last, NEG, pb + logp[o + last], s2.st, s2.pend, s2.pipes);
          } else if (legacyLegal(st, last)) {
            put(ids.concat([last]), key + ',' + last, NEG, pb + logp[o + last], legacyAfter(st, last));
          }
        }
        for (let k = 0; k < cs.length; k++) {                    // 4) extend
          const c = cs[k];
          if (ids.length && c === ids[ids.length - 1]) continue;
          if (!useStack) {
            put(ids.concat([c]), ids.length ? key + ',' + c : String(c), NEG, ptot + logp[o + c], []);
          } else if (v2) {
            const s2 = v2Emit(st, pend, pipes, c);
            if (s2) put(ids.concat([c]), ids.length ? key + ',' + c : String(c),
                        NEG, ptot + logp[o + c], s2.st, s2.pend, s2.pipes);
          } else if (legacyLegal(st, c)) {
            put(ids.concat([c]), ids.length ? key + ',' + c : String(c),
                NEG, ptot + logp[o + c], legacyAfter(st, c));
          }
        }
      }
    }

    // prune: score desc, then lexicographic on ids (deterministic, matches Python)
    const arr = Array.from(NH.values());
    for (let i = 0; i < arr.length; i++) arr[i].score = lse(arr[i].pb, arr[i].pnb);
    arr.sort((a, b) => (a.score !== b.score ? (a.score < b.score ? 1 : -1) : cmpIds(a.ids, b.ids)));
    H = new Map();
    const keep = Math.min(beam, arr.length);
    for (let i = 0; i < keep; i++) H.set(arr[i].key, arr[i]);
  }

  const closed = (h) => {
    if (!useStack || !autoclose) return h.ids.slice();
    if (v2) return v2Closed(h.ids, h.st, h.pend);
    return h.ids.concat(h.st.slice().reverse());
  };

  if ((opts.nbest ?? 1) > 1) {
    const ranked = Array.from(H.values())
      .map(h => ({ s: lse(h.pb, h.pnb) - (useStack ? stackPen * h.st.length : 0), h }))
      .sort((a, b) => (a.s !== b.s ? (a.s < b.s ? 1 : -1) : cmpIds(a.h.ids, b.h.ids)));
    const seen = new Set(), out = [];
    for (const r of ranked) {
      const ids = closed(r.h), k = ids.join(',');
      if (seen.has(k)) continue;
      seen.add(k);
      out.push({ ids, score: r.s, raw: r.h.ids });
      if (out.length >= opts.nbest) break;
    }
    return out;
  }

  let best = null, bestScore = NEG;
  for (const h of H.values()) {
    const s = lse(h.pb, h.pnb) - (useStack ? stackPen * h.st.length : 0);
    if (s > bestScore) { bestScore = s; best = h; }
  }
  return best ? closed(best) : [];
}

export function isBalanced(tokens) {
  let d = 0;
  for (const t of tokens) {
    if (t === '{') d++;
    else if (t === '}') { d--; if (d < 0) return false; }
  }
  return d === 0;
}

// Control words absorb following letters when joined: '\partial' + 'x' -> '\partialx'.
// A space is render-neutral (LaTeX ignores it) and does NOT change the token list / CER.
const CONTROL_WORD = /^\\[a-zA-Z]+$/;
export function tokensToLatex(tokens) {
  let s = '';
  for (let i = 0; i < tokens.length; i++) {
    if (i > 0 && CONTROL_WORD.test(tokens[i - 1]) && /^[a-zA-Z]/.test(tokens[i])) s += ' ';
    s += tokens[i];
  }
  return s;
}

// Pick the highest-scoring candidate that actually renders. Never invents content:
// it only chooses among hypotheses the acoustic model already produced.
// `parses(tex) -> boolean` is injected so this module stays dependency-free.
export function selectRenderable(cands, vocab, parses, opts = {}) {
  const maxTry = Math.min(opts.maxTry ?? cands.length, cands.length);
  for (let i = 0; i < maxTry; i++) {
    const tokens = cands[i].ids.map(id => vocab[id] ?? '');
    const latex = tokensToLatex(tokens);
    if (parses(latex)) return { ids: cands[i].ids, rank: i, tried: i + 1, ok: true };
  }
  return { ids: cands[0].ids, rank: -1, tried: maxTry, ok: false };   // nothing parses: keep rank 0
}

