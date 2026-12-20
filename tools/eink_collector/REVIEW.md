# prompts.json review — suitability for the MathWriting CTC model

**Verdict: the list is well designed but written in the wrong LaTeX dialect.**
The prompts were composed in "raw Wikipedia LaTeX" (the `label` annotation of
MathWriting), but the model's ground truth is MathWriting's **normalized**
notation (the `normalizedLabel` annotation). 183 of the current 620 prompts
(30%) contain at least one token the model **can never emit** — 242 OOV token
instances across 102 distinct tokens — so every one of those samples is
guaranteed a CER penalty that says nothing about the model or the e-ink
hardware. The rewritten `prompts.json` in this folder drops that to **0 / 615**
and exercises 94% of the model's vocabulary. Two groups are new.

What the rewritten file is: a drop-in replacement for
`tools/eink_collector/prompts.json` (the collector re-reads it on every page
refresh — no restart needed) plus `check_prompts.py`, a zero-dependency
validator so future edits can be checked the same way.

---

## 1. Why the dialect matters

Scoring path for a collected sample (`mathwriting_ctc/stages/einktest.py`):

```
collector saves label verbatim
  → einktest: tokenize_expression(label)          # official MathWriting tokenizer
  → ref = tokens; oov = [t for t in ref if t not in checkpoint_vocab]
  → token-level CER against the model's decode    # OOV tokens count as guaranteed misses
```

The checkpoint's vocab is built by the `data` stage from MathWriting
`normalizedLabel`s (train + symbols, min count 3). I scanned the **full
mathwriting-2024.tgz** (all 655,619 inkml files) with the official tokenizer:

| split | files | distinct tokens |
|---|---|---|
| train | 229,864 | 254 |
| symbols | 6,423 | 229 |
| synthetic | 396,014 | 238 |
| valid / test | 15,674 / 7,644 | 235 / 210 |

**The model's vocabulary is ~252 tokens.** Everything outside it is
unpredictable by construction. The tokens are exactly the `normalizedLabel`
dialect — which is why the prompt labels must use that dialect.

## 2. The canonicalization rules (verified from raw→normalized pairs)

Every rule below was extracted empirically from pairs where `label` !=
`normalizedLabel` in train+synthetic:

| you wrote (raw) | MathWriting ground truth (normalized) | evidence |
|---|---|---|
| `\sin x`, `\cos\theta`, `\log_{2}8`, `\det S`, `\arg\max_W` | plain letters, glued: `sinx`, `cos\theta`, `log_{2}8`, `detS`, `argmax_{W}` | 136k+ labels |
| `\mathrm{...}`, `\text{...}`, `\mathcal/\mathfrak/\mathbf/\mathsf/\boldsymbol` | stripped: `E_{tS}(\epsilon,T)`, `nat` | all 0 in vocab |
| `\bar{x}`, `\widehat{Z}`, `\widetilde{\Gamma}` | `\overline{x}`, `\hat{Z}`, `\tilde{\Gamma}` | |
| `\leq \geq \neq` | `\le \ge \ne` | 2,656 / 1,566 / 614 vs 0 |
| `\to`, `\land`, `\lor` | `\rightarrow`, `\wedge`, `\vee` | |
| `\varepsilon`, `\varrho` | `\epsilon`, `\rho` (but `\varphi/\vartheta/\varpi/\varsigma` ARE kept) | |
| `\varnothing`, `\setminus`, `\bot` | `\emptyset`, `\backslash`, `\perp` | |
| `\parallel`, `\mid`, `\vert` | all three normalize to the **plain ASCII bar character** (no backslash) — see the bar note below the table | |
| `\dfrac`, `\tfrac`, `\cfrac` | `\frac` | 0 in vocab |
| `\binom{n}{k}` | `(\begin{matrix}n\\ k\end{matrix})` | |
| `\begin{pmatrix}/bmatrix/vmatrix/array` | `(...)`/`[...]`/`\|...\|` around `\begin{matrix}...\end{matrix}` | **only matrix env exists** |
| `\begin{cases}`, `\begin{aligned}` | do not exist / flattened to `x=2,y=3` | 0 raw hits |
| `\left( ... \right)`, `\left\lfloor` | `(...)`, `\lfloor` | 0 in normalized vocab |
| apostrophe prime `x'`, `f''` | `x^{\prime}`, `f^{\prime\prime}` (apostrophe: 0 occurrences) | `\prime`: 8,695 |
| `\pmod{7}`, `\bmod` | `(mod7)`, `modn` | |
| `\cdots`, `\ldots`, `\dots` | `\cdot\cdot\cdot`, `...` | `\vdots` survives |
| `\ast`, `\star`, `\ell` | `*`, `*`, `l` | |
| `\,`, `\;`, `\!`, `\qquad`, `\ `, `{,}` | removed (plain `,` for `{,}`) | 0 in vocab |
| `\%` | kept (`\%`: 91) — bare `%` never occurs | |
| `\sqrt 2`, `\hat N` | `\sqrt{2}`, `\hat{N}` (braces made consistent) | |
| `1{,}024` | `1,024` (plain comma) | `{,}` only as `_{,}`/`^{,}` |

**Bar-glyph note** (the table row above, unescaped): `\parallel` normalizes to
two plain bars — `V_{\parallel}` becomes `V_{||}` in the ground truth;
`\mid` and `\vert` become a single plain bar — `x\mid x\notin x` becomes
`x|x\notin x`, `\left\vert x\right\vert` becomes `|x|`. The double-bar
**token** `\|` (130 uses) also exists in the vocabulary on its own, which is
what the rewritten `\|` operator prompt tests.

**The two space rules** (the space character IS a vocab token, 70,892
occurrences in train):

1. One space between a `\command` and a following **letter** (`\ne E`,
   `\le i`, `\rightarrow a`, `\notin S`) — required, otherwise the tokenizer
   glues them into one unknown token (`\timesx`).
2. One space after the `\\` row break inside matrices (`\begin{matrix}1&0\\ 0&1\end{matrix}`).

No spaces anywhere else: `\pm3`, `\equiv3(mod7)`, `\rightarrow2H_{2}O`,
`\sin\omega` — digits, braces and backslashes terminate a command by
themselves. A space between two plain glyphs (`0 O o`) is never in the data.

## 3. What was wrong in the current file

- **OOV tokens (183 entries / 242 instances / 102 distinct)**: `\mathrm` ×21,
  `\sin` ×16, apostrophe `'` ×12, `\,` ×11, `\cos` ×10, `\log` ×8, `\to` ×7,
  `\bar` ×7, `\lim` ×6, `\ln`, `\left`, `\right`, `\leq`, `\neq`,
  `\varepsilon`, `\varrho`, `\ast`, `\star`, `\ell`, `\Re`, `\Im`,
  `\cdots/\ldots/\ddots`, `\mid`, `\parallel`, `\doteq`, `\setminus`,
  `\varnothing`, `\nexists`, `\therefore`, `\because`, `\bot`, `\land`,
  `\lor`, `\uparrow`, `\downarrow`, `\nearrow`, `\searrow`, `\implies`,
  `\xrightarrow`, `\pmod`, `\operatorname`, `\text`, `\binom`, `\overset`,
  `\stackrel`, `\underbrace`, `\overbrace`, `\widehat`, `\widetilde`,
  `\mathring`, `\ddot`, `\overrightarrow`, `\overleftarrow`, `\lg`,
  `\dfrac`, `\tfrac`, `\begin{pmatrix}/bmatrix/vmatrix/cases/aligned`, bare `%`, `~`, …
- **Non-canonical but scoreable**: `\pm 3` (space before digit), `n >0`,
  `0 O o`-style spaced confusables (model never sees glyph–space–glyph),
  `1{,}024`.
- **A real collector bug the file exposed**: every entry carried a trailing
  space, so `DISPLAY_FALLBACKS` (an exact-match map) never fired — `{ ` and
  `} ` rendered as KaTeX parse errors on the page and `% ` rendered blank.
  The rewrite drops the trailing spaces, so `{`, `}`, `^`, `_` fall back and
  render correctly again.

## 4. What the new file changes, per group

| group | change |
|---|---|
| `digits`, `lowercase`, `uppercase` | unchanged (all fine) |
| `numbers` | `\pm 3`→`\pm3`; dropped `1{,}024`, `3\!:\!4`; added `1,000,000`, `0.05\%`, `2^{10}`, `16:9` |
| `greek` | `\varepsilon`→`\epsilon`, `\varrho`→`\rho` (the exact glyphs still get written — the model emits the canonical token, which is the honest test) |
| `greek_context` **(new)** | `\alpha_{i}`, `\Delta x`, `\theta_{1},\theta_{2},...`, `\lambda\rightarrow\infty`, … |
| `operators` | `\leq/\geq/\neq`→`\le/\ge/\ne`; `\ast/\star`→`*`; `\mid`→`\|`; `\cdots/\ldots`→`...`/`\cdot\cdot\cdot` (moved to `primes_dots`); dropped `~`, `\doteq`, `\Re`, `\Im`, `\ell`, `\ddots`; added `\prime`, `\#`, `\_`, `\backslash`, `\dagger`, `\models` |
| `sets_logic` | `\setminus`→`\backslash`; `\varnothing`→`\emptyset`; `\bot`→`\perp` (dup, dropped); dropped `\nexists/\therefore/\because/\land/\lor`; added `\subsetneq`, `\mathbb{P}`, `\mathbb{N}\subset\mathbb{Z}`, `\{x|x>0\}` |
| `arrows` | dropped `\to/\implies/\uparrow/\downarrow/\nearrow/\searrow/\xrightarrow`; added `\hookrightarrow` |
| `functions` | **every `\command` rewritten as the glued letter form the data uses** (`\sin(x)`→`sin(x)`, `\lim_{x\to 0}`→`lim_{x\rightarrow0}`, `\operatorname{tr}(A)`→`tr(A)`, `\arg\max_W`→`argmax_{W}`, …); displays keep the pretty rendering via the collector's `{"label","display"}` form |
| `accents` | `\bar`→`\overline`; dropped `\ddot/\mathring/\overbrace/\underbrace/\overrightarrow/\overleftarrow`; `\widehat{ABC}`→`\hat{AB}`; added data-seen `\vec{\nabla}`, `\hat{n}`, `\overline{u_{i}}`, `\dot{\theta}` |
| `styles` | font commands are stripped by normalization — replaced with what actually exists: `\mathbb{E}[X]`, `\mathbb{P}(A)`, `\mathbb{Z}_{n}`, `\mathbb{C}^{2}` |
| `big_operators` | dropped `\bigotimes` (not in vocab); added `\int_{-\infty}^{\infty}`, `\sum_{i,j}` |
| `structures` | `\dfrac/\tfrac`→dropped; `\binom`→canonical column-matrix form; `\left(…\right)`→plain; `pmatrix/bmatrix/vmatrix/cases/aligned`→canonical `[ \begin{matrix}…` forms (displays still show the pretty environments); `f'(x)`→`f^{\prime}(x)`; `A^{\mathsf{T}}`→`A^{T}`; added nested-fraction stress cases |
| `primes_dots` **(new)** | `f^{\prime}(x)`, `f^{\prime\prime}(x)`, `q_{4}^{\prime}` (a real dataset label), `\zeta_{S}^{\prime}(0)`, `\cdot\cdot\cdot`, `...`, `\vdots`, `x_{1},x_{2},...,x_{n}` |
| `rare_tokens` **(new)** | closes the vocabulary gaps: `?`, `\&`, `\triangleq`, `\bigvee`, `\bigwedge`, `\bigcirc`, `\Vdash`, `\mathbb{B}/\mathbb{F}/\mathbb{K}/\mathbb{Y}` |
| `expressions` | function names → letter forms; `n >0`→`n>0`; `x\leq5`→`x\le5`; `a\neq b`→`a\ne b`; added `\overline{x}+\overline{y}`, `a_{1},a_{2},...,a_{n}` |
| `algebra` … `chemistry_units` | same canonicalization (`\log(ab)`→`log(ab)`, `y''+y=0`→`y^{\prime\prime}+y=0`, `AB\ne BA`, `P(A\mid B)`→`P(A|B)`, `\bar{X}`→`\overline{X}`, `\mathrm{H}_{2}\mathrm{O}`→`H_{2}O`, `g=9.8\,\mathrm{m/s^{2}}`→`g=9.8m/s^{2}`, `AB\parallel CD`→`AB||CD`, `x\equiv 3\pmod{7}`→`x\equiv3(mod7)`, …) |
| `confusable_pairs` | spaced triples (`0 O o`) → glued (`0Oo`); command+letter pairs keep their mandatory space (`\times x`, `\alpha a`, `\ne b` style); `\ell 1`→`l1`; `x2 x^{2} x_{2}`→`x2x^{2}x_{2}`; `\frac{1}{2}\ \ 1/2`→dropped (`\ ` not in the dialect) |

Totals: **620 → 615 entries, 22 → 25 groups, 3,899 → 4,127 reference tokens,
30% → 0% prompts with unpredictable tokens.** Vocabulary coverage by the
prompt list rises from 213/249 in-vocab tokens (86%, plus 102 phantom OOV
"tokens" that could never be predicted) to **235/249 (94%)** — the 14
remaining are the bare `\mathbb` token, 12 rare blackboard letters and
`\not`, which are not worth isolated prompts. A few deliberate cross-group
duplicates were also removed.

## 5. Keeping future edits correct

```bash
# from the repo root, after training (vocab.json is written by the data stage):
python tools/eink_collector/check_prompts.py --vocab runs/full/artifacts/vocab.json
# or straight from any checkpoint (reads the embedded vocab):
python tools/eink_collector/check_prompts.py --ckpt runs/full/checkpoints/ckpt_best.pt
```

The validator ports the official tokenizer and checks: OOV tokens (never
predictable), the two canonical space rules, non-canonical constructs,
`MAX_LABEL_TOKENS=128`, the collector's 300-char cap, trailing spaces (the
`DISPLAY_FALLBACKS` exact-match trap), and duplicates. Exit code 1 = fix
before collecting.

Two things to remember when adding prompts yourself:

- Render-check the page too: the label is displayed with KaTeX unless you set
  `"display"`. Use `{"label": "<canonical>", "display": "<pretty>"}` whenever
  the canonical form is ugly (`sin(x)` → `\sin(x)`, the canonical matrix forms
  → `pmatrix/bmatrix/cases`, `x\equiv3(mod7)` → `\pmod`). 95 of the 615
  entries use this.
- After collecting, `einktest` prints an OOV note listing any reference tokens
  the checkpoint can't predict — treat any such line as a prompts.json bug
  first, a model issue second.
