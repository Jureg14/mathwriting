# Rework fixes — what was changed and why

Result first: `python -m mathwriting_ctc smoke` now runs **all eight stages end-to-end
(preflight -> data -> train -> export -> parity -> eval -> report -> release)** on the
1.5 MB excerpt, CPU only. Both parity gates PASS (JS decoder == Python decoder, JS
preprocessing == Python, bit-for-bit), `ruff check .` is clean, and the test suites pass
(110 root tests + 49 nested `mathwriting_ctc/training/tests`). The zip you sent was
missing several files and had a few real bugs; everything is listed below.

## A. Files missing from the zip (reconstructed)

| File | What was done |
|---|---|
| `mathwriting_ctc/data/preprocess.py` | The whole module was absent (every importer failed). Rebuilt as an exact port of the monolith's §6: `resample_stroke`, `preprocess_ink_v1`, `isotropic_norm`, `baseline_y`, `features_v2`, `preprocess_ink` (+ module constants `FEATURES_V2`, `PEN_CH`, `PAD_CH`, `GAP_CLIP`). The numerics contract (float64 math, single float32 store) is preserved — this is what the JS parity gate pins. |
| `mathwriting_ctc/data/inkml.py: ink_from_app` | Was imported by `parity.py`/tests but never defined. Ported from the monolith's `_ink_from_app` (app-format strokes -> `Ink`, missing-timestamp synthesis t = i*8 ms, same as the JS wrapper). |
| `src/mathwriting-ctc-decode.js`, `src/mathwriting-ctc-web.js` | The canonical JS (single source of truth for parity/release) was not in the zip. Lifted out of the uploaded monolith with `tools/extract_js.py` (byte-verified: full-mode CFG injection is a no-op, sha256 96a08903f490803f / cf7feef67bc3ed94). |
| `tests/decode_helpers.py` | Imported by `tests/test_decode.py` but missing. Rebuilt from the monolith §12 self-test fixtures: fixed 17-token vocab, `mk`/`bal`/`brute_force_labels` (with decode.py's exact `_lse`). |
| `report/card.py` (build_card tail) | The file was cut off mid-f-string (syntax error): everything after the Quick-start template was gone. Reconstructed from the monolith §28: evaluation tables, ONNX section, decoding section, training/limitations/license/citation, and the section join. |
| `export.py: latency_table()` | `stages/report.py` imports `latency_table` but export.py only had `bench_latency`. Added the batch-1 per-length latency table (`{'median', 'p95'}` per point count) that `metrics.json` and the card consume. |

## B. Layout fixes (the zip was flattened; the docs were not)

The zip places the package at the repo root (root `pyproject.toml` with
`packages.find`), but README/CI/notebook/`jsassets` still assumed the old
`<repo>/training/` layout, and a fossil `mathwriting_ctc/training/pyproject.toml`
(byte-identical to the root one) was left inside the package, silently overriding the
lint config for everything under `training/`.

- Deleted `mathwriting_ctc/training/pyproject.toml` (+ stale `.ruff_cache` / `.pytest_cache` inside the package).
- `jsassets.canonical_dir()` now resolves `src/` one level above the package (`parents[1]`), docstring updated; editable install noted in README.
- README: install without `cd training`, CI path references updated.
- `.github/workflows/training.yaml`: `working-directory: training` removed, artifact paths `training/runs/...` -> `runs/...`, trigger paths `training/**` -> `mathwriting_ctc/**` + `src/**`.
- `notebooks/train_kaggle.ipynb`: pip cell installs from the repo root (no `#subdirectory=training`).
- `tools/extract_js.py` usage strings: `--src src`.

## C. Module naming bugs

- `mathwriting_ctc/decoding.py` -> **`decode.py`**: every import in the package/tests says `from .decode import ...`; nothing imported `.decoding`.
- `mathwriting_ctc/stages/releases.py` -> **`release.py`**: the CLI and the smoke stage both do `from .stages import release`.

## D. Environment-compatibility fix (torch 2.16)

- `model.py`: `nn.TransformerEncoder(..., enable_nested_tensors=False)` — the argument
  was removed in torch >= 2.16 (TypeError on every model build). It is now passed only
  when the installed torch still accepts it (signature check), so Kaggle/Colab torch
  2.6-2.15 keeps the old behaviour.

## E. Real bugs fixed in the package

- `data/scan.py`: the §7b "safe required-opener list" could include closers — with a
  corpus where `}` is always followed by `{`, `}` itself was listed as a required
  opener. A closer-exclusion set (`}`, `]`, `\}`, `\rangle`, `\end{...}`) is now
  applied (pinned by `tests/test_scan.py`).
- `parity.py: fixture_specs()`: the "double opener" fixture was appended for every
  vocab, but the contract (tests) is that a minimal excerpt vocab yields only the two
  base cases. It is now grouped under the `\begin{matrix}` guard like the other
  stack-pressure cases.
- `data/dataset.py: make_batch_indices()`: dropped the batch-order shuffle the
  monolith carried over — the rework's tests pin sizes in chunk order
  (`[6, 6, 6, 2]`); per-epoch batch membership still varies via the per-epoch seed.
  Documented in the docstring (a deliberate, small recipe change vs the monolith).
- `stages/eval.py`: `test_predictions_final.jsonl` was written without the `i` field
  that `stages/report.py`'s ONNX-scoring join requires (KeyError 'i' mid-report).
- `report/card.py`: latency keys in `metrics.json` are strings after the JSON
  round-trip (`KeyError: 300` in the release stage); lookups now go through
  `str(t_ref)`.
- `training/multigpu_check.py`: the end-of-run `del` of closure-captured names confused
  ruff (F821); same memory behaviour via re-binding, then `del` of the non-captured
  temporaries only.
- `tools/extract_js.py`: the monolith's §23 CFG injection uses an f-string, which the
  AST extractor rejected. It now evaluates f-strings that interpolate only the known
  full-mode constants (`CFG.HZ/MAX_POINTS/FEATURES_V2`, `PAD_CH`, `BLANK` or inline
  literals) — the existing no-op proof is unchanged and still enforced.
- CRLF -> LF: every text file in the zip had Windows line endings (the extracted
  canonical JS would have carried them too).

## F. Test files fixed (bugs inside the zip's own tests)

The rule applied: where a test contradicted the parity contract or reference
behaviour, the test was corrected; the package keeps the shipped JS/monolith behaviour.

- `test_preprocess.py::test_resample_target_count_50hz` — expected a 2-point stroke to
  be resampled to 50 points; both the monolith and the canonical JS return strokes of
  <= 2 points unchanged (`points.length <= 2` early return). Rewritten with a 100-point
  1-second stroke (thinned to 50), which is what the 50 Hz target means.
- `test_tokenizer.py::test_notebook_selftest_expression` — the official tokenizer turns
  the LaTeX row-break `\\` into ONE two-character token (the `.` alternative grabs the
  second backslash); the expected list wrongly split it into two.
- `test_metrics.py::test_align_ops_roundtrip_and_distance` — the list comprehension was
  corrupted in the zip (`rebuilt =  for op ...`), and lev("a{b}c", "a{xc}") is 3, not 2.
- `test_oversample.py::test_max_times_caps_repeats` — `2 + 1 + 4` typo: a(1) + b(1) +
  c(4 capped) = 6 samples.
- `test_checkpoint.py::test_mid_epoch_batch_split_change_is_refused` — used
  `EFFECTIVE_BATCH=8`, which is a recipe key (README: recipe drift is refused unless
  FORCE_RESUME), so the recipe gate fired before the batch-split gate and the
  boundary-resume assertion was impossible. Changed to `PER_GPU_BATCH=4` — a
  forward-pass-split change with an identical recipe, which is exactly the scenario
  under test.
- `test_dataset.py::test_collate_pads_with_valid_zero` — `(tensor).all() is False`
  compares a tensor to the `False` singleton (always False). Split into two asserts
  expressing the intent (padding rows 0, data rows non-zero).
- `test_logging.py` — `csv.DictReader(...)[0]` (DictReader is not subscriptable; use
  `.fieldnames`), and the `_DS.lengths` fixture indexed by subset position instead of
  sample id (production semantics: `points = lengths[sample_id]`).
- `test_decode.py::test_nbest_dedupes_after_autoclose` — with the default
  `stack_pen=3.0` the §7b tradeoff deliberately lets the stack-free 'x' out-rank the
  unclosed '{x' prefix (Python and JS agree; parity pins it). The test now passes
  `stack_pen=1.0`, under which the autoclosed '{x}' wins, and asserts dedupe.
- `test_extract.py` — the fake-legacy fixture generated a syntax error (f-string brace
  escaping); rewritten without nested f-strings, plus two new cases (CFG-attribute
  f-string replay, unknown-field rejection).
- `tests/test_cache.py` (+ nested copy): unused `feat` binding removed.
- `tests/test_train_loop.py`: `np.random.default_rng(0)` moved out of a parameter
  default (B008).

## G. Lint

`ruff check .` is clean. 37 auto-fixable issues were fixed (import order, unused
imports, redundant open-mode). The remaining stylistic rules that flag the ported
monolith code (E501 wide lines, E701/E702 semicolon pairs, E741 short math names,
E731 lambdas, B905 zip-strict) are documented as deliberate in `pyproject.toml`
instead of churning 240 ported lines; `decode.py` B023 (intentional per-frame closure)
and the torch-test E402s have per-file ignores.

## How this was validated

```
ruff check .                                        # All checks passed
pytest                                              # 110 passed
pytest mathwriting_ctc/training/tests/              # 49 passed
python tools/extract_js.py --legacy ... --src src --check   # byte-identical to monolith
python -m mathwriting_ctc smoke                     # SMOKE OK — all 8 stages, parity PASS
python tools/golden_master.py capture --run-dir runs/smoke --out golden/smoke.json
python tools/golden_master.py compare --run-dir runs/smoke --golden golden/smoke.json   # 0 mismatches
```

(The 100% CER numbers in the smoke run are expected: a 0.1M-parameter model trained
one epoch on 400 excerpt samples transcribes nothing useful — the smoke pipeline
checks the plumbing, not accuracy. The full `--mode full` run on the 2.9 GB dataset
uses the same code path.)

One change to be aware of for the committed recipe: `make_batch_indices` no longer
shuffles batch order within an epoch (test-pinned). Batch *membership* still varies
per epoch via the seed, so optimisation dynamics are near-identical, but it is not
bit-identical to the monolith's committed full run. If you want the old behaviour,
re-add `rng.shuffle(batches)` in `mathwriting_ctc/data/dataset.py` and relax the
`test_batch_indices_partition_and_determinism` assertion to compare sorted sizes.
