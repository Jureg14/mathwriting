# einktest — test trained models against e-ink collector samples

Adds a new `einktest` stage to the `mathwriting_ctc` CLI that bridges the two
halves of your setup: checkpoints produced by the `mathwriting_ctc/` pipeline
and the `(prompt, ink)` pairs collected with `tools/eink_collector/`.

```
python -m mathwriting_ctc einktest --mode full \
    --samples tools/eink_collector/collected_samples \
    --ckpt runs/full/checkpoints/ckpt_best.pt
```

## What it does

1. Loads ANY checkpoint (v2 or notebook-era monolith) via
   `training.checkpoint.load_for_inference` and scores it under ITS OWN stored
   config — exactly like `scorecard`.
2. Reads the collector's `samples/*.json` (collector output dir, the `samples/`
   dir itself, or one file), converts each record's per-point strokes to the
   app-format columns and preprocesses them with the same
   `data.preprocess.preprocess_ink` the training pipeline and the JS parity
   gate use. Pressure (`p`) is dropped — the v2 layout has no pressure channel.
3. Decodes with greedy and beam+stack (`--decoders`), from PyTorch and/or the
   exported fp32/int8 ONNX artifacts (`--sources auto|pytorch|onnx|onnx_fp32|onnx_int8`;
   missing ONNX files are exported on the fly, and a missing onnxruntime/onnx
   install just degrades to PyTorch with a note).
4. Reports:
   - variant table (CER, exact, sub/del/ins, balanced, decode ms) per
     source x decoder,
   - CER by collector prompt group (digits / greek / expressions / ...) — the
     group comes from each sample's `"group"` field,
   - confusion pairs, CER by expression class and length bucket, worst samples
     (the same pure functions the `scorecard` stage uses),
   - per-sample label vs prediction lines on the console (`--show all|none`,
     default prints everything when <= 40 samples).
5. Writes to the run's log dir (`runs/<mode>/checkpoints/logs/` by default):
   - `eink_test.json` — the full machine-readable report (incl. `per_sample`),
   - `eink_test.md` — a scorecard-style one-pager,
   - `eink_test_predictions.jsonl` — one line per sample: ref/hyp token lists,
     edit distance, CER, balanced, OOV tokens, point/frame counts, timings,
   - `eink_test.png` — with `--render N`, a contact sheet of the N worst
     samples' ink drawn next to (label -> prediction).

Useful flags: `--filter sqrt` (label substring, like the collector's viewer),
`--limit 50`, `--json` (report JSON as the ONLY stdout output, chatter moves to
stderr), `--device cuda`, `--out PATH.json`, `--top-pairs`, `--worst-n`.

## Sample health flags

The collector saves labels in MathWriting ground-truth notation, so each label
tokenizes straight into reference tokens. Two per-sample flags matter on
personal data and are counted (not silently dropped):

- `oov` — reference tokens missing from the checkpoint's vocab. They can never
  be predicted; if a token shows up often, either it is missing from training
  (retrain) or the prompt used notation the model never saw.
- `over` — the label tokenizes to more than MAX_LABEL_TOKENS, i.e. longer than
  any training target (the data stage filters such targets out of training).

## Files added / changed

| File | Change |
|---|---|
| `mathwriting_ctc/eink.py` | NEW — pure helpers: collector record -> app ink conversion, sample discovery/loading with filter+limit, `ref_report` (tokenize + OOV/over flags), `group_breakdown`, `render_markdown`. No torch. |
| `mathwriting_ctc/stages/einktest.py` | NEW — the stage: checkpoint loading, per-sample preprocessing, pytorch/ONNX inference, greedy/beam decoding, metrics, cuts, artifacts, console output. |
| `mathwriting_ctc/cli.py` | MODIFIED — registered `"einktest": None` in `STAGES`, added the stage's argparse flags and the `_stage_einktest` handler (same pattern as `scorecard`). |
| `tests/test_eink.py` | NEW — 11 tests: pure helper tests (no torch) + three torch end-to-end tests over a tiny checkpoint and a fake collector directory (auto-skip without torch, like the other torch tests). |
| `README.md` | MODIFIED — stage table row, usage line, and a "Testing on your own e-ink samples" section. |
| `tools/eink_collector/README.md` | MODIFIED — "Testing a trained model on collected samples" section. |

## How to apply

1. Copy `mathwriting_ctc/eink.py` and `mathwriting_ctc/stages/einktest.py` into
   your repo.
2. Copy `mathwriting_ctc/cli.py` over yours — it contains only the additive
   `einktest` registration (or apply `changes.patch` if your `cli.py` is close
   to the uploaded one).
3. Copy `tests/test_eink.py`, and the two READMEs (or hand-merge them).

If your working tree matches the uploaded zip's `cli.py`, `git apply changes.patch`
is the quickest route for the three modified files.

## Validation done here

- `ruff check` clean on all four Python files (repo config).
- `tests/test_eink.py`: 11/11 pass (torch 2.16 CPU in this sandbox; the pure
  tests also pass without torch).
- Real end-to-end against your actual `collected_samples/` (323 samples):
  variant table, per-group CER, confusion pairs, worst samples, JSONL, MD and
  `--render` PNG all produced; `--json` stdout parses cleanly; ONNX absence
  degraded gracefully to PyTorch-only.
- The repo-wide `tests/test_io_encoding.py` guards pass with the new files
  (all `write_text` calls pin `encoding="utf-8"`).

`example_output/` contains the `--filter sqrt --render 6` report from a tiny
RANDOM-WEIGHT smoke checkpoint (format demo only — the CER numbers are
meaningless; run the stage against your real trained checkpoint for real ones).

Note: the uploaded zip was missing `mathwriting_ctc/data/` (again — the same
happened before, see REWORK_FIXES.md section A). The new code only uses that
package through the same public surface `stages/scorecard.py` and
`stages/eval.py` already use (`preprocess_ink`, `ink_from_app`,
`tokenize_expression`, `make_maps`), so it works unchanged against your local,
parity-pinned `data/` package. Nothing in `data/` needs to change.
