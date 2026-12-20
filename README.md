# MathWriting CTC pipeline (v2)

Training, evaluation, export, parity and release for the MathWriting CTC Transformer,
as a proper Python package. The v1 notebook/monolith (`train_mathwriting.py`) is retired:
this package is the source of truth, the notebook is a thin driver, and the JS in `src/`
is the single canonical copy the release verifies against.

## Install

```bash
pip install -e ".[dev]"            # Kaggle/Colab: torch comes from the image
pip install -e ".[dev,train]"      # locally, if you need torch too
```

Editable install is required for `export`/`parity`/`release`: the canonical JS in
`src/` is located relative to the package (a copied site-packages install has no
repo `src/` next to it).

## Stages — all ready

```
preflight -> data -> train -> export -> parity -> eval -> report -> release
```

| stage | device | what it does |
|---|---|---|
| `preflight` | any | paths, internet, GPU probe, batching, node, disk; adopts attached Kaggle checkpoints |
| `config` | any | resolved config + paths (`--json` = the exact provenance record) |
| `data` | CPU | download/extract (or `--dataset-root`), parse + fp16 cache, vocab, §7b scan, data report |
| `train` | GPU | resumable training (checkpoint schema v2), checkpoint averaging; `--check-multigpu` |
| `export` | CPU | dynamo ONNX fp32/int8 (MatMul/Gemm-only quantisation), dynamic-shape probes, JS copies |
| `parity` | CPU+node | JS decoder == Python decoder, JS preprocessing == Python, bit-for-bit; `--synthetic-only` |
| `eval` | GPU | full valid/test passes, decoder A/B, pytorch/fp32/int8 × greedy/beam — writes JSONLs |
| `report` | CPU | error analysis, mining, metrics.json, figures — rebuilt entirely from disk |
| `release` | CPU+node | hash-verified copies into `hf_release/`, parity gate, model card |
| `scorecard` | CPU | baseline-weakness cuts on ANY checkpoint (v2 or old notebook ckpt): confusion pairs, CER by expression class, fp32->int8 + greedy->beam verdicts |
| `ckpts` | CPU | what recipe does each `ckpt_*.pt` record, and would the current recipe resume it — run before a Kaggle commit to catch a bad attachment early |
| `einktest` | CPU | score ANY checkpoint against samples collected with `tools/eink_collector`: per-sample label vs prediction, CER by prompt group / class / length, confusion pairs — needs NO dataset |
| `smoke` | any | the whole pipeline on the 1.5 MB excerpt |

```bash
python -m mathwriting_ctc smoke                                # the excerpt, end to end
python -m mathwriting_ctc preflight --mode full                # before a Kaggle commit
python -m mathwriting_ctc ckpts --mode full                    # recipe recorded in each checkpoint
python -m mathwriting_ctc ckpts --dir /kaggle/input/<nb>/checkpoints   # ...or in files not yet adopted
python -m mathwriting_ctc train --mode full --set MAX_EPOCHS=6
python -m mathwriting_ctc scorecard --mode smoke               # offline CPU; add --ckpt for old checkpoints
python -m mathwriting_ctc einktest --mode full \
    --samples tools/eink_collector/collected_samples           # e-ink QA on your own handwriting
```

Kaggle driver: `notebooks/train_kaggle.ipynb` (pin the tag in its pip cell).

## Resume semantics

- `train` resumes mid-epoch from `ckpt_last.pt` (falling back to `ckpt_prev.pt`), with the
  RNG state, accumulation alignment (`skip -= skip % accum`) and step-CSV pruning.
- Checkpoints are **schema v2**. Monolith checkpoints are refused for *resuming* with an
  explanation — clean break; delete `ckpt_*.pt` and any attached Kaggle output to start fresh.
  (`scorecard` is the one exception: it loads them for scoring, never for training.)
- Recipe drift (`Config.recipe()`: LR/clip/aug/effective batch/seed/model+data shape) is
  refused unless `--set FORCE_RESUME=true`. Moving between 1↔2 GPUs is allowed by design.
- The recipe a checkpoint carries is the one recorded at SAVE time (`cfg.to_dict()` in the
  payload) — the truth about the run that produced it, which on Kaggle can be an older
  notebook version than the one you are editing. `ckpts` prints it per file, preflight's
  `[resume]` row and the adoption note flag a mismatch, and `train` still refuses loudly.
- Kaggle cross-session resume: attach the previous version's output as an input;
  `train` copies the newest `ckpt_*.pt` (never the `_smoke` ones).

## Artifacts (RunPaths)

- local: `./runs/<mode>/{checkpoints,artifacts,hf_release}`, dataset+cache in `./data`
- Kaggle: throw-away data/cache in `/kaggle/temp`, everything worth committing in
  `/kaggle/working/{checkpoints,artifacts}[_smoke]`
- `logs/` (inside checkpoints): every CSV/JSONL the report stage consumes
- `artifacts/`: `vocab.json`, the ONNX files, the copied canonical JS, parity fixtures,
  `export_report.json`

## The gates

1. **Parity** (`parity`, re-run by `release`): JS decoder and JS preprocessing must match
   Python bit-for-bit on the fixtures. A mismatch aborts — do not ship.
2. **Card snippet parity** (`tests/test_card_snippet.py`): the model card's Python
   preprocessing must equal `data.preprocess.preprocess_ink` bit-for-bit.
3. **Golden master** (`tools/golden_master.py`): floats compare with tolerance; ids,
   hashes and counts exactly. ONNX/checkpoint bytes are not captured (version-dependent).

## Invariants — do not change without a plan

- preprocessing numerics (float64 math, single float32 store) and the JS mirror of it
- the `ceil(T / FRONTEND_STRIDE)` frame contract everywhere
- decoder log-space math incl. the 36-nat shortcut and tie-breaking; both grammars
- the int8 recipe: `op_types_to_quantize=["MatMul", "Gemm"]` (conv stays fp32)
- cache tag scheme + fp16 flat store (monolith caches keep working)
- CSV/JSONL schemas in `logs/` (the report stage and downstream tools parse them)
- canonical JS in `src/` — the pipeline copies and verifies, it never edits

## Testing on your own e-ink samples

`tools/eink_collector/collector.py` saves (prompt, ink) pairs as JSON with the
label already in MathWriting ground-truth notation, so the prompts tokenize
straight into reference tokens. The `einktest` stage scores any checkpoint
against those files directly — no dataset download, no cache:

```bash
python -m mathwriting_ctc einktest --mode full \
    --samples tools/eink_collector/collected_samples \
    --ckpt runs/full/checkpoints/ckpt_best.pt
```

Each sample is preprocessed with the CHECKPOINT's own pipeline
(`data.preprocess.preprocess_ink`), then decoded with greedy and beam+stack
(add the exported ONNX artifacts with `--sources pytorch,onnx_int8`; missing
ONNX files are exported on the fly). Outputs in the run's log dir:
`eink_test.json` (full report), `eink_test.md` (one-pager),
`eink_test_predictions.jsonl` (label vs prediction per sample). Useful flags:
`--filter sqrt` (label substring), `--limit 50`, `--render 12` (PNG contact
sheet of the worst samples), `--show all|none`, `--json`, `--device cuda`.

Two per-sample health flags matter on personal data: reference tokens that are
not in the checkpoint's vocab (they can never be predicted — extend prompts.json
or retrain) and labels longer than MAX_LABEL_TOKENS (longer than any training
target). Both are counted in the report instead of silently distorting CER.

## Development

```bash
ruff check . && pytest            # unit suite; torch tests auto-skip without torch
python tools/golden_master.py compare --run-dir runs/smoke --golden golden/smoke.json
```

CI (`.github/workflows/training.yaml`): lint+unit on every PR, plus the full smoke e2e
(CPU torch + node parity) on `mathwriting_ctc/**` and canonical-JS changes.