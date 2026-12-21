# MathWriting CTC — Kaggle driver: `train_kaggle.ipynb`

A thin Kaggle driver for the `mathwriting_ctc` pipeline. Every cell runs **one CLI
stage in its own process** (`python -m mathwriting_ctc <stage> {FLAGS}`), and every
stage reads and writes files on disk — so a dead session resumes by re-running a
single cell, and `train` continues from `ckpt_last.pt`.

Settings needed once: **Internet On** (pip install + dataset download) and
**Accelerator → GPU T4 x2**. Then *Save Version → Save & Run All (Commit)*.

---

## 1. The cells, in order

| # | cell | what it does |
|---|---|---|
| 1 | `%pip install mathwriting-ctc @ git+...` | installs the package. **Pin a tag/commit** (`@train-v2.0`) so a committed run is reproducible; torch comes from the Kaggle image |
| 2 | `MODE` / `SETS` → `FLAGS` | the only cell you edit; builds `--mode ... --set KEY=VALUE ...` |
| 3 | `preflight` | environment check (GPU, disk, internet, paths) + **`[resume]` row**: flags a checkpoint/recipe mismatch before anything slow happens |
| 4 | `ckpts` | prints the recipe recorded **inside** every adopted/local `ckpt_*.pt` — the ground truth about the run that saved them |
| 5 | `data` | downloads mathwriting-2024.tgz (~0.5 h), parses + caches all splits, builds `vocab.json` |
| 6 | `train` | the training loop; **resumable** — just re-run this cell after any interruption |
| 7 | `export` | ONNX (fp32/int8) + generated JS decoder config |
| 8 | `parity` | gate: the JS decoder/preprocessing must match Python bit-for-bit; fails the cell on mismatch |
| 9 | `eval` | scores checkpoints (greedy + beam, per-artifact table). Runs **after** export/parity by design |
| 10 | `report` | model card + figures |
| 11 | `release` | packages a release (Hugging Face layout) |

`MODE = "smoke"` runs the whole chain on the bundled excerpt in minutes (tiny model,
`_smoke`-suffixed outputs, no Kaggle time clamp) — always try a smoke run first when
you touched anything.

---

## 2. Configuring a run: `MODE` and `SETS`

Cell 2 is the single place to configure everything:

```python
MODE = "full"      # "smoke" | "full"
SETS = []          # e.g. ["MAX_EPOCHS=6", "AUG_ORDER_P=0.0"]
FLAGS = f"--mode {MODE}" + "".join(f" --set {s}" for s in SETS)
```

Rules for `SETS` entries (`KEY=VALUE` strings):

- **Typed parsing**: `true/false/1/0/yes/no/on/off` for bools, plain ints/floats,
  `none`/`null`/empty for optional fields (e.g. `TRAIN_LIMIT=none` = all files).
  Tuple fields take JSON without spaces: `LAT_POINTS=[50,150,300,600,1200]`.
- **Unknown keys fail loudly** (exit 2, `config error: unknown config key ...`) —
  so a typo never silently trains with defaults.
- **Derived keys are rejected**: `N_GPU`, `BATCH_SIZE`, `GRAD_ACCUM` are computed
  (see §4). Set `PER_GPU_BATCH` / `EFFECTIVE_BATCH` instead.
- Each stage validates the whole config up front; nothing trains with a half-parsed
  recipe.
- **Interactive-session trap**: `FLAGS` is a kernel variable. After editing cell 2,
  re-run cell 2 **before** any `!python` cell (a stale `FLAGS` silently trains with
  the old settings). *Save & Run All* is immune — it executes cells in order.

Useful stage-level flags you can append by hand (not via `SETS`):
`preflight --skip-internet`, `train --check-multigpu` (gradient/speed check on all
GPUs, then exit), `parity --synthetic-only` (no checkpoint needed). Universal CLI
flags: `--run-dir`, `--data-dir`, `--dataset-root` (point at an existing extraction
or attached dataset — skips the download), `--platform`, `--json`.

---

## 3. Every `--set` key

Defaults below are for `MODE = "full"`. The *smoke* column shows preset values that
differ in smoke mode. `R` marks a **resume key** (§5: a checkpoint recorded with a
different value refuses to resume).

### Data

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `DATA_URL_FULL` | str | Google GCS URL | – | where the full tarball is downloaded from |
| `DATA_URL_EXCERPT` | str | Google GCS URL | – | smoke tarball URL |
| `TRAIN_LIMIT` | int\|null | null | 400 | cap train files parsed (null = all 229,864) |
| `SYNTHETIC_LIMIT` | int\|null | 396014 | 100 | cap synthetic files |
| `INCLUDE_SYMBOLS` | bool | true | – | include the 6,423 isolated-symbol samples in training + vocab |
| `VALID_LIMIT` | int\|null | null | 60 | cap valid files |
| `TEST_LIMIT` | int\|null | null | 60 | cap test files |

### Preprocessing (all `R` except `MAX_LABEL_TOKENS` / `MIN_TOKEN_COUNT`)

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `HZ` | int | 50 | – | stroke resampling rate |
| `MAX_POINTS` | int | 1200 | 400 | max resampled points per sample |
| `MAX_LABEL_TOKENS` | int | 128 | – | reference labels longer than this are dropped |
| `MIN_TOKEN_COUNT` | int | 3 | – | vocab cutoff; rarer tokens become `<unk>` |
| `FEATURES_V2` | int | 8 | – | **fixed** — validation rejects any other value |
| `FRONTEND_KERNEL` | int | 5 | – | conv kernel of the strided frontend |
| `FRONTEND_STRIDE` | int | 2 | – | point→CTC-frame downsampling (`ceil(T/stride)`) |
| `GAP_CLIP` | float | 6.9088 | – | `log1p` cap (1000 ms) on the inter-stroke time-gap feature |

### Model (all `R` except `DROPOUT`)

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `D_MODEL` | int | 512 | 64 | encoder width — must divide `N_HEADS` |
| `N_HEADS` | int | 8 | 4 | attention heads |
| `N_LAYERS` | int | 11 | 2 | Transformer encoder depth |
| `D_FF` | int | 2048 | 128 | feed-forward width |
| `DROPOUT` | float | 0.1 | – | in [0, 1) |

### Training

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `MULTI_GPU` | bool | true | – | DataParallel over all visible GPUs; false forces 1 GPU |
| `PER_GPU_BATCH` | int | 16 | 8 | samples per forward pass per GPU |
| `EFFECTIVE_BATCH` `R` | int | 32 | 16 | samples per optimizer step (`GRAD_ACCUM` derived) |
| `LR` `R` | float | 4e-4 | – | peak LR: linear warmup for `WARMUP_STEPS`, then cosine decay |
| `WEIGHT_DECAY` | float | 0.01 | – | AdamW weight decay |
| `WARMUP_STEPS` | int | 1000 | 10 | linear LR warmup steps |
| `GRAD_CLIP` `R` | float | 2.0 | – | gradient-norm clip |
| `MAX_EPOCHS` | int | 8 | 1 | **not** a resume key — raise it to extend a finished run |
| `TIME_BUDGET_H` | float | 9.5 | 0.2 | hard stop for the train loop; clamped to **8.5 h** on Kaggle (full mode) so the commit fits the 12 h session |
| `EVAL_SUBSET` | int | 3000 | 30 | valid samples scored for CER during training |
| `TRAIN_EVAL_SUBSET` | int | 1000 | 30 | train samples scored during training |
| `NUM_WORKERS` | int | 2 | 0 | dataloader workers |
| `SEED` `R` | int | 42 | – | RNG seed |
| `SAVE_EVERY_MIN` | float | 10 | 0.05 | checkpoint cadence (`ckpt_last`/`ckpt_prev` rotate) |
| `USE_DRIVE` | bool | false | – | Colab only (checkpoints/cache on Drive); ignored on Kaggle |
| `FORCE_RESUME` | bool | false | – | override recipe + mid-epoch mismatch checks (see §5) |
| `CKPT_AVG_LAST` | int | 3 | 2 | weight-average the last N checkpoints; 0 disables |

### Augmentation (training only; `AUG` itself is `R`)

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `AUG` | bool | true | – | master toggle for the augmentation battery |
| `AUG_PROB` | float | 0.5 | – | per-sample probability |
| `AUG_ROTATE_DEG` | float | 6.0 | – | max rotation (degrees) |
| `AUG_SHEAR` | float | 0.15 | – | max shear |
| `AUG_JITTER` | float | 0.01 | – | coordinate jitter |
| `AUG_DROP_MAX` | float | 0.20 | – | max fraction of dropped points |
| `AUG_ORDER_P` | float | 0.25 | – | stroke-reorder probability (the notebook example sets 0.0) |

### Oversampling

| key | type | default | smoke | meaning |
|---|---|---|---|---|
| `OVERSAMPLE_JSON` | str\|null | null | – | JSON file naming train-store samples to repeat (mining-driven hard-example oversampling); path must exist at config time |
| `OVERSAMPLE_MAX_TIMES` | int | 4 | – | max extra copies per hit |

### Decoding (one definition shared by Python, the emitted JS config and the model card)

| key | type | default | meaning |
|---|---|---|---|
| `DECODE_GRAMMAR` | str | `v2` | `legacy` or `v2` grammar |
| `DECODE_BEAM` | int | 16 | beam width (≥ 1) |
| `DECODE_TOPK` | int | 12 | per-frame top-k candidates |
| `DECODE_BLANK_THRESH` | float | 0.999 | blank suppression threshold, (0, 1] |
| `DECODE_USE_STACK` | bool | true | grammar-stack beam filtering |
| `DECODE_STACK_PEN` | float | 3.0 | penalty for stack-violating candidates |
| `DECODE_AUTOCLOSE` | bool | true | auto-close open `\frac`/matrix environments |
| `DECODE_MAX_DEPTH` | int | 12 | max brace/environment depth (≥ 1) |

### Evaluation / report / release

| key | type | default | meaning |
|---|---|---|---|
| `BEAM_EVAL_N` | int | 3000 | valid samples beam-decoded in the eval stage |
| `ONNX_EVAL_SPLIT` | str | `test` | split for ONNX scoring: `valid` or `test` |
| `ONNX_EVAL_N` | int | 1000 | samples for ONNX scoring |
| `ONNX_EVAL_BS` | int | 8 | batch size for ONNX scoring |
| `ONNX_EVAL_CACHE` | bool | true | cache ONNX eval predictions |
| `LAT_POINTS` | tuple | `(50,150,300,600,1200)` | latency-benchmark point counts |
| `LAT_RUNS` | int | 15 | timing runs per point count |
| `BOOTSTRAP_B` | int | 1000 | bootstrap resamples for confidence intervals |
| `FULL_SPLIT_BEAM` | bool | false | beam-decode the whole split instead of the subset |
| `PARITY_N` | int | 12 | parity fixtures generated/checked |
| `HF_REPO_ID` | str | `your-username/mathwriting-ctc-transformer` | target repo for the release stage |

### Derived — never `--set`

`N_GPU`, `BATCH_SIZE`, `GRAD_ACCUM`. `BATCH_SIZE` = largest divisor of
`EFFECTIVE_BATCH` that is ≤ `PER_GPU_BATCH × N_GPU`; `GRAD_ACCUM = EFFECTIVE_BATCH /
BATCH_SIZE`. On Kaggle T4 ×2 with defaults: 16×2 → `BATCH_SIZE=32`,
`GRAD_ACCUM=1`; with `EFFECTIVE_BATCH=256`: `BATCH_SIZE=32`, `GRAD_ACCUM=8`.
Same optimizer steps and LR schedule either way — that is why GPU count is not a
recipe key.

### Example recipes

```python
SETS = []                                                   # package defaults (LR 4e-4, batch 32, 8 epochs)
SETS = ["MAX_EPOCHS=32"]                                    # keep defaults, just train longer
SETS = ["MAX_EPOCHS=32", "EFFECTIVE_BATCH=256", "LR=1e-3"]  # larger-batch recipe
SETS = ["AUG=false"]                                        # clean, unaugmented baseline
SETS = ["TRAIN_LIMIT=20000", "MAX_EPOCHS=2"]                # quick full-pipeline sanity run
SETS = ["MULTI_GPU=false", "PER_GPU_BATCH=32"]              # 1-GPU semantics on any hardware
```

---

## 4. Where outputs land

On Kaggle (committed with the version output):

```
/kaggle/working/checkpoints/        ckpt_last.pt ckpt_prev.pt ckpt_best.pt
/kaggle/working/checkpoints/logs/   data_report.txt, training history, eink/scorecard JSONs
/kaggle/working/artifacts/          vocab.json, ONNX files, generated JS, parity fixtures
/kaggle/working/checkpoints/hf_release/
```

Throw-away data (tarball, extraction, parse cache) goes to `/kaggle/temp` and is not
committed. Locally the same tree lives under `runs/<mode>/` plus `data/`.

---

## 5. Resuming across sessions

1. The previous version's committed output must be attached: *Add data → Notebook
   Output → pick that version*. `preflight` and `train` then **adopt** its
   `ckpt_*.pt` + logs into `/kaggle/working/checkpoints` (the adoption log line
   includes the recipe recorded inside `ckpt_last.pt`).
2. The `ckpts` cell prints every checkpoint's recorded recipe — use it **before**
   the ~0.5 h dataset download if you suspect the attached version came from an
   older notebook (the notebook text in your editor proves nothing about the run
   that wrote the attached files).
3. `train` refuses to resume silently when the recorded values differ from the
   current `SETS` on any **resume key**:

   `LR, GRAD_CLIP, AUG, EFFECTIVE_BATCH, SEED, D_MODEL, N_HEADS, N_LAYERS, D_FF,
   FEATURES_V2, FRONTEND_STRIDE, HZ, MAX_POINTS, GAP_CLIP`

   Deliberately **not** compared: `MAX_EPOCHS` (raise it to keep training a finished
   run), GPU count / `BATCH_SIZE` / `GRAD_ACCUM` (1-GPU and 2-GPU sessions are the
   same recipe), and everything else (schedule, decode, eval knobs).

When resume fails, you have three options:

| option | how | when |
|---|---|---|
| fresh run | don't attach the old output (or delete the adopted `ckpt_*.pt` in `/kaggle/working/checkpoints`) | you changed the recipe on purpose |
| adopt the old recipe | set `SETS` to exactly the recipe the `ckpts` cell printed | the old weights are what you want to keep training |
| force it | `SETS = [..., "FORCE_RESUME=true"]` | you know the mismatch is acceptable — the run mixes two recipes (e.g. LR jump, new momentum state) |

A checkpoint stopped **mid-epoch** additionally requires the same forward-pass size
(`BATCH_SIZE`): resume in a session with the same GPU count, or `FORCE_RESUME=true`
(the rest of that epoch uses a different sample order). A checkpoint whose
recorded epoch is already `>= MAX_EPOCHS` resumes to "nothing to train" — raise
`MAX_EPOCHS` to continue.

---

## 6. Handy commands inside the notebook

```python
!python -m mathwriting_ctc config {FLAGS}                    # dump the fully resolved config + paths
!python -m mathwriting_ctc history {FLAGS} --last 5          # per-epoch training history
!python -m mathwriting_ctc ckpts {FLAGS} --dir /kaggle/input/<old-run>/checkpoints
!python -m mathwriting_ctc scorecard {FLAGS} --decoders greedy,beam --worst-n 12
!python -m mathwriting_ctc einktest {FLAGS} --samples <eink_collector output dir> --render 6
```

`einktest` scores your own e-ink handwriting (collected with
`tools/eink_collector/`) against the checkpoint — see that tool's README. Its
`prompts.json` coverage validator lives next to the prompts file.

---

## 7. Troubleshooting

| symptom | cause / fix |
|---|---|
| `config error: unknown config key ...` | typo in `SETS`; see §3 for exact spellings |
| `config error: N_GPU is derived — set PER_GPU_BATCH / EFFECTIVE_BATCH instead` | derived keys are not settable |
| `train failed: The checkpoint was trained with different settings ...` | recipe mismatch — `ckpts` cell, then §5's three options |
| mid-epoch `BATCH_SIZE` mismatch | same GPU count, or `FORCE_RESUME=true` |
| `epoch ... >= MAX_EPOCHS ...: resume would skip training` | raise `MAX_EPOCHS` (allowed, not a recipe break) or start fresh |
| `time budget clamped to 8.5 h` | normal on Kaggle full runs — the commit must fit the 12 h session |
| CUDA OOM | lower `PER_GPU_BATCH` (keep `EFFECTIVE_BATCH`: `GRAD_ACCUM` compensates) |
| settings applied but logs show package defaults | stale `FLAGS`: re-run cell 2 after editing `SETS` |
| want a fast end-to-end check | `MODE = "smoke"` first — minutes, excerpt, tiny model |
