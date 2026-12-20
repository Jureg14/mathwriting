# Resume guard clarity — checkpoints now tell you their recipe

Fixes the confusing Kaggle failure:

```
train failed: The checkpoint was trained with different settings (checkpoint, current):
{'LR': (0.0004, 0.001), 'EFFECTIVE_BATCH': (32, 256)}.
```

reported by a run whose notebook cell said `SETS = ["MAX_EPOCHS=32", "EFFECTIVE_BATCH=256", "LR=1e-3"]`.

## Root cause (nothing is wrong with the guard — it was just invisible and late)

1. Every checkpoint stores the **config of the run that saved it**: `_payload()` writes
   `cfg.to_dict()` into the `.pt` file at save time. `check_resume_compat` compares that
   recorded dict against the current `Config.recipe()`. The recorded values are ground
   truth about how those weights were trained.
2. `LR=0.0004` and `EFFECTIVE_BATCH=32` are **exactly the package defaults**
   (`config.py`: `LR: float = 4e-4`, `EFFECTIVE_BATCH: int = 32`). So the run that
   produced the adopted checkpoints was launched **without** `--set LR=1e-3` /
   `--set EFFECTIVE_BATCH=256` — no code path can record 4e-4/32 for a run that had
   those overrides active.
3. How does that square with "both were ran from the same recipe"? Kaggle attaches the
   output of **the version you pick**, produced by the cell contents **as of that
   version's commit**. The repo's own `notebooks/train_kaggle.ipynb` still ships with
   `SETS = []` — earlier commits of the driver ran with the defaults (and default
   `MAX_EPOCHS=8`), and the current `SETS` text was added later. The checkpoint's
   recorded config is the receipt; the notebook text you are editing proves nothing
   about the attached version.
4. The mismatch only surfaced **inside `train`**, after `preflight` + `data` had already
   burned ~30 minutes of the commit's time budget.

## What changed

| File | Change |
|---|---|
| `mathwriting_ctc/training/checkpoint.py` | MODIFIED — the recipe comparison is extracted into `recipe_diff()` (single source of truth). `check_resume_compat`'s refusal message now explains that the values come from the config recorded inside the checkpoint, and points at the `ckpts` stage. NEW helpers: `summarize()` (metadata of one `.pt` file), `describe_checkpoints()` (one line per file: epoch/step/CER/code + compatible/incompatible verdict), `resume_check()` (the `(status, detail)` preflight uses). |
| `mathwriting_ctc/stages/ckpts.py` | NEW — the `ckpts` stage: prints the current recipe and, per `ckpt_*.pt` file (dir or single file via `--dir`), what it records and whether resume would continue, be refused, or skip. Runs in seconds, CPU-only, no dataset. |
| `mathwriting_ctc/cli.py` | MODIFIED — registered `"ckpts"` (with `--dir`), added `_stage_ckpts`, and `preflight` now appends a `[resume]` row to its report: `ok` (fresh / would continue at epoch N), `fail` (recipe mismatch / monolith / mid-epoch split change — i.e. train WILL refuse), `warn` (FORCE_RESUME override, or an already-finished checkpoint that would silently skip). |
| `mathwriting_ctc/paths.py` | MODIFIED — `adopt_kaggle_input`'s note now ends with the adopted `ckpt_last.pt`'s recorded recipe, e.g. `adopted 7 checkpoint file(s) from ... (recorded recipe: LR=0.0004, EFFECTIVE_BATCH=32, MAX_EPOCHS=8, epoch 7, code abc1234)`. torch imported lazily; an unreadable file degrades to the plain note. ALSO FIXES a latent crash: `detect_platform()` raised `ModuleNotFoundError` on machines without any `google` package (`find_spec("google.colab")` raises when the parent package is missing), which broke every CLI stage locally. |
| `notebooks/train_kaggle.ipynb` | MODIFIED — a `ckpts` cell between `preflight` and `data`, so a bad attachment is visible before the ~0.5 h download; header markdown explains the recorded-recipe semantics. |
| `tests/test_checkpoint.py` | MODIFIED — 3 new tests, incl. `test_the_reported_kaggle_mismatch_names_the_recorded_recipe`, which reproduces the exact reported diff `{'LR': (0.0004, 0.001), 'EFFECTIVE_BATCH': (32, 256)}` (defaults recipe vs `--set LR=1e-3 EFFECTIVE_BATCH=256 MAX_EPOCHS=32` on 2 GPUs) and asserts the refusal names it and points at `ckpts`. |
| `mathwriting_ctc/training/tests/test_paths.py` | MODIFIED — adoption note carries the recorded recipe; garbage `ckpt_last.pt` degrades gracefully; `detect_platform` regression test for the missing-`google` crash. |
| `README.md` | MODIFIED — `ckpts` row in the stage table, usage lines, and a resume-semantics bullet on the save-time recipe. |

## What the new output looks like

```
$ python -m mathwriting_ctc ckpts --mode full --set MAX_EPOCHS=32 --set EFFECTIVE_BATCH=256 --set LR=1e-3
current recipe: LR=0.001, EFFECTIVE_BATCH=256, MAX_EPOCHS=32, SEED=42
checkpoint files under /tmp/demo/runs/full/checkpoints:
  ckpt_last.pt: epoch 8 batch 0 step 12345 best CER 0.31, saved by code 8dbcafd+dirty - INCOMPATIBLE with the current recipe: {'LR': (0.0004, 0.001), 'EFFECTIVE_BATCH': (32, 256)}
  ckpt_prev.pt: epoch 8 batch 0 step 12345 best CER 0.31, saved by code 8dbcafd+dirty - INCOMPATIBLE with the current recipe: {'LR': (0.0004, 0.001), 'EFFECTIVE_BATCH': (32, 256)}
```

```
$ python -m mathwriting_ctc preflight ...      # new last row of the report
[FAIL] resume                  recipe mismatch {'LR': (0.0004, 0.001), 'EFFECTIVE_BATCH': (32, 256)} - train will refuse; run `python -m mathwriting_ctc ckpts` for the recorded details
```

Adoption note (preflight/train logs):

```
note: adopted 7 checkpoint file(s) from /kaggle/input/notebooks/.../checkpoints (recorded recipe: LR=0.0004, EFFECTIVE_BATCH=32, MAX_EPOCHS=8, epoch 7, code abc1234)
```

## How to apply

1. Copy the four `mathwriting_ctc/` files and `notebooks/train_kaggle.ipynb` over yours,
   plus the two test files and `README.md`; or `git apply changes.patch` on a tree that
   matches the uploaded zip.
2. On Kaggle, the one-cell version is enough if you don't want to replace the notebook:
   add a cell after `preflight` containing `!python -m mathwriting_ctc ckpts {FLAGS}`.

## What to do about the stuck run

The 7 adopted checkpoints are a defaults-recipe run (LR 4e-4 / batch 32 / `MAX_EPOCHS=8`
defaults). Pick one:

- **Fresh run under your real recipe (recommended):** remove the attached notebook-output
  input (or re-add picking a version that actually ran with your SETS), and start from a
  checkpoint-free directory. With this change, `preflight`'s `[resume]` row and the
  `ckpts` cell confirm "no ckpt_last.pt - train starts fresh" before the download.
- **Continue the old recipe instead:** run with `SETS = ["MAX_EPOCHS=32"]` (LR 4e-4 /
  batch 32 are the defaults, so no override needed). That resumes cleanly and trains on
  to epoch 32 under one consistent recipe.
- **Force it (not recommended):** `--set FORCE_RESUME=true` continues under the CURRENT
  recipe — LR jumps 4e-4 -> 1e-3 and the optimizer state was accumulated at batch 32;
  preflight now shows this as a `[WARN]` row so it is at least a conscious choice.

## Validation done here

- `ruff` clean on all changed files (repo config).
- `tests/` + `mathwriting_ctc/training/tests/`: **94 passed**; the only 21 errors are
  collection errors from the absent `mathwriting_ctc/data` package (a known artifact of
  the uploaded zip — REWORK_FIXES.md section A — untouched by this change).
- End-to-end repro of the reported failure (defaults-recipe checkpoint vs the reported
  recipe): `ckpts` labels both files INCOMPATIBLE with the exact diff from the log,
  `train` refuses with the expanded message, `preflight`'s `[resume]` row is `[FAIL]`
  before any download; `config`, `--version` and notebook JSON re-validated.
