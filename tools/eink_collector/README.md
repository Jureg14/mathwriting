# E-ink Handwriting Sample Collector

A tiny, zero-dependency tool to collect `(text, ink)` pairs for the
`mathwriting_ctc` project: the page shows a prompt (a character, number or
short equation from an editable list), you write it on a whiteboard with your
USB drawing tablet, press **Enter**, and the pair (prompt text + raw stroke
data) is saved locally as JSON — nothing leaves your machine.

Python 3.8+, standard library only. No `pip install` needed.

## Quick start (Windows)

```
cd E:\Projects\mathwriting\eink_collector
python collector.py
```

Your browser opens `http://127.0.0.1:8765/` automatically. Samples are saved
to `.\collected_samples\` (change with `--out D:\somewhere`).

The browser must see the tablet as a pointer device — Chrome, Edge or Firefox
all work. Mouse and touch also work.

## How the page works

- **Top third**: the current prompt **rendered as LaTeX** (KaTeX, bundled in
  `static/katex/`, works offline), the group tag, the exact raw label that will
  be saved (small monospace, e.g. `\Theta`), and a status line
  (`N this session · M on disk · K for this prompt`). The rendered size
  adapts so tall expressions such as `\sum_{i=1}^{n}` always fit.
- **Bottom two thirds**: the whiteboard. Write the prompt with the pen.
- **Buttons**: `Done` (saves the pair), `Retry` (erases the whiteboard, keeps
  the prompt), `Skip` (next prompt, saves nothing), `Undo` (removes the last
  stroke — handy on a tablet without a keyboard).
- **Keys**: `Enter` = Done, `R` = Retry, `S` = Skip, `Ctrl+Z` = remove last
  stroke.
- **Data button** (bottom left): opens a full-screen table of everything
  collected so far, newest first: the **rendered e-ink** (a thumbnail redrawn
  from the saved strokes, cropped to the ink), the **label**, the **normalized
  label** (what `export_inkml.py` writes to `<annotation type="normalizedLabel">`),
  the label rendered as LaTeX for a quick side-by-side check, and details
  (group, strokes, points, time). Use the filter box to find one label and
  `Load more` for older samples. `Esc` or `Close` returns to the whiteboard
  (Enter/R/S are disabled while the table is open, so nothing is saved by
  accident). The normalizer lives in `normalize_label()` in `collector.py`; the
  viewer and the exporter share it.
- **Dots** (`.`, `,`, the dots of `%`, `i`, `:`): nothing is filtered out, every
  stroke the pen reports is saved, even a single-point tap. A finished tap or a
  tiny scribble is *drawn* as a solid dot so it is always visible; the saved
  points are untouched. The server log prints `strokes=N points=M` for every
  save if you want to confirm.
- **Group dropdown** (bottom left): practise only one group, e.g. just `greek`.
- Prompts are ordered **least-collected first** (ties shuffled) every time the
  page loads, so each session automatically fills the gaps left by earlier
  ones instead of restarting at the digits. Writing multiple variants of the
  same prompt is encouraged — the stats line shows how many samples each prompt
  already has.

## Editing the prompt list

Open `prompts.json` next to `collector.py` and edit, then refresh the page
(no server restart needed). Format: either a flat list of strings or an
object of named groups:

```json
{
  "digits": ["0", "1", "2"],
  "expressions": ["1+1=2", "x^{2}+y^{2}=z^{2}", "\\frac{a}{b}"]
}
```

Use the same notation as the MathWriting ground truth (`\pi`, `^{2}`, `_{i}`,
`\frac{}{}`) so the saved labels are directly usable as CTC targets. The
shipped default has 151 prompts in 6 groups
(digits / lowercase / uppercase / greek / operators / expressions).

The label is what gets saved; the page renders it as LaTeX **exactly as
written**, so `\sqrt{2}` shows a radical and `\sin(x)` the upright function
name, while a plain `sin(x)` would show the italic letters `s i n`. Write
functions and roots as LaTeX commands (`\sin`, `\log`, `\sqrt{...}`), like
MathWriting does. Mind the spaces: `a\neqb` is not valid LaTeX (it reads `\neqb`), write
`a\neq b`.

Some labels are valid ground truth but not valid LaTeX on their own (`{`, `}`,
`%`, `^`, `_`, `~`). For those the page automatically draws an escaped version
while still saving the label as written. To control what is drawn for any
prompt, use the object form:

```json
{"label": "{", "display": "\\{"}
```

If a prompt in `prompts.json` cannot be parsed as LaTeX, the page tells you in
the status line on load (details in the browser console) and shows the raw
text instead of a blank prompt.

## Where the data goes and its format

```
collected_samples/
  manifest.jsonl            one line per sample: file, label, counts, device
  samples/
    20261219_153012_123_00001_3+4=7.json
```

Each JSON file:

```json
{
  "format_version": 1,
  "id": "20261219_153012_123_00001_3+4=7",
  "label": "3+4=7",
  "prompt_index": 42,
  "group": "expressions",
  "strokes": [[{"x": 120.5, "y": 88.2, "t": 0.0, "p": 0.35}, ...], ...],
  "canvas": {"width": 1280.0, "height": 640.0},
  "device": {"pointer_type": "pen", "max_pressure": 0.8, "dpr": 2.0, "user_agent": "..."},
  "duration_ms": 4123.0,
  "n_points": 87,
  "session_id": "s-ab12cd34",
  "collected_at": "2026-12-19T15:30:16.123-03:00"
}
```

Notes:

- `prompt_index` is the position of the prompt in `prompts.json` (stable
  across sessions); `group` is its group name (`null` for a flat list).
- `x`, `y` are board coordinates in CSS pixels (y grows downward); `t` is in
  ms from the first stroke of the sample; `p` is the raw pointer pressure
  (0 for devices without pressure, e.g. mouse gives 0.5).
- Points use the browser's coalesced events, so high-rate tablets (100–200 Hz)
  are captured at full resolution.
- `device` metadata lets you filter by device later — useful to separate
  tablet-pen data from real e-ink data.

## Exporting to MathWriting-style InkML

```
python export_inkml.py --src collected_samples --dst collected_samples/inkml
```

Writes one `<id>.inkml` per sample using the exact trace format of the
MathWriting dataset (`X Y T` points, `<annotation type="label">` and
`<annotation type="normalizedLabel">` with the prompt), so your existing data pipeline (`*.inkml` globbing, dataset root
layout) can ingest a collected split directly, e.g. as
`data/mathwriting-eink/collected/*.inkml`.

## Testing a trained model on collected samples

You do not need the InkML export to evaluate: from the repo root (the checkout
that contains `mathwriting_ctc/`), the `einktest` stage scores any checkpoint
against the collected JSONs directly — no dataset download, no cache:

```
python -m mathwriting_ctc einktest --mode full \
    --samples tools/eink_collector/collected_samples \
    --ckpt runs/full/checkpoints/ckpt_best.pt
```

The stage preprocesses every sample with the same pipeline the model was
trained on (`data.preprocess.preprocess_ink`), decodes it (greedy + beam+stack;
`--sources pytorch,onnx_int8` adds the exported ONNX variants) and writes
`eink_test.json`, `eink_test.md` and `eink_test_predictions.jsonl`
(label vs prediction for every sample) to `runs/<mode>/checkpoints/logs/`.
The console shows CER per prompt group (digits / greek / expressions / ...),
the top confusion pairs and the worst samples. `--render 12` additionally
draws a PNG contact sheet of the worst samples' ink — the fastest way to spot
e-ink capture problems (thin strokes, shifted baseline, clipped ink). OOV
reference tokens and labels over MAX_LABEL_TOKENS are flagged per sample
instead of silently distorting CER. See the "Testing on your own e-ink
samples" section in the repo README for all flags.

## Collecting on a real e-ink device (optional)

If your e-ink tablet has a browser, serve on the LAN and open the page on the
tablet — its stylus becomes another capture source:

```
python collector.py --host 0.0.0.0
```

The banner prints the LAN URL; open it on the tablet and write there.
Samples saved this way are real e-ink-domain data. Use the `device` field in
`manifest.jsonl` to tell sources apart.

## CLI options

```
--port 8765        server port
--host 127.0.0.1   bind address (0.0.0.0 = visible on the LAN)
--out collected_samples   output directory
--no-browser       do not auto-open the browser
```

## Troubleshooting

- **No ink when writing** — the browser may be blocking pointer events or the
  tablet driver is not in "Windows Ink"/pen mode. Try Chrome/Edge, and check
  that the tablet works in e.g. MS Paint. Mouse is always a fallback.
- **"Save failed" / red status** — the page could not reach the server; make
  sure `python collector.py` is still running in a terminal.
- **Accidental refresh with unsaved ink** — the browser asks to confirm
  leaving; save with Enter before reloading.
- **Prompt list looks stale** — refresh the page; the server re-reads
  `prompts.json` on every load. If the file has a JSON typo, the page shows the
  parser's error instead of the old list.
- **Prompts appear as raw text (`\Theta`) instead of symbols** — the
  `static/katex/` folder is missing or was not copied next to `collector.py`.
