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

- **Top third**: the current prompt (monospace, MathWriting ground-truth
  notation, e.g. `x^{2}`, `\frac{a}{b}`, `sqrt(2)`), the group tag, and a
  status line (`N this session · M on disk · K for this prompt`).
- **Bottom two thirds**: the whiteboard. Write the prompt with the pen.
- **Buttons**: `Done` (saves the pair), `Retry` (erases the whiteboard, keeps
  the prompt), `Skip` (next prompt, saves nothing).
- **Keys**: `Enter` = Done, `R` = Retry, `S` = Skip, `Ctrl+Z` = remove last
  stroke.
- Prompts are shuffled within their groups once per page load and cycle
  forever, so you can keep writing and coverage spreads across the list.
  Writing multiple variants of the same prompt is encouraged — the stats line
  shows how many samples each prompt already has.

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
`\frac{}{}`, `sqrt(...)`) so the saved labels are directly usable as CTC
targets. The shipped default has 151 prompts in 6 groups
(digits / lowercase / uppercase / greek / operators / expressions).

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
MathWriting dataset (`X Y T` points, `<annotation type="label">` with the
prompt), so your existing data pipeline (`*.inkml` globbing, dataset root
layout) can ingest a collected split directly, e.g. as
`data/mathwriting-eink/collected/*.inkml`.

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
  `prompts.json` on every load.
