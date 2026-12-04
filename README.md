# Keychain Generator

Turn an image (photo, anime art, logo...) into a **multi-colour,
3D-printable keychain project** for the Snapmaker U1 — a ready-to-slice
Snapmaker Orca **3MF** with the artwork extruded per colour, an optional
solid backing slab, and an optional key ring.

## What the app does

A PySide6 desktop GUI walks you through three stages. Each stage unlocks
when the one before it is done (the locked panel tells you what to finish),
and its border turns green once it is complete. Undo/redo (Ctrl+Z / Ctrl+Y)
locks and unlocks stages again as you step back and forth.

**Printer** (always available) - the number of nozzles (toolheads) and the
nozzle diameter. The diameter sets how much detail the image keeps: one
pixel is a quarter of the nozzle width.

1. **Prepare image** - load a `jpg`/`png`, remove the background with an
   AI segmentation model (rembg: ISNet Anime / ISNet General / BiRefNet
   General, GPU-accelerated via DirectML with CPU fallback) or with a
   model-free corner **Flood Fill** (tolerance slider - great for
   solid-colour backgrounds). Set the keychain height or width (the other
   side follows the picture), then **Crop and Resize**: the subject is
   cropped and scaled so every pixel matches the nozzle. A line under the
   button tells you the detail in plain words.
2. **Colours** - choose how many toolheads to use, then how many colours to
   autodetect (K-means), or pick colours by clicking on the image. Adjust
   the palette and press **Match Colours**, which maps every pixel to its
   nearest palette colour. The palette may hold more colours than toolheads;
   the least-used colours then print on extra beds.
3. **Generate and save** - the keychain is a thin **colour layer** (1 mm by
   default) sitting on a single-colour **backing** (3 mm, on by default,
   in your most-used colour) - far fewer colour changes than printing the
   whole thing in colour. Optionally add a **key ring** (drag it into
   place), pick a template project (`ref/Snapmaker U1.3mf` by default), and
   **Generate and Save 3MF**. The ring and backing can only use colours
   that fit the toolheads on the main bed.

**Show print preview** (stage 3) shows what will really print: details too
thin for your nozzle are merged into their neighbouring colours, and the
status bar says how many.

Matching, generating and the preview run in the background; a **Cancel**
button next to the progress bar stops them without changing anything.

The export builds watertight geometry per colour - the colours that fit
the toolheads print as one piece on the main bed, every extra colour
becomes its own bed - and writes it as a Snapmaker Orca project by copying
the template 3MF and rewriting only the geometry/settings entries (and the
plate thumbnails, which show your keychain), so the file opens in the
slicer with your template's printer, filament and speed settings intact.
Preview the print in the slicer (there is no 3D viewer in the app).

## Requirements

- [uv](https://docs.astral.sh/uv/) (the project is managed with uv — do
  not use bare `pip`/`venv`)
- Python 3.12 (`uv` will fetch it via `.python-version` if needed)
- Windows with a DirectX 12 GPU for accelerated background removal
  (falls back to CPU automatically when none is found)

## Setup

```
git clone https://github.com/bentay85/keychain-generator.git
cd keychain-generator
uv sync
```

The default template project `ref/Snapmaker U1.3mf` ships with the repo.
To use one of your own Orca projects as a template, drop its `.3mf` into
`ref/` — it appears in the **Template project** dropdown.

## Run

```
uv run keychain-generator            # GUI, logging off
uv run keychain-generator --log      # GUI with DEBUG logs to logs/run_<timestamp>.log
```

The first run of a segmentation model downloads it automatically.

## Repo layout

- `src/keychain_generator/` — source (`app.py` GUI, `imaging.py` image
  helpers, `workers.py` background threads, `export3mf.py` geometry + 3MF
  writer, `log.py`)
- `tests/` — `uv run pytest`
- `ref/` — Orca template projects (only `Snapmaker U1.3mf` is tracked)
- `output/` — generated 3MF files
- `logs/` — run logs (only written with `--log`)
