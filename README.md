# Keychain Generator

Turn an image (photo, anime art, logo...) into a **multi-colour,
3D-printable keychain project** for the Snapmaker U1 — a ready-to-slice
Snapmaker Orca **3MF** with the artwork extruded per colour, an optional
solid backing slab, and an optional key ring.

## What the app does

A PySide6 desktop GUI walks you through three workflow stages (the panel
border turns green when a stage is done):

1. **Prepare image** — load a `jpg`/`png`, remove the background with an
   AI segmentation model (rembg: ISNet Anime / ISNet General / BiRefNet
   General, GPU-accelerated via DirectML with CPU fallback) or with a
   model-free corner **Flood Fill** (tolerance slider — great for
   solid-colour backgrounds); the slider shown follows the selected
   method. Then crop to the subject and resize to a target megapixel
   count.
2. **Colours** — autodetect the image's colours (K-means) or pick them by
   clicking on the image, adjust the palette, then **Match Colours**: every
   pixel is mapped to its nearest palette colour. The palette may hold more
   colours than the printer has toolheads.
3. **Generate and save** — set the keychain size (height/width/thickness
   in mm), optionally a solid-colour **backing** slab (shaped like the
   subject silhouette) and an optional **key ring** (draggable to position
   it), pick a template project (`ref/Snapmaker U1.3mf` by default), and
   **Generate and Save 3MF**.

The export builds watertight geometry per colour — the colours that fit
the printer's toolheads print as one piece on the main bed, every extra
colour becomes its own bed — and writes it as a Snapmaker Orca project by
copying the template 3MF and rewriting only the geometry/settings entries,
so the file opens in the slicer with your template's printer, filament and
speed settings intact. Preview the print in the slicer (there is no 3D
viewer in the app). Undo/redo (Ctrl+Z / Ctrl+Y) is available throughout.

Full behaviour is specified in [`REQUIREMENTS.md`](REQUIREMENTS.md);
[`CHANGELOG.md`](CHANGELOG.md) tracks its history.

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

- `src/keychain_generator/` — source (`app.py` GUI, `export3mf.py` geometry +
  3MF writer, `log.py`)
- `ref/` — Orca template projects (only `Snapmaker U1.3mf` is tracked)
- `output/` — generated 3MF files
- `logs/` — run logs (only written with `--log`)
