# Keychain Generator

Turn an image (photo, anime art, logo...) into a **multi-colour,
3D-printable keychain project** for the Snapmaker U1: a ready-to-slice
Snapmaker Orca **3MF** with the artwork extruded per colour, an optional
solid backing slab, and an optional key ring.

![Main window](media/01_image_loaded.png)

## What you need

- [uv](https://github.com/astral-sh/uv): install it first, following the
  instructions on that page. The project is managed with uv; do not use
  bare `pip` or `venv`.
- Python 3.12 (`uv` fetches it automatically if needed)
- Windows. A DirectX 12 GPU speeds up background removal; without one it
  falls back to the CPU.

## Setup

```powershell
git clone https://github.com/bentay85/keychain-generator.git
cd keychain-generator
uv sync
```

## Run

```powershell
uv run keychain-generator
```

The first time you use an AI background-removal model, it is downloaded
automatically. Flood Fill needs no download.

## Using the app

The window has three columns. The **Printer** settings sit at the top left,
the image preview is in the middle, and the three **stages** run down the
left and right. Each stage unlocks when the one before it is done (a note
tells you what is missing), and its border turns green when complete.
Undo and redo (Ctrl+Z / Ctrl+Y, or the Undo / Redo buttons) step back
through your changes.

### 1. Printer

- **Number of Toolheads**: how many nozzles / toolheads the printer has (4 on the U1).
  It also sets how many palette colours go on the main bed (see Stage 2).
- **Nozzle diameter**: 0.40 mm by default. It limits fine detail: features
  thinner than the nozzle are merged into their neighbours in the print
  preview.

### 2. Stage 1: Prepare image

1. Click **Load Image** and choose a `.jpg` or `.png`.
   ![Image loaded](media/01_image_loaded.png)
2. Pick a **Method** and click **Remove Background**:
   - **ISNet Anime**, **ISNet General** or **BiRefNet General** are AI models
     that find the subject in most photos and artwork. Use the **threshold**
     slider to tighten or loosen the edge.
   - **Flood Fill (no model)** is quick and works well on a solid-colour
     background. Use the **tolerance** slider to set how close a colour must
     be to the background to be removed.
   ![Background removed](media/02_background_removed.png)
3. Set the **Keychain height** (or width). The other side follows the
   picture's proportions. Tick **auto** on a side to let it follow.
4. Set the **Detail** (pixels per nozzle width). The default is 15. A higher
   value keeps finer detail, but the image gets larger. The size is capped at
   6 megapixels, and the line under the button shows the resulting pixels per
   mm and size.
5. Click **Crop and Resize**. The subject is cropped and scaled to the
   keychain size and detail you chose.
   ![Cropped and resized](media/03_crop_and_resize.png)

### 3. Stage 2: Colours

1. Set **Number of colours to autodetect** and click **Detect Colours**
   (K-means). Or click **Pick Colour on Image** and click the colours you
   want. The number of nozzles sets how many colours the detection finds by
   default.
2. Arrange the palette. Each row is numbered in palette order: use ▲ and ▼ to
   move a colour, and ✕ to remove it. **The first colours print on the main
   bed**, one per nozzle. Colours after them each print on their own extra
   bed.
3. Click **Match Colours**. Every pixel is replaced with the nearest palette
   colour.
   ![Colours matched](media/04_colours_matched.png)

Background tasks such as Detect, Match, Generate and the preview can be
stopped with **Cancel** next to the progress bar.

### 4. Stage 3: Generate and save

- **Colour layer thickness**: the coloured part, 1 mm by default.
- **Tolerance for pieces on extra beds**: a colour that does not fit on the
  main bed is printed as its own piece. That piece is shrunk by this amount
  on each side (0.05 mm by default), so it fits its cut-out with clearance.
  Set it to 0 for the exact size.
- **Include backing**: a single-colour base under the colour layer, 3 mm by
  default. Pick its colour from the **Backing colour** list, which holds the
  first colours of the palette (as many as there are nozzles). Fewer colour
  changes are needed on the printer.
- **Include key ring**: adds a ring. Use **Reposition Key Ring**, then drag
  the ring into place on the preview.
- **Show print preview**: shows what will print. Details too thin for the
  nozzle are merged, and the status bar says how many.
- **Template project**: the Orca project whose printer, filament and speed
  settings the file uses (see below).
- **Generate and Save 3MF**: choose where to save the file. Open it in
  Snapmaker Orca to slice and print.

The key ring uses the same colour list as the backing. Both can only use
colours from the main bed, so reorder the palette if you want a different
colour there.

## Your own printer template

The 3MF is built from a template project so your printer and filament
settings carry over. The repository ships with `ref/Snapmaker U1.3mf`. To
use a template from your own printer:

1. In Snapmaker Orca, set up a project for your printer and filament, and
   save it as a `.3mf`.
2. Copy that file into the `ref` folder of your clone.
3. Restart the app. The file now appears in the **Template project** dropdown.

Files you put in `ref/` stay on your machine. Git ignores them (only the
default template is tracked), so they are never pushed.

## Repository layout

- `src/keychain_generator/`: source code
  - `app.py`: main window; the window's parts are in `app_*.py`
    (`app_layout`, `app_image`, `app_printer`, `app_palette`, `app_export`,
    `app_preview`, `app_constants`)
  - `imaging.py`: image helpers (cropping, resizing, colour detection)
  - `export3mf.py`: 3MF export, built from the `export_*.py` modules
  - `workers.py`: background threads (background removal, tasks)
  - `paths.py`, `log.py`: file locations and logging
- `ref/`: Orca template projects (see above)
- `media/`: screenshots used in this README

## Credits

This project was developed with the help of these large language models:

- **Claude** (Anthropic)
- **Qwen 3.8 Flash Next** (Qwen)
