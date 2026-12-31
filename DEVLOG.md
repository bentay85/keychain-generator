# Devlog

The requirements of Keychain Generator, their progress, and the decisions made
for it with their reasons. How to use the app is in `README.md`, how to
work on the code in `CLAUDE.md`.

- `[ ]`: not yet tested and committed. `[x]`: committed, and covered by a test in
  `tests/`.
- First written on 2026-12-31 from the code, the tests, the README and the git
  history of version 1.0.0. A decision without a reason says so: the reason was
  not written down anywhere.

## Goal

Turn any picture into a multi-colour, 3D-printable keychain: a 3MF project for
the Snapmaker U1 that is ready to slice in Snapmaker Orca.

## Requirements

### Setup and running

- [ ] **R-1** One file, `KeychainGenerator.exe`, downloads Python, the libraries
  and the AI models, then starts the app. A model can be left out. Each item
  shows its licence. *(released in 1.0.0; tested with a stand-in for uv, so the
  real downloads of Python and the libraries are not)*
- [ ] **R-2** The exe keeps everything in folders next to itself (`app`, `cache`,
  `logs`, `models`, `python`, `template`, `uv`, `venv`), nowhere else, and that
  folder can be moved. It never changes or deletes a file in `template/`, except to add
  the default template when the folder holds none. *(released in 1.0.0)*
- [ ] **R-3** Downloads of the setup page can be resumed, and are checked against
  their hash. *(released in 1.0.0)*
- [ ] **R-4** The app and its models load in the background while the setup page is
  open. *(released in 1.0.0)*
- [x] **R-5** A model that is missing is downloaded when it is first used, and
  checked against its hash.
- [x] **R-6** The models run on any DirectX 12 graphics card, and on the processor
  if there is none or it fails. A crash of a model does not end the app.

### Printer

- [x] **R-7** The bed, the number of toolheads and the nozzle come from the chosen
  Orca template, never from the user. Users can add templates of their own.
- [ ] **R-8** Warn when the keychain, tab included, does not fit on the bed.
  *(released in 1.0.0)*

### 1. Prepare image

- [x] **R-9** Load PNG, JPG, WebP, AVIF, BMP, GIF and TIFF by button or by dropping
  the file. Phone photos are turned upright, and a picture can be rotated. A file
  that cannot be used gets a message that says why.
- [x] **R-10** Ask before replacing a picture that is open. The next picture keeps
  the printer and the look of the keychain; the rest starts again.
- [x] **R-11** Remove the background with the picture's own transparency, with
  BiRefNet (threshold slider) or with a flood fill (tolerance slider).
- [x] **R-12** Correct the cut-out with the Magic Wand (click or box) and the
  eraser. Both erase, and add back while Ctrl or Alt is held.
- [x] **R-13** Small holes that the model was unsure of are filled; this can be
  turned off.
- [x] **R-14** Removed parts show dimmed until the crop.
- [x] **R-15** Warn when the cut-out looks wrong or has loose parts, and offer to
  keep only the largest part.
- [x] **R-16** Set the height or the width; the other side can follow the
  picture's proportions. Warn when two fixed sides stretch the picture.
- [x] **R-17** Crop and resize to the size and detail (pixels per nozzle width)
  that are set, at most 6 megapixels. Each crop starts from the picture in its
  original size.

### 2. Colours

- [x] **R-18** Detect the main colours, by default as many as there are toolheads,
  or pick them on the picture.
- [x] **R-19** The palette has an order that the user can change. The first
  colours, one per toolhead, print side by side; the rest are raised and print
  after a pause. Each row says which toolhead and which pause.
- [x] **R-20** Match every pixel to the palette colour that looks closest. Matching
  again starts from the original colours.
- [x] **R-21** Clean up spots too small to print. The limit follows the nozzle until
  the user sets it.
- [x] **R-22** Find and outline details thinner than the nozzle.

### 3. Generate and save

- [x] **R-23** Set the thickness of the colour layer, and the height of raised
  colours in whole layers.
- [x] **R-24** A fillet or a bevel of any size along the top and the bottom edge.
- [x] **R-25** An optional backing in one of the colours of the flat layer.
- [x] **R-26** An optional key ring tab: the hole goes anywhere, in or beside the
  picture, and the tab reaches from it to the keychain in one piece. Direction,
  width, hole, inner fillet and colour can be set.
- [x] **R-27** A 3D preview of the finished keychain that follows the settings, with
  a slider that looks inside layer by layer and marks the pauses.
- [x] **R-28** Save a 3MF with watertight solids, smooth borders between the
  colours, the template's printer and filament settings, new thumbnails, and a
  pause (`M600`) for each filament change. A failed or cancelled save leaves no
  file behind.
- [x] **R-29** Remove loose parts up to 1 mm² without asking; ask about larger ones
  before saving.

### 4. Filament guide

- [x] **R-30** After saving, show what to load in each toolhead at the start and
  after each pause. It belongs to the saved file, and goes away after a change.

### The window

- [x] **R-31** Numbered steps: the one that comes next is open and its button is
  blue; it closes when it is done and can be opened again.
- [x] **R-32** Undo and redo for everything: the picture, the colours and every
  setting. Quick changes of one setting are one step.
- [x] **R-33** Advanced settings are hidden until asked for.
- [x] **R-34** Every control has a tooltip, also while it is disabled.
- [x] **R-35** A progress bar for anything that takes over 200 ms, and Cancel for
  long tasks. The bar at the bottom is only for progress and status.
- [ ] **R-36** Logs for finding out what went wrong: the exe keeps what the app
  printed on its last run, and `--log` writes a detailed log when run from
  source. *(released in 1.0.0)*

## Decisions

### Structure

| Decision | Reason |
|---|---|
| The app without its window (`engine.py`) knows nothing about any user interface | *Not recorded* |
| The window is C# and WPF, and Python runs as a child process that talks over pipes | *Not recorded* |
| The window decides nothing: it shows the last state that the engine sent | *Not recorded* |
| The C# code is limited to C# 5 | It is compiled with the compiler that is part of Windows, so building needs nothing extra |
| Each AI model runs in a process of its own | A graphics driver can take the process down; the app goes on and tries again on the processor |
| The 3D preview is made on a thread of its own, not as a job | Nothing has to wait for it |
| The setup starts Python directly, not through `venv\Scripts` | Those stubs hold absolute paths, and the folder must be movable |
| Colours, font and sizes live only in `theme.py` | The app and the setup page stay the same |
| Undo keeps up to 200 steps, and 1 GB of pictures | Most steps are only a setting; the pictures are what takes memory |

### Pictures and models

| Decision | Reason |
|---|---|
| BiRefNet General Lite in half precision | The same cut-outs as in full precision, with half the graphics memory |
| Graph fusion is off for the models | The masks are the same; with it, BiRefNet is slower and needs several times the memory |
| The background is removed on a copy of at most 5 megapixels; the crop takes its colours from the original | Every undo step keeps a copy |
| Only holes under 0.1 % of the subject that the model was unsure of are filled | In real pictures the mistakes were up to 0.055 %, and real gaps beside arms from 0.13 % |
| Matching always starts from the picture before the match | A picture that is already reduced to a few colours would lose quality each time |
| The default detail is 15 pixels per nozzle (it was 8, then 25) | *Not recorded* |

### The 3MF

| Decision | Reason |
|---|---|
| Built from a template project | The user's printer and filament settings carry over |
| The files, names and prefixes inside match what Snapmaker Orca writes itself | Orca compares names literally and refuses to load anything else |
| Pauses use `M600` in the format of Orca 2.4.3 | It is what Orca writes for the U1 |
| Colours beyond the toolheads are raised | They print on top after a pause, so the filament can be changed |
| Each colour grows 0.05 mm into its neighbours, but not in the 3D preview | The slicer leaves hairline gaps between parts that only touch; on the screen the overlap would flicker |
| The borders of all colours are smoothed together | Removes the pixel staircase without opening gaps between the colours |
| Only settings that belong to a filament are resized; the printer's stay as in the template | Those belong to the physical toolheads |
| The file is written beside the target, checked, and then moved into place | A failed save leaves no broken file |
