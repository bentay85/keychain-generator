# Devlog

The requirements of Keychain Generator, their progress, and the decisions made
for it with their reasons. How to use the app is in `README.md`, how to
work on the code in `CLAUDE.md`.

- `[ ]`: not yet tested. `[x]`: covered by a test in `tests/` that passes, or
  tested by hand where it says so.
- First written on 2026-12-31 from the code, the tests, the README and the git
  history of version 1.0.0. The user gave the reasons of R-2 and R-4. The other
  reasons of requirements, and the decisions marked *(inferred)*, are Claude's
  best reading of the code: correct them where they are wrong.

## Goal

Turn any picture into a multi-colour, 3D-printable keychain: a 3MF project for
the Snapmaker U1 that is ready to slice in Snapmaker Orca.

## Requirements

### Setup and running

- [x] **R-1** One file, `KeychainGenerator.exe`, downloads Python, the libraries
  and the AI models, then starts the app. A model can be left out. Each item
  shows its licence.
  **Why:** Someone who only wants to make keychains needs no knowledge of
  Python, and the file to share stays small. *Tested by hand on 2026-12-31: the
  user installed it with the real downloads and started the app. The tests use a
  stand-in for uv.*
- [x] **R-2** The exe keeps everything in folders next to itself (`app`, `cache`,
  `logs`, `models`, `python`, `template`, `uv`, `venv`), nowhere else, and that
  folder can be moved. It never changes or deletes a file in `template/`, except to add
  the default template when the folder holds none.
  **Why:** The app must be portable.
- [x] **R-3** Downloads of the setup page can be resumed, and are checked against
  their hash.
  **Why:** The downloads are hundreds of MB: a broken connection must not mean
  starting over, and a damaged file must not be installed.
- [x] **R-4** The app and its models load in the background while the setup page is
  open.
  **Why:** It makes the app more responsive and cuts the time that the user
  waits.
- [x] **R-5** A model that is missing is downloaded when it is first used, and
  checked against its hash.
  **Why:** A model that was left out in the setup can still be used later, and
  running from source needs no separate download step.
- [x] **R-6** The models run on any DirectX 12 graphics card, and on the processor
  if there is none or it fails. A crash of a model does not end the app.
  **Why:** DirectX 12 works on cards of every brand, and a computer without a
  suitable card can still do everything, only slower.

### Printer

- [x] **R-7** The bed, the number of toolheads and the nozzle come from the chosen
  Orca template, never from the user. Users can add templates of their own.
  **Why:** The template already holds them, so they cannot contradict the
  printer that the file is made for.
- [x] **R-8** Warn when the keychain, tab included, does not fit on the bed.
  **Why:** Otherwise the user finds out in the slicer, after all the work is
  done.

### 1. Prepare image

- [x] **R-9** Load PNG, JPG, WebP, AVIF, BMP, GIF and TIFF by button or by dropping
  the file. Phone photos are turned upright, and a picture can be rotated. A file
  that cannot be used gets a message that says why.
  **Why:** Users should not have to convert or turn a picture first, and must
  know what to do when one cannot be used.
- [x] **R-10** Ask before replacing a picture that is open. The next picture keeps
  the printer and the look of the keychain; the rest starts again.
  **Why:** Work is not lost by accident, and a series of keychains in the same
  style needs no setting up again.
- [x] **R-11** Remove the background with the picture's own transparency, with
  BiRefNet (threshold slider) or with a flood fill (tolerance slider).
  **Why:** No method suits every picture: AI for photos and artwork, a flood
  fill for a plain background, and nothing to do when it is transparent already.
- [x] **R-12** Correct the cut-out with the Magic Wand (click or box) and the
  eraser. Both erase, and add back while Ctrl or Alt is held.
  **Why:** No automatic cut-out is always right, and this saves a trip to a
  picture editor.
- [x] **R-13** Small holes that the model was unsure of are filled; this can be
  turned off.
  **Why:** The model sometimes leaves a hole by mistake, such as a lost tooth,
  which would print as a real hole.
- [x] **R-14** Removed parts show dimmed until the crop.
  **Why:** The user can see what is lost and bring it back before it is final.
- [x] **R-15** Warn when the cut-out looks wrong or has loose parts, and offer to
  keep only the largest part.
  **Why:** A loose part prints as a separate piece that falls off the keychain.
- [x] **R-16** Set the height or the width; the other side can follow the
  picture's proportions. Warn when two fixed sides stretch the picture.
  **Why:** A keychain is made to a size in mm, and stretching by accident spoils
  the picture.
- [x] **R-17** Crop and resize to the size and detail (pixels per nozzle width)
  that are set, at most 6 megapixels. Each crop starts from the picture in its
  original size.
  **Why:** More pixels than the nozzle can print only cost time and memory, and
  starting from the original keeps the quality however often it is repeated.

### 2. Colours

- [x] **R-18** Detect the main colours, by default as many as there are toolheads,
  or pick them on the picture.
  **Why:** A colour per toolhead prints without a filament change, and picking
  helps where the detection misses a colour.
- [x] **R-19** The palette has an order that the user can change. The first
  colours, one per toolhead, print side by side; the rest are raised and print
  after a pause. Each row says which toolhead and which pause.
  **Why:** It allows more colours than there are toolheads, and lets the user
  decide which ones need a filament change.
- [x] **R-20** Match every pixel to the palette colour that looks closest. Matching
  again starts from the original colours.
  **Why:** The printer has only the filaments of the palette, so shades and soft
  edges must become one of them.
- [x] **R-21** Clean up spots too small to print. The limit follows the nozzle until
  the user sets it.
  **Why:** The nozzle cannot print them: they would only make the print slower
  and dirtier.
- [x] **R-22** Find and outline details thinner than the nozzle.
  **Why:** They come out broken or not at all, which is better known before
  printing.

### 3. Generate and save

- [x] **R-23** Set the thickness of the colour layer, and the height of raised
  colours in whole layers.
  **Why:** The strength and the look are up to the user, and a raised colour can
  only be as high as whole layers.
- [x] **R-24** A fillet or a bevel of any size along the top and the bottom edge.
  **Why:** Sharp edges feel rough on something that is carried in a pocket.
- [x] **R-25** An optional backing in one of the colours of the flat layer.
  **Why:** It makes the keychain stronger, and thickness in one colour needs few
  filament changes.
- [x] **R-26** An optional key ring tab: the hole goes anywhere, in or beside the
  picture, and the tab reaches from it to the keychain in one piece. Direction,
  width, hole, inner fillet and colour can be set.
  **Why:** A keychain needs a place for its ring, and the best place differs per
  picture.
- [x] **R-27** A 3D preview of the finished keychain that follows the settings, with
  a slider that looks inside layer by layer and marks the pauses.
  **Why:** Mistakes show before filament and hours of printing are spent on
  them.
- [x] **R-28** Save a 3MF with watertight solids, smooth borders between the
  colours, the template's printer and filament settings, new thumbnails, and a
  pause (`M600`) for each filament change. A failed or cancelled save leaves no
  file behind.
  **Why:** The file can be sliced at once, without setting up colours or pauses
  by hand.
- [x] **R-29** Remove loose parts up to 1 mm² without asking; ask about larger ones
  before saving.
  **Why:** Specks are not worth a question, but a larger part may be something
  that the user wants to keep.

### 4. Filament guide

- [x] **R-30** After saving, show what to load in each toolhead at the start and
  after each pause. It belongs to the saved file, and goes away after a change.
  **Why:** Filament in the wrong toolhead spoils the print, and the order is
  hard to remember during a long one.

### The window

- [x] **R-31** Numbered steps: the one that comes next is open and its button is
  blue; it closes when it is done and can be opened again.
  **Why:** A new user always sees what to do next.
- [x] **R-32** Undo and redo for everything: the picture, the colours and every
  setting. Quick changes of one setting are one step.
  **Why:** Users can try things without fear of losing work.
- [x] **R-33** Advanced settings are hidden until asked for.
  **Why:** The defaults suit most keychains, and fewer controls are easier to
  learn.
- [x] **R-34** Every control has a tooltip, also while it is disabled.
  **Why:** The app explains itself, and a disabled control can say what it is
  for.
- [x] **R-35** A progress bar for anything that takes over 200 ms, and Cancel for
  long tasks. The bar at the bottom is only for progress and status.
  **Why:** The user can tell that the app is working and not stuck, and need not
  sit out a mistake.
- [x] **R-36** Logs for finding out what went wrong: the exe keeps what the app
  printed on its last run, and `--log` writes a detailed log when run from
  source.
  **Why:** Users can report a problem without having to make it happen again.

## Decisions

### Structure

| Decision | Reason |
|---|---|
| The app without its window (`engine.py`) knows nothing about any user interface | The window can be replaced, as the C# one replaced the Python one in 1.0.0, and everything can be tested without a window *(inferred)* |
| The window is C# and WPF, and Python runs as a child process that talks over pipes | WPF and its compiler are part of Windows, so one small exe holds the setup page and the window; the AI and 3D libraries need Python *(inferred)* |
| The window decides nothing: it shows the last state that the engine sent | There is one place for the state and undo, so the window and the engine cannot disagree *(inferred)* |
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
| The default detail is 15 pixels per nozzle (it was 8, then 25) | A balance: more keeps finer detail, but at 25 a square keychain of 70 mm needs 19 megapixels, far over the limit of 6; at 15 it needs 7 *(inferred)* |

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
