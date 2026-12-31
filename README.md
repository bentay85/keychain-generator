<div align="center">

<img src="media/icon.png" width="88" alt="">

# Keychain Generator

**Turn any picture into a multi-colour, 3D-printable keychain.**

[![Release](https://img.shields.io/github/v/release/bentay85/keychain-generator?label=release)](https://github.com/bentay85/keychain-generator/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Platform: Windows](https://img.shields.io/badge/platform-Windows%20x64-0078d4)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)

[**Download**](https://github.com/bentay85/keychain-generator/releases/latest) ·
[Install](#two-ways-to-run-it) ·
[Using the app](#using-the-app) ·
[Your own printer](#your-own-printer-template) ·
[Run from source](#option-2-run-from-source)

<img src="media/06_3d_preview.png" width="900" alt="The app: the finished keychain in 3D, with the steps beside it">

</div>

Load a photo, anime art or a logo, and get a **3MF project** for the Snapmaker
U1 that is ready to slice in Snapmaker Orca: the artwork extruded per colour, an
optional solid backing, rounded edges and an optional key ring tab. More colours
than toolheads? The rest is raised, and the printer pauses so you can swap filament.

## Two ways to run it

Both give you the same app, and both need 64-bit Windows. A DirectX 12 graphics
card speeds up background removal; without one it runs on the processor.

| | [Option 1: the exe](#option-1-the-exe-recommended) | [Option 2: from source](#option-2-run-from-source) |
|---|---|---|
| **For** | Everyone who just wants to make keychains | Anyone who wants to read or change the code |
| **You need** | Nothing else | [uv](https://github.com/astral-sh/uv) and Git |
| **How** | Download one file and open it | Clone the repository and run it with `uv` |

You only need one of them.

### Option 1: the exe (recommended)

1. Get `KeychainGenerator.exe` from the
   [Releases page](https://github.com/bentay85/keychain-generator/releases)
   and put it in an empty folder of its own.
2. Open it and click **Download**. The setup page fetches Python, the
   libraries and the AI background-removal models (about 365 MB with all
   models; untick one if you don't want it). Each item links to its license.
3. Click **Start Keychain Generator**. Next time, that is the only step.
   Once everything is downloaded, the app and its AI models already load in
   the background while this page is open, so it starts quickly.

![Setup page](media/00_setup.png)

Everything is kept in folders next to the exe, so give it an empty folder. You
can move that folder. To uninstall, delete it, but first take out any 3MF files
or templates of yours that you want to keep. The folders you may
want to open:

- `template`: put your own [printer template](#your-own-printer-template) here
- `logs`: details if something goes wrong

The exe is not signed, so Windows may warn about an unknown publisher: choose
**More info**, then **Run anyway**.

### Option 2: run from source

1. Install [uv](https://github.com/astral-sh/uv), following the instructions on
   that page. It gets Python 3.12 and the libraries for you; do not use bare
   `pip` or `venv`.
2. Get the code and its libraries:

   ```powershell
   git clone https://github.com/bentay85/keychain-generator.git
   cd keychain-generator
   uv sync
   ```

3. Start the app. Next time, that is the only step:

   ```powershell
   uv run python frontend/build.py --run
   ```

This builds the window with the C# compiler that is part of Windows, then opens
the app from your clone, without the setup page. The first time you use an AI
model, it is downloaded into `models/`. Flood Fill needs no download.

## Using the app

The printer and the four numbered steps run down the left, and the preview is
on the right: **2D** for the picture, **3D** for the finished keychain. The step
you are at is open. It closes when it is done, shows **Done** with a green
border, and the next one opens. Click the title of a step to open it again and
change something. The blue button is always the next step.

- **Undo** and **redo** (the arrows at the top right, or Ctrl+Z / Ctrl+Y) step
  through everything you change: the picture, the colours and every setting.
- **Advanced settings** shows more settings. They are marked *(advanced)* below;
  the defaults suit most keychains.
- Point at any control to read what it does.
- Drag the gap between the settings and the preview to make the settings wider.
- The bar at the bottom shows what the app is doing and how far it is.

### Printer

Choose the **Template** first: the Orca project that the file is made from (see
[below](#your-own-printer-template)). The size of the print bed, the number of
toolheads and the nozzle diameter are read from it, and shown under it:

- The toolheads set how many palette colours print side by side (see step 2),
  and how many colours the detection looks for.
- The nozzle sets how many pixels the picture gets, and which details are too
  thin to print.
- The app warns when the keychain does not fit on the bed.

### 1. Prepare image

Use a clean picture with plain colours and bold outlines, such as a logo or a
cartoon. The app prints the shapes as they are: outlines thinner than the nozzle
(0.4 mm on a 70 mm keychain is 1/175 of its height) come out broken or not at all.
Once the colours are matched, the app warns about them. Point at the warning to see them outlined in red.

1. Click **Load Image**, or drop a picture on the window. PNG, JPG, WebP,
   AVIF, BMP, GIF and TIFF work. Phone photos are turned upright, and a file that cannot be used (damaged, too
   small, not a picture) gets a message that says why. Use **Rotate Left** and
   **Rotate Right** if the picture is on its side. If a picture is open already,
   the app asks before it replaces it.
   ![Image loaded](media/01_image_loaded.png)
2. Pick a **Method** and click **Remove Background**:
   - **Transparency from image** is there when the picture already has a
     transparent background, and is then used right away: go on to step 3.
   - **BiRefNet General Lite** (the default) is an AI model that finds the
     subject in photos and artwork. Use the **threshold** slider to tighten or
     loosen the edge.
   - **Flood Fill (no model)** is quick and works well on a solid-colour
     background. Use the **tolerance** slider to set how close a colour must
     be to the background to be removed.
   The parts marked for removal show dimmed until you click **Crop and
   Resize**.
   ![Background removed](media/02_background_removed.png)
   To fix the result, use the two tools below the button. Both erase, and
   both **add back while you hold Ctrl** (or Alt); the pointer shows − or +.
   - **Magic Wand** (W): point at a part of the picture and the whole shape
     lights up; click to erase it. Or drag a box around it. You can also skip
     the automatic removal and Ctrl+click the subject.
   - **Eraser** (E): paint over small mistakes. Hold Ctrl and scroll to
     change its size.

   **Fill small holes** *(advanced)* closes holes that the AI model left in the subject by
   mistake, such as a lost tooth. It only fills tiny ones (under 0.1 % of the
   subject) that the model was unsure of, so gaps such as those between an arm
   and the body stay open. Untick it to leave every hole open. For anything
   else, use the tools above.

   Scroll to zoom, and drag with the right mouse button to move. The app
   warns when the cut-out looks wrong or has separate parts; **Keep Largest
   Part Only** removes the loose ones.
3. Set the keychain **Height** (or **Width**). The other side follows the
   picture's proportions. Tick **auto** on a side to let it follow.
4. *(advanced)* Set the **Detail** (pixels per nozzle). The default is 15. A higher
   value keeps finer detail, but the image gets larger. The size is capped at
   6 megapixels, and the line above the button shows the resulting pixels per
   mm and size.
5. Click **Crop and Resize**. The subject is cropped and scaled to the
   keychain size and detail you chose, and the dimmed parts are gone. The app
   keeps the picture in its original size and always starts from that, so you
   can change the size or the cut-out and crop again without losing quality.
   ![Cropped and resized](media/03_crop_and_resize.png)

### 2. Colours

1. Set **Colours to detect** and click **Detect Colours**. Or click **Pick
   Colour on Image** and click the colours you want. The detection
   looks for as many colours as the printer has toolheads, unless you change it.

   Use a picture with flat, even colours, like a cartoon or a logo. Light and
   shadow count as colours of their own, so a photo or a 3D-style picture
   prints in patches.
2. Arrange the palette. Each row is numbered in palette order: use ▲ and ▼ to
   move a colour, and ✕ to remove it. **The first colours print side by
   side**, one per toolhead. The colours after them are **raised**: they print
   on top, after a pause in which you change the filament. So put small
   details, such as eyes or lettering, last. Each row says which toolhead the
   colour belongs in, and after which pause.
3. Click **Match Colours**. Every pixel is replaced with the palette
   colour that looks closest, and the picture is cleaned up. From here on it
   shows what will print.
   ![Colours matched](media/04_colours_matched.png)
4. *(advanced)* If needed, move the **Clean up** slider: spots smaller than this take the
   colour around them. It starts at a square one nozzle wide (0.16 mm² for a
   0.4 mm nozzle), about the smallest that can print. Move it left if a detail
   is lost, right if there are still specks; 0 turns it off.

A progress bar shows for everything that takes a moment. Longer tasks such as
Remove Background, Match and Generate can be stopped with **Cancel** next to it.

### 3. Generate and save

- **Colour layer thickness**: the coloured part, 1 mm by default.
- **Raised colour height** *(advanced)*: how far the colours that go in after a pause
  stand out, 0.6 mm (three layers) by default. It shows when there are any.
- **Top edge** and **Bottom edge** *(advanced)*: a **fillet** (round) or a **bevel**
  (45 degrees) along the outline, the tab and its hole, 0.5 mm by default. 0
  keeps the edge sharp. Raised colours get a smaller one of their own. A
  fillet at the bottom starts almost flat above the bed, so its first layers
  come out rougher than those of a bevel.
- **Include backing**: a single-colour base under the colour layer, 3 mm by
  default. Pick its colour from the **Backing colour** list, which holds the
  first colours of the palette (as many as there are toolheads). Fewer colour
  changes are needed on the printer.
- **Include key ring tab**: on by default. It adds a hole for the key ring,
  and a tab that joins it to the keychain in one piece with the backing. It
  shows once the colours are matched. Click **Place Hole**, then
  click or drag anywhere on the picture. The tab is as long as it has to be;
  inside the picture there is just the hole. **Direction** is the way the tab
  points: up, down, left, right, or straight out from the nearest edge. If the
  keychain is not in that direction from the hole, the tab points straight out.
  You can also set the **width**, the **hole diameter** and the **join fillet** *(advanced)*,
  which rounds the inner corners where the tab meets the keychain.
  ![Key ring tab](media/05_key_ring_tab.png)
- **3D**, above the preview: the finished keychain. Drag to turn it, scroll to zoom, and
  drag with the right mouse button to move it. The slider below looks inside,
  layer by layer; its marks are the pauses. The preview follows your changes,
  and shows the borders as smooth as in the file.
  ![3D preview](media/06_3d_preview.png)
- **Generate and Save 3MF**: choose where to save the file. Open it in
  Snapmaker Orca to slice and print. If parts are not connected to the
  keychain, the app asks whether to remove them first.

The tab has the colour of the backing unless you pick another one. Both can only use
colours that are not raised, so reorder the palette if you want a different
colour there.

### 4. Filament guide

Once the 3MF is saved, step 3 closes and this one opens. It shows a coloured box
for each toolhead, with its number: what to load at the **start**, and what is
loaded from each **layer** that the printer pauses before. A yellow frame marks
the filament to change. The guide belongs to the saved file: after a change, save
again.
![Filament guide](media/07_filament_guide.png)

### Printing with raised colours

The file starts with the first colours in the toolheads and holds a pause
(`M600`) for each filament change. When the printer stops, put in the
filaments that the [filament guide](#4-filament-guide) shows, and continue. The slicer lists the same in the
names of the parts. On a printer with four toolheads, one pause gives up to
eight colours; more colours need another pause and stand one step higher.

- With one toolhead, the file holds one filament, in the first colour. The
  slicer then shows the whole keychain in that colour. Use a template from a
  printer with one nozzle: for the U1, Orca adds filaments up to its four.
- The slicer shows raised colours in the colour that its toolhead starts with.
- The pause belongs to a layer. After changing the layer height in the slicer,
  check it with the slider in the slicer's preview. To use another layer
  height, save it in your template instead.
- Try it with a small keychain first.

## Your own printer template

The 3MF is built from a template project so your printer and filament
settings carry over. The app comes with `template/Snapmaker U1.3mf`.
The print bed, the toolheads and the nozzle come from it too. Every colour gets the
filament settings of the first filament in the template.
To use a template from your own printer:

1. In Snapmaker Orca, set up a project for your printer and filament, and
   save it as a `.3mf`.
2. Copy that file into the `template` folder: next to the exe, or in your
   clone if you run from source.
3. Restart the app. The file now appears in the **Template** dropdown.

Your templates stay on your machine, and updating the app does not change
them. In a clone, Git ignores them (only the default template is tracked).

## Repository layout

- `backend/`: source code
  - `engine.py`: the app without its window: the picture, undo and every
    action; `settings.py`: the settings and how they depend on each other
  - `server.py`: takes the window's commands and sends back pictures
  - `theme.py`: colours, font and sizes of the app and the setup page
  - `imageload.py`: opens and checks picture files
  - `imaging.py`: image helpers (cropping, resizing, colour detection)
  - `export3mf.py`: 3MF export, built from the `export_*.py` modules;
    `export_solid.py` makes the solids and their edges
  - `meshview.py`: the solids as the 3D preview draws them
  - `models.py`, `modelhelper.py`: the AI models, in processes of their own
  - `paths.py`, `log.py`: file locations and logging
- `template/`: Orca template projects (see above)
- `frontend/`: the exe, in C#, and the script that builds it (see below)
  - `Launcher.cs`, `Setup.xaml`: the setup page
  - `AppWindow.cs`, `App.xaml`: the app's window; `PictureView.cs` shows the
    picture and its mouse tools, `ModelView.cs` the 3D preview; `Backend.cs` talks to the Python side
- `tests/`: the tests; `limited.py` runs them without taking over the computer
- `media/`: screenshots used in this README

## Building the setup exe

```powershell
uv sync
uv run python frontend/build.py
```

This writes `bin/KeychainGenerator.exe`, which carries the app's source and
the default template. It uses the C# compiler that is part of Windows, so
there is nothing else to install.

After changing dependencies, update `frontend/licenses.toml` (the build stops
if a package has no license entry) and check the links with
`uv run python frontend/build.py --check-links`.

## Tests

```powershell
uv run python tests/limited.py --gpu uv run pytest
```

`tests/test_window.py` works the real window, outside the screen.

## Credits

This project was developed with the help of these large language models:

- **Claude** (Anthropic)
- **Qwen 3.8 Flash Next** (Qwen)
