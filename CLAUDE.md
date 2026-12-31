# Working in this repository

What the app must do, and why, is in `DEVLOG.md`: read it before working on a
feature. This file only says how to work here.

Git ignores `temp/`. The tests are tracked: commit them with the change that they
cover.

## Temporary files

- Test installs of the exe go in `temp/` too.
- Send tools that pick their own temp folder there as well. In PowerShell:
  `$env:TEMP = $env:TMP = "$PWD\temp"`. In Bash:
  `export TEMP="$(cygpath -w "$PWD/temp")" TMP="$(cygpath -w "$PWD/temp")"`.
  For pytest, add `--basetemp=temp/pytest -p no:cacheprovider`.
- Everything in `temp/` may be deleted without asking.

## Testing

- Never test with Snapmaker Orca: do not start it, neither its window nor its
  command line. The user does that testing. Say in the reply what they should
  check there.

## Memory limits

- Run everything heavy (tests, scripts that load the app or a model) through
  the limiter: `uv run --no-sync python tests/limited.py <command>`. It caps
  RAM at 20 GB, lowers the priority, runs one command at a time and keeps
  models off the graphics card unless `--gpu` is given.
- The graphics card may be used, while making changes and for the full tests:
  add `--gpu` after `limited.py`. BiRefNet takes about 5 GB. The limiter stops
  the command when it has taken 11 GB, to stay under the 12 GB limit.
- A test of background removal or the Magic Wand uses the real model, through the
  `real_models` fixture, on `media/sample_input.png`. Never replace a model with a
  stand-in, which does not show whether the model works, and never skip such a test; only a failure (no internet, a broken graphics
  card) may be made up. A test of something else starts from a made-up mask, so
  that it does not load a model for nothing.

## Commands

- `.venv` in the project root is permanent and is for Claude's testing: keep it,
  and run `uv sync` after changing dependencies. The user runs the app only
  from `bin`: never install anything into `bin/venv`.

- Run the app: `uv run python frontend/build.py --run`
- Tests: `uv run --no-sync python tests/limited.py --gpu uv run --no-sync pytest
  --basetemp=temp/pytest -p no:cacheprovider`
- Build the setup exe: `uv run python frontend/build.py`
  (writes `bin/KeychainGenerator.exe`)
- After changing dependencies: update `frontend/licenses.toml`, then run
  `uv run python frontend/build.py --check-links`

## Conventions

- The source files sit directly in `backend/`, which is the Python package itself:
  import them as `backend.engine`, or `from .theme import ...` inside it.
- State, undo and every action go into `backend/engine.py` (with `settings.py`);
  slow work becomes a `Job` there. `backend/server.py` passes commands and pictures
  between it and the window, over stdin and stdout, and holds the tool in use:
  nothing else may print to stdout.
- The window is `App.xaml` with `AppWindow.cs`, `PictureView.cs`, `ModelView.cs`,
  `NumberBox.cs` and `Backend.cs`, all in `frontend/`. Put no logic in it. Name a
  control like its setting; its `HelpText` becomes its tooltip. `Style.xaml` is
  shared with the setup page (`Setup.xaml`, `Launcher.cs`).
- In C#, do not use `$""`, `?.`, `nameof` or expression-bodied members: the
  compiler does not know them.
- Change a colour, the font or a size in `backend/theme.py`: the build puts them
  into `frontend/Style.xaml`.
- A new setting needs a name in `LABELS` in `settings.py`, so that undo can say
  what it changed.
- Edit the cut-out on `engine.cut`, never on a cropped `State`: that one keeps the
  `State` before the crop in `full`.
- Where to look: `raised_place` in `export_labels.py` decides where each colour
  goes, `export_xml.py` writes the pauses, `template_printer` in
  `export_package.py` reads the printer.
- `tests/test_window.py` works the real window outside the screen, through
  `tests/Drive.cs`; `tests/test_setup.py` works the real setup page through
  `tests/SetupDrive.cs`, with `tests/FakeUv.cs` in place of uv.
