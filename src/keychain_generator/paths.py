"""Where the app keeps its files (templates, logs, saved 3MF projects).

- Run from source (``uv run keychain-generator``): the project root, i.e.
  the folder holding pyproject.toml.
- Compiled with Nuitka (standalone or onefile) or PyInstaller: the folder
  that holds the .exe. For a Nuitka onefile build this is the folder of the
  onefile .exe itself, not the temporary folder it unpacks into.

ref/ (template projects) and logs/ live in this folder; Generate and Save
suggests saving the 3MF here too.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _app_dir() -> Path:
    # Nuitka defines __compiled__ in every compiled module (it does NOT set
    # sys.frozen). containing_dir is the folder of the .exe the user
    # launched (for onefile: the onefile .exe, not the unpack dir).
    compiled = globals().get("__compiled__")
    if compiled is not None:
        containing = getattr(compiled, "containing_dir", None)
        if containing:
            return Path(containing).resolve()
        # older Nuitka: argv[0] is the launched .exe in standalone and onefile
        return Path(sys.argv[0]).resolve().parent
    if getattr(sys, "frozen", False):  # PyInstaller and similar
        return Path(sys.executable).resolve().parent
    # source checkout: src/keychain_generator/paths.py -> project root
    return Path(__file__).resolve().parents[2]


APP_DIR = _app_dir()
LOG_DIR = APP_DIR / "logs"
TEMPLATE_DIR = APP_DIR / "ref"
# Templates bundled into a compiled build (e.g. Nuitka
# --include-data-dir=ref=ref) land next to the package, which for a onefile
# build is inside the temporary unpack folder; used as a fallback so an exe
# still finds the default template without a ref/ folder beside it.
BUNDLED_TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "ref"


def template_files() -> list[Path]:
    """Template 3MF projects: ref/ beside the app first, then bundled ones
    whose name is not already taken."""
    found: dict[str, Path] = {}
    for folder in (TEMPLATE_DIR, BUNDLED_TEMPLATE_DIR):
        if folder.is_dir():
            for p in sorted(folder.glob("*.3mf")):
                found.setdefault(p.name, p)
    return [found[name] for name in sorted(found)]
