"""Where the app keeps its files (templates, models, logs, saved 3MF projects).

- Run from source (``frontend/build.py --run``): the project root, i.e.
  the folder holding pyproject.toml.
- Started by the setup exe (see frontend/): the folder that holds that .exe,
  passed in the KEYCHAIN_GENERATOR_HOME environment variable.

template/ (3MF template projects, the user's own included), models/ (the
AI models) and logs/ live in this folder; Generate and Save suggests saving
the 3MF here too.
"""

from __future__ import annotations

import os
from pathlib import Path


def _app_dir() -> Path:
    home = os.environ.get("KEYCHAIN_GENERATOR_HOME")
    if home:
        return Path(home).resolve()
    # source checkout: backend/paths.py -> project root
    return Path(__file__).resolve().parents[1]


APP_DIR = _app_dir()
LOG_DIR = APP_DIR / "logs"
MODEL_DIR = APP_DIR / "models"
TEMPLATE_DIR = APP_DIR / "template"


def template_files() -> list[Path]:
    """The template 3MF projects in template/, by name."""
    return sorted(TEMPLATE_DIR.glob("*.3mf"))
