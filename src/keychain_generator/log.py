"""Logging setup for Keychain Generator.

Logging is OFF by default. Enable it with the --log flag (run_gui.bat passes it).
When enabled, DEBUG-level logs are written to logs/run_<timestamp>.log so a
failed run can be debugged afterwards without re-running it.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

if getattr(sys, "frozen", False):
    # PyInstaller exe: logs go next to the executable
    LOG_DIR = Path(sys.executable).resolve().parent / "logs"
else:
    # <project root>/logs
    LOG_DIR = Path(__file__).resolve().parents[2] / "logs"


def setup_logging(enabled: bool) -> Path | None:
    """Configure root logging. Returns the log file path, or None if disabled."""
    if not enabled:
        # Log nothing (except crashes Python prints itself)
        logging.getLogger().addHandler(logging.NullHandler())
        logging.getLogger().setLevel(logging.CRITICAL)
        return None

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),  # mirror to console for live debugging
        ],
    )
    return log_path
