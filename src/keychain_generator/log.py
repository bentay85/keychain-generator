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

# <project root>/logs, or logs/ beside the .exe when compiled (see paths.py)
from .paths import LOG_DIR


def setup_logging(enabled: bool) -> Path | None:
    """Configure root logging. Returns the log file path, or None if disabled."""
    if not enabled:
        # Log nothing (except crashes Python prints itself)
        logging.getLogger().addHandler(logging.NullHandler())
        logging.getLogger().setLevel(logging.CRITICAL)
        return None

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"

    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if sys.stderr is not None:  # a windowed (no-console) exe has no stderr
        handlers.append(logging.StreamHandler())  # mirror to console
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        handlers=handlers,
    )
    return log_path
