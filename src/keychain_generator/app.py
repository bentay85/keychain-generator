"""Keychain Generator main window (composed from the app_* mixins)."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QPointF
from PySide6.QtGui import (
    QImage,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
)

from .imaging import (
    DEFAULT_THRESHOLD,
    State,
)
from .log import setup_logging
from .paths import APP_DIR
from .workers import FloodFillWorker, RembgWorker, TaskWorker

logger = logging.getLogger("keychain_generator.app")
from .app_constants import (
    DEFAULT_MODEL,
    MODELS,
)
from .app_export import ExportMixin
from .app_image import ImageMixin
from .app_layout import LayoutMixin
from .app_palette import PaletteMixin
from .app_preview import PreviewMixin
from .app_printer import PrinterMixin


class MainWindow(LayoutMixin, ImageMixin, PrinterMixin, PaletteMixin, ExportMixin, PreviewMixin, QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Keychain Generator")
        self.resize(1000, 700)

        self._history: list[State] = []  # image states, newest last
        self._pos: int = -1  # index of the currently shown state
        # the one running background worker (rembg, flood fill or a TaskWorker)
        self._worker: RembgWorker | FloodFillWorker | TaskWorker | None = None
        # Cached rembg session, kept only while the model selection is unchanged
        self._session = None
        self._session_model: str | None = None
        self._syncing_slider = False  # guard: programmatic slider updates
        self._syncing_tolerance = False  # guard: programmatic tolerance updates
        # The colour palette lives in the undo history (State.palette) and is
        # exposed through the `_palette` property. It may hold more colours
        # than the nozzle count (extra colours print on extra beds).
        self._shown_palette: tuple | None = None  # palette the UI rows show
        self._palette_remove_buttons: list = []
        # (button, row, delta) for the palette reorder arrows
        self._palette_move_buttons: list = []
        # Cell counts per palette colour from the last Match Colours run (the
        # same label pipeline the export uses): picks the default backing /
        # ring colour (the most used). Valid only for _counts_palette.
        self._label_counts: list[int] | None = None
        self._counts_palette: tuple = ()
        self._backing_touched = False  # user picked the backing colour
        # Detect count follows the toolheads until the user edits it
        self._detect_user_edited = False
        self._syncing_detect = False
        # Print preview: label image shown instead of the matched image
        self._preview_image: QImage | None = None
        self._preview_stats: dict | None = None
        # Key ring position as fractions of the image bbox (0..1): default is
        # the middle of the top edge. Not part of the undo history.
        self._ring_pos: tuple[float, float] = (0.5, 0.0)
        self._ring_dragging = False
        # Ring diameters follow the keychain width until the user types their
        # own values (OD = width / RING_OD_WIDTH_DIVISOR, ID = OD - 2*wall)
        self._ring_dims_auto = True
        # Preview pan/zoom: _zoom multiplies the fit-to-window scale, _pan is
        # an offset in preview-widget pixels. _img_rect is where the image
        # lands on the preview canvas (x, y, w, h) so clicks can be mapped
        # back to image pixels / ring fractions.
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._panning = False
        self._pan_last = QPointF(0.0, 0.0)
        self._img_rect: tuple[float, float, float, float] | None = None
        # Stage 3 (output settings) is complete after a successful export;
        # unlike stages 1-2 it is not tied to an image state (§2).
        self._stage3_done = False
        # Loaded image (names the suggested 3MF) and the folder last saved to
        self._image_path: str | None = None
        self._save_dir: Path = APP_DIR

        self._build_ui()
        self._update_ui()



def main() -> None:
    parser = argparse.ArgumentParser(
        prog="keychain-generator",
        description="Turn an image into a 3D-printable keychain.",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="enable detailed logging to the logs/ folder (off by default)",
    )
    args = parser.parse_args()

    log_path = setup_logging(args.log)

    def _excepthook(exc_type, exc_value, exc_tb):
        """Send uncaught exceptions (Qt slots, timers...) to the run log.

        Without this, an exception raised inside a GUI slot only prints to
        the console and the log ends up looking like a successful run.
        """
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical(
            "uncaught exception:\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )
        if log_path is None and sys.stderr is not None:
            # logging is off (NullHandler): still show the traceback
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook

    logger.info("=== Keychain Generator starting ===")
    logger.info("python %s", sys.version)
    import PySide6

    logger.info("PySide6 %s", PySide6.__version__)
    logger.info(
        "models: %s, default=%s, default threshold=%.2f",
        ", ".join(name for _, name in MODELS),
        DEFAULT_MODEL,
        DEFAULT_THRESHOLD,
    )
    if log_path:
        logger.info("logging enabled -> %s", log_path)
    else:
        logger.debug("logging disabled (pass --log to enable)")

    app = QApplication(sys.argv[:1])  # Qt should not see our argparse flags
    window = MainWindow()
    window.showMaximized()  # the app opens maximised by default
    logger.debug("main window shown maximised")
    exit_code = app.exec()
    logger.info("=== Keychain Generator exiting with code %d ===", exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
