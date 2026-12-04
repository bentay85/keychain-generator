"""PySide6 frontend for the Keychain Generator pipeline.

Run with:  uv run keychain-generator          (logging off, default)
           uv run keychain-generator --log    (detailed logs to logs/)
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QEvent, QPointF, QRectF, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import export3mf
from .imaging import (
    DEFAULT_PX_PER_NOZZLE,
    DEFAULT_THRESHOLD,
    MAX_RESIZE_MEGAPIXELS,
    State,
    _describe,
    apply_threshold,
    crop_and_resize,
    detect_colors,
    flood_fill_mask,
    labels_to_qimage,
    match_colors_image,
    qimage_to_grayscale,
    qimage_to_pil,
    resize_target,
    subject_box,
)
from .log import LOG_DIR, setup_logging
from .paths import APP_DIR, template_files
from .workers import FloodFillWorker, RembgWorker, TaskWorker

logger = logging.getLogger("keychain_generator.app")

DEFAULT_TEMPLATE = "Snapmaker U1.3mf"

# Background-removal models for the dropdown: display name -> rembg model name
MODELS = [
    ("ISNet Anime", "isnet-anime"),
    ("ISNet General", "isnet-general-use"),
    ("BiRefNet General", "birefnet-general"),
]
DEFAULT_MODEL = "isnet-anime"
# Dropdown entry for the model-free corner flood fill (REQUIREMENTS §3);
# used both as the combo item data and as State.method for flood states
FLOOD_METHOD = "flood-fill"
FLOOD_LABEL = "Flood Fill (no model)"
DEFAULT_TOLERANCE = 15  # flood-fill tolerance slider (0-100 scale)
DEFAULT_NOZZLES = 4  # printer nozzles / toolheads (Snapmaker U1)
DEFAULT_DETECT_COLORS = DEFAULT_NOZZLES  # colours to autodetect = toolheads
DEFAULT_NOZZLE_MM = 0.40  # nozzle diameter
DEFAULT_HEIGHT_MM = 50.0  # keychain height (width auto from aspect)
DEFAULT_THICKNESS_MM = 1.0  # colour layer thickness (sits on the backing)
RING_OD_WIDTH_DIVISOR = 4.0  # default ring OD = keychain width / this
RING_WALL_MM = 2.0  # default ring band per side: ID = OD - 2 * wall
DEFAULT_BACKING_MM = 3.0
MAX_HISTORY = 10  # keep the last 10 actions for undo

# Workflow-stage group borders: grey while incomplete, green once the
# stage's final step is done (REQUIREMENTS §2)
STAGE_STYLE = (
    "QGroupBox { border: 1px solid #8a8a8a; border-radius: 6px;"
    " margin-top: 16px; font-weight: bold; }"
    " QGroupBox::title { subcontrol-origin: margin; left: 10px;"
    " padding: 0 3px; }"
)
STAGE_DONE_STYLE = (
    "QGroupBox { border: 2px solid #2e9e4f; border-radius: 6px;"
    " margin-top: 16px; font-weight: bold; }"
    " QGroupBox::title { subcontrol-origin: margin; left: 10px;"
    " padding: 0 3px; }"
)
STAGE_COLUMN_WIDTH = 300  # control columns are fixed-width and scrollable


class MainWindow(QMainWindow):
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
        # than the toolheads to use (extra colours print on extra beds).
        self._shown_palette: tuple | None = None  # palette the UI rows show
        self._palette_remove_buttons: list = []
        # Cell counts per palette colour from the last Match Colours run (the
        # same label pipeline the export uses): decides which colours are on
        # the main bed. Valid only for _counts_palette.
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

    # ---------- UI setup ----------

    def _build_ui(self) -> None:
        # Top taskbar with undo / redo
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.undo_action = QAction("Undo", self)
        self.redo_action = QAction("Redo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.redo_action.setShortcut("Ctrl+Y")
        self.undo_action.triggered.connect(self.undo)
        self.redo_action.triggered.connect(self.redo)
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)

        # Left column: buttons + settings, then preview fills the rest
        self.load_button = QPushButton("Load Image")
        self.remove_bg_button = QPushButton("Remove Background")
        self.load_button.clicked.connect(self.load_image)
        self.remove_bg_button.clicked.connect(self.remove_background)

        self.model_combo = QComboBox()
        for label, model_name in MODELS:
            self.model_combo.addItem(label, model_name)
        self.model_combo.addItem(FLOOD_LABEL, FLOOD_METHOD)
        self.model_combo.setCurrentIndex(
            next(
                i
                for i, (_, name) in enumerate(MODELS)
                if name == DEFAULT_MODEL
            )
        )
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 100)
        self.threshold_slider.setValue(int(round(DEFAULT_THRESHOLD * 100)))
        self.threshold_slider.setEnabled(False)
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        self.threshold_slider.sliderReleased.connect(self._on_threshold_released)

        self.threshold_label = QLabel()
        self._refresh_threshold_label()

        # Flood-fill tolerance: shown instead of the threshold slider when
        # the Flood Fill method is selected (§3, §4)
        self.tolerance_slider = QSlider(Qt.Orientation.Horizontal)
        self.tolerance_slider.setRange(0, 100)
        self.tolerance_slider.setValue(DEFAULT_TOLERANCE)
        self.tolerance_slider.setEnabled(False)
        self.tolerance_slider.valueChanged.connect(self._on_tolerance_changed)
        self.tolerance_slider.sliderReleased.connect(self._on_tolerance_released)

        self.tolerance_label = QLabel()
        self._refresh_tolerance_label()

        # ---------- printer ----------
        self.nozzle_count_spin = QSpinBox()
        self.nozzle_count_spin.setRange(1, 16)
        self.nozzle_count_spin.setValue(DEFAULT_NOZZLES)
        self.nozzle_count_spin.setKeyboardTracking(False)
        self.nozzle_count_spin.setToolTip("How many nozzles / toolheads the printer has")
        self.nozzle_dia_spin = QDoubleSpinBox()
        self.nozzle_dia_spin.setRange(0.1, 2.0)
        self.nozzle_dia_spin.setSingleStep(0.05)
        self.nozzle_dia_spin.setDecimals(2)
        self.nozzle_dia_spin.setValue(DEFAULT_NOZZLE_MM)
        self.nozzle_dia_spin.setKeyboardTracking(False)
        self.nozzle_dia_spin.setToolTip(
            "Sets the nozzle width used for the image detail (see Detail) and "
            "the print preview: details thinner than the nozzle can print are "
            "merged away"
        )

        # Detail: image pixels per nozzle width used by Crop and Resize
        self.detail_spin = QSpinBox()
        self.detail_spin.setRange(1, 100)
        self.detail_spin.setValue(DEFAULT_PX_PER_NOZZLE)
        self.detail_spin.setKeyboardTracking(False)
        self.detail_spin.setToolTip(
            "Image pixels per nozzle width used by Crop and Resize. Higher "
            "gives finer detail (larger image); the size is capped at "
            f"{MAX_RESIZE_MEGAPIXELS:g} megapixels"
        )
        self.detail_spin.valueChanged.connect(self._on_detail_inputs_changed)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color: #888;")

        self.crop_resize_button = QPushButton("Crop and Resize")
        self.crop_resize_button.setToolTip(
            "Crop to the subject and resize it so each pixel is 1/Detail of "
            "the nozzle width at the keychain size below"
        )
        self.crop_resize_button.clicked.connect(self.crop_and_resize_action)
        self.crop_resize_button.setEnabled(False)

        self.detect_count_spin = QSpinBox()
        self.detect_count_spin.setRange(1, 16)
        self.detect_count_spin.setValue(DEFAULT_DETECT_COLORS)
        self.detect_count_spin.setKeyboardTracking(False)
        self.detect_count_spin.setToolTip(
            "How many colours the Detect Colours button should find"
        )
        self.detect_count_spin.valueChanged.connect(self._on_detect_count_edited)

        self.toolheads_use_spin = QSpinBox()
        self.toolheads_use_spin.setRange(1, DEFAULT_NOZZLES)
        self.toolheads_use_spin.setValue(DEFAULT_NOZZLES)
        self.toolheads_use_spin.setKeyboardTracking(False)
        self.toolheads_use_spin.setToolTip(
            "Colours that print on one bed; palette colours beyond this "
            "print on extra beds"
        )
        self.nozzle_count_spin.valueChanged.connect(self._on_nozzle_count_changed)
        self.toolheads_use_spin.valueChanged.connect(self._on_toolheads_changed)

        self.detect_button = QPushButton("Detect Colours")
        self.detect_button.setToolTip(
            "K-means (Lab, k-means++ init) dominant-colour detection"
        )
        self.detect_button.clicked.connect(self.detect_colors_action)
        self.detect_button.setEnabled(False)

        self.pick_button = QPushButton("Pick Colour on Image")
        self.pick_button.setCheckable(True)
        self.pick_button.setToolTip(
            "Toggle on, click a colour in the image to add it to the palette (arms again for the next pick)"
        )
        self.pick_button.toggled.connect(self._on_pick_toggled)
        self.pick_button.setEnabled(False)

        self.match_button = QPushButton("Match Colours")
        self.match_button.setToolTip(
            "Replace every visible colour in the image with the closest colour from the palette"
        )
        self.match_button.clicked.connect(self.match_colours)
        self.match_button.setEnabled(False)

        self.palette_title = QLabel("Palette:")
        self.palette_list = QWidget()
        self.palette_layout = QVBoxLayout(self.palette_list)
        self.palette_layout.setContentsMargins(0, 0, 0, 0)

        # ---------- keychain size ----------
        # The unit (mm) is a separate label next to the box, so the boxes
        # contain only the number and the user can type it. keyboardTracking
        # is off: intermediate keystrokes are not clamped to the spin range
        # (typing "0.5" into a box with minimum 0.5 would otherwise bounce
        # on the first "0"); the value commits on Enter / focus-out instead.
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(1.0, 1000.0)
        self.height_spin.setDecimals(1)
        self.height_spin.setValue(DEFAULT_HEIGHT_MM)
        self.height_spin.setKeyboardTracking(False)
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(1.0, 1000.0)
        self.width_spin.setDecimals(1)
        self.width_spin.setValue(50.0)
        self.width_spin.setKeyboardTracking(False)
        self.width_spin.setEnabled(False)
        self.thickness_spin = QDoubleSpinBox()
        self.thickness_spin.setRange(0.5, 100.0)
        self.thickness_spin.setDecimals(1)
        self.thickness_spin.setValue(DEFAULT_THICKNESS_MM)
        self.thickness_spin.setKeyboardTracking(False)

        self.height_auto = QCheckBox("auto")
        self.width_auto = QCheckBox("auto")
        self.width_auto.setChecked(True)  # default: height 50 mm, width from aspect
        self.height_auto.toggled.connect(self._on_auto_toggled)
        self.width_auto.toggled.connect(self._on_auto_toggled)
        # width is auto: its own checkbox stays enabled so the user can switch;
        # height's auto checkbox is locked out while width is auto
        self.height_auto.setEnabled(False)
        self.width_spin.setEnabled(False)
        for spin in (self.height_spin, self.width_spin, self.thickness_spin):
            spin.valueChanged.connect(self._recompute_dimensions)

        # ---------- backing ----------
        # Solid-colour base with the shape of the keychain (the rembg mask);
        # geometry only, deliberately no preview in the app.
        self.backing_check = QCheckBox("Include backing")
        self.backing_check.setChecked(True)  # colour layer on a single-colour base
        self.backing_check.toggled.connect(self._on_backing_toggled)
        self.backing_thickness_spin = QDoubleSpinBox()
        self.backing_thickness_spin.setRange(0.5, 50.0)
        self.backing_thickness_spin.setDecimals(1)
        self.backing_thickness_spin.setValue(DEFAULT_BACKING_MM)
        self.backing_thickness_spin.setKeyboardTracking(False)
        self.backing_thickness_spin.setEnabled(False)
        self.backing_color_combo = QComboBox()
        self.backing_color_combo.setToolTip("Backing colour (from the palette)")
        self.backing_color_combo.setEnabled(False)
        self.backing_color_combo.activated.connect(self._on_backing_colour_picked)

        # ---------- key ring ----------
        self.ring_check = QCheckBox("Include key ring")
        self.ring_check.toggled.connect(self._on_ring_toggled)
        self.ring_od_spin = QDoubleSpinBox()
        self.ring_od_spin.setRange(5.0, 200.0)
        self.ring_od_spin.setDecimals(1)
        self.ring_od_spin.setKeyboardTracking(False)
        self.ring_od_spin.setEnabled(False)
        self.ring_id_spin = QDoubleSpinBox()
        self.ring_id_spin.setRange(1.0, 199.0)
        self.ring_id_spin.setDecimals(1)
        self.ring_id_spin.setKeyboardTracking(False)
        self.ring_id_spin.setEnabled(False)
        # user-edited diameters stop the width-driven auto defaults
        self.ring_od_spin.valueChanged.connect(self._on_ring_dim_edited)
        self.ring_id_spin.valueChanged.connect(self._on_ring_dim_edited)
        self._update_ring_defaults()  # sensible defaults for the default width
        self.ring_color_combo = QComboBox()
        self.ring_color_combo.setToolTip("Key ring colour (from the palette)")
        self.ring_color_combo.setEnabled(False)
        # the preview ring swatch follows the colour dropdown immediately
        self.ring_color_combo.currentIndexChanged.connect(
            self._on_ring_colour_changed
        )
        self.reposition_button = QPushButton("Reposition Key Ring")
        self.reposition_button.setCheckable(True)
        self.reposition_button.setToolTip(
            "Toggle on, then drag the ring in the preview to move it"
        )
        self.reposition_button.setEnabled(False)
        self.reposition_button.toggled.connect(self._on_reposition_toggled)

        self.template_combo = QComboBox()
        for p in template_files():
            self.template_combo.addItem(p.name, str(p))
        default_idx = next(
            (i for i in range(self.template_combo.count())
             if self.template_combo.itemText(i) == DEFAULT_TEMPLATE),
            -1,
        )
        if default_idx >= 0:
            self.template_combo.setCurrentIndex(default_idx)
        logger.info(
            "templates: %s (default=%s)",
            ", ".join(self.template_combo.itemText(i) for i in range(self.template_combo.count())) or "none found in ref/",
            DEFAULT_TEMPLATE,
        )

        self.generate_button = QPushButton("Generate and Save 3MF")
        self.generate_button.clicked.connect(self.generate_3mf)
        self.generate_button.setEnabled(False)
        # editing any export setting after a save makes that file stale
        for sig in (
            self.height_spin.valueChanged,
            self.width_spin.valueChanged,
            self.thickness_spin.valueChanged,
            self.backing_thickness_spin.valueChanged,
            self.ring_od_spin.valueChanged,
            self.ring_id_spin.valueChanged,
            self.backing_check.toggled,
            self.ring_check.toggled,
            self.height_auto.toggled,
            self.width_auto.toggled,
            self.backing_color_combo.currentIndexChanged,
            self.ring_color_combo.currentIndexChanged,
            self.template_combo.currentIndexChanged,
            self.nozzle_dia_spin.valueChanged,
        ):
            sig.connect(self._invalidate_stage3)
        # the detail text and the print preview follow nozzle and size edits
        for sig in (
            self.nozzle_dia_spin.valueChanged,
            self.height_spin.valueChanged,
            self.width_spin.valueChanged,
        ):
            sig.connect(self._on_detail_inputs_changed)

        # Print preview: shows what the printer will actually print
        self.preview_button = QPushButton("Show print preview")
        self.preview_button.setCheckable(True)
        self.preview_button.setToolTip(
            "Show the colours as they will print: details too thin for the "
            "nozzle are merged into their neighbours"
        )
        self.preview_button.toggled.connect(self._on_preview_toggled)
        self.preview_button.setEnabled(False)

        def mm_row(spin: QDoubleSpinBox, chk: QCheckBox | None = None) -> QWidget:
            """Spin box + a fixed, non-editable 'mm' unit label (+ auto box)."""
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(spin)
            row_layout.addWidget(QLabel("mm"))
            if chk is not None:
                row_layout.addWidget(chk)
            row_layout.addStretch()
            return row

        # ---------- workflow stage groups ----------
        # Printer settings sit above the stages (no completion state). Stage
        # 1 ends at Crop and Resize, stage 2 at Match Colours, stage 3 at a
        # successful Generate and Save; the group border turns green when
        # the stage is complete (_update_stages). Stage 2 / 3 stay locked
        # until the stage before them is complete (_update_ui).
        self.printer_box, printer = self._stage_group("Printer")
        printer.addWidget(QLabel("Number of nozzles:"))
        printer.addWidget(self.nozzle_count_spin)
        printer.addWidget(QLabel("Nozzle diameter:"))
        printer.addWidget(mm_row(self.nozzle_dia_spin))

        self.stage1_box, stage1 = self._stage_group("Stage 1: Prepare image")
        stage1.addWidget(self.load_button)
        stage1.addWidget(QLabel("Method:"))
        stage1.addWidget(self.model_combo)
        stage1.addWidget(self.remove_bg_button)
        stage1.addWidget(self.threshold_label)
        stage1.addWidget(self.threshold_slider)
        stage1.addWidget(self.tolerance_label)
        stage1.addWidget(self.tolerance_slider)
        # Only the slider matching the selected method is shown (models use
        # the confidence threshold, Flood Fill uses the tolerance)
        self.tolerance_label.setVisible(False)
        self.tolerance_slider.setVisible(False)
        stage1.addWidget(QLabel("Keychain height:"))
        stage1.addWidget(mm_row(self.height_spin, self.height_auto))
        stage1.addWidget(QLabel("Keychain width:"))
        stage1.addWidget(mm_row(self.width_spin, self.width_auto))
        stage1.addWidget(QLabel("Detail (pixels per nozzle width):"))
        stage1.addWidget(self.detail_spin)
        stage1.addWidget(self.crop_resize_button)
        stage1.addWidget(self.detail_label)

        self.stage2_box, stage2 = self._stage_group("Stage 2: Colours")
        self.stage2_hint = self._lock_hint(
            "Finish Stage 1 (Crop and Resize) to unlock"
        )
        stage2.addWidget(self.stage2_hint)
        stage2.addWidget(QLabel("Toolheads to use:"))
        stage2.addWidget(self.toolheads_use_spin)
        stage2.addWidget(QLabel("Number of colours to autodetect:"))
        stage2.addWidget(self.detect_count_spin)
        stage2.addWidget(self.detect_button)
        stage2.addWidget(self.pick_button)
        stage2.addWidget(self.palette_title)
        stage2.addWidget(self.palette_list)
        stage2.addWidget(self.match_button)

        self.stage3_box, stage3 = self._stage_group("Stage 3: Generate and save")
        self.stage3_hint = self._lock_hint(
            "Finish Stage 2 (Match Colours) to unlock"
        )
        stage3.addWidget(self.stage3_hint)
        stage3.addWidget(QLabel("Colour layer thickness:"))
        stage3.addWidget(mm_row(self.thickness_spin))
        stage3.addWidget(self.backing_check)
        # Backing options are hidden until "Include backing" is ticked
        # (checkbox and key ring options stay visible).
        self.backing_thickness_label = QLabel("Backing thickness:")
        self.backing_colour_label = QLabel("Backing colour:")
        self._backing_option_widgets = (
            self.backing_thickness_label,
            mm_row(self.backing_thickness_spin),
            self.backing_colour_label,
            self.backing_color_combo,
        )
        for w in self._backing_option_widgets:
            stage3.addWidget(w)
            w.setVisible(self.backing_check.isChecked())
        stage3.addWidget(self.ring_check)
        # Ring options are hidden until "Include key ring" is ticked.
        self.ring_od_label = QLabel("Ring external diameter:")
        self.ring_id_label = QLabel("Ring internal diameter:")
        self.ring_colour_label = QLabel("Ring colour:")
        self._ring_option_widgets = (
            self.ring_od_label,
            mm_row(self.ring_od_spin),
            self.ring_id_label,
            mm_row(self.ring_id_spin),
            self.ring_colour_label,
            self.ring_color_combo,
            self.reposition_button,
        )
        for w in self._ring_option_widgets:
            stage3.addWidget(w)
            w.setVisible(self.ring_check.isChecked())
        stage3.addWidget(self.preview_button)
        stage3.addWidget(QLabel("Template project:"))
        stage3.addWidget(self.template_combo)
        stage3.addWidget(self.generate_button)

        # Left column: stages 1-2; right column (right of the preview):
        # stage 3. Both columns sit in scroll areas so every control stays
        # reachable when the window is shorter than the panels need.
        left_column = QWidget()
        left_layout = QVBoxLayout(left_column)
        left_layout.addWidget(self.printer_box)
        left_layout.addWidget(self.stage1_box)
        left_layout.addWidget(self.stage2_box)
        left_layout.addStretch()

        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.addWidget(self.stage3_box)
        right_layout.addStretch()

        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320, 240)
        self.preview.setStyleSheet("background-color: #2b2b2b; color: #aaa;")
        self.preview.setText("No image loaded")
        self.preview.installEventFilter(self)

        # The preview is the 2D image only: there is no 3D visualisation,
        # the user previews the exported 3MF in the slicer.
        middle = QVBoxLayout()
        middle.addWidget(self.preview, stretch=1)
        middle_panel = QWidget()
        middle_panel.setLayout(middle)

        layout = QHBoxLayout()
        layout.addWidget(self._scroll_column(left_column))
        layout.addWidget(middle_panel, stretch=1)
        layout.addWidget(self._scroll_column(right_column))
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # Progress bar in the bottom-left of the status bar, next to the
        # status text: shown while a processing step runs.
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(140, 16)
        self.progress.setVisible(False)
        self.statusBar().addWidget(self.progress)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel_task)
        self.statusBar().addWidget(self.cancel_button)

        self.statusBar().showMessage("Ready")

    # ---------- stage helpers ----------

    def _stage_group(self, title: str) -> tuple[QGroupBox, QVBoxLayout]:
        """A titled, bordered workflow-stage group (border recoloured by
        _update_stages when the stage completes)."""
        box = QGroupBox(title)
        box.setStyleSheet(STAGE_STYLE)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 14, 10, 10)
        return box, layout

    def _lock_hint(self, text: str) -> QLabel:
        """Short plain-language note shown at the top of a locked stage."""
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: #d98a00; font-weight: normal;")
        return label

    def _scroll_column(self, widget: QWidget) -> QScrollArea:
        """Fixed-width scrollable column: a vertical scrollbar appears when
        the window is shorter than the stage panels."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(widget)
        area.setFixedWidth(STAGE_COLUMN_WIDTH)
        return area

    def _update_stages(self) -> None:
        """Green border on every stage whose final step is done: stage 1
        Crop and Resize, stage 2 Match Colours (both follow undo/redo via
        the state flags), stage 3 a successful Generate and Save."""
        state = self._history[self._pos] if self._pos >= 0 else None
        complete = (
            state is not None and state.cropped,
            state is not None and state.matched,
            self._stage3_done,
        )
        for box, done in zip(
            (self.stage1_box, self.stage2_box, self.stage3_box), complete
        ):
            box.setStyleSheet(STAGE_DONE_STYLE if done else STAGE_STYLE)

    def _invalidate_stage3(self, *_args) -> None:
        """Any change after an export makes the saved file stale: drop the
        stage-3 green border until the next successful Generate and Save."""
        if not getattr(self, "_stage3_done", False):
            return
        self._stage3_done = False
        if hasattr(self, "stage3_box"):
            self._update_stages()

    # ---------- Actions ----------

    @Slot()
    def load_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Image",
            "",
            "Images (*.jpg *.jpeg *.png)",
        )
        if not path:
            logger.debug("load: dialog cancelled")
            return
        self._load_path(path)

    def _load_path(self, path: str) -> None:
        """Load an image file: fresh history (empty palette) and defaults."""
        if self._worker is not None:
            return
        img = QImage(path)
        if img.isNull():
            logger.error("load: QImage could not decode %s", path)
            self.statusBar().showMessage(f"Could not load: {path}")
            return
        logger.info("load: %s (%s)", path, _describe(img))
        # Loading a new image restarts the history (and with it the palette)
        # and resets every setting to its default
        self._history = [State(image=img)]
        self._pos = 0
        self._image_path = path
        self._label_counts = None
        self._counts_palette = ()
        self._reset_settings_to_defaults()
        self._update_ui()
        self.statusBar().showMessage(f"Loaded {path}")

    def _reset_settings_to_defaults(self) -> None:
        """Reset all user settings to defaults (called when a new image loads).

        Printer settings, model, threshold, detection/toolheads, keychain
        size, backing, key ring and template all go back to their initial
        values;
        so do the preview pan/zoom and the ring position.
        """
        # rembg model + mask threshold
        self.model_combo.blockSignals(True)
        self.model_combo.setCurrentIndex(
            next(i for i, (_, name) in enumerate(MODELS) if name == DEFAULT_MODEL)
        )
        self.model_combo.blockSignals(False)
        self._update_method_options()
        self._session = None  # cached session belongs to the old selection
        self._session_model = None
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(int(round(DEFAULT_THRESHOLD * 100)))
        self.threshold_slider.blockSignals(False)
        self._refresh_threshold_label()
        self.tolerance_slider.blockSignals(True)
        self.tolerance_slider.setValue(DEFAULT_TOLERANCE)
        self.tolerance_slider.blockSignals(False)
        self._refresh_tolerance_label()

        # printer, toolheads to use, colour detection (follows the toolheads
        # again until the user edits it)
        self.nozzle_count_spin.setValue(DEFAULT_NOZZLES)
        self.nozzle_dia_spin.setValue(DEFAULT_NOZZLE_MM)
        self.detail_spin.setValue(DEFAULT_PX_PER_NOZZLE)
        self.toolheads_use_spin.setMaximum(DEFAULT_NOZZLES)
        self.toolheads_use_spin.setValue(DEFAULT_NOZZLES)
        self._detect_user_edited = False
        self._sync_detect_to_toolheads()
        self._backing_touched = False
        if self.preview_button.isChecked():
            self.preview_button.setChecked(False)

        # keychain size: height 50 mm, width auto from aspect, thickness 5 mm
        self.width_auto.blockSignals(True)
        self.height_auto.blockSignals(True)
        self.width_auto.setChecked(True)
        self.height_auto.setChecked(False)
        self.width_auto.blockSignals(False)
        self.height_auto.blockSignals(False)
        self.height_auto.setEnabled(True)
        self.width_auto.setEnabled(True)
        self.height_spin.blockSignals(True)
        self.height_spin.setValue(DEFAULT_HEIGHT_MM)
        self.height_spin.blockSignals(False)
        self.thickness_spin.blockSignals(True)
        self.thickness_spin.setValue(DEFAULT_THICKNESS_MM)
        self.thickness_spin.blockSignals(False)
        self._recompute_dimensions()  # grey out the width box, recompute it

        # backing on (colour layer on a base), default thickness
        self.backing_check.setChecked(True)  # _on_backing_toggled enables boxes
        self.backing_thickness_spin.blockSignals(True)
        self.backing_thickness_spin.setValue(DEFAULT_BACKING_MM)
        self.backing_thickness_spin.blockSignals(False)

        # key ring off, diameters follow the width again, position middle top
        self.ring_check.setChecked(False)
        self._ring_dims_auto = True
        self._ring_pos = (0.5, 0.0)
        self._update_ring_defaults()

        # template back to the default project
        idx = next(
            (i for i in range(self.template_combo.count())
             if self.template_combo.itemText(i) == DEFAULT_TEMPLATE),
            -1,
        )
        if idx >= 0:
            self.template_combo.setCurrentIndex(idx)

        # preview pan/zoom
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        # stage completion: only the freshly loaded image (no crop, no
        # match, no export) — stages go back to incomplete
        self._stage3_done = False
        logger.debug("settings reset to defaults for the new image")

    @Slot()
    def remove_background(self) -> None:
        if self._worker is not None or self._pos < 0:
            logger.debug("remove_bg: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        method = self.model_combo.currentData()
        source = self._history[self._pos].image
        if method == FLOOD_METHOD:
            # Model-free: corner-seeded flood fill at the tolerance slider
            tolerance = self.tolerance_slider.value()
            logger.info(
                "remove_bg: starting flood fill on %s (tolerance %d)",
                _describe(source),
                tolerance,
            )
            self._worker = FloodFillWorker(source, tolerance, self)
            message = (
                f"Removing background (Flood Fill, tolerance {tolerance})..."
            )
        else:
            # Reuse the cached session when the model did not change (models are
            # big; reloading them is slow on this machine).
            reuse = self._session if self._session_model == method else None
            logger.info(
                "remove_bg: starting on %s model=%s (reuse_session=%s)",
                _describe(source),
                method,
                reuse is not None,
            )
            self._worker = RembgWorker(source, method, reuse, self)
            message = (
                f"Removing background ({self.model_combo.currentText()})... "
                "first run downloads the model"
            )
        self._worker.finished_ok.connect(self._on_rembg_done)
        self._worker.failed.connect(self._on_rembg_failed)
        # free the QThread (and the image / session it holds) once it ends;
        # otherwise every run stays parented to the window, and a dropped
        # model session is never actually released
        self._worker.finished.connect(self._worker.deleteLater)
        self._update_ui()  # disables inputs while the worker is busy
        self.progress.setRange(0, 0)  # inference gives no partial progress
        self.progress.setVisible(True)
        self.statusBar().showMessage(message)
        self._worker.start()

    @Slot(QImage)
    def _on_rembg_done(self, mask: QImage) -> None:
        assert self._worker is not None
        self.progress.setVisible(False)
        logger.info("remove_bg: success, raw mask %s", _describe(mask))
        flood = isinstance(self._worker, FloodFillWorker)
        if not flood:
            # Keep the session cached for the next run with the same model
            self._session = self._worker.session
            self._session_model = self._worker.model_name

        prev = self._history[self._pos]
        source = prev.image
        if flood:
            # Binary mask; the tolerance (not a threshold) is the live control,
            # composite with a fixed 0.5 cut on the 0/255 mask.
            threshold = None
            tolerance = self._worker.tolerance
            image = apply_threshold(source, mask, DEFAULT_THRESHOLD)
            conf = qimage_to_grayscale(mask)
            kept_pct = 100.0 * float(np.mean(conf > 0))
        else:
            threshold = self._slider_threshold()
            tolerance = None
            image = apply_threshold(source, mask, threshold)
            conf = qimage_to_grayscale(mask)
            kept_pct = 100.0 * float(np.mean(conf >= threshold * 255.0))
            logger.info(
                "remove_bg: applied mask threshold %.2f, kept %.1f%% of pixels",
                threshold,
                kept_pct,
            )
        self._push_state(
            replace(
                prev,
                image=image,
                source=source,
                mask=mask,
                threshold=threshold,
                method=FLOOD_METHOD if flood else self._worker.model_name,
                tolerance=tolerance,
            )
        )
        self._worker = None
        self._update_ui()
        if flood:
            self.statusBar().showMessage(
                f"Background removed (tolerance {tolerance}, kept {kept_pct:.0f}% "
                "of pixels) - drag the tolerance slider to adjust"
            )
        else:
            self.statusBar().showMessage(
                f"Background removed ({threshold:.2f}, kept {kept_pct:.0f}% of pixels) "
                "- drag the threshold slider to adjust"
            )

    @Slot(str)
    def _on_rembg_failed(self, message: str) -> None:
        # The exception was already logged by the worker; keep the traceback
        # in the log stream too for ordering context.
        logger.error("remove_bg: failed:\n%s", message)
        self.progress.setVisible(False)
        self._worker = None
        self._update_ui()
        self.statusBar().showMessage(
            f"Background removal failed (see log: {LOG_DIR})"
        )

    @Slot()
    def _on_model_changed(self) -> None:
        method = self.model_combo.currentData()
        logger.info("method: selection changed to %s", method)
        if self._session_model != method:
            # Drop the cached session so its memory is freed before the next
            # run loads the newly selected model (also frees it when the
            # model-free Flood Fill is selected).
            self._session = None
            self._session_model = None
        self._update_method_options()

    def _update_method_options(self) -> None:
        """Show the slider pair belonging to the selected method: models
        use the confidence threshold, Flood Fill the tolerance (§3)."""
        flood = self.model_combo.currentData() == FLOOD_METHOD
        self.threshold_label.setVisible(not flood)
        self.threshold_slider.setVisible(not flood)
        self.tolerance_label.setVisible(flood)
        self.tolerance_slider.setVisible(flood)

    # ---------- Mask confidence threshold ----------

    def _slider_threshold(self) -> float:
        return self.threshold_slider.value() / 100.0

    def _refresh_threshold_label(self) -> None:
        self.threshold_label.setText(
            f"Confidence Threshold: {self._slider_threshold():.2f}"
        )

    @Slot(int)
    def _on_threshold_changed(self, _value: int) -> None:
        self._refresh_threshold_label()
        if self._syncing_slider or self._pos < 0:
            return
        state = self._history[self._pos]
        if state.mask is None or state.threshold is None:
            return
        # Live preview: recomposite from the raw mask, no new history state yet
        self._show_image(
            apply_threshold(state.source, state.mask, self._slider_threshold())
        )

    @Slot()
    def _on_threshold_released(self) -> None:
        if self._pos < 0:
            return
        state = self._history[self._pos]
        if state.mask is None or state.threshold is None:
            return
        threshold = self._slider_threshold()
        if threshold == state.threshold:
            logger.debug("threshold: unchanged at %.2f, no state pushed", threshold)
            return
        logger.info("threshold: committed change %s -> %s", state.threshold, threshold)
        image = apply_threshold(state.source, state.mask, threshold)
        # Keep source + raw mask so the new state stays threshold-editable
        self._push_state(replace(state, image=image, threshold=threshold, tolerance=None))
        self._update_ui()
        self.statusBar().showMessage(f"Mask threshold set to {threshold:.2f}")

    # ---------- Flood-fill tolerance ----------

    def _refresh_tolerance_label(self) -> None:
        self.tolerance_label.setText(
            f"Flood Fill Tolerance: {self.tolerance_slider.value()}"
        )

    @Slot(int)
    def _on_tolerance_changed(self, _value: int) -> None:
        self._refresh_tolerance_label()
        if self._syncing_tolerance or self._pos < 0:
            return
        state = self._history[self._pos]
        if state.method != FLOOD_METHOD or state.source is None:
            return
        # Live preview: re-run the fill on the cached source at the new
        # tolerance (fast, no model), no new history state yet
        mask = flood_fill_mask(state.source, self.tolerance_slider.value())
        self._show_image(apply_threshold(state.source, mask, DEFAULT_THRESHOLD))

    @Slot()
    def _on_tolerance_released(self) -> None:
        if self._pos < 0:
            return
        state = self._history[self._pos]
        if state.method != FLOOD_METHOD or state.source is None:
            return
        tolerance = self.tolerance_slider.value()
        if tolerance == state.tolerance:
            logger.debug("tolerance: unchanged at %d, no state pushed", tolerance)
            return
        logger.info("tolerance: committed change %s -> %d", state.tolerance, tolerance)
        mask = flood_fill_mask(state.source, tolerance)
        image = apply_threshold(state.source, mask, DEFAULT_THRESHOLD)
        # Keep source + mask so the new state stays tolerance-editable
        self._push_state(
            replace(state, image=image, mask=mask, method=FLOOD_METHOD, threshold=None, tolerance=tolerance)
        )
        self._update_ui()
        self.statusBar().showMessage(f"Flood fill tolerance set to {tolerance}")

    # ---------- Printer settings / physical detail ----------

    @Slot(int)
    def _on_nozzle_count_changed(self, count: int) -> None:
        """The toolheads to use follow the nozzle count: the maximum tracks
        it, the value is clamped, and it follows when it was at the max."""
        spin = self.toolheads_use_spin
        was_max = spin.value() == spin.maximum()
        spin.setMaximum(count)  # clamps the value when it is now too high
        if was_max:
            spin.setValue(count)
        logger.debug("printer: %d nozzle(s), toolheads to use %d", count, spin.value())

    @Slot(int)
    def _on_toolheads_changed(self, _value: int) -> None:
        self._sync_detect_to_toolheads()
        self._refresh_palette_title()
        self._refresh_accessory_combos()
        self._invalidate_stage3()

    def _sync_detect_to_toolheads(self) -> None:
        """Keep the autodetect count equal to the toolheads to use until the
        user edits it."""
        if self._detect_user_edited:
            return
        self._syncing_detect = True
        self.detect_count_spin.setValue(self.toolheads_use_spin.value())
        self._syncing_detect = False

    @Slot(int)
    def _on_detect_count_edited(self, _value: int) -> None:
        if not self._syncing_detect:
            self._detect_user_edited = True

    def _detail_text(self) -> str:
        """Plain-words resolution info shown under Crop and Resize."""
        nozzle = self.nozzle_dia_spin.value()
        if self._pos >= 0:
            image = self._history[self._pos].image
            iw, ih = image.width(), image.height()
        else:
            iw, ih = 1, 1
        (w, h), ppm, capped = resize_target(
            iw, ih, self.width_spin.value(), self.height_spin.value(), nozzle,
            self.detail_spin.value(),
        )
        text = f"Detail: {ppm:.3g} pixels per mm ({w} \u00d7 {h} px)"
        if capped:
            text += f" - limited to {MAX_RESIZE_MEGAPIXELS:g} megapixels"
        return text

    def _refresh_detail_label(self) -> None:
        self.detail_label.setText(self._detail_text())

    @Slot()
    def _on_detail_inputs_changed(self, *_args) -> None:
        self._refresh_detail_label()
        # the preview was computed for the old nozzle / size: drop it
        self._invalidate_preview()

    # ---------- Crop to subject + resize to the nozzle-based resolution ----------

    @Slot()
    def crop_and_resize_action(self) -> None:
        if self._worker is not None or self._pos < 0:
            logger.debug("crop_resize: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        state = self._history[self._pos]
        try:
            box = subject_box(state)
        except ValueError as exc:
            logger.error("crop_resize: %s", exc)
            self.statusBar().showMessage(
                "Crop failed: nothing to crop to "
                "(mask empty at the current threshold / image fully transparent)"
            )
            return
        # The auto side comes from the crop box aspect FIRST, then the pixel
        # size from the final keychain size and the nozzle.
        self._update_dimension_values(aspect=(box[2], box[3]))
        nozzle = self.nozzle_dia_spin.value()
        detail = self.detail_spin.value()
        target, ppm, capped = resize_target(
            box[2], box[3], self.width_spin.value(), self.height_spin.value(),
            nozzle, detail,
        )
        if capped:
            logger.info(
                "crop_resize: target capped at %.1f MP (%.2f pixels per mm)",
                MAX_RESIZE_MEGAPIXELS,
                ppm,
            )
        logger.info(
            "crop_resize: %s + resize to %dx%d px (%.2f px/mm, detail %d px/nozzle, "
            "nozzle %.2f mm, keychain %.1fx%.1f mm) on %s",
            "crop to mask" if state.mask is not None else "crop to alpha",
            target[0],
            target[1],
            ppm,
            detail,
            nozzle,
            self.width_spin.value(),
            self.height_spin.value(),
            _describe(state.image),
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            new_state, box, new_size = crop_and_resize(state, target, box)
        except ValueError as exc:
            logger.error("crop_resize: %s", exc)
            self.statusBar().showMessage(f"Crop failed: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        logger.info(
            "crop_resize: crop box x=%d y=%d w=%d h=%d -> resized to %dx%d (%.2f MP)",
            box[0],
            box[1],
            box[2],
            box[3],
            new_size[0],
            new_size[1],
            new_size[0] * new_size[1] / 1e6,
        )
        self._push_state(new_state)
        self._update_ui()
        self.statusBar().showMessage(
            f"Cropped to {'mask' if state.mask is not None else 'image'} and resized "
            f"to {new_size[0]}x{new_size[1]} px ({ppm:.3g} pixels per mm)"
        )

    # ---------- Background tasks (detect / match / generate / preview) ----------

    def _start_task(
        self,
        name: str,
        fn,
        message: str,
        on_done,
        on_failed=None,
        determinate: bool = True,
        cancellable: bool = True,
    ) -> None:
        """Run ``fn(report)`` on a TaskWorker; the UI stays locked (_update_ui)
        until it finishes, fails or is cancelled."""
        worker = TaskWorker(fn, name, self)
        self._worker = worker
        self._task_cancel_state = "running"
        worker.progress.connect(self.progress.setValue)

        def _done(result) -> None:
            self._finish_task()
            on_done(result)

        def _failed(_tb: str) -> None:
            self._finish_task()
            exc = worker.error
            if on_failed is not None:
                on_failed(exc)
            else:
                self.statusBar().showMessage(self._failure_text(name, exc))

        worker.finished_ok.connect(_done)
        worker.failed.connect(_failed)
        worker.cancelled.connect(self._on_task_cancelled)
        worker.finished.connect(worker.deleteLater)
        if determinate:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        else:
            self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.cancel_button.setVisible(cancellable)
        self.cancel_button.setEnabled(cancellable)
        self.statusBar().showMessage(message)
        self._update_ui()
        worker.start()

    def _failure_text(self, name: str, exc: BaseException | None) -> str:
        if isinstance(exc, (ValueError, RuntimeError)):
            return f"{name} failed: {exc}"
        return f"{name} failed: {exc!r} (see log: {LOG_DIR})"

    def _finish_task(self) -> None:
        """Common end of every background task: never leave the UI locked."""
        self._worker = None
        self.progress.setVisible(False)
        self.cancel_button.setVisible(False)
        self._update_ui()

    @Slot()
    def _cancel_task(self) -> None:
        if isinstance(self._worker, TaskWorker):
            self._worker.cancel()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage("Cancelling...")

    @Slot()
    def _on_task_cancelled(self) -> None:
        was_preview = self.preview_button.isChecked()
        self._finish_task()
        if was_preview:
            self.preview_button.setChecked(False)  # nothing to show
        self.statusBar().showMessage("Cancelled")

    # ---------- Color palette (toolhead colors) ----------

    @property
    def _palette(self) -> list[tuple[int, int, int]]:
        """The palette of the current history state."""
        if self._pos < 0:
            return []
        return list(self._history[self._pos].palette)

    @Slot()
    def detect_colors_action(self) -> None:
        if self._worker is not None or not self._stage2_unlocked():
            logger.debug("detect_colors: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        k = self.detect_count_spin.value()
        image = self._history[self._pos].image.copy()  # independent copy
        logger.info("detect_colors: k=%d colours on %s", k, _describe(image))

        def done(colors) -> None:
            logger.info(
                "detect_colors: palette = %s",
                ", ".join(f"#{r:02X}{g:02X}{b:02X}" for r, g, b in colors),
            )
            self._push_palette(colors)
            self.statusBar().showMessage(
                f"Detected {len(colors)} colours - add or remove to adjust"
            )

        def failed(exc) -> None:
            if isinstance(exc, ValueError):
                self.statusBar().showMessage(
                    "Colour detection failed: image has no opaque pixels"
                )
            else:
                self.statusBar().showMessage(self._failure_text("Colour detection", exc))

        self._start_task(
            "detect_colors",
            lambda report: detect_colors(image, k),
            "Detecting colours... please wait",
            done,
            failed,
            determinate=False,
            cancellable=False,
        )

    @Slot(bool)
    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            self.preview.setCursor(Qt.CursorShape.CrossCursor)
            self.statusBar().showMessage("Click a colour in the image to add it to the palette")
        else:
            self.preview.unsetCursor()

    def _push_palette(self, colors) -> None:
        """Palette edit = a new undo state with the same image and the new
        palette. The matched image no longer reflects the palette, so Stage 3
        locks again until Match Colours runs."""
        prev = self._history[self._pos]
        self._push_state(replace(prev, palette=tuple(colors), matched=False))
        self._update_ui()

    def _add_palette_color(self, rgb: tuple[int, int, int]) -> None:
        if rgb in self._palette:
            logger.debug("palette: %s already in palette", rgb)
            self.statusBar().showMessage("That colour is already in the palette")
            return
        colors = self._palette + [rgb]
        logger.info(
            "palette: added #%02X%02X%02X (%d color(s), %d toolhead(s))",
            rgb[0],
            rgb[1],
            rgb[2],
            len(colors),
            self.toolheads_use_spin.value(),
        )
        self._push_palette(colors)

    def _remove_palette_color(self, index: int) -> None:
        colors = self._palette
        if not (0 <= index < len(colors)) or self._worker is not None:
            return
        rgb = colors.pop(index)
        logger.info(
            "palette: removed #%02X%02X%02X (%d color(s) left)",
            rgb[0],
            rgb[1],
            rgb[2],
            len(colors),
        )
        self._push_palette(colors)

    # -- backing / ring colour dropdowns (main-bed colours only) --

    def _counts_valid(self) -> bool:
        return self._label_counts is not None and self._counts_palette == tuple(
            self._palette
        )

    def _accessory_allowed(self) -> list[int]:
        """Palette indices the backing / ring may use: only colours on the
        main bed when the palette is larger than the toolheads to use (an
        extra-bed colour would need one more toolhead than the printer has).
        Before Match Colours has counted the cells every colour is offered;
        build_model still validates."""
        n = len(self._palette)
        if self._counts_valid():
            return export3mf.accessory_colour_indices(
                self._label_counts, self.toolheads_use_spin.value()
            )
        return list(range(n))

    def _fill_colour_combo(
        self,
        combo: QComboBox,
        allowed: list[int],
        fallback: int | None,
        keep: bool = True,
    ) -> None:
        """Refill a palette-colour dropdown with the allowed colours; the
        selection (by RGB) is kept while still allowed, else the fallback
        (the most-used allowed colour)."""
        prev_rgb = combo.currentData() if keep else None
        palette = self._palette
        combo.blockSignals(True)
        combo.clear()
        sel = None
        fb = None
        for pos, i in enumerate(allowed):
            r, g, b = palette[i]
            pm = QPixmap(16, 16)
            pm.fill(QColor(r, g, b))
            combo.addItem(QIcon(pm), f"Colour {i + 1}", (r, g, b))
            if prev_rgb is not None and (r, g, b) == prev_rgb:
                sel = pos
            if i == fallback:
                fb = pos
        if sel is None:
            sel = fb if fb is not None else 0
        if allowed:
            combo.setCurrentIndex(sel)
        combo.blockSignals(False)

    def _refresh_accessory_combos(self, reset_backing: bool = False) -> None:
        allowed = self._accessory_allowed()
        default = None
        if allowed:
            if self._counts_valid():
                default = max(allowed, key=lambda i: self._label_counts[i])
            else:
                default = allowed[0]
        before_ring = self.ring_color_combo.currentData()
        self._fill_colour_combo(
            self.backing_color_combo, allowed, default, keep=not reset_backing
        )
        self._fill_colour_combo(self.ring_color_combo, allowed, default)
        if self.ring_color_combo.currentData() != before_ring:
            self._invalidate_stage3()

    @Slot(int)
    def _on_backing_colour_picked(self, _index: int) -> None:
        self._backing_touched = True  # the user's choice is preserved

    def _set_option_widgets_enabled(self) -> None:
        """Enable/disable backing/ring widgets per checkbox, palette, stage 3."""
        on = self._stage3_unlocked()
        has_pal = bool(self._palette)
        self.backing_thickness_spin.setEnabled(self.backing_check.isChecked() and on)
        self.backing_color_combo.setEnabled(
            self.backing_check.isChecked() and on and has_pal
        )
        self.ring_od_spin.setEnabled(self.ring_check.isChecked() and on)
        self.ring_id_spin.setEnabled(self.ring_check.isChecked() and on)
        self.ring_color_combo.setEnabled(
            self.ring_check.isChecked() and on and has_pal
        )
        self.reposition_button.setEnabled(self.ring_check.isChecked() and on)

    def _refresh_palette_title(self) -> None:
        palette = self._palette
        heads = self.toolheads_use_spin.value()
        extra = max(0, len(palette) - heads)
        self.palette_title.setWordWrap(True)
        if extra:
            # export keeps the `heads` most-used colours on bed 1; each of
            # the rest becomes its own object on its own bed
            self.palette_title.setText(
                f"Palette ({len(palette)}/{heads}): the {extra} "
                f"least-used colour(s) will print on {extra} extra bed(s)"
            )
            self.palette_title.setStyleSheet("color: #d98a00;")
        else:
            self.palette_title.setText(f"Palette ({len(palette)}/{heads}):")
            self.palette_title.setStyleSheet("")

    def _refresh_palette_ui(self) -> None:
        # Rebuild the palette rows: a colour swatch + a cross button to
        # remove it (colours are never shown as codes)
        while self.palette_layout.count():
            item = self.palette_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._palette_remove_buttons = []
        self._shown_palette = tuple(self._palette)
        self._invalidate_stage3()
        self._refresh_palette_title()
        # keep the backing / ring colour dropdowns in sync with the palette
        self._refresh_accessory_combos()
        if not self._palette:
            empty = QLabel("(empty)")
            empty.setStyleSheet("color: #888;")
            self.palette_layout.addWidget(empty)
            return
        for i, (r, g, b) in enumerate(self._palette):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            swatch = QFrame()
            swatch.setFixedSize(20, 20)
            swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border: 1px solid #888;"
            )
            remove_button = QToolButton()
            remove_button.setText("\u2715")  # cross
            remove_button.setToolTip("Remove this colour")
            remove_button.setAutoRaise(True)
            remove_button.setEnabled(self._stage2_unlocked())
            remove_button.clicked.connect(lambda _checked=False, idx=i: self._remove_palette_color(idx))
            self._palette_remove_buttons.append(remove_button)
            row_layout.addWidget(swatch)
            row_layout.addWidget(remove_button)
            row_layout.addStretch()
            self.palette_layout.addWidget(row)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        if obj is self.preview and self._pos >= 0 and self._img_rect is not None:
            et = event.type()
            # Mouse wheel zooms the preview, centred on the cursor
            if et == QEvent.Type.Wheel:
                self._zoom_at(event.position(), event.angleDelta().y())
                return True
            if self.reposition_button.isChecked():
                # ring dragging: press places the ring, drag moves it, release
                # commits the new position
                if et == QEvent.Type.MouseButtonPress:
                    self._ring_dragging = True
                    self._set_ring_pos_from_event(event)
                    return True
                if et == QEvent.Type.MouseMove and self._ring_dragging:
                    self._set_ring_pos_from_event(event)
                    return True
                if et == QEvent.Type.MouseButtonRelease and self._ring_dragging:
                    self._ring_dragging = False
                    fx, fy = self._ring_pos
                    logger.info("ring: position set to (%.3f, %.3f)", fx, fy)
                    self._invalidate_stage3()
                    self.statusBar().showMessage(
                        "Key ring placed (middle top is the default position)"
                    )
                    return True
            if (
                et == QEvent.Type.MouseButtonPress
                and self.pick_button.isChecked()
            ):
                self._pick_color_at(event.position().x(), event.position().y())
                return True
            # Plain click-and-drag pans the preview (no mode armed)
            if (
                et == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self._panning = True
                self._pan_last = event.position()
                self.preview.setCursor(Qt.CursorShape.SizeAllCursor)
                return True
            if et == QEvent.Type.MouseMove and self._panning:
                pos = event.position()
                self._pan += pos - self._pan_last
                self._pan_last = pos
                self._show_current()
                return True
            if et == QEvent.Type.MouseButtonRelease and self._panning:
                self._panning = False
                self.preview.unsetCursor()
                return True
        return super().eventFilter(obj, event)

    def _zoom_at(self, pos: QPointF, delta_degrees: int) -> None:
        """Zoom the preview by the mouse wheel, keeping the scene point
        under the cursor fixed."""
        if delta_degrees == 0:
            return
        factor = 1.15 ** (delta_degrees / 120.0)
        new_zoom = min(max(self._zoom * factor, 0.2), 20.0)
        if new_zoom == self._zoom:
            return
        # keep the point under the cursor stationary while scaling
        cx, cy = self.preview.width() / 2.0, self.preview.height() / 2.0
        qx, qy = pos.x() - cx, pos.y() - cy
        ratio = new_zoom / self._zoom
        self._pan = QPointF(
            qx - (qx - self._pan.x()) * ratio,
            qy - (qy - self._pan.y()) * ratio,
        )
        self._zoom = new_zoom
        logger.debug("preview: zoom %.2fx", self._zoom)
        self._show_current()

    def _set_ring_pos_from_event(self, event) -> None:
        """Map a preview mouse position to the ring position (image fractions).

        The position is clamped to the image bbox so the ring stays attached
        to the keychain.
        """
        ix0, iy0, iw, ih = self._img_rect
        fx = (event.position().x() - ix0) / iw
        fy = (event.position().y() - iy0) / ih
        fx = min(1.0, max(0.0, fx))
        fy = min(1.0, max(0.0, fy))
        if (fx, fy) != self._ring_pos:
            self._ring_pos = (fx, fy)
            self._show_current()

    # ---------- backing / ring settings ----------

    @Slot(bool)
    def _on_backing_toggled(self, checked: bool) -> None:
        # show the backing options only while the checkbox is ticked
        for w in self._backing_option_widgets:
            w.setVisible(checked)
        self._set_option_widgets_enabled()

    @Slot(bool)
    def _on_ring_toggled(self, checked: bool) -> None:
        if not checked and self.reposition_button.isChecked():
            self.reposition_button.setChecked(False)
        # show the key ring options only while the checkbox is ticked
        for w in self._ring_option_widgets:
            w.setVisible(checked)
        self._set_option_widgets_enabled()
        if self._pos >= 0:
            self._show_current()  # draw / remove the ring overlay

    @Slot(bool)
    def _on_reposition_toggled(self, checked: bool) -> None:
        if checked:
            self.preview.setCursor(Qt.CursorShape.SizeAllCursor)
            self.statusBar().showMessage(
                "Drag in the preview to move the key ring"
            )
        else:
            self.preview.unsetCursor()
            self._ring_dragging = False

    def _pick_color_at(self, x: float, y: float) -> None:
        """Map a preview click to an image pixel and add its color to the palette.

        The pick button arms one pick at a time: after a successful pick it
        toggles back off; the user must click it again for the next color.
        """
        image = self._history[self._pos].image
        ix0, iy0, iw, ih = self._img_rect
        # Undo the canvas placement and the scale to get an image pixel.
        pix_x = (x - ix0) * image.width() / iw
        pix_y = (y - iy0) * image.height() / ih
        ix = int(pix_x)
        iy = int(pix_y)
        if not (0 <= ix < image.width() and 0 <= iy < image.height()):
            logger.debug("pick: click (%.0f, %.0f) outside image", x, y)
            return
        arr = np.asarray(qimage_to_pil(image))
        r, g, b, a = arr[iy, ix]
        if a == 0:
            logger.debug("pick: pixel (%d, %d) is transparent", ix, iy)
            self.statusBar().showMessage("That pixel is transparent - pick a visible colour")
            return  # stay armed for another click
        self._add_palette_color((int(r), int(g), int(b)))
        self.pick_button.setChecked(False)  # disarm; user re-arms for next pick
        self.statusBar().showMessage("Colour added to the palette")

    # ---------- Match colours to the palette ----------

    @Slot()
    def match_colours(self) -> None:
        if self._worker is not None or not self._stage2_unlocked():
            logger.debug("match_colours: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        palette = self._palette
        if not palette:
            logger.debug("match_colours: palette empty")
            self.statusBar().showMessage("Palette is empty - detect or pick colours first")
            return
        image = self._history[self._pos].image.copy()  # independent copy
        nozzle = self.nozzle_dia_spin.value()
        width_mm, height_mm = self.width_spin.value(), self.height_spin.value()
        logger.info(
            "match_colours: %d palette colour(s) on %s",
            len(palette),
            _describe(image),
        )

        def work(report):
            matched = match_colors_image(
                image, palette, lambda d, t: report(0.4 * d / max(1, t))
            )
            rgba = np.asarray(qimage_to_pil(matched))
            # the same label pipeline the export uses decides which colours
            # are on the main bed (and so allowed for ring / backing)
            _labels, stats = export3mf.prepare_labels(
                rgba,
                palette,
                export3mf.lattice_cell_mm(rgba.shape, width_mm, height_mm),
                export3mf.min_feature_for(nozzle),
                lambda d, t, _s: report(0.4 + 0.6 * d / max(1, t)),
            )
            return matched, stats["counts"], tuple(palette)

        def done(result) -> None:
            matched, counts, pal = result
            cur = self._history[self._pos]
            # New state has no source/mask: the image is now palette-quantized,
            # re-thresholding it would undo the match.
            self._push_state(
                State(image=matched, cropped=cur.cropped, matched=True, palette=cur.palette)
            )
            self._label_counts = counts
            self._counts_palette = pal
            # backing defaults to the most-used colour until the user picks
            self._refresh_accessory_combos(reset_backing=not self._backing_touched)
            self._update_ui()
            self.statusBar().showMessage(
                f"Every colour matched to the closest of {len(pal)} palette colours"
            )

        def failed(exc) -> None:
            if isinstance(exc, ValueError):
                self.statusBar().showMessage(
                    "Colour matching failed: image has no visible pixels"
                )
            else:
                self.statusBar().showMessage(self._failure_text("Colour matching", exc))

        self._start_task(
            "match_colours", work, "Matching colours... please wait", done, failed
        )

    # ---------- Keychain size (height / width / thickness) ----------

    @Slot()
    def _on_auto_toggled(self) -> None:
        sender = self.sender()
        # Only one of height / width may be auto at a time
        if sender is self.height_auto and self.height_auto.isChecked():
            self.width_auto.setChecked(False)
        elif sender is self.width_auto and self.width_auto.isChecked():
            self.height_auto.setChecked(False)
        h_auto = self.height_auto.isChecked()
        w_auto = self.width_auto.isChecked()
        self.height_spin.setEnabled(not h_auto)
        self.width_spin.setEnabled(not w_auto)
        # Lock out the other checkbox while one side is auto
        self.height_auto.setEnabled(not w_auto)
        self.width_auto.setEnabled(not h_auto)
        self._recompute_dimensions()

    @Slot()
    def _recompute_dimensions(self) -> None:
        if self._pos < 0:
            return
        self._update_dimension_values()
        if self.ring_check.isChecked():
            self._show_current()  # ring overlay scale follows the size boxes

    def _update_dimension_values(self, aspect: tuple[int, int] | None = None) -> None:
        """Recompute the auto size box and ring defaults (no redraw). The
        auto side follows the current image's aspect, or ``aspect`` = (w, h)
        when given (Crop and Resize passes the crop box)."""
        if self._pos < 0:
            return
        if aspect is not None:
            iw, ih = aspect
        else:
            image = self._history[self._pos].image
            iw, ih = image.width(), image.height()
        if self.width_auto.isChecked():
            # width is the auto side: compute it from height + aspect ratio
            h = self.height_spin.value()
            w = h * iw / ih
            self.width_spin.blockSignals(True)
            self.width_spin.setValue(w)
            self.width_spin.blockSignals(False)
        elif self.height_auto.isChecked():
            w = self.width_spin.value()
            h = w * ih / iw
            self.height_spin.blockSignals(True)
            self.height_spin.setValue(h)
            self.height_spin.blockSignals(False)
        self._update_ring_defaults()

    def _update_ring_defaults(self) -> None:
        """Width-driven ring diameter defaults (until the user overrides):
        outer diameter = keychain width / RING_OD_WIDTH_DIVISOR, inner = OD
        minus a RING_WALL_MM band on each side."""
        if not self._ring_dims_auto:
            return
        od = min(
            max(self.width_spin.value() / RING_OD_WIDTH_DIVISOR, 5.0), 200.0
        )
        inner = max(od - 2.0 * RING_WALL_MM, 1.0)
        for spin, value in ((self.ring_od_spin, od), (self.ring_id_spin, inner)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    @Slot(float)
    def _on_ring_dim_edited(self, _value: float) -> None:
        # typed/arrows edit: stop following the keychain width
        self._ring_dims_auto = False
        if self._pos >= 0:
            self._show_current()

    @Slot(int)
    def _on_ring_colour_changed(self, _index: int) -> None:
        # the ring colour dropdown repaints the preview ring immediately
        # (no need to move the ring position to see the new colour)
        if self._pos >= 0:
            self._show_current()

    # ---------- Generate 3MF ----------

    @Slot()
    def generate_3mf(self) -> None:
        if self._worker is not None or not self._stage3_unlocked():
            logger.debug("generate_3mf: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        if not self._palette:
            self.statusBar().showMessage("Palette is empty - detect or pick colours first")
            return
        if self.template_combo.currentData() is None:
            self.statusBar().showMessage(
                f"No template project found in {APP_DIR / 'ref'}"
            )
            return
        # Suggest the project root (or the .exe's folder when compiled), or
        # the folder last saved to; the file is named after the loaded image.
        save_dir = self._save_dir if self._save_dir.is_dir() else APP_DIR
        stem = Path(self._image_path).stem if self._image_path else "keychain"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save 3MF",
            str(save_dir / f"{stem}.3mf"),
            "3MF project (*.3mf)",
        )
        if not path:
            logger.debug("generate_3mf: dialog cancelled")
            return
        self._start_generate(path)

    def _start_generate(self, path: str) -> None:
        """Collect the settings and run build_model + write_3mf on a worker."""
        if self._worker is not None or self._pos < 0:
            return
        palette = self._palette
        template = self.template_combo.currentData()
        if not palette or template is None:
            return
        if not path.lower().endswith(".3mf"):
            path += ".3mf"
        self._save_dir = Path(path).parent
        self._recompute_dimensions()
        width_mm = self.width_spin.value()
        height_mm = self.height_spin.value()
        thickness_mm = self.thickness_spin.value()

        # key ring options
        ring = None
        if self.ring_check.isChecked():
            od = self.ring_od_spin.value()
            inner = self.ring_id_spin.value()
            if inner >= od:
                self.statusBar().showMessage(
                    "Ring internal diameter must be smaller than the external one"
                )
                return
            rgb = self.ring_color_combo.currentData()
            if not isinstance(rgb, tuple) or rgb not in palette:
                self.statusBar().showMessage("Pick a ring colour from the palette")
                return
            ring = export3mf.RingOptions(
                od,
                inner,
                palette.index(rgb),
                self._ring_pos[0],
                self._ring_pos[1],
            )
        # backing options
        backing = None
        if self.backing_check.isChecked():
            rgb = self.backing_color_combo.currentData()
            if not isinstance(rgb, tuple) or rgb not in palette:
                self.statusBar().showMessage("Pick a backing colour from the palette")
                return
            backing = export3mf.BackingOptions(
                self.backing_thickness_spin.value(), palette.index(rgb)
            )

        toolheads = self.toolheads_use_spin.value()
        nozzle = self.nozzle_dia_spin.value()
        if len(palette) > toolheads:
            logger.info(
                "generate_3mf: palette (%d colours) > toolheads (%d): extra "
                "colours print on their own beds",
                len(palette),
                toolheads,
            )
        # independent copy: the worker must not share memory with the UI
        rgba = np.array(qimage_to_pil(self._history[self._pos].image))
        logger.info(
            "generate_3mf: %dx%d px image -> %.1fx%.1fx%.1f mm, toolheads=%d, "
            "nozzle=%.2f, ring=%s, backing=%s, template=%s -> %s",
            rgba.shape[1],
            rgba.shape[0],
            width_mm,
            height_mm,
            thickness_mm,
            toolheads,
            nozzle,
            ring,
            backing,
            template,
            path,
        )

        def work(report):
            model = export3mf.build_model(
                rgba,
                palette,
                width_mm,
                height_mm,
                thickness_mm,
                toolheads,
                ring=ring,
                backing=backing,
                progress_cb=lambda d, t, _s: report(0.85 * d / max(1, t)),
                nozzle_mm=nozzle,
            )
            export3mf.write_3mf(
                template,
                path,
                model,
                palette,
                progress_cb=lambda d, t, _s: report(0.85 + 0.15 * d / max(1, t)),
            )
            return model

        def done(model) -> None:
            self._stage3_done = True  # stage 3 complete (green border)
            self._update_ui()
            self.statusBar().showMessage(
                f"Saved {Path(path).name} "
                f"({width_mm:.1f}x{height_mm:.1f}x{thickness_mm:.1f} mm, "
                f"{len(model.pieces)} bed(s), {model.part_count} parts, verified - "
                "open it in the slicer to preview)"
            )

        def failed(exc) -> None:
            if isinstance(exc, (ValueError, RuntimeError)):
                self.statusBar().showMessage(f"3MF generation failed: {exc}")
            elif isinstance(exc, OSError):
                # e.g. the file is open in the slicer, or the folder is read-only
                self.statusBar().showMessage(
                    f"Could not save {Path(path).name}: {exc.strerror or exc} "
                    "(is it open in the slicer?)"
                )
            else:
                self.statusBar().showMessage(f"3MF generation failed: {exc!r}")

        self._start_task(
            "generate_3mf", work, "Generating 3MF... please wait", done, failed
        )

    # ---------- Print preview ----------

    @Slot(bool)
    def _on_preview_toggled(self, checked: bool) -> None:
        if not checked:
            self._preview_image = None
            self._preview_stats = None
            if self._pos >= 0 and self._worker is None:
                self._show_current()
            return
        if self._worker is not None or not self._stage3_unlocked():
            self.preview_button.blockSignals(True)
            self.preview_button.setChecked(False)
            self.preview_button.blockSignals(False)
            return
        palette = self._palette
        rgba = np.array(qimage_to_pil(self._history[self._pos].image))
        size_px = (rgba.shape[1], rgba.shape[0])
        nozzle = self.nozzle_dia_spin.value()
        cell_mm = export3mf.lattice_cell_mm(
            rgba.shape, self.width_spin.value(), self.height_spin.value()
        )
        min_mm = export3mf.min_feature_for(nozzle)

        def work(report):
            return export3mf.prepare_labels(
                rgba, palette, cell_mm, min_mm, lambda d, t, _s: report(d / max(1, t))
            )

        def done(result) -> None:
            labels, stats = result
            if not self.preview_button.isChecked():
                return
            self._preview_image = labels_to_qimage(
                labels, palette, size_px, export3mf.COARSE_BLOCK_PX
            )
            self._preview_stats = stats
            # keep counts current for the ring / backing choices
            self._update_ui()
            n = stats["thin_features"]
            if n:
                self.statusBar().showMessage(
                    f"Print preview: {n} thin detail{'s' if n != 1 else ''} too small "
                    f"for a {nozzle:.2f} mm nozzle {'were' if n != 1 else 'was'} merged "
                    "into neighbouring colours"
                )
            else:
                self.statusBar().showMessage(
                    f"Print preview: nothing is too thin for a {nozzle:.2f} mm nozzle"
                )

        def failed(exc) -> None:
            self.preview_button.setChecked(False)
            self.statusBar().showMessage(self._failure_text("Print preview", exc))

        self._start_task(
            "print_preview", work, "Preparing print preview...", done, failed
        )

    def _invalidate_preview(self) -> None:
        """The image state, palette, nozzle or size changed: the preview is
        stale, so switch it off (the user can switch it on again)."""
        btn = getattr(self, "preview_button", None)
        if btn is not None and btn.isChecked() and self._worker is None:
            btn.setChecked(False)

    # ---------- History (undo / redo, last MAX_HISTORY actions) ----------

    def _push_state(self, state: State) -> None:
        # Drop any redo branch, then append
        self._history = self._history[: self._pos + 1]
        self._history.append(state)
        # Keep only the last MAX_HISTORY actions (+ the state before them)
        overflow = len(self._history) - (MAX_HISTORY + 1)
        if overflow > 0:
            del self._history[:overflow]
            logger.debug("history: trimmed %d oldest state(s)", overflow)
        self._pos = len(self._history) - 1
        logger.debug("history: %d state(s), pos=%d", len(self._history), self._pos)
        self._invalidate_stage3()
        self._invalidate_preview()

    @Slot()
    def undo(self) -> None:
        if self._pos > 0:
            self._pos -= 1
            self._invalidate_stage3()
            self._invalidate_preview()
            logger.debug("undo: pos=%d of %d", self._pos, len(self._history) - 1)
            self._update_ui()
            self.statusBar().showMessage(f"Undo (step {self._pos}/{MAX_HISTORY} back)")

    @Slot()
    def redo(self) -> None:
        if self._pos < len(self._history) - 1:
            self._pos += 1
            self._invalidate_stage3()
            self._invalidate_preview()
            logger.debug("redo: pos=%d of %d", self._pos, len(self._history) - 1)
            self._update_ui()
            self.statusBar().showMessage("Redo")

    # ---------- Preview ----------

    def _state(self) -> State | None:
        return self._history[self._pos] if self._pos >= 0 else None

    def _stage1_unlocked(self) -> bool:
        """Stage 1 works once an image is loaded (and nothing is running)."""
        return self._worker is None and self._pos >= 0

    def _stage2_unlocked(self) -> bool:
        """Stage 2 needs Stage 1 complete: the current state is cropped."""
        state = self._state()
        return self._worker is None and state is not None and state.cropped

    def _stage3_unlocked(self) -> bool:
        """Stage 3 needs Stage 2 complete: the current state is matched."""
        state = self._state()
        return self._worker is None and state is not None and state.matched

    def _update_ui(self) -> None:
        idle = self._worker is None
        self._update_stages()
        self.undo_action.setEnabled(self._pos > 0 and idle)
        self.redo_action.setEnabled(self._pos < len(self._history) - 1 and idle)
        # the palette belongs to the current state: undo/redo/edits rebuild
        # the rows and dropdowns
        if tuple(self._palette) != self._shown_palette:
            self._refresh_palette_ui()

        state = self._state()
        s1, s2, s3 = self._stage1_unlocked(), self._stage2_unlocked(), self._stage3_unlocked()

        # Printer settings: always editable while idle
        self.nozzle_count_spin.setEnabled(idle)
        self.nozzle_dia_spin.setEnabled(idle)

        # ---- Stage 1: enabled once an image is loaded ----
        self.load_button.setEnabled(idle)
        self.remove_bg_button.setEnabled(s1)
        self.model_combo.setEnabled(idle)
        has_mask = state is not None and state.mask is not None
        flood_state = state is not None and state.method == FLOOD_METHOD
        # Each slider only acts on states produced by its own method
        self.threshold_slider.setEnabled(has_mask and not flood_state and idle)
        self.tolerance_slider.setEnabled(has_mask and flood_state and idle)
        # Crop+resize works before rembg too: the crop box then comes from
        # the image's own transparency (PNG alpha) or the full frame.
        self.crop_resize_button.setEnabled(s1)
        self.detail_spin.setEnabled(s1)
        self.height_spin.setEnabled(s1 and not self.height_auto.isChecked())
        self.width_spin.setEnabled(s1 and not self.width_auto.isChecked())
        self.height_auto.setEnabled(s1 and not self.width_auto.isChecked())
        self.width_auto.setEnabled(s1 and not self.height_auto.isChecked())

        # ---- Stage 2: needs the cropped state ----
        self.stage2_hint.setVisible(not (state is not None and state.cropped))
        if not s2 and self.pick_button.isChecked():
            self.pick_button.setChecked(False)  # disarms the cross cursor too
        self.detect_count_spin.setEnabled(s2)
        self.toolheads_use_spin.setEnabled(s2)
        self.detect_button.setEnabled(s2)
        self.pick_button.setEnabled(s2)
        self.match_button.setEnabled(s2 and bool(self._palette))
        for btn in self._palette_remove_buttons:
            btn.setEnabled(s2)

        # ---- Stage 3: needs the matched state ----
        self.stage3_hint.setVisible(not (state is not None and state.matched))
        if not s3 and self.reposition_button.isChecked():
            self.reposition_button.setChecked(False)  # disarms ring dragging
        self.thickness_spin.setEnabled(s3)
        self.backing_check.setEnabled(s3)
        self.ring_check.setEnabled(s3)
        self._set_option_widgets_enabled()
        self.template_combo.setEnabled(s3)
        self.generate_button.setEnabled(
            s3 and bool(self._palette) and self.template_combo.count() > 0
        )
        self.preview_button.setEnabled(s3)

        self._update_dimension_values()  # _update_ui redraws once, below
        self._refresh_detail_label()
        if has_mask and flood_state:
            # Sync the tolerance slider to the value recorded in this state
            self._syncing_tolerance = True
            self.tolerance_slider.setValue(state.tolerance)
            self._syncing_tolerance = False
            self._refresh_tolerance_label()
        elif has_mask:
            # Sync the slider to the threshold recorded in this state
            self._syncing_slider = True
            self.threshold_slider.setValue(int(round(state.threshold * 100)))
            self._syncing_slider = False
            self._refresh_threshold_label()

        if self._pos < 0:
            self.preview.setText("No image loaded")
            self.preview.setPixmap(QPixmap())
            self._img_rect = None
            return
        self._show_current()

    def _show_current(self) -> None:
        if self.preview_button.isChecked() and self._preview_image is not None:
            self._show_image(self._preview_image)  # what will actually print
        else:
            self._show_image(self._history[self._pos].image)

    def _show_image(self, image: QImage) -> None:
        """Render the preview canvas: the keychain scene as it prints.

        The canvas shows the ring first and the image on top of it, exactly
        like the exported 3MF: where the ring intersects the artwork it is
        hidden by it, only the part sticking out of the silhouette shows,
        and the ring hole stays empty. Fit-to-window scale times the user
        zoom, offset by the user pan; `_img_rect` records where the image
        lands so clicks map back to the image.
        """
        lw, lh = self.preview.width(), self.preview.height()
        width_mm = self.width_spin.value()
        height_mm = self.height_spin.value()
        if lw <= 0 or lh <= 0 or width_mm <= 0 or height_mm <= 0:
            return
        # Scene in mm: the image bbox, padded by the ring radius so the
        # ring is always fully visible and the fit scale does not jump
        # while the ring is dragged.
        scene = QRectF(0.0, 0.0, width_mm, height_mm)
        if self.ring_check.isChecked():
            margin = self.ring_od_spin.value() / 2.0
            scene = scene.adjusted(-margin, -margin, margin, margin)
        scale = min(lw / scene.width(), lh / scene.height()) * self._zoom
        ox = lw / 2.0 - scene.center().x() * scale + self._pan.x()
        oy = lh / 2.0 - scene.center().y() * scale + self._pan.y()
        canvas = QPixmap(lw, lh)
        canvas.fill(Qt.GlobalColor.transparent)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.ring_check.isChecked():
            self._paint_ring(painter, ox, oy, scale)
        # artwork on top of the ring (transparent pixels let it show through)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(
            QRectF(ox, oy, width_mm * scale, height_mm * scale),
            image,
            QRectF(0.0, 0.0, float(image.width()), float(image.height())),
        )
        painter.end()
        self._img_rect = (ox, oy, width_mm * scale, height_mm * scale)
        self.preview.setPixmap(canvas)

    def _paint_ring(
        self, painter: QPainter, ox: float, oy: float, scale: float
    ) -> None:
        """Paint the key ring annulus on the canvas (under the artwork).

        Placement and cropping mirror the exported geometry: the ring band
        is a solid annulus at (fx, fy) of the image bbox; the artwork drawn
        after it covers the intersecting part, and the hole stays empty.
        """
        width_mm = self.width_spin.value()
        height_mm = self.height_spin.value()
        fx, fy = self._ring_pos
        cx = ox + fx * width_mm * scale
        cy = oy + fy * height_mm * scale
        ro = self.ring_od_spin.value() / 2.0 * scale
        ri = self.ring_id_spin.value() / 2.0 * scale
        rgb = self.ring_color_combo.currentData()
        if not isinstance(rgb, tuple):
            rgb = (130, 130, 130)
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)  # the hole stays see-through
        path.addEllipse(QPointF(cx, cy), ro, ro)
        path.addEllipse(QPointF(cx, cy), ri, ri)
        painter.setBrush(QColor(*rgb))
        painter.setPen(QPen(QColor(30, 30, 30), 1.0))
        painter.drawPath(path)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        if self._pos >= 0:
            self._show_current()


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
