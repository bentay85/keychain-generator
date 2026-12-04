"""Window layout: builds the controls and the workflow stage groups."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QAction,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .imaging import (
    DEFAULT_PX_PER_NOZZLE,
    DEFAULT_THRESHOLD,
    MAX_RESIZE_MEGAPIXELS,
)
from .paths import template_files

logger = logging.getLogger("keychain_generator.app")
from .app_constants import (
    DEFAULT_BACKING_MM,
    DEFAULT_DETECT_COLORS,
    DEFAULT_HEIGHT_MM,
    DEFAULT_MODEL,
    DEFAULT_NOZZLES,
    DEFAULT_NOZZLE_MM,
    DEFAULT_TEMPLATE,
    DEFAULT_PIECE_TOLERANCE_MM,
    DEFAULT_THICKNESS_MM,
    DEFAULT_TOLERANCE,
    FLOOD_LABEL,
    FLOOD_METHOD,
    MODELS,
    STAGE_COLUMN_WIDTH,
    STAGE_DONE_STYLE,
    STAGE_STYLE,
)


class LayoutMixin:
    """Window layout: builds the controls and the workflow stage groups."""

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
        self.nozzle_count_spin.setToolTip(
            "How many nozzles / toolheads the printer has. The first colours of "
            "the palette (up to this number) print on the main bed; the rest "
            "print on extra beds"
        )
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

        self.nozzle_count_spin.valueChanged.connect(self._on_nozzle_count_changed)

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
        # clearance for pieces printed on their own beds (extra colours)
        self.piece_tolerance_spin = QDoubleSpinBox()
        self.piece_tolerance_spin.setRange(0.0, 2.0)
        self.piece_tolerance_spin.setSingleStep(0.05)
        self.piece_tolerance_spin.setDecimals(2)
        self.piece_tolerance_spin.setValue(DEFAULT_PIECE_TOLERANCE_MM)
        self.piece_tolerance_spin.setKeyboardTracking(False)
        self.piece_tolerance_spin.setToolTip(
            "Pieces printed on their own beds are shrunk by this much on each "
            "side, so they fit their cut-out with clearance (0 = exact size)"
        )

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
            self.piece_tolerance_spin.valueChanged,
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
        printer.addWidget(QLabel("Number of Toolheads:"))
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
        stage3.addWidget(QLabel("Tolerance for pieces on extra beds:"))
        stage3.addWidget(mm_row(self.piece_tolerance_spin))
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
