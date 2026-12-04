"""Image actions: load, background removal, mask threshold and flood-fill tolerance."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, Slot
from PySide6.QtGui import (
    QImage,
)
from PySide6.QtWidgets import (
    QFileDialog,
)

from .imaging import (
    DEFAULT_PX_PER_NOZZLE,
    DEFAULT_THRESHOLD,
    State,
    _describe,
    apply_threshold,
    flood_fill_mask,
    qimage_to_grayscale,
)
from .log import LOG_DIR
from .workers import FloodFillWorker, RembgWorker

logger = logging.getLogger("keychain_generator.app")
from .app_constants import (
    DEFAULT_BACKING_MM,
    DEFAULT_HEIGHT_MM,
    DEFAULT_MODEL,
    DEFAULT_NOZZLES,
    DEFAULT_NOZZLE_MM,
    DEFAULT_TEMPLATE,
    DEFAULT_THICKNESS_MM,
    DEFAULT_TOLERANCE,
    FLOOD_METHOD,
    MODELS,
)


class ImageMixin:
    """Image actions: load, background removal, mask threshold and flood-fill tolerance."""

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
