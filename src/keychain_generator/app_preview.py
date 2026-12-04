"""Undo/redo history and the image preview canvas."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QPointF, QRectF, Slot
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

from .imaging import (
    State,
)

logger = logging.getLogger("keychain_generator.app")
from .app_constants import (
    FLOOD_METHOD,
    MAX_HISTORY,
)


class PreviewMixin:
    """Undo/redo history and the image preview canvas."""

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
        self.detect_button.setEnabled(s2)
        self.pick_button.setEnabled(s2)
        self.match_button.setEnabled(s2 and bool(self._palette))
        for btn in self._palette_remove_buttons:
            btn.setEnabled(s2)
        # reorder arrows: a row can only move if the neighbour exists
        n_palette = len(self._palette)
        for btn, row, delta in self._palette_move_buttons:
            btn.setEnabled(s2 and 0 <= row + delta < n_palette)

        # ---- Stage 3: needs the matched state ----
        self.stage3_hint.setVisible(not (state is not None and state.matched))
        if not s3 and self.reposition_button.isChecked():
            self.reposition_button.setChecked(False)  # disarms ring dragging
        self.thickness_spin.setEnabled(s3)
        self.piece_tolerance_spin.setEnabled(s3)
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
