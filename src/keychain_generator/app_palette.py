"""Colour palette, backing and key ring settings, Match Colours."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt, QEvent, QPointF, Slot
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPixmap,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QWidget,
)

from . import export3mf
from .imaging import (
    State,
    _describe,
    detect_colors,
    match_colors_image,
    qimage_to_pil,
)

logger = logging.getLogger("keychain_generator.app")


class PaletteMixin:
    """Colour palette, backing and key ring settings, Match Colours."""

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
            self.nozzle_count_spin.value(),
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

    def _move_palette_color(self, index: int, delta: int) -> None:
        """Swap a palette colour with its neighbour (delta -1 up, +1 down).
        The matched image is unchanged by an order change, so Stage 3 stays
        unlocked; the order only decides the main bed and the backing / ring
        choices."""
        colors = list(self._palette)
        target = index + delta
        if not (0 <= index < len(colors) and 0 <= target < len(colors)):
            return
        if self._worker is not None:
            return
        colors[index], colors[target] = colors[target], colors[index]
        logger.info(
            "palette: moved #%02X%02X%02X to position %d",
            *colors[target],
            target + 1,
        )
        prev = self._history[self._pos]
        self._push_state(replace(prev, palette=tuple(colors)))
        self._update_ui()

    # -- backing / ring colour dropdowns (main-bed colours only) --

    def _counts_valid(self) -> bool:
        return self._label_counts is not None and self._counts_palette == tuple(
            self._palette
        )

    def _accessory_allowed(self) -> list[int]:
        """Palette indices the backing / ring may use: the first nozzle-count
        colours in palette order, i.e. the main bed. Backing and ring share
        this list. Reorder the palette to choose which colours they can use."""
        return list(
            export3mf.main_bed_colours(len(self._palette), self.nozzle_count_spin.value())
        )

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
        heads = self.nozzle_count_spin.value()
        extra = max(0, len(palette) - heads)
        self.palette_title.setWordWrap(True)
        if extra:
            # the first `heads` colours (in palette order) print on the main
            # bed; each of the rest becomes its own object on its own bed
            self.palette_title.setText(
                f"Palette ({len(palette)}/{heads}): colours after the first "
                f"{heads} print on {extra} extra bed(s)"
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
        self._palette_move_buttons = []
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
        n = len(self._palette)
        s2 = self._stage2_unlocked()
        for i, (r, g, b) in enumerate(self._palette):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            # position in the palette (1 = first); the first `nozzles` print
            # on the main bed
            number = QLabel(f"{i + 1}.")
            number.setFixedWidth(24)
            number.setToolTip(
                "Palette position: the first colours print on the main bed"
            )
            swatch = QFrame()
            swatch.setFixedSize(20, 20)
            swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border: 1px solid #888;"
            )
            row_layout.addWidget(number)
            row_layout.addWidget(swatch)
            for label, tip, delta in (
                ("\u25b2", "Move up (earlier in the palette)", -1),
                ("\u25bc", "Move down (later in the palette)", +1),
            ):
                move_button = QToolButton()
                move_button.setText(label)
                move_button.setToolTip(tip)
                move_button.setAutoRaise(True)
                move_button.setEnabled(s2 and 0 <= i + delta < n)
                move_button.clicked.connect(
                    lambda _checked=False, idx=i, d=delta: self._move_palette_color(idx, d)
                )
                self._palette_move_buttons.append((move_button, i, delta))
                row_layout.addWidget(move_button)
            remove_button = QToolButton()
            remove_button.setText("\u2715")  # cross
            remove_button.setToolTip("Remove this colour")
            remove_button.setAutoRaise(True)
            remove_button.setEnabled(s2)
            remove_button.clicked.connect(lambda _checked=False, idx=i: self._remove_palette_color(idx))
            self._palette_remove_buttons.append(remove_button)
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
