"""Keychain size, 3MF generation and the print preview."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Slot
from PySide6.QtWidgets import (
    QFileDialog,
)

from . import export3mf
from .imaging import (
    labels_to_qimage,
    qimage_to_pil,
)
from .paths import APP_DIR

logger = logging.getLogger("keychain_generator.app")
from .app_constants import (
    RING_OD_WIDTH_DIVISOR,
    RING_WALL_MM,
)


class ExportMixin:
    """Keychain size, 3MF generation and the print preview."""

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
        tolerance_mm = self.piece_tolerance_spin.value()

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

        toolheads = self.nozzle_count_spin.value()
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
                extra_tolerance_mm=tolerance_mm,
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
