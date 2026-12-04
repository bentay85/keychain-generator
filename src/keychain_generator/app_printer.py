"""Printer settings, detail and Crop and Resize."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QApplication,
)

from .imaging import (
    MAX_RESIZE_MEGAPIXELS,
    _describe,
    crop_and_resize,
    resize_target,
    subject_box,
)
from .log import LOG_DIR
from .workers import TaskWorker

logger = logging.getLogger("keychain_generator.app")


class PrinterMixin:
    """Printer settings, detail and Crop and Resize."""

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
