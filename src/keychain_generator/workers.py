"""Background QThread workers (kept off the UI thread).

RembgWorker / FloodFillWorker run background removal; TaskWorker runs any
callable (colour detection, Match Colours, Generate 3MF, print preview) with
progress reporting and cooperative cancellation. Workers never touch
widgets: they hand results back through signals and the UI thread applies
them.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QWidget

from .export3mf import Cancelled
from .imaging import (
    _describe,
    flood_fill_mask,
    pil_mask_to_qimage,
    qimage_to_grayscale,
    qimage_to_pil,
)

logger = logging.getLogger("keychain_generator.workers")


class RembgWorker(QThread):
    """Runs the rembg segmentation session off the UI thread.

    Emits the raw confidence mask; thresholding and compositing happen on
    the UI thread so the slider can update the preview without inference.
    The session used is exposed via .session for reuse by the next run.
    """

    finished_ok = Signal(QImage)  # grayscale confidence mask
    failed = Signal(str)

    def __init__(
        self,
        image: QImage,
        model_name: str,
        session=None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._image = image
        self.model_name = model_name
        # Reused session from a previous run (same model), or None to create one
        self.session = session

    def run(self) -> None:  # pragma: no cover - runs on worker thread
        try:
            logger.debug("worker: input image %s", _describe(self._image))
            t0 = time.perf_counter()

            if self.session is None:
                from rembg import new_session

                logger.info("rembg: creating session model=%s", self.model_name)
                # DirectML runs on any DirectX-12 GPU (NVIDIA / AMD / Intel);
                # when no suitable GPU is present onnxruntime falls back to
                # the CPU provider (rembg warns when that happens).
                self.session = new_session(
                    self.model_name,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
                inner = getattr(self.session, "inner_session", None)
                if inner is not None:
                    logger.info(
                        "rembg: session providers = %s", inner.get_providers()
                    )
                logger.debug(
                    "rembg: session ready in %.2fs", time.perf_counter() - t0
                )
            else:
                logger.info(
                    "rembg: reusing cached session model=%s", self.model_name
                )

            t1 = time.perf_counter()
            masks = self.session.predict(qimage_to_pil(self._image))
            if len(masks) > 1:
                logger.warning(
                    "rembg: session returned %d masks, using the first",
                    len(masks),
                )
            mask = masks[0]
            conf = np.asarray(mask, dtype=np.uint8)
            logger.info(
                "rembg: inference done in %.2fs, mask size=%s, min=%d max=%d mean=%.1f",
                time.perf_counter() - t1,
                mask.size,
                conf.min(),
                conf.max(),
                conf.mean(),
            )

            self.finished_ok.emit(pil_mask_to_qimage(mask))
        except Exception:
            logger.exception("rembg: worker failed")
            self.failed.emit(traceback.format_exc())


class FloodFillWorker(QThread):
    """Runs the model-free corner flood fill off the UI thread.

    Emits the binary mask (255 keep / 0 remove); like the rembg worker the
    compositing happens on the UI thread so the tolerance slider can
    re-run the fill live without a worker per drag tick.
    """

    finished_ok = Signal(QImage)  # binary grayscale mask
    failed = Signal(str)

    def __init__(
        self,
        image: QImage,
        tolerance: int,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._image = image
        self.tolerance = tolerance

    def run(self) -> None:  # pragma: no cover - runs on worker thread
        try:
            logger.debug("worker: input image %s", _describe(self._image))
            t0 = time.perf_counter()
            mask = flood_fill_mask(self._image, self.tolerance)
            conf = qimage_to_grayscale(mask)
            logger.info(
                "flood_fill: done in %.2fs, tolerance %d, kept %.1f%% of pixels",
                time.perf_counter() - t0,
                self.tolerance,
                100.0 * float(np.mean(conf > 0)),
            )
            self.finished_ok.emit(mask)
        except Exception:
            logger.exception("flood_fill: worker failed")
            self.failed.emit(traceback.format_exc())


class TaskWorker(QThread):
    """Runs ``fn(report)`` on a worker thread.

    ``report(fraction)`` (0..1) emits progress(int 0-100) and raises
    Cancelled when cancel() was called - cancellation is cooperative, the
    callable only stops at its next report. Results arrive through
    finished_ok(object); failures through failed(str) with the exception
    kept in .error so the UI can classify it; a cancel emits cancelled().
    """

    progress = Signal(int)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn: Callable[[Callable[[float], None]], object], name: str = "task", parent: QWidget | None = None):
        super().__init__(parent)
        self._fn = fn
        self.task_name = name
        self._cancel = threading.Event()
        self.error: BaseException | None = None

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def report(self, fraction: float) -> None:
        """Progress callback handed to the task; raises Cancelled."""
        if self._cancel.is_set():
            raise Cancelled()
        self.progress.emit(int(max(0.0, min(1.0, fraction)) * 100))

    def run(self) -> None:  # pragma: no cover - runs on worker thread
        t0 = time.perf_counter()
        try:
            result = self._fn(self.report)
        except Cancelled:
            logger.info("%s: cancelled after %.2fs", self.task_name, time.perf_counter() - t0)
            self.cancelled.emit()
            return
        except BaseException as exc:  # noqa: BLE001 - reported to the UI
            self.error = exc
            if not isinstance(exc, (ValueError, RuntimeError, OSError)):
                logger.exception("%s: unexpected failure", self.task_name)
            else:
                logger.error("%s: %s", self.task_name, exc)
            self.failed.emit(traceback.format_exc())
            return
        logger.info("%s: done in %.2fs", self.task_name, time.perf_counter() - t0)
        self.finished_ok.emit(result)
