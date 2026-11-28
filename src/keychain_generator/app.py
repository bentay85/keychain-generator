"""PySide6 frontend for the Keychain Generator pipeline.

Run with:  uv run keychain-generator          (logging off, default)
           uv run keychain-generator --log    (detailed logs to logs/)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QEvent, QPointF, QRectF, QThread, Signal, Slot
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
from .log import LOG_DIR, setup_logging

logger = logging.getLogger("keychain_generator.app")

if getattr(sys, "frozen", False):
    # PyInstaller exe: ref/, logs/ and output/ sit next to the executable
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
DEFAULT_THRESHOLD = 0.5  # mask confidence 0.0-1.0 used to binarize the mask
DEFAULT_DETECT_COLORS = 4  # k for K-means color detection
DEFAULT_TOOLHEADS = 4  # printer toolheads (colours printable on one bed)
DEFAULT_MEGAPIXELS = 1.0  # crop+resize target
DEFAULT_HEIGHT_MM = 50.0  # keychain height (width auto from aspect)
DEFAULT_THICKNESS_MM = 5.0  # keychain artwork thickness
RING_OD_WIDTH_DIVISOR = 4.0  # default ring OD = keychain width / this
RING_WALL_MM = 2.0  # default ring band per side: ID = OD - 2 * wall
DEFAULT_BACKING_MM = 3.0
MAX_DETECT_SAMPLES = 20_000  # pixel subsample cap for K-means (low-RAM box)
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


def qimage_to_pil(img: QImage) -> Image.Image:
    """Convert a QImage to a PIL RGBA image."""
    img = img.convertToFormat(QImage.Format.Format_RGBA8888)
    stride = img.bytesPerLine() // 4
    buf = np.frombuffer(img.constBits(), dtype=np.uint8)
    arr = buf.reshape(img.height(), stride, 4)[:, : img.width(), :].copy()
    return Image.fromarray(arr, "RGBA")


def qimage_to_grayscale(img: QImage) -> np.ndarray:
    """Convert a QImage to a 2D uint8 numpy array (0-255)."""
    img = img.convertToFormat(QImage.Format.Format_Grayscale8)
    stride = img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8)
    return buf.reshape(img.height(), stride)[:, : img.width()].copy()


def pil_to_qimage(img: Image.Image) -> QImage:
    """Convert a PIL image to a QImage (RGBA)."""
    img = img.convert("RGBA")
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    qimg = QImage(arr.tobytes(), w, h, w * 4, QImage.Format.Format_RGBA8888)
    return qimg.copy()


def pil_mask_to_qimage(mask: Image.Image) -> QImage:
    """Convert a PIL 'L' mask to a grayscale QImage."""
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    qimg = QImage(arr.tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
    return qimg.copy()


def apply_threshold(source: QImage, mask: QImage, threshold: float) -> QImage:
    """Composite the source image with a hard-cut alpha from the raw mask.

    Pixels whose mask confidence (0-255) is >= threshold * 255 become opaque,
    everything else becomes fully transparent.
    """
    # np.array (not np.asarray): PIL buffers are read-only views, and we
    # overwrite the alpha channel below.
    arr = np.array(qimage_to_pil(source))
    conf = qimage_to_grayscale(mask)
    if conf.shape != arr.shape[:2]:
        logger.warning(
            "threshold: mask %s does not match source %s, resizing",
            conf.shape,
            arr.shape[:2],
        )
        resized = Image.fromarray(conf, "L").resize(
            (arr.shape[1], arr.shape[0]), Image.Resampling.LANCZOS
        )
        conf = np.asarray(resized, dtype=np.uint8)
    alpha = np.where(conf >= threshold * 255.0, 255, 0).astype(np.uint8)
    arr[..., 3] = alpha
    return pil_to_qimage(Image.fromarray(arr, "RGBA"))


def flood_fill_mask(source: QImage, tolerance: int) -> QImage:
    """Model-free background mask by flood fill from the four corners.

    The four corner pixels' colours seed the fill: a pixel counts as
    candidate background when its Euclidean RGB distance to the nearest
    corner colour is within the tolerance (slider 0-100 -> 0-100 % of the
    RGB cube diagonal). Background = candidate pixels connected to any
    corner (8-connectivity); a subject that touches a corner is untouched
    because its colour is far from the corner colour. Returns a binary
    grayscale mask: 255 keep, 0 remove.
    """
    from skimage.measure import label

    arr = np.asarray(qimage_to_pil(source))[:, :, :3].astype(np.int32)
    h, w = arr.shape[:2]
    limit_sq = (tolerance / 100.0) ** 2 * (3.0 * 255.0 * 255.0)
    d2 = None
    for c in (arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]):
        diff = arr - c
        dc = (
            diff[..., 0] * diff[..., 0]
            + diff[..., 1] * diff[..., 1]
            + diff[..., 2] * diff[..., 2]
        )
        d2 = dc if d2 is None else np.minimum(d2, dc)
    lab = label(d2 <= limit_sq, connectivity=2)  # 8-connectivity
    corner_ids = {
        int(lab[0, 0]),
        int(lab[0, w - 1]),
        int(lab[h - 1, 0]),
        int(lab[h - 1, w - 1]),
    } - {0}
    if corner_ids:
        background = np.isin(lab, list(corner_ids))
        conf = np.where(background, 0, 255).astype(np.uint8)
    else:
        logger.debug("flood_fill: no corner within tolerance %d", tolerance)
        conf = np.full((h, w), 255, dtype=np.uint8)
    qimg = QImage(conf.tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
    return qimg.copy()


def crop_and_resize(state: State, megapixels: float) -> tuple[State, tuple[int, int, int, int], tuple[int, int]]:
    """Crop the state to its subject's bounding box, then resize to megapixels.

    Before background removal (no mask on the state) the crop box is the
    bounding box of the image's own opaque pixels — the transparency a PNG
    may already carry; a fully opaque image crops to the full frame. After
    background removal the crop box is the bounding box of the mask pixels
    at the state's current confidence threshold, and cropping/resizing are
    applied to the displayed image, the pre-removal source and the raw mask
    alike, so the new state stays threshold-editable.

    Returns (new_state, crop_box, new_size) with crop_box = (x, y, w, h).
    Raises ValueError if there are no opaque pixels to crop to.
    """
    if state.mask is not None:
        conf = qimage_to_grayscale(state.mask)
        fg = conf >= (state.threshold or DEFAULT_THRESHOLD) * 255.0
    else:
        conf = None
        fg = np.asarray(qimage_to_pil(state.image))[..., 3] > 0
    ys, xs = np.nonzero(fg)
    if ys.size == 0:
        raise ValueError("image has no opaque pixels to crop to")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    box = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)  # (x, y, w, h) for reporting
    bbox = (x0, y0, x1 + 1, y1 + 1)  # (left, upper, right, lower) for PIL

    img_pil = qimage_to_pil(state.image).crop(bbox)
    src_pil = qimage_to_pil(state.source).crop(bbox) if state.source is not None else None
    mask_pil = Image.fromarray(conf, "L").crop(bbox) if conf is not None else None
    # The image's own alpha, kept before the RGB conversion (used pre-rembg).
    alpha_pil = img_pil.getchannel("A")

    # Aspect-preserving resize so the cropped area ends up at the target size
    w, h = img_pil.size
    target_px = megapixels * 1_000_000
    scale = (target_px / (w * h)) ** 0.5
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    new_size = (new_w, new_h)

    if mask_pil is not None:
        mask_pil = mask_pil.resize(new_size, Image.Resampling.LANCZOS)
    if src_pil is not None:
        src_pil = src_pil.resize(new_size, Image.Resampling.LANCZOS)
    # Resize only the RGB of the displayed image; alpha is handled separately.
    img_pil = img_pil.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)

    arr = np.asarray(img_pil)
    if mask_pil is not None:
        # Re-cut from the resized raw mask at the state's threshold so the
        # new state stays consistent with the threshold slider.
        alpha = np.where(
            np.asarray(mask_pil, dtype=np.uint8) >= (state.threshold or DEFAULT_THRESHOLD) * 255.0,
            255,
            0,
        ).astype(np.uint8)
    else:
        # Pre-rembg: keep the image's own transparency (a PNG may carry it).
        alpha = np.asarray(
            alpha_pil.resize(new_size, Image.Resampling.LANCZOS), dtype=np.uint8
        )
    rgba = np.dstack([arr, alpha])

    new_state = State(
        image=pil_to_qimage(Image.fromarray(rgba, "RGBA")),
        source=pil_to_qimage(src_pil) if src_pil is not None else None,
        mask=pil_mask_to_qimage(mask_pil) if mask_pil is not None else None,
        threshold=state.threshold,
        method=state.method,
        tolerance=state.tolerance,
        cropped=True,
        matched=state.matched,
    )
    return new_state, box, new_size


def detect_colors(image: QImage, k: int) -> list[tuple[int, int, int]]:
    """Detect the k dominant colors of an image with K-means.

    Pixels are clustered in Lab color space using scikit-learn's KMeans with
    k-means++ init (project convention: never hand-roll k-means). Only
    opaque pixels are considered; the pixel set is subsampled to keep memory
    small. Returns RGB triples ordered by cluster size (dominant first).

    Raises ValueError if the image has no opaque pixels.
    """
    from sklearn.cluster import KMeans
    from skimage.color import lab2rgb, rgb2lab

    arr = np.asarray(qimage_to_pil(image))
    opaque = arr[..., 3] > 0
    pixels = arr[..., :3][opaque].astype(np.float64) / 255.0
    if pixels.shape[0] == 0:
        raise ValueError("image has no opaque pixels")

    unique = np.unique(pixels.reshape(-1, 3), axis=0)
    k = min(k, unique.shape[0])

    t0 = time.perf_counter()
    if pixels.shape[0] > MAX_DETECT_SAMPLES:
        rng = np.random.default_rng(0)
        pixels = pixels[rng.choice(pixels.shape[0], MAX_DETECT_SAMPLES, replace=False)]
        logger.debug("kmeans: subsampled to %d pixels", pixels.shape[0])

    lab = rgb2lab(pixels.reshape(1, -1, 3)).reshape(-1, 3)
    model = KMeans(n_clusters=k, init="k-means++", n_init=3, random_state=0)
    model.fit(lab)
    logger.info(
        "kmeans: k=%d on %d pixels in %.2fs", k, lab.shape[0], time.perf_counter() - t0
    )

    counts = np.bincount(model.labels_, minlength=k)
    centers = model.cluster_centers_[np.argsort(-counts)]
    rgb = np.clip(lab2rgb(centers.reshape(1, -1, 3))[0], 0.0, 1.0)
    return [
        (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
        for r, g, b in rgb
    ]


def match_colors_image(
    image: QImage,
    palette: list[tuple[int, int, int]],
    progress_cb=None,
) -> QImage:
    """Replace every opaque pixel's color with the nearest palette color.

    Nearest-neighbor in RGB Euclidean distance, processed in chunks so peak
    memory stays small; progress_cb(done, total) is called per chunk.
    Transparent pixels are left untouched.

    Raises ValueError if the image has no opaque pixels.
    """
    arr = np.array(qimage_to_pil(image))  # writable copy
    flat = arr.reshape(-1, 4)
    opaque = np.nonzero(flat[:, 3] > 0)[0]
    if opaque.size == 0:
        raise ValueError("image has no opaque pixels")

    pal_i = np.clip(np.array(palette, dtype=np.int32), 0, 255).astype(np.uint8)
    pal_f = pal_i.astype(np.float64)
    pal_sq = (pal_f * pal_f).sum(axis=1)

    chunk = 65_536
    for start in range(0, opaque.size, chunk):
        sel = opaque[start : start + chunk]
        px = flat[sel, :3].astype(np.float64)
        # argmin of ||px - pal||^2; the ||px||^2 term is constant per row
        dist = pal_sq[None, :] - 2.0 * (px @ pal_f.T)
        flat[sel, :3] = pal_i[np.argmin(dist, axis=1)]
        if progress_cb is not None:
            progress_cb(start + sel.size, opaque.size)
    return pil_to_qimage(Image.fromarray(arr, "RGBA"))


def _describe(img: QImage) -> str:
    return f"{img.width()}x{img.height()} depth={img.depth()}"


@dataclass
class State:
    """One undoable image state.

    States created by background removal also carry the pre-removal source
    image, the raw (unthresholded) mask and the threshold used, so the
    threshold slider can re-derive the cutout without re-running inference.
    method records which background-removal method produced the mask
    (a rembg model name or FLOOD_METHOD); flood-fill states carry the
    tolerance instead of a threshold and are re-runnable live from the
    source image.

    cropped / matched record that the state was produced by Crop and
    Resize / Match Colours — they drive the workflow-stage completion
    borders and stay correct across undo/redo (§2).
    """

    image: QImage
    source: QImage | None = None
    mask: QImage | None = None
    threshold: float | None = None
    method: str | None = None
    tolerance: int | None = None
    cropped: bool = False
    matched: bool = False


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


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Keychain Generator")
        self.resize(1000, 700)

        self._history: list[State] = []  # image states, newest last
        self._pos: int = -1  # index of the currently shown state
        self._worker: RembgWorker | FloodFillWorker | None = None
        # Cached rembg session, kept only while the model selection is unchanged
        self._session = None
        self._session_model: str | None = None
        self._syncing_slider = False  # guard: programmatic slider updates
        self._syncing_tolerance = False  # guard: programmatic tolerance updates
        # Color palette (RGB triples) for printer colors; app-level, not part
        # of the undo history. The palette may hold more colours than the
        # printer has toolheads (extra colours print on extra beds).
        self._palette: list[tuple[int, int, int]] = []
        self._processing = False  # busy flag for synchronous processing steps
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

        self.megapixels_spin = QDoubleSpinBox()
        self.megapixels_spin.setRange(0.01, 100.0)
        self.megapixels_spin.setSingleStep(0.1)
        self.megapixels_spin.setDecimals(2)
        self.megapixels_spin.setValue(DEFAULT_MEGAPIXELS)
        self.megapixels_spin.setSuffix(" MP")
        self.megapixels_spin.setEnabled(False)

        self.crop_resize_button = QPushButton("Crop and Resize")
        self.crop_resize_button.clicked.connect(self.crop_and_resize_to_megapixels)
        self.crop_resize_button.setEnabled(False)

        self.detect_count_spin = QSpinBox()
        self.detect_count_spin.setRange(1, 16)
        self.detect_count_spin.setValue(DEFAULT_DETECT_COLORS)
        self.detect_count_spin.setKeyboardTracking(False)
        self.detect_count_spin.setToolTip(
            "How many colours the Detect Colours button should find"
        )

        self.toolheads_spin = QSpinBox()
        self.toolheads_spin.setRange(1, 16)
        self.toolheads_spin.setValue(DEFAULT_TOOLHEADS)
        self.toolheads_spin.setKeyboardTracking(False)
        self.toolheads_spin.setToolTip(
            "Colours the printer can put on one bed; palette colours beyond "
            "this print on extra beds"
        )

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
        templates = sorted(PROJECT_ROOT.glob("ref/*.3mf"))
        for p in templates:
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

        # ---------- workflow stage groups (REQUIREMENTS §2) ----------
        # Stage 1 ends at Crop and Resize, stage 2 at Match Colours, stage
        # 3 at a successful Generate and Save; the group border turns
        # green when the stage is complete (_update_stages).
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
        stage1.addWidget(QLabel("Target size:"))
        stage1.addWidget(self.megapixels_spin)
        stage1.addWidget(self.crop_resize_button)

        self.stage2_box, stage2 = self._stage_group("Stage 2: Colours")
        stage2.addWidget(QLabel("Number of colours to autodetect:"))
        stage2.addWidget(self.detect_count_spin)
        stage2.addWidget(self.detect_button)
        stage2.addWidget(self.pick_button)
        stage2.addWidget(self.palette_title)
        stage2.addWidget(self.palette_list)
        stage2.addWidget(self.match_button)

        self.stage3_box, stage3 = self._stage_group("Stage 3: Generate and save")
        stage3.addWidget(QLabel("Printer toolheads:"))
        stage3.addWidget(self.toolheads_spin)
        stage3.addWidget(QLabel("Keychain height:"))
        stage3.addWidget(mm_row(self.height_spin, self.height_auto))
        stage3.addWidget(QLabel("Keychain width:"))
        stage3.addWidget(mm_row(self.width_spin, self.width_auto))
        stage3.addWidget(QLabel("Thickness:"))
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
        stage3.addWidget(QLabel("Template project:"))
        stage3.addWidget(self.template_combo)
        stage3.addWidget(self.generate_button)

        # Left column: stages 1-2; right column (right of the preview):
        # stage 3. Both columns sit in scroll areas so every control stays
        # reachable when the window is shorter than the panels need.
        left_column = QWidget()
        left_layout = QVBoxLayout(left_column)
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
        img = QImage(path)
        if img.isNull():
            logger.error("load: QImage could not decode %s", path)
            self.statusBar().showMessage(f"Could not load: {path}")
            return
        logger.info("load: %s (%s)", path, _describe(img))
        # Loading a new image restarts the history and the palette, and
        # resets every setting to its default (REQUIREMENTS.md §2)
        self._history = [State(image=img)]
        self._pos = 0
        self._set_palette([])
        self._reset_settings_to_defaults()
        self._update_ui()
        self.statusBar().showMessage(f"Loaded {path}")

    def _reset_settings_to_defaults(self) -> None:
        """Reset all user settings to defaults (called when a new image loads).

        Model, threshold, target size, detection/toolheads, keychain size,
        backing, key ring and template all go back to their initial values;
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

        # crop + resize target, colour detection, toolheads
        self.megapixels_spin.blockSignals(True)
        self.megapixels_spin.setValue(DEFAULT_MEGAPIXELS)
        self.megapixels_spin.blockSignals(False)
        self.detect_count_spin.setValue(DEFAULT_DETECT_COLORS)
        self.toolheads_spin.setValue(DEFAULT_TOOLHEADS)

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

        # backing off, default thickness
        self.backing_check.setChecked(False)  # _on_backing_toggled disables boxes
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
            State(
                image=image,
                source=source,
                mask=mask,
                threshold=threshold,
                method=FLOOD_METHOD if flood else self._worker.model_name,
                tolerance=tolerance,
                cropped=prev.cropped,
                matched=prev.matched,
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
        self._push_state(
            State(
                image=image,
                source=state.source,
                mask=state.mask,
                threshold=threshold,
                method=state.method,
                cropped=state.cropped,
                matched=state.matched,
            )
        )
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
            State(
                image=image,
                source=state.source,
                mask=mask,
                method=FLOOD_METHOD,
                tolerance=tolerance,
                cropped=state.cropped,
                matched=state.matched,
            )
        )
        self._update_ui()
        self.statusBar().showMessage(f"Flood fill tolerance set to {tolerance}")

    # ---------- Crop to subject + resize to megapixels ----------

    @Slot()
    def crop_and_resize_to_megapixels(self) -> None:
        if self._worker is not None or self._processing or self._pos < 0:
            logger.debug("crop_resize: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        state = self._history[self._pos]
        megapixels = self.megapixels_spin.value()
        logger.info(
            "crop_resize: %s + resize to %.2f MP on %s",
            "crop to mask" if state.mask is not None else "crop to alpha",
            megapixels,
            _describe(state.image),
        )
        self._begin_progress("Cropping and resizing... please wait")
        try:
            new_state, box, new_size = crop_and_resize(state, megapixels)
        except ValueError as exc:
            logger.error("crop_resize: %s", exc)
            self._end_progress()
            self.statusBar().showMessage(
                "Crop failed: nothing to crop to "
                "(mask empty at the current threshold / image fully transparent)"
            )
            return
        self._end_progress()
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
            f"to {new_size[0]}x{new_size[1]} ({megapixels:.2f} MP)"
        )

    # ---------- Color palette (toolhead colors) ----------

    @Slot()
    def detect_colors_action(self) -> None:
        if self._worker is not None or self._processing or self._pos < 0:
            logger.debug("detect_colors: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        k = self.detect_count_spin.value()
        image = self._history[self._pos].image
        logger.info("detect_colors: k=%d colours on %s", k, _describe(image))
        self._begin_progress("Detecting colours... please wait")
        try:
            colors = detect_colors(image, k)
        except ValueError as exc:
            logger.error("detect_colors: %s", exc)
            self._end_progress()
            self.statusBar().showMessage("Colour detection failed: image has no opaque pixels")
            return
        self._end_progress()
        logger.info(
            "detect_colors: palette = %s",
            ", ".join(f"#{r:02X}{g:02X}{b:02X}" for r, g, b in colors),
        )
        self._set_palette(colors)
        self.statusBar().showMessage(
            f"Detected {len(colors)} colours (now K-means) - add or remove to adjust"
        )

    @Slot(bool)
    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            self.preview.setCursor(Qt.CursorShape.CrossCursor)
            self.statusBar().showMessage("Click a colour in the image to add it to the palette")
        else:
            self.preview.unsetCursor()

    def _add_palette_color(self, rgb: tuple[int, int, int]) -> None:
        if rgb in self._palette:
            logger.debug("palette: %s already in palette", rgb)
            self.statusBar().showMessage("That colour is already in the palette")
            return
        self._palette.append(rgb)
        logger.info(
            "palette: added #%02X%02X%02X (%d color(s), %d toolhead(s))",
            rgb[0],
            rgb[1],
            rgb[2],
            len(self._palette),
            self.toolheads_spin.value(),
        )
        self._refresh_palette_ui()

    @Slot()
    def _remove_palette_color(self, index: int) -> None:
        if not (0 <= index < len(self._palette)):
            return
        rgb = self._palette.pop(index)
        logger.info(
            "palette: removed #%02X%02X%02X (%d color(s) left)",
            rgb[0],
            rgb[1],
            rgb[2],
            len(self._palette),
        )
        self._refresh_palette_ui()

    def _set_palette(self, colors: list[tuple[int, int, int]]) -> None:
        self._palette = list(colors)
        self._refresh_palette_ui()

    def _refresh_color_combo(self, combo: QComboBox) -> None:
        """Refill a palette-colour dropdown; the current selection (by RGB)
        is preserved when the palette changes."""
        prev_rgb = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for r, g, b in self._palette:
            pm = QPixmap(16, 16)
            pm.fill(QColor(r, g, b))
            combo.addItem(QIcon(pm), f"Colour {combo.count() + 1}", (r, g, b))
        idx = 0
        if isinstance(prev_rgb, tuple):
            for i, rgb in enumerate(self._palette):
                if rgb == prev_rgb:
                    idx = i
                    break
        if self._palette:
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _set_option_widgets_enabled(self) -> None:
        """Enable/disable backing/ring widgets per checkbox, palette, busy."""
        idle = self._worker is None and not self._processing and self._pos >= 0
        has_pal = bool(self._palette)
        self.backing_thickness_spin.setEnabled(self.backing_check.isChecked() and idle)
        self.backing_color_combo.setEnabled(
            self.backing_check.isChecked() and idle and has_pal
        )
        self.ring_od_spin.setEnabled(self.ring_check.isChecked() and idle)
        self.ring_id_spin.setEnabled(self.ring_check.isChecked() and idle)
        self.ring_color_combo.setEnabled(
            self.ring_check.isChecked() and idle and has_pal
        )
        self.reposition_button.setEnabled(self.ring_check.isChecked() and idle)

    def _refresh_palette_ui(self) -> None:
        # Rebuild the palette rows: swatch + hex + a cross button to remove
        while self.palette_layout.count():
            item = self.palette_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.palette_title.setText(
            f"Palette ({len(self._palette)}/{self.toolheads_spin.value()}):"
        )
        # keep the backing / ring colour dropdowns in sync with the palette
        self._refresh_color_combo(self.backing_color_combo)
        self._refresh_color_combo(self.ring_color_combo)
        self._set_option_widgets_enabled()
        # Match Colours is only meaningful with at least one palette color
        self.match_button.setEnabled(
            bool(self._palette)
            and self._pos >= 0
            and self._worker is None
            and not self._processing
        )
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
            remove_button.setText("\u2715")  # ✕
            remove_button.setToolTip("Remove this colour")
            remove_button.setAutoRaise(True)
            remove_button.clicked.connect(lambda _checked=False, idx=i: self._remove_palette_color(idx))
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

    def _begin_progress(self, message: str) -> None:
        """Show the indeterminate progress bar and block other actions."""
        self._processing = True
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.statusBar().showMessage(message)
        self._update_ui()
        QApplication.processEvents()

    def _end_progress(self) -> None:
        self._processing = False
        self.progress.setVisible(False)
        self._update_ui()

    @Slot()
    def match_colours(self) -> None:
        if self._worker is not None or self._processing or self._pos < 0:
            logger.debug("match_colours: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        if not self._palette:
            logger.debug("match_colours: palette empty")
            self.statusBar().showMessage("Palette is empty - detect or pick colours first")
            return
        image = self._history[self._pos].image
        prev_cropped = self._history[self._pos].cropped
        logger.info(
            "match_colours: %d palette colour(s) on %s",
            len(self._palette),
            _describe(image),
        )
        t0 = time.perf_counter()
        self._begin_progress("Matching colours... please wait")
        self.progress.setRange(0, 100)
        try:
            def _progress(done: int, total: int) -> None:
                self.progress.setValue(int(100 * done / total))
                QApplication.processEvents()

            matched = match_colors_image(image, self._palette, _progress)
        except ValueError as exc:
            logger.error("match_colours: %s", exc)
            self._end_progress()
            self.statusBar().showMessage("Colour matching failed: image has no visible pixels")
            return
        logger.info("match_colours: done in %.2fs", time.perf_counter() - t0)
        # New state has no source/mask: the image is now palette-quantized,
        # re-thresholding it would undo the match.
        self._push_state(State(image=matched, cropped=prev_cropped, matched=True))
        self._end_progress()
        self.statusBar().showMessage(
            f"Every colour matched to the closest of {len(self._palette)} palette colours"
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
        if self.ring_check.isChecked():
            self._show_current()  # ring overlay scale follows the size boxes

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
        if self._worker is not None or self._processing or self._pos < 0:
            logger.debug("generate_3mf: ignored (busy=%s, pos=%d)", self._worker is not None, self._pos)
            return
        if not self._palette:
            self.statusBar().showMessage("Palette is empty - detect or pick colours first")
            return
        template = self.template_combo.currentData()
        if template is None:
            self.statusBar().showMessage("No template project found in ref/")
            return
        output_dir = PROJECT_ROOT / "output"
        output_dir.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save 3MF",
            str(output_dir / "keychain.3mf"),
            "3MF project (*.3mf)",
        )
        if not path:
            logger.debug("generate_3mf: dialog cancelled")
            return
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
            if not isinstance(rgb, tuple) or rgb not in self._palette:
                self.statusBar().showMessage("Pick a ring colour from the palette")
                return
            ring = export3mf.RingOptions(
                od,
                inner,
                self._palette.index(rgb),
                self._ring_pos[0],
                self._ring_pos[1],
            )
        # backing options
        backing = None
        if self.backing_check.isChecked():
            rgb = self.backing_color_combo.currentData()
            if not isinstance(rgb, tuple) or rgb not in self._palette:
                self.statusBar().showMessage("Pick a backing colour from the palette")
                return
            backing = export3mf.BackingOptions(
                self.backing_thickness_spin.value(), self._palette.index(rgb)
            )

        toolheads = self.toolheads_spin.value()
        if len(self._palette) > toolheads:
            logger.info(
                "generate_3mf: palette (%d colours) > toolheads (%d): extra "
                "colours print on their own beds",
                len(self._palette),
                toolheads,
            )
        rgba = np.asarray(qimage_to_pil(self._history[self._pos].image))
        logger.info(
            "generate_3mf: %dx%d px image -> %.1fx%.1fx%.1f mm, toolheads=%d, "
            "ring=%s, backing=%s, template=%s -> %s",
            rgba.shape[1],
            rgba.shape[0],
            width_mm,
            height_mm,
            thickness_mm,
            toolheads,
            ring,
            backing,
            template,
            path,
        )
        t0 = time.perf_counter()
        self._begin_progress("Generating 3MF... please wait")
        self.progress.setRange(0, 100)
        try:
            def _progress(done: int, total: int, _stage: str) -> None:
                self.progress.setValue(10 + int(70 * done / max(1, total)))
                QApplication.processEvents()

            self.progress.setValue(5)
            model = export3mf.build_model(
                rgba,
                list(self._palette),
                width_mm,
                height_mm,
                thickness_mm,
                toolheads,
                ring=ring,
                backing=backing,
                progress_cb=_progress,
            )
            self.progress.setValue(85)
            QApplication.processEvents()
            export3mf.write_3mf(template, path, model, list(self._palette))
            self.progress.setValue(100)
        except (ValueError, RuntimeError) as exc:
            logger.error("generate_3mf: %s", exc)
            self._end_progress()
            self.statusBar().showMessage(f"3MF generation failed: {exc}")
            return
        logger.info("generate_3mf: saved in %.2fs", time.perf_counter() - t0)
        self._stage3_done = True  # stage 3 complete (green border)
        self._end_progress()
        self.statusBar().showMessage(
            f"Saved {Path(path).name} "
            f"({width_mm:.1f}x{height_mm:.1f}x{thickness_mm:.1f} mm, "
            f"{len(model.pieces)} bed(s), {model.part_count} parts, verified - "
            "open it in the slicer to preview)"
        )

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

    @Slot()
    def undo(self) -> None:
        if self._pos > 0:
            self._pos -= 1
            logger.debug("undo: pos=%d of %d", self._pos, len(self._history) - 1)
            self._update_ui()
            self.statusBar().showMessage(f"Undo (step {self._pos}/{MAX_HISTORY} back)")

    @Slot()
    def redo(self) -> None:
        if self._pos < len(self._history) - 1:
            self._pos += 1
            logger.debug("redo: pos=%d of %d", self._pos, len(self._history) - 1)
            self._update_ui()
            self.statusBar().showMessage("Redo")

    # ---------- Preview ----------

    def _update_ui(self) -> None:
        idle = self._worker is None and not self._processing
        self._update_stages()
        self.undo_action.setEnabled(self._pos > 0 and idle)
        self.redo_action.setEnabled(self._pos < len(self._history) - 1 and idle)
        self.load_button.setEnabled(idle)
        self.remove_bg_button.setEnabled(self._pos >= 0 and idle)
        self.model_combo.setEnabled(idle)

        state = self._history[self._pos] if self._pos >= 0 else None
        has_mask = state is not None and state.mask is not None
        flood_state = state is not None and state.method == FLOOD_METHOD
        # Each slider only acts on states produced by its own method
        self.threshold_slider.setEnabled(has_mask and not flood_state)
        self.tolerance_slider.setEnabled(has_mask and flood_state)
        # Crop+resize works before rembg too: the crop box then comes from
        # the image's own transparency (PNG alpha) or the full frame.
        self.megapixels_spin.setEnabled(self._pos >= 0 and idle)
        self.crop_resize_button.setEnabled(self._pos >= 0 and idle)

        color_enabled = self._pos >= 0 and idle
        if not color_enabled and self.pick_button.isChecked():
            self.pick_button.setChecked(False)  # disarms the cross cursor too
        if not color_enabled and self.reposition_button.isChecked():
            self.reposition_button.setChecked(False)  # disarms ring dragging
        self.detect_count_spin.setEnabled(color_enabled)
        self.toolheads_spin.setEnabled(color_enabled)
        self.detect_button.setEnabled(color_enabled)
        self.pick_button.setEnabled(color_enabled)
        self.match_button.setEnabled(color_enabled and bool(self._palette))

        self.backing_check.setEnabled(color_enabled)
        self.ring_check.setEnabled(color_enabled)
        self._set_option_widgets_enabled()

        self.height_spin.setEnabled(not self.height_auto.isChecked() and color_enabled)
        self.width_spin.setEnabled(not self.width_auto.isChecked() and color_enabled)
        self.thickness_spin.setEnabled(color_enabled)
        self.template_combo.setEnabled(color_enabled)
        self.generate_button.setEnabled(
            color_enabled and bool(self._palette) and self.template_combo.count() > 0
        )
        self._recompute_dimensions()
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
