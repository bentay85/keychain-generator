"""Pure image helpers (no widgets): QImage/PIL/numpy conversion, background
mask compositing, flood fill, crop + physical-resolution resize, colour
detection / matching and the undoable image `State`.

Kept free of any QWidget so tests and background workers can use it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from PySide6.QtGui import QImage

logger = logging.getLogger("keychain_generator.imaging")

DEFAULT_THRESHOLD = 0.5  # mask confidence 0.0-1.0 used to binarize the mask
MAX_DETECT_SAMPLES = 20_000  # pixel subsample cap for K-means (low-RAM box)
# Physical resolution: one image pixel = nozzle diameter / px_per_nozzle mm.
# The user-facing "Detail" setting is px_per_nozzle (default 15).
DEFAULT_PX_PER_NOZZLE = 15
MAX_RESIZE_MEGAPIXELS = 6.0  # cap on the resized image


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


def subject_box(state: State) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of the subject Crop and Resize crops to.

    Before background removal (no mask on the state) this is the bounding
    box of the image's own opaque pixels (the transparency a PNG may already
    carry; a fully opaque image gives the full frame). After background
    removal it is the bounding box of the mask pixels at the state's current
    confidence threshold. Raises ValueError if there is nothing to crop to.
    """
    if state.mask is not None:
        conf = qimage_to_grayscale(state.mask)
        fg = conf >= (state.threshold or DEFAULT_THRESHOLD) * 255.0
    else:
        fg = np.asarray(qimage_to_pil(state.image))[..., 3] > 0
    ys, xs = np.nonzero(fg)
    if ys.size == 0:
        raise ValueError("image has no opaque pixels to crop to")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def pixels_per_mm(
    nozzle_mm: float, px_per_nozzle: int = DEFAULT_PX_PER_NOZZLE
) -> float:
    """Image pixels per mm so that one pixel = nozzle / px_per_nozzle."""
    return px_per_nozzle / max(nozzle_mm, 1e-6)


def resize_target(
    crop_w: int,
    crop_h: int,
    width_mm: float,
    height_mm: float,
    nozzle_mm: float,
    px_per_nozzle: int = DEFAULT_PX_PER_NOZZLE,
) -> tuple[tuple[int, int], float, bool]:
    """Pixel size a keychain of width_mm x height_mm needs.

    Returns ((w, h), effective_px_per_mm, capped). The size is
    (width_mm, height_mm) * pixels-per-mm with the crop's aspect preserved
    (the longer-fitting side is taken from the mm size, the other follows the
    crop aspect); the total is capped at MAX_RESIZE_MEGAPIXELS by scaling
    down uniformly. Upscaling is allowed.
    """
    ppm = pixels_per_mm(nozzle_mm, px_per_nozzle)
    w = max(1.0, width_mm * ppm)
    h = max(1.0, height_mm * ppm)
    # keep the crop's aspect exactly (the mm size already follows it when a
    # side is "auto", but a fixed width AND height need not)
    aspect = crop_w / crop_h
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    capped = False
    limit = MAX_RESIZE_MEGAPIXELS * 1_000_000
    if w * h > limit:
        f = (limit / (w * h)) ** 0.5
        w *= f
        h *= f
        capped = True
        ppm *= f
    return (max(1, round(w)), max(1, round(h))), ppm, capped


def crop_and_resize(
    state: State,
    target_size: tuple[int, int],
    box: tuple[int, int, int, int] | None = None,
) -> tuple[State, tuple[int, int, int, int], tuple[int, int]]:
    """Crop the state to its subject's bounding box, then resize to
    ``target_size`` = (width, height) in pixels (computed by the caller from
    the keychain size and the nozzle diameter, see resize_target).

    The crop box comes from subject_box (image alpha before background
    removal, the mask at the state's threshold after it); pass ``box`` to
    reuse one already computed. Cropping/resizing are applied to the
    displayed image, the pre-removal source and the raw mask alike, so the
    new state stays threshold-editable. The palette and stage flags carry
    over; the result is marked cropped.

    Returns (new_state, crop_box, new_size) with crop_box = (x, y, w, h).
    Raises ValueError if there are no opaque pixels to crop to.
    """
    if box is None:
        box = subject_box(state)
    x0, y0, bw, bh = box
    bbox = (x0, y0, x0 + bw, y0 + bh)  # (left, upper, right, lower) for PIL
    conf = qimage_to_grayscale(state.mask) if state.mask is not None else None

    img_pil = qimage_to_pil(state.image).crop(bbox)
    src_pil = qimage_to_pil(state.source).crop(bbox) if state.source is not None else None
    mask_pil = Image.fromarray(conf, "L").crop(bbox) if conf is not None else None
    # The image's own alpha, kept before the RGB conversion (used pre-rembg).
    alpha_pil = img_pil.getchannel("A")

    new_size = (max(1, int(target_size[0])), max(1, int(target_size[1])))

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
        palette=state.palette,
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



def labels_to_qimage(
    labels: np.ndarray,
    palette: list[tuple[int, int, int]],
    size_px: tuple[int, int],
    cell_px: int = 2,
) -> QImage:
    """Render a (possibly coarsened) label grid as an image of size_px =
    (width, height): palette colours, transparent where the label is -1."""
    lut = np.vstack([np.zeros((1, 4), np.uint8)] + [
        np.array([r, g, b, 255], np.uint8) for r, g, b in palette
    ])
    rgba = lut[labels.astype(np.int64) + 1]
    if cell_px > 1:
        rgba = np.repeat(np.repeat(rgba, cell_px, axis=0), cell_px, axis=1)
    w, h = size_px
    rgba = np.ascontiguousarray(rgba[:h, :w])
    return pil_to_qimage(Image.fromarray(rgba, "RGBA"))


def palette_pixel_counts(
    image: QImage, palette: list[tuple[int, int, int]]
) -> list[int]:
    """Opaque pixels per palette colour (exact RGB match)."""
    arr = np.asarray(qimage_to_pil(image))
    opaque = arr[..., 3] > 0
    return [
        int(np.count_nonzero(opaque & (arr[..., :3] == np.array(c, np.uint8)).all(-1)))
        for c in palette
    ]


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
    Resize / Match Colours - they drive the workflow-stage completion
    borders and the staged lockout, and stay correct across undo/redo.
    palette is the colour palette (RGB triples) belonging to this image, so
    undo/redo restores both together.
    """

    image: QImage
    source: QImage | None = None
    mask: QImage | None = None
    threshold: float | None = None
    method: str | None = None
    tolerance: int | None = None
    cropped: bool = False
    matched: bool = False
    palette: tuple[tuple[int, int, int], ...] = ()
