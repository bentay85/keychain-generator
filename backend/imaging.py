"""Pure image helpers: background mask compositing, flood fill,
crop + physical-resolution resize, colour detection / matching and the
undoable image `State`.

Images are numpy arrays: RGBA uint8 (H, W, 4) for pictures and uint8 (H, W)
for masks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
from skimage.measure import label as cc_label

from .export_labels import OPAQUE_ALPHA

logger = logging.getLogger("keychain_generator.imaging")

RESIZE_SPECK_SHARE = 0.0005
# A hole in the cut-out is a mistake of the model when it is this small a share
# of the subject and the model was not sure of it (0-255). In real pictures the
# mistakes were up to 0.055 % and 33 or more, gaps beside arms from 0.13 % and
# up to 20.
HOLE_SHARE = 0.001
HOLE_DOUBT = 26
SPECK_SHARE = 0.005  # parts below this share of the largest are crumbs
DEFAULT_THRESHOLD = 0.5  # mask confidence 0.0-1.0 used to binarize the mask
MAX_DETECT_PIXELS = 1_000_000  # colour detection skips pixels above this
FLAT_SPREAD = 16  # largest difference between neighbours in a flat area
SHADE_STEP = 12  # colours this close count as one shade
# Physical resolution: one image pixel = nozzle diameter / px_per_nozzle mm.
# The user-facing "Detail" setting is px_per_nozzle (default 15).
DEFAULT_PX_PER_NOZZLE = 15
MAX_RESIZE_MEGAPIXELS = 6.0  # cap on the resized image


def array_to_pil(arr: np.ndarray) -> Image.Image:
    """RGBA (H, W, 4) or gray (H, W) uint8 array -> PIL image."""
    return Image.fromarray(arr, "RGBA" if arr.ndim == 3 else "L")


def pil_to_array(img: Image.Image) -> np.ndarray:
    """PIL image -> writable RGBA uint8 array."""
    return np.array(img.convert("RGBA"), dtype=np.uint8)


def mask_to_array(mask: Image.Image) -> np.ndarray:
    """PIL image -> writable uint8 (H, W) mask array."""
    return np.array(mask.convert("L"), dtype=np.uint8)


def apply_threshold(source: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray:
    """Composite the source image with a hard-cut alpha from the raw mask.

    Pixels whose mask confidence (0-255) is >= threshold * 255 become opaque,
    everything else becomes fully transparent. Returns a new array.
    """
    arr = source.copy()
    conf = mask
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
    arr[..., 3] = np.where(conf >= threshold * 255.0, 255, 0).astype(np.uint8)
    return arr


def flood_fill_mask(source: np.ndarray, tolerance: int) -> np.ndarray:
    """Model-free background mask by flood fill from the four corners.

    The four corner pixels' colours seed the fill: a pixel counts as
    candidate background when its Euclidean RGB distance to the nearest
    corner colour is within the tolerance (slider 0-100 -> 0-100 % of the
    RGB cube diagonal). Background = candidate pixels connected to any
    corner (8-connectivity); a subject that touches a corner is untouched
    because its colour is far from the corner colour. Returns a binary
    mask: 255 keep, 0 remove.
    """
    arr = source[:, :, :3].astype(np.int32)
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
    lab = cc_label(d2 <= limit_sq, connectivity=2)  # 8-connectivity
    corner_ids = {
        int(lab[0, 0]),
        int(lab[0, w - 1]),
        int(lab[h - 1, 0]),
        int(lab[h - 1, w - 1]),
    } - {0}
    if corner_ids:
        background = np.isin(lab, list(corner_ids))
        return np.where(background, 0, 255).astype(np.uint8)
    logger.debug("flood_fill: no corner within tolerance %d", tolerance)
    return np.full((h, w), 255, dtype=np.uint8)


def count_parts(keep: np.ndarray) -> int:
    """Number of separate parts in a boolean cut-out."""
    return int(cc_label(keep, connectivity=1, return_num=True)[1])


def main_part(keep: np.ndarray, min_share: float = 1.0) -> np.ndarray:
    """The cut-out with only its largest part, or with every part of at least
    ``min_share`` times the size of the largest."""
    comp, n = cc_label(keep, connectivity=1, return_num=True)
    if n < 2:
        return keep
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0
    wanted = sizes >= min_share * sizes.max()
    wanted[0] = False
    if min_share >= 1.0:  # a tie: still only one
        wanted[:] = False
        wanted[sizes.argmax()] = True
    return wanted[comp]


def paint_line(
    plane: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    radius: float,
    value: int,
) -> None:
    """Draw a round-ended line (x, y in pixels) into a 2D array, in place."""
    h, w = plane.shape
    radius = max(radius, 0.5)
    (ax, ay), (bx, by) = start, end
    x0, x1 = max(0, int(min(ax, bx) - radius)), min(w, int(max(ax, bx) + radius) + 2)
    y0, y1 = max(0, int(min(ay, by) - radius)), min(h, int(max(ay, by) + radius) + 2)
    if x0 >= x1 or y0 >= y1:
        return
    x = np.arange(x0, x1) + 0.5 - ax
    y = (np.arange(y0, y1) + 0.5 - ay)[:, None]
    dx, dy = bx - ax, by - ay
    size = dx * dx + dy * dy
    t = np.clip((x * dx + y * dy) / size, 0.0, 1.0) if size > 0 else 0.0
    near = (x - t * dx) ** 2 + (y - t * dy) ** 2 <= radius * radius
    plane[y0:y1, x0:x1][near] = value


def drop_specks(mask: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """The mask without the crumbs a model leaves around the subject."""
    keep = mask >= threshold * 255.0
    crumbs = keep & ~main_part(keep, SPECK_SHARE)
    return np.where(crumbs, 0, mask).astype(np.uint8) if crumbs.any() else mask


def fill_holes(source: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray:
    """The mask with the small holes closed that the model was unsure of
    (HOLE_SHARE, HOLE_DOUBT). What was erased by hand has no doubt and stays
    open, and so does what the picture has no colour for."""
    keep = mask >= threshold * 255.0
    comp, n = cc_label(~keep, connectivity=1, return_num=True)
    if n == 0:
        return mask
    flat = comp.ravel()
    sizes = np.bincount(flat, minlength=n + 1)
    fill = sizes <= HOLE_SHARE * keep.sum()
    fill &= np.bincount(flat, mask.ravel(), n + 1) >= HOLE_DOUBT * sizes
    fill[np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]])] = False
    fill[comp[source[..., 3] < OPAQUE_ALPHA]] = False
    fill[0] = False
    return np.where(fill[comp], 255, mask).astype(np.uint8) if fill.any() else mask


def rotate_state(state: State, turns: int) -> State:
    """The picture turned by quarter turns (counter-clockwise). It has to be
    cropped and matched again."""
    def turn(a):
        return None if a is None else np.ascontiguousarray(np.rot90(a, turns))

    return replace(
        state,
        image=turn(state.base_image),
        source=turn(state.source),
        mask=turn(state.mask),
        unfilled=turn(state.unfilled),
        original=turn(state.original),
        # (a view: the full size is large, and only read when cropping)
        sharp=None if state.sharp is None else np.rot90(state.sharp, turns),
        full=None,
        box=None,
        cropped=False,
        matched=False,
        prematch=None,
    )


def flatten(image: np.ndarray) -> np.ndarray:
    """The picture on white, without transparency."""
    a = image[..., 3:].astype(np.uint16)
    rgb = (image[..., :3] * a + 255 * (255 - a) + 127) // 255
    return np.dstack([rgb.astype(np.uint8), np.full(image.shape[:2], 255, np.uint8)])


def subject_box(state: State) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of the subject Crop and Resize crops to.

    Before background removal (no mask on the state) this is the bounding
    box of the image's own opaque pixels (the transparency a PNG may already
    carry; a fully opaque image gives the full frame). After background
    removal it is the bounding box of the mask pixels at the state's current
    confidence threshold. Raises ValueError if there is nothing to crop to.
    """
    if state.mask is not None:
        conf = state.mask
        fg = conf >= (DEFAULT_THRESHOLD if state.threshold is None else state.threshold) * 255.0
    else:
        fg = state.image[..., 3] >= OPAQUE_ALPHA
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


def aspect_mismatch(
    img_w: int, img_h: int, width_mm: float, height_mm: float, tolerance: float = 0.02
) -> bool:
    """True when a width_mm x height_mm keychain has a different aspect ratio
    than the image (by more than ``tolerance``): the export scales x and y
    separately, so the artwork would be stretched."""
    if img_w <= 0 or img_h <= 0 or width_mm <= 0 or height_mm <= 0:
        return False
    return abs((width_mm / height_mm) / (img_w / img_h) - 1.0) > tolerance


def _colours(state: State, box, cut: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The colours inside the crop box at a new size (RGB), taken from the
    picture as it was loaded. What was cut away is left out, so the old
    background does not bleed into the edge (Pillow weights RGBA by alpha)."""
    x, y, w, h = box
    base = state.base_image
    if state.sharp is None:
        img = Image.fromarray(np.ascontiguousarray(base[y : y + h, x : x + w, :3]), "RGB")
        area = 0.0, 0.0, float(w), float(h)
    else:
        fx, fy = state.sharp.shape[1] / base.shape[1], state.sharp.shape[0] / base.shape[0]
        left, top = int(x * fx), int(y * fy)
        img = Image.fromarray(np.ascontiguousarray(
            state.sharp[top : int(np.ceil((y + h) * fy)), left : int(np.ceil((x + w) * fx))]
        ), "RGB")
        area = x * fx - left, y * fy - top, (x + w) * fx - left, (y + h) * fy - top
        n = int(min((area[2] - area[0]) / size[0], (area[3] - area[1]) / size[1]) // 2)
        if n > 1:  # much larger than needed: a quick first step
            img = img.reduce(n)
            area = tuple(v / n for v in area)
        area = (*area[:2], min(area[2], img.width), min(area[3], img.height))
    out = np.array(img.resize(size, Image.Resampling.LANCZOS, box=area))
    if not cut.all():
        alpha = Image.fromarray(cut.astype(np.uint8) * 255, "L")
        if alpha.size != img.size:
            alpha = alpha.resize(img.size, Image.Resampling.BILINEAR).point(lambda v: 255 * (v >= 128))
        img.putalpha(alpha)
        weighted = np.asarray(img.resize(size, Image.Resampling.LANCZOS, box=area))
        inside = weighted[..., 3] >= 40
        out[inside] = weighted[inside][:, :3]
    return out


def crop_and_resize(
    state: State,
    target_size: tuple[int, int],
    box: tuple[int, int, int, int] | None = None,
) -> tuple[State, tuple[int, int, int, int], tuple[int, int]]:
    """Crop the state to its subject's bounding box, then resize to
    ``target_size`` = (width, height) in pixels (computed by the caller from
    the keychain size and the nozzle diameter, see resize_target).

    The crop box comes from subject_box; pass ``box`` to reuse one already
    computed. The new state keeps the one it was made from in ``full``: the
    cut-out is edited there, and the next crop starts there again, so nothing
    is ever resized twice. The palette carries over, ``matched`` does not:
    resizing blends colours, so Match Colours has to be run again.

    Returns (new_state, crop_box, new_size) with crop_box = (x, y, w, h).
    Raises ValueError if there are no opaque pixels to crop to.
    """
    if box is None:
        box = subject_box(state)
    x, y, w, h = box
    size = (max(1, int(target_size[0])), max(1, int(target_size[1])))
    if state.mask is not None:
        soft = state.mask
        limit = (DEFAULT_THRESHOLD if state.threshold is None else state.threshold) * 255.0
    else:  # the image's own transparency, if it has any
        soft, limit = state.base_image[..., 3], OPAQUE_ALPHA
    soft = np.ascontiguousarray(soft[y : y + h, x : x + w])
    solid = np.asarray(array_to_pil(soft).resize(size, Image.Resampling.LANCZOS)) >= limit
    # resampling a soft mask leaves specks around the subject
    solid = main_part(solid, RESIZE_SPECK_SHARE)
    rgba = np.dstack([
        _colours(state, box, soft >= limit, size), np.where(solid, 255, 0).astype(np.uint8)
    ])
    return State(image=rgba, cropped=True, palette=state.palette, full=state, box=box), box, size


def detect_colors(image: np.ndarray, k: int) -> list[tuple[int, int, int]]:
    """Find the k main colours of the visible part of an image.

    K-means in Lab colour space (scikit-learn, k-means++). To get the colours
    of the drawing and not blends of them:
    - only flat areas count, not the mixed pixels along edges;
    - an area counts by the square root of its size, so small but distinct
      colours (eyes, outlines) are not swallowed by large ones;
    - each result is the most common real colour of its group, not the average
      (an average turns black and white into brown and cream).
    Returns RGB triples, the largest group first. Raises ValueError if the
    image has no opaque pixels.
    """
    from scipy.ndimage import maximum_filter, minimum_filter
    from sklearn.cluster import KMeans
    from skimage.color import rgb2lab

    t0 = time.perf_counter()
    step = max(1, int((image.shape[0] * image.shape[1] / MAX_DETECT_PIXELS) ** 0.5))
    image = image[::step, ::step]
    rgb, opaque = image[..., :3], image[..., 3] >= OPAQUE_ALPHA
    if not opaque.any():
        raise ValueError("image has no opaque pixels")
    spread = maximum_filter(rgb, (3, 3, 1)).astype(np.int16) - minimum_filter(rgb, (3, 3, 1))
    flat = opaque & (spread.max(-1) < FLAT_SPREAD) & minimum_filter(opaque, 3)

    def shades(where: np.ndarray, least: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean colour and pixel count of every coarse shade in use."""
        px = rgb[where].astype(np.int64)
        q = px // SHADE_STEP
        _, inv, n = np.unique(
            q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2], return_inverse=True, return_counts=True
        )
        inv = inv.ravel()
        mean = np.stack([np.bincount(inv, px[:, c]) / n for c in range(3)], axis=1)
        return mean[n >= least], n[n >= least]

    mean, n = shades(flat, max(4, int(0.0005 * flat.sum()))) if flat.any() else ([], [])
    if len(n) < k:  # photos and tiny images have few flat areas
        mean, n = shades(opaque, 1)
    k = min(k, len(n))
    lab = rgb2lab(mean[None] / 255.0)[0]
    groups = KMeans(n_clusters=k, init="k-means++", n_init=5, random_state=0).fit(
        lab, sample_weight=np.sqrt(n)
    ).labels_
    found = []
    for g in range(k):
        members = np.flatnonzero(groups == g)
        if members.size:
            best = members[np.argmax(n[members])]
            found.append((int(n[members].sum()), tuple(int(round(v)) for v in mean[best])))
    logger.info("kmeans: k=%d on %d shades in %.2fs", k, len(n), time.perf_counter() - t0)
    found.sort(key=lambda f: -f[0])
    return [colour for _, colour in found]


def match_colors_image(
    image: np.ndarray,
    palette: list[tuple[int, int, int]],
    progress_cb=None,
) -> np.ndarray:
    """Replace every opaque pixel's color with the nearest palette color.

    The nearest in Lab colour space, so the one that looks closest (in RGB a
    red hat can be nearer to skin). Processed in chunks so peak memory stays
    small; progress_cb(done, total) is called per chunk.
    Transparent pixels are left untouched.

    Raises ValueError if the image has no opaque pixels.
    """
    from skimage.color import rgb2lab

    arr = image.copy()  # writable copy
    flat = arr.reshape(-1, 4)
    opaque = np.nonzero(flat[:, 3] >= OPAQUE_ALPHA)[0]
    if opaque.size == 0:
        raise ValueError("image has no opaque pixels")

    pal_i = np.clip(np.array(palette, dtype=np.int32), 0, 255).astype(np.uint8)
    pal_lab = rgb2lab(pal_i[None] / 255.0)[0]
    pal_sq = (pal_lab * pal_lab).sum(axis=1)

    chunk = 65_536
    for start in range(0, opaque.size, chunk):
        sel = opaque[start : start + chunk]
        px = rgb2lab(flat[sel, :3][None] / 255.0)[0]
        # argmin of ||px - pal||^2; the ||px||^2 term is constant per row
        dist = pal_sq[None, :] - 2.0 * (px @ pal_lab.T)
        flat[sel, :3] = pal_i[np.argmin(dist, axis=1)]
        if progress_cb is not None:
            progress_cb(start + sel.size, opaque.size)
    return arr


def describe(img: np.ndarray) -> str:
    return f"{img.shape[1]}x{img.shape[0]}"


def labels_to_rgba(
    labels: np.ndarray,
    palette: list[tuple[int, int, int]],
    size_px: tuple[int, int],
    cell_px: int = 2,
) -> np.ndarray:
    """Render a (possibly coarsened) label grid as an image of size_px =
    (width, height): palette colours, transparent where the label is -1."""
    lut = np.vstack([np.zeros((1, 4), np.uint8)] + [
        np.array([r, g, b, 255], np.uint8) for r, g, b in palette
    ])
    rgba = lut[labels.astype(np.int64) + 1]
    if cell_px > 1:
        rgba = np.repeat(np.repeat(rgba, cell_px, axis=0), cell_px, axis=1)
    w, h = size_px
    return np.ascontiguousarray(rgba[:h, :w])


def palette_pixel_counts(
    image: np.ndarray, palette: list[tuple[int, int, int]]
) -> list[int]:
    """Opaque pixels per palette colour (exact RGB match)."""
    arr = image
    opaque = arr[..., 3] >= OPAQUE_ALPHA
    return [
        int(np.count_nonzero(opaque & (arr[..., :3] == np.array(c, np.uint8)).all(-1)))
        for c in palette
    ]


@dataclass(eq=False)
class State:
    """One undoable image state.

    States created by background removal also carry the pre-removal source
    image, the raw (unthresholded) mask and the threshold used, so the
    threshold slider can re-derive the cutout without re-running inference.
    method records which background-removal method produced the mask
    (an AI model name or FLOOD_METHOD); flood-fill states carry the
    tolerance instead of a threshold and are re-runnable live from the
    source image.

    cropped / matched record that the state was produced by Crop and
    Resize / Match Colours - they drive the workflow-stage completion
    borders and the staged lockout, and stay correct across undo/redo.
    palette is the colour palette (RGB triples) belonging to this image, so
    undo/redo restores both together.
    """

    image: np.ndarray
    source: np.ndarray | None = None
    mask: np.ndarray | None = None
    # the mask before its small holes were filled; None: they are not filled
    unfilled: np.ndarray | None = None
    threshold: float | None = None
    method: str | None = None
    tolerance: int | None = None
    cropped: bool = False
    matched: bool = False
    palette: tuple[tuple[int, int, int], ...] = ()
    # the picture as it was before Match Colours: matching always starts from
    # it, so re-matching after a palette edit never re-quantises an already
    # quantised image
    prematch: np.ndarray | None = None
    # the loaded picture, kept only when it has transparency of its own, so
    # the user can switch between that and removing the background
    original: np.ndarray | None = None
    # the colours in the size that the file has (RGB), if that is larger
    sharp: np.ndarray | None = None
    # once cropped: the state before that, and what was cropped (x, y, w, h)
    full: State | None = None
    box: tuple[int, int, int, int] | None = None

    @property
    def cut(self) -> State:
        """The state that the cut-out is edited on: never cropped or resized."""
        return self if self.full is None else self.full

    def arrays(self) -> list[np.ndarray]:
        """Every picture that it holds on to."""
        own = [v for v in vars(self).values() if isinstance(v, np.ndarray)]
        return own if self.full is None else own + self.full.arrays()

    @property
    def base_image(self) -> np.ndarray:
        """The picture later steps start from: the pre-match image when this
        state was colour-matched, else the image itself."""
        return self.prematch if self.prematch is not None else self.image
