"""Top-view thumbnails embedded in the 3MF project."""

from __future__ import annotations

import logging
import io
import re

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import COARSE_BLOCK_PX
from .export_types import KeychainModel


# ---------------- thumbnails ----------------

THUMB_MAX_PX = 512  # longest side of the top-view render
THUMB_MARGIN = 0.06  # fraction of the thumbnail left empty on each side
# colour thumbnails Orca stores in the project (pick_N.png is an object-id
# map and is left alone)
_THUMB_RE = re.compile(
    r"^(Metadata/(plate|plate_no_light|top)_\d+(_small)?\.png"
    r"|Auxiliaries/\.thumbnails/.*\.png)$"
)


def _render_top_view(
    labels: np.ndarray,
    palette,
    main_idx: list[int],
    size_px: tuple[int, int],
    width_mm: float,
    height_mm: float,
    ring_info,
) -> np.ndarray:
    """Top-down RGBA render of the main bed: the prepared colour labels (the
    backing silhouette is the same footprint, hidden under them) plus the key
    ring, transparent elsewhere. Longest side THUMB_MAX_PX pixels."""
    w_px, h_px = size_px
    x0, y0, x1, y1 = 0.0, 0.0, width_mm, height_mm
    if ring_info is not None:
        ring, _rgb = ring_info
        cx, cy, r = ring.fx * width_mm, ring.fy * height_mm, ring.outer_d_mm / 2.0
        x0, y0 = min(x0, cx - r), min(y0, cy - r)
        x1, y1 = max(x1, cx + r), max(y1, cy + r)
    scale = THUMB_MAX_PX / max(x1 - x0, y1 - y0)
    cw, ch = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if ring_info is not None:
        ring, rgb = ring_info
        cx = (ring.fx * width_mm - x0) * scale
        cy = (ring.fy * height_mm - y0) * scale
        mask = Image.new("L", (cw, ch), 0)
        d = ImageDraw.Draw(mask)
        ro, ri = ring.outer_d_mm / 2.0 * scale, ring.inner_d_mm / 2.0 * scale
        d.ellipse((cx - ro, cy - ro, cx + ro, cy + ro), fill=255)
        d.ellipse((cx - ri, cy - ri, cx + ri, cy + ri), fill=0)
        canvas.paste(Image.new("RGBA", (cw, ch), (*rgb, 255)), mask=mask)
    cells_h = -(-h_px // COARSE_BLOCK_PX)
    cells_w = -(-w_px // COARSE_BLOCK_PX)
    lab = labels[:cells_h, :cells_w]
    lut = np.zeros((len(palette) + 1, 4), np.uint8)
    for i in main_idx:
        lut[i + 1] = (*palette[i], 255)
    art = Image.fromarray(lut[lab.astype(np.int64) + 1], "RGBA")
    aw, ah = max(1, round(width_mm * scale)), max(1, round(height_mm * scale))
    art = art.resize((aw, ah), Image.Resampling.NEAREST)
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    layer.paste(art, (round(-x0 * scale), round(-y0 * scale)))
    return np.asarray(Image.alpha_composite(canvas, layer))


def _fit_thumbnail(top: np.ndarray, size: tuple[int, int]) -> bytes:
    """PNG bytes of the top view fitted into a transparent canvas of
    ``size`` = (w, h) with a small margin."""
    w, h = size
    img = Image.fromarray(top, "RGBA")
    k = min(w * (1 - 2 * THUMB_MARGIN) / img.width, h * (1 - 2 * THUMB_MARGIN) / img.height)
    tw, th = max(1, round(img.width * k)), max(1, round(img.height * k))
    img = img.resize((tw, th), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(img, ((w - tw) // 2, (h - th) // 2))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def _thumbnail_replacements(payload: dict, model: KeychainModel) -> dict[str, bytes]:
    """New bytes for every colour thumbnail the template carries, each at
    the pixel size of the image it replaces."""
    out: dict[str, bytes] = {}
    if model.thumbnail is None:
        return out
    for name, data in payload.items():
        if not _THUMB_RE.match(name):
            continue
        try:
            size = Image.open(io.BytesIO(data)).size
        except Exception:
            logger.warning("export3mf: thumbnail %s is not a readable image, kept", name)
            continue
        out[name] = _fit_thumbnail(model.thumbnail, size)
    return out
