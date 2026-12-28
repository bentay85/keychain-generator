"""Top-view thumbnails embedded in the 3MF project."""

from __future__ import annotations

import logging
import io
import re

import numpy as np
from PIL import Image, ImageDraw

from .export_constants import COARSE_BLOCK_PX
from .export_types import KeychainModel

logger = logging.getLogger("keychain_generator.export3mf")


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
    size_px: tuple[int, int],
    width_mm: float,
    height_mm: float,
    tab_poly,
    tab_rgb,
    hole=None,
) -> np.ndarray:
    """Top-down RGBA render: the prepared colour labels (the
    backing silhouette is the same footprint, hidden under them) plus the
    key ring tab (mm, centred on the image, y up), transparent elsewhere. Longest side THUMB_MAX_PX pixels."""
    w_px, h_px = size_px
    x0, y0, x1, y1 = 0.0, 0.0, width_mm, height_mm
    if tab_poly is not None:
        bx0, by0, bx1, by1 = tab_poly.bounds
        x0, x1 = min(x0, bx0 + width_mm / 2), max(x1, bx1 + width_mm / 2)
        y0, y1 = min(y0, height_mm / 2 - by1), max(y1, height_mm / 2 - by0)
    scale = THUMB_MAX_PX / max(x1 - x0, y1 - y0)
    cw, ch = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if tab_poly is not None:
        mask = Image.new("L", (cw, ch), 0)
        d = ImageDraw.Draw(mask)
        for ring, fill in ((tab_poly.exterior, 255), *((r, 0) for r in tab_poly.interiors)):
            d.polygon(
                [((x + width_mm / 2 - x0) * scale, (height_mm / 2 - y - y0) * scale)
                 for x, y in ring.coords],
                fill=fill,
            )
        canvas.paste(Image.new("RGBA", (cw, ch), (*tab_rgb, 255)), mask=mask)
    cells_h = -(-h_px // COARSE_BLOCK_PX)
    cells_w = -(-w_px // COARSE_BLOCK_PX)
    lab = labels[:cells_h, :cells_w]
    lut = np.zeros((len(palette) + 1, 4), np.uint8)
    for i, colour in enumerate(palette):
        lut[i + 1] = (*colour, 255)
    art = Image.fromarray(lut[lab.astype(np.int64) + 1], "RGBA")
    aw, ah = max(1, round(width_mm * scale)), max(1, round(height_mm * scale))
    art = art.resize((aw, ah), Image.Resampling.NEAREST)
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    layer.paste(art, (round(-x0 * scale), round(-y0 * scale)))
    out = Image.alpha_composite(canvas, layer)
    if hole is not None:  # it goes through the artwork too
        ImageDraw.Draw(out).polygon(
            [((x + width_mm / 2 - x0) * scale, (height_mm / 2 - y - y0) * scale)
             for x, y in hole.exterior.coords],
            fill=(0, 0, 0, 0),
        )
    return np.asarray(out)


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
