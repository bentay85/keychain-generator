"""Open a picture file: check that it can be used, turn it upright and return
it as an array. Problems come back as plain sentences for the user.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .imaging import OPAQUE_ALPHA

logger = logging.getLogger("keychain_generator.imageload")

# Pillow's format names (MPO: the JPEGs some phones write) and the file types
# offered in the Load dialog
FORMATS = ("JPEG", "MPO", "PNG", "WEBP", "AVIF", "BMP", "GIF", "TIFF")
EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".gif", ".tif", ".tiff",
)
MIN_SIDE_PX = 16
MAX_ASPECT = 5.0
SMALL_SIDE_PX = 200  # below this the keychain looks blocky
MAX_FILE_MEGAPIXELS = 200.0  # refuse to unpack anything larger
# The background is removed on a smaller copy of larger pictures, because every
# undo step keeps one. Crop and Resize takes the colours from the original.
WORK_MEGAPIXELS = 5.0
MIN_TRANSPARENT_SHARE = 0.005  # fewer see-through pixels are just noise


class ImageLoadError(Exception):
    """The file cannot be used; the message is written for the user."""


@dataclass
class LoadedImage:
    pixels: np.ndarray  # RGBA uint8, upright
    has_transparency: bool
    sharp: np.ndarray | None = None  # RGB in full size, if pixels is smaller
    notes: list[str] = field(default_factory=list)  # usable, but worth knowing


def _to_rgba(img: Image.Image) -> Image.Image:
    """RGBA copy. Pillow clips 16-bit and float greys, so scale those first."""
    if img.mode.startswith("I") or img.mode == "F":
        grey = np.asarray(img, dtype=np.float64)
        top = float(grey.max(initial=0.0))
        full = 1.0 if top <= 1.0 and img.mode == "F" else 255.0 if top <= 255 else max(top, 65535.0)
        img = Image.fromarray(np.clip(grey * 255.0 / full, 0, 255).astype(np.uint8), "L")
    return img.convert("RGBA")


def load_image(path: str | Path) -> LoadedImage:
    """Read a picture. Raises ImageLoadError when it cannot be used."""
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError("The file does not exist, or it is a folder.")
    try:
        with path.open("rb") as file:
            head = file.read(32)
    except OSError as exc:
        raise ImageLoadError(f"The file could not be read: {exc.strerror or exc}.") from exc
    if not head:
        raise ImageLoadError("The file is empty.")
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
        raise ImageLoadError(
            "This is a HEIC photo, which the app cannot read. Save it as JPG or PNG first."
        )

    notes: list[str] = []
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # the size is checked below, before unpacking
    try:
        with Image.open(path) as img:
            kind, (w, h) = img.format, img.size
            if kind not in FORMATS:
                raise ImageLoadError(
                    f"{kind} files are not supported. Use a PNG, JPG, WebP or AVIF picture."
                )
            megapixels = w * h / 1e6
            if megapixels > MAX_FILE_MEGAPIXELS:
                raise ImageLoadError(
                    f"The picture is too large ({w} x {h} pixels). "
                    f"The limit is {MAX_FILE_MEGAPIXELS:g} megapixels."
                )
            if min(w, h) < MIN_SIDE_PX:
                raise ImageLoadError(
                    f"The picture is too small ({w} x {h} pixels). "
                    f"Each side needs at least {MIN_SIDE_PX} pixels."
                )
            if kind != "MPO" and getattr(img, "n_frames", 1) > 1:
                notes.append("The file holds several pictures; only the first one is used.")
            scale = min(1.0, (WORK_MEGAPIXELS / megapixels) ** 0.5)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img.load()
            rgba = _to_rgba(img)
            # phones store a sideways picture plus a note on how to turn it
            turned = {
                2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                8: Image.Transpose.ROTATE_90,
            }.get(img.getexif().get(274))
            if turned is not None:
                rgba = rgba.transpose(turned)
            sharp = None
            if scale < 1.0:
                sharp = np.array(rgba.convert("RGB"), dtype=np.uint8)
                size = size if rgba.size == (w, h) else size[::-1]
                rgba = rgba.resize(size, Image.Resampling.LANCZOS)
            pixels = np.array(rgba, dtype=np.uint8)
    except ImageLoadError:
        raise
    except UnidentifiedImageError as exc:
        raise ImageLoadError(
            "This is not a picture the app can read, whatever its name says. "
            "Use a PNG, JPG, WebP or AVIF picture."
        ) from exc
    except MemoryError as exc:
        raise ImageLoadError("There is not enough memory to open this picture.") from exc
    except Exception as exc:  # Pillow raises many kinds for broken files
        logger.warning("load: %s could not be decoded", path, exc_info=True)
        raise ImageLoadError(
            "The file is damaged or incomplete. Download or export it again."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = limit

    solid = pixels[..., 3] >= OPAQUE_ALPHA
    if not solid.any():
        raise ImageLoadError("The picture is completely transparent.")
    transparent = 1.0 - float(solid.mean()) >= MIN_TRANSPARENT_SHARE
    if max(pixels.shape[:2]) < SMALL_SIDE_PX:
        notes.append(
            f"The picture is small ({w} x {h} pixels), so the keychain may look blocky."
        )
    if max(w, h) > MAX_ASPECT * min(w, h):
        notes.append(
            "The picture is very long and narrow. Check the keychain size before saving."
        )
    if (np.ptp(pixels[..., :3][solid], axis=0) <= 2).all() and not transparent:
        notes.append("The whole picture is one single colour.")
    return LoadedImage(pixels, transparent, sharp, notes)
