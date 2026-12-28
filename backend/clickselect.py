"""Select a whole shape with a click or a box (SAM 2.1).

The slow part, reading the picture, runs once per picture; after that every
click takes a fraction of a second. The model runs in a helper process
(modelhelper.py).
"""

from __future__ import annotations

import itertools
import logging
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, sobel
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.segmentation import watershed

from . import models

logger = logging.getLogger("keychain_generator.clickselect")

SIDE = 1024  # the model reads every picture at this size
WORK_SIDE = 1024  # longest side when the edge is refined
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WHOLE_SHARE = 0.9  # an answer covering more than this is the whole picture
NOISE_SHARE = 0.01  # holes and islands below this share of the shape are noise


_tokens = itertools.count()


class ClickSelector:
    """One picture, ready to be clicked on."""

    def __init__(self, image: np.ndarray):
        self.shape = image.shape[:2]
        rgb = Image.fromarray(np.ascontiguousarray(image[..., :3]))
        scale = min(1.0, WORK_SIDE / max(self.shape))
        size = tuple(max(1, round(v * scale)) for v in rgb.size)
        small = np.asarray(rgb.resize(size, Image.Resampling.BOX), dtype=np.float32)
        self._edges = np.max(
            [np.hypot(sobel(small[..., c], 0), sobel(small[..., c], 1)) for c in range(3)], axis=0
        )
        t0 = time.perf_counter()
        pixels = np.asarray(
            rgb.resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float32
        ) / 255.0
        pixels = ((pixels - np.float32(MEAN)) / np.float32(STD)).transpose(2, 0, 1)[None]
        self._pixels = pixels.astype(np.float32)
        self._read()
        logger.info("select: picture read in %.2fs", time.perf_counter() - t0)

    def _read(self) -> None:
        self._token = next(_tokens)
        models.SELECTOR.call("read", self._token, self._pixels)

    def select(
        self,
        point: tuple[float, float] | None = None,
        box: tuple[float, float, float, float] | None = None,
    ) -> np.ndarray:
        """The shape at a point (x, y) or in a box (x0, y0, x1, y1), all as
        fractions of the picture. Returns a boolean mask."""
        best = self._best(point, box)
        return np.zeros(self.shape, dtype=bool) if best is None else self._refine(best)

    def outline(self, point: tuple[float, float]) -> np.ndarray:
        """Quickly, about what a click there would select: a coarse boolean
        mask that covers the picture."""
        best = self._best(point)
        return np.zeros((1, 1), dtype=bool) if best is None else best > 0

    def _best(self, point=None, box=None) -> np.ndarray | None:
        scores, masks = self.answers(point, box)
        logger.debug("select: scores %s", np.round(scores, 2))
        if box is None:  # a click never means the whole picture
            scores = np.where((masks > 0).mean(axis=(1, 2)) > WHOLE_SHARE, -1, scores)
            if scores.max() < 0:
                return None
        return masks[int(np.argmax(scores))]

    def answers(self, point=None, box=None) -> tuple[np.ndarray, np.ndarray]:
        """The model's three guesses, small to large: scores and masks
        (256 x 256, above 0 is inside)."""
        points = np.zeros((1, 1, 1, 2), np.float32)
        labels = np.full((1, 1, 1), -1, np.int64)  # -1: no point
        boxes = np.zeros((1, 0, 4), np.float32)
        if point is not None:
            points[0, 0, 0] = np.float32(point) * SIDE
            labels[:] = 1
        if box is not None:
            boxes = (np.float32(box) * SIDE).reshape(1, 1, 4)
        found = models.SELECTOR.call("answers", self._token, points, labels, boxes)
        if found is None:  # the helper forgot this picture or was restarted
            self._read()
            found = models.SELECTOR.call("answers", self._token, points, labels, boxes)
        return found

    def _refine(self, logits: np.ndarray) -> np.ndarray:
        """Smooth the coarse answer, drop noise and move its edge to the
        nearest edge in the picture."""
        h, w = self._edges.shape
        smooth = gaussian_filter(np.clip(logits, -8, 8), 1.0)
        rough = np.asarray(
            Image.fromarray(smooth).resize((w, h), Image.Resampling.BICUBIC)
        ) > 0
        noise = int(NOISE_SHARE * rough.sum())
        if noise > 1:
            rough = remove_small_objects(rough, max_size=noise)
            rough = remove_small_holes(rough, max_size=noise)
        if not rough.any():
            return np.zeros(self.shape, dtype=bool)
        reach = max(1, round(1.2 * max(h, w) / logits.shape[0]))
        inside = binary_erosion(rough, iterations=reach, border_value=1)
        outside = ~binary_dilation(rough, iterations=reach)
        markers = np.where(inside, 2, np.where(outside, 1, 0))
        # thin parts have no inside left: keep them as they are
        markers[rough & ~binary_dilation(inside, iterations=2 * reach)] = 2
        fine = watershed(self._edges, markers) == 2
        return np.asarray(
            Image.fromarray(fine.astype(np.uint8) * 255).resize(
                (self.shape[1], self.shape[0]), Image.Resampling.BILINEAR
            )
        ) >= 128
