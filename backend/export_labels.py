"""Colour labels: palette matching, speck cleanup,
and which colours are raised."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict

import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Point
from skimage.measure import label as cc_label

from .export_constants import (
    CHUNK,
    COARSE_BLOCK_PX,
    SPECK_MM2,
)

logger = logging.getLogger("keychain_generator.export3mf")

KEPT_LABELS = 8
THIN_SHARE = 1.5  # smaller leftovers of thin places are just corners
OPAQUE_ALPHA = 128  # fainter pixels (soft shadows, glows) do not print


def label_grid(rgba: np.ndarray, palette: list[tuple[int, int, int]], progress_cb=None) -> np.ndarray:
    """Nearest-palette-colour label per opaque pixel; -1 for transparent."""
    labels = np.full(rgba.shape[0] * rgba.shape[1], -1, dtype=np.int16)
    flat = rgba.reshape(-1, 4)
    opaque = np.nonzero(flat[:, 3] >= OPAQUE_ALPHA)[0]
    if opaque.size == 0:
        raise ValueError("image has no opaque pixels")
    pal = np.asarray(palette, dtype=np.float64)
    pal2 = (pal * pal).sum(1)[None, :]
    for start in range(0, opaque.size, CHUNK):
        sel = opaque[start : start + CHUNK]
        px = flat[sel, :3].astype(np.float64)
        # |px - pal|^2; the |px|^2 term is constant across the palette row so
        # it is dropped, but the |pal|^2 term is NOT constant and must stay.
        dist = pal2 - 2.0 * (px @ pal.T)
        labels[sel] = np.argmin(dist, axis=1).astype(np.int16)
        if progress_cb is not None:
            progress_cb(start + sel.size, opaque.size)
    return labels.reshape(rgba.shape[0], rgba.shape[1])


def coarsen_labels(labels: np.ndarray, block_px: int) -> np.ndarray:
    """Downsample the label grid to a block_px x block_px geometry lattice.

    Every block_px x block_px pixel block becomes one geometry cell: the
    label with the most votes wins; ties prefer opaque over transparent,
    then the lowest palette index. The print silhouette therefore moves by
    at most one source pixel (tens of micrometres at 1 MP, below print
    layer height), while the staircase boundary - and with it the triangle
    count, the 3MF size and the slicer load - shrinks by about
    block_px^2 (the sonic keychain exported 655,768 triangles because the
    boundary stepped every single pixel). Grids whose side is not a
    multiple of block_px are padded with transparent cells; polygons are
    clipped back to the image frame, so the padding can never add geometry.
    """
    h, w = labels.shape
    h2 = -(-h // block_px) * block_px  # round up to a multiple of block_px
    w2 = -(-w // block_px) * block_px
    if (h2, w2) != (h, w):
        padded = np.full((h2, w2), -1, dtype=labels.dtype)
        padded[:h, :w] = labels
        labels = padded
    blocks = (
        labels.reshape(h2 // block_px, block_px, w2 // block_px, block_px)
        .swapaxes(1, 2)
        .reshape(-1, block_px * block_px)
    )
    # vote columns: 0 = transparent (-1), i + 1 = palette label i
    votes = (
        blocks[:, :, None] == np.arange(-1, int(labels.max()) + 1)[None, None, :]
    ).sum(1, dtype=np.float64)
    votes[:, 1:] += 1e-9  # opaque wins an exact tie against transparent
    return (votes.argmax(axis=1).astype(labels.dtype) - 1).reshape(
        h2 // block_px, w2 // block_px
    )


def _reassign_components(
    labels: np.ndarray,
    lab: int,
    comp_ids: np.ndarray,
    n: int,
    chosen: np.ndarray,
    nkeys: int,
    transparent_counts: bool,
) -> tuple[int, int]:
    """Reassign whole components of colour ``lab`` to a neighbouring label.

    ``comp_ids`` labels the components (ids 1..n), ``chosen`` lists the ids to
    reassign. Each goes to the label it shares the **longest border** with
    (counting shared border edges, not per-pixel votes, places streaks that
    straddle two regions on the correct side; ties resolve to the lowest
    palette index). With ``transparent_counts`` transparent is a candidate
    neighbour too (it wins only when its border is strictly longer than any
    colour's, and the component is then deleted); otherwise transparent is
    used only when nothing else touches the component. A component with no
    border at all is left alone. Pixels are reassigned, never duplicated, so
    the no-gaps / no-overlaps invariant holds. Returns (cells that moved to
    another colour, cells deleted).

    Everything is vectorised over numpy arrays (per-component full-array
    scans and per-pixel Python were what stalled the sonic export on a noisy
    1 MP image), so thousands of components cost milliseconds.
    """
    h, w = labels.shape
    # All pixels of all chosen components, once (row-major); border lengths
    # per (component, neighbour label) accumulate as one count per touching
    # pixel pair == border length in lattice units. Key layout:
    # comp_id * nkeys + (neighbour label + 1).
    sel = np.isin(comp_ids, chosen)
    pr, pc = np.nonzero(sel)
    cid = comp_ids[pr, pc]
    border = np.zeros((n + 1, nkeys), dtype=np.int64)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = pr + dr, pc + dc
        inb = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        nv = labels[rr[inb], cc[inb]]
        keep = nv != lab  # same-label neighbours are not borders
        key = cid[inb][keep] * nkeys + (nv[keep] + 1)
        border += np.bincount(key, minlength=(n + 1) * nkeys).reshape(n + 1, nkeys)
    rows = border[chosen].astype(np.float64)
    if transparent_counts:
        rows[:, 1:] += 0.5  # opaque wins an exact tie against transparent
        best = rows.argmax(axis=1) - 1
    else:
        best = np.where(rows[:, 1:].any(axis=1), rows[:, 1:].argmax(axis=1), -1)
    isolated = border[chosen].sum(axis=1) == 0
    new_lab = np.full(n + 1, lab, dtype=labels.dtype)  # default: unchanged
    new_lab[chosen] = np.where(isolated, lab, best).astype(labels.dtype)
    targets = new_lab[cid]
    labels[pr, pc] = targets
    moved = int(np.count_nonzero((targets >= 0) & (targets != lab)))
    deleted = int(np.count_nonzero(targets < 0))
    return moved, deleted


def cleanup_labels(labels: np.ndarray, min_cells: float) -> np.ndarray:
    """Absorb tiny same-colour islands into the surrounding colour.

    A connected component (4-connected, matching the polygon lattice) with
    fewer than ``min_cells`` cells is print noise (anti-aliasing / JPEG-style streaks): its pixels
    are reassigned to the colour it shares the longest border with (see
    _reassign_components). A component surrounded only by transparent
    pixels is deleted instead - those export as loose islands floating on
    the bed.
    """
    structure = 1  # 4-connectivity, matching the polygon lattice
    # neighbour-label columns: index 0 = transparent (-1), 1.. = labels 0..max
    nkeys = int(labels.max()) + 2
    absorbed_total = 0
    deleted_total = 0
    for _ in range(10):  # iterate until no more specks (reassignment can merge)
        changed = 0
        for lab in sorted(int(v) for v in np.unique(labels) if v >= 0):
            comp_ids, n = cc_label(labels == lab, connectivity=structure, return_num=True)
            if n == 0:
                continue
            sizes = np.bincount(comp_ids.ravel(), minlength=n + 1)
            # component ids start at 1: bucket 0 (non-component pixels) is
            # never a speck
            small = np.flatnonzero((sizes[1:] > 0) & (sizes[1:] < min_cells)) + 1
            if small.size == 0:
                continue
            moved, deleted = _reassign_components(
                labels, lab, comp_ids, n, small, nkeys, transparent_counts=False
            )
            absorbed_total += moved
            deleted_total += deleted
            changed += moved + deleted
        if changed == 0:
            break
    if absorbed_total or deleted_total:
        logger.info(
            "export3mf: cleanup absorbed %d speck pixel(s) into neighbours, "
            "deleted %d island pixel(s) (components < %.1f cells)",
            absorbed_total,
            deleted_total,
            min_cells,
        )
    return labels


# Matching, both previews and saving need the same labels: the last ones are kept
_kept: OrderedDict = OrderedDict()
_kept_lock = threading.Lock()


def _remember(key: tuple, make):
    """What make() gave for this key before, or else what it gives now."""
    with _kept_lock:
        if key in _kept:
            _kept.move_to_end(key)
            return _kept[key]
    found = make()
    with _kept_lock:
        _kept[key] = found
        while len(_kept) > KEPT_LABELS:
            _kept.popitem(last=False)
    return found


def prepare_labels(
    rgba: np.ndarray,
    palette: list[tuple[int, int, int]],
    cell_mm: float,
    progress_cb=None,
    speck_mm2: float = SPECK_MM2,
) -> tuple[np.ndarray, list[int]]:
    """The shared label pipeline: label grid -> lattice coarsening -> speck
    cleanup. The matched picture on the screen and build_model both use it,
    so the screen shows exactly what the export prints.

    ``cell_mm`` is the size of one geometry-lattice cell. Spots smaller than
    ``speck_mm2`` take the colour around them; 0 leaves them all.
    progress_cb(done, total=100, stage) may raise Cancelled to abort.
    Returns (labels, cells per palette colour).
    """

    def tick(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(int(100 * frac), 100, stage)

    def coarse():
        tick(0.0, "labels")
        labels = label_grid(rgba, palette, lambda d, t: tick(0.55 * d / max(1, t), "labels"))
        tick(0.55, "coarsen")
        return coarsen_labels(labels, COARSE_BLOCK_PX)

    def make():
        labels = _remember(picture, coarse).copy()
        tick(0.65, "cleanup")
        if speck_mm2 > 0 and cell_mm > 0:
            labels = cleanup_labels(labels, speck_mm2 / cell_mm**2)
        tick(1.0, "cleanup")
        return labels, [int(np.count_nonzero(labels == i)) for i in range(len(palette))]

    picture = (
        hashlib.blake2b(np.ascontiguousarray(rgba)).digest(), rgba.shape,
        tuple(tuple(int(v) for v in c) for c in palette),
    )
    labels, counts = _remember((*picture, cell_mm, speck_mm2), make)
    return labels.copy(), list(counts)


def without_parts(labels: np.ndarray, gone, kept, cell_mm, size_mm) -> np.ndarray:
    """The labels without the parts that lie in ``gone`` and not in ``kept``
    (areas in mm, centred on the picture, y up)."""
    comp, n = cc_label(labels >= 0, connectivity=1, return_num=True)
    _ids, first = np.unique(comp, return_index=True)
    drop = np.zeros(n + 1, dtype=bool)
    for i, at in zip(_ids, first):
        if i:
            row, col = divmod(int(at), labels.shape[1])
            point = Point((col + 0.5) * cell_mm[0] - size_mm[0] / 2.0,
                          size_mm[1] / 2.0 - (row + 0.5) * cell_mm[1])
            drop[i] = gone.distance(point) < kept.distance(point)
    return np.where(drop[comp], -1, labels).astype(labels.dtype)


def thin_details(
    labels: np.ndarray, cell_mm: float, nozzle_mm: float
) -> tuple[np.ndarray, int]:
    """(cells in details that are narrower than the nozzle, how many such
    details there are).

    A cell is fine when a circle as wide as the nozzle fits into its colour
    somewhere over it. What is left over in sharp corners is ignored: it only
    counts from THIN_SHARE of a square as wide as the nozzle.
    """
    padded = np.pad(labels, 1, constant_values=-2)
    inner = padded[1:-1, 1:-1]
    border = np.zeros(labels.shape, dtype=bool)
    for other in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
        border |= inner != other
    # how far it is to the edge of the colour, in cells: 1 at the edge itself
    depth = distance_transform_edt(~border) + 1.0
    core = (labels >= 0) & (2.0 * depth * cell_mm >= nozzle_mm - 0.5 * cell_mm)
    if core.any():
        away, nearest = distance_transform_edt(~core, return_indices=True)
        fits = (away * cell_mm <= nozzle_mm / 2.0 + cell_mm) & (labels[tuple(nearest)] == labels)
    else:
        fits = core
    comp = cc_label((labels >= 0) & ~fits, connectivity=2)
    big = np.bincount(comp.ravel()) * cell_mm**2 >= THIN_SHARE * nozzle_mm**2
    big[0] = False
    return big[comp], int(big.sum())


def lattice_cell_mm(rgba_shape, width_mm: float, height_mm: float) -> float:
    h_px, w_px = rgba_shape[:2]
    return COARSE_BLOCK_PX * max(width_mm / w_px, height_mm / h_px)


def flat_colours(n_colours: int, toolheads: int) -> list[int]:
    """Palette indices that print side by side in the flat layer: the first
    ``toolheads`` colours. Every further colour is raised (see raised_place)."""
    return list(range(min(n_colours, toolheads)))


def raised_place(index: int, toolheads: int) -> tuple[int, int]:
    """(level, toolhead) of a colour, both from 0. Level 0 is the flat layer;
    before each further level the printer pauses, and its colours take the
    toolheads over."""
    return divmod(index, toolheads)
