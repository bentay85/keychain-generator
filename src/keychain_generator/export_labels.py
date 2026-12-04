"""Colour labels: palette matching, speck cleanup, thin-feature removal, main-bed choice."""

from __future__ import annotations

import logging

import numpy as np
from skimage.measure import label as cc_label

logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import (
    CHUNK,
    COARSE_BLOCK_PX,
    DEFAULT_NOZZLE_MM,
    MIN_COMPONENT_PX,
    MIN_FEATURE_NOZZLE_FACTOR,
    SPECK_FRACTION,
    THIN_PASSES,
)


def label_grid(rgba: np.ndarray, palette: list[tuple[int, int, int]], progress_cb=None) -> np.ndarray:
    """Nearest-palette-colour label per opaque pixel; -1 for transparent."""
    labels = np.full(rgba.shape[0] * rgba.shape[1], -1, dtype=np.int16)
    flat = rgba.reshape(-1, 4)
    opaque = np.nonzero(flat[:, 3] > 0)[0]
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


def cleanup_labels(labels: np.ndarray) -> np.ndarray:
    """Absorb tiny same-colour islands into the surrounding colour.

    A connected component (4-connected, matching the polygon lattice) with
    fewer than ``max(MIN_COMPONENT_PX, SPECK_FRACTION * opaque pixels)``
    pixels is print noise (anti-aliasing / JPEG-style streaks): its pixels
    are reassigned to the colour it shares the longest border with (see
    _reassign_components). A component surrounded only by transparent
    pixels is deleted instead - those export as loose islands floating on
    the bed.
    """
    structure = 1  # 4-connectivity, matching the polygon lattice
    opaque = int((labels >= 0).sum())
    min_px = max(MIN_COMPONENT_PX, round(SPECK_FRACTION * opaque))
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
            small = np.flatnonzero((sizes[1:] > 0) & (sizes[1:] < min_px)) + 1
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
            "deleted %d island pixel(s) (components < %d px of %d opaque)",
            absorbed_total,
            deleted_total,
            min_px,
            opaque,
        )
    return labels


def remove_thin_features(
    labels: np.ndarray,
    min_feature_cells: float,
    progress_cb=None,
) -> tuple[np.ndarray, dict]:
    """Merge parts of a colour that are narrower than the printable minimum.

    For every colour a morphological opening with a square structuring
    element ``round(min_feature_cells)`` cells wide keeps what is at least
    that wide; the rest is "thin" (a 1-cell outline, a hairline, a sliver
    poking out of the silhouette). Each connected thin piece is reassigned,
    as a whole, to the neighbouring label it shares the longest border with;
    transparent counts as a neighbour, so slivers sticking out of the
    silhouette are deleted. Cells are reassigned, never duplicated (no gaps
    or overlaps). A few passes run until nothing changes. ``min_feature_cells``
    below 2 (or 0) disables the step.

    Returns (labels, stats) with stats = {"cells": cells changed, "features":
    thin pieces handled, "deleted": cells made transparent}. ``labels`` is
    modified in place and also returned.
    """
    from scipy import ndimage

    stats = {"cells": 0, "features": 0, "deleted": 0}
    size = int(round(min_feature_cells))
    if min_feature_cells <= 0 or size < 2:
        return labels, stats
    structure = np.ones((size, size), dtype=bool)
    nkeys = int(labels.max()) + 2
    for pas in range(THIN_PASSES):
        changed = 0
        for lab in sorted(int(v) for v in np.unique(labels) if v >= 0):
            mask = labels == lab
            # pad so the opening does not eat a colour at the image frame
            opened = ndimage.binary_opening(
                np.pad(mask, size, mode="edge"), structure=structure
            )[size:-size, size:-size]
            thin = mask & ~opened
            if not thin.any():
                continue
            comp_ids, n = cc_label(thin, connectivity=1, return_num=True)
            chosen = np.arange(1, n + 1)
            moved, deleted = _reassign_components(
                labels, lab, comp_ids, n, chosen, nkeys, transparent_counts=True
            )
            changed += moved + deleted
            stats["cells"] += moved + deleted
            stats["deleted"] += deleted
            stats["features"] += n if (moved + deleted) else 0
            if progress_cb is not None:
                progress_cb(pas, THIN_PASSES, "thin")
        if changed == 0:
            break
    if stats["cells"]:
        logger.info(
            "export3mf: thin-feature removal (min %.2f cells): %d piece(s), "
            "%d cell(s) merged, %d deleted",
            min_feature_cells,
            stats["features"],
            stats["cells"],
            stats["deleted"],
        )
    return labels, stats


def prepare_labels(
    rgba: np.ndarray,
    palette: list[tuple[int, int, int]],
    cell_mm: float,
    min_feature_mm: float,
    progress_cb=None,
) -> tuple[np.ndarray, dict]:
    """The shared label pipeline: label grid -> lattice coarsening -> speck
    cleanup -> thin-feature removal. Both build_model and the print preview
    use it, so the preview shows exactly what the export prints.

    ``cell_mm`` is the size of one geometry-lattice cell, ``min_feature_mm``
    the narrowest printable feature (0 disables the thin-feature step).
    progress_cb(done, total=100, stage) may raise Cancelled to abort.
    Returns (labels, stats): stats has "counts" (cells per palette colour),
    "thin_features", "thin_cells", "min_feature_cells".
    """

    def tick(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(int(100 * frac), 100, stage)

    tick(0.0, "labels")
    labels = label_grid(
        rgba,
        palette,
        lambda d, t: tick(0.40 * d / max(1, t), "labels"),
    )
    tick(0.40, "coarsen")
    labels = coarsen_labels(labels, COARSE_BLOCK_PX)
    tick(0.45, "cleanup")
    labels = cleanup_labels(labels)
    tick(0.75, "thin")
    min_cells = min_feature_mm / cell_mm if cell_mm > 0 else 0.0
    labels, thin = remove_thin_features(
        labels,
        min_cells,
        lambda d, t, s: tick(0.75 + 0.25 * (d + 1) / t, "thin"),
    )
    tick(1.0, "thin")
    counts = [int(np.count_nonzero(labels == i)) for i in range(len(palette))]
    stats = {
        "counts": counts,
        "thin_features": thin["features"],
        "thin_cells": thin["cells"],
        "min_feature_cells": min_cells,
    }
    return labels, stats


def rank_main_bed(counts: list[int], toolheads: int) -> list[int]:
    """Palette indices printed on the main bed: when the palette is larger
    than the toolhead count, the ``toolheads`` colours with the most cells;
    otherwise every colour in use. Sorted ascending."""
    used = [i for i, c in enumerate(counts) if c > 0]
    if len(counts) > toolheads:
        return sorted(sorted(used, key=lambda i: -counts[i])[:toolheads])
    return list(used)


def accessory_colour_indices(counts: list[int], toolheads: int) -> list[int]:
    """Palette colours a ring / backing may use without needing more
    toolheads than the printer has: all of them when the palette fits the
    toolheads, else only the main-bed colours."""
    if len(counts) <= toolheads:
        return list(range(len(counts)))
    return rank_main_bed(counts, toolheads)


def min_feature_for(nozzle_mm: float) -> float:
    return MIN_FEATURE_NOZZLE_FACTOR * nozzle_mm


def lattice_cell_mm(rgba_shape, width_mm: float, height_mm: float) -> float:
    h_px, w_px = rgba_shape[:2]
    return COARSE_BLOCK_PX * max(width_mm / w_px, height_mm / h_px)


def main_bed_indices(
    rgba: np.ndarray,
    palette: list[tuple[int, int, int]],
    toolheads: int,
    width_mm: float,
    height_mm: float,
    nozzle_mm: float = DEFAULT_NOZZLE_MM,
    progress_cb=None,
) -> list[int]:
    """Palette indices on the main bed, computed with exactly the label
    pipeline and ranking build_model uses."""
    _labels, stats = prepare_labels(
        rgba,
        palette,
        lattice_cell_mm(rgba.shape, width_mm, height_mm),
        min_feature_for(nozzle_mm),
        progress_cb,
    )
    return rank_main_bed(stats["counts"], toolheads)
