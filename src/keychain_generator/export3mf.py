"""Convert the colour-labelled image into a printed-ready 3MF project.

Pipeline (REQUIREMENTS.md §8):
label grid -> lattice coarsening -> speck cleanup -> per-colour polygons on
a shared geometry lattice -> mm scale with Y flip -> extrude -> watertight/
volume checks -> template zip surgery (Orca split-model layout, studied from
ref/Cubes.3mf and ref/multi plate.3mf) -> verify.

When the palette has more colours than printer toolheads, the toolhead-count
colours with the most assigned pixels stay on the main bed as one piece;
every other colour becomes its own object on its own bed (the printer can
only print `toolheads` colours per bed).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import uuid as uuidlib
import xml.etree.ElementTree as ET
import io
import re
import zipfile
from dataclasses import dataclass

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw
from shapely.affinity import affine_transform, translate as shp_translate
from shapely.geometry import Point, box
from shapely.ops import orient, polygonize, unary_union
from skimage.measure import label as cc_label

logger = logging.getLogger("keychain_generator.export3mf")

MODEL_ENTRY = "3D/3dmodel.model"
PARTS_ENTRY = "Metadata/model_settings.config"
PROJECT_ENTRY = "Metadata/project_settings.config"
SUBMODEL_ENTRY = "3D/Objects/keychain_1.model"
SUBMODEL_RELS_ENTRY = "3D/_rels/3dmodel.model.rels"
SUBMODEL_PATH = "/3D/Objects/keychain_1.model"

_NS_MODEL = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_NS_P = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
_NS_RELS = "http://schemas.openxmlformats.org/package/2006/relationships"
_TYPE_MODEL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"

# Orca's importer matches element/attribute names literally (it is not
# namespace-aware), so the serialized prefixes must match its own files
# exactly: core 3MF unprefixed (default namespace), production extension
# "p:". ElementTree's default ns0:/ns1: prefixes make Orca refuse to load.
ET.register_namespace("", _NS_MODEL)
ET.register_namespace("p", _NS_P)

CHUNK = 65_536  # pixels per nearest-colour chunk (bounds peak memory)
MIN_COMPONENT_PX = 6  # absolute floor for speck cleanup (px)
SPECK_FRACTION = 0.0002  # specks smaller than 0.02% of opaque px are print noise
POLYGON_MICRO_INSET_MM = 1e-6  # micro-inset to break single-point ring contacts
BED_GAP_MM = 54.0  # virtual spacing between beds (from ref/multi plate.3mf)
RING_QUAD_SEGS = 64  # quarter-segment resolution of the ring circles
COARSE_BLOCK_PX = 2  # px per geometry-lattice cell (lattice coarsening)
# Slicers build every colour region's toolpaths independently, so two meshes
# that abut exactly still leave a hairline gap in the sliced result (round
# extrusion-line ends, slice closing / resolution cleanup). Each main-bed
# colour is therefore grown by this much into its neighbours (clipped to the
# main-bed footprint, so the outline does not move). Orca assigns overlapping
# volume to one of the volumes, so nothing is printed twice. 0 disables it.
OVERLAP_MM = 0.05
# Shared-edge smoothing of all colour polygons together (shapely
# coverage_simplify): removes the pixel staircase without opening gaps
# between colours. The tolerance is this factor times the geometry-lattice
# cell size (a fixed mm tolerance below the cell size removes nothing from a
# staircase); 1.5 turns the 1-cell steps into straight diagonals and smooth
# runs (0.75 left the staircase visible) while moving borders by well under
# a nozzle width. Needs shapely >= 2.1 (GEOS 3.12); skipped otherwise.
# 0 disables it.
SMOOTH_CELL_FACTOR = 1.5
# Minimum printable feature width = this factor times the nozzle diameter.
# Orca's Arachne prints single beads somewhat thinner than the nozzle, so a
# full nozzle width would erase legitimate thin outlines. 0 disables it.
MIN_FEATURE_NOZZLE_FACTOR = 0.75
DEFAULT_NOZZLE_MM = 0.4
THIN_PASSES = 4  # remove_thin_features iterations (reassignment can expose more)


class Cancelled(Exception):
    """Raised from a progress callback to abort an export / preview run."""


@dataclass
class RingOptions:
    """Key ring: diameters (mm), palette colour index, position.

    Position is the ring centre as a fraction of the keychain image bbox:
    fx from the left edge (0..1), fy from the top edge (0..1). Default
    (0.5, 0.0) = middle of the top edge.
    """

    outer_d_mm: float
    inner_d_mm: float
    color_idx: int
    fx: float
    fy: float


@dataclass
class BackingOptions:
    """Backing: a solid colour slab with the shape of the rembg mask."""

    thickness_mm: float
    color_idx: int


@dataclass
class Piece:
    """One logical object printed on one bed."""

    bed: int  # 0-based bed index
    parts: list[tuple[int, str, trimesh.Trimesh]]  # (palette idx, name, mesh)


@dataclass
class KeychainModel:
    """The built model: pieces (beds) of named, watertight meshes (mm)."""

    pieces: list[Piece]
    width_mm: float
    height_mm: float
    thickness_mm: float
    union_area_mm2: float
    total_volume_mm3: float
    # top-down RGBA render of the main bed (used for the 3MF thumbnails)
    thumbnail: np.ndarray | None = None

    @property
    def part_count(self) -> int:
        return sum(len(p.parts) for p in self.pieces)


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


def _label_polygons(
    labels: np.ndarray,
    lab: int,
    cell_px: int = 1,
    clip_px: tuple[int, int] | None = None,
):
    """Shapely polygons of one label, in source-pixel lattice coordinates.

    Runs of equal cells per row become rectangles (``cell_px`` source pixels
    per geometry cell); their union gives exact outer rings and holes on the
    shared lattice, so neighbouring labels share identical boundary edges.
    ``clip_px`` is the original image frame in pixels: with a coarsened
    lattice the last partial cell can overhang the frame by up to one cell
    (its padding is transparent, but the cell of a real edge pixel stretches
    over it), so the polygons are clipped back to the exact frame.
    """
    rects = []
    for r in range(labels.shape[0]):
        row = labels[r] == lab
        if not row.any():
            continue
        pad = np.concatenate(([False], row, [False]))
        edges = np.flatnonzero(pad[1:] != pad[:-1])
        for s, e in zip(edges[0::2], edges[1::2]):
            rects.append(
                box(s * cell_px, r * cell_px, e * cell_px, (r + 1) * cell_px)
            )
    if not rects:
        return []
    merged = unary_union(rects)
    if clip_px is not None:
        merged = merged.intersection(box(0.0, 0.0, float(clip_px[0]), float(clip_px[1])))
    if merged.geom_type == "Polygon":
        return [merged]
    if merged.geom_type == "MultiPolygon":
        return list(merged.geoms)
    logger.warning("label %d degenerated to %s", lab, merged.geom_type)
    return []


def _geoms(geom):
    """Geometry collection as a plain list of polygons."""
    return list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]


def _rings_touch(p) -> bool:
    """True when two rings of the polygon share a vertex.

    A hole ring that touches the outer (or another) ring at exactly one point
    is not a valid extrusion input: earcut bridges the contact and the solid
    gets a non-manifold edge (4 faces) and fails the watertight check (seen
    on the sonic run, log run_20261127_212656).
    """
    coords = np.vstack([np.asarray(p.exterior.coords[:-1])] + [
        np.asarray(r.coords[:-1]) for r in p.interiors
    ])
    if coords.size == 0:
        return False
    view = np.ascontiguousarray(coords).view(
        np.dtype((np.void, coords.dtype.itemsize * coords.shape[1]))
    )
    _, counts = np.unique(view, return_counts=True)
    return bool((counts > 1).any())


def _extrude_all(polys, thickness_mm: float, idx: int) -> tuple[list[trimesh.Trimesh], float]:
    """Extrude each polygon into a watertight solid, repairing where needed.

    Returns the solids and the total area the extruded polygons differ from
    the input by (micro-insets applied to break single-point ring contacts),
    so callers keep the volume checks consistent.
    """
    solids: list[trimesh.Trimesh] = []
    area_adjust = 0.0
    queue: list = list(polys)
    while queue:
        item = queue.pop()
        if isinstance(item, tuple):
            p, retry = item
        else:
            p, retry = item, 0
        if p.is_empty or p.area <= 0.0:
            continue
        if not p.is_valid:
            logger.warning("export3mf: colour %d: invalid polygon, make_valid", idx + 1)
            p = p.make_valid()
            if p.geom_type == "MultiPolygon":
                queue.extend(p.geoms)
                continue
            if p.geom_type != "Polygon" or p.is_empty:
                continue
        # pre-empt earcut's non-manifold bridge over a single-point ring
        # contact: micro-inset the polygon (round joins), which detaches the
        # touching rings; the inset is ~1e-6 mm, far below print resolution
        if retry == 0 and _rings_touch(p):
            q = p.buffer(-POLYGON_MICRO_INSET_MM, join_style=1)
            if q.geom_type in ("Polygon", "MultiPolygon") and not q.is_empty:
                logger.info(
                    "export3mf: colour %d: rings touch at a point, applying "
                    "micro-inset (area delta %+.0e mm2)",
                    idx + 1,
                    q.area - p.area,
                )
                area_adjust += q.area - p.area
                if q.geom_type == "MultiPolygon":
                    queue.extend((g, 1) for g in q.geoms)
                else:
                    queue.append((q, 1))
                continue
        try:
            m = trimesh.creation.extrude_polygon(p, thickness_mm)
        except Exception as exc:
            logger.warning(
                "export3mf: colour %d: triangulation failed (%s), buffer(0) retry",
                idx + 1,
                exc,
            )
            q = p.buffer(0)
            if q.geom_type == "MultiPolygon":
                queue.extend(q.geoms)
                continue
            if q.is_empty or q.geom_type != "Polygon":
                raise RuntimeError(
                    f"colour {idx + 1}: polygon could not be triangulated"
                ) from exc
            m = trimesh.creation.extrude_polygon(q, thickness_mm)
        if not m.is_watertight:
            m.process(validate=True)
            trimesh.repair.fill_holes(m)
            trimesh.repair.fix_normals(m)
            if not m.is_watertight and retry < 2:
                # last resort: micro-buffer (in first, then out) breaks point
                # contacts between rings; the inset is ~1e-6 mm, far below any
                # print resolution
                eps = POLYGON_MICRO_INSET_MM * (10 ** retry)
                q = p.buffer(-eps if retry == 0 else eps, join_style=1)
                if q.is_empty or q.area <= 0.0:
                    q = p.buffer(eps, join_style=1)
                if q.geom_type == "Polygon" and not q.is_empty:
                    logger.warning(
                        "export3mf: colour %d: retrying extrude with buffer(%+.0e)",
                        idx + 1,
                        q.area - p.area,
                    )
                    area_adjust += q.area - p.area
                    queue.append((q, retry + 1))
                    continue
                if q.geom_type == "MultiPolygon":
                    area_adjust += q.area - p.area
                    queue.extend((g, retry + 1) for g in q.geoms)
                    continue
            if not m.is_watertight:
                logger.error(
                    "export3mf: colour %d: non-watertight solid from polygon: %.300s",
                    idx + 1,
                    p.wkt,
                )
                raise RuntimeError(
                    f"colour {idx + 1}: solid failed the watertight check"
                )
        solids.append(m)
    return solids, area_adjust


def _concat(solids: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return solids[0] if len(solids) == 1 else trimesh.util.concatenate(solids)


def _poly_geoms(geom) -> list:
    """Every polygon inside a geometry (drops point/line debris left by
    intersections)."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        out: list = []
        for g in geom.geoms:
            out.extend(_poly_geoms(g))
        return out
    return []


def _clean_area(polys):
    """Union of polygons, collinear vertices dropped, rings oriented."""
    merged = unary_union(polys)
    if merged.is_empty:
        return merged
    return orient(merged.simplify(0.0, preserve_topology=True))


def _node_coverage(label_union: dict) -> dict:
    """Re-node all colour polygons against each other.

    ``simplify(0)`` drops collinear vertices, so two neighbouring colours no
    longer share vertices where their border meets a third region, and
    shapely rejects the set as a coverage. Noding the shared linework once
    and rebuilding every colour from the resulting faces gives matching
    vertices on both sides of every border (no geometry changes).
    """
    keys = list(label_union)
    lines = unary_union([label_union[k].boundary for k in keys])
    faces = list(polygonize(lines))
    points = shapely.point_on_surface(faces)
    buckets: dict = {k: [] for k in keys}
    for face, pt in zip(faces, points):
        for k in keys:
            if label_union[k].covers(pt):
                buckets[k].append(face)
                break
    return {k: unary_union(v) for k, v in buckets.items() if v}


def _smooth_coverage(label_union: dict, cell_mm: float) -> dict:
    """Smooth all colour polygons together so shared borders stay identical.

    Uses shapely.coverage_simplify (a topology-aware simplification of a
    polygonal coverage: neighbouring colours keep exactly matching edges,
    so no gaps or overlaps appear). Falls back to the unsmoothed polygons
    when the function is unavailable, the result is not a valid coverage,
    or a colour collapses to nothing.
    """
    tol = SMOOTH_CELL_FACTOR * cell_mm
    if tol <= 0 or not label_union:
        return label_union
    simplify_fn = getattr(shapely, "coverage_simplify", None)
    valid_fn = getattr(shapely, "coverage_is_valid", None)
    if simplify_fn is None:
        logger.info(
            "export3mf: shapely %s has no coverage_simplify (needs >= 2.1), "
            "edge smoothing skipped",
            shapely.__version__,
        )
        return label_union
    before = sum(g.area for g in label_union.values())
    try:
        noded = _node_coverage(label_union)
        if set(noded) != set(label_union) or abs(
            sum(g.area for g in noded.values()) - before
        ) > max(1e-6, 1e-9 * before):
            raise ValueError("noding changed the colour areas")
        keys = list(noded)
        if valid_fn is not None and not bool(np.all(valid_fn([noded[k] for k in keys]))):
            raise ValueError("colour polygons are not a valid coverage")
        out = list(simplify_fn([noded[k] for k in keys], tol))
        if any(g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") for g in out):
            raise ValueError("a colour collapsed during smoothing")
        if valid_fn is not None and not bool(np.all(valid_fn(out))):
            raise ValueError("smoothed polygons are not a valid coverage")
    except Exception as exc:
        logger.warning("export3mf: edge smoothing skipped (%s)", exc)
        return label_union
    smoothed = {k: orient(g.simplify(0.0, preserve_topology=True)) for k, g in zip(keys, out)}
    n_before = sum(len(p.exterior.coords) for k in keys for p in _geoms(noded[k]))
    n_after = sum(len(p.exterior.coords) for k in keys for p in _geoms(smoothed[k]))
    logger.info(
        "export3mf: edge smoothing (tol %.3f mm): exterior vertices %d -> %d, "
        "total area %.2f -> %.2f mm2",
        tol,
        n_before,
        n_after,
        before,
        sum(g.area for g in smoothed.values()),
    )
    return smoothed


def _grow_colour(geom, clip):
    """Grow a colour polygon by OVERLAP_MM, clipped to the footprint ``clip``
    (the silhouette itself never moves; only the borders between colours
    overlap)."""
    grown = geom.buffer(OVERLAP_MM, quad_segs=2).intersection(clip)
    polys = _poly_geoms(grown)
    if not polys:
        return geom
    return _clean_area(polys)


def _check_mesh(name: str, mesh: trimesh.Trimesh, area_mm2: float, thickness_mm: float) -> None:
    """Per-mesh verification: watertight and volume == polygon area x thickness."""
    if not mesh.is_watertight:
        raise RuntimeError(f"mesh '{name}' is not watertight")
    expected = area_mm2 * thickness_mm
    if abs(mesh.volume - expected) > max(1e-6, 1e-6 * expected):
        raise RuntimeError(
            f"volume mismatch for '{name}': mesh {mesh.volume:.4f} mm3 "
            f"!= polygon {expected:.4f} mm3"
        )


def build_model(
    rgba: np.ndarray,
    palette: list[tuple[int, int, int]],
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    toolheads: int,
    ring: RingOptions | None = None,
    backing: BackingOptions | None = None,
    progress_cb=None,
    nozzle_mm: float = DEFAULT_NOZZLE_MM,
) -> KeychainModel:
    """Build the extruded meshes in millimetres, split into beds.

    - The main piece (bed 0) holds the colours that fit the printer: when the
      palette is larger than the toolhead count, these are the toolhead-count
      colours with the most pixels assigned (the outline colour is whatever
      dominates, it is not identified separately).
    - Each remaining colour becomes its own piece on its own bed (bed 1, 2...).
    - Optional backing: one slab with the shape of the whole mask footprint,
      extruded from z=0 to its own thickness; the colour layer then sits on
      top of it (z from backing thickness up).
    - Optional ring: annulus at (fx, fy) of the image bbox, cropped away where
      it intersects the image; the inner hole stays empty (transparent). The
      ring spans the full keychain height (artwork thickness plus backing
      thickness when a backing is used).

    Features narrower than MIN_FEATURE_NOZZLE_FACTOR * ``nozzle_mm`` are
    merged into their neighbours first (prepare_labels).

    progress_cb(done, total, stage) reports progress (total is always 100);
    it may raise Cancelled, which propagates. Raises ValueError on empty
    input / hidden ring / a ring or backing colour that would need more
    toolheads than the printer has; RuntimeError on failed watertight or
    volume-consistency checks.
    """
    h_px, w_px = rgba.shape[:2]
    sx = width_mm / w_px
    sy = height_mm / h_px

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(int(100 * frac), 100, stage)

    labels, lstats = prepare_labels(
        rgba,
        palette,
        lattice_cell_mm(rgba.shape, width_mm, height_mm),
        min_feature_for(nozzle_mm),
        lambda d, t, s: _p(0.4 * d / t, s),
    )
    counts = lstats["counts"]
    used = [i for i, c in enumerate(counts) if c > 0]
    if not used:
        raise ValueError("no visible pixels match the palette")

    # bed split: main piece keeps the most-used colours up to the toolhead
    # count; the rest become separate pieces (one colour per extra bed)
    main_idx = rank_main_bed(counts, toolheads)
    allowed = set(accessory_colour_indices(counts, toolheads))
    for what, opt in (("backing", backing), ("key ring", ring)):
        if opt is not None and opt.color_idx not in allowed:
            raise ValueError(
                f"the {what} colour is not one of the {toolheads} colours on "
                "the main bed - pick one of the most used colours, or raise "
                "the toolheads to use"
            )
    extra_idx = [i for i in used if i not in set(main_idx)]
    if extra_idx:
        logger.info(
            "export3mf: %d palette colours > %d toolheads -> main bed colours %s, "
            "one extra bed each for %s",
            len(palette),
            toolheads,
            [i + 1 for i in main_idx],
            [i + 1 for i in extra_idx],
        )

    # merged mm polygon union per used colour label
    label_union: dict[int, object] = {}
    for n_done, idx in enumerate(used):
        _p(0.4 + 0.15 * n_done / len(used), "polygons")
        polys = _label_polygons(
            labels, idx, cell_px=COARSE_BLOCK_PX, clip_px=(w_px, h_px)
        )
        if not polys:
            continue
        # Scale to mm and flip Y so the image is not mirrored
        mm_polys = [
            affine_transform(p, [sx, 0.0, 0.0, -sy, 0.0, h_px * sy]) for p in polys
        ]
        merged = unary_union(mm_polys)
        # Drop the collinear duplicate vertices the rectangle union leaves
        # behind (they break trimesh's wall construction), and normalise ring
        # orientation reversed by the Y flip. simplify(0) does not move any
        # coordinates, so shared lattice edges stay exact.
        merged = orient(merged.simplify(0.0, preserve_topology=True))
        label_union[idx] = merged
        logger.info(
            "export3mf: colour %d -> %d geometry cell(s), area %.2f mm2",
            idx + 1,
            counts[idx],
            merged.area,
        )

    # smooth the staircase on all colours at once (shared edges stay shared)
    _p(0.55, "smooth")
    label_union = _smooth_coverage(
        label_union, COARSE_BLOCK_PX * max(sx, sy)
    )

    all_polys = [p for u in label_union.values() for p in _geoms(u)]
    mask_union = unary_union(all_polys)  # the rembg-mask silhouette in mm
    main_union = unary_union([label_union[i] for i in main_idx if i in label_union])

    z_col = float(backing.thickness_mm) if backing is not None else 0.0

    def _extrude_at(polys, th: float, idx: int, z0: float) -> tuple[list[trimesh.Trimesh], float]:
        solids, adj = _extrude_all(polys, th, idx)
        if z0:
            for m in solids:
                m.apply_translation((0.0, 0.0, z0))
        return solids, adj

    # ---- main piece: colour layer ----
    main_parts: list[tuple[int, str, trimesh.Trimesh]] = []
    main_area_adjust = 0.0
    done = 0
    # Grow every main-bed colour slightly into its neighbours so the sliced
    # toolpaths overlap instead of leaving a hairline gap at each border.
    if OVERLAP_MM > 0 and len(main_idx) > 1:
        grown = {
            i: _grow_colour(label_union[i], main_union)
            for i in main_idx
            if i in label_union
        }
    else:
        grown = {i: label_union[i] for i in main_idx if i in label_union}
    # the grown colours must still cover exactly the main footprint
    footprint_err = main_union.symmetric_difference(
        unary_union(list(grown.values()))
    ).area
    if footprint_err > max(1e-4, 1e-6 * main_union.area):
        raise RuntimeError(
            f"grown colours differ from the footprint by {footprint_err:.6f} mm2"
        )
    if OVERLAP_MM > 0 and len(main_idx) > 1:
        logger.info(
            "export3mf: colours grown by %.3f mm into neighbours (footprint "
            "error %.2e mm2)",
            OVERLAP_MM,
            footprint_err,
        )

    for idx in main_idx:
        merged = grown.get(idx)
        if merged is None:
            continue
        solids, adj = _extrude_at(_geoms(merged), thickness_mm, idx, z_col)
        main_area_adjust += adj
        done += 1
        if not solids:
            logger.warning("export3mf: colour %d produced no solids", idx + 1)
            continue
        mesh = _concat(solids)
        _check_mesh(f"color_{idx + 1}", mesh, merged.area + adj, thickness_mm)
        main_parts.append((idx, f"color_{idx + 1}", mesh))
        _p(0.6 + 0.3 * done / (len(used) + 1), "extrude")
    if not main_parts:
        raise ValueError("the main piece has no geometry")

    # colours on the main bed must cover the main footprint with no gaps; the
    # deliberate border overlap makes the summed volume slightly LARGER than
    # the footprint, so only the lower bound is checked here (the footprint
    # coverage itself was verified on the polygons above)
    main_color_volume = sum(m.volume for _, n, m in main_parts)
    expected_main = (main_union.area + main_area_adjust) * thickness_mm
    if main_color_volume < expected_main * (1.0 - 1e-4) - 1e-6:
        raise RuntimeError(
            f"main-bed volume {main_color_volume:.4f} mm3 < footprint union "
            f"{expected_main:.4f} mm3 (gaps)"
        )
    logger.info(
        "export3mf: colour overlap volume %.3f mm3 (%.2f%% of the footprint)",
        main_color_volume - expected_main,
        100.0 * (main_color_volume - expected_main) / max(expected_main, 1e-9),
    )

    # ---- centre the main piece on the origin (XY from colours only, so the
    # ring/backing never shift the artwork; base stays at its own z) ----
    mins = np.vstack([m.bounds[0] for _, _, m in main_parts])
    maxs = np.vstack([m.bounds[1] for _, _, m in main_parts])
    cx = (mins[:, 0].min() + maxs[:, 0].max()) / 2.0
    cy = (mins[:, 1].min() + maxs[:, 1].max()) / 2.0
    for _, _, mesh in main_parts:
        mesh.apply_translation((-cx, -cy, 0.0))
    mask_union = shp_translate(mask_union, xoff=-cx, yoff=-cy)

    # ---- backing: same shape as the mask footprint, solid colour, below ----
    if backing is not None:
        solids, adj = _extrude_all(_geoms(mask_union), backing.thickness_mm, backing.color_idx)
        if not solids:
            raise RuntimeError("backing produced no solids")
        mesh = _concat(solids)
        _check_mesh("backing", mesh, mask_union.area + adj, backing.thickness_mm)
        main_parts.append((backing.color_idx, "backing", mesh))
        logger.info(
            "export3mf: backing: colour %d, thickness %.1f mm, area %.2f mm2",
            backing.color_idx + 1,
            backing.thickness_mm,
            mask_union.area,
        )

    # ---- key ring: annulus cropped by the image silhouette ----
    if ring is not None:
        rx = (ring.fx - 0.5) * width_mm
        ry = (0.5 - ring.fy) * height_mm  # image fractions are top-down
        outer = Point(rx, ry).buffer(ring.outer_d_mm / 2.0, quad_segs=RING_QUAD_SEGS)
        inner = Point(rx, ry).buffer(ring.inner_d_mm / 2.0, quad_segs=RING_QUAD_SEGS)
        # crop the ring where it intersects the image: only the outer part
        # remains; the inner hole is empty (transparent) by construction
        # (the artwork is shrunk by OVERLAP_MM first, so the ring tucks under
        # the artwork edge instead of just touching it - no hairline gap)
        tuck = mask_union.buffer(-OVERLAP_MM) if OVERLAP_MM > 0 else mask_union
        ring_polys = _poly_geoms(outer.difference(inner).difference(tuck))
        ring_poly = _clean_area(ring_polys) if ring_polys else None
        if ring_poly is None or ring_poly.is_empty or ring_poly.area <= 0.0:
            raise ValueError(
                "the key ring is fully covered by the image - reposition it "
                "so part of it sticks out"
            )
        ring_area = ring_poly.area
        # the ring spans the FULL keychain height: artwork thickness plus
        # backing thickness when a backing is used (from z=0 to the top)
        ring_th = thickness_mm + z_col
        solids, adj = _extrude_at(_geoms(ring_poly), ring_th, ring.color_idx, 0.0)
        if not solids:
            raise RuntimeError("the key ring produced no solids")
        mesh = _concat(solids)
        _check_mesh("ring", mesh, ring_area + adj, ring_th)
        main_parts.append((ring.color_idx, "ring", mesh))
        logger.info(
            "export3mf: ring: colour %d, OD %.1f mm, ID %.1f mm, height %.1f mm "
            "at (%.1f, %.1f), visible area %.2f mm2",
            ring.color_idx + 1,
            ring.outer_d_mm,
            ring.inner_d_mm,
            ring_th,
            rx,
            ry,
            ring_area,
        )

    _p(0.9, "extrude")
    pieces: list[Piece] = [Piece(bed=0, parts=main_parts)]

    # ---- extra colours: one object per colour, one bed per object ----
    for idx in extra_idx:
        _p(0.9, "extrude")
        merged = label_union.get(idx)
        if merged is None:
            continue
        solids, adj = _extrude_all(_geoms(merged), thickness_mm, idx)
        if not solids:
            logger.warning("export3mf: colour %d produced no solids", idx + 1)
            continue
        mesh = _concat(solids)
        _check_mesh(f"color_{idx + 1}", mesh, merged.area + adj, thickness_mm)
        b = mesh.bounds  # centre each extra piece on its own origin
        mesh.apply_translation(
            (-(b[0][0] + b[1][0]) / 2.0, -(b[0][1] + b[1][1]) / 2.0, 0.0)
        )
        # bed = next free bed (not k + 1): a skipped colour must not leave a
        # gap, the plate blocks are indexed by bed number
        pieces.append(
            Piece(bed=len(pieces), parts=[(idx, f"color_{idx + 1}", mesh)])
        )

    total_volume = sum(m.volume for pc in pieces for (_i, _n, m) in pc.parts)
    logger.info(
        "export3mf: checks passed: %d watertight meshes over %d bed(s), "
        "mask union area %.2f mm2, total volume %.2f mm3",
        sum(len(pc.parts) for pc in pieces),
        len(pieces),
        mask_union.area,
        total_volume,
    )

    thumbnail = _render_top_view(
        labels,
        palette,
        main_idx,
        (w_px, h_px),
        width_mm,
        height_mm,
        (ring, palette[ring.color_idx]) if ring is not None else None,
    )
    _p(1.0, "done")
    return KeychainModel(
        pieces=pieces,
        width_mm=width_mm,
        height_mm=height_mm,
        thickness_mm=thickness_mm,
        union_area_mm2=mask_union.area,
        total_volume_mm3=total_volume,
        thumbnail=thumbnail,
    )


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


# ---------------- 3MF project zip surgery ----------------
# Layout mirrors what Snapmaker Orca itself writes (studied from
# ref/Cubes.3mf and ref/multi plate.3mf, saved by Snapmaker_Orca-2.4.1):
#   - 3D/3dmodel.model: one logical object per bed with <components> whose
#     <component p:path objectid p:UUID> point into the sub-model file;
#     one <build><item> per bed, placed at bed-centre + bed_index *
#     (bed width + gap) in virtual space
#   - 3D/Objects/<name>.model: the actual volume meshes (objects id 1..N)
#   - 3D/_rels/3dmodel.model.rels: relationships for the sub-model files
#   - Metadata/model_settings.config: <object> block per bed with
#     <part subtype="normal_part"> carrying per-part <metadata key=
#     "extruder">; one <plate> block per bed (extra plates copy the
#     template plate but drop the thumbnail metadata); <assemble_item> per bed
#   - Volume ids are 1..N; the logical object ids follow (N+1...); part ids
#     run across all objects (as Orca numbers them).


def _bed_info(project_txt: str) -> tuple[float, float, float]:
    """Centre and width of the printable area defined by the template."""
    try:
        cfg = json.loads(project_txt)
        area = cfg.get("printable_area", [])
        xs, ys = [], []
        for corner in area:
            x, y = corner.split("x")
            xs.append(float(x))
            ys.append(float(y))
        if xs and ys:
            return (
                (min(xs) + max(xs)) / 2.0,
                (min(ys) + max(ys)) / 2.0,
                max(xs) - min(xs),
            )
    except Exception:
        logger.warning("export3mf: could not parse printable_area, using (135, 136, 270)")
    return 135.0, 136.0, 270.0  # Snapmaker U1 fallback


# Arrays in project_settings.config whose length happens to equal the
# template's filament slot count but are NOT per-filament settings — they
# must never be touched by the per-filament sync below.
_NOT_FILAMENT_ARRAYS = {"printable_area"}


def _sync_project_filaments(project_txt: str, palette) -> tuple[str, int]:
    """Synchronise every per-filament array in project_settings.config.

    Every per-filament array — profile name (filament_settings_id),
    filament_ids, type, temperatures, flows, speeds, retraction, ... —
    must carry one entry per filament slot, not just filament_colour: the
    palette may be longer than the template's slot list (extra colours
    print on their own beds), and Orca then invents a project profile for
    the extra slots (seen on sonic.3mf: colour 5 red showed profile
    "(sonic.3mf)" because only filament_colour had 5 entries).

    All per-filament arrays are set to the **first filament's value**
    (the profile the user saved in the template), extended to the slot
    count; filament_colour / filament_multi_colors instead carry the
    palette colours, so slots beyond the printer's nozzle count still
    resolve to the correct colour. Returns (new_text, slots).
    """
    cfg = json.loads(project_txt)
    colour = cfg.get("filament_colour")
    if not isinstance(colour, list) or not colour:
        raise RuntimeError("template project settings has no filament_colour entry")
    colours = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]
    old_slots = len(colour)
    new_slots = max(old_slots, len(colours))
    if new_slots > old_slots:
        logger.info(
            "export3mf: extending filament slots from %d to %d",
            old_slots,
            new_slots,
        )
    merged_colours = colours + colour[len(colours) :]  # keep template extras
    cfg["filament_colour"] = merged_colours
    if isinstance(cfg.get("filament_multi_colors"), list):
        cfg["filament_multi_colors"] = merged_colours
    synced = 0
    for key, value in cfg.items():
        if key in ("filament_colour", "filament_multi_colors"):
            continue
        if key in _NOT_FILAMENT_ARRAYS:
            continue
        if isinstance(value, list) and len(value) == old_slots and value:
            cfg[key] = [copy.deepcopy(value[0]) for _ in range(new_slots)]
            synced += 1
    logger.info(
        "export3mf: synchronised %d per-filament arrays to the first "
        "filament profile across %d slots",
        synced,
        new_slots,
    )
    return json.dumps(cfg, indent=4, ensure_ascii=False), new_slots


def _puid(counter: int) -> str:
    """p:UUID like Orca writes them: an 8-hex counter then a random tail."""
    return f"{counter:08x}-{str(uuidlib.uuid4())[9:]}"


def _placement(bed: tuple[float, float]) -> str:
    """Transform string as Orca writes it (identity rotation, translate to bed)."""
    return f"1 0 0 0 1 0 0 0 1 {bed[0]:.6f} {bed[1]:.6f} 0"


def _model_xml(
    model: KeychainModel, bed: tuple[float, float], bed_w: float
) -> tuple[bytes, bytes, list[str]]:
    """Build 3D/3dmodel.model and the sub-model file (Orca split layout).

    Returns (main_model_bytes, submodel_bytes, logical object ids per piece).
    """
    all_parts = [(pi, part) for pi, pc in enumerate(model.pieces) for part in pc.parts]
    n_vol = len(all_parts)

    M = f"{{{_NS_MODEL}}}"
    P = f"{{{_NS_P}}}"

    # ---- sub-model: the actual meshes, objects id 1..N ----
    sub = ET.Element(
        f"{M}model",
        {
            "unit": "millimeter",
            "{http://www.w3.org/XML/1998/namespace}lang": "en-US",
            "requiredextensions": "p",
        },
    )
    ver = ET.SubElement(sub, f"{M}metadata", {"name": "Snapmaker_Orca:3mfVersion"})
    ver.text = "1"
    sub_res = ET.SubElement(sub, f"{M}resources")
    vol_ids: list[list[str]] = [[] for _ in model.pieces]  # volume ids per piece
    for i, (pi, (_idx, _name, mesh)) in enumerate(all_parts):
        vid = str(1 + i)
        vol_ids[pi].append(vid)
        obj = ET.SubElement(
            sub_res,
            f"{M}object",
            {"id": vid, f"{P}UUID": _puid((1 + i) << 16), "type": "model"},
        )
        meshel = ET.SubElement(obj, f"{M}mesh")
        verts = ET.SubElement(meshel, f"{M}vertices")
        for x, y, z in mesh.vertices:
            ET.SubElement(
                verts,
                f"{M}vertex",
                {"x": f"{x:.6f}", "y": f"{y:.6f}", "z": f"{z:.6f}"},
            )
        tris = ET.SubElement(meshel, f"{M}triangles")
        for a, b, c in mesh.faces:
            ET.SubElement(
                tris,
                f"{M}triangle",
                {"v1": str(a), "v2": str(b), "v3": str(c)},
            )
    ET.SubElement(sub, f"{M}build")

    # ---- main model: one logical object per bed ----
    main = ET.Element(
        f"{M}model",
        {
            "unit": "millimeter",
            "{http://www.w3.org/XML/1998/namespace}lang": "en-US",
            "requiredextensions": "p",
        },
    )
    meta = ET.SubElement(main, f"{M}metadata", {"name": "Application"})
    meta.text = "Keychain Generator"
    ver = ET.SubElement(main, f"{M}metadata", {"name": "Snapmaker_Orca:3mfVersion"})
    ver.text = "1"
    resources = ET.SubElement(main, f"{M}resources")
    logical_ids: list[str] = []
    for pi, pc in enumerate(model.pieces):
        lid = str(n_vol + 1 + pi)
        logical_ids.append(lid)
        obj = ET.SubElement(
            resources,
            f"{M}object",
            {"id": lid, f"{P}UUID": _puid(1 + pi), "type": "model"},
        )
        comps = ET.SubElement(obj, f"{M}components")
        for vid in vol_ids[pi]:
            ET.SubElement(
                comps,
                f"{M}component",
                {
                    f"{P}path": SUBMODEL_PATH,
                    "objectid": vid,
                    f"{P}UUID": _puid(int(vid) << 16),
                    "transform": "1 0 0 0 1 0 0 0 1 0 0 0",
                },
            )
    # build items: beds laid out side by side in virtual space, like Orca
    # does in ref/multi plate.3mf (bed centre + bed_index * (bed width + gap))
    build = ET.SubElement(main, f"{M}build", {f"{P}UUID": str(uuidlib.uuid4())})
    for pi, lid in enumerate(logical_ids):
        bx = bed[0] + pi * (bed_w + BED_GAP_MM)
        ET.SubElement(
            build,
            f"{M}item",
            {
                "objectid": lid,
                f"{P}UUID": _puid(n_vol + 1 + pi),
                "transform": _placement((bx, bed[1])),
                "printable": "1",
            },
        )
    return (
        ET.tostring(main, encoding="UTF-8", xml_declaration=True),
        ET.tostring(sub, encoding="UTF-8", xml_declaration=True),
        logical_ids,
    )


def _rels_xml() -> bytes:
    root = ET.Element("Relationships", xmlns=_NS_RELS)
    ET.SubElement(
        root,
        "Relationship",
        {"Target": SUBMODEL_PATH, "Id": "rel-1", "Type": _TYPE_MODEL},
    )
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)


def _set_plate_filament_maps(plate_el, slots: int) -> None:
    """Give the plate one filament_maps entry per filament slot.

    Slots beyond the printer's nozzle count must still map to a valid
    nozzle so extra-bed colours resolve to the right colour (Orca format
    from ref/multi plate.3mf: mode "Auto For Flush", maps = space-
    separated 1-based nozzle indices; Orca recomputes the mapping for
    that mode, the stored value only keeps the entry count consistent).
    """
    maps_value = " ".join(["1"] * slots)
    for md in plate_el.findall("metadata"):
        if md.get("key") == "filament_maps":
            md.set("value", maps_value)
            return
    ET.SubElement(
        plate_el, "metadata", {"key": "filament_map_mode", "value": "Auto For Flush"}
    )
    ET.SubElement(plate_el, "metadata", {"key": "filament_maps", "value": maps_value})


def _parts_xml(
    template_parts: bytes,
    model: KeychainModel,
    logical_ids: list[str],
    slots: int,
) -> bytes:
    """Rewrite Metadata/model_settings.config (Orca format, per the ref files)."""
    root = ET.fromstring(template_parts)
    plate = root.find("plate")
    assemble = root.find("assemble")
    if plate is None or assemble is None:
        raise RuntimeError("template part settings has no plate/assemble element")

    # the template plate may carry demo instances; start clean
    for mi in plate.findall("model_instance"):
        plate.remove(mi)
    for ai in assemble.findall("assemble_item"):
        assemble.remove(ai)

    # <object> blocks (one per bed) go before the plate blocks; part ids run
    # across all objects (Orca numbering, ref/multi plate.3mf)
    insert_at = 0
    part_id = 0
    for pc, lid in zip(model.pieces, logical_ids):
        obj = ET.Element("object", {"id": lid})
        root.insert(insert_at, obj)
        insert_at += 1
        name = "keychain" if pc.bed == 0 else f"keychain_colour_{pc.parts[0][0] + 1}"
        ET.SubElement(obj, "metadata", {"key": "name", "value": name})
        # Orca's 3MF importer (bbs_3mf.cpp) erases the part-level extruder of
        # objects with exactly ONE volume and uses the object-level extruder
        # instead (0 or beyond the filament count forces filament 1). Extra
        # beds are single-part objects, so the colour must live at object
        # level here — otherwise they always render in filament 1's colour
        # (seen on sonic: plate-2 red shoes showed up blue).
        default_extruder = str(pc.parts[0][0] + 1) if len(pc.parts) == 1 else "0"
        ET.SubElement(obj, "metadata", {"key": "extruder", "value": default_extruder})
        for idx, part_name, _mesh in pc.parts:
            part_id += 1
            part = ET.SubElement(
                obj, "part", {"id": str(part_id), "subtype": "normal_part"}
            )
            ET.SubElement(part, "metadata", {"key": "name", "value": part_name})
            ET.SubElement(
                part,
                "metadata",
                {"key": "matrix", "value": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"},
            )
            # Orca full-volume extruder setting: 1-based slot, 0 = auto
            ET.SubElement(
                part, "metadata", {"key": "extruder", "value": str(idx + 1)}
            )
            ET.SubElement(
                part,
                "mesh_stat",
                {
                    "edges_fixed": "0",
                    "degenerate_facets": "0",
                    "facets_removed": "0",
                    "facets_reversed": "0",
                    "backwards_edges": "0",
                },
            )

    # one <plate> block per bed: bed 0 keeps the template plate (its
    # thumbnails are real); extra beds copy it without thumbnail metadata
    plate_blocks = [plate]
    insert_idx = list(root).index(plate) + 1
    for pc in model.pieces[1:]:
        extra = copy.deepcopy(plate)
        for md in extra.findall("metadata"):
            if md.get("key") in (
                "plater_id",
                "thumbnail_file",
                "thumbnail_no_light_file",
                "top_file",
                "pick_file",
            ):
                extra.remove(md)
        ET.SubElement(
            extra, "metadata", {"key": "plater_id", "value": str(pc.bed + 1)}
        )
        plate_blocks.append(extra)
        root.insert(insert_idx, extra)
        insert_idx += 1

    for pc, lid in zip(model.pieces, logical_ids):
        mi = ET.SubElement(plate_blocks[pc.bed], "model_instance")
        ET.SubElement(mi, "metadata", {"key": "object_id", "value": lid})
        ET.SubElement(mi, "metadata", {"key": "instance_id", "value": "0"})
        ET.SubElement(mi, "metadata", {"key": "identify_id", "value": str(1 + pc.bed)})
        ET.SubElement(
            assemble,
            "assemble_item",
            {
                "object_id": lid,
                "instance_id": "0",
                "transform": "1 0 0 0 1 0 0 0 1 0 0 0",
                "offset": "0 0 0",
            },
        )
    for pb in plate_blocks:
        _set_plate_filament_maps(pb, slots)
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)


def write_3mf(template_path, out_path, model: KeychainModel, palette, progress_cb=None) -> None:
    """Write the output 3MF from the template, replacing/adding five entries
    and the colour thumbnails. progress_cb(done, total=100, stage) may raise
    Cancelled; no partial file is left behind in that case."""

    def _p(done: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(done, 100, stage)

    with zipfile.ZipFile(template_path) as zin:
        infos = zin.infolist()
        payload = {info.filename: zin.read(info.filename) for info in infos}
    for entry in (MODEL_ENTRY, PARTS_ENTRY, PROJECT_ENTRY):
        if entry not in payload:
            raise RuntimeError(f"template is missing {entry}")

    project_txt = payload[PROJECT_ENTRY].decode("utf-8", "surrogateescape")
    project_new, slots = _sync_project_filaments(project_txt, palette)
    json.loads(project_new)  # must still parse
    bx, by, bed_w = _bed_info(project_new)
    bed = (bx, by)
    logger.info(
        "export3mf: %d palette color(s) into %d filament slots, bed center "
        "(%.1f, %.1f) width %.1f, %d bed(s)",
        len(palette),
        slots,
        bx,
        by,
        bed_w,
        len(model.pieces),
    )

    model_bytes, submodel_bytes, logical_ids = _model_xml(model, bed, bed_w)
    replacements = {
        MODEL_ENTRY: model_bytes,
        PARTS_ENTRY: _parts_xml(payload[PARTS_ENTRY], model, logical_ids, slots),
        PROJECT_ENTRY: project_new.encode("utf-8", "surrogateescape"),
    }
    extras = {SUBMODEL_ENTRY: submodel_bytes, SUBMODEL_RELS_ENTRY: _rels_xml()}
    thumbs = _thumbnail_replacements(payload, model)
    replacements.update(thumbs)
    thumb_sizes = {n: Image.open(io.BytesIO(b)).size for n, b in thumbs.items()}

    # Written to a temporary file beside the target and verified first, then
    # moved into place: a failed write/verification never leaves a broken
    # 3MF behind or destroys a previously saved one.
    out_path = os.fspath(out_path)
    fd, tmp_path = tempfile.mkstemp(
        suffix=".3mf.tmp", dir=os.path.dirname(os.path.abspath(out_path))
    )
    os.close(fd)
    try:
        _p(10, "write")
        _write_zip(tmp_path, infos, payload, replacements, extras)
        _p(70, "verify")
        _verify(tmp_path, palette, model.part_count, len(model.pieces), thumb_sizes)
        _p(95, "save")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    logger.info("export3mf: saved %s", out_path)


def _write_zip(path, infos, payload, replacements, extras) -> None:
    # Same entry order and per-entry compression as the template; the two new
    # sub-model entries go right after 3D/3dmodel.model (as Orca orders them).
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in infos:
            data = replacements.get(info.filename, payload[info.filename])
            new_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            new_info.compress_type = info.compress_type
            new_info.external_attr = info.external_attr
            zout.writestr(new_info, data)
            if info.filename == MODEL_ENTRY:
                for name in (SUBMODEL_RELS_ENTRY, SUBMODEL_ENTRY):
                    ni = zipfile.ZipInfo(name, date_time=info.date_time)
                    ni.compress_type = info.compress_type
                    ni.external_attr = info.external_attr
                    zout.writestr(ni, extras[name])


def _verify(out_path, palette, n_parts: int, n_beds: int, thumb_sizes=None) -> None:
    """Post-write checks (REQUIREMENTS.md §8 step 11)."""
    with zipfile.ZipFile(out_path) as zf:
        names = zf.namelist()
        model_bytes = zf.read(MODEL_ENTRY)
        sub_bytes = zf.read(SUBMODEL_ENTRY)
        rels_bytes = zf.read(SUBMODEL_RELS_ENTRY)
        parts_bytes = zf.read(PARTS_ENTRY)
        project_bytes = zf.read(PROJECT_ENTRY)
        thumb_data = {n: zf.read(n) for n in (thumb_sizes or {})}
    for name, size in (thumb_sizes or {}).items():
        try:
            img = Image.open(io.BytesIO(thumb_data[name]))
            img.verify()
        except Exception as exc:
            raise RuntimeError(f"thumbnail {name} is not a valid PNG: {exc}") from exc
        if img.format != "PNG" or img.size != tuple(size):
            raise RuntimeError(
                f"thumbnail {name} is {img.format} {img.size}, expected PNG {tuple(size)}"
            )
    for blob in (model_bytes, sub_bytes, rels_bytes, parts_bytes):
        ET.fromstring(blob)
    project = json.loads(project_bytes.decode("utf-8", "surrogateescape"))
    want = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]
    n = len(want)
    got = project["filament_colour"][:n]
    if got != want:
        raise RuntimeError(f"filament colours not in place: {got} != {want}")
    # profile sync (REQUIREMENTS §8): the per-filament profile arrays must
    # cover every palette slot and carry the first filament's values
    for key in ("filament_settings_id", "filament_ids", "filament_type"):
        value = project.get(key)
        if not isinstance(value, list) or len(value) < n:
            raise RuntimeError(f"per-filament array {key} shorter than the palette")
        if value[:n] != [value[0]] * n:
            raise RuntimeError(
                f"per-filament array {key} not synced to the first filament"
            )
    multi = project.get("filament_multi_colors")
    if isinstance(multi, list) and multi[:n] != want:
        raise RuntimeError(
            f"filament_multi_colors not in place: {multi[:n]} != {want}"
        )

    ns = {"m": _NS_MODEL, "p": _NS_P}
    subroot = ET.fromstring(sub_bytes)
    vols = subroot.findall("m:resources/m:object", ns)
    tris = sum(len(o.findall("m:mesh/m:triangles/m:triangle", ns)) for o in vols)
    verts = sum(len(o.findall("m:mesh/m:vertices/m:vertex", ns)) for o in vols)
    if len(vols) != n_parts or tris == 0:
        raise RuntimeError(
            f"sub-model has {len(vols)} objects / {tris} triangles, "
            f"expected {n_parts} parts"
        )

    mroot = ET.fromstring(model_bytes)
    comps = mroot.findall("m:resources/m:object/m:components/m:component", ns)
    if len(comps) != n_parts:
        raise RuntimeError(f"main model has {len(comps)} components")
    for c in comps:
        target = c.get(f"{{{_NS_P}}}path", "").lstrip("/")
        if target not in names:
            raise RuntimeError(f"component path {target!r} missing from zip")
    items = mroot.findall("m:build/m:item", ns)
    if len(items) != n_beds:
        raise RuntimeError(f"expected {n_beds} build items, found {len(items)}")

    relroot = ET.fromstring(rels_bytes)
    rels = relroot.findall(
        f"{{{_NS_RELS}}}Relationship"
    )
    if not any(r.get("Target", "").lstrip("/") == SUBMODEL_ENTRY for r in rels):
        raise RuntimeError("sub-model relationship missing")

    proot = ET.fromstring(parts_bytes)
    parts = proot.findall("object/part")
    if len(parts) != n_parts:
        raise RuntimeError(
            f"part settings has {len(parts)} parts, expected {n_parts}"
        )
    extruders = [
        m.get("value")
        for p in parts
        for m in p.findall("metadata")
        if m.get("key") == "extruder"
    ]
    if len(extruders) != n_parts:
        raise RuntimeError("some parts have no extruder assignment")
    # single-part bed objects take their colour from the OBJECT-level
    # extruder (Orca erases the part value on import), so it must carry the
    # part's palette slot, not 0 (REQUIREMENTS §8)
    for obj in proot.findall("object"):
        obj_parts = obj.findall("part")
        if len(obj_parts) != 1:
            continue
        obj_ex = [
            m.get("value")
            for m in obj.findall("metadata")
            if m.get("key") == "extruder"
        ]
        part_ex = [
            m.get("value")
            for m in obj_parts[0].findall("metadata")
            if m.get("key") == "extruder"
        ]
        if part_ex and obj_ex != part_ex:
            raise RuntimeError(
                f"single-part object {obj.get('id')} has object extruder "
                f"{obj_ex}, must match the part extruder {part_ex}"
            )
    if len(proot.findall("plate")) != n_beds:
        raise RuntimeError(
            f"part settings has {len(proot.findall('plate'))} plates, expected {n_beds}"
        )
    if len(proot.findall("plate/model_instance")) != n_beds:
        raise RuntimeError("one plate model_instance per bed required")
    for pb in proot.findall("plate"):
        maps = [
            md.get("value", "")
            for md in pb.findall("metadata")
            if md.get("key") == "filament_maps"
        ]
        if not maps or len(maps[0].split()) < n:
            raise RuntimeError(
                "plate filament_maps must cover every palette slot "
                "(slots beyond the nozzle count need a nozzle mapping)"
            )
    if len(proot.findall("assemble/assemble_item")) != n_beds:
        raise RuntimeError("one assemble_item per bed required")
    logger.info(
        "export3mf: verified %s: %d entries, xml/json parse ok, palette ok, "
        "%d beds, %d volume objects / %d verts / %d triangles, extruders=%s",
        out_path,
        len(names),
        n_beds,
        len(vols),
        verts,
        tris,
        extruders,
    )
