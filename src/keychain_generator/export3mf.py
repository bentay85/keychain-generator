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
import uuid as uuidlib
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass

import numpy as np
import trimesh
from shapely.affinity import affine_transform, translate as shp_translate
from shapely.geometry import Point, box
from shapely.ops import orient, unary_union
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


def cleanup_labels(labels: np.ndarray) -> np.ndarray:
    """Absorb tiny same-colour islands into the surrounding colour.

    A connected component (4-connected, matching the polygon lattice) with
    fewer than ``max(MIN_COMPONENT_PX, SPECK_FRACTION * opaque pixels)``
    pixels is print noise (anti-aliasing / JPEG-style streaks): its pixels
    are reassigned to the colour it shares the **longest border** with
    (counting shared border edges, not per-pixel votes, places streaks that
    straddle two regions on the correct side; ties resolve to the lowest
    palette index). A component surrounded only by transparent pixels is
    deleted instead — those export as loose islands floating on the bed.
    Pixels are reassigned, never duplicated, so the no-gaps / no-overlaps
    invariant holds.

    Everything inside the component loop is vectorised over numpy arrays
    (per-component full-array scans and per-pixel Python were what stalled
    the sonic export on a noisy 1 MP image), so thousands of specks cost
    milliseconds.
    """
    structure = 1  # 4-connectivity, matching the polygon lattice
    h, w = labels.shape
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
            # All pixels of all small components, once (row-major); border
            # lengths per (component, neighbour label) accumulate as one
            # count per touching pixel pair == border length in lattice
            # units. Key layout: comp_id * nkeys + (neighbour label + 1).
            sel = np.isin(comp_ids, small)
            pr, pc = np.nonzero(sel)
            cid = comp_ids[pr, pc]
            border = np.zeros((n + 1, nkeys), dtype=np.int64)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = pr + dr, pc + dc
                inb = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                nv = labels[rr[inb], cc[inb]]
                keep = nv != lab  # same-component neighbours are not borders
                key = cid[inb][keep] * nkeys + (nv[keep] + 1)
                border += np.bincount(key, minlength=(n + 1) * nkeys).reshape(
                    n + 1, nkeys
                )
            # per-component winning neighbour colour (-1 = only transparent)
            rows = border[small, 1:]
            new_lab = np.full(n + 1, -1, dtype=labels.dtype)
            new_lab[small] = np.where(
                rows.any(axis=1), rows.argmax(axis=1), -1
            ).astype(labels.dtype)
            targets = new_lab[cid]
            labels[pr, pc] = targets
            deleted_total += int(np.count_nonzero(targets < 0))
            absorbed_total += int(np.count_nonzero(targets >= 0))
            changed += int(targets.size)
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

    progress_cb(stage_done, stage_total, stage_name) reports coarse progress.
    Raises ValueError on empty input / hidden ring; RuntimeError on failed
    watertight or volume-consistency checks.
    """
    h_px, w_px = rgba.shape[:2]
    labels = cleanup_labels(coarsen_labels(label_grid(rgba, palette), COARSE_BLOCK_PX))
    sx = width_mm / w_px
    sy = height_mm / h_px

    counts = [int(np.count_nonzero(labels == i)) for i in range(len(palette))]
    used = [i for i, c in enumerate(counts) if c > 0]
    if not used:
        raise ValueError("no visible pixels match the palette")

    # bed split: main piece keeps the most-used colours up to the toolhead
    # count; the rest become separate pieces (one colour per extra bed)
    if len(palette) > toolheads:
        main_idx = sorted(sorted(used, key=lambda i: -counts[i])[:toolheads])
    else:
        main_idx = list(used)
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
    for idx in used:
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
    for idx in main_idx:
        merged = label_union.get(idx)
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
        if progress_cb is not None:
            progress_cb(done, len(used) + 2, "extrude")
    if not main_parts:
        raise ValueError("the main piece has no geometry")

    # colours on the main bed must tile the main footprint with no gaps
    main_color_volume = sum(m.volume for _, n, m in main_parts)
    expected_main = (main_union.area + main_area_adjust) * thickness_mm
    if abs(main_color_volume - expected_main) > max(1e-6, 1e-6 * expected_main):
        raise RuntimeError(
            f"main-bed volume {main_color_volume:.4f} mm3 != footprint union "
            f"{expected_main:.4f} mm3 (gaps or overlaps)"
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
        ring_poly = orient(outer.difference(inner).difference(mask_union))
        if ring_poly.is_empty or ring_poly.area <= 0.0:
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
        if progress_cb is not None:
            progress_cb(done + 1, len(used) + 2, "extrude")

    pieces: list[Piece] = [Piece(bed=0, parts=main_parts)]

    # ---- extra colours: one object per colour, one bed per object ----
    for k, idx in enumerate(extra_idx):
        merged = label_union[idx]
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
        pieces.append(Piece(bed=k + 1, parts=[(idx, f"color_{idx + 1}", mesh)]))

    total_volume = sum(m.volume for pc in pieces for (_i, _n, m) in pc.parts)
    logger.info(
        "export3mf: checks passed: %d watertight meshes over %d bed(s), "
        "mask union area %.2f mm2, total volume %.2f mm3",
        sum(len(pc.parts) for pc in pieces),
        len(pieces),
        mask_union.area,
        total_volume,
    )

    return KeychainModel(
        pieces=pieces,
        width_mm=width_mm,
        height_mm=height_mm,
        thickness_mm=thickness_mm,
        union_area_mm2=mask_union.area,
        total_volume_mm3=total_volume,
    )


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
    all_parts = [(pc, part) for pc in model.pieces for part in pc.parts]
    n_vol = len(all_parts)
    # volume ids per piece, in all_parts order
    vol_ids: list[list[str]] = []
    offset = 0
    for pc in model.pieces:
        vol_ids.append([str(1 + i) for i in range(offset, offset + len(pc.parts))])
        offset += len(pc.parts)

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
    vol_ids: list[list[str]] = []  # volume ids per piece
    for pc in model.pieces:
        vol_ids.append([])
    for i, (pc, (_idx, _name, mesh)) in enumerate(all_parts):
        vid = str(1 + i)
        vol_ids[model.pieces.index(pc)].append(vid)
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


def write_3mf(template_path, out_path, model: KeychainModel, palette) -> None:
    """Write the output 3MF from the template, replacing/adding five entries."""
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

    # Same entry order and per-entry compression as the template; the two new
    # sub-model entries go right after 3D/3dmodel.model (as Orca orders them).
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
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

    _verify(out_path, palette, model.part_count, len(model.pieces))


def _verify(out_path, palette, n_parts: int, n_beds: int) -> None:
    """Post-write checks (REQUIREMENTS.md §8 step 11)."""
    with zipfile.ZipFile(out_path) as zf:
        names = zf.namelist()
        model_bytes = zf.read(MODEL_ENTRY)
        sub_bytes = zf.read(SUBMODEL_ENTRY)
        rels_bytes = zf.read(SUBMODEL_RELS_ENTRY)
        parts_bytes = zf.read(PARTS_ENTRY)
        project_bytes = zf.read(PROJECT_ENTRY)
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
