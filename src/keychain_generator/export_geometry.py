"""Lattice polygons, extrusion and mesh checks for the colour layers."""

from __future__ import annotations

import logging

import numpy as np
import shapely
import trimesh
from shapely.geometry import box
from shapely.ops import orient, polygonize, unary_union

logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import (
    OVERLAP_MM,
    POLYGON_MICRO_INSET_MM,
    SMOOTH_CELL_FACTOR,
)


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
