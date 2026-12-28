"""Polygons of the colours: from the label lattice to smooth outlines."""

from __future__ import annotations

import logging

import numpy as np
import shapely
from shapely.geometry import box
from scipy.ndimage import gaussian_filter1d
from shapely.ops import linemerge, orient, polygonize, unary_union

from .export_constants import (
    SMOOTH_CELL_FACTOR,
    SMOOTH_REACHES,
)

logger = logging.getLogger("keychain_generator.export3mf")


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


def _even_out(arc, closed: bool, reach: float, cell_mm: float):
    """One border without its staircase. Its ends stay where they are."""
    n = int(np.ceil(arc.length / (0.5 * cell_mm)))
    sigma = min(2.0 * reach, n / 12.0)
    if n < 8 or sigma <= 0:
        return arc
    pts = shapely.get_coordinates(
        shapely.line_interpolate_point(arc, np.linspace(0.0, arc.length, n + 1))
    )
    if closed:
        pts = gaussian_filter1d(pts[:-1], sigma, axis=0, mode="wrap")
        pts = np.vstack([pts, pts[:1]])
    else:
        k = min(n, int(4 * sigma) + 1)  # mirrored through its ends
        first, last = pts[0].copy(), pts[-1].copy()
        pts = np.vstack([2 * first - pts[k:0:-1], pts, 2 * last - pts[-2 : -k - 2 : -1]])
        pts = gaussian_filter1d(pts, sigma, axis=0)[k : k + n + 1]
        pts[0], pts[-1] = first, last
    return shapely.LineString(pts).simplify(0.08 * cell_mm)


def _crossing(arcs: np.ndarray, ends: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """Indices of the borders that touch themselves or others away from
    their ends."""
    bad = ~shapely.is_simple(arcs)
    i, j = shapely.STRtree(arcs).query(arcs, predicate="intersects")
    i, j = i[i < j], j[i < j]
    common = shapely.intersection(arcs[i], arcs[j])
    for a, b, g in zip(i, j, common):
        points = shapely.get_coordinates(g)
        for own, free in ((ends[a], closed[a]), (ends[b], closed[b])):
            if g.length > 0 or free or not all(
                np.abs(own - p).max(1).min() < 1e-9 for p in points
            ):
                bad[a] = bad[b] = True
    return np.flatnonzero(bad)


def _smooth_arcs(noded: dict, cell_mm: float) -> dict:
    """Round the staircase out of the borders. Every border between two
    corners, where three areas meet, is evened out along its length once, so
    both sides still share it. Where borders would cross they are evened out
    less. Raises ValueError if that does not work out."""
    network = unary_union([g.boundary for g in noded.values()])
    merged = linemerge(network) if network.geom_type != "LineString" else network
    raw = np.array(list(getattr(merged, "geoms", [merged])), dtype=object)
    ends = np.array([[a.coords[0], a.coords[-1]] for a in raw])
    # a loop that starts at a corner of others must stay there
    _u, which, times = np.unique(
        ends.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    closed = shapely.is_ring(raw) & (times[which.reshape(-1, 2)[:, 0]] == 2)
    level = np.zeros(len(raw), int)
    reaches = (*SMOOTH_REACHES, 0.0)
    arcs = raw.copy()
    todo = np.arange(len(raw))
    for _ in range(20):
        for i in todo:
            arcs[i] = _even_out(raw[i], closed[i], reaches[level[i]], cell_mm)
        bad = _crossing(arcs, ends, closed)
        if not bad.size:
            break
        todo = bad[level[bad] < len(reaches) - 1]
        if not todo.size:
            raise ValueError("borders cross")
        level[todo] += 1
    else:
        raise ValueError("borders cross")
    if level.any():
        logger.info("export3mf: %d of %d border(s) smoothed less", (level > 0).sum(), len(raw))
    faces = list(polygonize(unary_union(list(arcs))))
    if len(faces) != len(list(polygonize(network))):
        raise ValueError("areas were joined or split")
    points = shapely.point_on_surface(faces)
    out: dict = {}
    taken = np.zeros(len(faces), bool)
    for k, geom in noded.items():
        shapely.prepare(geom)
        mine = shapely.covers(geom, points) & ~taken
        taken |= mine
        out[k] = unary_union([faces[i] for i in np.flatnonzero(mine)])
        # no colour may lose or gain more than its border can have moved
        if out[k].is_empty or abs(out[k].area - geom.area) > 0.5 * cell_mm * geom.length:
            raise ValueError("a colour changed too much")
    return out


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
        try:
            rounded = _smooth_arcs(noded, cell_mm)
            out = [rounded[k] for k in keys]
        except ValueError as exc:
            logger.info("export3mf: borders only simplified: %s", exc)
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


def _grow_colour(geom, clip, by_mm: float):
    """Grow a colour polygon, clipped to the footprint ``clip`` (the
    silhouette itself never moves; only the borders between colours overlap)."""
    if by_mm <= 0:
        return geom
    polys = _poly_geoms(geom.buffer(by_mm, quad_segs=2).intersection(clip))
    return _clean_area(polys) if polys else geom
