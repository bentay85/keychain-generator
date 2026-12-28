"""Watertight solids with flat, rounded or bevelled edges.

A solid stands on a flat region. Its lower and upper surface depend on how far
a point is from the outline of the whole body (Body), so neighbouring colours
get exactly the same slope, and only the outline has an edge, not the borders
between colours. The region is cut along lines of equal distance and
triangulated once; that one triangulation gives the top, the bottom and,
along its border, the walls: nothing can leak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
import trimesh
from shapely.ops import polygonize

from .export_geometry import _poly_geoms

GRID_MM = 1e-5  # all points lie on this grid, so that equal points are equal
MIN_THICKNESS_MM = 0.02  # a slope ends in an edge this thick, not in nothing
FILLET_STEPS = 6  # flat pieces that make up a quarter circle
CONTOUR_TOLERANCE_MM = 0.02


@dataclass(frozen=True)
class Edge:
    """How an edge is taken off: "fillet" (round) or "bevel" (45 degrees)."""

    kind: str = "fillet"
    size_mm: float = 0.0  # radius, or height and width of the bevel; 0 = sharp

    def rise(self, distance):
        """Height of the surface above the start of the edge, this far from
        the outline."""
        d = np.clip(distance, 0.0, self.size_mm)
        if self.kind == "bevel":
            return d
        return np.sqrt(np.maximum(self.size_mm**2 - (self.size_mm - d) ** 2, 0.0))

    def inset(self, rise: float) -> float:
        """The distance from the outline at which it is this high."""
        h = min(max(rise, 0.0), self.size_mm)
        if self.kind == "bevel":
            return h
        return self.size_mm - math.sqrt(self.size_mm**2 - h**2)

    def steps(self) -> list[float]:
        """Distances at which the surface bends."""
        if self.size_mm <= 0:
            return []
        if self.kind == "bevel":
            return [self.size_mm]
        turn = math.pi / 2 / FILLET_STEPS
        return [self.size_mm * (1 - math.cos(turn * i)) for i in range(1, FILLET_STEPS + 1)]


class Body:
    """The outline that has the edges, between two heights."""

    def __init__(
        self, outline, z0: float, z1: float, bottom: Edge = Edge(), top: Edge = Edge()
    ) -> None:
        self.outline, self.z0, self.z1 = outline, z0, z1
        self.bottom, self.top = bottom, top
        self._contours: dict[float, object] = {}
        self._tree = None

    def low(self, distance):
        return self.z0 + self.bottom.size_mm - self.bottom.rise(distance)

    def high(self, distance):
        return self.z1 - self.top.size_mm + self.top.rise(distance)

    def contour(self, distance: float):
        """The outline, moved inwards."""
        if distance not in self._contours:
            self._contours[distance] = self.outline.buffer(-distance, quad_segs=6).simplify(
                CONTOUR_TOLERANCE_MM
            )
        return self._contours[distance]

    def distance(self, points: np.ndarray) -> np.ndarray:
        if self._tree is None:
            rings = shapely.get_rings(shapely.get_parts(self.outline))
            lines = []
            for ring in rings:
                xy = shapely.get_coordinates(ring)
                lines.append(np.stack([xy[:-1], xy[1:]], axis=1))
            self._tree = shapely.STRtree(shapely.linestrings(np.concatenate(lines)))
        found, distance = self._tree.query_nearest(
            shapely.points(points), return_distance=True, all_matches=False
        )
        out = np.zeros(len(points))
        out[found[0]] = distance
        return out

    def solid(self, region, z0: float, z1: float) -> trimesh.Trimesh | None:
        """The part of the body over ``region`` between z0 and z1, or None if
        nothing of it is there."""
        z0, z1 = max(z0, self.z0), min(z1, self.z1)
        low_start, high_start = self.z0 + self.bottom.size_mm, self.z1 - self.top.size_mm
        # near the outline the slopes may leave no room between z0 and z1
        begin = max(
            self.top.inset(z0 + MIN_THICKNESS_MM - high_start),
            self.bottom.inset(low_start - (z1 - MIN_THICKNESS_MM)),
        )
        if begin > 0.01:
            region = region.intersection(self.contour(begin))
        bends = [d for d in self.top.steps() if z0 < self.high(d) <= z1]
        bends += [d for d in self.bottom.steps() if z0 <= self.low(d) < z1]
        if high_start < z1 < self.z1:
            bends.append(self.top.inset(z1 - high_start))
        if self.z0 < z0 < low_start:
            bends.append(self.bottom.inset(low_start - z0))
        lines = [self.contour(d) for d in sorted(set(bends)) if d > begin + 1e-3]
        points, faces = triangulate(region, lines)
        if not len(faces):
            return None
        distance = self.distance(points) if bends else np.full(len(points), np.inf)
        low = np.maximum(self.low(distance), z0)
        high = np.maximum(np.minimum(self.high(distance), z1), low + MIN_THICKNESS_MM)
        return _close(points, faces, low, high)


def triangulate(region, contours=()) -> tuple[np.ndarray, np.ndarray]:
    """Points and counter-clockwise triangles that fill the region exactly,
    with edges along the contours."""
    parts = _poly_geoms(region)
    if not parts:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    region = shapely.multipolygons(parts)
    shapely.prepare(region)
    lines = [region.boundary]
    lines += [shapely.intersection(c.boundary, region) for c in contours if not c.is_empty]
    cells = np.array(list(polygonize(shapely.unary_union(lines, grid_size=GRID_MM))), object)
    if not len(cells):
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    cells = cells[shapely.covers(region, shapely.point_on_surface(cells))]
    pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(cells))
    corners = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
    whole = np.round(corners.reshape(-1, 2) / GRID_MM).astype(np.int64)
    unique, index = np.unique(whole, axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    a, b, c = (unique[faces[:, i]] for i in range(3))
    turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    faces[turn < 0] = faces[turn < 0][:, ::-1]
    points, faces = _split_pinches(unique * GRID_MM, faces)
    return points, faces


def _border(faces: np.ndarray, n: int) -> np.ndarray:
    """The edges that only one triangle has, with that triangle on their left."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    there, back = edges[:, 0] * n + edges[:, 1], edges[:, 1] * n + edges[:, 0]
    return edges[~np.isin(there, back)]


def _split_pinches(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where two parts touch in one point, give each its own copy of it:
    otherwise four walls would share an edge."""
    starts = np.bincount(_border(faces, len(points))[:, 0], minlength=len(points))
    extra = []
    for v in np.flatnonzero(starts > 1):
        around = np.flatnonzero((faces == v).any(axis=1))
        fans: list[tuple[set, list]] = []  # triangles joined by an edge at v
        for t in around:
            ends = set(faces[t].tolist()) - {v}
            touching = [f for f in fans if f[0] & ends]
            fans = [f for f in fans if not f[0] & ends]
            fans.append((
                ends.union(*(f[0] for f in touching)), sum((f[1] for f in touching), [t])
            ))
        for _ends, triangles in fans[1:]:
            rows = faces[triangles]
            rows[rows == v] = len(points) + len(extra)
            faces[triangles] = rows
            extra.append(points[v])
    return (np.concatenate([points, extra]) if extra else points), faces


def _close(points, faces, low, high) -> trimesh.Trimesh:
    n = len(points)
    vertices = np.concatenate([
        np.column_stack([points, high]), np.column_stack([points, low])
    ])
    a, b = _border(faces, n).T
    return trimesh.Trimesh(
        vertices,
        np.concatenate([
            faces, faces[:, ::-1] + n,
            np.column_stack([a + n, b + n, b]), np.column_stack([a + n, b, a]),
        ]),
        process=False,
    )
