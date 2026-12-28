"""The key ring tab: a hole anywhere, and a strip with a round end that joins it
to the keychain. The export and the preview both use place_tab, so the user
sees the shape that is printed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from .export_constants import RING_QUAD_SEGS
from .export_geometry import _poly_geoms
from .export_types import TabOptions

CORNER_FACTOR = 0.35  # rounding of the flat end / tab width
ROOT_MM = 0.3  # how much deeper the flat end goes than it has to
MIN_WALL_MM = 0.8  # material around the hole
CLEARANCE_MM = 1.5  # between the artwork and a hole that the user has not placed
LEAST_SHARE = 0.35  # of the width of the tab that has to meet the keychain


@dataclass
class TabShape:
    outline: Polygon  # the tab with its rounded corners, hole not cut out
    hole: Polygon
    angle_deg: float  # the direction used (0 = up, clockwise)
    turned: bool = False  # there was no keychain in the direction asked for


def outline_from_mask(mask: np.ndarray, width_mm: float, height_mm: float):
    """The outline of a pixel cut-out in mm, y down (for the preview)."""
    from skimage.measure import find_contours

    step = max(1, max(mask.shape) // 500)
    small = np.pad(mask[::step, ::step].astype(np.float32), 1)
    sx = width_mm / mask.shape[1] * step
    sy = height_mm / mask.shape[0] * step
    solid, holes = [], []
    for c in find_contours(small, 0.5):
        if len(c) < 4:
            continue
        ring = Polygon([((x - 0.5) * sx, (y - 0.5) * sy) for y, x in c])
        turn = float(np.sum(c[:-1, 1] * c[1:, 0] - c[1:, 1] * c[:-1, 0]))
        (solid if turn > 0 else holes).append(ring.buffer(0))
    body = unary_union(solid)
    return body.difference(unary_union(holes)) if holes else body


def parts_apart(body, tab: TabShape | None, least_mm2: float) -> int:
    """How many parts of at least this size neither the largest part nor the tab holds."""
    joined = body if tab is None else unary_union([body, tab.outline]).difference(tab.hole)
    return max(0, sum(p.area > least_mm2 for p in _poly_geoms(joined)) - 1)


def check_tab(tab: TabOptions) -> None:
    """Raise ValueError when the sizes cannot make a usable tab."""
    if tab.hole_d_mm + 2 * MIN_WALL_MM > tab.width_mm + 1e-6:
        raise ValueError(
            f"the tab hole is too large: a {tab.width_mm:.1f} mm wide tab has room "
            f"for a hole of at most {max(0.0, tab.width_mm - 2 * MIN_WALL_MM):.1f} mm"
        )


def _hole_place(main, tab: TabOptions, at, up: float) -> Point:
    """The middle of the hole: where the user put it, or else just clear of
    the middle of the side that the tab points away from."""
    if at is not None:
        return Point(at)
    a = math.radians(tab.angle_deg or 0.0)
    dx, dy = math.sin(a), math.cos(a) * up
    x0, y0, x1, y1 = main.bounds
    mx, my, far = (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0 + y1 - y0
    lane = _lane(main, mx + dx * far, my + dy * far, dx, dy, tab.width_mm, 2 * far)
    gap = far - _first(lane, mx + dx * far, my + dy * far, dx, dy)
    out = gap + tab.hole_d_mm / 2.0 + CLEARANCE_MM
    return Point(mx + dx * out, my + dy * out)


def _lane(main, cx, cy, dx, dy, w: float, far: float):
    """The part of the body that a tab from this hole would pass over."""
    nx, ny = -dy * w / 2.0, dx * w / 2.0
    ex, ey = cx - dx * far, cy - dy * far
    return main.intersection(
        Polygon([(cx - nx, cy - ny), (cx + nx, cy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny)])
    )


def _first(lane, cx, cy, dx, dy) -> float:
    """How far from the hole the body begins."""
    xy = shapely.get_coordinates(lane)
    return float(np.min((cx - xy[:, 0]) * dx + (cy - xy[:, 1]) * dy))


def _root(main, cx, cy, dx, dy, w: float) -> tuple[float, bool, float]:
    """How far from the hole the flat end of the tab goes: (distance, whether
    its whole width is inside the body there, the share that is). The share is
    0 when there is no body in this direction."""
    x0, y0, x1, y1 = main.bounds
    lane = _lane(main, cx, cy, dx, dy, w, math.hypot(x1 - x0, y1 - y0) + main.distance(Point(cx, cy)) + w)
    if lane.is_empty or lane.area < 1e-6:
        return 0.0, False, 0.0
    nx, ny = -dy * w / 2.0, dx * w / 2.0
    start = max(0.0, _first(lane, cx, cy, dx, dy))

    def ends(t: float) -> tuple[Point, Point]:
        x, y = cx - dx * t, cy - dy * t
        return Point(x - nx, y - ny), Point(x + nx, y + ny)

    depths = np.arange(0.25, max(0.6 * w, 0.5), 0.25)
    if sum(main.covers(p) for p in ends(start + depths[-1])) == 1:
        # a slanted edge: the other side of the tab has further to go
        depths = np.arange(0.25, 3.0 * w, 0.25)
    share = [LineString(ends(start + d)).intersection(lane).length / w for d in depths]
    good = next((k for k, s in enumerate(share) if s > 0.999), None)
    inside = good is not None
    # on parts narrower than the tab, settle for the shallowest place where
    # most of its width touches
    if good is None:
        good = next((k for k, s in enumerate(share) if s >= 0.6), None)
    if good is None:
        good = int(np.argmax(share))
    return start + float(depths[good]) + ROOT_MM, inside, share[good]


def place_tab(body, tab: TabOptions, at: tuple[float, float] | None, y_up: bool) -> TabShape:
    """Join a tab with its hole at ``at`` to ``body`` (the keychain outline, in mm).

    From the hole it runs to the largest part of the body, against the
    direction that it points in, until its whole width is inside; that gives
    its length. Without a fixed angle, or when there is no body on that way, it
    points straight out from the nearest edge. The inner corners between tab
    and body are rounded by ``fillet_mm``. A hole inside the body just gets
    its wall. Without ``at`` the hole goes to the middle of the side.
    """
    check_tab(tab)
    parts = _poly_geoms(body)
    if not parts:
        raise ValueError("there is nothing to attach the tab to")
    main = max(parts, key=lambda p: p.area)
    w, r = tab.width_mm, tab.width_mm / 2.0
    up = 1.0 if y_up else -1.0
    centre = _hole_place(main, tab, at, up)
    cx, cy = centre.x, centre.y
    head = centre.buffer(r, quad_segs=RING_QUAD_SEGS)
    hole = centre.buffer(tab.hole_d_mm / 2.0, quad_segs=RING_QUAD_SEGS)
    if main.contains(head):
        return TabShape(head, hole, tab.angle_deg or 0.0)

    turned, share = False, 0.0
    if tab.angle_deg is not None:
        a = math.radians(tab.angle_deg)
        dx, dy = math.sin(a), math.cos(a) * up
        root, inside, share = _root(main, cx, cy, dx, dy, w)
        turned = share < LEAST_SHARE
    if share < LEAST_SHARE:
        edge = nearest_points(main.boundary, centre)[0]
        sign = -1.0 if main.contains(centre) else 1.0
        dx, dy = sign * (cx - edge.x), sign * (cy - edge.y)
        size = math.hypot(dx, dy)
        if size < 1e-3:  # on the edge itself: away from the material
            c = main.intersection(edge.buffer(w)).centroid
            dx, dy = cx - c.x, cy - c.y
            size = math.hypot(dx, dy)
        dx, dy = (dx / size, dy / size) if size > 1e-6 else (0.0, up)
        root, inside, _share = _root(main, cx, cy, dx, dy, w)
    nx, ny = -dy, dx
    ex, ey = cx - dx * root, cy - dy * root
    strip = Polygon([
        (cx - nx * r + dx * r, cy - ny * r + dy * r),
        (cx + nx * r + dx * r, cy + ny * r + dy * r),
        (ex + nx * r, ey + ny * r),
        (ex - nx * r, ey - ny * r),
    ])
    # (it starts at the tip so that rounding it cannot pinch the middle)
    front = Polygon([
        (cx - nx * w, cy - ny * w), (cx + nx * w, cy + ny * w),
        (cx + nx * w + dx * w, cy + ny * w + dy * w),
        (cx - nx * w + dx * w, cy - ny * w + dy * w),
    ])
    # no sharp corners where the flat end shows beside a narrow part; one that is
    # inside is rounded only there, so that the tab keeps its width up to the edge
    soft = ROOT_MM if inside else CORNER_FACTOR * w
    strip = strip.buffer(-soft).buffer(soft, quad_segs=16).difference(front)
    shape = unary_union([head, strip])

    # round the inner corners: close the narrow wedge between tab and edge
    f = tab.fillet_mm
    if f > 0:
        around = shape.buffer(3 * f)
        local = unary_union([main.intersection(around), shape])
        closed = local.buffer(f, quad_segs=16).buffer(-f, quad_segs=16)
        extra = [
            g for g in _poly_geoms(closed.difference(local))
            if g.area > 1e-4 and g.distance(shape) < 1e-3 and g.distance(main) < 1e-3
        ]
        # a hair of overlap makes the corner pieces one with the tab
        shape = unary_union([shape, *(g.buffer(0.01) for g in extra)])
    outline = max(_poly_geoms(shape), key=lambda p: p.area)
    return TabShape(outline, hole, math.degrees(math.atan2(dx, dy * up)) % 360.0, turned)
