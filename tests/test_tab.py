import math

import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from backend import export3mf as ex
from backend.export_tab import outline_from_mask, place_tab

from conftest import RED, GREEN, blocks_image


def _joined(body, shape):
    u = unary_union([body, shape.outline])
    assert u.geom_type == "Polygon"  # one piece
    return u


WAYS = [(0, (0, 1)), (90, (1, 0)), (180, (0, -1)), (270, (-1, 0))]


@pytest.mark.parametrize("angle,tip", [(None, (0, 1)), *WAYS])
def test_the_tab_reaches_from_the_hole_to_the_keychain(angle, tip):
    body = box(-20, -15, 20, 15)
    for away in (3, 8, 40):  # over the edge, just clear of it, far away
        at = (tip[0] * (20 + away) + tip[1] * 2, tip[1] * (15 + away) + tip[0] * 2)
        s = place_tab(body, ex.TabOptions(10, 6, 0, angle_deg=angle), at, y_up=True)
        assert (s.hole.centroid.x, s.hole.centroid.y) == pytest.approx(at) and not s.turned
        x0, y0, x1, y1 = _joined(body, s).bounds
        reach = {(0, 1): y1 - 15, (0, -1): -15 - y0, (1, 0): x1 - 20, (-1, 0): -20 - x0}[tip]
        assert reach == pytest.approx(away + 5, abs=0.02)
        assert s.hole.distance(s.outline.exterior) == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize("angle,tip", WAYS)
def test_a_hole_that_is_not_placed_goes_just_clear_of_the_side(angle, tip):
    body = Point(0, 0).buffer(20, 64)
    s = place_tab(body, ex.TabOptions(10, 6, 0, angle_deg=angle), None, y_up=True)
    assert (s.hole.centroid.x, s.hole.centroid.y) == pytest.approx((tip[0] * 24.5, tip[1] * 24.5), abs=0.05)


def test_a_direction_without_keychain_turns_to_the_nearest_edge():
    body = box(-20, -15, 20, 15)
    s = place_tab(body, ex.TabOptions(10, 6, 0, angle_deg=0), (30, 0), y_up=True)
    assert s.turned and s.angle_deg == pytest.approx(90)
    _joined(body, s)


def test_a_hole_inside_the_keychain_needs_no_tab():
    rgba = blocks_image([RED], margin=0)
    s = place_tab(box(-20, -15, 20, 15), ex.TabOptions(10, 6, 0), (0, 0), y_up=True)
    assert s.outline.area == pytest.approx(math.pi * 25, rel=0.01)
    m = ex.build_model(rgba, [RED], 40, 26.7, 1.0, 4, tab=ex.TabOptions(10, 6, 0, (0.5, 0.5)), backing=ex.BackingOptions(3.0, 0))
    assert [p.name for p in m.parts] == ["Backing", "Colour 1"]
    assert m.union_area_mm2 == pytest.approx(40 * 26.7 - math.pi * 9, rel=0.01)
    assert all(p.mesh.is_watertight and p.mesh.euler_number == 0 for p in m.parts)  # one hole


def test_inner_corners_are_rounded_and_follow_the_body():
    body = box(-20, -15, 20, 15)
    s = place_tab(body, ex.TabOptions(10, 6, 0, fillet_mm=2.2), (0, 22), y_up=True)
    assert s.outline.contains(Point(5.3, 15.3))  # material in the corner
    assert not s.outline.contains(Point(8.5, 15.3))
    assert s.outline.contains(Point(4.9, 20)) and not s.outline.contains(Point(5.2, 20))


def test_the_join_fillet_can_be_set():
    body = box(-20, -15, 20, 15)
    whole = lambda f: _joined(
        body, place_tab(body, ex.TabOptions(10, 6, 0, fillet_mm=f), (0, 22), y_up=True)
    ).area
    sharp = whole(0.0)
    for f in (0.5, 1.0, 3.0):  # two corners, each a square without its quarter circle
        assert whole(f) - sharp == pytest.approx(2 * f * f * (1 - math.pi / 4), abs=0.05 * f)  # (a hair of overlap)
    # the tab is as wide at the edge as further up
    s = place_tab(body, ex.TabOptions(10, 6, 0, fillet_mm=0.0), (0, 22), y_up=True)
    assert s.outline.intersection(box(-9, 15.02, 9, 15.04)).area / 0.02 == pytest.approx(10, abs=0.05)
    # one larger than the tab still joins in one piece
    assert whole(20.0) > sharp


def test_it_is_in_one_piece_wherever_the_hole_is():
    # a disc with spikes, a slit and a window
    star = unary_union([Point(0, 0).buffer(15)] + [
        Polygon([(-2, 14), (2, 14), (0, 24)]) if k == 0 else rotate(Polygon([(-2, 14), (2, 14), (0, 24)]), 40 * k, (0, 0))
        for k in range(9)
    ]).difference(box(-1, -20, 1, -3)).difference(box(4, 4, 8, 8))
    for x in range(-40, 41, 8):
        for y in range(-40, 41, 8):
            for angle in (None, 0, 90, 180, 270):
                _joined(star, place_tab(star, ex.TabOptions(8, 4, 0, angle_deg=angle), (x + 0.3, y), y_up=True))


def test_preview_outline_matches_the_mask():
    mask = np.zeros((100, 200), bool)
    mask[20:80, 40:160] = True
    mask[40:60, 80:120] = False  # a hole
    o = outline_from_mask(mask, 40.0, 20.0)
    assert o.bounds == pytest.approx((8, 4, 32, 16), abs=0.15)
    assert o.area == pytest.approx(24 * 12 - 8 * 4, rel=0.02)


def test_hole_too_large_is_refused():
    with pytest.raises(ValueError, match="hole is too large"):
        place_tab(box(0, 0, 10, 10), ex.TabOptions(6, 5.5, 0), (5, 14), y_up=True)


def test_backing_and_tab_are_one_solid_with_a_clear_hole():
    rgba = blocks_image([RED, GREEN], margin=0)
    m = ex.build_model(rgba, [RED, GREEN], 40, 26.7, 1.0, 4, tab=ex.TabOptions(10, 6, 0), backing=ex.BackingOptions(3.0, 0))
    parts = {p.name.lower(): p.mesh for p in m.parts}
    assert parts["backing"].body_count == 1 and not m.loose_parts_mm2
    assert parts["backing"].bounds[1][1] == pytest.approx(26.7 / 2 + 9.5, abs=0.1)
    assert parts["tab"].bounds[0][2] == pytest.approx(3.0) and parts["tab"].bounds[1][2] == pytest.approx(4.0)
    r = 3.0
    centre = np.array([0.0, 26.7 / 2 + 4.5])
    for name in ("backing", "tab"):
        mesh = parts[name]
        assert mesh.is_watertight
        # no corner of any triangle lies inside the hole; its wall is there
        away = np.linalg.norm(mesh.vertices[:, :2] - centre, axis=1)
        assert away.min() == pytest.approx(r, abs=0.02)


def test_hole_goes_through_the_artwork_when_they_overlap():
    rgba = blocks_image([RED], margin=0)
    full = ex.build_model(rgba, [RED], 40, 26.7, 1.0, 4)
    m = ex.build_model(rgba, [RED], 40, 26.7, 1.0, 4, tab=ex.TabOptions(10, 6, 0, (0.5, -0.04)), backing=ex.BackingOptions(3.0, 0))
    assert m.union_area_mm2 < full.union_area_mm2 - 1


def test_loose_parts_are_reported_and_can_be_dropped():
    rgba = blocks_image([RED], margin=0)
    rgba[:, 70:90, 3] = 0  # two separate parts
    kw = dict(backing=ex.BackingOptions(3.0, 0))
    m = ex.build_model(rgba, [RED], 40, 26.7, 1.0, 4, **kw)
    assert len(m.loose_parts_mm2) == 1 and m.loose_parts_mm2[0] == pytest.approx(267, rel=0.03)
    m = ex.build_model(rgba, [RED], 40, 26.7, 1.0, 4, drop_loose_mm2=1e9, **kw)
    assert not m.loose_parts_mm2
    assert next(p.mesh for p in m.parts if p.name == "Backing").body_count == 1


def test_faint_pixels_do_not_print():
    rgba = blocks_image([RED])
    rgba[:5, :] = (0, 0, 0, 60)  # a soft shadow
    m = ex.build_model(rgba, [RED, (0, 0, 0)], 40, 26.7, 1.0, 4)
    assert [p.name for p in m.parts] == ["Colour 1"]
