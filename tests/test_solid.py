"""Edges, raised colours and pauses: the shapes that are printed."""

import math

import numpy as np
import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

from backend import export3mf as ex
from backend.export_solid import FILLET_STEPS, Body, Edge
from backend.meshview import for_window

from conftest import BLUE, GREEN, PURPLE, RED, YELLOW, blocks_image

SQUARE = box(0, 0, 20, 20)
LAYERS = ex.Layers(0.25, 0.2)
PALETTE = [RED, GREEN, BLUE, YELLOW, PURPLE]


def test_volumes_of_flat_bevelled_and_rounded_blocks():
    assert Body(SQUARE, 0, 4).solid(SQUARE, 0, 4).volume == pytest.approx(1600)
    bevel = Body(SQUARE, 0, 4, top=Edge("bevel", 1)).solid(SQUARE, 0, 4)
    assert bevel.volume == pytest.approx(1200 + (400 + 324 + math.sqrt(400 * 324)) / 3)
    both = Body(SQUARE, 0, 4, Edge("fillet", 1), Edge("fillet", 1)).solid(SQUARE, 0, 4)
    height = np.linspace(0, 1, 5001)
    edge = np.trapezoid((20 - 2 * (1 - np.sqrt(1 - height**2))) ** 2, height)
    assert both.volume == pytest.approx(800 + 2 * edge, rel=1e-3) and both.is_watertight
    # rounded: at the bottom and the top it is 1 mm smaller on each side
    for z in (0, 4):
        level = both.vertices[np.isclose(both.vertices[:, 2], z)]
        assert np.ptp(level[:, 0]) == pytest.approx(18, abs=1e-3)


@pytest.mark.parametrize("kind", ["fillet", "bevel"])
@pytest.mark.parametrize("cut", [0.4, 1.0, 2.0, 3.0, 3.6])
def test_two_colours_above_each_other_make_the_whole(kind, cut):
    body = Body(SQUARE, 0, 4, Edge(kind, 1), Edge(kind, 1))
    lower, upper = body.solid(SQUARE, 0, cut), body.solid(SQUARE, cut, 4)
    assert lower.is_watertight and upper.is_watertight
    assert lower.volume + upper.volume == pytest.approx(body.solid(SQUARE, 0, 4).volume, rel=2e-3)


def test_awkward_outlines_stay_closed():
    corner = unary_union([box(0, 0, 5, 5), box(5, 5, 10, 10)])  # touch in one point
    ring = Point(0, 0).buffer(5, 32).difference(Point(0, 0).buffer(3, 32))  # nothing flat is left
    thin = box(0, 0, 0.3, 10)
    for outline in (corner, ring, thin):
        for edge in (Edge(), Edge("fillet", 1), Edge("bevel", 1)):
            mesh = Body(outline, 0, 3, edge, edge).solid(outline, 0, 3)
            assert mesh.is_watertight and 0 < mesh.volume <= outline.area * 3 * 1.0001
    assert Body(SQUARE, 0, 4).solid(box(50, 50, 60, 60).intersection(SQUARE), 0, 4) is None


def test_edge_heights():
    fillet = Edge("fillet", 2)
    assert fillet.rise(0) == 0 and fillet.rise(2) == fillet.rise(9) == 2
    assert fillet.rise(fillet.inset(1.3)) == pytest.approx(1.3)
    assert len(fillet.steps()) == FILLET_STEPS and not Edge("bevel", 0).steps()


def _build(toolheads, palette=PALETTE, **options):
    options = {"layers": LAYERS, "backing": ex.BackingOptions(3.0, 0), **options}
    rgba = blocks_image(palette, 200, 80)
    return ex.build_model(rgba, palette, 40, 16, 1.0, toolheads, **options)


def test_raised_colours_stand_on_the_flat_layer_and_start_after_a_pause():
    m = _build(3, top=Edge("fillet", 1), bottom=Edge("fillet", 1))
    parts = {p.name: p for p in m.parts}
    assert m.filaments == PALETTE[:3]
    [pause] = m.pauses
    # 4.0 mm is not a layer: the flat colours end at 4.05, the next layer is number 21
    assert (pause.layer, pause.swaps) == (21, [(0, 3), (1, 4)])
    assert pause.top_z == pytest.approx(4.25) and m.total_mm == pytest.approx(4.65)
    yellow = parts["Colour 4 raised (toolhead 1 after pause 1)"]
    assert (yellow.slot, yellow.colour) == (0, 3)
    assert yellow.mesh.bounds[:, 2] == pytest.approx([4.05, 4.65])
    under = parts["Under raised colours"]
    assert under.colour == 0 and under.mesh.bounds[:, 2] == pytest.approx([3, 4.05])
    # it carries the raised colours up to the outline, without a rounded edge
    assert under.mesh.volume >= (parts["Colour 4 raised (toolhead 1 after pause 1)"].mesh.volume) * 1.05 / 0.6
    # colours that print before the pause are not above it, and the other way round
    for p in m.parts:
        low, high = p.mesh.bounds[:, 2]
        assert high <= 4.05 + 1e-6 or low >= 4.05 - 1e-6


def test_more_pauses_when_one_is_not_enough():
    m = _build(2)
    assert [p.swaps for p in m.pauses] == [[(0, 2), (1, 3)], [(0, 4)]]
    assert [p.layer for p in m.pauses] == [21, 24]
    base = next(p for p in m.parts if p.name == "Under the colours of pause 2")
    assert base.colour in (2, 3) and base.mesh.bounds[:, 2] == pytest.approx([4.05, 4.65])
    assert m.total_mm == pytest.approx(5.25)
    assert [len(_build(n).pauses) for n in (1, 5)] == [4, 0]
    assert _build(5).total_mm == 4.0  # nothing raised: exactly as asked


def test_raised_height_is_whole_layers_and_one_limit_cleans_every_colour():
    assert _build(4, raised_mm=0.5).total_mm in (pytest.approx(4.45), pytest.approx(4.65))
    assert _build(4, raised_mm=0.2).total_mm == pytest.approx(4.25)
    rgba = blocks_image([RED], 200, 80)
    rgba[30:36, 50:54, :3] = PURPLE  # 0.6 x 0.4 mm
    rgba[30:40, 100:110, :3] = PURPLE  # 1 mm
    build = lambda heads, speck: ex.build_model(
        rgba, [RED, PURPLE], 20, 8, 1.0, heads, layers=LAYERS, speck_mm2=speck
    )
    for speck, spots in ((0.16, 2), (0.3, 1)):
        assert build(2, speck).parts[1].mesh.body_count == spots
        raised = next(p for p in build(1, speck).parts if "raised" in p.name and p.colour == 1)
        assert raised.mesh.body_count == spots


@pytest.mark.parametrize("backing", [None, ex.BackingOptions(2.0, 1)])
@pytest.mark.parametrize("size", [0.5, 3.0, 10.0])
def test_edges_of_any_size_fit_the_height(backing, size):
    for kind in ("fillet", "bevel"):
        m = _build(2, backing=backing, top=Edge(kind, size), bottom=Edge(kind, size),
                   tab=ex.TabOptions(8, 4, 0))
        low, high = (f(p.mesh.bounds[i][2] for p in m.parts) for i, f in ((0, min), (1, max)))
        assert low == pytest.approx(0, abs=1e-6) and high == pytest.approx(m.total_mm, abs=1e-6)
        # (the solids overlap a little at every border)
        assert sum(p.mesh.volume for p in m.parts) < sum(p.mesh.volume for p in _build(2, backing=backing, tab=ex.TabOptions(8, 4, 0)).parts)


def test_solids_for_the_window_keep_shape_and_colour():
    m = _build(3, top=Edge("fillet", 1), overlap_mm=0.0)
    data, fields = for_window(m, PALETTE)
    assert fields["layers"] == 23 and fields["pauses"] == [{"layer": 21, "swaps": [(0, 3), (1, 4)]}]
    at = 0
    for part, sent in zip(m.parts, fields["parts"], strict=True):
        points = np.frombuffer(data, "<f4", sent["points"] * 3, at).reshape(-1, 3)
        at += points.nbytes
        faces = np.frombuffer(data, "<i4", sent["faces"] * 3, at).reshape(-1, 3)
        at += faces.nbytes
        a, b, c = (points[faces[:, i]].astype(float) for i in range(3))
        assert (a * np.cross(b, c)).sum() / 6 == pytest.approx(part.mesh.volume, rel=1e-3)
        assert sent["colour"] == list(PALETTE[part.colour])
    assert at == len(data)


def test_what_is_in_the_toolheads_after_each_pause():
    model = _build(2)  # five colours
    layers = [p.layer for p in model.pauses]
    assert model.loads() == [(0, [0, 1]), (layers[0], [2, 3]), (layers[1], [4, 3])]
    assert _build(4).loads()[-1][1] == [4, 1, 2, 3]
    assert _build(6).loads() == [(0, [0, 1, 2, 3, 4, None])]
