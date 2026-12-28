"""Build the keychain model: backing, colours, key ring tab and raised colours."""

from __future__ import annotations

import logging

import numpy as np
from shapely.affinity import affine_transform, translate
from shapely.ops import orient, unary_union

from .export_constants import (
    COARSE_BLOCK_PX,
    MIN_WALL_HEIGHT_MM,
    OVERLAP_MM,
    SPECK_MM2,
)
from .export_geometry import (
    _clean_area,
    _geoms,
    _grow_colour,
    _label_polygons,
    _poly_geoms,
    _smooth_coverage,
)
from .export_labels import (
    flat_colours,
    lattice_cell_mm,
    without_parts,
    prepare_labels,
    raised_place,
)
from .export_solid import Body, Edge
from .export_tab import place_tab
from .export_thumbnails import _render_top_view
from .export_types import (
    BackingOptions,
    KeychainModel,
    Layers,
    Part,
    Pause,
    TabOptions,
)

logger = logging.getLogger("keychain_generator.export3mf")


def build_model(
    rgba: np.ndarray,
    palette: list[tuple[int, int, int]],
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    toolheads: int,
    tab: TabOptions | None = None,
    drop_loose_mm2: float = 0.0,
    backing: BackingOptions | None = None,
    progress_cb=None,
    raised_mm: float = 0.6,
    speck_mm2: float = SPECK_MM2,
    top: Edge = Edge(),
    bottom: Edge = Edge(),
    layers: Layers = Layers(),
    overlap_mm: float = OVERLAP_MM,
) -> KeychainModel:
    """Build the solids in millimetres, centred on the origin.

    - The first ``toolheads`` colours of the palette print side by side, in
      one flat layer.
    - Every further colour is raised: it prints on top of the flat layer,
      ``raised_mm`` high, after a pause in which the user puts its filament
      into one of the toolheads (raised_place). Below it the flat layer has
      the colour of the backing. A second set of raised colours needs a second
      pause and stands one step higher.
    - Optional backing: one slab under everything, tab included.
    - Optional key ring tab (see export_tab), attached to the edge nearest to
      (fx, fy) of the image. Its hole goes through everything.
    - ``top`` and ``bottom`` take off the edges of the outline, the tab and
      the hole. Raised colours get a smaller top edge of their own.
    - ``layers``: the pauses must fall between two layers, so with raised
      colours the heights are rounded to whole layers.
    - Parts that nothing connects to the main one are listed in the model's
      loose_parts_mm2; it is up to the caller to warn about them. Those up to
      ``drop_loose_mm2`` are left out. What the tab holds is not loose.

    progress_cb(done, total, stage) reports progress (total is always 100);
    it may raise Cancelled, which propagates. Raises ValueError on empty
    input / unusable tab sizes / a tab or backing colour that is not in the
    flat layer; RuntimeError if a solid is not watertight or colours leave gaps.
    """
    h_px, w_px = rgba.shape[:2]
    sx = width_mm / w_px
    sy = height_mm / h_px

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(int(100 * frac), 100, stage)

    labels, counts = prepare_labels(
        rgba,
        palette,
        lattice_cell_mm(rgba.shape, width_mm, height_mm),
        lambda d, t, s: _p(0.4 * d / t, s),
        speck_mm2,
    )
    used = [i for i, c in enumerate(counts) if c > 0]
    if not used:
        raise ValueError("no visible pixels match the palette")

    flat = flat_colours(len(palette), toolheads)
    for what, opt in (("backing", backing), ("tab", tab)):
        if opt is not None and opt.color_idx not in flat:
            raise ValueError(
                f"the {what} colour is not one of the first {toolheads} "
                "palette colours - pick one of those, or raise the number of toolheads"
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
    art = whole = unary_union(all_polys)  # the cut-out silhouette in mm

    # ---- key ring tab ----
    tab_poly = hole = None
    if tab is not None:
        shape = place_tab(
            art, tab,
            tab.at and (tab.at[0] * width_mm, (1.0 - tab.at[1]) * height_mm), y_up=True,
        )
        hole = shape.hole
        tab_poly = shape.outline.difference(hole)
        # the hole goes through the artwork too where the two overlap
        if shape.hole.intersects(art):
            for i, u in list(label_union.items()):
                if u.intersects(shape.hole):
                    left = _poly_geoms(u.difference(shape.hole))
                    if left:
                        label_union[i] = _clean_area(left)
                    else:
                        del label_union[i]

    # ---- everything is centred on the middle of the picture ----
    def centred(geom):
        return translate(geom, xoff=-width_mm / 2.0, yoff=-height_mm / 2.0)

    label_union = {i: centred(u) for i, u in label_union.items()}
    art = unary_union(list(label_union.values()))
    footprint = art
    if tab_poly is not None:
        tab_poly = centred(tab_poly)
        hole = centred(hole)
        footprint = _clean_area(_poly_geoms(unary_union([art, tab_poly])))

    # ---- parts that nothing holds, not even the tab ----
    apart = sorted(_poly_geoms(footprint), key=lambda p: p.area, reverse=True)
    dropped = [p for p in apart[1:] if p.area <= drop_loose_mm2]
    if dropped:
        gone = unary_union(dropped)
        left = {
            i: [g for g in _poly_geoms(u) if not gone.covers(g.representative_point())]
            for i, u in label_union.items()
        }
        label_union = {i: _clean_area(polys) for i, polys in left.items() if polys}
        art = unary_union(list(label_union.values()))
        footprint = _clean_area(
            _poly_geoms(art if tab_poly is None else unary_union([art, tab_poly]))
        )
        labels = without_parts(
            labels, gone, footprint, (COARSE_BLOCK_PX * sx, COARSE_BLOCK_PX * sy), (width_mm, height_mm)
        )

    # ---- heights: the backing, the flat layer, then the raised levels ----
    raised = {i: raised_place(i, toolheads)[0] for i in label_union if i not in flat}
    levels = sorted(set(raised.values()))
    z_backing = float(backing.thickness_mm) if backing is not None else 0.0
    z_flat = z_backing + thickness_mm
    step = raised_mm
    if levels:
        z_flat = layers.top(layers.number(z_flat))
        step = max(1, round(raised_mm / layers.height)) * layers.height

    # two edges that are too large for the height get smaller together
    room = max(z_flat - MIN_WALL_HEIGHT_MM, 0.0)
    if top.size_mm + bottom.size_mm > room:
        fit = room / (top.size_mm + bottom.size_mm)
        top, bottom = (Edge(e.kind, e.size_mm * fit) for e in (top, bottom))
    body = Body(footprint, 0.0, z_flat, bottom, top)
    # what carries raised colours keeps its full height, up to the outline
    pedestal = Body(footprint, 0.0, z_flat, bottom)

    parts: list[Part] = []

    def add(name: str, colour: int, shape: Body, region, z0: float, z1: float) -> None:
        _p(0.6 + 0.35 * min(1.0, len(parts) / (len(used) + 3)), "solids")
        mesh = shape.solid(region, z0, z1)
        if mesh is None:
            logger.warning("export3mf: %s is too thin to print", name)
            return
        if not mesh.is_watertight or mesh.volume <= 0:
            raise RuntimeError(f"'{name}' is not watertight")
        parts.append(Part(colour, raised_place(colour, toolheads)[1], name, mesh))

    def grow_all(regions: dict, clip) -> dict:
        """Each colour a little into its neighbours, so that the sliced
        toolpaths overlap instead of leaving a hairline gap at each border."""
        grown = {i: _grow_colour(u, clip, overlap_mm) for i, u in regions.items()}
        gaps = clip.symmetric_difference(unary_union(list(grown.values()))).area
        if gaps > max(1e-4, 1e-6 * clip.area):
            raise RuntimeError(f"the colours leave gaps of {gaps:.6f} mm2")
        return grown

    def nearest(colour: int, choices: list[int]) -> int:
        rgb = np.asarray(palette, float)
        return min(choices, key=lambda i: float(((rgb[i] - rgb[colour]) ** 2).sum()))

    # ---- the flat layer and what is below it ----
    carrier = None  # the area under the raised colours
    if raised:
        carrier = unary_union([label_union[i] for i in raised])
        fill = (
            backing.color_idx if backing is not None
            else nearest(min(raised), [i for i in flat if i in label_union] or flat)
        )
    if backing is not None:
        if carrier is not None and top.size_mm > z_flat - z_backing:
            rest = _clean_area(_poly_geoms(footprint.difference(carrier)))
            add("Backing", backing.color_idx, body, rest, 0.0, z_backing)
            add("Backing under raised colours", backing.color_idx, pedestal,
                _grow_colour(carrier, footprint, overlap_mm), 0.0, z_backing)
        else:
            add("Backing", backing.color_idx, body, footprint, 0.0, z_backing)

    regions = {i: label_union[i] for i in flat if i in label_union}
    if carrier is not None:
        regions[-1] = carrier
    for i, region in grow_all(regions, art).items():
        if i < 0:
            add("Under raised colours", fill, pedestal, region, z_backing, z_flat)
        else:
            add(f"Colour {i + 1}", i, body, region, z_backing, z_flat)
    if tab_poly is not None:
        # (the tab tucks under the edge of the artwork instead of just
        # touching it - no hairline gap)
        beside = _poly_geoms(tab_poly.difference(centred(whole).buffer(-overlap_mm)))
        beside = [g for g in beside if g.area > 1e-3]
        if beside:  # (none: the hole is inside the artwork)
            add("Tab", tab.color_idx, body, _clean_area(beside), z_backing, z_flat)

    # ---- the raised colours, one pause per level ----
    pauses: list[Pause] = []
    z = z_flat
    for n, level in enumerate(levels, 1):
        here = {i: label_union[i] for i, at in raised.items() if at == level}
        above = [label_union[i] for i, at in raised.items() if at > level]
        clip = unary_union([*here.values(), *above])
        # half of the height stays upright, so that thin lines stay visible
        edge = Edge(top.kind, min(top.size_mm, step / 2.0))
        shape = Body(clip, z, z + step, top=edge)
        if above:  # these stand on the colour of this level that suits them best
            higher = unary_union(above)
            first = min(i for i, at in raised.items() if at > level)
            add(f"Under the colours of pause {n + 1}", nearest(first, list(here)),
                Body(clip, z, z + step), _grow_colour(higher, clip, overlap_mm), z, z + step)
        grown = grow_all({**here, **({-1: higher} if above else {})}, clip)
        for i in here:
            slot = raised_place(i, toolheads)[1]
            add(f"Colour {i + 1} raised (toolhead {slot + 1} after pause {n})", i, shape,
                grown[i], z, z + step)
        first_layer = layers.number(z) + 1
        pauses.append(Pause(
            first_layer, layers.top(first_layer),
            [(raised_place(i, toolheads)[1], i) for i in sorted(here)],
        ))
        z += step

    areas = sorted((g.area for g in _poly_geoms(footprint)), reverse=True)
    logger.info(
        "export3mf: %d watertight solids, %d triangles, %.2f mm high, flat up to "
        "%.2f mm, edges %s / %s, pauses %s, footprint %.2f mm2",
        len(parts), sum(len(p.mesh.faces) for p in parts), z, z_flat, bottom, top,
        pauses, footprint.area,
    )
    thumbnail = _render_top_view(
        labels,
        palette,
        (w_px, h_px),
        width_mm,
        height_mm,
        tab_poly,
        palette[tab.color_idx] if tab is not None else None,
        hole,
    )
    _p(1.0, "done")
    return KeychainModel(
        parts=parts,
        filaments=[palette[i] for i in flat],
        toolheads=toolheads,
        width_mm=width_mm,
        height_mm=height_mm,
        total_mm=z,
        union_area_mm2=art.area,
        layers=layers,
        pauses=pauses,
        loose_parts_mm2=tuple(a for a in areas[1:] if a > 1e-3),
        thumbnail=thumbnail,
    )
