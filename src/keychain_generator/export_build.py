"""Build the keychain model: colour pieces, backing, key ring and extra beds."""

from __future__ import annotations

import logging

import numpy as np
import trimesh
from shapely.affinity import affine_transform, translate as shp_translate
from shapely.geometry import Point
from shapely.ops import orient, unary_union

logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import (
    COARSE_BLOCK_PX,
    DEFAULT_NOZZLE_MM,
    DEFAULT_PIECE_TOLERANCE_MM,
    OVERLAP_MM,
    RING_QUAD_SEGS,
)
from .export_geometry import (
    _check_mesh,
    _clean_area,
    _concat,
    _extrude_all,
    _geoms,
    _grow_colour,
    _label_polygons,
    _poly_geoms,
    _smooth_coverage,
)
from .export_labels import (
    lattice_cell_mm,
    min_feature_for,
    prepare_labels,
    main_bed_colours,
)
from .export_thumbnails import _render_top_view
from .export_types import (
    BackingOptions,
    KeychainModel,
    Piece,
    RingOptions,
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
    extra_tolerance_mm: float = DEFAULT_PIECE_TOLERANCE_MM,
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
    main_idx = main_bed_colours(len(palette), toolheads)
    allowed = set(main_idx)
    for what, opt in (("backing", backing), ("key ring", ring)):
        if opt is not None and opt.color_idx not in allowed:
            raise ValueError(
                f"the {what} colour is not one of the first {toolheads} "
                "palette colours (the main bed) - pick one of those, or raise "
                "the number of nozzles"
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
        if extra_tolerance_mm > 0:
            # shrink the piece by the tolerance so it fits its cut-out on the
            # main piece with clearance (mitred corners keep the shape)
            merged = merged.buffer(-extra_tolerance_mm, join_style="mitre")
            if merged.is_empty:
                logger.warning(
                    "export3mf: colour %d is thinner than the tolerance, skipped",
                    idx + 1,
                )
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
