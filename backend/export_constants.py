"""Constants shared by the 3MF export pipeline."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

logger = logging.getLogger("keychain_generator.export3mf")


MODEL_ENTRY = "3D/3dmodel.model"
PARTS_ENTRY = "Metadata/model_settings.config"
PROJECT_ENTRY = "Metadata/project_settings.config"
SUBMODEL_ENTRY = "3D/Objects/keychain_1.model"
PAUSE_ENTRY = "Metadata/custom_gcode_per_layer.xml"
PAUSE_GCODE = "M600"  # as Snapmaker Orca writes it for the U1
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
SPECK_MM2 = 0.16  # smaller specks are cleaned up: a square one 0.4 mm nozzle wide
RING_QUAD_SEGS = 64  # quarter-segment resolution of the ring circles
COARSE_BLOCK_PX = 2  # px per geometry-lattice cell (lattice coarsening)
# Slicers build every colour region's toolpaths independently, so two meshes
# that abut exactly still leave a hairline gap in the sliced result (round
# extrusion-line ends, slice closing / resolution cleanup). Each colour
# is therefore grown by this much into its neighbours (clipped to the
# footprint, so the outline does not move). Orca assigns overlapping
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
# Borders are evened out over this many lattice cells; the next value is tried
# for borders that would cross. The simplification above is the last resort.
SMOOTH_REACHES = (2.5, 1.5, 0.8)
MIN_WALL_HEIGHT_MM = 0.2  # upright wall left between a top and a bottom edge
