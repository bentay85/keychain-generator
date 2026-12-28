"""Convert the colour-labelled image into a printed-ready 3MF project.

Thin facade over the export_* pipeline (labels -> geometry -> build ->
thumbnails -> xml/package). It exposes only the public API; internal helpers
live in (and are imported from) their own modules.
"""

from __future__ import annotations

from .export_build import build_model
from .export_constants import COARSE_BLOCK_PX
from .export_labels import (
    flat_colours,
    lattice_cell_mm,
    prepare_labels,
    raised_place,
    thin_details,
)
from .export_package import template_layers, template_printer, write_3mf
from .export_solid import Edge
from .export_tab import MIN_WALL_MM, TabShape, outline_from_mask, parts_apart, place_tab
from .export_types import (
    BackingOptions,
    Cancelled,
    KeychainModel,
    Layers,
    Part,
    Pause,
    Printer,
    TabOptions,
)

__all__ = [
    "BackingOptions",
    "COARSE_BLOCK_PX",
    "Cancelled",
    "Edge",
    "KeychainModel",
    "Layers",
    "MIN_WALL_MM",
    "Part",
    "Pause",
    "Printer",
    "TabOptions",
    "TabShape",
    "build_model",
    "flat_colours",
    "lattice_cell_mm",
    "outline_from_mask",
    "parts_apart",
    "place_tab",
    "prepare_labels",
    "raised_place",
    "template_layers",
    "template_printer",
    "thin_details",
    "write_3mf",
]
