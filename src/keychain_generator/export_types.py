"""Exception and dataclasses shared by the export pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import trimesh

logger = logging.getLogger("keychain_generator.export3mf")


class Cancelled(Exception):
    """Raised from a progress callback to abort an export / preview run."""


@dataclass
class RingOptions:
    """Key ring: diameters (mm), palette colour index, position.

    Position is the ring centre as a fraction of the keychain image bbox:
    fx from the left edge (0..1), fy from the top edge (0..1). Default
    (0.5, 0.0) = middle of the top edge.
    """

    outer_d_mm: float
    inner_d_mm: float
    color_idx: int
    fx: float
    fy: float


@dataclass
class BackingOptions:
    """Backing: a solid colour slab with the shape of the rembg mask."""

    thickness_mm: float
    color_idx: int


@dataclass
class Piece:
    """One logical object printed on one bed."""

    bed: int  # 0-based bed index
    parts: list[tuple[int, str, trimesh.Trimesh]]  # (palette idx, name, mesh)


@dataclass
class KeychainModel:
    """The built model: pieces (beds) of named, watertight meshes (mm)."""

    pieces: list[Piece]
    width_mm: float
    height_mm: float
    thickness_mm: float
    union_area_mm2: float
    total_volume_mm3: float
    # top-down RGBA render of the main bed (used for the 3MF thumbnails)
    thumbnail: np.ndarray | None = None

    @property
    def part_count(self) -> int:
        return sum(len(p.parts) for p in self.pieces)
