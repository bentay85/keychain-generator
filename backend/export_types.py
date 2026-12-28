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
class TabOptions:
    """Key ring tab: a hole, and a strip with a round end that joins it to the
    keychain (see export_tab).

    at is the middle of the hole, as fractions of the keychain image (from the
    left and from the top); it may be outside. None: just clear of the edge.
    """

    width_mm: float
    hole_d_mm: float
    color_idx: int
    at: tuple[float, float] | None = None
    angle_deg: float | None = 0.0  # 0 = up, clockwise; None = straight out
    fillet_mm: float = 0.5  # rounds the inner corners where it joins; 0 = sharp


@dataclass
class BackingOptions:
    """Backing: a solid colour slab with the shape of the cut-out mask."""

    thickness_mm: float
    color_idx: int


@dataclass(frozen=True)
class Layers:
    """The heights at which the slicer cuts (mm)."""

    first: float = 0.2
    height: float = 0.2

    def number(self, z: float) -> int:
        """Which layer has its top nearest to z, counted from 1."""
        return max(1, round((z - self.first) / self.height) + 1)

    def top(self, number: int) -> float:
        return self.first + (number - 1) * self.height


@dataclass(frozen=True)
class Printer:
    """What the template says about the printer."""

    name: str
    toolheads: int
    nozzle_mm: float
    bed_mm: tuple[float, float]  # width and depth


@dataclass
class Part:
    """One solid of the model."""

    colour: int  # palette index
    slot: int  # toolhead that prints it, from 0
    name: str
    mesh: trimesh.Trimesh


@dataclass
class Pause:
    """The printer stops before a layer, and the user swaps filaments."""

    layer: int  # the first one after the pause, counted from 1
    top_z: float  # ... and its top
    swaps: list[tuple[int, int]]  # (toolhead from 0, palette index)


@dataclass
class KeychainModel:
    """The built model: named, watertight meshes (mm) and the pauses."""

    parts: list[Part]
    filaments: list[tuple[int, int, int]]  # what is in the toolheads at the start
    toolheads: int  # with one, the file gets one filament
    width_mm: float
    height_mm: float
    total_mm: float  # from the bed to the highest point
    union_area_mm2: float
    layers: Layers
    pauses: list[Pause]
    # areas (mm2) of the parts that nothing holds to the main one
    loose_parts_mm2: tuple[float, ...] = ()
    # top-down RGBA render (used for the 3MF thumbnails)
    thumbnail: np.ndarray | None = None

    def loads(self) -> list[tuple[int, list[int | None]]]:
        """What is in the toolheads, as (layer, palette index per toolhead): at
        the start (layer 0), and again from each layer that a pause comes
        before. None: the toolhead has nothing to print yet."""
        printed = {part.colour for part in self.parts}
        now = [i if i < len(self.filaments) and i in printed else None for i in range(self.toolheads)]
        rows = [(0, now)]
        for pause in self.pauses:
            now = list(now)
            for slot, colour in pause.swaps:
                now[slot] = colour
            rows.append((pause.layer, now))
        return rows
