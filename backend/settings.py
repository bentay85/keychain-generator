"""Everything the user can set, the limits of each value, and how the values
depend on each other. No user interface here: the window shows these and
reports edits to the engine (engine.py)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .constants import (
    DEFAULT_BACKING_MM,
    DEFAULT_DETECT_COLORS,
    DEFAULT_EDGE,
    DEFAULT_EDGE_MM,
    DEFAULT_TAB_FILLET_MM,
    DEFAULT_HEIGHT_MM,
    DEFAULT_MODEL,
    DEFAULT_NOZZLE_MM,
    DEFAULT_NOZZLES,
    DEFAULT_RAISED_MM,
    DEFAULT_TEMPLATE,
    DEFAULT_THICKNESS_MM,
    DEFAULT_TOLERANCE,
    TAB_HOLE_FRACTION,
    TAB_WIDTH_FRACTION,
    TAB_WIDTH_MM,
)
from .export3mf import MIN_WALL_MM, Printer, template_printer
from .imaging import DEFAULT_PX_PER_NOZZLE, DEFAULT_THRESHOLD
from .paths import template_files

Colour = tuple[int, int, int]

EDGES = ("fillet", "bevel")
# lowest, highest, decimals
LIMITS: dict[str, tuple[float, float, int]] = {
    "threshold": (0.0, 1.0, 2),
    "tolerance": (0, 100, 0),
    "cleanup_mm2": (0.0, 2.0, 2),
    "toolheads": (1, 16, 0),
    "nozzle_mm": (0.1, 2.0, 2),
    "detail": (1, 100, 0),
    "detect_count": (1, 16, 0),
    "height_mm": (1.0, 1000.0, 1),
    "width_mm": (1.0, 1000.0, 1),
    "thickness_mm": (0.5, 100.0, 1),
    "raised_mm": (0.2, 5.0, 1),
    "top_edge_mm": (0.0, 10.0, 1),
    "bottom_edge_mm": (0.0, 10.0, 1),
    "backing_mm": (0.5, 50.0, 1),
    "tab_width_mm": (5.0, 200.0, 1),
    "tab_hole_mm": (1.0, 198.0, 1),
    "tab_fillet_mm": (0.0, 20.0, 1),
}


# what an undo step says that it changed
LABELS = {
    "method": "method", "threshold": "confidence threshold", "tolerance": "flood fill tolerance",
    "fill_holes": "fill small holes", "height_mm": "height", "width_mm": "width",
    "height_auto": "automatic height", "width_auto": "automatic width", "detail": "detail",
    "detect_count": "colours to detect", "cleanup_mm2": "clean up",
    "thickness_mm": "colour layer thickness", "raised_mm": "raised colour height",
    "top_edge": "top edge", "top_edge_mm": "top edge", "bottom_edge": "bottom edge",
    "bottom_edge_mm": "bottom edge", "backing": "backing", "backing_mm": "backing thickness",
    "backing_colour": "backing colour", "tab": "key ring tab", "tab_width_mm": "tab width",
    "tab_hole_mm": "hole diameter", "tab_fillet_mm": "join fillet", "tab_angle": "tab direction",
    "tab_colour": "tab colour", "tab_pos": "place of the hole", "template": "template",
}
# what belongs to one picture: the next one starts without it
_OF_PICTURE = (
    "method", "threshold", "tolerance", "detect_count", "cleanup_mm2",
    "backing_colour", "tab_colour", "tab_pos",
)


@lru_cache(maxsize=16)
def _printer(path: str, _changed: int) -> Printer:
    return template_printer(path)


def default_template(current: str | None = None) -> str | None:
    """The default template project, else ``current``, else the first one."""
    files = template_files()
    for path in files:
        if path.name == DEFAULT_TEMPLATE:
            return str(path)
    return current or (str(files[0]) if files else None)


@dataclass
class Settings:
    # step 1
    method: str = DEFAULT_MODEL
    threshold: float = DEFAULT_THRESHOLD  # for the AI models
    tolerance: int = DEFAULT_TOLERANCE  # for Flood Fill
    fill_holes: bool = True  # small ones that a model leaves in the subject
    height_mm: float = DEFAULT_HEIGHT_MM
    width_mm: float = DEFAULT_HEIGHT_MM  # a square until there is a picture
    height_auto: bool = False  # at most one side is auto
    width_auto: bool = True
    detail: int = DEFAULT_PX_PER_NOZZLE  # image pixels per nozzle width
    # printer: all of it comes from the template
    template: str | None = field(default_factory=default_template)
    printer: str = ""
    toolheads: int = DEFAULT_NOZZLES
    nozzle_mm: float = DEFAULT_NOZZLE_MM
    bed_mm: tuple[float, float] | None = None
    # step 2
    detect_count: int = DEFAULT_DETECT_COLORS
    cleanup_mm2: float = 0.0  # smaller spots take the colour around them
    # step 3
    thickness_mm: float = DEFAULT_THICKNESS_MM
    raised_mm: float = DEFAULT_RAISED_MM  # colours beyond the toolheads
    top_edge: str = DEFAULT_EDGE
    top_edge_mm: float = DEFAULT_EDGE_MM  # 0 = sharp
    bottom_edge: str = DEFAULT_EDGE
    bottom_edge_mm: float = DEFAULT_EDGE_MM
    backing: bool = True
    backing_mm: float = DEFAULT_BACKING_MM
    backing_colour: Colour | None = None
    tab: bool = True
    tab_width_mm: float = 0.0
    tab_hole_mm: float = 0.0
    tab_fillet_mm: float = DEFAULT_TAB_FILLET_MM  # 0 = sharp
    tab_angle: int | None = 0  # 0 = up, clockwise; None = straight out
    tab_colour: Colour | None = None
    # the middle of the hole, as fractions of the picture; None = just clear
    # of the edge. The length of the tab follows from it
    tab_pos: tuple[float, float] | None = None
    # what the user has set: these no longer follow other settings
    own: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.template is not None:
            try:
                self.use_template(self.template)
            except RuntimeError:
                self.template = None
        self.follow()

    def use_template(self, path: str) -> None:
        """Take the printer from a template. Raises RuntimeError if it has none."""
        try:
            changed = Path(path).stat().st_mtime_ns
        except OSError as exc:
            raise RuntimeError("The template is no longer there.") from exc
        found = _printer(path, changed)
        self.template, self.printer = path, found.name
        self.toolheads, self.nozzle_mm, self.bed_mm = found.toolheads, found.nozzle_mm, found.bed_mm

    def copy(self) -> Settings:
        new = copy.copy(self)
        new.own = set(self.own)
        return new

    def for_new_picture(self) -> Settings:
        """The printer and the look of the keychain stay, the rest starts again."""
        new, fresh = self.copy(), Settings(template=None)
        for name in _OF_PICTURE:
            setattr(new, name, getattr(fresh, name))
            new.own.discard(name)
        if not (new.width_auto or new.height_auto):  # it would be stretched
            new.width_auto = True
        new.follow()
        return new

    def limits(self, name: str) -> tuple[float, float, int]:
        low, high, decimals = LIMITS[name]
        if name == "tab_hole_mm":  # leaves a wall around the hole
            high = max(low, self.tab_width_mm - 2.0 * MIN_WALL_MM)
        return low, high, decimals

    def put(self, name: str, value) -> None:
        """Store a value, within its limits."""
        if name == "template":
            self.use_template(value)
            return
        if name in ("top_edge", "bottom_edge") and value not in EDGES:
            raise ValueError(f"no such edge: {value}")
        if name == "tab_pos" and value is not None:
            x, y = value  # at most one keychain away
            value = min(max(float(x), -1.0), 2.0), min(max(float(y), -1.0), 2.0)
        if name in LIMITS:
            low, high, decimals = self.limits(name)
            value = min(max(value, low), high)
            value = round(value, decimals) if decimals else int(round(value))
        setattr(self, name, value)

    def edit(self, name: str, value) -> None:
        """The user sets a value."""
        self.put(name, value)
        self.own.add(name)
        if value and name == "height_auto":
            self.width_auto = False
        elif value and name == "width_auto":
            self.height_auto = False

    def follow(self, aspect: tuple[int, int] | None = None) -> None:
        """Bring the values that depend on others up to date. ``aspect`` is
        the (width, height) of the picture, for the auto side."""
        if aspect is not None:
            w, h = aspect
            if self.width_auto:
                self.put("width_mm", self.height_mm * w / h)
            elif self.height_auto:
                self.put("height_mm", self.width_mm * h / w)
        self._suggest("detect_count", self.toolheads)
        self._suggest("cleanup_mm2", self.nozzle_mm**2)  # what the nozzle can print
        # The tab: a fraction of the width, and a wall around the hole
        low, high = TAB_WIDTH_MM
        self._suggest("tab_width_mm", min(max(self.width_mm * TAB_WIDTH_FRACTION, low), high))
        self._suggest("tab_hole_mm", self.tab_width_mm * TAB_HOLE_FRACTION)

    def _suggest(self, name: str, value: float) -> None:
        # the user's own value stays, but the limits may have moved
        self.put(name, getattr(self, name) if name in self.own else value)
