"""The app without its window: the picture, undo, the settings and every
action. A frontend shows what is here and calls it; nothing here knows
about any user interface.

- Call an Engine from one thread only.
- Slow actions return a Job. The frontend runs ``job.work(report)`` on a
  thread of its own, then calls finish(), fail() or cancelled() back on the
  engine's thread. The engine refuses other actions until then.
- Positions on the picture are fractions of it: (0, 0) is the top left
  corner, (1, 1) the bottom right one.
- ``say`` gets a line for the status bar; ``warn`` a title and a text that
  the user has to see.
"""

from __future__ import annotations

import logging
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import export3mf, models
from .constants import (
    ALPHA_LABEL,
    ALPHA_METHOD,
    CRUMB_MM2,
    EDITED_METHOD,
    FLOOD_LABEL,
    FLOOD_METHOD,
    MAX_HISTORY,
    MAX_HISTORY_BYTES,
    MERGE_SECONDS,
    MODELS,
)
from .history import History
from .imageload import ImageLoadError, load_image
from .imaging import (
    DEFAULT_THRESHOLD,
    MAX_RESIZE_MEGAPIXELS,
    OPAQUE_ALPHA,
    State,
    apply_threshold,
    aspect_mismatch,
    count_parts,
    crop_and_resize,
    describe,
    detect_colors,
    drop_specks,
    fill_holes,
    flatten,
    flood_fill_mask,
    labels_to_rgba,
    main_part,
    match_colors_image,
    paint_line,
    resize_target,
    rotate_state,
    subject_box,
)
from .log import LOG_DIR
from .paths import APP_DIR, TEMPLATE_DIR
from .settings import LABELS, Colour, Settings

logger = logging.getLogger("keychain_generator.engine")

LOW_KEPT = 0.05  # a cut-out below this share of the picture has likely failed
HIGH_KEPT = 0.97  # ... and above this one nothing was removed
UNSURE_RATIO = 0.6  # half-certain mask pixels / kept pixels

# a cut-out edit makes the crop and the colour match out of date
_UNCUT = {"cropped": False, "matched": False, "prematch": None, "full": None, "box": None}
# editing any other setting makes a saved file out of date
_NOT_IN_FILE = {"nozzle_mm", "method", "threshold", "tolerance", "detail", "detect_count", "fill_holes"}
# ... and these do not change the solids
_NOT_IN_MODEL = _NOT_IN_FILE | {"height_auto", "width_auto", "own", "printer", "bed_mm"}


@dataclass
class Job:
    """Slow work for the frontend to run on a thread of its own."""

    name: str
    message: str
    work: Callable[[Callable[[float], None]], object]  # gets report(0..1)
    done: Callable[[object], object]
    failed: Callable[[BaseException], None]
    has_progress: bool = True
    can_cancel: bool = True


@dataclass
class LooseParts:
    """Parts that nothing holds: the user decides before the file is written."""

    areas_mm2: tuple[float, ...]


@dataclass(frozen=True)
class Loaded:
    """The picture file."""

    path: str
    has_transparency: bool = False  # it is cut out already
    notes: tuple[str, ...] = ()


@dataclass
class _Step:
    """Everything that undo brings back."""

    state: State | None
    settings: Settings
    loaded: Loaded | None
    what: str = ""  # what the user did
    name: str | None = None  # the setting, if that is all that changed
    at: float = 0.0


@dataclass
class _Stroke:
    """A brush stroke in progress."""

    state: State  # the state it started on
    source: np.ndarray
    mask: np.ndarray
    threshold: float
    image: np.ndarray
    last: tuple[float, float]
    radius: float
    value: int


class Engine:
    def __init__(
        self,
        say: Callable[[str], None] = lambda text: None,
        warn: Callable[[str, str], None] = lambda title, text: None,
    ) -> None:
        self.say, self.warn = say, warn
        self.settings = Settings()
        self.history: History[_Step] = History(MAX_HISTORY)
        self.history.reset(_Step(None, self.settings.copy(), None))
        self.job: Job | None = None  # what is running
        self.guide: list = []  # the filaments of the saved file (KeychainModel.loads)
        self.trial: np.ndarray | None = None  # what a moving slider gives, without an undo step
        self.save_dir: Path = APP_DIR
        self.saved = False  # the last saved file matches what is on screen
        self.selector: tuple | None = None  # (picture, its ClickSelector)
        self._moves = 0  # counts every change of the picture or the palette
        self._stroke: _Stroke | None = None
        self._printed: tuple | None = None  # (what it is made from, result) of printed
        self._checked: tuple | None = None  # (state, result of cutout_check)
        self._body: tuple | None = None  # (state, sizes, outline) for the tab
        self._tab: tuple | None = None  # (what it is made from, shape)
        self._thin: tuple | None = None  # (what it is made from, result of thin)

    # ---------- what is there now ----------

    @property
    def busy(self) -> bool:
        return self.job is not None

    @property
    def state(self) -> State | None:
        return self.history.current.state

    @property
    def cut(self) -> State | None:
        """The state that the cut-out is edited on, in the size of the picture:
        the one before the crop, once there is one."""
        return None if self.state is None else self.state.cut

    @property
    def loaded(self) -> Loaded | None:
        return self.history.current.loaded

    @property
    def notes(self) -> list[str]:
        return [] if self.loaded is None else list(self.loaded.notes)

    @property
    def palette(self) -> list[Colour]:
        """The colours, in order. There may be more than toolheads: the rest
        is raised, and printed after a pause (see places)."""
        return [] if self.state is None else list(self.state.palette)

    @property
    def step1_open(self) -> bool:
        """Step 1 works once a picture is loaded (and nothing is running)."""
        return not self.busy and self.state is not None

    @property
    def step2_open(self) -> bool:
        return self.step1_open and self.state.cropped

    @property
    def step3_open(self) -> bool:
        return self.step1_open and self.state.matched

    @property
    def next_step(self) -> str:
        """The action that comes next, named like its command; "" once the
        file is saved. The window highlights its button, and no other."""
        state = self.state
        if state is None:
            return "load"
        if state.matched and state.palette:
            return "" if self.saved else "save"
        if state.cropped:
            return "match" if state.palette else "detect"
        return "remove_background" if self.cut.mask is None else "crop"

    def methods(self) -> list[tuple[str, str]]:
        """(label, name) of the ways to remove the background."""
        own = [(ALPHA_LABEL, ALPHA_METHOD)] if self.loaded and self.loaded.has_transparency else []
        return [*own, *MODELS, (FLOOD_LABEL, FLOOD_METHOD)]

    def flat_colours(self) -> list[Colour]:
        """The colours of the flat layer, which the backing and the tab can
        use: the first ones of the palette, one per toolhead."""
        palette = self.palette
        return [
            palette[i]
            for i in export3mf.flat_colours(len(palette), self.settings.toolheads)
        ]

    def places(self) -> list[tuple[int, int] | None]:
        """(pause, toolhead from 0) of every colour. Pause 0 is the start of
        the print; its filaments go in at each further one. None: once
        matched, nothing is printed in the colour, the backing and the tab
        included."""
        palette, printed, s = self.palette, self.printed(), self.settings
        used = [
            not printed or printed[1][i] > 0
            or (s.backing and colour == s.backing_colour) or (s.tab and colour == s.tab_colour)
            for i, colour in enumerate(palette)
        ]
        found = [
            export3mf.raised_place(i, self.settings.toolheads) if used[i] else None
            for i in range(len(palette))
        ]
        levels = sorted({0, *(place[0] for place in found if place)})
        return [place and (levels.index(place[0]), place[1]) for place in found]

    def shows_cut(self, editing: bool) -> bool:
        """The whole picture shows instead of the cropped one: while a
        cut-out tool is on, or one of its sliders moves."""
        return self.state is not None and self.state.full is not None and (
            editing or self.trial is not None
        )

    def scene(self, editing: bool = False) -> tuple[float, float]:
        """The size in mm of the picture that shows. The subject keeps its size
        when the whole picture shows instead of the cropped one."""
        s = self.settings
        if not self.shows_cut(editing):
            return s.width_mm, s.height_mm
        h, w = self.cut.image.shape[:2]
        _x, _y, box_w, box_h = self.state.box
        return w * s.width_mm / box_w, h * s.height_mm / box_h

    def picture(self, picking: bool = False, editing: bool = False) -> np.ndarray | None:
        """What to show. Colours are picked from the full-colour picture."""
        if self.state is None:
            return None
        if self.trial is not None:
            return self.trial
        if self.shows_cut(editing):
            return self.cut.image
        if picking:
            return self.state.base_image
        printed = self.printed()
        return printed[2] if printed else self.state.image

    def printed(self) -> tuple[np.ndarray, list[int], np.ndarray] | None:
        """What the printer makes of the matched picture, or None before that:
        (labels, cells per colour, picture). The saved file has the same."""
        state, palette, s = self.state, self.palette, self.settings
        if state is None or not state.matched or not palette:
            return None
        key = state, palette, s.width_mm, s.height_mm, s.cleanup_mm2
        old = self._printed
        if old is None or old[0][0] is not state or old[0][1:] != key[1:]:
            labels, counts = self._labels(state.image)
            h, w = state.image.shape[:2]
            shown = labels_to_rgba(labels, palette, (w, h), export3mf.COARSE_BLOCK_PX)
            self._printed = key, (labels, counts, shown)
        return self._printed[1]

    def _labels(self, matched: np.ndarray, report=None) -> tuple[np.ndarray, list[int]]:
        s = self.settings
        return export3mf.prepare_labels(
            matched, self.palette,
            export3mf.lattice_cell_mm(matched.shape, s.width_mm, s.height_mm),
            report, s.cleanup_mm2,
        )

    def underlay(self, editing: bool) -> np.ndarray | None:
        """The picture to show dimmed underneath, so that the removed parts
        can be seen: until it is cropped, and while a cut-out tool is on."""
        state = self.state
        if state is None or not (
            editing or self.shows_cut(editing) or (state.mask is not None and not state.cropped)
        ):
            return None
        return self._editable(state.cut)[0]

    def thin(self) -> tuple[np.ndarray, int] | None:
        """(cells of the printed picture that are in details narrower than the
        nozzle, how many details), or None before the match."""
        printed = self.printed()
        if printed is None:
            return None
        key = printed[0], self._cell_mm(), self.settings.nozzle_mm
        old = self._thin
        if old is None or old[0][0] is not key[0] or old[0][1:] != key[1:]:
            self._thin = key, export3mf.thin_details(*key)
        return self._thin[1]

    def _cell_mm(self) -> float:
        s = self.settings
        return export3mf.lattice_cell_mm(self.state.image.shape, s.width_mm, s.height_mm)

    # ---------- settings ----------

    def change(self, name: str, value, record: bool = True) -> None:
        """The user edits a setting. Without ``record`` it is no undo step yet
        (a slider that still moves): commit() makes it one."""
        before = self.settings.cleanup_mm2
        try:
            self.settings.edit(name, value)
        except RuntimeError as exc:
            self.warn("This template cannot be used", str(exc))
            return
        logger.debug("settings: %s = %s", name, getattr(self.settings, name))
        if name not in _NOT_IN_FILE:
            self.saved = False
        self._follow()
        if self.settings.cleanup_mm2 != before:  # it follows the nozzle
            self.saved = False
        if name == "fill_holes":
            self._refill()
        if name in ("tab_pos", "tab_angle"):
            shape = self.tab_shape()
            if shape is not None:
                self.say(
                    "The keychain is not in that direction from the hole, so the tab points straight out"
                    if shape.turned else "The tab runs from the hole to the keychain"
                )
        if record and name not in ("threshold", "tolerance"):  # these make a new cut-out
            self._record(name)

    def _record(self, name: str) -> None:
        """Make the edit of a setting an undo step. Quick changes of the same
        one, as with an arrow or the mouse held down, are one step."""
        step, now = self.history.current, time.monotonic()
        changed = {
            k for k, v in vars(self.settings).items()
            if k != "own" and v != getattr(step.settings, k)
        }
        if not changed or (
            step.name == name and now - step.at < MERGE_SECONDS and not self.history.can_redo
        ):
            step.settings = self.settings.copy()
            step.at = now
            return
        self._keep(_Step(step.state, self.settings.copy(), step.loaded, LABELS.get(name, name), name, now))

    def commit(self) -> None:
        """The sliders have come to rest."""
        self.trial = None
        if not self.busy:
            self.commit_threshold()
            self.commit_tolerance()
            self._record("cleanup_mm2")

    def _follow(self, aspect: tuple[int, int] | None = None) -> None:
        if aspect is None and self.state is not None:
            h, w = self.state.image.shape[:2]
            aspect = w, h
        self.settings.follow(aspect)
        self._follow_colours()

    def _follow_colours(self, reset_backing: bool = False) -> None:
        """Keep the backing and tab colours among those of the flat layer. The
        tab has the colour of the backing until the user picks another."""
        s, allowed = self.settings, self.flat_colours()
        if not allowed:
            s.backing_colour = s.tab_colour = None
            return
        if reset_backing or s.backing_colour not in allowed:
            s.backing_colour = allowed[0]
            printed = self.printed()
            if printed:  # the allowed colours are the first ones of the palette
                s.backing_colour = allowed[int(np.argmax(printed[1][: len(allowed)]))]
        if "tab_colour" not in s.own or s.tab_colour not in allowed:
            s.tab_colour = s.backing_colour

    # ---------- undo ----------

    def start(self, state: State) -> None:
        """Begin a new history with this state."""
        self.history.reset(_Step(state, self.settings, self.loaded))
        self._moved()

    def push(self, state: State, what: str = "", loaded: Loaded | None = None) -> None:
        """Every action ends with a new state."""
        self._keep(_Step(state, self.settings, loaded or self.loaded, what))
        self._moved()

    def _keep(self, step: _Step) -> None:
        self.history.push(step)
        while self._history_bytes() > MAX_HISTORY_BYTES and self.history.forget_oldest():
            pass
        logger.debug("history: %d step(s), pos=%d", len(self.history.states), self.history.pos)

    def _history_bytes(self) -> int:
        """Memory of all pictures; steps share many of them."""
        owners = [
            a if a.base is None else a.base  # a rotated picture is a view of the first one
            for step in self.history.states if step.state is not None
            for a in step.state.arrays()
        ]
        return sum({id(a): getattr(a, "nbytes", 0) for a in owners}.values())

    def _stamp(self) -> None:
        """The current step ends with the settings as they are now."""
        self.history.current.settings = self.settings.copy()

    def _moved(self) -> None:
        self._moves += 1
        self.saved = False
        self.trial = None
        state = self.cut
        if state.mask is not None:  # its sliders show what it was made with
            if state.method == FLOOD_METHOD:
                self.settings.tolerance = state.tolerance
            elif state.threshold is not None:
                self.settings.threshold = state.threshold
            if state.method != ALPHA_METHOD:
                self.settings.fill_holes = state.unfilled is not None
        self._follow()
        self._stamp()

    def _went(self, before: _Step) -> None:
        """Undo or redo has moved to another step: all of it comes back."""
        step = self.history.current
        self.settings = step.settings.copy()
        self.trial = None
        self.saved = False
        if step.state is not before.state:
            self._moves += 1

    def undo(self) -> None:
        before = self.history.current
        if not self.busy and self.history.undo():
            self._went(before)
            self.say(f"Undone: {before.what or 'last change'}")

    def redo(self) -> None:
        before = self.history.current
        if not self.busy and self.history.redo():
            self._went(before)
            self.say(f"Redone: {self.history.current.what or 'last change'}")

    # ---------- jobs ----------

    def _begin(self, job: Job) -> Job:
        self.job = job
        self.say(job.message)
        return job

    def _end(self) -> Job:
        job, self.job = self.job, None
        assert job is not None, "no job is running"
        return job

    def finish(self, result) -> object:
        """The running job ended with this result. Returns LooseParts if the
        user has to decide something before the file can be saved."""
        return self._end().done(result)

    def fail(self, error: BaseException) -> None:
        self._end().failed(error)

    def cancelled(self) -> None:
        self._end()
        self.say("Cancelled")

    @staticmethod
    def _failure(name: str, error: BaseException) -> str:
        if isinstance(error, (ValueError, RuntimeError)):
            return f"{name} failed: {error}"
        return f"{name} failed: {error!r} (see log: {LOG_DIR})"

    # ---------- loading ----------

    def load(self, path: str) -> bool:
        """Open a picture. The printer and the look of the keychain stay as they
        are set; undo brings the picture before it back."""
        if self.busy:
            return False
        name = Path(path).name
        self.say(f"Loading {name}...")
        try:
            loaded = load_image(path)
        except ImageLoadError as exc:
            logger.error("load: %s: %s", path, exc)
            self.say(f"Could not load {name}")
            self.warn("This picture cannot be used", f"{name}\n\n{exc}")
            return False
        logger.info("load: %s (%s)", path, describe(loaded.pixels))
        state, notes = State(image=loaded.pixels, sharp=loaded.sharp), list(loaded.notes)
        self.settings = self.settings.for_new_picture()
        if loaded.has_transparency:
            # the picture is cut out already: use that, but keep the original
            # so that a removal method can still be used instead
            state = self._transparency_state(replace(state, original=loaded.pixels))
            self.settings.method = ALPHA_METHOD
            notes.append(
                "The background is already transparent, so the picture is used as "
                "it is. Pick another method to cut it out differently."
            )
        info = Loaded(path, loaded.has_transparency, tuple(notes))
        if self.state is None:
            self.history.reset(_Step(state, self.settings, info))
            self._moved()
        else:
            self.push(state, "load image", info)
        self.say(
            f"Loaded {name} - continue with Crop and Resize"
            if loaded.has_transparency
            else f"Loaded {path}"
        )
        return True

    # ---------- removing the background ----------

    @staticmethod
    def _transparency_state(state: State) -> State:
        """Cut out by the transparency of the loaded picture. The threshold
        decides how solid a pixel must be, so soft shadows are left out."""
        pixels = state.original
        mask = pixels[..., 3].copy()
        return replace(
            state,
            image=apply_threshold(pixels, mask, DEFAULT_THRESHOLD),
            source=pixels,
            mask=mask,
            unfilled=None,
            threshold=DEFAULT_THRESHOLD,
            method=ALPHA_METHOD,
            tolerance=None,
            **_UNCUT,
        )

    def remove_background(self) -> Job | None:
        if not self.step1_open:
            return None
        state, method = self.cut, self.settings.method
        if method == ALPHA_METHOD:
            if state.original is not None:
                self._push_cut(self._transparency_state(state), "use transparency")
                self.say("Using the transparency of the picture")
            return None
        # the loaded picture if it has transparency, else the current one
        # before any colour match
        source = state.base_image if state.original is None else state.original
        plain = source if state.original is None else flatten(source)
        logger.info("remove_bg: %s on %s", method, describe(plain))
        if method == FLOOD_METHOD:
            tolerance = self.settings.tolerance
            message = f"Removing background (Flood Fill, tolerance {tolerance})..."

            def work(_report):
                return flood_fill_mask(plain, tolerance)
        else:
            tolerance = None
            label = next(text for text, name in MODELS if name == method)
            message = f"Removing background ({label})... first run downloads the model"

            def work(_report):
                return models.REMOVER.call("remove", method, plain)

        return self._begin(Job(
            "remove_background", message, work,
            lambda mask: self._removed(source, method, mask, tolerance),
            self._removal_failed, has_progress=False, can_cancel=False,
        ))

    def _push_cut(self, cut: State, what: str) -> None:
        """A new cut-out. It has to be cropped again; the palette stays."""
        self.push(replace(cut, palette=self.state.palette, **_UNCUT), what)

    def _removed(self, source, method: str, mask: np.ndarray, tolerance: int | None) -> None:
        state = self.cut
        if state.original is not None:  # what was transparent stays so
            mask = np.minimum(mask, state.original[..., 3])
        mask = drop_specks(mask)
        flood = method == FLOOD_METHOD
        # a flood fill is all or nothing: its slider is the tolerance
        threshold = DEFAULT_THRESHOLD if flood else self.settings.threshold
        mask, unfilled = self._filled(source, mask, threshold)
        kept = 100.0 * float(np.mean(mask > 0 if flood else mask >= threshold * 255.0))
        logger.info("remove_bg: kept %.1f%% of pixels", kept)
        self._push_cut(replace(
            state,
            image=apply_threshold(source, mask, threshold),
            source=source,
            mask=mask,
            unfilled=unfilled,
            threshold=None if flood else threshold,
            method=method,
            tolerance=tolerance,
        ), "remove background")
        self.say(
            f"Background removed (tolerance {tolerance}, kept {kept:.0f}% "
            "of pixels) - drag the tolerance slider to adjust"
            if flood
            else f"Background removed ({threshold:.2f}, kept {kept:.0f}% of pixels) "
            "- drag the threshold slider to adjust"
        )

    def _removal_failed(self, error: BaseException) -> None:
        logger.error("remove_bg: failed: %s", error)
        self.say(f"Background removal failed (see log: {LOG_DIR})")
        last = "".join(traceback.format_exception_only(error)).strip().splitlines()[-1]
        self.warn(
            "Background removal failed",
            "The background could not be removed. The first use of a method "
            "downloads its model, so check the internet connection, or try "
            "another method.\n\n" + last[:300],
        )

    # ---------- threshold and tolerance ----------

    @property
    def threshold_works(self) -> bool:
        """The threshold acts on the current cut-out."""
        state = self.cut
        return state is not None and state.mask is not None and state.threshold is not None

    @property
    def tolerance_works(self) -> bool:
        state = self.cut
        return state is not None and state.method == FLOOD_METHOD and state.source is not None

    def try_threshold(self) -> np.ndarray:
        """The picture at the threshold that is set, without an undo step."""
        return apply_threshold(self.cut.source, self._mask_at()[0], self.settings.threshold)

    def _mask_at(self) -> tuple[np.ndarray, np.ndarray | None]:
        """_filled for the mask that is there, at the threshold that is set."""
        state = self.cut
        raw = state.mask if state.unfilled is None else state.unfilled
        if state.method == ALPHA_METHOD:
            return raw, None
        return self._filled(state.source, raw, self.settings.threshold)

    def commit_threshold(self) -> bool:
        """Make the threshold that is set an undo step, if it is a new one."""
        if self.busy or not self.threshold_works:
            return False
        threshold = self.settings.threshold
        if threshold == self.cut.threshold:
            return False
        logger.info("threshold: %s -> %s", self.cut.threshold, threshold)
        mask, unfilled = self._mask_at()
        self._push_cut(replace(
            self.cut, image=apply_threshold(self.cut.source, mask, threshold),
            mask=mask, unfilled=unfilled, threshold=threshold, tolerance=None,
        ), LABELS["threshold"])
        self.say(f"Mask threshold set to {threshold:.2f}")
        return True

    def _flood_mask(self) -> np.ndarray:
        state, tolerance = self.cut, self.settings.tolerance
        if state.original is None:
            return drop_specks(flood_fill_mask(state.source, tolerance))
        mask = flood_fill_mask(flatten(state.source), tolerance)
        return drop_specks(np.minimum(mask, state.source[..., 3]))

    def try_tolerance(self) -> np.ndarray:
        """Like try_threshold, but it fills the whole picture again."""
        return apply_threshold(self.cut.source, self._flood_mask(), DEFAULT_THRESHOLD)

    def commit_tolerance(self) -> bool:
        if self.busy or not self.tolerance_works:
            return False
        tolerance = self.settings.tolerance
        if tolerance == self.cut.tolerance:
            return False
        logger.info("tolerance: %s -> %d", self.cut.tolerance, tolerance)
        mask, unfilled = self._filled(self.cut.source, self._flood_mask(), DEFAULT_THRESHOLD)
        self._push_cut(replace(
            self.cut,
            image=apply_threshold(self.cut.source, mask, DEFAULT_THRESHOLD),
            mask=mask,
            unfilled=unfilled,
            threshold=None,
            tolerance=tolerance,
        ), LABELS["tolerance"])
        self.say(f"Flood fill tolerance set to {tolerance}")
        return True

    # ---------- small holes ----------

    @property
    def fill_works(self) -> bool:
        """Filling acts on the cut-out that is there, or on the next one. The
        transparency of a picture has nothing to fill holes with."""
        state = self.cut
        if state is None or self.settings.method == ALPHA_METHOD:
            return False
        if state.mask is None:
            return not state.cropped
        return state.method != ALPHA_METHOD

    def _filled(self, source, raw: np.ndarray, threshold: float):
        """(mask to use, the mask before filling or None) as the setting says."""
        return (fill_holes(source, raw, threshold), raw) if self.settings.fill_holes else (raw, None)

    def _refill(self) -> None:
        """The user turned the filling on or off."""
        state = self.cut
        if self.busy or not self.fill_works or state.mask is None:
            return
        raw = state.mask if state.unfilled is None else state.unfilled
        _source, _mask, threshold = self._editable(state)
        mask, unfilled = self._filled(state.source, raw, threshold)
        same = np.array_equal(mask, state.mask)
        new = replace(
            state, image=state.image if same else apply_threshold(state.source, mask, threshold),
            mask=mask, unfilled=unfilled,
        )
        if not same:
            self._push_cut(new, LABELS["fill_holes"])
        else:  # what was cropped from it is still right
            now = self.state
            self.push(new if now.full is None else replace(now, full=new), LABELS["fill_holes"])
        if same:
            self.say("The cut-out has no small holes")
        else:
            self.say("Small holes filled" if unfilled is not None else "Small holes opened again")

    # ---------- editing the cut-out ----------

    @staticmethod
    def _editable(state: State) -> tuple[np.ndarray, np.ndarray, float]:
        """(source, mask, threshold) of a state; without a mask, one is made
        from what is visible now."""
        if state.mask is not None and state.source is not None:
            threshold = DEFAULT_THRESHOLD if state.threshold is None else state.threshold
            # at 0 even an erased pixel would count as kept
            return state.source, state.mask, max(threshold, 0.01)
        source = state.base_image
        mask = np.where(source[..., 3] >= OPAQUE_ALPHA, 255, 0).astype(np.uint8)
        return source, mask, DEFAULT_THRESHOLD

    def edit_mask(
        self, source: np.ndarray, mask: np.ndarray, threshold: float, what: str = "cut-out",
    ) -> None:
        """An edited cut-out is a new undo step."""
        state = self.cut
        method = state.method
        if state.mask is None or method == FLOOD_METHOD:
            method = EDITED_METHOD  # moving the tolerance would undo the edit
        unfilled = state.unfilled
        if state.mask is None:
            unfilled = mask if self.settings.fill_holes else None
        elif unfilled is not None:
            unfilled = np.where(mask != state.mask, mask, unfilled)
        self._push_cut(replace(
            state,
            image=apply_threshold(source, mask, threshold),
            source=source,
            mask=mask,
            unfilled=unfilled,
            threshold=threshold,
            method=method,
            tolerance=None,
        ), what)

    def brush_down(self, x: float, y: float, radius: float, keep: bool) -> np.ndarray | None:
        """Start a stroke that keeps or erases; ``radius`` is a fraction of
        the picture's width. Returns the picture to show, as brush_to does."""
        if not self.step1_open:
            return None
        source, mask, threshold = self._editable(self.cut)
        h, w = mask.shape
        self._stroke = _Stroke(
            self.state, source, mask.copy(), threshold,
            apply_threshold(source, mask, threshold),
            (x * w, y * h), radius * w, 255 if keep else 0,
        )
        return self.brush_to(x, y)

    def brush_to(self, x: float, y: float) -> np.ndarray | None:
        stroke = self._stroke
        if stroke is None:
            return None
        h, w = stroke.mask.shape
        at = x * w, y * h
        paint_line(stroke.mask, stroke.last, at, stroke.radius, stroke.value)
        paint_line(stroke.image[..., 3], stroke.last, at, stroke.radius, stroke.value)
        stroke.last = at
        return stroke.image

    def brush_up(self) -> None:
        stroke, self._stroke = self._stroke, None
        if stroke is None or self.state is not stroke.state:
            return
        old = stroke.state.cut.mask
        if old is not None and np.array_equal(stroke.mask, old):
            return
        self.edit_mask(stroke.source, stroke.mask, stroke.threshold, "eraser")
        self.say("Cut-out changed")

    def brush_cancel(self) -> None:
        self._stroke = None

    @property
    def painting(self) -> bool:
        return self._stroke is not None

    @property
    def can_select(self) -> bool:
        """The model has read the picture that is there now. Undo or a
        rotation can change it."""
        return (
            self.state is not None
            and self.selector is not None
            and self.selector[0] is self._editable(self.cut)[0]
        )

    def read_for_selection(self) -> Job | None:
        """Let the model read the picture, so that select() works."""
        if not self.step1_open:
            return None
        source = self._editable(self.cut)[0]

        def work(_report):
            from .clickselect import ClickSelector

            return ClickSelector(source)

        def done(selector) -> None:
            self.selector = source, selector

        return self._begin(Job(
            "select", "Reading the picture for the Magic Wand...", work, done,
            self._select_model_failed,
            has_progress=False, can_cancel=False,
        ))

    def _select_model_failed(self, error: BaseException) -> None:
        self.say(self._failure("The Magic Wand", error))
        self.warn(
            "The Magic Wand did not work",
            "The first use downloads its model (92 MB), so check the internet "
            "connection. Everything else works without it.\n\n" + str(error)[:300],
        )

    def select(
        self,
        keep: bool,
        point: tuple[float, float] | None = None,
        box: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Keep or erase the whole shape at a point (x, y) or in a box
        (x0, y0, x1, y1). Needs can_select."""
        if not self.step1_open or not self.can_select:
            return
        if box is not None:
            x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in box)
            if x1 <= x0 or y1 <= y0:
                return
            found = self.selector[1].select(box=(x0, y0, x1, y1))
        elif 0 <= point[0] < 1 and 0 <= point[1] < 1:
            found = self.selector[1].select(point=point)
        else:
            return
        state = self.cut
        source, mask, threshold = self._editable(state)
        if keep and state.mask is None and (mask == 255).all():
            mask = np.zeros_like(mask)  # nothing is cut out yet: keep only this
        new = np.where(found, 255 if keep else 0, mask).astype(np.uint8)
        if np.array_equal(new >= threshold * 255.0, mask >= threshold * 255.0):
            self.say("Nothing changed there. Click another spot, or drag a box around it")
            return
        self.edit_mask(source, new, threshold, "magic wand")
        self.say("Shape kept" if keep else "Shape erased")

    def keep_largest_part(self) -> None:
        if not self.step1_open:
            return
        source, mask, threshold = self._editable(self.cut)
        keep = mask >= threshold * 255.0
        loose = keep & ~main_part(keep)
        if not loose.any():
            self.say("The cut-out is already in one piece")
            return
        self.edit_mask(source, np.where(loose, 0, mask).astype(np.uint8), threshold, "keep largest part")
        self.say("Only the largest part was kept")

    def rotate(self, turns: int) -> None:
        """Turn the picture by quarter turns, counter-clockwise."""
        if self.step1_open:
            self._push_cut(rotate_state(self.cut, turns), "rotate")
            self.say("Picture rotated")

    def cutout_check(self) -> tuple[str, bool]:
        """(warning about the cut-out or "", whether it has loose parts)."""
        state = self.cut
        if state is None:
            return "", False
        if self._checked is None or self._checked[0] is not state:
            self._checked = state, self._check(state)
        return self._checked[1]

    @staticmethod
    def _check(state: State) -> tuple[str, bool]:
        if state.mask is not None:
            threshold = DEFAULT_THRESHOLD if state.threshold is None else state.threshold
            keep = state.mask >= threshold * 255.0
        else:
            keep = state.base_image[..., 3] >= OPAQUE_ALPHA
        kept = int(keep.sum())
        share = kept / keep.size
        if state.mask is not None and state.method not in (ALPHA_METHOD, EDITED_METHOD):
            if share < LOW_KEPT:
                return (
                    f"Only {100 * share:.0f}% of the picture was kept. Try another "
                    "method, or hold Ctrl and click the subject with the Magic Wand.",
                    False,
                )
            if share > HIGH_KEPT:
                return "Almost nothing was removed. Try another method.", False
            unsure = int(((state.mask > 25) & (state.mask < 230)).sum())
            if state.method != FLOOD_METHOD and unsure > UNSURE_RATIO * kept:
                return (
                    "This method was unsure about the picture. Check the result, "
                    "or try another method.",
                    count_parts(keep) > 1,
                )
        parts = count_parts(keep) if kept else 0
        if parts > 1:
            return (
                f"The cut-out has {parts} separate parts, which will not hold "
                "together. Join them with the Eraser while holding Ctrl, or keep only "
                "the largest.",
                True,
            )
        return "", False

    # ---------- crop and resize ----------

    def detail_text(self) -> str:
        """The resolution in plain words."""
        s, state = self.settings, self.state
        h, w = (1, 1) if state is None else state.image.shape[:2]
        size, ppm, capped = resize_target(w, h, s.width_mm, s.height_mm, s.nozzle_mm, s.detail)
        text = f"Detail: {ppm:.3g} pixels per mm ({size[0]} \u00d7 {size[1]} px)"
        if capped:
            text += f" - limited to {MAX_RESIZE_MEGAPIXELS:g} megapixels"
        return text

    def size_warning(self) -> str:
        """What is wrong with the size of the keychain, or ""."""
        s, state = self.settings, self.state
        if state is None:
            return ""
        h, w = state.image.shape[:2]
        text = []
        # the picture lies in the middle of the bed, the tab sticks out
        x0, y0, x1, y1 = 0.0, 0.0, s.width_mm, s.height_mm
        shape = self.tab_shape()
        if shape is not None:
            a, b, c, d = shape.outline.bounds
            x0, y0, x1, y1 = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
        needs = (
            2 * max(s.width_mm / 2 - x0, x1 - s.width_mm / 2),
            2 * max(s.height_mm / 2 - y0, y1 - s.height_mm / 2),
        )
        if s.bed_mm and (needs[0] > s.bed_mm[0] or needs[1] > s.bed_mm[1]):
            text.append(
                f"The keychain is too large for the print bed ({s.bed_mm[0]:g} \u00d7 "
                f"{s.bed_mm[1]:g} mm). Make it smaller."
            )
        if (
            state.cropped
            and not s.width_auto
            and not s.height_auto
            and aspect_mismatch(w, h, s.width_mm, s.height_mm)
        ):
            text.append(
                "Width and height are both fixed and do not match the picture's "
                "proportions, so it will be stretched. Set one side to auto to keep them."
            )
        return "\n".join(text)

    def printer_text(self) -> str:
        """What the template says about the printer."""
        s = self.settings
        if s.template is None or s.bed_mm is None:
            return "No usable template found. Put an Orca project (.3mf) in the template folder."
        heads = "1 toolhead" if s.toolheads == 1 else f"{s.toolheads} toolheads"
        return (
            f"{s.printer}\n{s.bed_mm[0]:g} \u00d7 {s.bed_mm[1]:g} mm bed, {heads}, "
            f"{s.nozzle_mm:g} mm nozzle"
        )

    def thin_warning(self) -> str:
        """About details that the nozzle cannot print, or ""."""
        found = self.thin()
        if found is None or not found[1]:
            return ""
        one = found[1] == 1
        return (
            f"{found[1]} detail{' is' if one else 's are'} thinner than the "
            f"{self.settings.nozzle_mm:g} mm nozzle and may print broken or not at all. "
            "Make the keychain larger, or use a picture with thicker lines."
        )

    def crop(self) -> bool:
        """Crop to the subject and resize to the keychain size, at the detail
        that the nozzle can print."""
        if not self.step1_open:
            return False
        cut, s = self.cut, self.settings
        state = replace(cut, image=cut.base_image, palette=self.state.palette, **_UNCUT)
        try:
            box = subject_box(state)
        except ValueError as exc:
            logger.error("crop: %s", exc)
            self.say(
                "Crop failed: nothing to crop to "
                "(mask empty at the current threshold / image fully transparent)"
            )
            return False
        self.say("Cropping and resizing...")
        # the auto side comes from the crop box first, then the pixel size
        # from the final keychain size and the nozzle
        self._follow(aspect=(box[2], box[3]))
        target, ppm, capped = resize_target(
            box[2], box[3], s.width_mm, s.height_mm, s.nozzle_mm, s.detail
        )
        try:
            new, box, size = crop_and_resize(state, target, box)
        except ValueError as exc:
            logger.error("crop: %s", exc)
            self.say(f"Crop failed: {exc}")
            return False
        logger.info(
            "crop: box x=%d y=%d w=%d h=%d of %s -> %dx%d px (%.2f px/mm%s), keychain %.1fx%.1f mm",
            *box, describe(state.image), *size, ppm, ", capped" if capped else "",
            s.width_mm, s.height_mm,
        )
        self.push(new, "crop and resize")
        self.say(
            f"Cropped to {'mask' if state.mask is not None else 'image'} and resized "
            f"to {size[0]}x{size[1]} px ({ppm:.3g} pixels per mm)"
        )
        return True

    # ---------- colours ----------

    def detect_colours(self) -> Job | None:
        if not self.step2_open:
            return None
        k = self.settings.detect_count
        # the original colours (before any Match Colours), independent copy
        image = self.state.base_image.copy()
        logger.info("detect: %d colours on %s", k, describe(image))

        def done(colours) -> None:
            self.set_palette(colours, "detect colours")
            self.say(f"Detected {len(colours)} colours - add or remove to adjust")

        def failed(error) -> None:
            self.say(
                "Colour detection failed: image has no opaque pixels"
                if isinstance(error, ValueError)
                else self._failure("Colour detection", error)
            )

        return self._begin(Job(
            "detect_colors", "Detecting colours... please wait",
            lambda _report: detect_colors(image, k), done, failed,
            has_progress=False, can_cancel=False,
        ))

    def set_palette(self, colours, what: str = "palette") -> None:
        """An edited palette is a new undo step. A matched picture no longer
        reflects it: the full-colour one shows again, and step 3 locks until
        Match Colours runs."""
        state = self.state
        self.push(replace(
            state, image=state.base_image, prematch=None, palette=tuple(colours), matched=False
        ), what)

    def pick_colour(self, x: float, y: float) -> bool:
        """Add the colour at a point to the palette. Returns False if there
        is none, so the user can click again."""
        if not self.step2_open or not (0 <= x < 1 and 0 <= y < 1):
            return False
        image = self.state.base_image
        h, w = image.shape[:2]
        r, g, b, a = (int(v) for v in image[int(y * h), int(x * w)])
        if a == 0:
            self.say("That pixel is transparent - pick a visible colour")
            return False
        if (r, g, b) in self.palette:
            self.say("That colour is already in the palette")
            return True
        logger.info("palette: added #%02X%02X%02X", r, g, b)
        self.set_palette([*self.palette, (r, g, b)])
        self.say("Colour added to the palette")
        return True

    def remove_colour(self, index: int) -> None:
        colours = self.palette
        if self.step2_open and 0 <= index < len(colours):
            logger.info("palette: removed #%02X%02X%02X", *colours.pop(index))
            self.set_palette(colours)

    def move_colour(self, index: int, delta: int) -> None:
        """Swap a colour with its neighbour (-1 up, +1 down). The order only
        decides which colours are raised and so the backing / tab choices: a matched
        picture stays matched."""
        colours, target = self.palette, index + delta
        if self.busy or not (0 <= index < len(colours) and 0 <= target < len(colours)):
            return
        colours[index], colours[target] = colours[target], colours[index]
        self.push(replace(self.state, palette=tuple(colours)), "order of the colours")

    def match_colours(self) -> Job | None:
        if not self.step2_open:
            return None
        palette = self.palette
        if not palette:
            self.say("Palette is empty - detect or pick colours first")
            return None
        # always match from the pre-match picture (never re-quantise a
        # quantised image), independent copy
        image = self.state.base_image.copy()
        sizes = self._cell_mm(), self.settings.nozzle_mm
        logger.info("match: %d colour(s) on %s", len(palette), describe(image))

        def work(report):
            matched = match_colors_image(
                image, palette, lambda d, t: report(0.4 * d / max(1, t))
            )
            # done() needs these: they are remembered
            labels, _n = self._labels(matched, lambda d, t, _s: report(0.4 + 0.4 * d / max(1, t)))
            thin = export3mf.thin_details(labels, *sizes)
            report(1.0)
            return matched, thin

        def done(result) -> None:
            (matched, thin), state = result, self.state
            # the picture before the match is kept, so that the next match
            # starts from the original colours
            self.push(State(
                image=matched, cropped=state.cropped, matched=True, palette=state.palette,
                prematch=state.base_image, original=state.original,
                sharp=state.sharp, full=state.cut if state.full else None, box=state.box,
            ), "match colours")
            # the backing has the most-used colour until the user picks one
            self._follow_colours(reset_backing="backing_colour" not in self.settings.own)
            self._stamp()
            self._thin = (self.printed()[0], *sizes), thin
            apart = export3mf.parts_apart(self._outline(), self.tab_shape(), CRUMB_MM2)
            if apart > 0:
                self.say(
                    f"{apart} part{'s are' if apart != 1 else ' is'} not "
                    "connected to the rest and would come off the print"
                )
            else:
                self.say(f"Matched to {len(palette)} colours. This is what will print")

        def failed(error) -> None:
            self.say(
                "Colour matching failed: image has no visible pixels"
                if isinstance(error, ValueError)
                else self._failure("Colour matching", error)
            )

        return self._begin(Job(
            "match_colours", "Matching colours... please wait", work, done, failed
        ))

    # ---------- key ring tab ----------

    def _tab_options(self, colour: int) -> export3mf.TabOptions:
        s = self.settings
        return export3mf.TabOptions(
            s.tab_width_mm, s.tab_hole_mm, colour, s.tab_pos, s.tab_angle, s.tab_fillet_mm
        )

    def tab_shape(self):
        """The tab as the export places it (mm, y down), or None if it is off,
        does not fit, or the picture is not matched yet."""
        state, s = self.state, self.settings
        if state is None or not state.matched or not s.tab:
            return None
        body, options = self._outline(), self._tab_options(0)
        if self._tab is None or self._tab[0] is not body or self._tab[1] != options:
            try:
                shape = export3mf.place_tab(
                    body, options,
                    s.tab_pos and (s.tab_pos[0] * s.width_mm, s.tab_pos[1] * s.height_mm),
                    y_up=False,
                )
            except ValueError as exc:
                logger.debug("tab: not drawn: %s", exc)
                shape = None
            self._tab = body, options, shape
        return self._tab[2]

    def _outline(self):
        """The outline of the matched picture (mm, y down)."""
        state, key = self.state, (self.settings.width_mm, self.settings.height_mm)
        if self._body is None or self._body[0] is not state or self._body[1] != key:
            mask = state.image[..., 3] >= OPAQUE_ALPHA
            self._body = state, key, export3mf.outline_from_mask(mask, *key)
        return self._body[2]

    # ---------- the solids ----------

    def _builder(self) -> Callable[..., export3mf.KeychainModel]:
        """build(report, ...) makes the solids from what is set now, without
        loose crumbs. It can run on a thread: it shares nothing with the
        screen."""
        s, palette, image = self.settings.copy(), self.palette, self.state.image.copy()
        tab = self._tab_options(palette.index(s.tab_colour)) if s.tab else None
        backing = (
            export3mf.BackingOptions(s.backing_mm, palette.index(s.backing_colour))
            if s.backing
            else None
        )
        logger.info("solids: %s, %d colour(s), %s", describe(image), len(palette), s)

        def build(report, drop_loose_mm2: float = CRUMB_MM2, **options):
            return export3mf.build_model(
                image, palette, s.width_mm, s.height_mm, s.thickness_mm, s.toolheads,
                tab=tab,
                backing=backing,
                drop_loose_mm2=drop_loose_mm2,
                progress_cb=lambda d, t, _s: report(d / max(1, t)),
                raised_mm=s.raised_mm,
                speck_mm2=s.cleanup_mm2,
                top=export3mf.Edge(s.top_edge, s.top_edge_mm),
                bottom=export3mf.Edge(s.bottom_edge, s.bottom_edge_mm),
                layers=export3mf.template_layers(s.template) if s.template else export3mf.Layers(),
                **options,
            )

        return build

    def model_key(self) -> tuple | None:
        """Changes when the solids do; None while there are none."""
        if self.state is None or not self.state.matched or not self.palette:
            return None
        s = vars(self.settings)
        return self._moves, *(s[name] for name in s if name not in _NOT_IN_MODEL)

    def model_work(self) -> Callable[[Callable[[float], None]], export3mf.KeychainModel]:
        """Makes the solids for the 3D preview, on any thread. The colours do
        not overlap here: on the screen that would flicker."""
        build = self._builder()
        return lambda report: build(report, overlap_mm=0.0)

    # ---------- saving ----------

    def can_save(self) -> bool:
        """Says what is missing if not."""
        if not self.step3_open:
            return False
        if not self.palette:
            self.say("Palette is empty - detect or pick colours first")
        elif self.settings.template is None:
            self.say(f"No template project found in {TEMPLATE_DIR}")
        else:
            return True
        return False

    def suggested_path(self) -> Path:
        """Named after the picture, in the folder last saved to."""
        folder = self.save_dir if self.save_dir.is_dir() else APP_DIR
        stem = Path(self.loaded.path).stem if self.loaded else "keychain"
        return folder / f"{stem}.3mf"

    def save(self, path: str, loose: str = "ask") -> Job | None:
        """Build and write the 3MF. ``loose``: "ask" about parts that nothing
        holds (finish() returns LooseParts), "drop" them or "keep" them."""
        if not self.can_save():
            return None
        if not path.lower().endswith(".3mf"):
            path += ".3mf"
        self.save_dir = Path(path).parent
        self.saved = False  # until the new one is written
        self._follow()
        build, template = self._builder(), self.settings.template

        def work(report):
            def most(fraction: float) -> None:
                report(0.85 * fraction)

            model = build(most, math.inf if loose == "drop" else CRUMB_MM2)
            if model.loose_parts_mm2 and loose == "ask":
                return model  # nothing is written before the user decides
            export3mf.write_3mf(
                template,
                path,
                model,
                progress_cb=lambda d, t, _s: report(0.85 + 0.15 * d / max(1, t)),
            )
            return model

        def done(model) -> LooseParts | None:
            left = model.loose_parts_mm2
            if left and loose == "ask":
                self.say("Not saved: the keychain has loose parts")
                return LooseParts(left)
            self.saved = True
            self.guide = model.loads()
            stops = len(model.pauses)
            self.say(
                f"Saved {Path(path).name} "
                f"({model.width_mm:.1f}x{model.height_mm:.1f}x{model.total_mm:.1f} mm, "
                f"{len(model.parts)} parts, "
                + (f"{stops} pause{'s' if stops != 1 else ''}, " if stops else "")
                + (f"{len(left)} LOOSE part(s)" if left else "verified")
                + " - open it in the slicer to preview)"
            )
            return None

        def failed(error) -> None:
            if isinstance(error, (ValueError, RuntimeError)):
                self.say(f"3MF generation failed: {error}")
            elif isinstance(error, OSError):
                # e.g. the file is open in the slicer, or the folder is read-only
                self.say(
                    f"Could not save {Path(path).name}: {error.strerror or error} "
                    "(is it open in the slicer?)"
                )
            else:
                self.say(f"3MF generation failed: {error!r}")

        return self._begin(Job(
            "save", "Generating 3MF... please wait", work, done, failed
        ))
