"""The engine as a program, for the window in frontend/, which starts
``python -m backend`` and talks to it over standard input and output.

- The window sends one JSON object per line: {"do": <command>, "n": <number>,
  ...}. The commands are the ``_do_`` methods of Server.
- Every answer is a frame: the length of its header (4 bytes, low byte
  first), the header (JSON, with a "type"), then the header's "bytes" bytes
  of pixels, if it has that field.
- "thin" marks the details that are narrower than the nozzle: one byte per cell.
- "model" carries the solids of the 3D preview (meshview.py). It comes some
  time after the state in which "building" was true.
- After every command comes a "state" with all that the window shows, or
  "done" if only the picture changed. Its "n" is the number of the last
  command. The window keeps no state of its own.
- Closing standard input ends the program.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import struct
import sys
import threading
import time
import traceback
from dataclasses import asdict

import numpy as np
from scipy.ndimage import distance_transform_edt

from . import models
from .engine import Engine, LooseParts
from .export3mf import Cancelled
from .imageload import EXTENSIONS
from .log import setup_logging
from .meshview import for_window
from .paths import template_files
from .settings import LABELS, LIMITS

logger = logging.getLogger("keychain_generator.server")

# only the newest of these counts, when several are waiting
LATEST = {"change", "try", "hover"}
TOOLS = {"none", "wand", "eraser", "pick", "tab"}


def to_bgra(image: np.ndarray, opaque: bool = False) -> bytes:
    """An RGBA picture in the order that Windows wants."""
    v = np.ascontiguousarray(image).view("<u4")
    out = (v & 0xFF00FF00) | ((v & 0xFF) << 16) | ((v >> 16) & 0xFF)
    if opaque:
        out |= 0xFF000000
    return out.tobytes()


class Server:
    def __init__(self, output) -> None:
        self._output = output
        self._write_lock = threading.Lock()  # a job reports from its own thread
        self._inbox: queue.Queue = queue.Queue()
        self._last = 0  # number of the last command
        self.tool = "none"  # what the mouse does on the picture
        self._shown: dict[str, tuple] = {}  # layer -> (picture, opaque) in the window
        self._stroke_at: tuple[float, float] | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        # the 3D preview is made beside everything else: nothing waits for it
        self.solid = False
        self._solid_key = None  # what the window has
        self._solid_job: tuple | None = None  # (key, event that cancels it)
        self._marked: np.ndarray | None = None  # the thin details that the window has
        self.engine = Engine(
            lambda text: self._send("say", text=text),
            lambda title, text: self._send("warn", title=title, text=text),
        )

    # ---------- the pipe ----------

    def _send(self, kind: str, pixels: bytes | None = None, **fields) -> None:
        if pixels is not None:
            fields["bytes"] = len(pixels)
        header = json.dumps({"type": kind, **fields}, default=lambda o: o.item()).encode()
        try:
            with self._write_lock:
                self._output.write(struct.pack("<I", len(header)) + header)
                if pixels is not None:
                    self._output.write(pixels)
                self._output.flush()
        except (OSError, ValueError):
            logger.debug("the window is gone")

    def _read(self, source) -> None:
        for line in source:
            if line.strip():
                self._inbox.put(json.loads(line))
        self._inbox.put(None)

    def run(self, source) -> None:
        """Serve the window until it closes the pipe."""
        threading.Thread(target=self._read, args=(source,), daemon=True).start()
        self._send("hello", extensions=EXTENSIONS)
        self._sync()
        while (message := self._inbox.get()) is not None:
            self.handle(message)
        self._cancel.set()
        if self._solid_job is not None:
            self._solid_job[1].set()
        models.stop()  # ends a background removal at once
        if self._thread is not None:
            self._thread.join(60)

    def handle(self, message) -> None:
        if callable(message):  # a job has ended
            self._guard(message)
        elif not self._outdated(message):
            self._last = message.pop("n", self._last)
            self._guard(getattr(self, "_do_" + message.pop("do")), **message)

    def _outdated(self, message: dict) -> bool:
        """A newer one of the same kind is already waiting."""
        if message["do"] not in LATEST:
            return False
        with self._inbox.mutex:
            following = self._inbox.queue[0] if self._inbox.queue else None
        return (
            isinstance(following, dict)
            and following["do"] == message["do"]
            and following.get("name") == message.get("name")
        )

    def _guard(self, action, **arguments) -> None:
        """An error in one command must not end the program."""
        try:
            quiet = action(**arguments)
        except Exception as exc:
            logger.exception("command failed")
            traceback.print_exc()
            quiet = False
            self._send("warn", title="Something went wrong", text=f"{type(exc).__name__}: {exc}")
        if quiet:
            self._send("done", n=self._last)
        else:
            self._sync()

    # ---------- what the window shows ----------

    def _sync(self) -> None:
        self._drop_tool()
        editing = self.tool in ("wand", "eraser")
        self._layer("picture", self.engine.picture(self.tool == "pick", editing))
        self._layer("under", self.engine.underlay(editing), opaque=editing)
        self._mark_thin()
        self._follow_solid()
        self._send("state", **self.state())

    def _mark_thin(self) -> None:
        """A ring around every detail that is too thin, so that the detail
        itself still shows."""
        found = None if self.engine.shows_cut(self.tool in ("wand", "eraser")) else self.engine.thin()
        cells = found[0] if found and found[1] else None
        if cells is self._marked:
            return
        self._marked = cells
        if cells is None:
            self._send("thin", w=0, h=0)
            return
        away = distance_transform_edt(~cells)
        ring = (away >= 2) & (away <= max(4, max(cells.shape) / 200))
        self._send("thin", ring.astype(np.uint8).tobytes(), w=cells.shape[1], h=cells.shape[0])

    def _drop_tool(self) -> None:
        """Turn the tool off when its step is locked. It stays on while a job runs."""
        engine = self.engine
        if engine.busy or self.tool == "none":
            return
        works = {
            "wand": engine.step1_open,
            "eraser": engine.step1_open,
            "pick": engine.step2_open,
            "tab": engine.step3_open and engine.settings.tab,
        }
        if not works[self.tool]:
            self.tool = "none"

    def _follow_solid(self) -> None:
        """Bring the 3D preview up to date, on a thread of its own."""
        engine = self.engine
        key = engine.model_key()
        if key is None:
            self.solid = False
        if not self.solid or key == self._solid_key or engine.busy:
            return
        if self._solid_job is not None:
            if self._solid_job[0] != key:
                self._solid_job[1].set()  # the next one starts when it has ended
            return
        stop = threading.Event()
        self._solid_job = key, stop
        make, palette = engine.model_work(), engine.palette

        shown = -1

        def report(fraction: float) -> None:
            nonlocal shown
            if stop.is_set():
                raise Cancelled()
            percent = int(100 * min(max(fraction, 0.0), 1.0))
            if percent != shown and not engine.busy:
                shown = percent
                self._send("progress", value=percent)

        def show(answer, problem: str = "") -> None:
            self._solid_job = None
            if answer is None:
                return
            self._solid_key = key
            data, fields = answer
            self._send("model", data, problem=problem, **fields)

        def work() -> None:
            t0 = time.perf_counter()
            try:
                answer = for_window(make(report), palette)
            except Cancelled:
                self._inbox.put(lambda: show(None))
            except Exception as exc:
                logger.exception("3D preview failed")
                text = str(exc)
                nothing = {"parts": [], "layers": 1, "first": 1.0, "layer": 1.0, "pauses": []}
                self._inbox.put(lambda: show((b"", nothing), text))
            else:
                logger.info("3D preview: done in %.2fs", time.perf_counter() - t0)
                self._inbox.put(lambda: show(answer))

        threading.Thread(target=work, daemon=True).start()

    def _layer(self, name: str, image: np.ndarray | None, opaque: bool = False) -> None:
        """Send a picture, unless the window has the same one."""
        old, was_opaque = self._shown.get(name, (None, False))
        if image is None:
            if old is not None:
                self._send("picture", layer=name, w=0, h=0)
        elif old is None or was_opaque != opaque or not (
            old is image or (old.shape == image.shape and np.array_equal(old, image))
        ):
            h, w = image.shape[:2]
            self._send("picture", to_bgra(image, opaque), layer=name, w=w, h=h)
        self._shown[name] = image, opaque

    def state(self) -> dict:
        engine, settings, state = self.engine, self.engine.settings, self.engine.state
        values = asdict(settings)
        del values["own"]
        cutout, loose = engine.cutout_check()
        editing = self.tool in ("wand", "eraser")
        whole = engine.shows_cut(editing)
        shape = None if whole else engine.tab_shape()
        path = engine.suggested_path()
        return {
            "n": self._last,
            "busy": engine.busy,
            "job": engine.job and {
                "progress": engine.job.has_progress, "cancel": engine.job.can_cancel,
            },
            "loaded": state is not None,
            "cropped": state is not None and state.cropped,
            "matched": state is not None and state.matched,
            "saved": engine.saved,
            "guide": engine.guide if engine.saved else [],
            "next": engine.next_step,
            "step1": engine.step1_open,
            "step2": engine.step2_open,
            "step3": engine.step3_open,
            "undo": not engine.busy and engine.history.can_undo,
            "redo": not engine.busy and engine.history.can_redo,
            "tool": self.tool,
            "solid": self.solid,
            "building": self._solid_job is not None,
            "settings": values,
            "limits": {name: settings.limits(name) for name in LIMITS},
            "methods": engine.methods(),
            "templates": [(p.name, str(p)) for p in template_files()],
            "colours": engine.flat_colours(),
            "palette": engine.palette,
            "places": engine.places(),
            "notes": engine.notes if state is not None else [],
            "cutout": cutout,
            "loose": loose,
            "printer": engine.printer_text(),
            "detail": engine.detail_text(),
            "size_warning": engine.size_warning(),
            "thin": engine.thin_warning(),
            "scene": engine.scene(editing),
            "whole": whole,
            "threshold_works": engine.threshold_works,
            "tolerance_works": engine.tolerance_works,
            "fill_works": engine.fill_works and engine.step1_open,
            "tab": shape and {
                "outline": list(shape.outline.exterior.coords),
                "hole": list(shape.hole.exterior.coords),
            },
            "folder": str(path.parent),
            "file": path.name,
        }

    # ---------- jobs ----------

    def _start(self, job, after=None) -> None:
        """Run a job of the engine on a thread. ``after`` gets what the engine
        answers, if the job succeeds. Without a job there is nothing to do."""
        if job is None:
            return
        self._cancel = cancel = threading.Event()
        shown = -1

        def report(fraction: float) -> None:
            nonlocal shown
            if cancel.is_set():
                raise Cancelled()
            percent = int(100 * min(max(fraction, 0.0), 1.0))
            if percent != shown:
                shown = percent
                self._send("progress", value=percent)

        def finished(result) -> None:
            answer = self.engine.finish(result)
            if after is not None:
                after(answer)

        def work() -> None:
            t0 = time.perf_counter()
            try:
                result = job.work(report)
            except Cancelled:
                self._inbox.put(self.engine.cancelled)
            except BaseException as exc:  # noqa: BLE001 - the engine reports it
                logger.exception("%s failed", job.name)
                self._inbox.put(lambda exc=exc: self._failed(exc))
            else:
                logger.info("%s: done in %.2fs", job.name, time.perf_counter() - t0)
                self._inbox.put(lambda: finished(result))

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def _failed(self, error: BaseException) -> None:
        if self.engine.job.name == "select":
            self.tool = "none"  # the wand cannot work without its model
        self.engine.fail(error)

    def _do_cancel(self) -> None:
        if self.engine.busy:
            self._cancel.set()
            self.engine.say("Cancelling...")

    # ---------- settings ----------

    def _do_change(self, name: str, value) -> None:
        if name not in LABELS and name not in ("toolheads", "nozzle_mm"):  # (these are for tests)
            raise ValueError(f"no such setting: {name}")
        if isinstance(value, list):  # colours and positions
            value = tuple(value)
        self.engine.change(name, value)

    def _do_try(self, name: str, value) -> bool:
        """A slider is moving: show the cut-out it gives, without an undo step."""
        engine = self.engine
        engine.change(name, value, record=False)
        if engine.busy:
            return True
        if name == "threshold" and engine.threshold_works:
            engine.trial = engine.try_threshold()
        elif name == "tolerance" and engine.tolerance_works:
            engine.trial = engine.try_tolerance()
        elif name != "cleanup_mm2" or self.tool != "none":
            return True
        if engine.shows_cut(False):  # instead of the cropped picture
            return False
        self._layer("picture", engine.picture())
        return True

    def _do_commit(self) -> None:
        """The sliders have come to rest."""
        self.engine.commit()

    # ---------- buttons ----------

    def _do_load(self, path: str) -> None:
        if self.engine.load(path):
            self.tool = "none"

    def _do_undo(self) -> None:
        self.engine.undo()

    def _do_redo(self) -> None:
        self.engine.redo()

    def _do_rotate(self, turns: int) -> None:
        self.engine.rotate(turns)

    def _do_remove_background(self) -> None:
        self._start(self.engine.remove_background())

    def _do_largest(self) -> None:
        self.engine.keep_largest_part()

    def _do_crop(self) -> None:
        if self.engine.crop():
            self.tool = "none"  # it would keep the removed parts visible

    def _do_detect(self) -> None:
        self._start(self.engine.detect_colours())

    def _do_match(self) -> None:
        self._start(self.engine.match_colours())

    def _do_remove_colour(self, index: int) -> None:
        self.engine.remove_colour(index)

    def _do_move_colour(self, index: int, delta: int) -> None:
        self.engine.move_colour(index, delta)

    def _do_solid(self, on: bool) -> None:
        self.solid = on and self.engine.step3_open
        if self.solid:
            self.tool = "none"

    def _do_save(self, path: str, loose: str = "ask") -> None:
        def after(parts: LooseParts | None) -> None:
            if parts is not None:  # the window asks, then sends this again
                self._send(
                    "loose", path=path, count=len(parts.areas_mm2),
                    largest=max(parts.areas_mm2),
                )

        self._start(self.engine.save(path, loose), after)

    # ---------- the mouse on the picture ----------

    def _do_tool(self, name: str) -> None:
        if name not in TOOLS:
            raise ValueError(f"no such tool: {name}")
        if self.engine.busy:
            return
        self.engine.brush_cancel()
        self.tool = name
        if name != "none":  # the tools work on the flat picture
            self.solid = False
        if name == "wand" and not self.engine.can_select:
            self._start(self.engine.read_for_selection())

    def _do_pick(self, x: float, y: float) -> None:
        """One pick per press of the button: a colour turns it off again."""
        if self.engine.pick_colour(x, y):
            self.tool = "none"

    def _do_select(self, keep: bool, point=None, box=None) -> None:
        engine = self.engine

        def select(_answer=None) -> None:
            engine.select(keep, point and tuple(point), box and tuple(box))

        if engine.can_select:
            select()
        else:  # another picture since the wand was turned on
            self._start(engine.read_for_selection(), select)

    def _do_hover(self, x: float, y: float) -> bool:
        """The shape that a click there would take."""
        engine = self.engine
        if self.tool != "wand" or not engine.step1_open:
            self._send("hover", w=0, h=0)
            return True
        if not engine.can_select:
            self._start(engine.read_for_selection())
            self._send("hover", w=0, h=0)
            return False
        try:
            found = engine.selector[1].outline((x, y))
        except models.ModelError:  # a click will say so
            logger.exception("hover failed")
            found = np.zeros((1, 1), bool)
        h, w = found.shape
        self._send("hover", found.astype(np.uint8).tobytes(), w=w, h=h)
        return True

    def _do_brush_down(self, x: float, y: float, radius: float, keep: bool) -> bool:
        image = self.engine.brush_down(x, y, radius, keep)
        if image is not None:
            self._radius = radius
            self._stroke_at = x, y
            self._paint(image, x, y)
        return True

    def _do_brush_to(self, x: float, y: float) -> bool:
        image = self.engine.brush_to(x, y)
        if image is not None:
            self._paint(image, x, y)
        return True

    def _do_brush_up(self) -> None:
        self.engine.brush_up()

    def _paint(self, image: np.ndarray, x: float, y: float) -> None:
        """Send the part of the picture that the brush has just changed."""
        h, w = image.shape[:2]
        (ax, ay), self._stroke_at = self._stroke_at, (x, y)
        r = max(self._radius * w, 0.5) + 2
        x0, x1 = (min(max(int(v), 0), w) for v in (min(ax, x) * w - r, math.ceil(max(ax, x) * w + r)))
        y0, y1 = (min(max(int(v), 0), h) for v in (min(ay, y) * h - r, math.ceil(max(ay, y) * h + r)))
        old = self._shown["picture"][0]
        if old is not image and not (  # the first dab: is the rest as it was?
            old.shape == image.shape
            and np.array_equal(old[:y0], image[:y0])
            and np.array_equal(old[y1:], image[y1:])
            and np.array_equal(old[y0:y1, :x0], image[y0:y1, :x0])
            and np.array_equal(old[y0:y1, x1:], image[y0:y1, x1:])
        ):
            self._layer("picture", image)
            return
        self._shown["picture"] = image, False
        if x0 < x1 and y0 < y1:
            self._send("patch", to_bgra(image[y0:y1, x0:x1]), x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def main() -> None:
    parser = argparse.ArgumentParser(prog="backend")
    parser.add_argument(
        "--log", action="store_true", help="write a detailed log to the logs folder"
    )
    args = parser.parse_args()
    # standard output carries the answers: what libraries print goes to stderr
    source = os.fdopen(os.dup(0), "rb")
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.stdout = sys.stderr
    setup_logging(args.log)
    logger.info("=== Keychain Generator starting ===")
    logger.info("python %s", sys.version)
    models.warm()
    Server(output).run(source)
    logger.info("=== Keychain Generator ended ===")
