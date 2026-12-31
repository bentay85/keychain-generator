import json
import struct

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend import models
from backend.constants import BIREFNET_FILES, BIREFNET_FP16, SELECT_FILES, SELECT_MODEL
from backend.paths import TEMPLATE_DIR

TEMPLATE = TEMPLATE_DIR / "Snapmaker U1.3mf"
BLACK, WHITE = (0, 0, 0), (255, 255, 255)
RED, GREEN, BLUE, YELLOW, PURPLE = (
    (220, 30, 30),
    (30, 200, 60),
    (30, 60, 220),
    (230, 220, 40),
    (150, 40, 200),
)


ROOT = Path(__file__).parent.parent
# The models that the setup exe has downloaded, else those of a checkout, which
# are downloaded when a test first needs them: these tests are never skipped.
MODEL_HOME = ROOT / "bin" if all(
    (ROOT / "bin/models" / model / name).is_file()
    for model, files in ((BIREFNET_FP16, BIREFNET_FILES), (SELECT_MODEL, SELECT_FILES))
    for name, *_ in files
) else ROOT

# A yellow disc on white, with a house on it that has a round green door
SAMPLE = np.array(Image.open(ROOT / "media/sample_input.png").convert("RGBA"))
_y, _x = np.mgrid[:800, :800]
DISC = (_x - 400) ** 2 + (_y - 400) ** 2 < 280**2
DOOR = (_x - 400) ** 2 + (_y - 485) ** 2 < 55**2
AT_DOOR, AT_DISC = (0.5, 0.606), (0.2, 0.5)


def overlap(a, b) -> float:
    """1 when two shapes are the same, 0 when they have nothing in common."""
    return (a & b).sum() / (a | b).sum()


@pytest.fixture(scope="module")
def _helpers():
    """Loaded once per file, and gone before the next file starts its own."""
    helpers = models.Helper("remove"), models.Helper("select")
    yield helpers
    for helper in helpers:
        helper.stop()


@pytest.fixture
def real_models(_helpers, monkeypatch):
    """BiRefNet and SAM 2.1 themselves, each started when it is first used."""
    monkeypatch.setenv("KEYCHAIN_GENERATOR_HOME", str(MODEL_HOME))
    monkeypatch.setattr(models, "REMOVER", _helpers[0])
    monkeypatch.setattr(models, "SELECTOR", _helpers[1])


def blocks_image(colours, w=120, h=80, margin=10) -> np.ndarray:
    """RGBA image: equal vertical bands of the given colours inside a
    transparent margin."""
    rgba = np.zeros((h, w, 4), np.uint8)
    n = len(colours)
    inner = w - 2 * margin
    for i, c in enumerate(colours):
        x0 = margin + inner * i // n
        x1 = margin + inner * (i + 1) // n
        rgba[margin : h - margin, x0:x1] = (*c, 255)
    return rgba


@pytest.fixture
def three_colour():
    pal = [RED, GREEN, BLUE]
    return blocks_image(pal), pal


class Client:
    """A window made of nothing: it sends commands to a Server and puts the
    pictures together from what comes back."""

    def __init__(self, state=None):
        from backend.server import Server

        self.said, self.warned, self.loose, self.progress = [], [], [], []
        self.models = []
        self.kinds, self.layers, self.shape, self.s = [], {}, None, None
        self._buffer = b""
        self.server = Server(self)
        self.engine = self.server.engine
        if state is not None:
            self.engine.start(state)
        self.server._sync()

    # what the server writes to
    def write(self, data):
        self._buffer += data

    def flush(self):
        while len(self._buffer) >= 4:
            size = struct.unpack("<I", self._buffer[:4])[0]
            header = json.loads(self._buffer[4 : 4 + size])
            end = 4 + size + header.get("bytes", 0)
            if len(self._buffer) < end:
                return
            pixels, self._buffer = self._buffer[4 + size : end], self._buffer[end:]
            self._receive(header, pixels)

    def _receive(self, m, pixels):
        kind = m["type"]
        self.kinds.append(kind)
        if kind == "state":
            self.s = m
        elif kind == "say":
            self.said.append(m["text"])
        elif kind == "warn":
            self.warned.append((m["title"], m["text"]))
        elif kind == "model":
            self.models.append(m)
        elif kind == "loose":
            self.loose.append(m)
        elif kind == "progress":
            self.progress.append(m["value"])
        elif kind == "hover":
            self.shape = np.frombuffer(pixels, np.uint8).reshape(m["h"], m["w"]) if pixels else None
        elif kind in ("picture", "patch"):
            bgra = np.frombuffer(pixels, np.uint8).reshape(m["h"], m["w"], 4)
            rgba = bgra[..., [2, 1, 0, 3]]
            if kind == "patch":
                y, x = m["y"], m["x"]
                self.layers["picture"][y : y + m["h"], x : x + m["w"]] = rgba
            else:
                self.layers[m["layer"]] = rgba.copy() if m["w"] else None

    def send(self, command, **arguments):
        """Send a command, without waiting for the job it starts."""
        self.server.handle(json.loads(json.dumps({"do": command, **arguments})))
        return self

    def do(self, command, **arguments):
        return self.send(command, **arguments).wait()

    def wait(self):
        """Until no job and no 3D preview is under way."""
        while self.engine.busy or self.server._solid_job is not None:
            self.server.handle(self.server._inbox.get(timeout=30))
        return self

    def change(self, **settings):
        for name, value in settings.items():
            self.do("change", name=name, value=value)
        return self

    def paint(self, *points, keep=False, radius=14 / 120):
        x, y = points[0]
        self.send("brush_down", x=x, y=y, radius=radius, keep=keep)
        for x, y in points[1:]:
            self.send("brush_to", x=x, y=y)
        return self.send("brush_up")

    @property
    def state(self):
        return self.engine.state

    @property
    def picture(self):
        return self.layers["picture"]

    @property
    def under(self):
        return self.layers.get("under")


def masked_client(method="birefnet-general-lite-fp16", threshold=0.5, tolerance=None):
    """A red picture whose middle is kept."""
    from backend.imaging import State, apply_threshold

    rgba = np.full((80, 120, 4), 255, np.uint8)
    rgba[..., :3] = RED
    mask = np.zeros((80, 120), np.uint8)
    mask[20:60, 30:90] = 128
    return Client(State(
        image=apply_threshold(rgba, mask, 0.5), source=rgba, mask=mask, threshold=threshold, method=method, tolerance=tolerance,
    ))
