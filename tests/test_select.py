"""The Magic Wand, with a stand-in model, and the real model when it is in
bin/models."""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend import clickselect
from backend.constants import EDITED_METHOD, SELECT_FILES, SELECT_MODEL
from backend.imaging import State

from conftest import Client, GREEN, RED, blocks_image, masked_client

ROOT = Path(__file__).parent.parent


class Fake:
    """Selects the left or right half, or the inside of the box."""

    made = 0

    def __init__(self, image):
        Fake.made += 1
        self.shape, self.calls = image.shape[:2], []

    def select(self, point=None, box=None):
        self.calls.append((point, box))
        h, w = self.shape
        found = np.zeros((h, w), bool)
        if box:
            x0, y0, x1, y1 = box
            found[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = True
        elif point[0] < 0.5:
            found[:, : w // 2] = True
        else:
            found[:, w // 2:] = True
        return found

    def outline(self, point):
        return self.select(point)[::4, ::4]


@pytest.fixture
def fake(monkeypatch):
    Fake.made = 0
    monkeypatch.setattr(clickselect, "ClickSelector", Fake)


def test_click_and_box_edit_the_cutout(fake):
    win = masked_client().do("tool", name="wand")
    assert win.s["tool"] == "wand" and Fake.made == 1
    win.do("select", keep=False, point=(0.25, 0.5))
    alpha = win.picture[..., 3]
    w = alpha.shape[1]
    assert (alpha[:, : w // 2] == 0).all() and alpha[40, w // 2 + 5] == 255
    win.do("select", keep=True, box=(0.1, 0.1, 0.4, 0.5))
    assert win.engine.selector[1].calls[-1] == (None, (0.1, 0.1, 0.4, 0.5))
    assert win.picture[30, 30, 3] == 255 and win.picture[70, 30, 3] == 0
    assert Fake.made == 1 and len(win.engine.history.states) == 3  # the picture is read once
    win.do("undo").do("undo")
    assert win.engine.history.pos == 0 and win.s["tool"] == "wand"


def test_first_click_on_an_uncut_picture_keeps_only_the_subject(fake):
    image = blocks_image([RED, GREEN])
    image[..., 3] = 255
    win = Client(State(image=image)).do("tool", name="wand").do("select", keep=True, point=(0.2, 0.5))
    w = image.shape[1]
    assert win.state.method == EDITED_METHOD
    assert (win.picture[:, : w // 2, 3] == 255).all() and (win.picture[:, w // 2:, 3] == 0).all()
    steps = len(win.engine.history.states)
    win.do("select", keep=True, point=(0.2, 0.5))  # the same again changes nothing
    assert len(win.engine.history.states) == steps and "Nothing changed" in win.said[-1]
    win.do("select", keep=True, point=(0.8, 0.5))
    assert (win.picture[..., 3] == 255).all()


def test_wand_shows_the_shape_and_reads_a_changed_picture_again(fake):
    win = masked_client().do("tool", name="wand").do("hover", x=0.7, y=0.5)
    assert win.shape.shape == (20, 30) and win.shape[:, 15:].all() and not win.shape[:, :15].any()
    win.do("rotate", turns=1)
    win.do("hover", x=0.5, y=0.2)  # reads it first: nothing to show yet
    assert win.shape is None and Fake.made == 2 and win.s["tool"] == "wand"
    assert win.do("hover", x=0.7, y=0.2).shape.any()
    win.do("rotate", turns=1).do("select", keep=False, point=(0.9, 0.5))  # reads, then selects
    assert Fake.made == 3 and win.picture[40, 100, 3] == 0
    win.do("tool", name="none").do("hover", x=0.7, y=0.2)
    assert win.shape is None


def test_missing_model_warns_and_stays_off(monkeypatch):
    def broken(image):
        raise OSError("no internet")

    monkeypatch.setattr(clickselect, "ClickSelector", broken)
    win = masked_client().do("tool", name="wand")
    assert len(win.warned) == 1 and win.s["tool"] == "none" and len(win.engine.history.states) == 1


@pytest.mark.skipif(
    not all((ROOT / "bin/models" / SELECT_MODEL / f[0]).is_file() for f in SELECT_FILES)
    or not (ROOT / "bin/input_images/angelica_pickles.png").is_file(),
    reason="needs the model and the input pictures",
)
def test_real_model(monkeypatch):
    monkeypatch.setenv("KEYCHAIN_GENERATOR_HOME", str(ROOT / "bin"))
    before = dict(os.environ)
    image = np.array(Image.open(ROOT / "bin/input_images/johnny_bravo.png").convert("RGBA"))
    selector = clickselect.ClickSelector(image)
    arm = selector.select(point=(0.88, 0.62))
    assert arm.shape == image.shape[:2] and 0.01 < arm.mean() < 0.1
    rough = selector.outline((0.88, 0.62))  # what the wand highlights
    small = np.asarray(Image.fromarray(arm).resize(rough.shape[::-1], Image.Resampling.NEAREST))
    assert (rough & small).sum() / (rough | small).sum() > 0.8
    body = selector.select(box=(0.04, 0.41, 0.96, 0.99))
    assert 0.1 < body.mean() < 0.4 and body[round(0.68 * len(body)), round(0.45 * body.shape[1])]
    grass = np.array(Image.open(ROOT / "bin/input_images/angelica_pickles.png").convert("RGBA"))
    assert clickselect.ClickSelector(grass).select(point=(0.3, 0.62)).mean() < 0.9
    assert dict(os.environ) == before
