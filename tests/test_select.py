"""The Magic Wand, with the real model (SAM 2.1)."""

import numpy as np

from backend import clickselect
from backend.constants import BIREFNET_FP16, EDITED_METHOD
from backend.imaging import State, apply_threshold

from conftest import AT_DISC, AT_DOOR, DISC, DOOR, SAMPLE, Client, masked_client, overlap

DOOR_BOX = (0.42, 0.53, 0.58, 0.69)


def _cut_out():
    """The sample picture without its white background."""
    mask = DISC.astype(np.uint8) * 255
    return Client(State(
        image=apply_threshold(SAMPLE, mask, 0.5), source=SAMPLE, mask=mask, threshold=0.5, method=BIREFNET_FP16,
    ))


def test_the_model_finds_shapes(real_models):
    selector = clickselect.ClickSelector(SAMPLE)
    for found, shape in (
        (selector.select(point=AT_DOOR), DOOR), (selector.select(box=DOOR_BOX), DOOR), (selector.select(point=AT_DISC), DISC),
    ):
        assert found.shape == shape.shape and overlap(found, shape) > 0.9
    rough = selector.outline(AT_DOOR)  # what the wand highlights
    assert abs(rough.mean() - DOOR.mean()) < 0.003


def test_click_and_box_edit_the_cutout(real_models):
    win = _cut_out().do("tool", name="wand")
    reader = win.engine.selector[1]
    assert win.s["tool"] == "wand"
    win.do("select", keep=False, point=AT_DOOR)
    assert overlap(win.picture[..., 3] > 0, DISC & ~DOOR) > 0.99 and win.picture[485, 400, 3] == 0
    win.do("select", keep=True, box=DOOR_BOX)
    assert win.picture[485, 400, 3] == 255
    assert win.engine.selector[1] is reader and len(win.engine.history.states) == 3  # the picture is read once
    win.do("undo").do("undo")
    assert win.engine.history.pos == 0 and win.s["tool"] == "wand"


def test_first_click_on_an_uncut_picture_keeps_only_the_subject(real_models):
    win = Client(State(image=SAMPLE)).do("tool", name="wand").do("select", keep=True, point=AT_DISC)
    assert win.state.method == EDITED_METHOD and overlap(win.picture[..., 3] > 0, DISC) > 0.9
    steps = len(win.engine.history.states)
    win.do("select", keep=True, point=AT_DISC)  # the same again changes nothing
    assert len(win.engine.history.states) == steps and "Nothing changed" in win.said[-1]


def test_wand_shows_the_shape_and_reads_a_changed_picture_again(real_models):
    win = _cut_out().do("tool", name="wand").do("hover", x=AT_DOOR[0], y=AT_DOOR[1])
    assert abs((win.shape > 0).mean() - DOOR.mean()) < 0.003
    first = win.engine.selector[1]
    win.do("rotate", turns=1)
    x, y = AT_DOOR[1], 0.5  # where the door is now
    win.do("hover", x=x, y=y)  # reads it first: nothing to show yet
    second = win.engine.selector[1]
    assert win.shape is None and second is not first and win.s["tool"] == "wand"
    assert win.do("hover", x=x, y=y).shape.any()
    win.do("rotate", turns=1).do("select", keep=False, point=(0.5, 1 - AT_DOOR[1]))  # reads, then selects
    assert win.engine.selector[1] is not second and win.picture[800 - 485, 400, 3] == 0
    win.do("tool", name="none").do("hover", x=x, y=y)
    assert win.shape is None


def test_missing_model_warns_and_stays_off(monkeypatch):
    def broken(image):
        raise OSError("no internet")

    monkeypatch.setattr(clickselect, "ClickSelector", broken)
    win = masked_client().do("tool", name="wand")
    assert len(win.warned) == 1 and win.s["tool"] == "none" and len(win.engine.history.states) == 1
