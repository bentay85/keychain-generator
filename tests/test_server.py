"""The engine as the window sees it: commands in, pictures and states out."""

import io
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from backend import engine as engine_module
from backend import imaging
from backend.constants import ALPHA_METHOD, DEFAULT_MODEL, EDITED_METHOD, FLOOD_METHOD
from backend.imaging import State
from backend.server import Server, to_bgra

from conftest import (
    BLACK, BLUE, GREEN, RED, WHITE, Client, blocks_image, masked_client,
)


def _matched(palette=(RED, GREEN, BLUE)):
    return State(image=blocks_image(palette), cropped=True, matched=True, palette=tuple(palette))


# ---------- steps, undo and settings ----------


def test_steps_unlock_in_order_and_undo_locks_them_again():
    win = Client()
    s = win.s
    assert not (s["loaded"] or s["step1"] or s["step2"] or s["step3"] or s["undo"])
    image = blocks_image([RED, GREEN, BLUE])
    win = Client(State(image=image))
    assert win.s["step1"] and not win.s["step2"]
    win.do("crop")
    assert win.s["step2"] and win.s["cropped"] and not win.s["step3"] and win.s["palette"] == []
    win.change(detect_count=3).do("detect")
    assert len(win.s["palette"]) == 3 and not win.s["step3"]
    win.do("match")
    assert win.s["step3"] and win.s["matched"] and win.progress[-1] >= 90
    win.do("remove_colour", index=0)
    assert not win.s["step3"] and len(win.s["palette"]) == 2
    win.do("undo")
    assert win.s["step3"] and len(win.s["palette"]) == 3 and win.s["redo"]
    for _ in range(4):  # match, detect, how many to detect, crop
        win.do("undo")
    assert not win.s["step2"] and not win.s["undo"] and np.array_equal(win.picture, image)
    assert win.do("redo").s["step2"]


def test_settings_follow_each_other_until_edited():
    win = Client(_matched())
    s = win.s["settings"]
    assert (s["backing"], s["backing_mm"], s["thickness_mm"], s["nozzle_mm"]) == (True, 3.0, 1.0, 0.4)
    assert s["detect_count"] == 4 == s["toolheads"]
    assert win.change(toolheads=6).s["settings"]["detect_count"] == 6
    assert win.change(detect_count=5, toolheads=3).s["settings"]["detect_count"] == 5
    s = win.change(tab_width_mm=12.0).s["settings"]
    assert s["tab_hole_mm"] == 7.2
    s = win.change(tab_width_mm=10.0).s["settings"]
    assert s["tab_hole_mm"] == 6.0
    assert win.change(tab_hole_mm=9.9).s["settings"]["tab_hole_mm"] == 8.4  # leaves a wall
    assert win.s["limits"]["tab_hole_mm"][1] == 8.4


def test_backing_and_tab_offer_the_flat_colours():
    win = Client(_matched()).change(toolheads=2)
    red, green, blue = map(list, (RED, GREEN, BLUE))
    assert win.s["colours"] == [red, green]
    win.do("move_colour", index=2, delta=-1)
    assert win.s["colours"] == [red, blue] and win.s["matched"]
    win.do("move_colour", index=0, delta=-1)  # past the end: nothing
    assert win.s["palette"] == [red, blue, green]
    win.change(backing_colour=blue)
    assert win.s["settings"]["tab_colour"] == blue  # follows
    win.change(tab_colour=red, backing_colour=blue)
    assert win.s["settings"]["tab_colour"] == red  # until it is picked


def test_places_say_what_goes_into_which_toolhead():
    win = Client(_matched()).change(toolheads=2)
    assert win.s["places"] == [[0, 0], [0, 1], [1, 0]]
    assert win.change(toolheads=1).s["places"] == [[0, 0], [1, 0], [2, 0]]
    image = blocks_image([RED, GREEN, BLUE])
    image[40, 20:22, :3] = BLACK  # too small to print
    win = Client(State(image=image, cropped=True, palette=(RED, BLACK, GREEN, BLUE))).change(toolheads=1)
    assert win.s["places"] == [[0, 0], [1, 0], [2, 0], [3, 0]]
    assert win.do("match").s["places"] == [[0, 0], None, [1, 0], [2, 0]]


def test_edges_are_checked():
    win = Client(_matched())
    s = win.s["settings"]
    assert (s["top_edge"], s["top_edge_mm"], s["bottom_edge"], s["bottom_edge_mm"]) == ("fillet", 0.5, "fillet", 0.5)
    assert win.change(top_edge="bevel").s["settings"]["top_edge"] == "bevel"
    assert win.change(top_edge="round").s["settings"]["top_edge"] == "bevel" and win.warned
    assert win.change(bottom_edge_mm=-1).s["settings"]["bottom_edge_mm"] == 0


def test_3d_preview_follows_the_settings_and_ends_with_the_step():
    win = Client(_matched()).do("solid", on=True)
    assert win.s["solid"] and not win.s["building"] and len(win.models) == 1
    assert [p["name"] for p in win.models[0]["parts"]][:2] == ["Backing", "Colour 1"]
    win.change(detect_count=2)  # not in the solids
    assert len(win.models) == 1
    win.change(thickness_mm=2.0)
    assert win.models[-1]["parts"][1]["z1"] == 5 and len(win.models) == 2
    # several quick changes: the last one counts
    win.send("change", name="thickness_mm", value=3.0).send("change", name="thickness_mm", value=4.0).wait()
    assert win.models[-1]["parts"][1]["z1"] == 7
    win.do("tool", name="pick")
    assert not win.s["solid"]
    count = len(win.models)
    assert win.do("solid", on=True).s["tool"] == "none" and len(win.models) == count  # it has it already
    win.do("try", name="cleanup_mm2", value=0.5)  # the slider moves: flat picture only
    assert len(win.models) == count
    win.do("commit")
    assert len(win.models) == count + 1
    win.do("remove_colour", index=0)
    assert not win.s["solid"]


def test_3d_preview_says_why_it_cannot_be_made(monkeypatch):
    def broken(*_a, **_k):
        raise ValueError("no room")

    monkeypatch.setattr(engine_module.export3mf, "build_model", broken)
    win = Client(_matched()).do("solid", on=True)
    assert win.models == [win.models[0]] and win.models[0]["problem"] == "no room"
    assert win.models[0]["parts"] == [] and not win.s["building"]


def test_detail_warns_when_a_fixed_size_stretches_the_picture():
    image = np.full((50, 100, 4), 255, np.uint8)
    win = Client(State(image=image, cropped=True))
    assert "stretch" not in win.s["size_warning"]
    win.change(width_auto=False, height_mm=30.0, width_mm=30.0)
    assert "stretch" in win.s["size_warning"]
    assert "stretch" not in win.change(width_mm=60.0).s["size_warning"]
    assert "print bed (270 \u00d7 270 mm)" in win.change(width_mm=280.0).s["size_warning"]


def test_the_tab_counts_for_the_size_of_the_bed():
    win = Client(_matched()).change(tab=False, width_auto=False, width_mm=265.0)
    assert "print bed" not in win.s["size_warning"]
    win.change(tab=True, tab_pos=(1.03, 0.5))  # beside the picture
    assert "print bed (270 \u00d7 270 mm)" in win.s["size_warning"]
    assert "print bed" not in win.change(width_mm=200.0).s["size_warning"]


def test_a_wrong_command_is_reported_and_the_server_goes_on():
    win = masked_client().do("change", name="own", value=1)
    assert win.warned[-1][0] == "Something went wrong"
    win.do("tool", name="hammer")
    assert len(win.warned) == 2 and win.s["tool"] == "none" and win.do("crop").s["cropped"]


# ---------- sliders ----------


def test_sliders_show_at_once_and_make_one_undo_step():
    win = masked_client()
    for value in (0.2, 0.7, 0.8):
        win.send("try", name="threshold", value=value)
    assert win.picture[40, 60, 3] == 0 and len(win.engine.history.states) == 1
    assert win.kinds[-1] == "done"
    win.do("commit").do("commit")
    assert len(win.engine.history.states) == 2 and win.state.threshold == 0.8
    assert win.do("undo").picture[40, 60, 3] == 255 and win.s["settings"]["threshold"] == 0.5

    win = masked_client(FLOOD_METHOD, None, 20)
    win.send("try", name="tolerance", value=35).do("commit")
    assert win.state.tolerance == 35 and len(win.engine.history.states) == 2


@pytest.mark.parametrize("method, name, value", [
    (DEFAULT_MODEL, "threshold", 0.4), (FLOOD_METHOD, "tolerance", 40),
])
def test_a_new_cutout_locks_the_later_steps(method, name, value):
    win = masked_client(method, *((None, 20) if method == FLOOD_METHOD else (0.5, None)))
    win.engine.push(replace(win.state, cropped=True, matched=True, palette=(RED,)))
    win.do("try", name=name, value=value).do("commit")
    assert not win.s["cropped"] and not win.s["matched"] and win.s["palette"] == [list(RED)]


def test_only_the_newest_of_waiting_slider_moves_counts(monkeypatch):
    calls, real = [], engine_module.flood_fill_mask
    monkeypatch.setattr(engine_module, "flood_fill_mask", lambda i, t: calls.append(t) or real(i, t))
    win = masked_client(FLOOD_METHOD, None, 20)
    for value in (25, 30, 40):
        win.server._inbox.put({"do": "try", "name": "tolerance", "value": value})
    win.server._inbox.put({"do": "brush_to", "x": 0, "y": 0})
    for _ in range(4):
        win.server.handle(win.server._inbox.get_nowait())
    assert calls == [40]


def test_a_slider_after_the_crop_works_on_the_whole_picture():
    win = masked_client(FLOOD_METHOD, None, 20)
    win.engine.push(replace(win.state, threshold=None))
    win.do("crop")
    assert win.picture.shape != (80, 120, 4) and not win.s["whole"]
    w, h = win.s["scene"]
    win.do("try", name="tolerance", value=30)
    assert win.picture.shape == (80, 120, 4) and win.s["whole"] and win.under is not None
    assert win.s["scene"] == pytest.approx([2 * w, 2 * h])  # the subject keeps its size
    win.do("try", name="tolerance", value=20).do("commit")  # back where it was: still cropped
    assert win.s["cropped"] and not win.s["whole"] and win.under is None


# ---------- undo ----------


def test_undo_brings_back_every_setting(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])
    win = Client(_matched())
    first = win.s["settings"]
    edits = dict(
        height_mm=50.0, width_auto=False, width_mm=33.0, detail=9, detect_count=7, cleanup_mm2=0.5,
        thickness_mm=2.0, raised_mm=1.0, top_edge="bevel", top_edge_mm=0.2, bottom_edge="bevel",
        bottom_edge_mm=0.1, backing_mm=2.0, backing_colour=list(BLUE), tab_width_mm=12.0, tab_hole_mm=5.0,
        tab_fillet_mm=1.0, tab_angle=90, tab_colour=list(GREEN), tab_pos=[0.3, 0.3], method=FLOOD_METHOD,
        backing=False, tab=False,
    )
    seen = [first]
    for name, value in edits.items():
        win.change(**{name: value})
        assert win.s["settings"][name] == value
        seen.append(win.s["settings"])
        now[0] += 0.1  # another setting is another step, however quick
    for want in reversed(seen[:-1]):
        assert win.do("undo").s["settings"] == want
    assert not win.s["undo"] and win.s["matched"]
    for want in seen[1:]:
        assert win.do("redo").s["settings"] == want
    assert not win.s["redo"] and win.said[-1] == "Redone: key ring tab"


def test_quick_changes_of_one_setting_are_one_undo_step(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])
    win = Client(_matched())
    for i in range(5):
        now[0] += 0.3
        win.change(tab_pos=[0.1 * i, 0.5])
    now[0] += 5
    win.change(tab_pos=[0.9, 0.9])
    assert win.do("undo").s["settings"]["tab_pos"] == [0.4, 0.5]
    assert win.do("undo").s["settings"]["tab_pos"] is None and not win.s["undo"]
    # the clean-up slider: one step when it comes to rest
    win.do("try", name="cleanup_mm2", value=0.7).do("try", name="cleanup_mm2", value=0.9).do("commit")
    assert win.s["undo"] and win.do("undo").s["settings"]["cleanup_mm2"] == 0.16


# ---------- eraser and pictures ----------


def test_eraser_erases_adds_back_and_survives_the_threshold():
    win = masked_client().do("tool", name="eraser")
    assert win.under[5, 5, 3] == 255  # the removed parts show underneath
    before = len(win.kinds)
    win.paint((0.5, 0.4), (0.5, 0.6))
    assert win.picture[40, 60, 3] == 0 and win.picture[40, 32, 3] == 255
    # only the changed part was sent, and it is all there
    assert "picture" not in win.kinds[before:] and win.kinds[before:].count("patch") == 2
    assert np.array_equal(win.picture, win.state.image)
    win.paint((0.05, 0.05), keep=True)
    assert win.picture[4, 6, 3] == 255 and np.array_equal(win.picture, win.state.image)
    win.do("try", name="threshold", value=0.3).do("commit")
    assert win.picture[40, 60, 3] == 0 and win.picture[4, 6, 3] == 255
    for _ in range(3):
        win.do("undo")
    assert win.picture[40, 60, 3] == 255


def test_random_strokes_never_leave_the_window_with_another_picture():
    rng = np.random.default_rng(1)
    noisy = rng.integers(0, 256, (90, 130, 4), np.uint8)
    win = Client(State(image=noisy)).do("tool", name="eraser")
    for i in range(12):
        points = rng.uniform(-0.2, 1.2, (4, 2)).tolist()
        win.paint(*points, keep=bool(i % 2), radius=float(rng.uniform(0.002, 0.3)))
        assert np.array_equal(win.picture, win.state.image)
        if i % 5 == 4:
            win.do("undo")
            assert np.array_equal(win.picture, win.state.image)


def test_eraser_works_without_a_mask_and_after_flood_fill():
    full = blocks_image([RED, GREEN])
    win = Client(State(image=full, prematch=full, cropped=True, matched=True, palette=(RED,)))
    win.do("tool", name="eraser").paint((0.3, 0.5))
    assert win.state.method == EDITED_METHOD and not win.s["cropped"] and win.picture[40, 36, 3] == 0
    win = masked_client(FLOOD_METHOD, None, 20).do("tool", name="eraser").paint((0.5, 0.5))
    assert win.state.method == EDITED_METHOD and not win.s["tolerance_works"]


def test_removed_parts_stay_dimmed_until_the_crop():
    win = masked_client()
    assert win.under is not None and win.picture[40, 5, 3] == 0  # marked for removal
    win.do("tool", name="eraser").paint((0.5, 0.5))
    win.do("crop")
    assert win.s["tool"] == "none" and win.under is None
    win.do("undo")
    assert win.under is not None
    win.do("redo").do("tool", name="eraser")
    assert (win.under[..., 3] == 255).all()


def test_editing_colours_after_a_match_shows_full_colour_again():
    full, flat = blocks_image([GREEN, BLUE]), blocks_image([RED, RED])
    win = Client(State(image=flat, prematch=full, cropped=True, matched=True, palette=(RED,)))
    assert np.array_equal(win.do("tool", name="pick").picture, full)
    win.do("tool", name="none")  # changed their mind: still matched
    assert np.array_equal(win.picture, flat) and win.s["matched"]
    win.do("tool", name="pick").do("pick", x=0.01, y=0.01)  # nothing there: try again
    assert win.s["tool"] == "pick" and "transparent" in win.said[-1]
    win.do("pick", x=0.3, y=0.5)
    assert win.s["tool"] == "none" and win.s["palette"] == [list(RED), list(GREEN)]
    assert not win.s["matched"] and np.array_equal(win.picture, full)
    win.do("undo")
    assert win.s["matched"] and np.array_equal(win.picture, flat)
    win.do("detect")
    assert np.array_equal(win.picture, full) and not win.s["matched"]


def test_matching_again_starts_from_the_original_colours():
    rng = np.random.default_rng(3)
    image = blocks_image([RED, GREEN, BLUE]).astype(np.int16)
    image[..., :3] += rng.integers(-20, 20, image[..., :3].shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    win = Client(State(image=image, cropped=True, palette=(RED, GREEN, BLUE))).do("match")
    assert np.array_equal(win.state.image, imaging.match_colors_image(image, [RED, GREEN, BLUE]))
    win.do("remove_colour", index=2).do("match")
    assert np.array_equal(win.state.image, imaging.match_colors_image(image, [RED, GREEN]))


def test_loose_parts_and_poor_cutouts_are_flagged():
    win = masked_client()
    source, first = win.state.source, win.state.mask
    mask = np.where(first > 0, 255, 0).astype(np.uint8)
    mask[2:12, 2:12] = 255
    win.engine.edit_mask(source, mask, 0.5)
    win.do("cancel")
    assert "2 separate parts" in win.s["cutout"] and win.s["loose"]
    win.do("largest")
    assert win.picture[5, 5, 3] == 0 and win.picture[40, 60, 3] == 255
    assert win.s["cutout"] == "" and not win.s["loose"]
    win.engine.edit_mask(source, np.where(np.arange(120) < 2, 255, 0).astype(np.uint8)[None].repeat(80, 0), 0.5)
    assert "Only 2%" in win.do("cancel").s["cutout"]
    unsure = np.full((80, 120), 100, np.uint8)
    unsure[20:60, 30:90] = 255
    win.engine.edit_mask(source, unsure, 0.5)
    assert "unsure" in win.do("cancel").s["cutout"]


def test_rotate_turns_everything_and_back():
    win = masked_client()
    first = win.state
    win.do("rotate", turns=1)
    assert win.picture.shape == (120, 80, 4) and np.array_equal(win.state.mask, np.rot90(first.mask))
    assert np.array_equal(win.do("rotate", turns=-1).picture, first.image)


def test_the_tab_fillet_changes_the_shape():
    win = Client(_matched()).change(tab=True)
    assert win.s["settings"]["tab_fillet_mm"] == 0.5
    before = win.s["tab"]["outline"]
    assert win.change(tab_fillet_mm=3.0).s["tab"]["outline"] != before
    assert win.change(tab_fillet_mm=-1).s["settings"]["tab_fillet_mm"] == 0


def test_the_tab_can_be_moved():
    win = Client(_matched()).change(tab=False).do("tool", name="tab")
    assert win.s["tool"] == "none"  # there is no tab yet
    win.change(tab=True).do("tool", name="tab")
    middle = lambda: np.array(win.s["tab"]["hole"][:-1]).mean(axis=0)
    w, h = win.s["settings"]["width_mm"], win.s["settings"]["height_mm"]
    assert middle()[0] == pytest.approx(w / 2, abs=0.2)
    for x, y in ((0.5, -0.3), (1.2, 0.5), (0.5, 0.5)):  # anywhere
        win.change(tab_pos=(x, y))
        assert win.s["tool"] == "tab" and middle() == pytest.approx((x * w, y * h), abs=0.05)
    win.change(tab_pos=(1.3, 0.5))
    assert "straight out" in win.said[-1]  # up from the keychain it is not
    assert win.change(tab_pos=(9, -9)).s["settings"]["tab_pos"] == [2.0, -1.0]
    assert win.change(tab=False).s["tool"] == "none"


# ---------- loading ----------


def test_transparent_picture_is_used_as_it_is(tmp_path):
    rgba = blocks_image([RED, GREEN, BLUE], 400, 300, 40)
    rgba[270:300] = (0, 0, 0, 70)  # a soft shadow
    path = tmp_path / "logo.webp"
    Image.fromarray(rgba).save(path, lossless=True)
    win = Client().do("load", path=str(path))
    assert win.s["settings"]["method"] == ALPHA_METHOD == win.s["methods"][0][1]
    assert win.s["next"] == "crop"  # cut out already
    assert (win.picture[270:, :, 3] == 0).all() and "transparent" in win.s["notes"][0]
    assert imaging.subject_box(win.state) == (40, 40, 320, 220) and win.s["file"] == "logo.3mf"
    assert win.do("crop").s["cropped"] and (win.picture[..., 3] == 255).all()
    # another method starts from the loaded picture and keeps its transparency
    win.change(method=FLOOD_METHOD).do("remove_background")
    assert win.state.method == FLOOD_METHOD and win.picture.shape == rgba.shape
    assert (win.picture[..., 3] == np.where(rgba[..., 3] == 255, 255, 0)).all()
    # the tolerance still works after cropping
    win.do("crop").do("try", name="tolerance", value=30).do("commit")
    assert win.state.tolerance == 30 and win.state.image.shape == win.state.mask.shape + (4,)
    win.change(method=ALPHA_METHOD).do("remove_background")
    assert win.state.method == ALPHA_METHOD and not win.s["cropped"]


def test_opaque_and_unusable_pictures(tmp_path):
    path = tmp_path / "x.png"
    Image.fromarray(imaging.flatten(blocks_image([RED, GREEN], 400, 300))).save(path)
    win = Client().do("load", path=str(path))
    assert ALPHA_METHOD not in [name for _, name in win.s["methods"]]
    assert win.s["settings"]["method"] == DEFAULT_MODEL
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"no picture")
    win.do("load", path=str(bad))
    assert len(win.warned) == 1 and "bad.jpg" in win.warned[0][1] and win.s["loaded"]


# ---------- saving and jobs ----------


def test_saving_loose_parts_asks_first(tmp_path):
    image = blocks_image([RED], margin=0)
    image[:, 70:90, 3] = 0
    win = Client(State(image=image, cropped=True, matched=True, palette=(RED,)))
    out = tmp_path / "k.3mf"
    win.do("save", path=str(out))
    [asked] = win.loose
    assert asked["count"] == 1 and asked["largest"] > 1 and asked["path"] == str(out)
    assert not out.exists() and not win.s["saved"]
    for answer in ("drop", "keep"):
        win.do("save", path=asked["path"], loose=answer)
        assert out.exists() and win.s["saved"] and len(win.loose) == 1
        assert ("LOOSE" in win.said[-1]) == (answer == "keep")
        out.unlink()


def test_crumbs_are_removed_without_asking(tmp_path):
    image = blocks_image([RED], 1200, 800, 100)
    image[20:28, 20:28] = (*RED, 255)  # 0.5 mm2: more than the clean-up takes
    win = Client(State(image=image, cropped=True, matched=True, palette=(RED,))).change(nozzle_mm=0.2)
    win.do("save", path=str(tmp_path / "k.3mf"))
    assert not win.loose and (tmp_path / "k.3mf").exists() and "verified" in win.said[-1]


def test_a_job_locks_the_window_and_can_be_cancelled(monkeypatch):
    started = threading.Event()

    def slow(image, palette, report):
        started.set()
        while True:
            time.sleep(0.005)
            report(1, 2)

    monkeypatch.setattr(engine_module, "match_colors_image", slow)
    win = Client(State(image=blocks_image([RED]), cropped=True, palette=(RED,))).send("match")
    assert started.wait(5) and win.s["busy"] and win.s["job"] == {"progress": True, "cancel": True}
    win.send("rotate", turns=1).send("undo").send("tool", name="eraser")
    assert not (win.s["step1"] or win.s["undo"]) and win.s["tool"] == "none"
    win.do("cancel")
    assert win.said[-1] == "Cancelled" and not win.s["busy"] and not win.s["matched"]


def test_a_failed_job_is_reported(monkeypatch):
    def broken(*_):
        raise OSError("no internet")

    monkeypatch.setattr(engine_module.models.REMOVER, "call", broken)
    win = masked_client().do("remove_background")
    assert "no internet" in win.warned[0][1] and win.s["step1"]


def test_closing_the_pipe_stops_a_job_and_waits_for_it(monkeypatch):
    ended = []

    def slow(image, palette, report):
        try:
            while True:
                time.sleep(0.005)
                report(1, 2)
        finally:
            ended.append(True)

    monkeypatch.setattr(engine_module, "match_colors_image", slow)
    monkeypatch.setattr(engine_module.models, "stop", lambda: None)
    server = Server(io.BytesIO())
    server.engine.start(State(image=blocks_image([RED]), cropped=True, palette=(RED,)))
    server.run([b'{"do": "match", "n": 1}\n'])
    assert ended == [True]


def test_colour_order():
    pixel = np.array([[[1, 2, 3, 4]]], np.uint8)
    assert to_bgra(pixel) == bytes([3, 2, 1, 4]) and to_bgra(pixel, True) == bytes([3, 2, 1, 255])


def test_the_real_program_answers_and_ends_with_its_window(tmp_path):
    path = tmp_path / "a.png"
    Image.fromarray(blocks_image([RED, GREEN], 64, 48)).save(path)
    process = subprocess.Popen(
        [sys.executable, "-m", "backend"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        env={**os.environ, "KEYCHAIN_GENERATOR_HOME": str(tmp_path)},
    )
    frames: queue.Queue = queue.Queue()

    def read():
        while size := process.stdout.read(4):
            header = json.loads(process.stdout.read(struct.unpack("<I", size)[0]))
            frames.put((header, process.stdout.read(header.get("bytes", 0))))

    threading.Thread(target=read, daemon=True).start()
    assert ".png" in frames.get(timeout=30)[0]["extensions"]
    assert frames.get(timeout=30)[0]["type"] == "state"
    process.stdin.write(json.dumps({"do": "load", "n": 7, "path": str(path)}).encode() + b"\n")
    process.stdin.flush()
    kinds = {}
    while "state" not in kinds:
        header, pixels = frames.get(timeout=30)
        kinds[header["type"]] = header, pixels
    assert kinds["state"][0]["n"] == 7 and kinds["picture"][0]["w"] == 64
    process.stdin.close()
    assert process.wait(30) == 0


def test_log_writes_a_detailed_log_and_the_models_start_ahead(tmp_path):
    for option, count in ((), 0), (("--log",), 1):
        subprocess.run(
            [sys.executable, "-m", "backend", *option], stdin=subprocess.DEVNULL, capture_output=True,
            env={**os.environ, "KEYCHAIN_GENERATOR_HOME": str(tmp_path)}, timeout=60, check=True,
        )
        logs = list(tmp_path.glob("logs/run_*.log"))
        assert len(logs) == count
    text = logs[0].read_text(encoding="utf-8")
    assert "Keychain Generator starting" in text and "Keychain Generator ended" in text
    for role in ("remove", "select"):  # without any command from the window
        assert f"{role} helper started" in text


# ---------- colours and edges ----------

def test_detect_colours_returns_real_colours():
    """Black outlines and small eyes stay black and white, not blends."""
    rgba = blocks_image([RED, GREEN], 400, 300, 0)
    rgba[:, 195:205] = (*BLACK, 255)
    rgba[100:120, 60:80] = (*WHITE, 255)
    got = imaging.detect_colors(rgba, 4)
    for want in (RED, GREEN, BLACK, WHITE):
        assert any(max(abs(a - b) for a, b in zip(c, want)) <= 2 for c in got), got


def test_crop_has_no_background_bleed():
    """The old background must not tint the edge of the cut-out."""
    src = np.full((200, 200, 4), 255, np.uint8)
    src[..., :3] = GREEN
    yy, xx = np.mgrid[:200, :200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 < 70**2
    src[disc, :3] = RED
    st = State(image=imaging.apply_threshold(src, disc.astype(np.uint8) * 255, 0.5), source=src, mask=disc.astype(np.uint8) * 255, threshold=0.5)
    out = imaging.crop_and_resize(st, (333, 333))[0].image
    seen = out[out[..., 3] > 0][:, :3].astype(int)
    assert np.abs(seen - RED).max() < 40
    assert set(np.unique(out[..., 3])) == {0, 255}
