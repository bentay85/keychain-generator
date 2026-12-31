"""The engine on its own: no window."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
from PIL import Image

from backend import export3mf, imaging
from backend.constants import ALPHA_METHOD, BIREFNET_FP16, FLOOD_METHOD
from backend.engine import Engine, LooseParts
from backend.imaging import State
from backend.settings import Settings

from conftest import (
    AT_DOOR, BLACK, BLUE, DISC, DOOR, GREEN, RED, ROOT, SAMPLE, TEMPLATE, WHITE, blocks_image, overlap,
)


def _run(engine, job):
    """What a frontend does with a job, on this thread."""
    assert job is not None and engine.busy
    seen = []
    result = job.work(seen.append)
    assert all(0 <= f <= 1 for f in seen)
    answer = engine.finish(result)
    assert not engine.busy
    return answer


def test_engine_needs_no_window():
    code = (
        "import sys, backend.engine, backend.clickselect, backend.modelhelper;"
        "assert not [m for m in sys.modules if m.startswith(('PySide6', 'shiboken6'))]"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_from_picture_to_3mf(tmp_path):
    picture = tmp_path / "logo.png"
    Image.fromarray(imaging.flatten(blocks_image([RED, GREEN, BLUE], 300, 200, 30))).save(picture)
    said = []
    engine = Engine(said.append)
    assert engine.load(str(picture))
    assert (engine.step1_open, engine.step2_open, engine.step3_open) == (True, False, False)
    engine.change("method", FLOOD_METHOD)
    _run(engine, engine.remove_background())
    assert engine.state.method == FLOOD_METHOD and engine.underlay(False) is not None
    assert engine.crop() and engine.step2_open and engine.underlay(False) is None
    assert engine.settings.width_mm == pytest.approx(70 * 240 / 140, abs=0.1)
    engine.change("detect_count", 3)
    _run(engine, engine.detect_colours())
    assert len(engine.palette) == 3
    _run(engine, engine.match_colours())
    assert engine.step3_open and engine.settings.backing_colour in engine.palette
    engine.change("tab", True)
    assert engine.tab_shape() is not None
    shown = engine.picture()
    assert shown is engine.printed()[2] and shown is not engine.state.image
    assert engine.suggested_path().name == "logo.3mf"
    assert _run(engine, engine.save(str(tmp_path / "out"))) is None
    assert engine.saved and (tmp_path / "out.3mf").is_file() and "verified" in said[-1]
    assert engine.picture() is shown  # saving changes nothing on screen
    engine.change("thickness_mm", 2.0)
    assert not engine.saved and engine.picture() is shown
    engine.change("cleanup_mm2", 0.5)
    assert engine.picture() is not shown  # it was worked out for the old limit


def test_only_one_job_at_a_time_and_it_can_fail_or_be_cancelled():
    said, warned = [], []
    engine = Engine(said.append, lambda *a: warned.append(a))
    engine.start(State(image=blocks_image([RED, GREEN]), cropped=True, palette=(RED, GREEN)))
    assert engine.match_colours() is not None
    assert engine.match_colours() is None and engine.remove_background() is None
    engine.undo()
    engine.rotate(1)
    assert not engine.crop() and len(engine.history.states) == 1
    engine.cancelled()
    assert said[-1] == "Cancelled" and not engine.state.matched
    engine.detect_colours()
    engine.fail(ValueError("nothing"))
    assert "Colour detection failed" in said[-1] and not engine.busy
    engine.remove_background()
    engine.fail(OSError("no internet"))
    assert len(warned) == 1 and "no internet" in warned[0][1]
    assert engine.step2_open and len(engine.history.states) == 1


def test_loose_parts_are_left_to_the_user(tmp_path):
    image = blocks_image([RED], margin=0)
    image[:, 70:90, 3] = 0
    engine = Engine()
    engine.start(State(image=image, cropped=True, matched=True, palette=(RED,)))
    out = tmp_path / "k.3mf"
    answer = _run(engine, engine.save(str(out)))
    assert isinstance(answer, LooseParts) and len(answer.areas_mm2) == 1
    assert not out.exists() and not engine.saved
    assert _run(engine, engine.save(str(out), "drop")) is None
    assert out.exists() and engine.saved


def test_the_model_removes_the_background(real_models):
    engine = Engine()
    assert engine.load(str(ROOT / "media/sample_input.png")) and engine.settings.method == BIREFNET_FP16
    _run(engine, engine.remove_background())
    assert engine.state.method == BIREFNET_FP16 and overlap(engine.state.image[..., 3] > 0, DISC) > 0.95


def test_brush_uses_fractions_of_the_picture():
    engine = Engine()
    image = np.full((80, 120, 4), 255, np.uint8)
    engine.start(State(image=image))
    shown = engine.brush_down(0.5, 0.5, 5 / 120, keep=False)
    assert shown[40, 60, 3] == 0 and len(engine.history.states) == 1
    assert engine.painting
    engine.brush_to(0.75, 0.5)
    engine.brush_up()
    assert not engine.painting and len(engine.history.states) == 2
    assert engine.state.image[40, 80, 3] == 0 and engine.state.image[20, 80, 3] == 255
    assert (image[..., 3] == 255).all()  # the loaded picture is untouched


def test_selection_uses_fractions_of_the_picture(real_models):
    engine = Engine()
    engine.start(State(image=SAMPLE))
    assert not engine.can_select
    _run(engine, engine.read_for_selection())
    assert engine.can_select
    engine.select(False, point=AT_DOOR)
    assert overlap(engine.state.image[..., 3] == 0, DOOR) > 0.9
    engine.rotate(1)
    assert not engine.can_select  # another picture: it has to be read again


def test_settings_stay_within_limits_and_follow_each_other():
    s = Settings()
    assert (s.width_mm, s.tab_width_mm, s.tab_hole_mm, s.tab_pos, s.tab_angle) == (70.0, 9.8, 5.9, None, 0.0)
    s.edit("height_mm", 5000)
    assert s.height_mm == 1000.0
    s.edit("height_mm", 40.0)
    s.follow((200, 100))
    assert s.width_mm == 80.0 and s.tab_width_mm == 9.8
    s.edit("tab_hole_mm", 99.0)  # leaves a wall
    assert s.tab_hole_mm < s.tab_width_mm
    s.edit("height_auto", True)
    assert not s.width_auto
    s.edit("width_mm", 60.0)
    s.follow((200, 100))
    assert s.height_mm == 30.0
    s.edit("toolheads", 6)
    s.follow()
    assert s.detect_count == 6
    s.edit("detect_count", 3)
    s.edit("toolheads", 2)
    s.follow()
    assert s.detect_count == 3


def test_clean_up_removes_spots_below_the_limit_and_the_file_agrees(tmp_path):
    image = blocks_image([RED, GREEN], 1000, 1000, 20)
    image[100:110, 100:110] = (*GREEN, 255)  # 0.7 x 0.7 mm = 0.49 mm2
    image[200:204, 100:104] = (*GREEN, 255)  # 0.08 mm2
    engine = Engine()
    engine.start(State(image=image, cropped=True, matched=True, palette=(RED, GREEN)))
    engine.change("tab", False)
    assert engine.settings.cleanup_mm2 == pytest.approx(0.16)
    big, small = (lambda: tuple(engine.picture()[102, 102, :3])), (lambda: tuple(engine.picture()[201, 101, :3]))
    assert (big(), small()) == (GREEN, RED)
    engine.change("cleanup_mm2", 1.0)
    assert (big(), small()) == (RED, RED)
    model = engine.model_work()(lambda f: None)
    assert engine.model_key() is not None and len(model.parts) == 3
    engine.change("nozzle_mm", 0.2)  # the user's own limit stays
    assert engine.settings.cleanup_mm2 == 1.0
    fresh = Engine()
    fresh.start(engine.state)
    fresh.saved = True
    fresh.change("nozzle_mm", 0.2)
    assert fresh.settings.cleanup_mm2 == pytest.approx(0.04) and not fresh.saved
    assert tuple(fresh.picture()[201, 101, :3]) == GREEN


def _with_holes():
    """A subject with a small hole the model was unsure of, a small one it
    was sure of and a large one."""
    source = np.full((300, 300, 4), 255, np.uint8)
    source[..., :3] = GREEN
    mask = np.zeros((300, 300), np.uint8)
    mask[20:280, 20:280] = 255
    mask[50:55, 50:55] = 60
    mask[50:55, 100:105] = 0
    mask[150:180, 150:180] = 60
    return source, mask


def _open(engine):
    alpha = engine.state.image[..., 3]
    h, w = alpha.shape
    at = (lambda x, y: (x, y)) if h == 300 else (lambda x, y: ((x - 20) / 260 * w, (y - 20) / 260 * h))
    return [not alpha[int(at(x, y)[1]), int(at(x, y)[0])] for x, y in ((52, 52), (102, 52), (165, 165))]


def test_small_unsure_holes_are_filled_and_the_switch_opens_them():
    source, mask = _with_holes()
    said = []
    engine = Engine(said.append)
    engine.start(State(image=source))
    engine._removed(source, "model", mask, None)
    assert _open(engine) == [False, True, True] and engine.settings.fill_holes
    engine.change("fill_holes", False)
    assert _open(engine) == [True, True, True] and "opened" in said[-1]
    engine.undo()
    assert _open(engine) == [False, True, True] and engine.settings.fill_holes
    engine.change("threshold", 0.6)
    assert engine.commit_threshold() and _open(engine) == [False, True, True]
    # it still works after the crop, and what was erased by hand stays open
    assert engine.crop() and _open(engine) == [False, True, True]
    engine.change("fill_holes", False)
    assert _open(engine) == [True, True, True] and not engine.state.cropped
    engine.undo()
    engine.undo()
    engine.brush_down(200.5 / 300, 60.5 / 300, 3 / 300, keep=False)
    engine.brush_up()
    engine.change("threshold", 0.7)
    engine.commit_threshold()
    assert engine.state.image[60, 200, 3] == 0 and _open(engine) == [False, True, True]
    engine.rotate(1)
    assert engine.state.unfilled.shape == engine.state.mask.shape


def test_holes_without_a_colour_stay_open():
    source, mask = _with_holes()
    source[50:55, 50:55] = 0
    engine = Engine()
    engine.start(State(image=source, original=source))
    engine._removed(source, "model", mask, None)
    assert _open(engine)[0]
    engine.settings.method = ALPHA_METHOD
    assert not engine.fill_works


# ---------- the printer comes from the template ----------


def _template(path, change=None, parts=None):
    """The default template with other settings."""
    with zipfile.ZipFile(TEMPLATE) as old, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            data = old.read(name)
            if change and name == "Metadata/project_settings.config":
                data = json.dumps({**json.loads(data), **change}).encode()
            if parts and name == "Metadata/model_settings.config":
                data = parts(data)
            new.writestr(name, data)
    return str(path)


def test_the_template_says_which_printer_it_is(tmp_path):
    warned = []
    engine = Engine(warn=lambda *a: warned.append(a))
    s = engine.settings
    assert (s.printer, s.toolheads, s.nozzle_mm, s.bed_mm) == ("Snapmaker U1", 4, 0.4, (270.0, 270.0))
    other = _template(tmp_path / "two.3mf", {
        "nozzle_diameter": ["0.6", "0.6"], "printable_area": ["0x0", "200x0", "200x180", "0x180"],
    })
    engine.change("template", other)
    s = engine.settings
    assert (s.toolheads, s.nozzle_mm, s.bed_mm) == (2, 0.6, (200.0, 180.0))
    assert s.detect_count == 2 and s.cleanup_mm2 == pytest.approx(0.36)
    bad = tmp_path / "bad.3mf"
    bad.write_bytes(b"no zip")
    engine.change("template", str(bad))
    assert engine.settings.template == other and "Snapmaker Orca" in warned[0][1]
    engine.undo()
    assert engine.settings.toolheads == 4 and engine.settings.template != other


def test_the_next_picture_keeps_the_printer_and_the_look(tmp_path):
    for name in "ab":
        Image.fromarray(imaging.flatten(blocks_image([RED, GREEN], 300, 200, 30))).save(tmp_path / f"{name}.png")
    engine = Engine()
    assert engine.load(str(tmp_path / "a.png"))
    other = _template(tmp_path / "two.3mf", {"nozzle_diameter": ["0.6", "0.6"]})
    for name, value in dict(template=other, height_mm=50.0, backing_mm=2.0, detect_count=7, tab_pos=(0.1, 0.1)).items():
        engine.change(name, value)
    assert engine.load(str(tmp_path / "b.png"))
    s = engine.settings
    assert (s.template, s.toolheads, s.height_mm, s.backing_mm) == (other, 2, 50.0, 2.0)
    assert s.detect_count == 2 and s.tab_pos is None  # these belong to a picture
    assert engine.suggested_path().name == "b.3mf"
    engine.undo()  # the picture before it is not lost
    assert engine.suggested_path().name == "a.3mf" and engine.settings.tab_pos == (0.1, 0.1)


def test_a_template_with_more_plates_works(tmp_path):
    def more(data):
        root = ET.fromstring(data)
        root.insert(list(root).index(root.find("plate")) + 1, ET.fromstring(
            '<plate><metadata key="plater_id" value="2"/><model_instance/></plate>'))
        return ET.tostring(root)

    engine = _matched_engine(blocks_image([RED, GREEN]), (RED, GREEN))
    engine.change("template", _template(tmp_path / "plates.3mf", parts=more))
    assert _run(engine, engine.save(str(tmp_path / "out.3mf"))) is None and engine.saved
    with zipfile.ZipFile(tmp_path / "out.3mf") as z:
        assert len(ET.fromstring(z.read("Metadata/model_settings.config")).findall("plate")) == 1


# ---------- what holds together, and what is printed ----------


def _matched_engine(image, palette):
    said = []
    engine = Engine(said.append)
    engine.start(State(image=image, cropped=True, palette=palette))
    _run(engine, engine.match_colours())
    engine.said = said
    return engine


@pytest.mark.parametrize("crumb", [False, True])
def test_a_part_that_the_tab_holds_is_kept(tmp_path, crumb):
    """Like the dot of an exclamation mark, with or without a crumb beside it."""
    image = np.zeros((700, 300, 4), np.uint8)
    image[250:, 50:250] = (*BLUE, 255)
    image[50:200, 50:250] = (*RED, 255)
    if crumb:
        image[400:406, 280:286] = (*BLUE, 255)
    engine = _matched_engine(image, (BLUE, RED))
    assert "not connected" not in engine.said[-1]
    assert _run(engine, engine.save(str(tmp_path / "x.3mf"))) is None
    model = engine.model_work()(lambda f: None)
    volumes = {p.name: p.mesh.volume for p in model.parts}
    assert volumes["Colour 2"] == pytest.approx(300, rel=0.1) and not model.loose_parts_mm2
    assert next(p.mesh for p in model.parts if p.name == "Colour 1").body_count == 1  # no crumb
    engine.change("tab", False)
    assert isinstance(_run(engine, engine.save(str(tmp_path / "y.3mf"))), LooseParts)


def test_the_colour_of_the_backing_has_a_toolhead():
    engine = _matched_engine(blocks_image([BLUE], margin=0), (BLUE, RED))
    assert engine.places() == [(0, 0), None]
    engine.change("backing_colour", RED)
    assert engine.places() == [(0, 0), (0, 1)]


def test_the_thumbnail_shows_a_hole_in_the_picture():
    engine = _matched_engine(blocks_image([BLUE], margin=0), (BLUE,))
    engine.change("tab_pos", (0.5, 0.5))
    top = engine.model_work()(lambda f: None).thumbnail
    assert top[top.shape[0] // 2, top.shape[1] // 2, 3] == 0 and top[10, 10, 3] == 255


def test_details_thinner_than_the_nozzle_are_found():
    image = np.zeros((1400, 1400, 4), np.uint8)  # 0.05 mm per pixel
    image[:] = (*WHITE, 255)
    image[300:304, 100:1300] = (*BLACK, 255)  # 0.2 mm
    image[600:610, 100:1300] = (*BLACK, 255)  # 0.5 mm
    image[900:1100, 600:800] = (*BLACK, 255)  # its corners do not count
    engine = _matched_engine(image, (WHITE, BLACK))
    cells, count = engine.thin()
    assert count == 1 and cells[150:152, 100:600].all() and not cells[160:].any()
    assert "1 detail is thinner than the 0.4 mm nozzle" in engine.thin_warning()
    engine.change("height_mm", 160.0)
    assert engine.thin()[1] == 0 and engine.thin_warning() == ""
    engine.undo()
    assert engine.thin()[1] == 1


# ---------- always from the picture as it was loaded ----------


def test_the_tolerance_after_a_crop_does_not_reach_the_subject():
    image = np.full((400, 600, 4), 255, np.uint8)
    image[100:300, 100:500, :3] = BLUE  # its corners are the corners of the crop
    engine = Engine()
    engine.start(State(image=image))
    engine.change("method", FLOOD_METHOD)
    _run(engine, engine.remove_background())
    before = engine.state.image[..., 3]
    assert engine.crop() and (engine.state.image[..., 3] > 0).all()
    engine.change("tolerance", 16)
    assert engine.commit_tolerance() and np.array_equal(engine.state.image[..., 3], before)


def test_every_crop_starts_from_the_original():
    rng = np.random.default_rng(2)
    image = np.full((300, 300, 4), 255, np.uint8)
    image[..., :3] = rng.integers(0, 256, (300, 300, 3))
    once, twice = Engine(), Engine()
    for engine, heights in ((once, (70,)), (twice, (5, 70))):
        engine.start(State(image=image))
        for height in heights:
            engine.change("height_mm", height)
            assert engine.crop()
    assert np.array_equal(once.state.image, twice.state.image)
    # an edit of the cut-out after the crop shows and keeps the whole picture
    assert twice.picture(editing=True) is twice.cut.image and twice.cut.image.shape == image.shape
    twice.brush_down(0.0, 0.0, 0.1, keep=False)
    twice.brush_up()
    assert twice.state.image.shape == image.shape and not twice.state.cropped


def test_the_crop_uses_the_full_size_of_a_large_picture(tmp_path):
    """A small subject in a large photo keeps its fine lines."""
    big = np.full((3000, 4000, 3), 255, np.uint8)
    big[1000:1600, 1000:1600] = RED
    big[1000:1600, 1000:1600:4] = BLUE  # lines of one pixel
    Image.fromarray(big).save(tmp_path / "big.png")
    engine = Engine()
    assert engine.load(str(tmp_path / "big.png"))
    assert engine.state.image.shape[0] < 3000 and engine.state.sharp.shape == (3000, 4000, 3)
    engine.rotate(1)
    engine.change("method", FLOOD_METHOD)
    _run(engine, engine.remove_background())
    engine.change("height_mm", 40.0)
    assert engine.crop()
    contrast = engine.state.image[300:-300, 300:-300, 0].astype(int)
    assert np.ptp(contrast) > 170
