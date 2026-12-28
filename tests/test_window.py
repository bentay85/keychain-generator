"""The real C# window, outside the screen (Drive.cs), with the real engine."""

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.constants import SELECT_FILES, SELECT_MODEL
from backend.paths import TEMPLATE_DIR

from conftest import BLACK, BLUE, GREEN, RED, WHITE, blocks_image

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "bin/models" / SELECT_MODEL


@pytest.fixture(scope="session")
def program(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build", ROOT / "frontend/build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    exe = tmp_path_factory.mktemp("window") / "KeychainGenerator.exe"
    build.WORK = exe.parent / "work"
    build.compile_exe("0.0.0", b"", "", exe, (
        "/main:KeychainGenerator.Drive", str(ROOT / "tests/Drive.cs"),
    ))
    return exe


@pytest.fixture
def drive(program, tmp_path):
    (tmp_path / "template").mkdir()
    for path in TEMPLATE_DIR.glob("Snapmaker U1.3mf"):
        (tmp_path / "template" / path.name).write_bytes(path.read_bytes())
        for heads in (1, 2):  # after it in the list: "X1.3mf", "X2.3mf"
            with zipfile.ZipFile(path) as old, zipfile.ZipFile(tmp_path / f"template/X{heads}.3mf", "w") as new:
                for name in old.namelist():
                    data = old.read(name)
                    if name == "Metadata/project_settings.config":
                        data = json.dumps({**json.loads(data), "nozzle_diameter": ["0.4"] * heads}).encode()
                    new.writestr(name, data)

    def run(*steps, home=tmp_path):
        script, results = tmp_path / "script.json", tmp_path / "results.json"
        script.write_text(json.dumps(steps), encoding="utf-8")
        subprocess.run(
            [str(program), sys.executable, str(ROOT), str(home), str(script), str(results)],
            timeout=90, check=False,
        )
        found = json.loads(results.read_text(encoding="utf-8"))
        assert found["error"] is None, found["error"]
        return {r["name"]: r for r in found["results"]}

    return run


@pytest.fixture
def picture(tmp_path):
    """Three colour bands on white."""
    path = tmp_path / "logo.png"
    image = blocks_image([RED, GREEN, BLUE], 600, 400, 60)
    image[image[..., 3] == 0] = (*WHITE, 255)
    Image.fromarray(image).save(path)
    return str(path)


def _shot(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def test_from_picture_to_3mf(drive, picture, tmp_path):
    out = tmp_path / "out.3mf"
    r = drive(
        ["dump", "start"], ["load", picture], ["dump", "loaded"], ["shot", str(tmp_path / "a.png")],
        ["combo", "method", 1], ["press", "RemoveBackground"], ["dump", "removed"],
        ["shot", str(tmp_path / "b.png")], ["press", "Crop"], ["dump", "cropped"],
        ["number", "detect_count", 3], ["press", "Detect"], ["dump", "detected"], ["press", "Match"], ["dump", "matched"],
        ["combo", "tab_angle", 0], ["dump", "preview"],
        ["shot", str(tmp_path / "c.png")], ["save", str(out)], ["dump", "saved"],
        ["number", "thickness_mm", 2], ["dump", "edited"], ["press", "Undo"], ["dump", "undone"],
    )
    assert [r[n]["blue"] for n in ("start", "loaded", "removed", "cropped", "detected", "matched", "saved", "edited")] == [
        ["Load"], ["RemoveBackground"], ["Crop"], ["Detect"], ["Match"], ["Save"], [], ["Save"]]
    steps = {"Crop", "Detect", "Match", "Save", "Wand", "Pick"}
    assert not steps & set(r["start"]["enabled"]) and {"Load", "template"} <= set(r["start"]["enabled"])
    assert steps & set(r["loaded"]["enabled"]) == {"Crop", "Wand"}
    assert "threshold" in r["loaded"]["visible"] and "tolerance" not in r["loaded"]["visible"]
    assert "tolerance" in r["removed"]["enabled"] and "threshold" not in r["removed"]["visible"]
    assert "Match" not in r["cropped"]["enabled"] and {"Detect", "Pick"} <= set(r["cropped"]["enabled"])
    assert "Hint2" not in r["cropped"]["visible"] and "Hint3" in r["cropped"]["visible"]
    assert r["matched"]["rows"] == 3 and "Save" in r["matched"]["enabled"]
    assert "Hint3" not in r["matched"]["visible"] and "MoveTab" in r["matched"]["visible"]  # the tab is on
    assert "MoveTab" in r["preview"]["enabled"]
    assert [r[n]["state"]["tab"] is None for n in ("loaded", "cropped", "matched")] == [True, True, False]
    assert r["preview"]["state"]["settings"]["tab_angle"] == 0
    assert r["matched"]["values"]["cleanup_mm2"] == 16 and "cleanup_mm2" in r["matched"]["enabled"]
    assert "fill_holes" in r["removed"]["checked"] and "fill_holes" in r["matched"]["enabled"]  # the cut-out is kept
    assert r["matched"]["values"]["tab_angle"] == [5, 0]  # up, without asking
    assert r["preview"]["values"]["backing_colour"][0] == 3
    assert out.is_file() and "verified" in r["saved"]["status"] and r["saved"]["state"]["saved"]
    assert not r["edited"]["state"]["saved"]
    assert r["undone"]["state"]["matched"] and r["undone"]["values"]["thickness_mm"] == 1  # one step back

    # what is on the screen: the picture, then its background dimmed, then the tab
    a, b, c = (_shot(tmp_path / f"{n}.png") for n in "abc")
    x, y, w, h = r["loaded"]["area"]
    left, top = r["loaded"]["origin"]  # the picture area in the window
    centre, corner = (int(top + y + h / 2), int(left + x + w / 2)), (int(top + y + 10), int(left + x + 10))
    assert abs(a[centre] - GREEN).max() < 4 and abs(a[corner] - WHITE).max() < 4
    assert abs(b[centre] - GREEN).max() < 4 and 140 < b[corner].mean() < 190  # white, dimmed on the grey
    x, y, w, h = r["preview"]["area"]
    left, top = r["preview"]["origin"]
    scale = w / r["preview"]["state"]["settings"]["width_mm"]
    ring = np.array(r["preview"]["state"]["tab"]["hole"], float) * scale
    hole = ring.mean(axis=0)
    at = lambda px, py: c[int(top + y + py), int(left + x + px)]
    assert abs(at(*hole) - 128).max() < 4  # you can see through the hole
    tab = r["preview"]["state"]["settings"]["tab_colour"]
    assert abs(at(hole[0], ring[:, 1].min() - 5) - tab).max() < 4


def test_eraser_ctrl_size_zoom_and_panning(drive, picture):
    r = drive(
        ["load", picture], ["combo", "method", 1], ["press", "RemoveBackground"], ["dump", "removed"],
        ["press", "Eraser"], ["dump", "armed"],
        ["down", 0.5, 0.5], ["move", 0.5, 0.6], ["up", 0.5, 0.6], ["dump", "erased"],
        ["keep", True], ["down", 0.5, 0.5], ["keep", False], ["move", 0.5, 0.6], ["up", 0.5, 0.6], ["dump", "back"],
        ["keep", True], ["wheel", 0.5, 0.5, 120], ["dump", "bigger"], ["keep", False],
        ["wheel", 0.5, 0.5, 120], ["dump", "zoomed"],
        ["down", 0.5, 0.5, "right"], ["move", 0.6, 0.5], ["up", 0.6, 0.5], ["dump", "panned"],
        ["press", "Eraser"], ["press", "Eraser"], ["press", "Eraser"], ["dump", "off"], ["press", "Eraser"], ["press", "Crop"], ["dump", "cropped"],
    )
    assert r["armed"]["checked"] == ["fill_holes", "width_auto", "backing", "tab", "Eraser", "Flat", "Head1"] and r["armed"]["status"] == r["removed"]["status"]  # no help there
    assert r["erased"]["picture"] != r["removed"]["picture"]
    assert r["back"]["picture"] == r["removed"]["picture"]  # Ctrl counts from the start of the stroke
    assert r["bigger"]["values"]["BrushSize"] == 32 and r["bigger"]["area"] == r["back"]["area"]
    ratio = r["zoomed"]["area"][2] / r["bigger"]["area"][2]
    assert ratio == pytest.approx(1.15) and r["zoomed"]["values"]["BrushSize"] == 32
    assert r["panned"]["area"][0] - r["zoomed"]["area"][0] == pytest.approx(0.1 * r["zoomed"]["area"][2])
    assert r["panned"]["picture"] == r["zoomed"]["picture"]
    assert "Eraser" not in r["off"]["checked"] and "Eraser" not in r["cropped"]["checked"]
    assert r["cropped"]["under"] is None


@pytest.mark.parametrize("scale", [1, 1.5, 2])
def test_eraser_circle_is_whole_at_every_size(drive, tmp_path, scale):
    sizes = (4, 28, 76, 100, 120)
    drive(*(["pointer", str(tmp_path / f"{s}.png"), s, scale] for s in sizes))
    for size in sizes:
        alpha = np.asarray(Image.open(tmp_path / f"{size}.png").convert("RGBA"))[..., 3]
        middle = round((size / 2 + 2) * scale)
        assert max(alpha[middle, 0], alpha[middle, -1], alpha[-1, middle]) < 200, size  # not cut
        for along in (alpha[middle], alpha[:, middle]):  # to the far side of the circle
            assert along[round((size + 2) * scale)] > 200, size


def test_boxes_sliders_palette_and_tab(drive, picture):
    r = drive(
        ["load", picture], ["type", "height_mm", "40,5"], ["dump", "typed"], ["type", "height_mm", "abc"],
        ["dump", "nonsense"], ["type", "height_mm", "99999"], ["dump", "limited"], ["number", "height_mm", 50],
        ["tick", "height_auto", True], ["dump", "auto"], ["tick", "height_auto", False],
        ["combo", "method", 1], ["press", "RemoveBackground"], ["slider", "tolerance", 30, "go on"],
        ["slider", "tolerance", 40], ["dump", "slid"], ["press", "Undo"], ["dump", "undone"],
        ["press", "Crop"], ["press", "Pick"], ["down", 0.1, 0.5], ["up", 0.1, 0.5], ["dump", "one"],
        ["press", "Pick"], ["down", 0.9, 0.5], ["up", 0.9, 0.5], ["palette", 1, 0], ["dump", "two"],
        ["palette", 0, 2], ["dump", "removed"], ["press", "Undo"], ["combo", "template", 1], ["dump", "extra"],
        ["press", "Match"], ["tick", "tab", True], ["press", "MoveTab"], ["down", 0.9, 0.5], ["move", 1.1, 0.4],
        ["up", 1.1, 0.4], ["dump", "tab"], ["tick", "tab", False], ["dump", "no tab"],
    )
    assert r["typed"]["values"]["height_mm"] == 40.5 == r["nonsense"]["values"]["height_mm"]
    assert r["typed"]["state"]["settings"]["width_mm"] == 60.8 and r["limited"]["values"]["height_mm"] == 1000
    assert "height_mm" not in r["auto"]["enabled"] and "width_mm" in r["auto"]["enabled"]
    assert "width_auto" not in r["auto"]["checked"]
    assert r["slid"]["values"]["tolerance"] == 40 and r["undone"]["values"]["tolerance"] == 15  # one step
    assert r["one"]["rows"] == 1 and "Pick" not in r["one"]["checked"]
    assert r["two"]["state"]["palette"] == [list(BLUE), list(RED)]
    assert r["removed"]["state"]["palette"] == [list(RED)]
    assert r["extra"]["palette_title"].endswith("1 is raised and printed after a pause") and r["extra"]["rows"] == 2
    assert r["tab"]["state"]["settings"]["tab_pos"] == pytest.approx([1.1, 0.4], abs=0.02) and "MoveTab" in r["tab"]["checked"]
    assert "MoveTab" not in r["no tab"]["checked"] and "MoveTab" not in r["no tab"]["visible"]


def test_3d_preview_layers_edges_and_pauses(drive, picture, tmp_path):
    shot = lambda name: str(tmp_path / f"{name}.png")
    r = drive(
        ["load", picture], ["combo", "method", 1], ["press", "RemoveBackground"], ["press", "Crop"],
        ["number", "detect_count", 3], ["press", "Detect"], ["press", "Match"], ["dump", "flat"],
        ["press", "Advanced"], ["combo", "template", 2], ["press", "Solid"], ["dump", "solid"], ["turn", 20, 400], ["shot", shot("whole")],
        ["slider", "Layer", 21], ["dump", "pause"], ["slider", "Layer", 5], ["shot", shot("cut")], ["dump", "cut"],
        ["combo", "top_edge", 1], ["number", "bottom_edge_mm", 0], ["dump", "edges"],
        ["zoom", 2], ["turn", 30, 0, "move"], ["dump", "posed"], ["press", "Eraser"], ["dump", "tool"],
    )
    assert "Solid" in r["flat"]["enabled"] and "Model" not in r["flat"]["visible"]
    assert "RaisedRow" not in r["flat"]["visible"] and r["flat"]["pauses"] == ""
    assert {"Model", "Layer", "RaisedRow", "PauseNote"} <= set(r["solid"]["visible"]) and "Solid" in r["solid"]["checked"]
    assert r["solid"]["pauses"].endswith("Pause 1: put colour 3 in toolhead 1")
    assert r["solid"]["layer_text"] == "Layer 23 of 23 (4.65 mm). The printer pauses before layer 21"
    # the mark is where the slider goes from layer 20 to 21
    assert r["solid"]["marks"] == [pytest.approx((20.5 - 1) / (23 - 1))]
    assert r["pause"]["layer_text"] == "Layer 21: the printer pauses first. Put colour 3 in toolhead 1"
    assert r["cut"]["layer_text"] == "Layer 5 of 23 (1.05 mm)"
    # from straight above: three bands, and cut open only the colour of the backing
    whole, cut = _shot(shot("whole")), _shot(shot("cut"))
    for image, colours in ((whole, 3), (cut, 1)):
        row = image[350:500, 400:1650].reshape(-1, 3)
        row = row[np.ptp(row, axis=1) > 40]  # not the grey behind it
        assert len(row) > 1000 and len(set(row.argmax(axis=1).tolist())) == colours
    settings = r["edges"]["state"]["settings"]
    assert (settings["top_edge"], settings["bottom_edge_mm"]) == ("bevel", 0)
    assert r["edges"]["layer_text"] == r["cut"]["layer_text"]  # the slider stays where it is
    assert r["posed"]["pose"][2] == pytest.approx(1.15**2) and r["posed"]["pose"][:2] == r["edges"]["pose"][:2]
    assert "Model" not in r["tool"]["visible"] and "Eraser" in r["tool"]["checked"]


def test_questions_and_warnings(drive, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"no picture")
    image = blocks_image([RED, RED], 600, 400, 40)
    image[:, 280:320, 3] = 0  # two halves
    image[:, 440:460, :3] = BLACK
    Image.fromarray(image).save(tmp_path / "two.png")
    out = str(tmp_path / "two.3mf")
    r = drive(
        ["load", str(bad)], ["dump", "bad"], ["answer", 0], ["dump", "closed"],
        ["load", str(tmp_path / "two.png")], ["dump", "loaded"], ["press", "Crop"],
        ["number", "detect_count", 2], ["press", "Detect"], ["press", "Match"],
        ["save", out], ["pause", 200], ["dump", "asked"], ["answer", 2], ["dump", "cancelled"],
        ["save", out], ["pause", 200], ["answer", 0], ["dump", "dropped"],
    )
    assert "bad.jpg" in r["bad"]["box"] and r["closed"]["box"] is None
    assert "Largest" in r["loaded"]["visible"] and "2 separate parts" in r["loaded"]["state"]["cutout"]
    assert r["asked"]["box"].startswith("Loose parts: 1 part is not connected") and not r["asked"]["state"]["saved"]
    assert r["cancelled"]["box"] is None and "Not saved" in r["cancelled"]["status"]
    assert r["dropped"]["state"]["saved"] and Path(out).is_file()


def test_steps_close_when_done_and_open_again(drive, picture):
    r = drive(
        ["dump", "start"], ["load", picture], ["combo", "method", 1], ["press", "RemoveBackground"], ["press", "Crop"],
        ["dump", "cropped"], ["press", "Head1"], ["dump", "reopened"], ["press", "Detect"], ["dump", "detected"],
        ["press", "Match"], ["dump", "matched"], ["press", "Advanced"], ["dump", "advanced"],
        ["press", "Head1"], ["press", "Eraser"], ["down", 0.5, 0.5], ["up", 0.5, 0.5], ["dump", "edited"],
    )
    opened = {n: [i for i in (1, 2, 3) if f"Body{i}" in r[n]["visible"]] for n in r}
    assert opened == {"start": [1], "cropped": [2], "reopened": [1, 2], "detected": [1, 2],
                      "matched": [3], "advanced": [3], "edited": [1]}
    extra = {"TopEdgeRow", "DetailRow", "CleanupRow", "fill_holes"}
    assert not extra & set(r["matched"]["visible"]) and "TopEdgeRow" in r["advanced"]["visible"]
    assert {"DetailRow", "fill_holes"} <= set(r["edited"]["visible"])
    assert r["start"]["untold"] == []  # every control has a tooltip, also while it is disabled
    assert "270 \u00d7 270 mm bed, 4 toolheads, 0.4 mm nozzle" in r["start"]["printer"]
    assert not r["edited"]["state"]["cropped"] and r["edited"]["state"]["palette"]


def test_settings_keep_their_width_until_dragged(drive, picture):
    r = drive(
        ["load", picture], ["dump", "all fits"], ["size", 1200, 620], ["press", "Advanced"], ["dump", "scrolls"],
        ["widen", 100], ["dump", "wide"], ["widen", 900], ["dump", "widest"], ["widen", -900], ["dump", "least"],
    )
    width = r["all fits"]["card"]
    assert [r[n]["card"] - width for n in ("scrolls", "wide", "widest", "least")] == [0, 100, 220, 0]


def test_the_filament_guide_opens_once_the_file_is_saved(drive, picture, tmp_path):
    out = str(tmp_path / "out.3mf")
    r = drive(
        ["load", picture], ["combo", "method", 1], ["press", "RemoveBackground"], ["press", "Crop"],
        ["number", "detect_count", 3], ["press", "Detect"], ["combo", "template", 2], ["press", "Match"], ["dump", "matched"],
        ["save", out], ["dump", "saved"], ["press", "Head3"], ["save", out], ["dump", "again"],
        ["number", "thickness_mm", 2], ["dump", "edited"],
    )
    opened = {n: [i for i in (1, 2, 3, 4) if f"Body{i}" in r[n]["visible"]] for n in r}
    assert opened == {"matched": [3], "saved": [4], "again": [4], "edited": [3]}
    one, two, three = ("#FF%02X%02X%02X" % tuple(c) for c in r["saved"]["state"]["palette"])
    # two toolheads: the third colour takes the first one over, the other stays
    assert r["saved"]["guide"] == r["again"]["guide"] == ["Start", [one, two], "Layer 21", ["*" + three, two]]
    assert r["matched"]["guide"] == r["edited"]["guide"] == []


def test_undo_in_the_window_takes_back_settings(drive, picture):
    r = drive(
        ["load", picture], ["number", "height_mm", 50], ["combo", "template", 1], ["tick", "backing", False],
        ["dump", "set"], ["press", "Undo"], ["dump", "one"], ["press", "Undo"], ["dump", "two"],
        ["press", "Undo"], ["dump", "three"], ["press", "Redo"], ["dump", "again"],
    )
    look = lambda n: ("backing" in r[n]["checked"], r[n]["values"]["template"][1], r[n]["values"]["height_mm"])
    assert [look(n) for n in ("set", "one", "two", "three", "again")] == [
        (False, 1, 50), (True, 1, 50), (True, 0, 50), (True, 0, 70), (True, 0, 50)]
    assert "Undo" not in r["three"]["enabled"]


def test_another_picture_asks_first(drive, picture, tmp_path):
    big = np.full((4000, 5000, 3), 255, np.uint8)
    big[1000:3000, 1000:4000] = RED
    Image.fromarray(big).save(tmp_path / "big.png")
    r = drive(
        ["load", picture], ["dump", "first"], ["drop", str(tmp_path / "big.png")], ["dump", "asked"], ["answer", 1],
        ["dump", "kept"], ["load", str(tmp_path / "big.png")], ["answer", 0], ["dump", "second"],
        ["press", "Undo"], ["dump", "back"],
    )
    assert r["first"]["box"] is None and r["asked"]["box"].startswith("Replace the picture?: ")
    assert r["kept"]["picture"] == r["first"]["picture"] == r["back"]["picture"] != r["second"]["picture"]
    assert "Loaded" in r["second"]["status"] and r["back"]["state"]["file"] == "logo.3mf"
    assert r["second"]["bars"] > r["kept"]["bars"]  # reading it took a while


def test_details_that_are_too_thin_show(drive, tmp_path):
    image = np.full((1400, 1400, 3), 255, np.uint8)
    image[100:1300, 100:1300] = GREEN
    image[700:704, 200:1200] = BLACK  # 0.23 mm at a height of 70 mm
    Image.fromarray(image).save(tmp_path / "thin.png")
    r = drive(
        ["load", str(tmp_path / "thin.png")], ["combo", "method", 1], ["press", "RemoveBackground"], ["press", "Crop"],
        ["number", "detect_count", 2], ["press", "Detect"], ["press", "Match"], ["dump", "matched"],
        ["point", "ThinNote", True], ["dump", "pointed"], ["shot", str(tmp_path / "s.png")],
        ["point", "ThinNote", False], ["dump", "left"], ["point", "ThinNote", True], ["press", "Eraser"], ["dump", "tool"],
    )
    assert "thinner than the 0.4 mm nozzle" in r["matched"]["note"] 
    assert [r[n]["thin"] for n in ("matched", "pointed", "left", "tool")] == [False, True, False, False]
    x, y, w, h = r["matched"]["area"]
    left, top = r["matched"]["origin"]
    around = _shot(tmp_path / "s.png")[int(top + y + 0.47 * h):int(top + y + 0.53 * h), int(left + x + w / 2)]
    assert (around[:, 0] > 150).any()  # a red ring on the green


@pytest.mark.skipif(not (MODEL / SELECT_FILES[0][0]).is_file(), reason="needs the model")
def test_magic_wand(drive, picture):
    r = drive(
        ["load", picture], ["press", "Wand"], ["dump", "armed"], ["move", 0.5, 0.5], ["dump", "over"],
        ["shot", picture + ".shot.png"], ["down", 0.5, 0.5], ["up", 0.5, 0.5], ["dump", "erased"],
        ["leave"], ["dump", "left"], ["keep", True], ["down", 0.4, 0.2], ["move", 0.5, 0.5],
        ["move", 0.63, 0.8], ["up", 0.63, 0.8], ["dump", "back"], ["press", "Wand"], ["dump", "off"],
        home=ROOT / "bin",
    )
    assert "Wand" in r["armed"]["checked"] and "Magic Wand (W)" not in r["armed"]["status"]
    assert r["over"]["highlight"] and not r["left"]["highlight"]
    assert r["erased"]["picture"] != r["over"]["picture"]
    assert r["erased"]["status"] == "Shape erased" and r["back"]["status"] == "Shape kept"
    x, y, w, h = r["over"]["area"]
    shot = _shot(picture + ".shot.png")
    tinted = shot[int(r["over"]["origin"][1] + y + h / 2), int(r["over"]["origin"][0] + x + w / 2)]
    assert tinted[0] > GREEN[0] + 50 and tinted[1] < GREEN[1]  # red over the green band
    assert "Wand" not in r["off"]["checked"]
