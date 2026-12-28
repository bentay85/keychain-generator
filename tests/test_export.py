import xml.etree.ElementTree as ET
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from backend import export3mf as ex
from backend.export_package import _verify
from backend.export_xml import _model_xml

from conftest import BLUE, GREEN, PURPLE, RED, TEMPLATE, YELLOW, blocks_image


def test_prepare_labels_leaves_thin_lines_alone(three_colour):
    rgba, pal = three_colour
    rgba = rgba.copy()
    rgba[40:42, 30:80, :3] = pal[1] if tuple(rgba[40, 30, :3]) != tuple(pal[1]) else pal[2]
    line = [tuple(c) for c in pal].index(tuple(int(v) for v in rgba[40, 30, :3]))
    labels, counts = ex.prepare_labels(rgba, pal, 0.2)
    assert (labels[20, 15:40] == line).all()
    assert ((labels >= 0).sum(), counts) == (sum(counts), [int((labels == i).sum()) for i in range(len(pal))])


def _meshes(model):
    return [(p.colour, p.name, p.mesh) for p in model.parts]


@pytest.mark.parametrize("backing,tab", [(False, False), (True, False), (True, True)])
def test_build_model_watertight_consistent(three_colour, backing, tab):
    rgba, pal = three_colour
    model = ex.build_model(
        rgba,
        pal,
        30.0,
        20.0,
        1.0,
        3,
        tab=ex.TabOptions(6.0, 3.0, 2) if tab else None,
        backing=ex.BackingOptions(2.0, 0) if backing else None,
    )
    assert not model.pauses
    parts = _meshes(model)
    assert all(m.is_watertight for _i, _n, m in parts)
    colours = [m.volume for _i, n, m in parts if n.startswith("Colour")]
    # colours cover the footprint (overlap makes them slightly larger)
    assert sum(colours) >= model.union_area_mm2 * 1.0 * (1 - 1e-4)
    assert sum(colours) <= model.union_area_mm2 * 1.0 * 1.05
    names = [n for _i, n, _m in parts]
    assert ("Backing" in names) == backing and ("Tab" in names) == tab
    if backing:
        vol = next(m.volume for _i, n, m in parts if n == "Backing")
        if tab:  # the backing continues under the tab
            assert vol > model.union_area_mm2 * 2.0 + 20
        else:
            assert vol == pytest.approx(model.union_area_mm2 * 2.0, rel=1e-3)
    assert model.thumbnail is not None and model.thumbnail.shape[2] == 4


def five_colours():
    pal = [RED, GREEN, BLUE, YELLOW, PURPLE]
    rgba = blocks_image(pal, w=200, h=80)
    # make band areas differ so the ranking is unambiguous
    return rgba, pal


def test_tab_and_backing_need_a_colour_of_the_flat_layer():
    rgba, pal = five_colours()
    with pytest.raises(ValueError, match="first 3 palette colours"):
        ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, backing=ex.BackingOptions(2.0, 3))
    with pytest.raises(ValueError, match="first 3 palette colours"):
        ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, tab=ex.TabOptions(6.0, 3.0, 4))
    ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, backing=ex.BackingOptions(2.0, 2))


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template missing")
def test_write_3mf_verifies_and_replaces_thumbnails(three_colour, tmp_path):
    rgba, pal = three_colour
    model = ex.build_model(
        rgba, pal, 30.0, 20.0, 1.0, 3,
        tab=ex.TabOptions(6.0, 3.0, 2), backing=ex.BackingOptions(2.0, 0),
    )
    out = tmp_path / "k.3mf"
    ex.write_3mf(TEMPLATE, out, model)
    with zipfile.ZipFile(TEMPLATE) as zt, zipfile.ZipFile(out) as zo:
        for name in zt.namelist():
            if not name.endswith(".png"):
                continue
            old = Image.open(io.BytesIO(zt.read(name)))
            new = Image.open(io.BytesIO(zo.read(name)))
            assert new.size == old.size
            if "pick" in name:
                assert zo.read(name) == zt.read(name)
            else:
                assert zo.read(name) != zt.read(name)
                assert np.asarray(new.convert("RGBA"))[..., 3].max() == 255
    _verify(out, model, {"Metadata/plate_1.png": (512, 512)})
    with pytest.raises(RuntimeError, match="expected PNG"):
        _verify(out, model, {"Metadata/plate_1.png": (64, 64)})


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template missing")
@pytest.mark.parametrize("fail_after", [0, 1, 2])
def test_cancelled_export_leaves_nothing(three_colour, tmp_path, fail_after):
    rgba, pal = three_colour
    model = ex.build_model(rgba, pal, 30.0, 20.0, 1.0, 3)
    out = tmp_path / "k.3mf"
    calls = []

    def cb(done, total, stage):
        if len(calls) >= fail_after:
            raise ex.Cancelled()
        calls.append(stage)

    with pytest.raises(ex.Cancelled):
        ex.write_3mf(TEMPLATE, out, model, progress_cb=cb)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_cancel_propagates_from_build_model(three_colour):
    rgba, pal = three_colour

    def cb(*_a):
        raise ex.Cancelled()

    with pytest.raises(ex.Cancelled):
        ex.build_model(rgba, pal, 30.0, 20.0, 1.0, 3, progress_cb=cb)


def test_model_is_centred_on_the_picture():
    rgba = np.zeros((20, 40, 4), np.uint8)
    rgba[:, 16:] = (*RED, 255)
    model = ex.build_model(
        rgba, [RED], 40.0, 20.0, 1.0, 1, tab=ex.TabOptions(6.0, 3.0, 0, (0.8, -0.15)),
    )
    red, tab = (p.mesh for p in model.parts)
    assert red.bounds[0][0] == pytest.approx(-4.0, abs=0.5)
    assert (tab.bounds[0][0] + tab.bounds[1][0]) / 2.0 == pytest.approx(12.0, abs=0.5)


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template missing")
def test_pauses_and_toolheads_in_the_file(tmp_path):
    rgba, pal = five_colours()
    layers = ex.template_layers(TEMPLATE)
    assert (layers.first, layers.height) == (0.25, 0.2)
    model = ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 2, backing=ex.BackingOptions(3.0, 0), layers=layers)
    # a template that has a model and pauses of its own: they do not come along
    own = tmp_path / "own.3mf"
    with zipfile.ZipFile(TEMPLATE) as old, zipfile.ZipFile(own, "w") as new:
        for name in old.namelist():
            new.writestr(name, old.read(name))
        new.writestr("3D/Objects/Cube_1.model", "<model/>")
        new.writestr("3D/_rels/3dmodel.model.rels", "<Relationships/>")
        new.writestr("Metadata/custom_gcode_per_layer.xml", "<custom_gcodes_per_layer/>")
    out = tmp_path / "k.3mf"
    ex.write_3mf(own, out, model)
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert not any("Cube" in n for n in z.namelist())
        pauses = ET.fromstring(z.read("Metadata/custom_gcode_per_layer.xml"))
        parts = ET.fromstring(z.read("Metadata/model_settings.config")).findall("object/part")
    found = pauses.findall("plate/layer")
    assert [(e.get("type"), e.get("gcode")) for e in found] == [("1", "M600")] * 2
    assert [float(e.get("top_z")) for e in found] == pytest.approx([4.25, 4.85])
    assert pauses.find("plate/plate_info").get("id") == "1"
    slots = [p.find("metadata[@key='extruder']").get("value") for p in parts]
    assert slots == [str(p.slot + 1) for p in model.parts] and set(slots) == {"1", "2"}
    # without raised colours there is no pause
    ex.write_3mf(own, out, ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 5))
    with zipfile.ZipFile(out) as z:
        assert "Metadata/custom_gcode_per_layer.xml" not in z.namelist()


def _project_cfg(**extra):
    import json

    cfg = {
        "filament_colour": ["#FFFFFF", "#000000"],
        "filament_type": ["PLA", "PLA"],
        "filament_settings_id": ["Generic PLA", "Generic PLA"],
        "nozzle_temperature": ["220", "220"],
        "hot_plate_temp": ["65", "65"],
        "fan_min_speed": ["100", "100"],
        # per-extruder / printer arrays that happen to have the same length
        "nozzle_diameter": ["0.4", "0.6"],
        "extruder_offset": ["0x0", "18x0"],
        "extruder_colour": ["#111111", "#222222"],
        "retraction_length": ["1.5", "0.8"],
        "z_hop": ["0.4", "0.2"],
        "min_layer_height": ["0.08", "0.12"],
        "printable_area": ["0x0", "10x0"],
    }
    cfg.update(extra)
    return json.dumps(cfg)


def test_filament_sync_extends_filament_arrays_only():
    import json

    from backend.export_package import _sync_project_filaments

    txt = _project_cfg(filament_type=["PLA", "PETG"])
    out, slots = _sync_project_filaments(txt, [RED, GREEN, BLUE, YELLOW])
    cfg = json.loads(out)
    assert slots == 4
    # per-filament arrays follow the slot count, using the first filament
    for key in ("filament_type", "filament_settings_id", "nozzle_temperature", "hot_plate_temp", "fan_min_speed"):
        assert len(cfg[key]) == 4, key
    assert cfg["filament_type"] == ["PLA"] * 4
    assert cfg["filament_colour"][:4] == ["#DC1E1E", "#1EC83C", "#1E3CDC", "#E6DC28"]
    # per-extruder / printer arrays keep their template values and length
    assert cfg["nozzle_diameter"] == ["0.4", "0.6"]
    assert cfg["extruder_offset"] == ["0x0", "18x0"]
    assert cfg["extruder_colour"] == ["#111111", "#222222"]
    assert cfg["retraction_length"] == ["1.5", "0.8"]
    assert cfg["z_hop"] == ["0.4", "0.2"]
    assert cfg["min_layer_height"] == ["0.08", "0.12"]
    assert cfg["printable_area"] == ["0x0", "10x0"]


def test_one_toolhead_gets_one_filament(three_colour, tmp_path):
    import json
    import zipfile

    from backend.export_package import _is_per_filament

    rgba, pal = three_colour
    for heads, slots in ((1, 1), (2, 4)):  # the printer of the template has four
        model = ex.build_model(rgba, pal, 40.0, 16.0, 1.0, heads)
        ex.write_3mf(TEMPLATE, tmp_path / "one.3mf", model)
        with zipfile.ZipFile(tmp_path / "one.3mf") as z:
            cfg = json.loads(z.read("Metadata/project_settings.config"))
            parts = z.read("Metadata/model_settings.config").decode()
        assert cfg["filament_colour"][0] == "#%02X%02X%02X" % tuple(pal[0])
        assert {len(v) for k, v in cfg.items() if _is_per_filament(k) and isinstance(v, list)} == {slots}
        assert len(cfg["flush_volumes_vector"]) == 2 * slots and len(cfg["nozzle_diameter"]) == 4
        assert f'key="filament_maps" value="{" ".join("1" * slots)}"' in parts


def test_filament_sync_real_template_leaves_printer_arrays_alone():
    import json
    import zipfile

    from backend.export_package import _sync_project_filaments

    with zipfile.ZipFile(TEMPLATE) as z:
        txt = z.read("Metadata/project_settings.config").decode("utf-8")
    before = json.loads(txt)
    out, slots = _sync_project_filaments(txt, [RED, GREEN, BLUE, YELLOW, PURPLE, (1, 2, 3)])
    after = json.loads(out)
    assert slots == 6
    for key in ("nozzle_diameter", "extruder_offset", "extruder_colour", "retraction_length", "z_hop", "wipe"):
        assert after[key] == before[key], key
    for key in ("filament_type", "filament_settings_id", "nozzle_temperature", "hot_plate_temp"):
        assert len(after[key]) == 6, key


def test_model_xml_mesh_markup_matches_the_mesh(three_colour):
    rgba, pal = three_colour
    model = ex.build_model(rgba, pal, 30.0, 20.0, 1.0, 3)
    _main, sub = _model_xml(model, (135.0, 136.0))
    ns = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
    root = ET.fromstring(sub)
    objs = root.findall(f"{ns}resources/{ns}object")
    parts = [p.mesh for p in model.parts]
    assert len(objs) == len(parts)
    for obj, mesh in zip(objs, parts):
        verts = [(float(v.get("x")), float(v.get("y")), float(v.get("z"))) for v in obj.iter(f"{ns}vertex")]
        tris = [(int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))) for t in obj.iter(f"{ns}triangle")]
        assert len(verts) == len(mesh.vertices) and len(tris) == len(mesh.faces)
        assert np.allclose(verts, mesh.vertices, atol=1e-6)
        assert tris == [tuple(f) for f in mesh.faces.tolist()]
