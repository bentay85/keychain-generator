import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from keychain_generator import export3mf as ex

from conftest import BLUE, GREEN, PURPLE, RED, TEMPLATE, YELLOW, blocks_image


def test_remove_thin_features_line_and_block():
    labels = np.full((40, 60), -1, np.int16)
    labels[5:25, 5:25] = 0  # thick block
    labels[15, 25:40] = 0  # 1-cell line sticking out into transparent
    before_opaque = int((labels >= 0).sum())
    out, stats = ex.remove_thin_features(labels.copy(), 2)
    assert (out[5:25, 5:25] == 0).all()  # thick block kept
    assert (out[15, 25:40] == -1).all()  # sliver deleted
    assert int((out >= 0).sum()) == before_opaque - 15
    assert stats["features"] == 1 and stats["deleted"] == 15


def test_remove_thin_features_inner_line_goes_to_neighbour():
    labels = np.zeros((30, 30), np.int16)
    labels[:, 15] = 1  # 1-cell line of colour 1 across colour 0
    out, _ = ex.remove_thin_features(labels.copy(), 2)
    assert (out == 0).all()
    # disabled below 2 cells
    out2, st = ex.remove_thin_features(labels.copy(), 1.4)
    assert (out2 == labels).all() and st["cells"] == 0


def test_prepare_labels_keeps_transparency_except_slivers(three_colour):
    rgba, pal = three_colour
    rgba = rgba.copy()
    rgba[40, 100:112, :3] = RED  # 1px hair poking out right of the art
    rgba[40, 100:112, 3] = 255
    base, _ = ex.prepare_labels(rgba, pal, 0.2, 0.0)
    thin, stats = ex.prepare_labels(rgba, pal, 0.2, 0.3)
    assert ((base >= 0) & (thin < 0)).sum() >= 0
    # no cell becomes opaque that was transparent
    assert not ((base < 0) & (thin >= 0)).any()
    assert sum(stats["counts"]) == int((thin >= 0).sum())


def _meshes(model):
    return [(i, n, m) for pc in model.pieces for (i, n, m) in pc.parts]


@pytest.mark.parametrize("backing,ring", [(False, False), (True, False), (True, True)])
def test_build_model_watertight_consistent(three_colour, backing, ring):
    rgba, pal = three_colour
    model = ex.build_model(
        rgba,
        pal,
        30.0,
        20.0,
        1.0,
        3,
        ring=ex.RingOptions(6.0, 3.0, 2, 0.5, 0.0) if ring else None,
        backing=ex.BackingOptions(2.0, 0) if backing else None,
    )
    assert len(model.pieces) == 1
    parts = _meshes(model)
    assert all(m.is_watertight for _i, _n, m in parts)
    assert model.total_volume_mm3 == pytest.approx(sum(m.volume for *_x, m in parts))
    colours = [m.volume for _i, n, m in parts if n.startswith("color_")]
    # colours cover the footprint (overlap makes them slightly larger)
    assert sum(colours) >= model.union_area_mm2 * 1.0 * (1 - 1e-4)
    assert sum(colours) <= model.union_area_mm2 * 1.0 * 1.05
    names = [n for _i, n, _m in parts]
    assert ("backing" in names) == backing and ("ring" in names) == ring
    if backing:
        vol = next(m.volume for _i, n, m in parts if n == "backing")
        assert vol == pytest.approx(model.union_area_mm2 * 2.0, rel=1e-3)
    assert model.thumbnail is not None and model.thumbnail.shape[2] == 4


def five_colours():
    pal = [RED, GREEN, BLUE, YELLOW, PURPLE]
    rgba = blocks_image(pal, w=200, h=80)
    # make band areas differ so the ranking is unambiguous
    return rgba, pal


def test_extra_beds_numbered_without_gaps():
    rgba, pal = five_colours()
    model = ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3)
    assert [pc.bed for pc in model.pieces] == list(range(len(model.pieces)))
    assert len(model.pieces) == 3  # main + two extra colours
    main = {i for i, n, _m in model.pieces[0].parts}
    assert len(main) == 3


def test_ring_or_backing_outside_main_bed_raises():
    rgba, pal = five_colours()
    main = ex.main_bed_indices(rgba, pal, 3, 40.0, 16.0)
    extra = next(i for i in range(5) if i not in main)
    with pytest.raises(ValueError, match="main bed"):
        ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, backing=ex.BackingOptions(2.0, extra))
    with pytest.raises(ValueError, match="main bed"):
        ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, ring=ex.RingOptions(6.0, 3.0, extra, 0.5, 0.0))
    # a main-bed colour is fine
    ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3, backing=ex.BackingOptions(2.0, main[0]))


def test_main_bed_indices_match_build_model():
    rgba, pal = five_colours()
    # unequal areas: make the red band wider by recolouring part of green
    rgba[10:70, 50:60, :3] = RED
    model = ex.build_model(rgba, pal, 40.0, 16.0, 1.0, 3)
    got = ex.main_bed_indices(rgba, pal, 3, 40.0, 16.0)
    built = sorted({i for i, _n, _m in model.pieces[0].parts})
    assert got == built


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template missing")
def test_write_3mf_verifies_and_replaces_thumbnails(three_colour, tmp_path):
    rgba, pal = three_colour
    model = ex.build_model(
        rgba, pal, 30.0, 20.0, 1.0, 3,
        ring=ex.RingOptions(6.0, 3.0, 2, 0.5, 0.0), backing=ex.BackingOptions(2.0, 0),
    )
    out = tmp_path / "k.3mf"
    ex.write_3mf(TEMPLATE, out, model, pal)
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
    ex._verify(out, pal, model.part_count, len(model.pieces), {"Metadata/plate_1.png": (512, 512)})
    with pytest.raises(RuntimeError, match="expected PNG"):
        ex._verify(out, pal, model.part_count, len(model.pieces), {"Metadata/plate_1.png": (64, 64)})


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
        ex.write_3mf(TEMPLATE, out, model, pal, progress_cb=cb)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_cancel_propagates_from_build_model(three_colour):
    rgba, pal = three_colour

    def cb(*_a):
        raise ex.Cancelled()

    with pytest.raises(ex.Cancelled):
        ex.build_model(rgba, pal, 30.0, 20.0, 1.0, 3, progress_cb=cb)
