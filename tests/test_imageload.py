import io

import numpy as np
import pytest
from PIL import Image

from backend import imageload
from backend.imageload import ImageLoadError, load_image

from conftest import BLUE, GREEN, RED, blocks_image


def _photo(w=400, h=300):
    a = np.zeros((h, w, 3), np.uint8)
    a[:, : w // 2] = RED
    a[:, w // 2 :] = BLUE
    a[: h // 4] = GREEN
    return Image.fromarray(a)


@pytest.mark.parametrize("ext", ["png", "jpg", "webp", "avif", "bmp", "gif", "tif"])
def test_formats(tmp_path, ext):
    p = tmp_path / f"x.{ext}"
    _photo().save(p)
    got = load_image(p)
    assert got.pixels.shape == (300, 400, 4) and got.pixels.dtype == np.uint8
    assert not got.has_transparency and not got.notes
    assert np.abs(got.pixels[250, 50, :3].astype(int) - RED).max() < 25


@pytest.mark.parametrize("tag,turns", [(6, 1), (3, 2), (8, 3)])
def test_phone_rotation_is_applied(tmp_path, tag, turns):
    want = np.array(_photo())
    p = tmp_path / "x.png"
    exif = Image.Exif()
    exif[274] = tag
    Image.fromarray(np.rot90(want, turns)).save(p, exif=exif)
    assert np.array_equal(load_image(p).pixels[..., :3], want)


def test_all_exif_orientations_agree_with_pillow(tmp_path):
    from PIL import ImageOps

    for tag in range(1, 9):
        p = tmp_path / f"{tag}.png"
        exif = Image.Exif()
        exif[274] = tag
        _photo().save(p, exif=exif)
        want = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGBA"))
        assert np.array_equal(load_image(p).pixels, want)


def test_transparency_is_detected(tmp_path):
    Image.fromarray(blocks_image([RED], 300, 220)).save(tmp_path / "a.png")
    assert load_image(tmp_path / "a.png").has_transparency
    pal = _photo().quantize(8)
    pal.save(tmp_path / "p.gif", transparency=0)
    assert load_image(tmp_path / "p.gif").has_transparency
    Image.fromarray(np.dstack([np.array(_photo()), np.full((300, 400), 255, np.uint8)])).save(tmp_path / "o.png")
    assert not load_image(tmp_path / "o.png").has_transparency


def test_sixteen_bit_grey_keeps_its_range(tmp_path):
    g = np.tile(np.linspace(0, 65535, 300).astype(np.uint16), (300, 1))
    Image.fromarray(g).save(tmp_path / "g.png")
    px = load_image(tmp_path / "g.png").pixels
    assert px[0, 0, 0] == 0 and px[0, -1, 0] == 255 and 120 < px[0, 150, 0] < 135


def _bad_files(tmp_path):
    buf = io.BytesIO()
    noise = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    Image.fromarray(noise).save(buf, "JPEG")
    yield "cut.jpg", buf.getvalue()[: len(buf.getvalue()) // 2], "damaged"
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, "PNG")
    yield "cut.png", buf.getvalue()[: len(buf.getvalue()) // 2], "damaged"
    yield "text.png", b"this is not a picture", "not a picture"
    yield "empty.png", b"", "empty"
    yield "photo.heic", b"\0\0\0\x18ftypheic" + b"\0" * 40, "HEIC"
    buf = io.BytesIO()
    Image.new("RGB", (8, 300)).save(buf, "PNG")
    yield "tiny.png", buf.getvalue(), "too small"
    buf = io.BytesIO()
    Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(buf, "PNG")
    yield "clear.png", buf.getvalue(), "completely transparent"
    buf = io.BytesIO()
    _photo().save(buf, "PPM")
    yield "x.ppm", buf.getvalue(), "not supported"


def test_unusable_files_say_why(tmp_path):
    for name, data, why in _bad_files(tmp_path):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ImageLoadError, match=why):
            load_image(tmp_path / name)
    with pytest.raises(ImageLoadError, match="does not exist"):
        load_image(tmp_path / "none.png")
    with pytest.raises(ImageLoadError):
        load_image(tmp_path)


def test_large_files_are_scaled_or_refused(tmp_path, monkeypatch):
    p = tmp_path / "big.jpg"
    _photo(4000, 3000).save(p)
    got = load_image(p)
    assert got.pixels.shape[0] * got.pixels.shape[1] <= imageload.WORK_MEGAPIXELS * 1.01e6
    assert not got.notes and got.sharp.shape == (3000, 4000, 3)  # the crop uses it
    monkeypatch.setattr(imageload, "MAX_FILE_MEGAPIXELS", 5.0)
    with pytest.raises(ImageLoadError, match="too large"):
        load_image(p)


def test_usable_but_odd_files_get_a_note(tmp_path):
    p = tmp_path / "x.png"
    _photo(100, 80).save(p)
    assert "blocky" in " ".join(load_image(p).notes)
    _photo(2000, 100).save(p)
    assert "narrow" in " ".join(load_image(p).notes)
    Image.new("RGB", (300, 300), RED).save(p)
    assert "single colour" in " ".join(load_image(p).notes)
