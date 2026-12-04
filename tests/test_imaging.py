import numpy as np
from PIL import Image

from keychain_generator import imaging
from keychain_generator.imaging import (
    State,
    crop_and_resize,
    detect_colors,
    match_colors_image,
    pil_to_qimage,
    qimage_to_pil,
    resize_target,
    subject_box,
)

from conftest import BLUE, GREEN, RED, blocks_image


def _state(rgba):
    return State(image=pil_to_qimage(Image.fromarray(rgba, "RGBA")))


def test_crop_and_resize_hits_target_and_crops_to_alpha_bbox(qapp):
    rgba = blocks_image([RED, GREEN, BLUE], w=120, h=80, margin=10)
    st = _state(rgba)
    box = subject_box(st)
    assert box == (10, 10, 100, 60)
    new, got_box, size = crop_and_resize(st, (250, 150), box)
    assert got_box == box
    assert size == (250, 150)
    assert (new.image.width(), new.image.height()) == (250, 150)
    assert new.cropped
    out = np.asarray(qimage_to_pil(new.image))
    assert (out[..., 3] > 0).mean() > 0.95  # transparent margin cropped away


def test_crop_and_resize_with_mask(qapp):
    rgba = np.full((80, 120, 4), 255, np.uint8)
    rgba[..., :3] = RED
    mask = np.zeros((80, 120), np.uint8)
    mask[20:60, 30:90] = 255
    from keychain_generator.imaging import pil_mask_to_qimage

    st = State(
        image=pil_to_qimage(Image.fromarray(rgba, "RGBA")),
        source=pil_to_qimage(Image.fromarray(rgba, "RGBA")),
        mask=pil_mask_to_qimage(Image.fromarray(mask, "L")),
        threshold=0.5,
        palette=(RED,),
    )
    assert subject_box(st) == (30, 20, 60, 40)
    new, _box, size = crop_and_resize(st, (90, 60))
    assert size == (90, 60) and new.palette == (RED,)
    assert (np.asarray(qimage_to_pil(new.image))[..., 3] > 0).all()


def test_resize_target_nozzle_resolution_and_cap():
    # 0.4 mm nozzle -> px_per_nozzle / 0.4 px/mm (default 25 per nozzle)
    full = imaging.DEFAULT_PX_PER_NOZZLE / 0.4
    assert imaging.DEFAULT_PX_PER_NOZZLE == 25
    # a custom detail value scales the pixel density
    _, ppm10, _ = resize_target(300, 200, 30.0, 20.0, 0.4, 10)
    assert ppm10 == 10 / 0.4
    (w, h), ppm, capped = resize_target(300, 200, 30.0, 20.0, 0.4)
    assert (w, h) == (round(30 * full), round(20 * full))
    assert ppm == full and not capped
    # aspect of the crop wins over a mismatching mm box
    (w, h), _p, _c = resize_target(300, 100, 30.0, 30.0, 0.4)
    assert (w, h) == (round(30 * full), round(10 * full))
    # huge keychain: capped at 6 MP, aspect kept
    (w, h), ppm, capped = resize_target(100, 100, 500.0, 500.0, 0.4)
    assert capped and w * h <= imaging.MAX_RESIZE_MEGAPIXELS * 1e6 * 1.001
    assert abs(w - h) <= 1 and ppm < full


def test_detect_colors_returns_k(qapp):
    rgba = blocks_image([RED, GREEN, BLUE])
    colours = detect_colors(pil_to_qimage(Image.fromarray(rgba, "RGBA")), 3)
    assert len(colours) == 3
    for want in (RED, GREEN, BLUE):
        assert any(max(abs(a - b) for a, b in zip(c, want)) < 12 for c in colours)


def test_match_maps_every_opaque_pixel_to_palette(qapp):
    rng = np.random.default_rng(1)
    rgba = blocks_image([RED, GREEN, BLUE]).astype(np.int16)
    rgba[..., :3] += rng.integers(-15, 15, rgba[..., :3].shape)
    rgba = np.clip(rgba, 0, 255).astype(np.uint8)
    pal = [RED, GREEN, BLUE]
    out = np.asarray(qimage_to_pil(match_colors_image(pil_to_qimage(Image.fromarray(rgba, "RGBA")), pal)))
    opaque = out[..., 3] > 0
    assert opaque.sum() == (rgba[..., 3] > 0).sum()
    allowed = np.array(pal)
    px = out[..., :3][opaque]
    assert (px[:, None, :] == allowed[None]).all(-1).any(-1).all()
