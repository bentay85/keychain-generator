import numpy as np
from PIL import Image

from backend import imaging
from backend.imaging import (
    State,
    crop_and_resize,
    detect_colors,
    match_colors_image,
    resize_target,
    subject_box,
)

from conftest import BLUE, GREEN, RED, blocks_image


def _state(rgba):
    return State(image=rgba)


def test_crop_and_resize_hits_target_and_crops_to_alpha_bbox():
    rgba = blocks_image([RED, GREEN, BLUE], w=120, h=80, margin=10)
    st = _state(rgba)
    box = subject_box(st)
    assert box == (10, 10, 100, 60)
    new, got_box, size = crop_and_resize(st, (250, 150), box)
    assert got_box == box
    assert size == (250, 150)
    assert (new.image.shape[1], new.image.shape[0]) == (250, 150)
    assert new.cropped
    out = new.image
    assert (out[..., 3] > 0).mean() > 0.95  # transparent margin cropped away


def test_crop_and_resize_with_mask():
    rgba = np.full((80, 120, 4), 255, np.uint8)
    rgba[..., :3] = RED
    mask = np.zeros((80, 120), np.uint8)
    mask[20:60, 30:90] = 255
    st = State(
        image=rgba,
        source=rgba,
        mask=mask,
        threshold=0.5,
        palette=(RED,),
    )
    assert subject_box(st) == (30, 20, 60, 40)
    new, _box, size = crop_and_resize(st, (90, 60))
    assert size == (90, 60) and new.palette == (RED,)
    assert (new.image[..., 3] > 0).all()


def test_resize_target_nozzle_resolution_and_cap():
    # 0.4 mm nozzle -> px_per_nozzle / 0.4 px/mm (default 15 per nozzle)
    full = imaging.DEFAULT_PX_PER_NOZZLE / 0.4
    assert imaging.DEFAULT_PX_PER_NOZZLE == 15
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


def test_detect_colors_returns_k():
    rgba = blocks_image([RED, GREEN, BLUE])
    colours = detect_colors(rgba, 3)
    assert len(colours) == 3
    for want in (RED, GREEN, BLUE):
        assert any(max(abs(a - b) for a, b in zip(c, want)) < 12 for c in colours)


def test_match_maps_every_opaque_pixel_to_palette():
    rng = np.random.default_rng(1)
    rgba = blocks_image([RED, GREEN, BLUE]).astype(np.int16)
    rgba[..., :3] += rng.integers(-15, 15, rgba[..., :3].shape)
    rgba = np.clip(rgba, 0, 255).astype(np.uint8)
    pal = [RED, GREEN, BLUE]
    out = (match_colors_image(rgba, pal))
    opaque = out[..., 3] > 0
    assert opaque.sum() == (rgba[..., 3] > 0).sum()
    allowed = np.array(pal)
    px = out[..., :3][opaque]
    assert (px[:, None, :] == allowed[None]).all(-1).any(-1).all()


def _masked_state(threshold, **kw):
    rgba = np.full((80, 120, 4), 255, np.uint8)
    rgba[..., :3] = RED
    mask = np.zeros((80, 120), np.uint8)
    mask[20:60, 30:90] = 10  # low confidence
    return State(
        image=rgba,
        source=rgba,
        mask=mask,
        threshold=threshold,
        **kw,
    )


def test_zero_threshold_is_not_treated_as_unset():
    # threshold 0.0 keeps everything with confidence >= 0 (the whole frame);
    # it must not fall back to the 0.5 default (which would keep nothing)
    st = _masked_state(0.0)
    assert subject_box(st) == (0, 0, 120, 80)
    new, _box, size = crop_and_resize(st, (60, 40))
    assert (new.image[..., 3] > 0).all()
    # a real 0.5 threshold on the same mask would drop every pixel
    assert (imaging.apply_threshold(st.source, st.mask, 0.5)[..., 3] == 0).all()


def test_crop_and_resize_clears_matched_flag():
    # resizing adds blended colours and a soft alpha fringe: a matched image
    # is no longer palette-pure, so Match Colours must be run again
    st = _masked_state(0.0, cropped=True, matched=True, palette=(RED,))
    new, _box, _size = crop_and_resize(st, (60, 40))
    assert new.cropped and not new.matched
    assert new.palette == (RED,)  # the palette itself is kept


def test_crop_and_resize_of_a_matched_state_restarts_from_prematch():
    orig = np.full((80, 120, 4), 255, np.uint8)
    orig[..., :3] = BLUE
    matched = orig.copy()
    matched[..., :3] = RED  # stand-in for the quantised picture
    st = State(image=matched, prematch=orig, cropped=True, matched=True, palette=(RED,))
    assert st.base_image is orig
    new, _box, _size = crop_and_resize(st, (60, 40))
    assert not new.matched and new.prematch is None
    # rebuilt from the original colours, not the matched ones
    assert (new.image[..., :3] == np.array(BLUE, np.uint8)).all()


def test_flood_fill_mask_and_threshold_work_on_arrays():
    rgba = np.full((20, 20, 4), 255, np.uint8)
    rgba[..., :3] = (250, 250, 250)  # background
    rgba[5:15, 5:15, :3] = RED
    mask = imaging.flood_fill_mask(rgba, 10)
    assert mask.dtype == np.uint8 and mask.shape == (20, 20)
    assert mask[10, 10] == 255 and mask[0, 0] == 0
    cut = imaging.apply_threshold(rgba, mask, 0.5)
    assert cut[0, 0, 3] == 0 and cut[10, 10, 3] == 255
    assert rgba[0, 0, 3] == 255  # the source array is not modified


def test_imaging_module_is_free_of_the_user_interface():
    import sys

    src = open(imaging.__file__, encoding="utf-8").read()
    assert "PySide6" not in src and "QImage" not in src


def test_aspect_mismatch_flags_stretching():
    assert not imaging.aspect_mismatch(100, 50, 40.0, 20.0)
    assert not imaging.aspect_mismatch(100, 50, 40.5, 20.0)  # within 2 %
    assert imaging.aspect_mismatch(100, 50, 30.0, 30.0)
    assert not imaging.aspect_mismatch(0, 0, 30.0, 30.0)  # no image: no warning


def test_matching_goes_by_how_colours_look():
    hat = np.array([[[200, 75, 60, 255]]], np.uint8)
    skin, red = (185, 125, 95), (150, 30, 15)
    assert tuple(match_colors_image(hat, [skin, red])[0, 0, :3]) == red
