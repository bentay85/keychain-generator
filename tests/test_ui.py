from dataclasses import replace

from PIL import Image

from keychain_generator.app import MainWindow
from keychain_generator.imaging import State, pil_to_qimage

from conftest import BLUE, GREEN, RED, blocks_image


def _img():
    return pil_to_qimage(Image.fromarray(blocks_image([RED, GREEN, BLUE]), "RGBA"))


def test_staged_lockout_and_undo(qapp):
    win = MainWindow()
    pal = (RED, GREEN, BLUE)
    # no image: only Load is available
    assert win.load_button.isEnabled() and not win.crop_resize_button.isEnabled()
    assert not win.detect_button.isEnabled() and not win.generate_button.isEnabled()
    # printer box is always editable
    assert win.nozzle_count_spin.isEnabled() and win.nozzle_dia_spin.isEnabled()

    win._history = [State(image=_img())]
    win._pos = 0
    win._update_ui()
    assert win.crop_resize_button.isEnabled() and win.height_spin.isEnabled()
    for w in (win.detect_button, win.pick_button, win.match_button, win.toolheads_use_spin, win.detect_count_spin):
        assert not w.isEnabled()
    for w in (win.generate_button, win.thickness_spin, win.backing_check, win.ring_check, win.preview_button):
        assert not w.isEnabled()
    assert not win.stage2_hint.isHidden() and not win.stage3_hint.isHidden()

    win._push_state(replace(win._history[0], cropped=True))
    win._update_ui()
    assert win.detect_button.isEnabled() and win.toolheads_use_spin.isEnabled()
    assert not win.match_button.isEnabled()  # empty palette
    assert not win.generate_button.isEnabled()
    assert win.stage2_hint.isHidden() and not win.stage3_hint.isHidden()

    # palette edit is an undo state; match needs a palette
    win._push_palette(pal)
    assert win.match_button.isEnabled() and win._palette == list(pal)
    assert not win.generate_button.isEnabled()

    win._push_state(replace(win._history[win._pos], matched=True))
    win._update_ui()
    assert win.generate_button.isEnabled() and win.thickness_spin.isEnabled()
    assert win.preview_button.isEnabled() and win.stage3_hint.isHidden()

    # palette edit after Match re-locks stage 3
    win._push_palette(pal[:2])
    assert not win.generate_button.isEnabled() and not win._history[win._pos].matched

    # undo restores image + palette and unlocks/relocks accordingly
    win.undo()
    assert win._palette == list(pal) and win.generate_button.isEnabled()
    win.undo()
    assert not win.generate_button.isEnabled() and win.match_button.isEnabled()
    win.undo()
    assert win._palette == [] and not win.match_button.isEnabled()
    win.undo()
    assert not win.detect_button.isEnabled()


def test_defaults_and_toolhead_following(qapp):
    win = MainWindow()
    assert win.backing_check.isChecked() and win.backing_thickness_spin.value() == 3.0
    assert win.thickness_spin.value() == 1.0 and win.nozzle_dia_spin.value() == 0.4
    assert win.toolheads_use_spin.value() == 4 == win.detect_count_spin.value()
    win.nozzle_count_spin.setValue(6)
    assert win.toolheads_use_spin.maximum() == 6 and win.toolheads_use_spin.value() == 6
    assert win.detect_count_spin.value() == 6  # follows until edited
    win.toolheads_use_spin.setValue(3)
    win.nozzle_count_spin.setValue(2)  # clamps
    assert win.toolheads_use_spin.value() == 2
    win.detect_count_spin.setValue(5)  # user edit: stop following
    win.toolheads_use_spin.setValue(1)
    assert win.detect_count_spin.value() == 5
