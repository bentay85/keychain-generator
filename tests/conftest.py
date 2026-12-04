import os

# headless Qt for the UI tests (must be set before QApplication exists)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from keychain_generator.paths import TEMPLATE_DIR

TEMPLATE = TEMPLATE_DIR / "Snapmaker U1.3mf"
RED, GREEN, BLUE, YELLOW, PURPLE = (
    (220, 30, 30),
    (30, 200, 60),
    (30, 60, 220),
    (230, 220, 40),
    (150, 40, 200),
)


def blocks_image(colours, w=120, h=80, margin=10) -> np.ndarray:
    """RGBA image: equal vertical bands of the given colours inside a
    transparent margin."""
    rgba = np.zeros((h, w, 4), np.uint8)
    n = len(colours)
    inner = w - 2 * margin
    for i, c in enumerate(colours):
        x0 = margin + inner * i // n
        x1 = margin + inner * (i + 1) // n
        rgba[margin : h - margin, x0:x1] = (*c, 255)
    return rgba


@pytest.fixture
def three_colour():
    pal = [RED, GREEN, BLUE]
    return blocks_image(pal), pal


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
