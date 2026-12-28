"""The smoothing of the borders between colours (export_geometry)."""

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from backend.export_geometry import _smooth_coverage


def _stairs(shape):
    """Two colours on a lattice, split by a slanted border."""
    y, x = np.mgrid[:40, :40]
    first = shape(x, y)
    return {
        k: shapely.union_all([box(c, r, c + 1, r + 1) for r, c in np.argwhere(first == k)])
        for k in (True, False)
    }


@pytest.mark.parametrize("shape", [
    lambda x, y: y > 0.37 * x + 9,
    lambda x, y: (x - 20) ** 2 + (y - 20) ** 2 < 100,  # closed
    lambda x, y: (x - 30) ** 2 + (y - 20) ** 2 < 100,  # a loop on the frame
])
def test_borders_lose_their_staircase_and_stay_shared(shape):
    colours = _stairs(shape)
    out = _smooth_coverage(colours, 1.0)
    a, b = out[True], out[False]
    assert a.intersection(b).area < 1e-6
    assert abs(a.area + b.area - 1600) < 16  # only the corners of the frame round
    assert abs(a.area - colours[True].area) < 16
    border, before = a.intersection(b).length, colours[True].intersection(colours[False]).length
    assert border < 0.87 * before
