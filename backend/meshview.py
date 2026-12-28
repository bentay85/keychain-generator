"""The solids as the window draws them."""

from __future__ import annotations

import numpy as np

from .export_types import KeychainModel


def _drawn(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles. The window shades each point with the mean
    direction of its triangles, so flat faces, slopes and walls get points of
    their own: the edges between them stay crisp and the curves smooth."""
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    f, up = f[size > 1e-12], (normal[:, 2] / np.maximum(size, 1e-12))[size > 1e-12]
    kind = np.digitize(up, [-0.999, -0.02, 0.02, 0.999])
    key, faces = np.unique(f + kind[:, None] * len(v), return_inverse=True)
    return v[key % len(v)], faces.reshape(-1, 3)


def for_window(model: KeychainModel, palette) -> tuple[bytes, dict]:
    """(bytes, fields) of a "model" message: for each part its points (three
    32-bit floats each) and then its triangles (three 32-bit integers each)."""
    data, parts = [], []
    for part in model.parts:
        points, faces = _drawn(part.mesh)
        data += [points.astype("<f4").tobytes(), faces.astype("<i4").tobytes()]
        low, high = part.mesh.bounds[:, 2]
        parts.append({
            "name": part.name, "colour": list(palette[part.colour]), "points": len(points),
            "faces": len(faces), "z0": float(low), "z1": float(high),
        })
    return b"".join(data), {
        "parts": parts,
        "layers": model.layers.number(model.total_mm),
        "first": model.layers.first,
        "layer": model.layers.height,
        "pauses": [{"layer": p.layer, "swaps": p.swaps} for p in model.pauses],
    }
