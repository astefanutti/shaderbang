"""Test of the mesh that the examples draw for the cloth (examples/cloth_look.py), over the sphere. It needs no display.

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_look.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))

import warp as wp  # noqa: E402

import cloth_look as L  # noqa: E402

CENTER, RADIUS, MOST = (0.3, 1.5, -0.2), 0.25, L.ClipLook.MAP_LIFT


def _cap(spacing, over, device):
    """A square of cloth drawn over the top of the sphere: 9 by 9 vertices ``spacing`` apart, each ``over`` it."""
    n = 9
    a = (np.arange(n) - (n - 1) / 2) * spacing / RADIUS
    u, v = np.meshgrid(a, a, indexing="ij")
    out = np.stack([np.tan(u), np.ones_like(u), np.tan(v)], axis=-1).reshape(-1, 3)
    out /= np.linalg.norm(out, axis=1)[:, None]
    i, j = (k.ravel() for k in np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij"))
    p, q, r, s = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
    faces = np.concatenate([np.stack([p, q, s], 1), np.stack([p, s, r], 1)]).astype(np.int32)
    x = wp.array(CENTER + out * (RADIUS + over[:, None]), dtype=wp.vec3, device=device)
    return x, wp.array(faces, dtype=wp.int32, device=device), wp.array(over, dtype=float, device=device)


def _nearest(x, faces):
    """How far over the sphere the triangles come nearest to it, by points spread over each."""
    m = 24
    share = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]) / m
    points = np.einsum("pk,fkc->fpc", share, x.numpy().astype(np.float64)[faces.numpy()] - CENTER)
    return np.linalg.norm(points, axis=2).min() - RADIUS


def test_kept_over_the_sphere(device):
    """Cloth drawn tight, its vertices on the sphere's surface but for rounding, shows none of the sphere, however wide its
    triangles; cloth inside the sphere, and cloth off it, stay where they are."""
    rng = np.random.default_rng(1)
    for spacing in (0.008, 0.03, 0.06):
        x, faces, over = _cap(spacing, rng.uniform(-1.0e-6, 1.0e-6, 81).astype(np.float32), device)
        before = _nearest(x, faces)
        L.keep_over_sphere(x, faces, over, CENTER, RADIUS, MOST)
        after = _nearest(x, faces)
        print(f"{device}, triangles of {1e3 * spacing:.0f} mm: {1e3 * before:.3f} mm over the sphere, {1e3 * after:.4f} kept")
        assert before < 0.0 and after > -2.0e-6
    for off in (-0.02, 0.02):
        x, faces, over = _cap(0.03, np.full(81, off, dtype=np.float32), device)
        kept = x.numpy().copy()
        L.keep_over_sphere(x, faces, over, CENTER, RADIUS, MOST)
        assert np.array_equal(x.numpy(), kept), f"cloth {1e3 * off:.0f} mm over the sphere moved"


if __name__ == "__main__":
    for name in [d for d in ("cpu", "cuda:0") if d == "cpu" or wp.is_cuda_available()]:
        test_kept_over_the_sphere(name)
    print("test_kept_over_the_sphere: ok")
