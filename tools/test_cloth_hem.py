"""Test of the band sewn into the cloth's border in the cloth demo (examples/cloth_nedo.py, NEDO_HEM=1).

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_hem.py

- the rows: at 25, 50, 200 and 300 cells a side the band is whole cells along the four sides, NEDO_HEM_WIDTH wide to
  half a cell, one row at least; it pulls along its side of the sheet and has the webbing's weight; the cloth under it
  keeps its stiffness;
- its strength: at the stretch halfway to the one that tears, two of them hold half of what cloth bursting round the
  largest sphere pulls with, for a cloth that tears early or late;
- a band that would leave no cloth inside it is refused;
- the fall: the network is not told of the webbing, and must not leave it behind: over the first 20 frames, before it
  hangs from the sphere, the border falls 1 to 2 cm less than the plain cloth's (3 runs). At most 5 cm here;
- the hole: the largest sphere, sent up into a sheet that its four corners hold, goes through the middle of it, and
  nothing is cut near a corner.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import warp as wp  # noqa: E402

import cloth_gesture as G  # noqa: E402

C = G.load(os.path.join(os.path.dirname(HERE), "examples", "cloth_nedo.py"))


def _cloth(hem, cells=200):
    C.nedoHem = hem
    cloth = C.Cloth(y_offset=2.2, num_x=cells, num_y=cells, spacing=6.0 / cells)
    cloth.init_headless()
    return cloth


def test_rows():
    for cells in (25, 50, 200, 300):
        cloth = _cloth("1", cells)
        model, spacing = cloth.driver.model, 6.0 / cells
        rows = max(1, round(C.nedoHemWidth / spacing))
        cell = np.arange(cells * cells)
        side = np.minimum(np.minimum(cell // cells, cells - 1 - cell // cells),
                          np.minimum(cell % cells, cells - 1 - cell % cells))
        band = np.repeat(side < rows, 2)  # two triangles a cell
        sewn = model.strap_wp.numpy()
        assert ((sewn[:, 2] > 0.0) == band).all(), cells
        way = (model.dm_inverse[band] @ sewn[band, :2, None])[..., 0]
        corner = model.rest[model.faces[band]]
        along = way[:, :1] * (corner[:, 1] - corner[:, 0]) + way[:, 1:] * (corner[:, 2] - corner[:, 0])
        middle = np.abs(corner.mean(axis=1))
        nearer = np.where((middle[:, 0] > middle[:, 2])[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
        assert np.allclose(np.abs(along), nearer, atol=1e-4), cells
        assert np.allclose(model.area_wp.numpy(), 0.5 * spacing ** 2, rtol=1e-5), cells
        weight = C.nedoDensity + np.where(band, C.hemWebbing, 0.0)
        mass = np.bincount(model.faces.ravel(), np.repeat(weight, 3)) * spacing ** 2 / 6.0
        assert np.allclose(model.mass_wp.numpy()[:len(mass)], mass, rtol=1e-5), cells


def test_strength():
    before = C.tearStretch
    for C.tearStretch in (2.0, 4.0, 6.0, 12.0):
        cloth = _cloth("1", 100)
        k = np.linalg.norm(cloth.driver.model.material.strap, axis=1).max()
        longest = 0.5 * (1.0 + C.tearStretch)
        held = 2.0 * C.nedoHemWidth * k * (longest ** 2 - 1.0) * longest
        assert abs(held / (np.pi * 1.25 * C.nedoStretch * C.tearStretch) - 1.0) < 1e-5, C.tearStretch
    C.tearStretch = before


def test_too_wide():
    width, C.nedoHemWidth = C.nedoHemWidth, 3.5
    try:
        _cloth("1", 25)
    except ValueError as error:
        assert "NEDO_HEM_WIDTH=3.5" in str(error)
    else:
        raise AssertionError("a band wider than half the sheet was taken")
    finally:
        C.nedoHemWidth = width


def test_fall():
    height = {}
    for hem in ("0", "1"):
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        cloth = C.cloth = _cloth(hem)
        for _ in range(20):
            cloth.simulate()
        wp.synchronize()
        rest = cloth.restPos.numpy()
        height[hem] = cloth.hostPos.numpy()[np.abs(rest[:, (0, 2)]).max(axis=1) > 2.999, 1].mean()
    print(f"border after 20 frames: {height['0']:.3f} m plain, {height['1']:.3f} m with the band")
    assert abs(height["1"] - height["0"]) < 0.05, height


def test_hole():
    kept = C.nedoTear, C.nedoTearRoom, C.nedoSphereRoom
    C.nedoTear, C.nedoTearRoom, C.nedoSphereRoom = "1", "512", "0"
    try:
        C.nedoHem = "1"
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.3, 0.0), radius=1.25)
        cloth = C.cloth = C.Cloth(y_offset=4.0, num_x=200, num_y=200, spacing=0.03)
        cloth.init_headless()
        cloth.lock_corners()
        for frame in range(270):
            if 30 <= frame < 240:
                C.sphere.translate(wp.vec3(0.0, C.sphereMoveLimit, 0.0))
            cloth.update_anchors()
            cloth.simulate()
            C.sphere.post_render()
        wp.synchronize()
        tearing = cloth.tearing
        copies = tearing.rest[len(tearing.whole_rest):]
        near = np.linalg.norm(3.0 - np.abs(copies[:, (0, 2)]), axis=1)
        print(f"{tearing.cuts} edges cut, the nearest {near.min(initial=np.inf):.2f} m from a corner")
        assert tearing.cuts > 20, "the sphere made no hole"
        assert near.min(initial=np.inf) > 0.6, "the cloth tore at a corner"
    finally:
        C.nedoTear, C.nedoTearRoom, C.nedoSphereRoom = kept


if __name__ == "__main__":
    for name, test in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        test()
        print(f"{name}: ok", flush=True)
