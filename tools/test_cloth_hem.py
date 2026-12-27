"""Test of the band sewn into the cloth's border in the cloth demo (examples/cloth_nedo.py, NEDO_HEM=1).

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_hem.py

- the rows: at 25, 50, 200 and 300 cells a side the band is whole cells along the four sides, NEDO_HEM_WIDTH wide to
  half a cell, one row at least; the solver's stiffness and masses are the cloth's times NEDO_HEM_TIMES and
  NEDO_HEM_WEIGHT there, and the cloth's elsewhere; a pointer's pull still goes by the plain area;
- a band that would leave no cloth inside it is refused;
- the fall: the network is not told the stiffness, and moves a border that is stiffer for its weight too little: over
  its first 20 frames, before it hangs from the sphere, the band falls 12 cm behind the plain cloth's border
  (3 runs). At most 25 cm here.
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
        times = np.where(band, C.nedoHemTimes, 1.0)
        assert np.allclose(model.area_wp.numpy(), 0.5 * spacing ** 2 * times, rtol=1e-5), cells
        weight = np.where(band, C.nedoHemWeight, 1.0)
        mass = np.bincount(model.faces.ravel(), np.repeat(weight, 3)) * C.nedoDensity * spacing ** 2 / 6.0
        assert np.allclose(model.mass_wp.numpy()[:len(mass)], mass, rtol=1e-5), cells
        assert abs(model.vertex_area.sum() - 36.0) < 1e-3, cells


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
    assert abs(height["1"] - height["0"]) < 0.25, height


if __name__ == "__main__":
    for name, test in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        test()
        print(f"{name}: ok", flush=True)
