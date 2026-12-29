# SPDX-License-Identifier: Apache-2.0
"""Tests of a webbing sewn onto the border of a sheet (`shaderbang.warp.nedo.model.sewn_border`), and of a sphere that
tears its way through such a sheet.

Run from the root of the repository: ``python tests/warp/nedo/test_border.py``.
"""

import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402

from helpers import grid_mesh, main  # noqa: E402
from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import ClothModel, Material, sewn_border  # noqa: E402
from shaderbang.warp.nedo.sphere import SphereBody, SphereConfig  # noqa: E402
from shaderbang.warp.nedo.tear import Tearing  # noqa: E402

DEVICE = "cuda:0"
DENSITY, STRETCH, WEBBING, WIDTH, LARGEST = 0.2, 200.0, 0.8, 0.06, 1.25


def _sheet(cells, height=0.0):
    return grid_mesh(cells + 1, cells + 1, 6.0 / cells, origin=(-3.0, height, -3.0))


def _material(rest, faces, cells, tears_at=6.0, sewn=True):
    """The cloth, with a border as wide as whole cells that carries at a corner, halfway to the stretch that tears, half
    of what cloth bursting round a sphere of `LARGEST` radius pulls with."""
    border = {}
    if sewn:
        width = max(1, round(WIDTH * cells / 6.0)) * 6.0 / cells
        border = sewn_border(rest, faces, width, load=math.pi * LARGEST * STRETCH * tears_at,
                             stretch=0.5 * (1.0 + tears_at), weight=WEBBING / DENSITY)
    return Material(density=DENSITY, tri_ke=STRETCH, tri_ka=2.0 * STRETCH, edge_ke=0.003, **border)


def test_rows():
    """The band is whole cells along the four sides, one row at least; it pulls along its side of the sheet and has the
    webbing's weight; the cloth under it keeps its area."""
    for cells in (25, 50, 200, 300):
        rest, faces = _sheet(cells)
        model, spacing = ClothModel(rest, faces, _material(rest, faces, cells), device=DEVICE), 6.0 / cells
        rows = max(1, round(WIDTH / spacing))
        cell = np.arange(cells * cells)
        side = np.minimum(np.minimum(cell // cells, cells - 1 - cell // cells),
                          np.minimum(cell % cells, cells - 1 - cell % cells))
        band = np.tile(side < rows, 2)  # two triangles a cell
        sewn = model.strap_wp.numpy()
        assert ((sewn[:, 2] > 0.0) == band).all(), cells
        way = (model.dm_inverse[band] @ sewn[band, :2, None])[..., 0]
        corner = model.rest[model.faces[band]]
        along = way[:, :1] * (corner[:, 1] - corner[:, 0]) + way[:, 1:] * (corner[:, 2] - corner[:, 0])
        middle = np.abs(corner.mean(axis=1))
        nearer = np.where((middle[:, 0] > middle[:, 2])[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
        assert np.allclose(np.abs(along), nearer, atol=1e-4), cells
        assert np.allclose(model.area_wp.numpy(), 0.5 * spacing ** 2, rtol=1e-5), cells
        weight = DENSITY + np.where(band, WEBBING, 0.0)
        mass = np.bincount(model.faces.ravel(), np.repeat(weight, 3)) * spacing ** 2 / 6.0
        assert np.allclose(model.mass_wp.numpy(), mass, rtol=1e-5), cells


def test_strength():
    """At the stretch asked for, the two webbings of a corner hold the load, by the law of `Material.strap`."""
    rest, faces = _sheet(100)
    for tears_at in (2.0, 4.0, 6.0, 12.0):
        k = np.linalg.norm(_material(rest, faces, 100, tears_at).strap, axis=1).max()
        longest = 0.5 * (1.0 + tears_at)
        held = 2.0 * WIDTH * k * (longest ** 2 - 1.0) * longest
        assert abs(held / (np.pi * LARGEST * STRETCH * tears_at) - 1.0) < 1e-5, tears_at


def test_too_wide():
    """A band that would leave no cloth inside it is refused."""
    try:
        sewn_border(*_sheet(25), 3.5, load=1.0, stretch=2.0, weight=1.0)
    except ValueError as error:
        assert "whole sheet" in str(error)
    else:
        raise AssertionError("a band wider than half the sheet was taken")


def _scene(height, ball, sewn=True, **config):
    """A sheet of 200 cells a side at ``height`` and the sphere ``ball``: the driver, and the host's positions and
    inverse masses."""
    rest, faces = _sheet(200, height)
    driver = ClothDriver(rest, faces, steps=5, iterations=10, gravity=9.80665, query_radius=0.018, contact_radius=0.002,
                         cloth_friction=0.4, search_few=True, damping_rate=0.9, sleep_speed=0.05, pull_wake=True,
                         smoothing_rate=-300.0 * math.log(1.0 - 0.045), sleep_rate=-300.0 * math.log(0.78),
                         material=_material(rest, faces, 200, sewn=sewn), device=DEVICE, **config)
    ball.attach(driver)
    return driver, _pinned(rest, wp.vec3), _pinned(np.ones(len(rest), dtype=np.float32), float)


def _pinned(values, dtype):
    return wp.array(values, dtype=dtype, device="cpu", pinned=True)


def _frame(driver, ball, host, inverse_mass):
    ball.start_frame(driver.steps)
    driver.frame(host, inverse_mass)
    ball.end_frame()
    wp.synchronize_device(DEVICE)
    ball.commit()


def test_fall():
    """The network is not told of the webbing, and must not leave it behind: over the first 20 frames, before it hangs
    from the sphere, the border falls 1 to 2 cm less than the plain cloth's (3 runs). At most 5 cm here."""
    height = []
    for sewn in (False, True):
        ball = SphereBody(wp.vec3(0.0, 1.5, 0.0), 0.5)
        driver, host, inverse_mass = _scene(2.2, ball, sewn)
        for _ in range(20):
            _frame(driver, ball, host, inverse_mass)
        height.append(host.numpy()[np.abs(driver.model.rest[:, (0, 2)]).max(axis=1) > 2.999, 1].mean())
    assert abs(height[1] - height[0]) < 0.05, height
    return f"border after 20 frames: {height[0]:.3f} m plain, {height[1]:.3f} m sewn"


def test_hole():
    """The largest sphere, sent up into a sheet that its four corners hold, goes through the middle of it, and nothing
    is cut near a corner."""
    ball = SphereBody(wp.vec3(0.0, 1.3, 0.0), LARGEST, SphereConfig(thick=True))
    driver, host, inverse_mass = _scene(4.0, ball, face_edges=True, stack=True, held_out=True, room=512,
                                        search_again=True)
    rest = driver.model.rest.copy()
    tearing = Tearing(rest, driver.model.faces, 6.0, every=driver.steps, device=DEVICE)
    shared = len(tearing.sides)
    # Held: at each corner, the vertex one cell inside both borders, and those within 8 cm of it.
    corner = np.where(rest[:, (0, 2)] < 0.0, -2.97, 2.97)
    inverse_mass.numpy()[np.linalg.norm(rest[:, (0, 2)] - corner, axis=1) < 0.08] = 0.0
    for frame in range(270):
        if 30 <= frame < 240:
            ball.translate(wp.vec3(0.0, ball.move_limit, 0.0))
        _frame(driver, ball, host, inverse_mass)
        assert tearing.ran(driver.steps, driver.positions, driver.solver.colliders[driver.steps - 1])
        torn = tearing.cut(tearing.found()[0], host.numpy())
        if torn is not None:
            origin, positions = torn
            free = np.concatenate((inverse_mass.numpy(), np.ones(len(origin) - len(host), dtype=np.float32)))
            driver.remesh(tearing.faces, origin, positions=positions)
            host, inverse_mass = _pinned(positions, wp.vec3), _pinned(free, float)
    cuts = shared - len(tearing.sides) + len(tearing.waiting)
    copies = tearing.rest[len(rest):]
    near = np.linalg.norm(3.0 - np.abs(copies[:, (0, 2)]), axis=1).min(initial=np.inf)
    assert cuts > 20, "the sphere made no hole"
    assert near > 0.6, f"the cloth tore {near:.2f} m from a corner"
    return f"{cuts} edges cut, the nearest {near:.2f} m from a corner"


if __name__ == "__main__":
    main(globals())
