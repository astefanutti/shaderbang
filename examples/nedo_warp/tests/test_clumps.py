# SPDX-License-Identifier: Apache-2.0
"""Tests of the motion of clumps (nedo_warp/clumps.py): cloth packed tight falls as cloth with nothing near it does, and
goes neither into a body nor through the rest.

Run from the ``examples`` directory: ``python nedo_warp/tests/test_clumps.py``. Everything runs on Warp's CPU device.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import warp as wp  # noqa: E402

from nedo_warp import diagnostics, energy  # noqa: E402
from nedo_warp.driver import ClothDriver  # noqa: E402
from nedo_warp.model import Material, grid_mesh  # noqa: E402

SPACING, SIDE, LAYERS, GAP, RADIUS = 0.03, 5, 9, 0.0004, 0.002
FALL = 9.81 / 150.0 ** 2


def _throw(height, speed, frames, ground=False, held=None):
    """The positions [frames, n, 3] of `LAYERS` sheets one above the other, thrown down at ``speed`` [m/s] from
    ``height``, the height that they start from and the crossings at the end. Nothing pushes the sheets apart but the
    room that they leave each other: with a contact force they would fly apart. The vertices ``held`` stay."""
    sheets, faces = [], []
    for k in range(LAYERS):
        x, f = grid_mesh(SIDE, SIDE, SPACING, origin=(0.0, height + k * GAP, 0.0))
        sheets.append(np.asarray(x, dtype=np.float32))
        faces.append(np.asarray(f) + k * SIDE * SIDE)
    start, velocity = np.concatenate(sheets), np.zeros((LAYERS * SIDE * SIDE, 3), dtype=np.float32)
    velocity[:, 1] = -speed
    driver = ClothDriver(start, np.concatenate(faces), device="cpu", steps=5, iterations=10, contact_radius=RADIUS,
                         contact_stiffness=0.0,
                         material=Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003))
    driver.reset(start)
    driver.solver.reset(start, velocity)
    if ground:
        for step in range(5):
            driver.set_colliders(step, [energy.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=RADIUS,
                                                          friction=0.65)])
    mass = np.ones(len(start), dtype=np.float32)
    if held is not None:
        mass[held] = 0.0
    host, weights = wp.array(start, dtype=wp.vec3, device="cpu"), wp.array(mass, dtype=float, device="cpu")
    path = []
    for _ in range(frames):
        driver.frame(host, weights)
        path.append(host.numpy().copy())
    return np.array(path), start, diagnostics.count_intersections(path[-1], driver.model)


def test_a_stack_falls_as_a_stone():
    """A stack of sheets 0.4 mm apart falls at 2 m/s as far as a stone does, to 1 %. The truncation alone lets a
    vertex between two sheets go 0.2 mm in a projection."""
    path, start, crossings = _throw(3.0, 2.0, 12)
    k = 5.0 * len(path)
    way = 2.0 * k / 150.0 + FALL * k * (k + 1.0) / 2.0
    fell = float((start - path[-1])[:, 1].mean())
    assert crossings == 0 and abs(fell / way - 1.0) < 0.01, f"fell {fell:.3f} m, a stone {way:.3f} m; {crossings} cross"
    return f"{fell:.3f} m, a stone {way:.3f} m"


def test_a_stack_stops_on_the_ground():
    """... and none of it goes into the ground, or through the sheets under it."""
    path, start, crossings = _throw(0.1, 2.0, 20, ground=True)
    low, high = float(path[:, :, 1].min()), float(path[-1][:, 1].max())
    assert crossings == 0 and low >= 0.0 and high < 0.05, f"{low:.4f} to {high:.3f} m, {crossings} cross"
    return f"lowest {1000.0 * low:.2f} mm, at the end up to {1000.0 * high:.1f} mm"


def test_a_stack_stops_on_a_held_sheet():
    """The lowest sheet is held: the others stay on it."""
    held = np.arange(SIDE * SIDE)
    path, start, crossings = _throw(1.0, 2.0, 12, held=held)
    middle = SIDE * SIDE // 2 + SIDE * SIDE * np.arange(1, LAYERS)  # their borders droop over its own
    low = float(path[-1][middle, 1].min())
    assert crossings == 0 and low > 1.0, f"{1000.0 * (low - 1.0):.3f} mm above the held sheet, {crossings} cross"
    return f"{1000.0 * (low - 1.0):.3f} mm above it"


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                print(f"{name}: {test()}")
            except AssertionError as error:
                failed += 1
                print(f"{name}: FAILED {error}")
    sys.exit(failed)
