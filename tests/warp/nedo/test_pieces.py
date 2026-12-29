# SPDX-License-Identifier: Apache-2.0
"""Tests of the pieces of a torn cloth (shaderbang/warp/nedo/pieces.py): a scrap in the air falls as a stone does, and
one that lies on the ground or on other cloth stays there, whatever the cloth it was torn from does.

Run from the root of the repository: ``python tests/warp/nedo/test_pieces.py``.
"""

import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402

from shaderbang.warp.nedo import energy  # noqa: E402
from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import Material  # noqa: E402
from helpers import grid_mesh, main  # noqa: E402

SPACING, HEIGHT = 0.03, 0.002
HOP = 0.03
"""How high a contact may send a scrap [m]: at 0.77 m/s."""
FALL = 9.81 / 150.0 ** 2


def test_labels():
    """The pieces of random graphs, against a search from vertex to vertex."""
    from shaderbang.warp.nedo.pieces import labels
    rng = np.random.default_rng(3)
    counts = []
    for n, e in ((1, 0), (40, 25), (300, 280), (300, 2000), (5000, 4200)):
        edges = rng.integers(0, n, size=(e, 2))
        near = [[] for _ in range(n)]
        for a, b in edges.tolist():
            near[a].append(b)
            near[b].append(a)
        expected, pieces = np.full(n, -1), 0
        for v in range(n):
            if expected[v] < 0:
                expected[v], front = pieces, [v]
                while front:
                    for w in near[front.pop()]:
                        if expected[w] < 0:
                            expected[w] = pieces
                            front.append(w)
                pieces += 1
        got, count = labels(edges, n)
        assert count == pieces and np.array_equal(got, expected), (n, e)
        counts.append(count)
    return f"{counts} pieces"


def _centres(path):
    """The centres of mass [frames, 2, 3] of the two pieces of `SCRAPS`: each face gives its corners a third."""
    return np.stack((path[:, :3].mean(axis=1),
                     (path[:, 3:] * np.array([1.0, 2.0, 2.0, 1.0])[:, None]).sum(axis=1) / 6.0), axis=1)


def _beside_a_pulled_sheet(scraps, faces, velocity=None, frames=45, wide=None, **options):
    """The positions [frames, n, 3] of the vertices ``scraps`` [n, 3] of small pieces of cloth, 3 m away from a sheet
    that its borders pull wide and let back, in one mesh with it; with ``wide``, one that starts that many times its
    width and springs back by itself."""
    cells, n = 8, len(scraps)
    sheet, sheet_faces = grid_mesh(cells + 1, cells + 1, SPACING, origin=(3.0, 1.0, 0.0))
    rest = np.concatenate((scraps, np.asarray(sheet))).astype(np.float32)
    driver = ClothDriver(rest, np.concatenate((faces, np.asarray(sheet_faces) + n)), steps=5,
                         iterations=10, material=Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003),
                         contact_radius=HEIGHT, **options)
    start, speed = rest.copy(), np.zeros_like(rest)
    if wide is not None:
        start[n:, 0] = 3.0 + wide * (rest[n:, 0] - 3.0)
    if velocity is not None:
        speed[:n] = velocity
    driver.reset(start)
    driver.solver.reset(start, speed)
    for step in range(5):
        driver.set_colliders(step, [energy.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=HEIGHT,
                                                      friction=0.65)])
    x = np.asarray(sheet)[:, 0]
    low, high = n + np.flatnonzero(x < x.min() + 1.0e-4), n + np.flatnonzero(x > x.max() - 1.0e-4)
    mass = np.ones(len(rest), dtype=np.float32)
    if wide is None:
        mass[low] = mass[high] = 0.0
    host, weights = wp.array(start, dtype=wp.vec3, device="cpu"), wp.array(mass, dtype=float, device="cpu")
    path = []
    for f in range(frames):
        reach = 1.5 * cells * SPACING * 0.5 * (1.0 - math.cos(2.0 * math.pi * f / 30.0))
        if wide is None:
            positions = host.numpy()
            positions[low, 0], positions[high, 0] = rest[low, 0] - reach, rest[high, 0] + reach
        driver.frame(host, weights)
        path.append(host.numpy()[:n].copy())
    return np.array(path)


SCRAPS = (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],  # a triangle, and a square of two
                    [9.0, 0.0, 0.0], [10.0, 0.0, 0.0], [9.0, 0.0, 1.0], [10.0, 0.0, 1.0]]) * SPACING,
          np.array([[0, 2, 1], [3, 5, 4], [4, 5, 6]]))


def test_a_scrap_stays_on_the_ground():
    """Scraps that lie on the ground hop at most, and lie there at the end. The network alone, whose units and step
    scales are those of the sheet, lifts the triangle half a metre."""
    path = _beside_a_pulled_sheet(SCRAPS[0] + [0.0, HEIGHT, 0.0], SCRAPS[1], damping_rate=0.1,
                                  smoothing_rate=-300.0 * math.log(1.0 - 0.045), sleep_speed=0.05,
                                  sleep_rate=-300.0 * math.log(0.78))
    highest = _centres(path)[:, :, 1].max(axis=0)
    end = np.median(path[-15:, :, 1].max(axis=1))
    assert highest.max() < HOP and end < 1.5 * HEIGHT, f"rose to {1000.0 * highest} mm"
    return f"centres at most {1000.0 * highest.max():.2f} mm high"


def _off_a_stone(**options):
    """How far the centres of the scraps thrown up go from where the implicit Euler steps of a free point are [m]."""
    path = _beside_a_pulled_sheet(SCRAPS[0] + [0.0, 1.0, 0.0], SCRAPS[1], velocity=(0.3, 2.0, 0.0), frames=20,
                                  **options)
    k = 5.0 * np.arange(1, len(path) + 1)
    way = np.stack((0.3 * k / 150.0, 1.0 + 2.0 * k / 150.0 - FALL * k * (k + 1.0) / 2.0, 0.0 * k), axis=1)
    return np.abs(_centres(path) - _centres(SCRAPS[0][None]) - way[:, None]).max()


def test_a_scrap_in_the_air_falls_as_a_stone():
    """The centre of a scrap thrown up is that of a stone, to 0.1 mm in 20 frames."""
    worst = _off_a_stone()
    assert worst < 1.0e-4, f"{1000.0 * worst:.2f} mm off"
    return f"{1000.0 * worst:.3f} mm off at most"


def test_a_scrap_beside_cloth_that_springs_back():
    """... and to 1 cm while the sheet it was torn from springs back from 3 times its width. Corrected
    in the last iteration of a step alone, it goes 4 cm off."""
    worst = _off_a_stone(wide=3.0)
    assert worst < 1.0e-2, f"{1000.0 * worst:.2f} mm off"
    return f"{1000.0 * worst:.3f} mm off at most"


def test_scraps_lie_on_each_other():
    """A triangle lying across a square of two, on the ground beside the pulled sheet, with the cloth's contact: they
    lie on each other at the end, having hopped at most. No run on the GPU repeats another, and in about half of them
    the triangle hops off the square instead: of ten runs, two at least end as said."""
    x = SCRAPS[0].copy()
    x[:3] += [9.2 * SPACING, HEIGHT, 0.2 * SPACING]
    hops, lie = [], 0
    for _ in range(10):
        path = _beside_a_pulled_sheet(x + [0.0, HEIGHT, 0.0], SCRAPS[1])
        highest, low, high = path[:, :, 1].max(), path[-1, 3:, 1], path[-1, :3, 1]
        lie += highest < HOP and low.max() < 1.5 * HEIGHT < high.min() < high.max() < 2.5 * HEIGHT
        hops.append(f"{1000.0 * highest:.1f}")
    assert lie >= 2, f"{lie} of {len(hops)} runs end with the triangle on the square; highest {', '.join(hops)} mm"
    return f"{lie} of {len(hops)} runs; highest {', '.join(hops)} mm"


def test_pieces_follow_the_cuts():
    """A cloth in one piece without room for cuts has no pieces; a cut that parts it, written in place or with the
    solver made anew, makes two; and a piece with a held vertex is the network's alone."""
    rest, faces = grid_mesh(9, 5, SPACING)
    column = 4 + 9 * np.arange(5)  # cut along it: its vertices doubled for the faces past it
    right = np.asarray(rest)[faces][:, :, 0].max(axis=1) > np.asarray(rest)[4, 0] + 1.0e-3
    torn = np.asarray(faces).copy()
    for k, v in enumerate(column):
        torn[right] = np.where(torn[right] == v, len(rest) + k, torn[right])
    origin = np.concatenate((np.arange(len(rest)), column))
    for room in (0, 16):
        driver = ClothDriver(rest, faces, steps=1, iterations=1, room=room)
        assert (driver.solver.pieces is None) == (room == 0)
        assert driver.remesh(torn, origin) == (room > 0)
        s = driver.solver
        assert s.pieces.count == 2 and s.pieces.several.numpy()[0] == 1
        piece = s.pieces.piece.numpy()
        assert (piece[len(rest) + 5:] == -1).all() and piece[column[0]] == 0 and (piece[len(rest):][:5] == 1).all()
        free = s.free.numpy()
        free[0] = 0
        s.free.assign(free)
        wp.copy(s.candidate, s.positions)
        wp.copy(s.inertial, s.positions)
        s.update.fill_(1.0)
        s.pieces.fall(s, s.colliders[0])
        update = s.update.numpy()
        fallen = [0.0, -s.config.gravity * s.config.dt ** 2, 0.0]
        assert (update[piece == 0] == 1.0).all() and np.abs(update[piece == 1] - fallen).max() < 1.0e-6
        if room:  # the whole cloth again
            assert driver.remesh(faces, np.arange(len(rest)))
            assert s.pieces.count == 1 and s.pieces.several.numpy()[0] == 0
    return "in place and made anew"


def test_more_pieces_after_the_whole_cloth_is_back():
    """A solver made for a cloth with many slits and one piece goes on with the whole cloth, and then with a cut into
    more pieces than its spare rows count: the sums hold them, and every scrap in the air falls."""
    rest, faces = grid_mesh(21, 21, SPACING, origin=(0.0, 1.0, 0.0))
    rest, faces, n = np.asarray(rest), np.asarray(faces), 21 * 21
    apart = 40 * np.arange(1, 13)  # triangles far from each other
    slits, scraps = faces.copy(), faces.copy()
    slits[apart] = n + np.arange(12)[:, None] * [0, 1, 1] + [[0, 12, 24]] * 12  # their three corners doubled
    slits[apart, 0] = faces[apart, 0]  # ... but one
    scraps[apart[:9]] = n + np.arange(27).reshape(9, 3)
    driver = ClothDriver(rest, faces, steps=1, iterations=1, room=4)
    copies = np.empty(36, dtype=np.int64)
    copies[slits[apart][:, 1:] - n] = faces[apart][:, 1:]
    used, at = np.unique(slits[apart][:, 1:], return_inverse=True)
    slits[apart, 1:] = n + at.reshape(12, 2)
    assert not driver.remesh(slits, np.concatenate((np.arange(n), copies[used - n])))
    assert driver.solver.pieces.count == 1 and driver.remesh(faces, np.arange(n))
    assert driver.remesh(scraps, np.concatenate((np.arange(n), faces[apart[:9]].ravel())))
    s = driver.solver
    assert s.pieces.count == 10 <= s.pieces.sums.shape[0], (s.pieces.count, s.pieces.sums.shape)
    wp.copy(s.candidate, s.positions)
    wp.copy(s.inertial, s.positions)
    s.update.fill_(1.0)
    s.broadphase.pair_counts.zero_()
    s.pieces.fall(s, s.colliders[0])
    assert np.abs(s.update.numpy()[:n + 27] - [0.0, -s.config.gravity * s.config.dt ** 2, 0.0]).max() < 1.0e-6
    return f"{s.pieces.count} pieces"


if __name__ == "__main__":
    main(globals())
