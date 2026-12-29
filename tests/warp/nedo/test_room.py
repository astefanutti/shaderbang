# SPDX-License-Identifier: Apache-2.0
"""Tests of cuts written in place (``ClothDriver(room=...)``, shaderbang/warp/nedo/room.py) against the solver made anew
at every cut (``room=0``): a sequence of cuts in a hanging sheet with a locked patch and a finger, the network with
spare rows, a reset, and the rows running out.

Run from the root of the repository: ``python tests/warp/nedo/test_room.py``.
"""

import os
import sys
from dataclasses import replace

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402

import diagnostics  # noqa: E402
from shaderbang.warp.nedo import room as R  # noqa: E402
from shaderbang.warp.nedo import tear as T  # noqa: E402
from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import ClothModel, Material  # noqa: E402
from shaderbang.warp.nedo.network import NedoNetwork  # noqa: E402
from shaderbang.warp.nedo.weights import load_nedw  # noqa: E402
from helpers import grid_mesh, main  # noqa: E402
from test_network import WEIGHTS  # noqa: E402

DEVICE = "cuda:0"
MATERIAL = Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003)
SPACING = 0.03
SIDE = 17
CONFIG = dict(steps=2, iterations=2, device=DEVICE, material=MATERIAL, query_radius=0.018, contact_radius=0.002)


def _v(i, j):
    return j * SIDE + i


def _sheet():
    """A sheet hanging from a locked patch at a corner (3 x 3 vertices), upright."""
    half = 0.5 * (SIDE - 1) * SPACING
    rest, faces = grid_mesh(SIDE, SIDE, SPACING, origin=(-half, 1.0, -half))
    rest = np.asarray(rest, dtype=np.float32)
    upright = rest.copy()
    upright[:, 1], upright[:, 2] = 1.0 + rest[:, 2] + half, rest[:, 1] - 1.0
    return upright, np.asarray(faces, dtype=np.int32)


LOCKED = [_v(i, j) for i in range(3) for j in range(SIDE - 3, SIDE)]
FINGER = [_v(i, j) for i in range(11, 14) for j in range(6, 11)]


def _edges(tearing, pairs):
    ends = np.sort(tearing.sides[:, 0, :2], axis=1)
    out = []
    for a, b in pairs:
        found = np.nonzero((ends[:, 0] == min(a, b)) & (ends[:, 1] == max(a, b)))[0]
        assert len(found) == 1, (a, b)
        out.append(int(found[0]))
    return out


def _column(i, j0, j1):
    return [(_v(i, j), _v(i, j + 1)) for j in range(j0, j1)]


def _row(j, i0, i1):
    return [(_v(i, j), _v(i + 1, j)) for i in range(i0, i1)]


def _cuts(faces):
    """Frame -> the edges cut at its end, by the vertices of the whole sheet: a slit that grows, a cut that meets
    it, a triangle cut free, a cut from the border, a cut next to the locked patch, a cut under the finger."""
    a, b, c = (int(k) for k in faces[8 * (SIDE - 1) + 3])  # in the cell (3, 8)
    return {2: _column(8, 6, 8), 4: _column(8, 8, 10), 6: _row(10, 4, 8), 8: [(a, b), (b, c), (c, a)],
            10: _column(5, 0, 3), 12: _row(SIDE - 4, 0, 3), 14: _column(12, 7, 9)}


def _run(room, frames=18, reset=False):
    """The sheet's frames, its cuts written by `ClothDriver.remesh`; the positions after each frame, the meshes, and
    whether each cut was written in place."""
    rest, faces = _sheet()
    driver = ClothDriver(rest, faces, room=room, **CONFIG)
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    host = wp.array(rest, dtype=wp.vec3, device=DEVICE)
    inverse_mass = np.ones(len(rest), dtype=np.float32)
    inverse_mass[LOCKED] = 0.0
    weights = wp.array(inverse_mass, dtype=float, device=DEVICE)
    cuts, out, in_place = _cuts(faces), [], []
    centre = FINGER[len(FINGER) // 2]
    offsets = rest[FINGER] - rest[centre]
    for f in range(frames):
        goal = rest[centre] + np.array([0.004 * f, 0.0, 0.006 * f], dtype=np.float32)
        driver.frame(host, weights, grabs=[(goal, FINGER, offsets)])
        out.append(host.numpy().copy())
        if f in cuts:
            before = tearing.faces
            origin = tearing.cut(_edges(tearing, cuts[f]))
            assert origin is not None, f
            positions, shut = T.open_lips(host.numpy()[origin], tearing.faces, before, origin)
            assert not shut, (f, shut)
            mass = weights.numpy()[origin]
            mass[weights.shape[0]:] = 1.0  # a copy is free
            host = wp.array(positions, dtype=wp.vec3, device=DEVICE)
            weights = wp.array(mass, dtype=float, device=DEVICE)
            in_place.append(driver.remesh(tearing.faces, origin, positions=positions))
    if reset:
        tearing.reset()
        in_place.append(driver.remesh(tearing.faces, np.arange(len(rest)), positions=tearing.rest))
        driver.reset()
        host = wp.array(rest, dtype=wp.vec3, device=DEVICE)
        weights = wp.array(inverse_mass, dtype=float, device=DEVICE)
        for f in range(3):
            driver.frame(host, weights)
            out.append(host.numpy().copy())
    return out, tearing, driver, in_place


def _gaps(a, b):
    """The greatest distance between two runs after each frame."""
    assert len(a) == len(b)
    return np.array([np.abs(x.astype(np.float64) - y).max() for x, y in zip(a, b)])


def _follows(run, others):
    """Whether ``run`` keeps to one of the runs ``others`` of the same frames as these keep to one another two frames
    later, over the first ten frames: after that a few runs say little about how far one more can go. No run on the GPU
    repeats another to the last bit (forces add up in any order), and cloth that swings makes of 1 um after the first
    frame 1 mm after five and 30 cm after eighteen. Returns a line of numbers."""
    noise = np.max([_gaps(a, b) for k, a in enumerate(others) for b in others[:k]], axis=0)
    gap = np.min([_gaps(run, other) for other in others], axis=0)
    later = np.concatenate((noise[2:], noise[-1:], noise[-1:]))
    assert (gap <= 2.0 * later + 1.0e-6)[:10].all(), (gap, noise)
    return (f"{gap[3]:.1e} m off after 4 frames and {gap[-1]:.1e} at the end, other runs up to {noise[3]:.1e} and "
            f"{noise[-1]:.1e}")


def test_cuts_in_place_follow_the_rebuild():
    """The same cuts, written in place and with the solver made anew at each: the same meshes, and positions that
    agree as well as those of runs made anew."""
    anew, torn, anew_driver, rebuilt = _run(0)
    kept, torn_kept, driver, in_place = _run(4096)
    assert not any(rebuilt) and all(in_place), (rebuilt, in_place)
    assert np.array_equal(torn.faces, torn_kept.faces) and np.array_equal(torn.root, torn_kept.root)
    assert np.array_equal(anew_driver.model.edges, driver.model.edges)
    assert np.array_equal(anew_driver.model.hinges, driver.model.hinges)
    line = _follows(kept, [anew, _run(0)[0], _run(0)[0]])
    assert diagnostics.count_intersections(kept[-1], driver.model) == 0
    pieces = T.Tearing(torn_kept.rest, torn_kept.faces, 2.0, device=DEVICE)
    return (f"{len(in_place)} cuts in place, {len(kept[-1]) - SIDE * SIDE} vertices doubled, "
            f"{len(pieces.faces)} faces; {line}; 0 crossings")


def test_spare_rows_are_parked():
    """The spare rows stay where they wait, pinned, with no mass, and the arrays of the solver keep their place."""
    kept, torn, driver, in_place = _run(64, frames=10)
    s, m = driver.solver, driver.model
    n = len(torn.rest)
    rows = m.vertex_count
    assert all(in_place) and s.positions.shape[0] == rows == SIDE * SIDE + 64 + 64 // R.SHARE
    x = s.positions.numpy()
    assert np.array_equal(x[n:], R.parked(np.arange(n, rows)))
    assert not s.free.numpy()[n:].any() and not m.mass_wp.numpy()[n:].any()
    assert not s.velocity.numpy()[n:].any()
    edges = m.edges_wp.numpy()
    assert (edges[len(m.edges):, 0] == edges[len(m.edges):, 1]).all() and (edges[len(m.edges):] >= n).all()
    assert not m.bending_weight_wp.numpy()[len(m.hinges):].any()
    assert s.network.count.numpy()[0] == n
    return f"{n} vertices of the mesh, {rows - n} rows waiting"


def test_reset_in_place():
    """R after the cuts: the whole sheet again in place, its frames as those of the solver made anew."""
    anew, _, anew_driver, rebuilt = _run(0, reset=True)
    kept, _, driver, in_place = _run(4096, reset=True)
    assert all(in_place) and not any(rebuilt)
    assert len(driver.model.rest) == SIDE * SIDE and driver.solver.network.count.numpy()[0] == SIDE * SIDE
    gap = _gaps(anew[-3:], kept[-3:]).max()
    assert gap < 1.0e-4, gap
    return f"whole again in place; gap {gap:.3g} m over 3 frames"


def test_out_of_rows_makes_the_solver_anew():
    """Cuts past the room: the solver is made anew from the mesh, with twice the room, and goes on as the one made anew
    at every cut."""
    kept, _, driver, in_place = _run(3)
    assert not all(in_place) and any(in_place), in_place
    room = 3 << in_place.count(False)
    assert driver.model.room == driver.room == room
    assert driver.model.vertex_count - len(driver.model.rest) <= room + -(-room // R.SHARE)
    return f"in place: {in_place}; {_follows(kept, [_run(0)[0] for _ in range(3)])}"


def _patched(rest, faces):
    """MATERIAL with a heavy band across the sheet and, over part of it, a heavier patch."""
    middle = rest[faces].mean(axis=1)
    band = np.abs(middle[:, 0] - 0.3) < 0.07
    patch = np.hypot(middle[:, 0] - 0.33, middle[:, 2] - 0.2) < 0.1
    return replace(MATERIAL, weight_factor=np.where(band, 3.0, 1.0) * np.where(patch, 1.7, 1.0))


def _by_hand(rest, faces, material):
    """The masses, summed triangle by triangle: what a mesh of this material has."""
    mass = np.zeros(len(rest))
    for t, face in enumerate(faces.tolist()):
        a, b, c = rest[face].astype(np.float64)
        weight = 0.5 * np.linalg.norm(np.cross(b - a, c - a)) * material.weight_factor[t]
        for k in range(3):
            mass[face[k]] += weight * material.density / 3.0
    return mass


def test_topology_of_a_cut_is_the_one_from_scratch():
    """`room.Topology.cut` (only what the renamed corners change made again) gives the arrays `room.Topology` makes
    from the whole mesh, bit for bit, through random cuts that tear a sheet to pieces; the network's slots written
    for the vertices it says moved are those of a table made from scratch, and the device's rows are the mesh's."""
    return _torn_to_pieces(MATERIAL)


def test_a_patch_and_a_band_go_with_the_cuts():
    """The same for a cloth with a band and a patch of another material: the masses are also those summed
    triangle by triangle, and the triangles keep their stiffness."""
    return _torn_to_pieces(_patched)


def _torn_to_pieces(material):
    rng = np.random.default_rng(11)
    rest, faces = grid_mesh(21, 21, SPACING)
    differs = callable(material)
    if differs:
        material = material(rest, faces)
    model = R.ClothModelWithRoom(rest, faces, material, device=DEVICE, room=4000)
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    weights = load_nedw(WEIGHTS)
    net = NedoNetwork(weights, model.edges, model.vertex_count, mesh_count=len(rest), slots=24, device=DEVICE)
    names = ("rest", "faces", "edges", "hinges", "adjacency_offsets", "adjacency", "vertex_area", "mass",
             "rest_edge_length", "bending_weight")
    cuts = 0
    for _ in range(40):
        free = np.nonzero(~tearing._cut)[0]
        if not len(free):
            break
        origin = tearing.cut(rng.choice(free, min(30, len(free)), replace=False).tolist())
        if origin is None:
            continue
        step = R.Topology.cut(model, tearing.faces, origin)
        whole = R.Topology(model, model.rest[origin], tearing.faces)
        for name in names:
            a, b = getattr(step, name), getattr(whole, name)
            assert a.dtype == b.dtype and np.array_equal(a, b), name
        assert net.recut(step.edges, len(origin), adjacency_offsets=step.adjacency_offsets, adjacency=step.adjacency,
                         moved=step.moved)
        model.recut(step)
        if differs:
            assert np.allclose(step.mass, _by_hand(step.rest, step.faces, material), rtol=1.0e-6, atol=0.0)
            assert np.allclose(model.area_wp.numpy(), model.area, rtol=1.0e-6)
        n, e, h = len(whole.rest), len(whole.edges), len(whole.hinges)
        for array, rows, values in (
                (model.rest_wp, n, whole.rest), (model.faces_wp, len(faces), whole.faces),
                (model.edges_wp, e, whole.edges),
                (model.hinges_wp, h, whole.hinges), (model.bending_weight_wp, h, whole.bending_weight),
                (model.mass_wp, n, whole.mass), (model.adjacency_offsets_wp, n + 1, whole.adjacency_offsets),
                (model.adjacency_wp, 2 * e, whole.adjacency)):
            assert np.array_equal(array.numpy()[:rows], values)
        assert np.array_equal(model.rest_wp.numpy()[n:], R.parked(np.arange(n, model.vertex_count)))
        spare = model.edges_wp.numpy()[e:]
        assert (spare[:, 0] == spare[:, 1]).all() and (spare >= n).all() and not model.mass_wp.numpy()[n:].any()
        assert not model.bending_weight_wp.numpy()[h:].any()
        assert (model.adjacency_offsets_wp.numpy()[n:] == 2 * e).all()
        table, inverse = net.neighbours.numpy().copy(), net.inverse_degree.numpy().copy()
        assert net.recut(step.edges, len(origin))
        assert np.array_equal(table, net.neighbours.numpy()) and np.array_equal(inverse, net.inverse_degree.numpy())
        cuts += 1
    return f"{cuts} cuts, {len(model.rest) - 21 * 21} vertices doubled: every array the same"


def test_network_with_spare_rows():
    """A network made with spare rows (mesh_count, more slots) gives the bits of the one made for the mesh alone, on
    the mesh's rows; after `recut` the bits of one made for the new mesh."""
    weights = load_nedw(WEIGHTS)
    rest, faces = _sheet()
    model = ClothModel(rest, faces, MATERIAL, device=DEVICE)
    n = len(rest)
    rng = np.random.default_rng(7)
    for count, edges in ((n, model.edges), (n - 7, model.edges[(model.edges < n - 7).all(axis=1)])):
        rows = n + 50
        inputs = [rng.normal(size=(rows, 3)).astype(np.float32) * 1e-3 for _ in range(3)]
        free = np.ones(rows, dtype=np.int32)
        free[count:] = 0
        free[:5] = 0
        for x in inputs:
            x[count:] = 0.0

        def run(net, rows):
            a = [wp.array(x[:rows], dtype=wp.vec3, device=DEVICE) for x in inputs]
            scale = wp.array(np.full(3, -4.0, dtype=np.float32), dtype=float, device=DEVICE)
            new_scale = wp.zeros(3, dtype=float, device=DEVICE)
            update = wp.zeros(rows, dtype=wp.vec3, device=DEVICE)
            net.forward(*a, wp.array(free[:rows], dtype=wp.int32, device=DEVICE), scale, new_scale, update)
            return update.numpy()[:count], new_scale.numpy()

        spare = NedoNetwork(weights, model.edges, rows, mesh_count=n, slots=12, device=DEVICE)
        assert spare.recut(edges, count)
        u0, s0 = run(NedoNetwork(weights, edges, count, device=DEVICE), count)
        u1, s1 = run(spare, rows)
        assert np.array_equal(u0, u1) and np.array_equal(s0, s1), count
    small = NedoNetwork(weights, model.edges, n + 10, mesh_count=n, device=DEVICE)
    star = np.array([[0, k] for k in range(1, small.degree + 1)], dtype=np.int32)
    assert not small.recut(star, n), "a vertex with more neighbours than the table has slots"
    return "the same bits; a table too small refused"


if __name__ == "__main__":
    main(globals())
