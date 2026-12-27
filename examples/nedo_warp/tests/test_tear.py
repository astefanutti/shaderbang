# SPDX-License-Identifier: Apache-2.0
"""Tests of tearing: the cuts and the vertices they double, the stretch across the edges, the lips of a fresh cut,
and the solver made anew from a torn mesh (``ClothDriver.remesh``) against one made from scratch.

Run from the ``examples`` directory: ``python nedo_warp/tests/test_tear.py``. Everything runs on Warp's CPU device.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import warp as wp  # noqa: E402

from nedo_warp import diagnostics  # noqa: E402
from nedo_warp import tear as T  # noqa: E402
from nedo_warp.driver import ClothDriver  # noqa: E402
from nedo_warp.model import ClothModel, Material, grid_mesh  # noqa: E402

DEVICE = "cpu"
MATERIAL = Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003)
SPACING = 0.03


def _sheet(side=9):
    return grid_mesh(side, side, SPACING, origin=(-0.5 * (side - 1) * SPACING, 1.0, -0.5 * (side - 1) * SPACING))


def _edge(tearing, a, b):
    """Index of the shared edge between the vertices ``a`` and ``b`` in the tearing's tables."""
    ends = np.sort(tearing.sides[:, 0, :2], axis=1)
    found = np.nonzero((ends[:, 0] == min(a, b)) & (ends[:, 1] == max(a, b)))[0]
    assert len(found) == 1, (a, b)
    return int(found[0])


def _pieces(faces, count):
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for f in faces:
        for k in f[1:]:
            parent[root(int(k))] = root(int(f[0]))
    return len({root(int(f[0])) for f in faces})


def test_one_cut_inside_opens_nothing():
    """An edge cut inside the sheet doubles no vertex and waits; a second cut that meets it at one end doubles that
    vertex (the slit opens there); a cut that reaches the rim doubles its vertex on the rim."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    v = lambda i, j: j * side + i  # noqa: E731
    assert tearing.cut([_edge(tearing, v(4, 3), v(4, 4))]) is None
    assert len(tearing.waiting) == 1 and len(tearing.rest) == side * side
    origin = tearing.cut([_edge(tearing, v(4, 4), v(4, 5))])
    assert origin is not None and len(origin) == side * side + 1 and origin[-1] == v(4, 4)
    assert len(tearing.waiting) == 0
    count = len(origin)
    origin = tearing.cut([_edge(tearing, v(4, 0), v(4, 1))])  # at the rim: (4, 0) is doubled, (4, 1) waits for more
    assert origin is not None and len(origin) == count + 1 and origin[-1] == v(4, 0)
    return "a cut inside waits; two that meet open their common vertex; one at the rim opens its rim vertex"


def test_cut_across_makes_two_pieces():
    """A line of cuts from rim to rim makes two pieces, each vertex of the line doubled once (the rim ones too)."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    v = lambda i, j: j * side + i  # noqa: E731
    origin = tearing.cut([_edge(tearing, v(4, j), v(4, j + 1)) for j in range(side - 1)])
    assert len(origin) == side * side + side
    assert sorted(origin[side * side:].tolist()) == [v(4, j) for j in range(side)]
    assert _pieces(tearing.faces, len(origin)) == 2
    assert np.array_equal(tearing.root, origin)
    return f"{side} vertices doubled, two pieces"


def test_isolated_triangle():
    """A triangle inside the sheet whose three edges are cut comes off as a piece of its own, with three new
    vertices."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    f = 64 + 3 * 8 + 3  # the second triangle of the cell (3, 3)
    a, b, c = (int(k) for k in faces[f])
    origin = tearing.cut([_edge(tearing, a, b), _edge(tearing, b, c), _edge(tearing, c, a)])
    assert len(origin) == side * side + 3
    assert set(tearing.faces[f].tolist()) == set(range(side * side, side * side + 3))
    assert _pieces(tearing.faces, len(origin)) == 2
    return "three new vertices, one face"


def test_stretch_kernel():
    """The kernel and the host give the same stretch across each edge; a sheet stretched uniformly by s along x has
    a stretch of s across the edges along z, 1 across those along x, and the edges past the threshold are those."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 1.5, device=DEVICE)
    s = 2.0
    x = rest.astype(np.float64).copy()
    x[:, 0] *= s
    host = T.stretch_across_host(x, tearing.sides, tearing.coefficients)
    direction = rest[tearing.sides[:, 0, 1]] - rest[tearing.sides[:, 0, 0]]
    along_z = np.abs(direction[:, 0]) < 1e-6
    along_x = np.abs(direction[:, 2]) < 1e-6
    assert np.allclose(host[along_z], s, rtol=1e-5) and np.allclose(host[along_x], 1.0, rtol=1e-5)
    tearing.launch(wp.array(x.astype(np.float32), dtype=wp.vec3, device=DEVICE))
    edges, stretch = tearing.found()
    want = np.nonzero(host > 1.5)[0]
    assert np.array_equal(np.sort(edges), want)
    assert np.allclose(stretch[np.argsort(edges)], host[want], rtol=1e-5)
    return f"{len(want)} edges past 1.5 of {len(host)}; kernel = host to 1e-5"


def test_waiting_cut_is_not_found_again():
    """A cut that waits is not found again by the next searches, also after another cut has changed the mesh."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 1.5, device=DEVICE)
    v = lambda i, j: j * side + i  # noqa: E731
    waiting = (v(2, 3), v(2, 4))
    assert tearing.cut([_edge(tearing, *waiting)]) is None
    assert tearing.cut([_edge(tearing, v(6, 0), v(6, 1))]) is not None  # at the rim: the mesh changes
    assert len(tearing.waiting) == 1  # the rim cut is open: its edge is no longer shared
    x = tearing.rest.astype(np.float64).copy()
    x[:, 0] *= 2.0  # every edge along z is past 1.5
    tearing.launch(wp.array(x.astype(np.float32), dtype=wp.vec3, device=DEVICE))
    edges, _ = tearing.found()
    a, b = (int(np.nonzero(tearing.root == u)[0][0]) for u in waiting)
    assert _edge(tearing, a, b) not in set(edges.tolist())
    assert len(edges) == int(T.stretch_across_host(x, tearing.sides, tearing.coefficients).__gt__(1.5).sum()) - 1
    return f"{len(edges)} edges found, the waiting one left out"


def _torn_driver():
    """A sheet driven a few frames, then torn along an L and around a triangle, made anew by remesh."""
    side = 9
    rest, faces = _sheet(side)
    driver = ClothDriver(rest, faces, steps=2, iterations=2, device=DEVICE, material=MATERIAL, query_radius=0.018,
                         contact_radius=0.002, dat_slide=True)
    host = wp.array(rest, dtype=wp.vec3, device=DEVICE)
    inverse_mass = wp.ones(len(rest), dtype=float, device=DEVICE)
    for _ in range(2):
        driver.frame(host, inverse_mass)
    old = {name: getattr(driver.solver, name).numpy().copy()
           for name in ("positions", "velocity", "previous_velocity", "last_gradient", "last_update")}
    old_scale = driver.solver.log_scale.numpy().copy()
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    v = lambda i, j: j * side + i  # noqa: E731
    cut = [_edge(tearing, v(4, j), v(4, j + 1)) for j in range(4)] + [_edge(tearing, v(i, 4), v(i + 1, 4))
                                                                      for i in range(4, 7)]
    a, b, c = (int(k) for k in faces[100])
    cut += [_edge(tearing, a, b), _edge(tearing, b, c), _edge(tearing, c, a)]
    before = tearing.faces
    origin = tearing.cut(cut)
    positions, shut = T.open_lips(host.numpy()[origin], tearing.faces, before, origin)
    assert not shut
    driver.remesh(tearing.faces, origin, positions=positions)
    return driver, tearing, origin, old, old_scale, positions


def test_remesh_is_a_mesh_from_scratch():
    """Every array of the model, the solver's pair search and the network that names a vertex, an edge or a face
    is the same after `ClothDriver.remesh` as in a driver made from scratch from the torn mesh; the state of each
    vertex is its origin's."""
    driver, tearing, origin, old, old_scale, positions = _torn_driver()
    scratch = ClothDriver(tearing.rest, tearing.faces, steps=2, iterations=2, device=DEVICE, material=MATERIAL,
                          query_radius=0.018, contact_radius=0.002, dat_slide=True)
    m, n = driver.model, scratch.model
    for name in ("rest", "faces", "edges", "hinges", "dm_inverse", "area", "vertex_area", "mass", "bending_weight",
                 "rest_edge_length", "adjacency_offsets", "adjacency"):
        assert np.array_equal(getattr(m, name), getattr(n, name)), name
    for name in ("rest_wp", "faces_wp", "edges_wp", "hinges_wp", "dm_inverse_wp", "area_wp", "mass_wp",
                 "bending_weight_wp", "adjacency_offsets_wp", "adjacency_wp"):
        assert np.array_equal(getattr(m, name).numpy(), getattr(n, name).numpy()), name
    a, b = driver.solver, scratch.solver
    for name in ("neighbours", "inverse_degree"):
        assert np.array_equal(getattr(a.network, name).numpy(), getattr(b.network, name).numpy()), name
    for name in ("vt_capacity", "ee_capacity", "cell_size", "table_size"):
        assert getattr(a.broadphase, name) >= getattr(b.broadphase, name), name
    for name in ("near_offsets_wp", "near_wp"):
        assert np.array_equal(getattr(a.broadphase, name).numpy(), getattr(b.broadphase, name).numpy()), name
    assert a.vertex_count == b.vertex_count == len(origin) and a.energy.model is m
    for name in ("velocity", "previous_velocity", "last_gradient", "last_update"):
        assert np.array_equal(getattr(a, name).numpy(), old[name][origin]), name
    assert np.array_equal(a.positions.numpy(), positions)
    assert np.array_equal(a.log_scale.numpy(), old_scale)
    for name in ("inverse_mass", "_host", "_last"):
        assert len(getattr(driver, name).numpy()) == len(origin), name
    return f"{len(origin) - 81} vertices doubled; model, network and search tables as from scratch"


def test_lips_start_apart():
    """After `open_lips` the copies of each doubled vertex are about two gaps apart, and nothing crosses."""
    driver, tearing, origin, old, old_scale, positions = _torn_driver()
    first = 81
    x = positions.astype(np.float64)
    gaps = [np.linalg.norm(x[k] - x[origin[k]]) for k in range(first, len(origin))]
    assert min(gaps) > 1.0 * T.LIP_GAP and max(gaps) < 2.5 * T.LIP_GAP, gaps
    assert diagnostics.count_intersections(positions, driver.model) == 0
    return f"copies {min(gaps) * 1e6:.1f} to {max(gaps) * 1e6:.1f} micrometres from their twins, 0 crossings"


def test_copies_of_a_held_vertex_start_apart():
    """A vertex held while the other ends of its cuts were split, then doubled by a later cut: its parts that the
    first cuts left on their own (no lip of their own: their edges at the vertex were open already) start apart
    from each other and from the rest too."""
    side = 9
    rest, faces = _sheet(side)
    faces = np.asarray(faces, dtype=np.int64)
    v = 4 * side + 4

    def pair(cur, a, b):
        both = [k for k in range(len(cur)) if a in cur[k] and b in cur[k]]
        assert len(both) == 2, (a, b, both)
        return (min(both), max(both))

    def column(u, up):
        i, j = u % side, u // side
        rows = range(j, side) if up else range(j, -1, -1)
        path = [r * side + i for r in rows]
        return list(zip(path[:-1], path[1:]))

    # two triangles at v, one below it and one above, each cut off along its two edges at v and along grid lines
    # from its other two vertices to the rim
    fan = [k for k in range(len(faces)) if v in faces[k]]
    below = [k for k in fan if all(u // side <= v // side for u in faces[k])][0]
    above = [k for k in fan if all(u // side >= v // side for u in faces[k])
             and not set(faces[k]) & set(faces[below]) - {v}][0]
    lines = []
    for k, up in ((below, False), (above, True)):
        for u in faces[k]:
            if u != v:
                lines += column(int(u), up) + [(int(u), v)]
    cut = {pair(faces, a, b) for a, b in lines}
    faces1, origin1, waiting1 = T.split_vertices(faces, len(rest), cut, keep={v})
    assert int((origin1 == v).sum()) == 1, "v was doubled though held"
    x1 = np.asarray(rest, dtype=np.float32)[origin1]
    other = [u for u in sorted({int(u) for k in range(len(faces1)) if v in faces1[k] for u in faces1[k]} - {v})
             if len([k for k in range(len(faces1)) if v in faces1[k] and u in faces1[k]]) == 2][0]
    faces2, origin2, _ = T.split_vertices(faces1, len(origin1), set(waiting1) | {pair(faces1, v, other)})
    members = [v] + [k for k in range(len(origin1), len(origin2)) if origin2[k] == v]
    assert len(members) >= 3, members
    moved, shut = T.open_lips(x1[origin2], faces2, faces1, origin2)
    assert not shut, shut
    y = moved.astype(np.float64)
    gaps = [np.linalg.norm(y[a] - y[b]) for i, a in enumerate(members) for b in members[i + 1:]]
    assert min(gaps) >= 0.5 * T.LIP_GAP, gaps
    model = ClothModel(np.asarray(rest)[origin1][origin2], faces2, MATERIAL, device=DEVICE)
    assert diagnostics.count_intersections(moved, model) == 0
    return f"{len(members)} parts at the vertex, {min(gaps) * 1e6:.1f} micrometres apart at least, 0 crossings"


def test_driver_runs_after_remesh():
    """The torn driver runs frames, its pieces apart and the cloth whole again after a remesh back."""
    driver, tearing, origin, old, old_scale, positions = _torn_driver()
    host = wp.array(positions, dtype=wp.vec3, device=DEVICE)
    inverse_mass = wp.ones(len(origin), dtype=float, device=DEVICE)
    for _ in range(2):
        driver.frame(host, inverse_mass)
    x = host.numpy()
    assert np.isfinite(x).all()
    assert diagnostics.count_intersections(x, driver.model) == 0
    tearing.reset()
    whole = np.arange(len(tearing.rest))
    driver.remesh(tearing.faces, whole, positions=tearing.rest)
    driver.reset()
    assert driver.model.vertex_count == len(tearing.rest) and np.array_equal(driver.model.faces, tearing.faces)
    return "two frames torn, 0 crossings; whole again"


if __name__ == "__main__":
    wp.init()
    failed = 0
    for name, test in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            print(f"{name}: ok ({test()})")
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"{name}: FAILED {type(error).__name__}: {error}")
    sys.exit(1 if failed else 0)
