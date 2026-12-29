# SPDX-License-Identifier: Apache-2.0
"""Tests of tearing: the cuts and the vertices they double, the stretch across the edges, the lips of a fresh cut,
and the solver made anew from a torn mesh (``ClothDriver.remesh``) against one made from scratch.

Run from the root of the repository: ``python tests/warp/nedo/test_tear.py``.
"""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402

import diagnostics  # noqa: E402
from shaderbang.warp.nedo import energy  # noqa: E402
from shaderbang.warp.nedo import tear as T  # noqa: E402
from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import ClothModel, Material  # noqa: E402
from helpers import grid_mesh, main  # noqa: E402

DEVICE = "cuda:0"
MATERIAL = Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003)
SPACING = 0.03


def stretch_across_host(positions: np.ndarray, tearing) -> np.ndarray:
    """The stretch across each shared edge [E] (float64), as `stretch_across` computes it on the device."""
    sides, coefficients = tearing.sides, tearing._all_coefficients[:len(tearing.sides)]
    x = np.asarray(positions, dtype=np.float64)
    p, q, o = x[sides[..., 0]], x[sides[..., 1]], x[sides[..., 2]]
    c = coefficients.astype(np.float64)
    across = np.linalg.norm(c[..., 0:1] * (q - p) + c[..., 1:2] * (o - p), axis=-1)
    return across.min(axis=1)


def _fans(faces: np.ndarray, vertices) -> dict:
    """The faces round each of ``vertices`` (sorted), from the faces' corners."""
    vertices = np.asarray(sorted(vertices), dtype=np.int64)
    if not len(vertices):
        return {}
    mark = np.zeros(int(max(faces.max(), vertices.max())) + 1, dtype=bool)
    mark[vertices] = True
    rows, cols = np.nonzero(mark[faces])
    at = faces[rows, cols]
    order = np.argsort(at, kind="stable")
    at, rows = at[order], rows[order]
    bounds = np.searchsorted(at, np.concatenate((vertices, [vertices[-1] + 1])))
    return {int(v): rows[bounds[k]:bounds[k + 1]].tolist() for k, v in enumerate(vertices)}


def split_vertices(faces: np.ndarray, vertex_count: int, cut: set, keep=frozenset(), *, ends=None):
    """Double the vertices where the cut edges split the fan of faces round them into parts.

    ``cut``: face pairs ``(f, g)``, ``f < g``, whose shared edge is cut; ``keep``: vertices not to double this time.
    Returns ``(faces, origin, waiting)``: the new faces (the same faces, in the same order, some corners renamed),
    ``origin`` int64 [N']: the vertex each vertex of the new mesh is a copy of (``origin[i] = i`` for the first
    ``vertex_count``), and the pairs of ``cut`` that still share their edge (neither end split between them).
    ``ends``: the vertices to look at (default: every end of a cut edge); the ends of edges that were cut and looked
    at before, with no new cut at them since, can be left out (`splits`).
    """
    if ends is None:
        faces = np.asarray(faces, dtype=np.int64)
        ends = set()
        for f, g in cut:
            ends.update(set(faces[f].tolist()) & set(faces[g].tolist()))
    ends = set(ends) - set(keep)
    split = T.splits(faces, cut, ends, _fans(np.asarray(faces), ends))
    return T.double(faces, vertex_count, cut, split, split)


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
    host = stretch_across_host(x, tearing)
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


def test_searches_follow_the_cloths_time():
    """`Tearing.ran` starts a search once every five time steps, whatever the frames' numbers of them, and says when the
    next one is; a reset of the cloth changes nothing in it."""
    positions, faces = _sheet()
    x = wp.array(positions, dtype=wp.vec3, device=DEVICE)
    for pattern in ([5], [2, 3], [1], [2], [3], [4], [1, 5, 2, 2, 3]):
        tearing = T.Tearing(positions, faces, 2.0, every=5, device=DEVICE)
        launched = []
        tearing.launch = lambda *a: launched.append(a)
        looks = steps = 0
        for k in range(300):
            n = pattern[k % len(pattern)]
            steps += n
            looks += tearing.ran(n, x)
            assert looks == len(launched) == steps // 5 and tearing.until_search == 5 - steps % 5, (pattern, k)
            if k == 101:
                tearing.reset()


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
    assert len(edges) == int(stretch_across_host(x, tearing).__gt__(1.5).sum()) - 1
    return f"{len(edges)} edges found, the waiting one left out"


def _torn_driver():
    """A sheet driven a few frames, then torn along an L and around a triangle, made anew by remesh."""
    side = 9
    rest, faces = _sheet(side)
    driver = ClothDriver(rest, faces, steps=2, iterations=2, device=DEVICE, material=MATERIAL, query_radius=0.018,
                         contact_radius=0.002)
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
                          query_radius=0.018, contact_radius=0.002)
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
    faces1, origin1, waiting1 = split_vertices(faces, len(rest), cut, keep={v})
    assert int((origin1 == v).sum()) == 1, "v was doubled though held"
    x1 = np.asarray(rest, dtype=np.float32)[origin1]
    other = [u for u in sorted({int(u) for k in range(len(faces1)) if v in faces1[k] for u in faces1[k]} - {v})
             if len([k for k in range(len(faces1)) if v in faces1[k] and u in faces1[k]]) == 2][0]
    faces2, origin2, _ = split_vertices(faces1, len(origin1), set(waiting1) | {pair(faces1, v, other)})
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


def test_new_mesh_after_a_frame_out_of_room():
    """A frame that ran out of room for its pairs stood still; a new mesh made after it starts with the room the
    frame needed, so frames that make a new mesh one after the other do not keep the cloth still."""
    side = 41
    rest, faces = _sheet(side)
    driver = ClothDriver(rest, faces, steps=2, iterations=2, device=DEVICE, material=MATERIAL, query_radius=0.018,
                         contact_radius=0.002, vt_capacity=200, ee_capacity=300)
    for step in range(driver.steps):
        driver.set_colliders(step, [energy.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                                    energy.sphere((0.0, 0.5, 0.0), 0.35)])
    host = wp.array(rest, dtype=wp.vec3, device=DEVICE)
    inverse_mass = wp.ones(len(rest), dtype=float, device=DEVICE)
    still, frames = 0, 0
    solver = driver.solver
    solver.grow_pairs = lambda: False  # the frame cannot be run again with more room: it ends out of room
    while not int(solver.needs.numpy()[0]) and frames < 80:
        driver.frame(host, inverse_mass)
        frames += 1
    del solver.grow_pairs
    assert int(solver.needs.numpy()[0]), "the lists never ran out of room"
    capacity = driver.solver.broadphase.vt_capacity, driver.solver.broadphase.ee_capacity
    for _ in range(4):  # a new mesh at the end of every frame (here the same mesh)
        before = host.numpy().copy()
        driver.remesh(faces, np.arange(len(rest)), positions=before)
        driver.frame(host, inverse_mass)
        still += int(np.abs(host.numpy() - before).max() == 0.0)
    grown = driver.solver.broadphase.vt_capacity, driver.solver.broadphase.ee_capacity
    assert grown[0] > capacity[0] or grown[1] > capacity[1], (capacity, grown)
    assert still <= 1, f"{still} of 4 frames after a new mesh stood still"
    return f"out of room at frame {frames}; lists {capacity} -> {grown}; {still} of 4 frames after a new mesh still"


def test_cloth_held_inside_is_not_found():
    """The search leaves out an edge whose middle is deeper than a collider's contact radius inside it (a sphere, the
    ground), or under the flat face of a cut sphere (within its rim less the contact radius, no higher than that
    radius above the face); every other edge past the threshold is found."""
    side = 9
    rest, faces = _sheet(side)
    tearing = T.Tearing(rest, faces, 1.5, device=DEVICE)
    x = rest.astype(np.float64).copy()
    x[:, 0] *= 2.0
    host = stretch_across_host(x, tearing)
    middle = 0.5 * (x[tearing.sides[:, 0, 0]] + x[tearing.sides[:, 0, 1]])
    centre, reach = np.array([0.05, 1.0, 0.0]), 0.002
    face = 1.0 - 0.001  # the cut sphere's face 1 mm under the sheet: the sheet lies on it
    cases = {
        "sphere": ([energy.sphere(tuple(centre), 0.06)], np.linalg.norm(middle - centre, axis=1) < 0.06 - reach),
        "ground": ([energy.half_space((0.0, 1.0005, 0.0), (0.0, 1.0, 0.0))], np.full(len(middle), False)),
        "deep ground": ([energy.half_space((0.0, 1.01, 0.0), (0.0, 1.0, 0.0))], np.full(len(middle), True)),
        "face": ([energy.cut_sphere((0.0, face + 0.5, 0.0), 0.55, (0.0, -1.0, 0.0), 0.5)],
                 np.hypot(middle[:, 0], middle[:, 2]) < np.sqrt(0.55 ** 2 - 0.5 ** 2) - reach),
    }
    told = []
    for name, (bodies, hidden) in cases.items():
        tearing.launch(wp.array(x.astype(np.float32), dtype=wp.vec3, device=DEVICE),
                       energy.collider_array(bodies, capacity=2, device=DEVICE))
        found = set(tearing.found()[0].tolist())
        expected = set(np.nonzero((host > 1.5) & ~hidden)[0].tolist())
        assert found == expected, (name, sorted(found ^ expected))
        told.append(f"{name} {len(found)}")
    return f"edges found of {int((host > 1.5).sum())} past the threshold: " + ", ".join(told)


def test_split_looks_at_the_new_ends_alone():
    """Whether a vertex splits depends only on the cut edges at it: after a series of cuts, looking only at the ends
    of the new cuts and at the vertices held makes the same mesh as looking at every vertex; and the shared edges'
    tables, made again only round the faces that changed, are those of the mesh made from scratch."""
    side = 9
    rest, faces = _sheet(side)
    rng = np.random.default_rng(3)
    told = 0
    for trial in range(6):
        full, part = T.Tearing(rest, faces, 2.0, device=DEVICE), T.Tearing(rest, faces, 2.0, device=DEVICE)
        for step in range(6):
            fresh = np.nonzero(~full._cut)[0]
            edges = rng.choice(fresh, size=min(len(fresh), int(rng.integers(1, 6))), replace=False)
            keep = {int(v) for v in rng.choice(len(full.rest), size=3, replace=False)}
            for tearing, restricted in ((full, False), (part, True)):
                cut = tearing.waiting | {(int(f), int(g)) for f, g in tearing._pairs[edges]}
                ends = (set(np.unique(tearing.sides[edges, 0, :2]).tolist()) | tearing.held if restricted
                        else set(range(len(tearing.rest))))
                new, origin, waiting = split_vertices(tearing.faces, len(tearing.rest), cut, keep, ends=ends)
                tearing._cut[edges] = True
                old = np.asarray(tearing.faces, dtype=np.int64)
                tearing.faces, tearing.rest, tearing.waiting, tearing.held = new, tearing.rest[origin], waiting, keep
                tearing._tables(old)
            assert np.array_equal(full.faces, part.faces) and full.waiting == part.waiting, (trial, step)
            sides, _ = T.shared_edges(part.faces, len(part.rest))
            scratch = {tuple(sorted(e)) for e in sides[:, 0, :2].tolist()}
            assert scratch == {tuple(sorted(e)) for e in part.sides[:, 0, :2].tolist()}, (trial, step)
            told += 1
    return f"{told} cuts in 6 series: the same meshes; the tables as from scratch"


def test_near_pairs_hold_every_crossing():
    """The pairs that the lips' check takes from the device hold every edge and triangle that cross, or that cross
    after every vertex has moved by up to half the slack; each once, none that share a vertex; also when the array
    is too short at first."""
    rng = np.random.default_rng(5)
    slack = 0.01
    centre = rng.uniform(0.0, 0.3, (300, 1, 3))
    x = (centre + rng.uniform(-0.05, 0.05, (300, 3, 3))).reshape(-1, 3).astype(np.float32)
    faces = np.arange(900, dtype=np.int32).reshape(-1, 3)
    faces[1::7, 0] = faces[::7, 0][:len(faces[1::7])]  # some triangles share a vertex
    tris, edges = faces[:20], faces[20:40, :2]
    parts = np.concatenate((np.column_stack((edges, np.full(20, -1))), tris))
    got = T.near_pairs(x, faces, parts, slack, capacity=16)
    assert len(got) > 16 and len(np.unique(got, axis=0)) == len(got), len(got)
    got = set(map(tuple, got.tolist()))
    segments = {}  # every pair of a part and a primitive that share no vertex: its segment and its triangle
    for k, part in enumerate(parts.tolist()):
        for f, corner in enumerate(faces.tolist()):
            if part[2] < 0:
                pairs = [(3 * f, part[:2], corner)]
            else:
                pairs = [(3 * f + i, [corner[i], corner[(i + 1) % 3]], part) for i in range(3)]
            for code, segment, triangle in pairs:
                if not set(segment) & set(triangle):
                    segments[k, code] = segment + triangle
    assert got <= set(segments)
    keys, corners = list(segments), np.array(list(segments.values()))
    crossed = 0
    for size in (0.0, 0.25, 0.5):
        for _ in range(4):
            step = rng.normal(size=x.shape)
            moved = x + size * slack * step / np.linalg.norm(step, axis=1, keepdims=True)
            hit = T._crosses(*(moved[corners[:, k]] for k in range(5)))
            missed = [keys[k] for k in np.nonzero(hit)[0] if keys[k] not in got]
            assert not missed, missed[:5]
            crossed += int(hit.sum())
    return f"{len(got)} of {len(segments)} pairs kept; {crossed} crossings, all among them"


def test_a_cut_doubles_every_vertex_it_splits():
    """Every vertex that the cuts split is doubled in the call that cuts them, however many they are: none waits for
    the next call but those whose lips cannot start apart, and the cut edges between doubled vertices are open."""
    side = 41
    rest, faces = _sheet(side)
    v = lambda i, j: j * side + i  # noqa: E731
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    columns = (10, 20, 30)
    edges = [_edge(tearing, v(i, j), v(i, j + 1)) for i in columns for j in range(side - 1)]
    origin, positions = tearing.cut(edges, rest.astype(np.float32))
    assert len(origin) - side * side == len(columns) * side, len(origin) - side * side
    assert not tearing.held and not tearing.waiting and _pieces(tearing.faces, len(tearing.rest)) == 4
    return f"{len(origin) - side * side} vertices doubled by one call, four pieces"


def test_held_vertex_waits_for_motion():
    """A vertex whose lips could not start apart is held; it is not tried again while it and the vertices round it
    stay where they were, and it is when one of them moves by more than the lips' gap."""
    side = 9
    rest, faces = _sheet(side)
    v = lambda i, j: j * side + i  # noqa: E731
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    opened, calls = T.open_lips, []

    def shut_once(positions, faces, old_faces, origin, gap=T.LIP_GAP):
        moved, shut = opened(positions, faces, old_faces, origin, gap)
        calls.append(len(calls))
        return (moved, shut | {v(4, 4)}) if len(calls) == 1 else (moved, shut)

    positions = rest.astype(np.float32)
    T.open_lips = shut_once
    try:
        torn = tearing.cut([_edge(tearing, v(4, 3), v(4, 4)), _edge(tearing, v(4, 4), v(4, 5))], positions)
        assert torn is None and tearing.held == {v(4, 4)}, (torn, tearing.held)
        assert tearing.cut([], positions) is None and len(calls) == 1, calls  # nothing moved: not tried
        moved = positions.copy()
        moved[v(5, 4), 1] += 2.0 * T.LIP_GAP
        torn = tearing.cut([], moved)
    finally:
        T.open_lips = opened
    assert torn is not None and len(torn[0]) == side * side + 1 and not tearing.held, (torn, tearing.held)
    return f"held, not tried while still, doubled once a neighbour moved ({len(calls)} lips' checks)"


def test_no_cut_beside_a_held_vertex():
    """An edge with a triangle at a held vertex is not cut while that vertex is held (it is found again, and cut
    once the vertex is doubled): cuts round a vertex that cannot open would free the triangles between them."""
    side = 9
    rest, faces = _sheet(side)
    v = lambda i, j: j * side + i  # noqa: E731
    tearing = T.Tearing(rest, faces, 2.0, device=DEVICE)
    opened, calls = T.open_lips, []

    def shut_once(positions, faces, old_faces, origin, gap=T.LIP_GAP):
        moved, shut = opened(positions, faces, old_faces, origin, gap)
        calls.append(len(calls))
        return (moved, shut | {v(4, 4)}) if len(calls) == 1 else (moved, shut)

    positions = rest.astype(np.float32)
    T.open_lips = shut_once
    try:
        torn = tearing.cut([_edge(tearing, v(4, 3), v(4, 4)), _edge(tearing, v(4, 4), v(4, 5))], positions)
        assert torn is None and tearing.held == {v(4, 4)}, (torn, tearing.held)
        beside = _edge(tearing, v(4, 4), v(5, 4))  # an edge at the held vertex
        assert tearing.cut([beside], positions) is None and not tearing._cut[beside]
        moved = positions.copy()
        moved[v(5, 4), 1] += 2.0 * T.LIP_GAP
        torn = tearing.cut([], moved)  # the vertex opens
        assert torn is not None and not tearing.held, (torn, tearing.held)
        positions = torn[1]
        ends = tearing.root[np.sort(tearing.sides[:, 0, :2], axis=1)]
        beside = int(np.nonzero((np.sort(ends, axis=1) == [v(4, 4), v(5, 4)]).all(axis=1))[0][0])  # it, or a copy's
        torn = tearing.cut([beside], positions)
    finally:
        T.open_lips = opened
    assert torn is not None and not tearing.held
    return f"the edge beside the held vertex waited, and was cut after it opened ({len(calls)} lips' checks)"


def test_lips_check_round_the_groups_is_exact():
    """The lips' check tests only the pairs near the copies that the device gives it: its moves and its shut
    vertices are those it finds with every pair of the mesh, also where another layer of cloth lies on the lips
    (two crumpled layers 3 micrometres apart, vertices doubled in one corner of the lower one)."""
    rng = np.random.default_rng(3)
    side = 15
    flat, faces = grid_mesh(side, side, 0.01)
    flat, faces = np.asarray(flat, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    n = len(flat)
    flat[:, 1] += rng.uniform(-2.0e-5, 2.0e-5, n)
    positions = np.concatenate((flat, flat + [0.002, 3.0e-6, 0.0013])).astype(np.float32)
    faces = np.concatenate((faces, faces + n))
    _, pairs = T.shared_edges(faces, 2 * n)
    at = {}
    for f, g in pairs.tolist():
        for v in set(faces[f].tolist()) & set(faces[g].tolist()):
            at.setdefault(v, []).append((f, g))
    corner = [v for v, edges in at.items() if len(edges) == 6 and v % side < side // 2 and v < n // 2]
    cut = set()
    for v in rng.choice(corner, 12, replace=False).tolist():
        cut |= {at[v][k] for k in rng.choice(6, 2, replace=False).tolist()}
    ends = {v for f, g in cut for v in set(faces[f].tolist()) & set(faces[g].tolist())}
    split = T.splits(faces, cut, ends, _fans(faces, ends))
    new_faces, origin, _ = T.double(faces, 2 * n, cut, split, set(split))
    moved, shut = T.open_lips(positions[origin], new_faces, faces, origin)
    near = T.near_pairs
    T.near_pairs = lambda positions, faces, parts, slack: near(positions, faces, parts, 1.0)  # farther than the mesh
    try:
        every_moved, every_shut = T.open_lips(positions[origin], new_faces, faces, origin)
    finally:
        T.near_pairs = near
    assert np.array_equal(moved, every_moved) and shut == every_shut, (sorted(shut), sorted(every_shut))
    assert shut and len(shut) < len(split), (len(shut), len(split))
    return f"{len(split)} vertices doubled, {len(shut)} of them shut, the same with every pair"


if __name__ == "__main__":
    main(globals())
