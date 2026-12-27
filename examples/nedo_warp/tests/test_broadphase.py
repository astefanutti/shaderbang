# SPDX-License-Identifier: Apache-2.0
"""Tests of the VT / EE broadphase against an independent numpy float64 brute force.

Run from the ``examples`` directory:
``WARP_CACHE_PATH=... python nedo_warp/tests/test_broadphase.py`` (or with pytest).
``test_timing_demo_size`` is the one heavy run: the 401 x 401 demo sheet.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import warp as wp  # noqa: E402

from nedo_warp.broadphase import BLOCK_DIM, CELL_SCALE, Broadphase  # noqa: E402
from nedo_warp.model import ClothModel, grid_mesh, merge_meshes  # noqa: E402
from nedo_warp.nearby import Nearby  # noqa: E402

TOLERANCE = 1.0e-6
"""Pairs whose float64 distance is within this of the radius may be classified either way: the float32 kernels
decide those by their rounding, which depends on the compiler, and the solver needs nothing of them (see
``test_contract_at_the_radius``)."""

LIMIT = 1.0e4
"""Primitives with a coordinate above this magnitude (or not finite) take no part."""


# ---------------------------------------------------------------------------------------------------------------------
# float64 reference
# ---------------------------------------------------------------------------------------------------------------------


def _point_segment(p, a, b):
    """Distance from points ``p`` to segments ``ab`` (rows), float64; a zero-length segment is its point."""
    ab = b - a
    length_sq = np.einsum("ij,ij->i", ab, ab)
    t = np.where(length_sq > 0.0, np.einsum("ij,ij->i", p - a, ab) / np.where(length_sq > 0.0, length_sq, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def point_triangle_distance(p, a, b, c):
    """Exact distance from points to triangles: the plane foot when it falls inside, else the nearest side."""
    e0, e1 = b - a, c - a
    w = p - a
    g00 = np.einsum("ij,ij->i", e0, e0)
    g01 = np.einsum("ij,ij->i", e0, e1)
    g11 = np.einsum("ij,ij->i", e1, e1)
    r0 = np.einsum("ij,ij->i", e0, w)
    r1 = np.einsum("ij,ij->i", e1, w)
    det = g00 * g11 - g01 * g01
    good = det > 1.0e-30 * np.maximum(g00 * g11, 1.0e-300)
    safe = np.where(good, det, 1.0)
    s = (g11 * r0 - g01 * r1) / safe
    t = (g00 * r1 - g01 * r0) / safe
    inside = good & (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
    foot = a + s[:, None] * e0 + t[:, None] * e1
    plane = np.linalg.norm(p - foot, axis=1)
    sides = np.minimum(np.minimum(_point_segment(p, a, b), _point_segment(p, b, c)), _point_segment(p, c, a))
    return np.where(inside, np.minimum(plane, sides), sides)


def segment_distance(p, q, c, d, epsilon):
    """Exact distance between segments ``pq`` and ``cd`` (rows), float64.

    A segment whose squared length is at most ``epsilon`` is replaced by its first point. Otherwise the minimum is at
    the interior stationary point of the two lines when it lies in both segments, or on the boundary of the
    parameter square, i.e. one of the four endpoint-to-segment distances.
    """
    u, v = q - p, d - c
    a = np.einsum("ij,ij->i", u, u)
    e = np.einsum("ij,ij->i", v, v)
    point1, point2 = a <= epsilon, e <= epsilon
    q = np.where(point1[:, None], p, q)
    d = np.where(point2[:, None], c, d)
    u, v = q - p, d - c
    best = np.minimum(np.minimum(_point_segment(p, c, d), _point_segment(q, c, d)),
                      np.minimum(_point_segment(c, p, q), _point_segment(d, p, q)))
    a = np.einsum("ij,ij->i", u, u)
    e = np.einsum("ij,ij->i", v, v)
    b = np.einsum("ij,ij->i", u, v)
    r = p - c
    f = np.einsum("ij,ij->i", v, r)
    g = np.einsum("ij,ij->i", u, r)
    det = a * e - b * b
    good = (det > 1.0e-12 * np.maximum(a * e, 1.0e-300)) & ~point1 & ~point2
    safe = np.where(good, det, 1.0)
    s = (b * f - g * e) / safe
    t = (a * f - b * g) / safe
    interior = good & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
    gap = (p + s[:, None] * u) - (c + t[:, None] * v)
    return np.where(interior, np.minimum(best, np.linalg.norm(gap, axis=1)), best)


def near_matrix(faces, vertex_count, rings):
    """Dense boolean matrix: ``near[a, b]`` when ``b`` is within ``rings - 1`` edge hops of ``a`` (self included)."""
    faces = np.asarray(faces)
    adjacency = np.zeros((vertex_count, vertex_count), dtype=bool)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        adjacency[faces[:, i], faces[:, j]] = True
        adjacency[faces[:, j], faces[:, i]] = True
    near = np.eye(vertex_count, dtype=bool)
    step = adjacency | np.eye(vertex_count, dtype=bool)
    for _ in range(rings - 1):
        near = (near.astype(np.float32) @ step.astype(np.float32)) > 0.0
    return near


def _valid_rows(points):
    return np.all(np.abs(points) <= LIMIT, axis=-1)


def _box_gap(lo0, hi0, lo1, hi1):
    g = np.maximum(np.maximum(lo0 - hi1, lo1 - hi0), 0.0)
    return np.sqrt(np.einsum("...i,...i->...", g, g))


def reference_pairs(positions, faces, edges, radius, rings, epsilon, band=1.0e-3):
    """All VT and EE pairs (float64 brute force) with their distances, down to ``radius + band``.

    Returns dictionaries ``{(v, f): distance}`` and ``{(e1, e2): distance}`` (``e1 < e2``) of the unfiltered,
    non-incident, valid pairs. The pairs strictly below ``radius`` are the expected detection.
    """
    x = np.asarray(positions, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.asarray(edges, dtype=np.int64)
    near = near_matrix(faces, len(x), rings)
    with np.errstate(invalid="ignore"):
        vertex_ok = _valid_rows(x)
    face_ok = vertex_ok[faces].all(axis=1)
    edge_ok = vertex_ok[edges].all(axis=1)
    cut = radius + band

    vt = {}
    face_ids = np.nonzero(face_ok)[0]
    corners = x[faces[face_ids]]
    face_lo, face_hi = corners.min(axis=1), corners.max(axis=1)
    for v in np.nonzero(vertex_ok)[0]:
        close = face_ids[_box_gap(x[v], x[v], face_lo, face_hi) < cut]
        close = close[~np.any(near[v][faces[close]], axis=1)]
        if not len(close):
            continue
        tri = x[faces[close]]
        dist = point_triangle_distance(np.broadcast_to(x[v], (len(close), 3)), tri[:, 0], tri[:, 1], tri[:, 2])
        for f, dd in zip(close[dist < cut], dist[dist < cut]):
            vt[(int(v), int(f))] = float(dd)

    ee = {}
    edge_ids = np.nonzero(edge_ok)[0]
    ends = x[edges[edge_ids]]
    edge_lo, edge_hi = ends.min(axis=1), ends.max(axis=1)
    for k, e in enumerate(edge_ids):
        later = edge_ids[k + 1:]
        if not len(later):
            continue
        later = later[_box_gap(edge_lo[k], edge_hi[k], edge_lo[k + 1:], edge_hi[k + 1:]) < cut]
        a, b = edges[e]
        c, d = edges[later, 0], edges[later, 1]
        keep = ~(near[a, c] | near[a, d] | near[b, c] | near[b, d])
        later, c, d = later[keep], c[keep], d[keep]
        if not len(later):
            continue
        m = len(later)
        dist = segment_distance(np.broadcast_to(x[a], (m, 3)), np.broadcast_to(x[b], (m, 3)), x[c], x[d], epsilon)
        for e2, dd in zip(later[dist < cut], dist[dist < cut]):
            ee[(int(e), int(e2))] = float(dd)
    return vt, ee


def check_against_reference(broadphase, positions, *, label, tolerance=TOLERANCE, reference=None):
    """Exact set equality with the float64 brute force, up to pairs within ``tolerance`` of the radius.

    ``reference`` may pass the output of :func:`reference_pairs` when the caller already computed it.
    """
    model = broadphase.model
    radius = broadphase.query_radius
    ref_vt, ref_ee = reference if reference is not None else reference_pairs(
        positions, model.faces, model.edges, radius, broadphase.rings, broadphase.edge_epsilon)
    summary = broadphase.summary()
    assert not summary["incomplete"], f"{label}: incomplete detection {summary}"
    coarse = int(broadphase.coarse_start.numpy()[-1])
    assert coarse <= broadphase.coarse_capacity, \
        f"{label}: {coarse} coarse entries, room for {broadphase.coarse_capacity}"
    got_vt, got_ee = broadphase.pairs()
    assert summary["vt"] == len(got_vt) and summary["ee"] == len(got_ee)

    vt_set = set(map(tuple, got_vt.tolist()))
    ee_set = set(map(tuple, got_ee.tolist()))
    assert len(vt_set) == len(got_vt), f"{label}: duplicated VT pairs"
    assert len(ee_set) == len(got_ee), f"{label}: duplicated EE pairs"
    assert np.all(got_ee[:, 0] < got_ee[:, 1]), f"{label}: EE pairs not ordered"

    expected_vt = {k for k, d in ref_vt.items() if d < radius}
    expected_ee = {k for k, d in ref_ee.items() if d < radius}
    for name, got, expected, reference in (("VT", vt_set, expected_vt, ref_vt), ("EE", ee_set, expected_ee, ref_ee)):
        for pair in got ^ expected:
            distance = reference.get(pair, np.inf)
            assert abs(distance - radius) <= tolerance, (
                f"{label}: {name} pair {pair} {'extra' if pair in got else 'missing'}, "
                f"reference distance {distance:.9f}, radius {radius}")
    return len(expected_vt), len(expected_ee)


# ---------------------------------------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------------------------------------

SPACING = 0.015


def flat(n=16, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    """A flat ``n`` x ``n`` grid in the plane y = 0."""
    return grid_mesh(n, n, spacing, origin=origin)


def crumpled(n, seed, amplitude=0.04, noise=0.2):
    """A grid deformed by a smooth random 3-D field strong enough to fold it over itself, plus vertex noise."""
    rng = np.random.default_rng(seed)
    positions, faces = grid_mesh(n, n, SPACING, origin=(-0.5 * (n - 1) * SPACING, 0.0, -0.5 * (n - 1) * SPACING))
    x = positions.astype(np.float64)
    out = x.copy()
    for _ in range(6):
        k = rng.normal(size=3) * 2.0 * np.pi / (6.0 * SPACING)
        direction = rng.normal(size=3)
        out += amplitude * rng.uniform(0.3, 1.0) * np.sin(x @ k + rng.uniform(0, 2 * np.pi))[:, None] * direction
    out += rng.normal(scale=noise * SPACING, size=out.shape)
    return out.astype(np.float32), faces


def folded(n, gap, folds=1):
    """A sheet folded in two (``folds = 1``) or in four (``folds = 2``), layers ``gap`` apart, sharp creases."""
    positions, faces = grid_mesh(n, n, SPACING)
    x = positions.astype(np.float64)
    for level in range(folds):
        axis = 2 if level == 0 else 0
        middle = 0.5 * (x[:, axis].max() + x[:, axis].min())
        top = x[:, axis] > middle + 1.0e-9
        ceiling = x[:, 1].max()
        x[top, axis] = 2.0 * middle - x[top, axis]
        x[top, 1] = 2.0 * ceiling + gap - x[top, 1]
    return x.astype(np.float32), faces


def stacked(n, layers, gap):
    """``layers`` flat sheets ``gap`` apart, each shifted sideways by a fraction of the spacing."""
    meshes = []
    for k in range(layers):
        origin = (0.3 * SPACING * k, gap * k, 0.45 * SPACING * k)
        meshes.append(grid_mesh(n, n, SPACING, origin=origin))
    return merge_meshes(meshes)


def make(positions, faces, radius, **kwargs):
    """Model and broadphase sized for the stress meshes: pair lists for many layers (stacks, folds in four,
    rings = 1) and grid entries for heavily stretched primitives (the random fields stretch some edges 5x)."""
    model = ClothModel(positions, faces)
    kwargs.setdefault("pair_layers", 8.0)
    kwargs.setdefault("entry_capacity", 16 * (model.face_count + model.edge_count))
    broadphase = Broadphase(model, radius, **kwargs)
    return model, broadphase


def run(positions, faces, radius, label, rest=None, **kwargs):
    """Build the model on ``rest`` (default: ``positions``), detect at ``positions`` and compare."""
    model, broadphase = make(positions if rest is None else rest, faces, radius, **kwargs)
    x = wp.array(np.asarray(positions, dtype=np.float32), dtype=wp.vec3, device=model.device)
    broadphase.detect(x)
    return check_against_reference(broadphase, positions, label=label)


# ---------------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------------


def test_segment_distance_matches_reference():
    """The Warp segment distance (port of the release) against the float64 one on random and degenerate cases."""
    from nedo_warp.broadphase import segment_distance_sq

    @wp.kernel
    def distances(p: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3), c: wp.array(dtype=wp.vec3),
                  d: wp.array(dtype=wp.vec3), epsilon: float, out: wp.array(dtype=float)):
        i = wp.tid()
        out[i] = wp.sqrt(segment_distance_sq(p[i], q[i], c[i], d[i], epsilon))

    rng = np.random.default_rng(3)
    m = 4000
    p, q, c, d = (rng.uniform(-0.03, 0.03, size=(m, 3)) for _ in range(4))
    # Parallel, collinear, crossing, and degenerate segments.
    q[:500] = p[:500] + (d[:500] - c[:500]) * rng.uniform(-2, 2, size=(500, 1))
    c[500:700] = p[500:700] + 0.3 * (q[500:700] - p[500:700])
    d[500:700] = p[500:700] + 1.7 * (q[500:700] - p[500:700])
    q[700:900] = p[700:900] + rng.normal(scale=1.0e-3, size=(200, 3))
    d[900:1100] = c[900:1100] + rng.normal(scale=1.0e-3, size=(200, 3))
    q[1100:1200] = p[1100:1200]
    d[1100:1300] = c[1100:1300]
    epsilon = 1.0e-5
    arrays = [wp.array(a.astype(np.float32), dtype=wp.vec3) for a in (p, q, c, d)]
    out = wp.zeros(m, dtype=float)
    wp.launch(distances, dim=m, inputs=[*arrays, epsilon, out])
    x32 = [a.astype(np.float32).astype(np.float64) for a in (p, q, c, d)]
    expected = segment_distance(*x32, epsilon)
    error = np.abs(out.numpy() - expected)
    assert error.max() < 2.0e-7, error.max()


def test_flat_grid():
    positions, faces = flat(20)
    counts = []
    for rings, radius in ((1, 0.018), (2, 0.018), (2, 0.03), (3, 0.035)):
        counts.append(run(positions, faces, radius, f"flat rings={rings} r={radius}", rings=rings))
    assert counts[1] == (0, 0), counts  # rings 2 at 18 mm: no in-plane pair (nearest unfiltered is 21.2 mm away)
    assert counts[0][0] > 0 and counts[0][1] > 0 and counts[2][0] > 0 and counts[2][1] > 0
    return counts


def test_compressed_grid():
    positions, faces = flat(20)
    squeezed = positions * np.array([0.9, 1.0, 0.9], dtype=np.float32)
    counts = []
    for rings in (1, 2):
        counts.append(run(squeezed, faces, 0.02, f"compressed rings={rings}", rest=positions, rings=rings))
    assert counts[1][0] > 0 and counts[1][1] > 0, counts
    return counts


def test_crumpled_grids():
    counts = []
    for seed in range(4):
        positions, faces = crumpled(24, seed)
        rest, _ = grid_mesh(24, 24, SPACING)
        for rings in ((1, 2, 3) if seed == 0 else (1, 2)):
            counts.append(run(positions, faces, 0.02, f"crumpled seed={seed} rings={rings}", rest=rest, rings=rings))
    assert all(c[0] > 0 and c[1] > 0 for c in counts), counts
    return counts


def test_folded_sheets():
    counts = []
    for folds in (1, 2):
        positions, faces = folded(24, 0.005, folds)
        rest, _ = grid_mesh(24, 24, SPACING)
        for rings in (1, 2):
            counts.append(run(positions, faces, 0.018, f"folded x{2 ** folds} rings={rings}", rest=rest, rings=rings))
    assert all(c[0] > 0 and c[1] > 0 for c in counts), counts
    return counts


def test_stacked_sheets():
    positions, faces = stacked(14, 4, 0.006)
    counts = [run(positions, faces, 0.02, f"stacked rings={rings}", rings=rings) for rings in (1, 2)]
    assert all(c[0] > 0 and c[1] > 0 for c in counts), counts
    return counts


def test_search_along_the_ways():
    """`Broadphase.detect` with ways. Zero ways give the pairs of the plain search. With ways of 0 to 90 mm, one for
    each vertex, the float64 brute force finds no pair nearer than the radius that is not listed, with every vertex
    anywhere on its way (at either end, halfway or at random, each on its own), and the plain search's pairs are all
    listed."""
    radius, checked, listed = 0.02, 0, []
    for seed in range(3):
        positions, faces = crumpled(16, seed)
        rest, _ = grid_mesh(16, 16, SPACING)
        model, broadphase = make(rest, faces, radius, rings=1 + seed % 2, pair_layers=60.0,
                                 entry_capacity=200 * (2 * len(faces) + len(rest)))
        x = wp.array(positions, dtype=wp.vec3, device=model.device)
        broadphase.detect(x, wp.zeros_like(x))
        plain = check_against_reference(broadphase, positions, label=f"zero ways seed={seed}")
        rng = np.random.default_rng(100 + seed)
        size = rng.choice([0.0, 0.002, 0.01, 0.03], size=(len(positions), 1))
        way = np.clip(size * rng.normal(size=positions.shape), -0.05, 0.05).astype(np.float32)
        broadphase.detect(x, wp.array(way, dtype=wp.vec3, device=model.device))
        assert not broadphase.summary()["incomplete"], broadphase.summary()
        got_vt, got_ee = broadphase.pairs()
        vt, ee = set(map(tuple, got_vt.tolist())), set(map(tuple, got_ee.tolist()))
        assert len(vt) == len(got_vt) and len(ee) == len(got_ee), "a pair is listed twice"
        listed.append((plain, (len(vt), len(ee))))
        for k in range(8):
            part = rng.choice([0.0, 0.5, 1.0], size=size.shape) if k % 2 else rng.uniform(size=size.shape)
            there = positions.astype(np.float64) + (0.0 if k == 0 else part) * way.astype(np.float64)
            for got, near in zip((vt, ee), reference_pairs(there, model.faces, model.edges, radius, broadphase.rings,
                                                           broadphase.edge_epsilon, band=0.0)):
                missing = [pair for pair, distance in near.items() if distance < radius - TOLERANCE and pair not in got]
                assert not missing, f"seed={seed}: {len(missing)} pairs come near and are not listed, {missing[:3]}"
                checked += len(near)
    return [f"{checked} near pairs, all listed; (VT, EE) without and with ways {listed}"]


def test_search_for_a_few_vertices():
    """`nearby.Nearby`: after a search along ways, a few vertices ask for new rooms five times over (another place,
    another way), each time into the same lists. After each, no pair is listed twice, and the float64 brute force finds
    no pair nearer than the radius that is not listed, with every vertex anywhere on its own way; the same search run
    from a graph gives the same lists; and more vertices than it takes set ``much``."""
    radius, checked, added = 0.02, 0, 0
    for seed in range(3):
        positions, faces = crumpled(16, seed)
        rest, _ = grid_mesh(16, 16, SPACING)
        model, broadphase = make(rest, faces, radius, rings=1 + seed % 2, pair_layers=60.0,
                                 entry_capacity=200 * (2 * len(faces) + len(rest)))
        few, d, n = Nearby(broadphase), model.device, len(positions)
        rng = np.random.default_rng(200 + seed)

        def vectors(a):
            return wp.array(np.asarray(a, dtype=np.float32), dtype=wp.vec3, device=d)

        def ways():
            size = rng.choice([0.0, 0.002, 0.01, 0.03], size=(n, 1))
            return np.clip(size * rng.normal(size=(n, 3)), -0.05, 0.05)

        anchor, way = vectors(positions), vectors(ways())
        broadphase.detect(anchor, way)
        first = sum(len(pairs) for pairs in broadphase.pairs())
        starved, refresh = wp.zeros(1, dtype=wp.int32, device=d), wp.ones(1, dtype=wp.int32, device=d)
        there, planned = vectors(positions), vectors(positions)
        with wp.ScopedCapture(device=d) as capture:
            few.search(there, planned, anchor, way, starved, refresh)
        for turn in range(5):
            asks = (rng.uniform(size=n) < rng.choice([1.0 / n, 0.02, 0.1])).astype(np.int32)
            asks[rng.integers(n)] = 1
            before = [wp.clone(a) for a in (anchor, way)]
            counts = wp.clone(broadphase.pair_counts)
            there.assign(vectors(anchor.numpy() + rng.normal(size=(n, 3)) * 0.01))
            planned.assign(vectors(ways()))
            few.asks.assign(asks)
            few.search(there, planned, anchor, way, starved, refresh)
            assert int(few.much.numpy()[0]) == 0 and int(refresh.numpy()[0]) == 0
            assert not broadphase.summary()["incomplete"], broadphase.summary()
            lists = [set(map(tuple, pairs.tolist())) for pairs in broadphase.pairs()]
            assert [len(a) for a in lists] == broadphase.pair_counts.numpy().tolist(), "a pair is listed twice"
            assert np.array_equal((anchor.numpy() != before[0].numpy()).any(axis=1), asks != 0)
            for array, old in zip((anchor, way, broadphase.pair_counts), before + [counts]):
                wp.copy(array, old)
            refresh.fill_(1)
            wp.capture_launch(capture.graph)
            assert lists == [set(map(tuple, pairs.tolist())) for pairs in broadphase.pairs()], "not the graph's lists"
            x, w = anchor.numpy().astype(np.float64), way.numpy().astype(np.float64)
            for k in range(4):
                part = rng.choice([0.0, 0.5, 1.0], size=(n, 1)) if k % 2 else rng.uniform(size=(n, 1))
                for got, near in zip(lists, reference_pairs(x + part * w, model.faces, model.edges, radius,
                                                            broadphase.rings, broadphase.edge_epsilon, band=0.0)):
                    missing = [pair for pair, gap in near.items() if gap < radius - TOLERANCE and pair not in got]
                    assert not missing, f"seed={seed}: {len(missing)} pairs come near and are not listed, {missing[:3]}"
                    checked += len(near)
        added += sum(len(pairs) for pairs in lists) - first
        few.vertices = few.vertices[:3]
        few.asks.fill_(1)
        few.search(there, planned, anchor, way, starved, refresh)
        assert int(few.much.numpy()[0]) == 1
    assert added > 0
    return [f"{checked} near pairs, all listed; {added} pairs added to the lists"]


def test_both_searches_in_a_graph():
    """A search along the ways and a plain one recorded in the same graph, as in a time step, each on its own lists:
    both lists are those of the searches launched one by one. (Two kernels of the same name in a graph of Warp's CPU
    device run as one of them.)"""
    rest, faces = grid_mesh(16, 16, SPACING)
    model, along = make(rest, faces, 0.02, rings=1)
    _, plain = make(rest, faces, 0.02, rings=1)
    x = wp.array(rest, dtype=wp.vec3, device=model.device)
    way = np.zeros_like(rest)
    way[:len(rest) // 2, 0] = 0.06
    way = wp.array(way, dtype=wp.vec3, device=model.device)

    def lists():
        return [np.sort(pairs[:, 0].astype(np.int64) << 32 | pairs[:, 1])
                for search in (along, plain) for pairs in search.pairs()]

    along.detect(x, way)
    plain.detect(x)
    expected = lists()
    assert len(expected[0]) > len(expected[2]) and len(expected[1]) > len(expected[3])
    with wp.ScopedCapture(device=model.device) as capture:
        along.detect(x, way)
        plain.detect(x)
    along.detect(x)
    wp.capture_launch(capture.graph)
    for name, got, want in zip(("VT along", "EE along", "VT", "EE"), lists(), expected):
        assert np.array_equal(got, want), f"{name}: {len(got)} pairs from the graph, {len(want)} launched"
    counts = [len(pairs) for pairs in expected]
    return [f"(VT, EE) along the ways {counts[:2]}, plain {counts[2:]}"]


def test_shifted_coordinates():
    """Demo-like coordinates (metres away from the origin) on a crumpled sheet."""
    positions, faces = crumpled(20, 11)
    positions = positions + np.array([2.6, 1.9, -2.7], dtype=np.float32)
    rest, _ = grid_mesh(20, 20, SPACING)
    return run(positions, faces, 0.02, "shifted", rest=rest)


def test_stretched_primitives():
    """One vertex pulled far away and one pulled across the sheet: long primitives are listed, nothing is missed."""
    positions, faces = folded(20, 0.004)
    rest, _ = grid_mesh(20, 20, SPACING)
    pulled = positions.copy()
    pulled[7 * 20 + 9] = (25.0, -13.0, 40.0)  # far away: six huge faces, six huge edges
    pulled[3 * 20 + 3] = pulled[15 * 20 + 16] + np.array([0.004, 0.003, 0.0], dtype=np.float32)  # across the sheet
    model, broadphase = make(rest, faces, 0.018)
    broadphase.detect(wp.array(pulled, dtype=wp.vec3))
    oversized = broadphase.summary()["oversized"]
    assert oversized[0] >= 6 and oversized[1] >= 6, oversized
    check_against_reference(broadphase, pulled, label="stretched")
    # The cells keep their rest size: the far vertex did not enlarge them.
    assert broadphase.cell_size < 0.05 * CELL_SCALE
    # The same with a long primitive that still fits the grid (spans max_span cells).
    pulled2 = positions.copy()
    pulled2[7 * 20 + 9] += np.array([0.0, 0.05, 0.03], dtype=np.float32) * CELL_SCALE
    broadphase.detect(wp.array(pulled2, dtype=wp.vec3))
    check_against_reference(broadphase, pulled2, label="stretched (grid)")
    return oversized


def test_grid_parameters():
    """Exact whatever the grid: a 4-bucket table (every cell aliased), a multi-block prefix sum, small and large
    cells, and a grid that sends most primitives to the oversized list."""
    positions, faces = crumpled(20, 31)
    rest, _ = grid_mesh(20, 20, SPACING)
    counts = []
    for kwargs in ({"table_size": 4}, {"table_size": 1 << 13}, {"cell_size": 0.012}, {"cell_size": 0.1},
                   {"max_span": 1}):
        counts.append(run(positions, faces, 0.02, f"grid {kwargs}", rest=rest, **kwargs))
    assert len(set(counts)) == 1, counts
    return counts[0]


def test_non_finite_vertex():
    positions, faces = folded(18, 0.004)
    rest, _ = grid_mesh(18, 18, SPACING)
    bad = positions.copy()
    bad[5 * 18 + 5] = (np.nan, 0.0, 0.0)
    bad[9 * 18 + 12] = (0.0, np.inf, 0.0)
    bad[2 * 18 + 14] = (0.0, 0.0, 2.0e4)
    model, broadphase = make(rest, faces, 0.018)
    broadphase.detect(wp.array(bad, dtype=wp.vec3))
    counts = check_against_reference(broadphase, bad, label="non-finite")
    vt, ee = broadphase.pairs()
    skipped = {5 * 18 + 5, 9 * 18 + 12, 2 * 18 + 14}
    assert not skipped & set(vt[:, 0].tolist())
    assert not skipped & set(model.faces[vt[:, 1]].ravel().tolist())
    assert not skipped & set(model.edges[ee.ravel()].ravel().tolist())
    return counts


def test_degenerate_primitives():
    """Edges shorter than sqrt(edge_epsilon) count as their first vertex; collapsed triangles still work."""
    positions, faces = crumpled(16, 5, amplitude=0.02)
    rest, _ = grid_mesh(16, 16, SPACING)
    x = positions.copy()
    rng = np.random.default_rng(1)
    for v in rng.choice(len(x) - 17, size=40, replace=False):
        step = rng.normal(size=3)
        x[v + 1] = x[v] + 2.8e-3 * step / np.linalg.norm(step)  # squared length 7.8e-6 < 1e-5
    x[40] = x[41]  # a zero-length edge and collapsed triangles
    found = []
    for epsilon in (1.0e-5, 0.0):
        model, broadphase = make(rest, faces, 0.02, edge_epsilon=epsilon)
        broadphase.detect(wp.array(x, dtype=wp.vec3))
        check_against_reference(broadphase, x, label=f"degenerate eps={epsilon}")
        found.append(set(map(tuple, broadphase.pairs()[1].tolist())))
    assert found[0] != found[1], "the short edges should change the EE set"
    return len(found[0]), len(found[1]), len(found[0] ^ found[1])


def test_short_edge_within_the_radius():
    """A short edge is measured as a segment by default: an edge of 3.1 mm and one 15.2 mm from it (18.0 mm from its
    first vertex) are a pair at a radius of 18 mm, which DAT's ball (15.3 mm of approach) needs. With the release's
    edge_epsilon (1e-5: edges up to 3.16 mm are their first vertex) the pair is missing."""
    mm = 1.0e-3
    bx, by = 16.5 * mm, 7.25 * mm
    rest = np.array([[0.0, 0.0, 0.0], [3.1 * mm, 0.0, 0.0], [1.55 * mm, -30 * mm, 0.0],
                     [bx, by, -30 * mm], [bx, by, 30 * mm], [bx + 30 * mm, by, 0.0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    model = ClothModel(rest, faces)
    short = int(np.flatnonzero((model.edges[:, 0] == 0) & (model.edges[:, 1] == 1))[0])
    other = int(np.flatnonzero((model.edges[:, 0] == 3) & (model.edges[:, 1] == 4))[0])
    listed = []
    for kwargs in ({}, {"edge_epsilon": 1.0e-5}):
        broadphase = Broadphase(model, 0.018, rings=1, **kwargs)
        broadphase.detect(wp.array(rest, dtype=wp.vec3))
        check_against_reference(broadphase, rest, label=f"short edge {kwargs}")
        listed.append((min(short, other), max(short, other)) in set(map(tuple, broadphase.pairs()[1].tolist())))
    assert listed == [True, False], listed
    return listed


def test_short_edge_pair_holds_under_dat():
    """What the missing pair costs: two triangles, an edge of 3.1 mm of one 15.26 mm from an edge of the other (18.2
    mm from its first vertex), each triangle sent 7.633 mm at the other, inside DAT's ball of 7.65 mm (no vertex
    reaches it, so no new search). Eight projections with the slide, as the predictor's hops make them: with the
    default search the two stay apart; with the release's edge_epsilon (1e-5) the short edge goes through the other
    triangle (the vertex-triangle pairs of its far vertex alone do not hold it)."""
    from nedo_warp import dat, diagnostics
    mm = 1.0e-3
    start = np.array([[18.2, 1.1, 0.1], [15.26, 0.0, 0.0], [18.7, -13.0, -13.1],
                      [0.0, 0.0, -0.4], [0.0, 0.0, 14.8], [14.7, 27.8, 5.3]]) * mm
    step = np.zeros_like(start)
    step[:3, 0], step[3:, 0] = -7.633 * mm, 7.633 * mm
    model = ClothModel(start, np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32))
    origin = wp.array(start, dtype=wp.vec3)
    proposed = wp.array(start + step, dtype=wp.vec3)
    crossed = []
    for kwargs in ({}, {"edge_epsilon": 1.0e-5}):
        broadphase = Broadphase(model, 0.018, rings=1, **kwargs)
        broadphase.detect(origin)
        projection = dat.DAT(model, query_radius=0.018, gamma=0.85, slide=True)
        positions = wp.clone(origin)
        for _ in range(8):
            projection.project(proposed, positions, origin, broadphase, positions)
            assert int(projection.refresh.numpy()[0]) == 0
        crossed.append(len(diagnostics.find_intersections(positions.numpy(), model)) > 0)
    assert crossed == [False, True], crossed
    return crossed


def test_overflow_is_counted():
    """count > capacity: the counts stay exact, the stored pairs are valid, the flag rises; other drops counted."""
    positions, faces = folded(20, 0.004)
    rest, _ = grid_mesh(20, 20, SPACING)
    model, full = make(rest, faces, 0.018)
    x = wp.array(positions, dtype=wp.vec3)
    full.detect(x)
    total_vt, total_ee = full.summary()["vt"], full.summary()["ee"]
    all_vt, all_ee = (set(map(tuple, a.tolist())) for a in full.pairs())

    small = Broadphase(model, 0.018, vt_capacity=total_vt // 3, ee_capacity=total_ee // 4)
    small.detect(x)
    s = small.summary()
    assert (s["vt"], s["ee"]) == (total_vt, total_ee), s
    assert s["incomplete"]
    vt, ee = small.pairs()
    assert len(vt) == total_vt // 3 and len(ee) == total_ee // 4
    assert set(map(tuple, vt.tolist())) <= all_vt and set(map(tuple, ee.tolist())) <= all_ee
    assert len(set(map(tuple, ee.tolist()))) == len(ee)

    for kwargs, slot in (({"entry_capacity": 500}, 1), ({"oversized_capacity": 2, "max_span": 1}, 2)):
        limited = Broadphase(model, 0.018, **kwargs)
        limited.detect(x)
        s = limited.summary()
        assert s["incomplete"] and s["overflow"][slot] > 0, (kwargs, s)
        vt, ee = limited.pairs()
        assert set(map(tuple, vt.tolist())) <= all_vt and set(map(tuple, ee.tolist())) <= all_ee

    empty = Broadphase(model, 0.018)
    empty.detect(wp.array(rest, dtype=wp.vec3))
    s = empty.summary()
    assert s["vt"] == 0 and s["ee"] == 0 and not s["incomplete"]
    return total_vt, total_ee


def test_graph_capture_replay():
    """The whole detection captured once, replayed on different positions."""
    n = 22
    rest, faces = grid_mesh(n, n, SPACING)
    model = ClothModel(rest, faces)
    broadphase = Broadphase(model, 0.02, pair_layers=8.0, entry_capacity=16 * (model.face_count + model.edge_count))
    x = wp.zeros(model.vertex_count, dtype=wp.vec3)
    x.assign(rest)
    broadphase.detect(x)  # compile and warm up outside the capture
    with wp.ScopedCapture() as capture:
        broadphase.detect(x)
    states = [folded(n, 0.005)[0], crumpled(n, 21)[0], folded(n, 0.003, 2)[0], rest, crumpled(n, 22)[0]]
    counts = []
    for k, state in enumerate(states):
        x.assign(state)
        wp.capture_launch(capture.graph)
        counts.append(check_against_reference(broadphase, state, label=f"graph replay {k}"))
    assert counts[3] == (0, 0) and counts[0][0] > 0
    return counts


# ---------------------------------------------------------------------------------------------------------------------
# Adversarial cases (review): near-parallel edges, exact thresholds, the coordinate limit, collapsed and oversized
# states, high valence, bad constructor arguments, graph replays through degenerate states.
# ---------------------------------------------------------------------------------------------------------------------


def _near_parallel_segments(rng, m, length, spread):
    """``m`` pairs of segments of ``length`` at angles 1e-7 to 1e-2, offset 18 mm, centred within ``spread``."""
    p = rng.uniform(-spread, spread, (m, 3))
    u = rng.normal(size=(m, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    q = p + length * u
    side = rng.normal(size=(m, 3))
    side -= np.einsum("ij,ij->i", side, u)[:, None] * u
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    v = u + 10.0 ** rng.uniform(-7, -2, (m, 1)) * rng.normal(size=(m, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c = p + rng.uniform(-0.5, 0.5, (m, 1)) * length * u + 0.018 * side
    d = c + length * v
    return [a.astype(np.float32) for a in (p, q, c, d)]


def test_segment_distance_near_parallel():
    """Nearly parallel segments (angles 1e-7 to 1e-2), 15 mm, 0.3 m and 1 m long, at coordinates up to 3 m.

    The plain Ericson formula (and the release's float32 one) overestimated these by up to ``length * 3e-4``
    (5.6e-6 m for 15 mm edges, 4e-4 m for 1 m edges): pairs just inside the radius were lost. Checked: the distance
    (15 mm and 0.3 m: within 1e-6 of float64), the gated decision used by the query against the float64 one at 18 mm,
    and the bound the gate relies on (Ericson's overestimate below ``_PARALLEL_SLACK`` times the longer length).
    """
    from nedo_warp.broadphase import _PARALLEL_SLACK, _ericson, _segments_within, segment_distance_sq

    @wp.kernel
    def evaluate(p: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3), c: wp.array(dtype=wp.vec3),
                 d: wp.array(dtype=wp.vec3), epsilon: float, radius: float, distance: wp.array(dtype=float),
                 plain: wp.array(dtype=float), loose: wp.array(dtype=int), within: wp.array(dtype=int)):
        i = wp.tid()
        distance[i] = wp.sqrt(segment_distance_sq(p[i], q[i], c[i], d[i], epsilon))
        value, is_loose = _ericson(p[i], q[i], c[i], d[i], epsilon)
        plain[i] = wp.sqrt(value)
        loose[i] = int(is_loose)
        within[i] = int(_segments_within(p[i], q[i], c[i], d[i], epsilon, radius, radius * radius))

    rng = np.random.default_rng(5)
    radius = 0.018
    worst, plain_worst = [], []
    for length in (0.015, 0.3, 1.0):
        x32 = _near_parallel_segments(rng, 50000, length, 3.0)
        m = len(x32[0])
        distance, plain = wp.zeros(m, dtype=float), wp.zeros(m, dtype=float)
        loose, within = wp.zeros(m, dtype=int), wp.zeros(m, dtype=int)
        wp.launch(evaluate, dim=m, inputs=[*(wp.array(a, dtype=wp.vec3) for a in x32), 1.0e-5, radius, distance,
                                           plain, loose, within])
        x64 = [a.astype(np.float64) for a in x32]
        expected = segment_distance(*x64, 1.0e-5)
        error = distance.numpy() - expected
        worst.append(float(np.abs(error).max()))
        plain_worst.append(float((plain.numpy() - expected).max()))
        # The gate: a pair that is not "loose" is accurate, a loose one overestimates by less than the slack.
        longest = np.sqrt(np.maximum(np.sum((x64[1] - x64[0]) ** 2, 1), np.sum((x64[3] - x64[2]) ** 2, 1)))
        over = plain.numpy() - expected
        assert np.all(over[loose.numpy() == 0] < 1.0e-6), (length, over[loose.numpy() == 0].max())
        assert np.all(over < _PARALLEL_SLACK * longest), length
        # The decision used by the query is the one of segment_distance_sq.
        decided = within.numpy() == 1
        clear = np.abs(distance.numpy() - radius) > 1.0e-7
        assert np.array_equal(decided[clear], (distance.numpy() < radius)[clear]), length
        if length < 0.5:
            sure = np.abs(expected - radius) > 1.0e-6
            assert np.array_equal(decided[sure], (expected < radius)[sure]), length
    assert worst[0] < 1.0e-6 and worst[1] < 1.0e-6, worst
    return worst, plain_worst


def _strip(nx, nz, origin):
    return grid_mesh(nx, nz, SPACING, origin=origin)


def test_near_parallel_layers_at_threshold():
    """Two 6 m strips at the demo's spacing and height (coordinates up to 3 m). The upper one zigzags with slopes of
    +-3e-4 within 8 micrometres below the radius: tens of thousands of nearly parallel EE pairs (converging in the
    plane of their separation) and VT pairs within micrometres of the radius. The plain Ericson formula missed 126
    EE pairs up to 3.9e-6 m inside the radius here."""
    radius = 0.018
    lower, faces = _strip(401, 5, (-3.0, 2.2, -0.03))
    upper = lower.astype(np.float64).copy()
    slope, amplitude = 3.0e-4, 5.0e-6
    phase = np.mod(upper[:, 0] * slope / (4.0 * amplitude), 1.0)
    upper[:, 1] += radius - 3.0e-6 + amplitude * (4.0 * np.abs(phase - 0.5) - 1.0)  # triangle wave
    positions, faces = merge_meshes(((lower, faces), (upper.astype(np.float32), faces)))
    model, broadphase = make(positions, faces, radius, rings=2, pair_layers=2.0)
    broadphase.detect(wp.array(positions, dtype=wp.vec3))
    reference = reference_pairs(positions, model.faces, model.edges, radius, 2, broadphase.edge_epsilon)
    counts = check_against_reference(broadphase, positions, label="near-parallel layers", reference=reference)
    # The band where the plain Ericson formula failed (1 to 6 micrometres inside the radius) is populated.
    band = sum(1 for d in reference[1].values() if radius - 6.0e-6 < d < radius - 1.0e-6)
    assert band > 50, band
    return counts, band


def test_exact_threshold():
    """Two horizontal layers exactly ``r`` apart (``r`` and the gap are powers of two, so a vertical distance is exact
    in float32): no cross-layer pair; one ulp closer: every one directly across the gap. Compared with no tolerance.
    """
    radius = 2.0 ** -6
    base, faces = flat(12)
    counts = []
    for gap in (radius, radius - 2.0 ** -30):
        top = base.copy()
        top[:, 0] += np.float32(2.0 ** -8)
        top[:, 2] += np.float32(2.0 ** -7)
        top[:, 1] = np.float32(gap)
        positions, all_faces = merge_meshes(((base, faces), (top, faces)))
        for rings in (1, 2):
            model, broadphase = make(positions, all_faces, radius, rings=rings)
            broadphase.detect(wp.array(positions, dtype=wp.vec3))
            check_against_reference(broadphase, positions, label=f"gap {gap!r} rings={rings}", tolerance=0.0)
            s = broadphase.summary()
            counts.append((s["vt"], s["ee"]))
    # rings = 2 filters every in-sheet pair at this radius. At gap == r nothing may be listed (the tolerance 0 above
    # still lets a pair at exactly r through, this does not); one ulp closer every pair across the gap is.
    assert counts[1] == (0, 0) and counts[3][0] > 0 and counts[3][1] > 0, counts
    return counts


def _placed(x, turned=True):
    """Points turned by (0.3, 0.7, 1.1) rad about x, y and z (unless not ``turned``) and moved to demo-like
    coordinates (up to about 4 m from the origin), in float32: every distance is then rounded as in the demo."""
    (cx, sx), (cy, sy), (cz, sz) = ((np.cos(a), np.sin(a)) for a in (0.3, 0.7, 1.1))
    rotation = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])) if turned else np.eye(3)
    return (np.asarray(x, dtype=np.float64) @ rotation.T + np.array([2.6, 2.2, -2.7])).astype(np.float32)


def _wedge_scenes(radius, n=41, spacing=0.03, span=4.0e-4):
    """Scenes whose pair distances run continuously through the radius, at the demo's spacing and coordinates.

    A sheet of ``n`` x ``n`` vertices lies over a second layer, shifted sideways off its vertices and tilted so that
    the gap between them goes from ``radius - span / 2`` to ``radius + span / 2`` across the sheet: thousands of VT
    and EE pairs lie within a few hundred micrometres of the radius, on both sides, at every distance. The second
    layer is the same sheet ("two layers", every primitive in the grid) or a grid stretched to 8 x ``CELL_SCALE``
    times its rest spacing ("stretched under a layer", every one of its primitives on the oversized list). Both are
    then turned and moved (:func:`_placed`). The two layers are also only moved ("two layers, axis-aligned"): their
    gaps then run along y, where a box test that falls short of the radius would lose pairs. Yields
    ``(label, rest, faces, positions)``; the models are built on the rest grids, so the cells keep the demo's size.
    """
    half = 0.5 * (n - 1) * spacing
    sheet, faces = grid_mesh(n, n, spacing, origin=(-half, 0.0, -half))
    top = sheet.astype(np.float64) + np.array([0.37 * spacing, 0.0, 0.61 * spacing])
    # Along x the gap climbs by span over the sheet, along z by one row's share of it: no two vertices at one gap.
    top[:, 1] = radius + span * (top[:, 0] + top[:, 2] / n) / (2.0 * half)
    m = 9
    grid, grid_faces = grid_mesh(m, m, spacing, origin=(-0.5 * (m - 1) * spacing, 0.0, -0.5 * (m - 1) * spacing))
    for label, (below, below_faces), stretch, turned in (
            ("two layers", (sheet, faces), 1.0, True),
            ("two layers, axis-aligned", (sheet, faces), 1.0, False),
            ("stretched under a layer", (grid, grid_faces), 8.0 * CELL_SCALE, True)):
        rest, all_faces = merge_meshes(((below, below_faces), (sheet, faces)))
        x = np.concatenate((below.astype(np.float64) * stretch, top))
        yield label, rest, all_faces, _placed(x, turned)


def test_contract_at_the_radius(band=TOLERANCE):
    """What the solver needs of the pair lists, on any GPU and compiler: every pair whose float64 distance is below
    ``radius - band`` is listed, no pair at ``radius + band`` or farther is, and each listed pair once.

    Why a band, and why this one. A vertex moves at most the ball radius ``gamma * radius / 2`` from where it was at
    the last search, so two primitives that were not listed (at least ``radius`` apart) stay at least
    ``(1 - gamma) * radius`` apart until the next search: 2.7 mm in the demo (radius 18 mm, gamma 0.85), more than
    its contact radius (2 mm). A pair within 0.7 mm of the radius can therefore carry no contact force before the
    next search, and cannot meet; listed, it can only shorten a step, never let one cross. Whether the float32 kernels
    list a pair within a few roundings of the radius depends on how the compiler builds them (register cap, the
    order of a sum, the target GPU): on an RTX 5090 such pairs lay within 14 nm of 18 mm. ``band`` (1 micrometre,
    the tolerance of every other test here) is far above that rounding and far below the 0.7 mm that would matter.
    The demo keeps its contact radius at or below ``(1 - gamma) * radius`` (``Cloth._attach``), and from
    ``--resolution 271`` up it is equal to it: there a pair missed inside the band could come at most the band
    (1 micrometre) inside the contact radius before the next search, a load of at most stiffness x band^2 / contact
    radius (5e-7 N at ``--resolution 271`` with the solver's stiffness of 1000 N/m).

    Checked on three scenes whose distances run continuously through the radius (:func:`_wedge_scenes`), one through
    the oversized list and one with its gaps along an axis, with the device's own kernels: the set against the
    float64 brute force up to ``band``; that both sides of the band hold pairs (the scene decides something); and the
    lists sized exactly to the counts, then one entry short (the counts stay exact, the flag rises, the stored pairs
    are true pairs, none twice).
    """
    radius = 0.018
    results = []
    for label, rest, faces, positions in _wedge_scenes(radius):
        model, broadphase = make(rest, faces, radius, rings=1)
        x = wp.array(positions, dtype=wp.vec3, device=model.device)
        broadphase.detect(x)
        reference = reference_pairs(positions, model.faces, model.edges, radius, 1, broadphase.edge_epsilon,
                                    band=1.0e-3)
        counts = check_against_reference(broadphase, positions, label=label, tolerance=band, reference=reference)
        oversized = broadphase.summary()["oversized"]
        assert (min(oversized) > 0) == label.startswith("stretched"), (label, oversized)
        # Both sides of the band are populated, at every scale down to a few bands.
        for kind, ref in (("VT", reference[0]), ("EE", reference[1])):
            distance = np.array(list(ref.values()))
            for width in (3.0, 30.0, 300.0):
                inside = int(np.sum((distance < radius - band) & (distance >= radius - width * band)))
                outside = int(np.sum((distance >= radius + band) & (distance < radius + width * band)))
                assert inside > 0 and outside > 0, (label, kind, width, inside, outside)
        # Lists exactly full, then one entry short (VT, EE, both).
        full = broadphase.summary()
        all_vt, all_ee = (set(map(tuple, a.tolist())) for a in broadphase.pairs())
        for short_vt, short_ee in ((0, 0), (1, 0), (0, 1), (1, 1)):
            sized = Broadphase(model, radius, rings=1, vt_capacity=full["vt"] - short_vt,
                               ee_capacity=full["ee"] - short_ee, entry_capacity=broadphase.entry_capacity)
            sized.detect(x)
            s = sized.summary()
            assert (s["vt"], s["ee"]) == (full["vt"], full["ee"]), (label, short_vt, short_ee, s, full)
            assert s["incomplete"] == bool(short_vt or short_ee), (label, short_vt, short_ee, s)
            vt, ee = sized.pairs()
            assert len(vt) == full["vt"] - short_vt and len(ee) == full["ee"] - short_ee
            vt_set, ee_set = set(map(tuple, vt.tolist())), set(map(tuple, ee.tolist()))
            assert len(vt_set) == len(vt) and len(ee_set) == len(ee), (label, "pairs listed twice")
            assert vt_set <= all_vt and ee_set <= all_ee, (label, "stored pairs that are not pairs")
        distance = np.concatenate([np.array(list(r.values())) for r in reference])
        near = int(np.sum(np.abs(distance - radius) < band))
        results.append(f"{label}: {counts[0]} VT and {counts[1]} EE pairs, {near} within the band, "
                       f"oversized {oversized}")
    return results


def _stacked_pair(origin, n=3, spacing=2.0 ** -6, gap=2.0 ** -7):
    """Two n x n grids ``gap`` apart, with float32-exact coordinates near ``origin``."""
    lower = grid_mesh(n, n, spacing, origin=origin)
    upper = grid_mesh(n, n, spacing, origin=(origin[0], origin[1] + gap, origin[2]))
    return merge_meshes((lower, upper))


def test_coordinate_limit():
    """Components with a coordinate exactly 1e4 in magnitude take part; one float32 ulp beyond, they are skipped."""
    ulp = 2.0 ** -10  # float32 spacing just above 1e4
    span = 2.0 * 2.0 ** -6
    origins = [(1.0e4 - span, 0.0, 0.0), (-1.0e4, 0.0, 0.0),  # kept: the extreme coordinate is exactly +-1e4
               (1.0e4 - span + ulp, 0.0, 0.0), (-1.0e4 - ulp, 0.0, 0.0)]  # skipped
    pieces = [_stacked_pair(o) for o in origins] + [folded(10, 0.004)]
    positions, faces = merge_meshes(pieces)
    coordinate = np.abs(positions.astype(np.float64)).max(axis=1)
    at_limit = set(np.nonzero(coordinate == 1.0e4)[0].tolist())
    beyond = set(np.nonzero(coordinate > 1.0e4)[0].tolist())
    assert len(at_limit) == 12 and len(beyond) == 12  # one 3-vertex column per grid, two grids per piece
    model, broadphase = make(positions, faces, 0.02, rings=1)
    broadphase.detect(wp.array(positions, dtype=wp.vec3))
    # float32 resolves 1e-3 m near 1e4; every distance of these grids is at least 2e-3 m from the radius.
    counts = check_against_reference(broadphase, positions, label="coordinate limit", tolerance=1.0e-4)
    vt, ee = broadphase.pairs()
    used = set(vt[:, 0].tolist()) | set(model.faces[vt[:, 1]].ravel().tolist())
    used |= set(model.edges[ee.ravel()].ravel().tolist())
    assert at_limit <= used, "vertices exactly at 1e4 must take part"
    assert not used & beyond, "vertices beyond 1e4 must be skipped"
    return counts


def test_large_translation():
    """A folded sheet 1 km away (cell indices ~3e4, other hash buckets): same pairs as the reference."""
    positions, faces = folded(16, 0.004)
    rest, _ = grid_mesh(16, 16, SPACING)
    moved = (positions.astype(np.float64) + np.array([1000.0, -700.0, 1300.0])).astype(np.float32)
    model, broadphase = make(rest, faces, 0.018)
    broadphase.detect(wp.array(moved, dtype=wp.vec3))
    # float32 resolves 1.2e-4 m at 1.3 km: allow a few of its ulps around the radius.
    return check_against_reference(broadphase, moved, label="translated 1 km", tolerance=1.0e-3)


def test_collapsed_to_a_point():
    """Every vertex at the same point: all non-incident pairs at distance 0, in one cell. At 150 x 150 there are
    more than 2^31 EE pairs: the count must saturate instead of wrapping (the int32 wrap wrote out of bounds and
    killed the CUDA context)."""
    from nedo_warp.broadphase import COUNT_LIMIT

    rest, faces = grid_mesh(10, 10, SPACING)
    small = []
    for rings in (1, 2):
        small.append(run(np.full_like(rest, 0.3), faces, 0.018, f"collapsed rings={rings}", rest=rest, rings=rings,
                         vt_capacity=1 << 15, ee_capacity=1 << 17))

    n = 150
    rest, faces = grid_mesh(n, n, SPACING)
    model = ClothModel(rest, faces)
    broadphase = Broadphase(model, 0.018, rings=1, vt_capacity=1 << 18, ee_capacity=1 << 18)
    broadphase.detect(wp.array(np.full_like(rest, 0.3), dtype=wp.vec3))
    s = broadphase.summary()
    face_count, edge_count = model.face_count, model.edge_count
    degree = np.diff(model.adjacency_offsets).astype(np.int64)
    expected_ee = edge_count * (edge_count - 1) // 2 - int(np.sum(degree * (degree - 1) // 2))
    assert expected_ee > 2 ** 31
    assert s["vt"] == model.vertex_count * face_count - 3 * face_count, s  # below the limit: exact
    assert COUNT_LIMIT <= s["ee"] < 2 ** 31 and s["incomplete"], s
    vt, ee = broadphase.pairs()
    assert len(vt) == 1 << 18 and len(ee) == 1 << 18
    assert not np.any(model.faces[vt[:, 1]] == vt[:, :1])
    assert np.all(ee[:, 0] < ee[:, 1]) and len(np.unique(ee[:, 0].astype(np.int64) * edge_count + ee[:, 1])) == len(ee)
    first, second = model.edges[ee[:, 0]], model.edges[ee[:, 1]]
    assert not np.any((first[:, :1] == second) | (first[:, 1:] == second))
    return small, (s["vt"], s["ee"])


def fan_disk(sectors=24, rings_count=5, step=0.012):
    """A polar disk: a centre vertex of valence ``sectors`` and ``rings_count`` circles of ``sectors`` vertices."""
    points = [(0.0, 0.0, 0.0)]
    for j in range(1, rings_count + 1):
        for i in range(sectors):
            angle = 2.0 * np.pi * (i + 0.5 * (j % 2)) / sectors
            points.append((j * step * np.cos(angle), 0.0, j * step * np.sin(angle)))
    index = lambda j, i: 1 + (j - 1) * sectors + i % sectors  # noqa: E731
    faces = [(0, index(1, i + 1), index(1, i)) for i in range(sectors)]
    for j in range(1, rings_count):
        for i in range(sectors):
            a, b, c, d = index(j, i), index(j, i + 1), index(j + 1, i), index(j + 1, i + 1)
            faces += [(a, d, c), (a, b, d)] if j % 2 else [(a, b, c), (b, d, c)]
    return np.array(points, dtype=np.float32), np.array(faces, dtype=np.int32)


def test_high_valence_fan():
    """A vertex of valence 24 folded onto the disk: its ring does not fit the 16-entry register cache, so the filter
    reads the CSR lists (rings 2 and 3)."""
    rest, faces = fan_disk()
    model = ClothModel(rest, faces)
    assert np.diff(model.adjacency_offsets).max() == 24
    x = rest.astype(np.float64).copy()
    top = x[:, 0] > 0.004
    x[top, 0] = 0.008 - x[top, 0]
    x[top, 1] = 0.005
    x = x.astype(np.float32)
    counts = [run(x, faces, 0.02, f"fan rings={rings}", rest=rest, rings=rings) for rings in (1, 2, 3)]
    assert all(c[0] > 0 and c[1] > 0 for c in counts), counts
    return counts


def test_all_primitives_oversized():
    """A folded sheet stretched 12 x ``CELL_SCALE`` times in its plane: every primitive spans more than max_span
    cells and goes to the oversized lists. Exact; with a short oversized list the drop is counted and the flag
    raised."""
    positions, faces = folded(14, 0.005)
    rest, _ = grid_mesh(14, 14, SPACING)
    stretch = 12.0 * CELL_SCALE
    stretched = (positions.astype(np.float64) * np.array([stretch, 1.0, stretch])).astype(np.float32)
    model, broadphase = make(rest, faces, 0.018)
    broadphase.detect(wp.array(stretched, dtype=wp.vec3))
    over_faces, over_edges = broadphase.summary()["oversized"]
    # Only the 14 crease edges (5 mm, across the fold) stay in the grid.
    assert over_faces == model.face_count and over_edges == model.edge_count - 14, (over_faces, over_edges)
    counts = check_against_reference(broadphase, stretched, label="all oversized")
    full = set(map(tuple, broadphase.pairs()[1].tolist()))
    short = Broadphase(model, 0.018, pair_layers=8.0, oversized_capacity=100)
    short.detect(wp.array(stretched, dtype=wp.vec3))
    s = short.summary()
    assert s["incomplete"] and s["overflow"][2:] == (over_faces - 100, over_edges - 100), s
    assert set(map(tuple, short.pairs()[1].tolist())) <= full
    assert counts[0] > 0 and counts[1] > 0, counts
    return counts


def test_oversized_levels():
    """Oversized primitives of every size from a few cells to tens of metres among grid primitives: a crumpled sheet
    with 4, 40 or 120 of its vertices pulled out along random directions by 0.1 to 60 m. Each state is detected with
    the lists read whole while they are short (the default) and, with that limit at 0, through the coarse levels,
    many at once (few primitives on a level: read from the level's list; many: through its cells). Exact both ways,
    with no pair twice although a primitive is in several cells of its level and the levels share buckets."""
    import nedo_warp.broadphase as module

    rest, _ = grid_mesh(14, 14, SPACING)
    results = []
    default = module._SHORT_LIST
    try:
        for short_list in (default, 0):
            module._SHORT_LIST = short_list
            for pulled_count in (4, 40, 120):
                positions, faces = crumpled(14, 7)
                rng = np.random.default_rng(3)
                x = positions.astype(np.float64)
                pulled = rng.choice(len(x), pulled_count, replace=False)
                directions = rng.normal(size=(pulled_count, 3))
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                x[pulled] += directions * np.exp(rng.uniform(np.log(0.1), np.log(60.0), size=pulled_count))[:, None]
                x = x.astype(np.float32)
                model, broadphase = make(rest, faces, 0.02)
                broadphase.detect(wp.array(x, dtype=wp.vec3))
                counts = check_against_reference(broadphase, x,
                                                 label=f"oversized, {pulled_count} pulled, short list {short_list}")
                listed = [int(v) for v in broadphase.oversized_counts.numpy()]
                per_level = broadphase.level_counts.numpy().reshape(2, -1)
                used = [int((row > 0).sum()) for row in per_level]
                if max(listed) > short_list:
                    assert [int(row.sum()) for row in per_level] == listed, (per_level, listed)
                    assert min(used) >= (2 if pulled_count < 10 else 5), per_level  # each kind on several levels
                else:
                    assert max(used) == 0, per_level  # read whole: no level
                assert counts[0] > 0 and counts[1] > 0, counts
                results.append((short_list, pulled_count, listed, counts, used))
    finally:
        module._SHORT_LIST = default
    return results



def test_left_out_edges_on_the_levels():
    """Oversized lists past their capacity with the coarse levels on: the oversized edges the full list leaves out
    were not binned, so their query starts on the first level, where a box of 70 m covers about 1.6e8 cells of
    12.8 cm. On CUDA (32 lanes a query) that count times the lanes is past int32; counted in floating point, the query
    reads the level's own list instead of walking the cells, and the (incomplete) search ends at once (about 1 ms on
    an RTX 5090). With an int32 count the query walks the cells instead: a regression shows as a hang."""
    rest, faces = grid_mesh(30, 30, SPACING)
    model, broadphase = make(rest, faces, 0.02, oversized_capacity=300)
    x = rest.astype(np.float64)
    rng = np.random.default_rng(5)
    chosen = rng.choice(len(x), 100, replace=False)
    short, long = chosen[:60], chosen[60:]
    directions = rng.normal(size=(len(short), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x[short] += directions * rng.uniform(0.25, 0.35, size=len(short))[:, None]  # edges on the first levels
    x[long] += 70.0 * rng.choice([-1.0, 1.0], size=(len(long), 3))  # boxes of about 70 m along every axis
    broadphase.detect(wp.array(rest.astype(np.float32), dtype=wp.vec3))  # load the kernels
    wp.synchronize()
    positions = wp.array(x.astype(np.float32), dtype=wp.vec3)
    start = time.perf_counter()
    broadphase.detect(positions)
    wp.synchronize()
    seconds = time.perf_counter() - start
    listed = [int(v) for v in broadphase.oversized_counts.numpy()]
    assert broadphase.summary()["incomplete"], listed  # the lists overflowed: the search says so
    assert int(broadphase.level_top.numpy()[1]) > 0, "the coarse levels were not used"
    assert seconds < 0.5, f"{seconds:.2f} s for one search ({listed} oversized, room for 300)"
    return round(1e3 * seconds, 2), listed

def test_aliased_wide_boxes():
    """Wide boxes (max_span 8, 12 mm cells) in a 2-bucket table: every primitive meets the same bucket many times."""
    positions, faces = crumpled(14, 41)
    rest, _ = grid_mesh(14, 14, SPACING)
    return run(positions, faces, 0.02, "aliased wide boxes", rest=rest, table_size=2, cell_size=0.012, max_span=8)


def test_constructor_validation():
    """Arguments that would corrupt memory or silently find nothing are refused."""
    from nedo_warp.broadphase import COUNT_LIMIT

    rest, faces = grid_mesh(6, 6, SPACING)
    model = ClothModel(rest, faces)
    bad = [{"table_size": 0}, {"table_size": 6}, {"cell_size": 0.0}, {"cell_size": -0.036},
           {"cell_size": float("nan")}, {"cell_size": 1.0e-7}, {"vt_capacity": -1}, {"ee_capacity": COUNT_LIMIT},
           {"entry_capacity": -5}, {"oversized_capacity": -1}, {"rings": 0}]
    refused = 0
    for kwargs in bad:
        try:
            Broadphase(model, 0.018, **kwargs)
        except ValueError:
            refused += 1
        else:
            raise AssertionError(f"accepted {kwargs}")
    for radius in (0.0, -0.01, float("nan"), float("inf")):
        try:
            Broadphase(model, radius)
        except ValueError:
            refused += 1
        else:
            raise AssertionError(f"accepted query_radius {radius}")
    return refused


def test_graph_replay_through_degenerate_states():
    """One capture replayed on: folded, all NaN, collapsed (lists overflow), folded with a far vertex (oversized),
    folded plus 1e-6 m noise, rest. Flags and counts are reset by every replay."""
    n = 16
    rest, faces = grid_mesh(n, n, SPACING)
    model = ClothModel(rest, faces)
    broadphase = Broadphase(model, 0.018, pair_layers=8.0, entry_capacity=16 * (model.face_count + model.edge_count))
    x = wp.zeros(model.vertex_count, dtype=wp.vec3)
    fold = folded(n, 0.004)[0]
    x.assign(fold)
    broadphase.detect(x)
    with wp.ScopedCapture() as capture:
        broadphase.detect(x)
    far = fold.copy()
    far[5 * n + 7] = (30.0, 2.0, -11.0)
    noisy = (fold + np.random.default_rng(2).normal(scale=1.0e-6, size=fold.shape)).astype(np.float32)
    states = [("folded", fold), ("nan", np.full_like(fold, np.nan)), ("collapsed", np.full_like(fold, 0.1)),
              ("far vertex", far), ("noisy", noisy), ("rest", rest)]
    # Collapsed: every (vertex, face) pair at distance 0 except those the 1-ring filter drops.
    collapsed_vt = int(np.sum(~near_matrix(faces, model.vertex_count, 2)[:, faces].any(axis=2)))
    out = []
    for name, state in states:
        x.assign(state)
        wp.capture_launch(capture.graph)
        s = broadphase.summary()
        if name == "nan":
            assert (s["vt"], s["ee"], s["incomplete"], s["entries"]) == (0, 0, False, 0), s
        elif name == "collapsed":
            assert s["incomplete"] and s["vt"] == collapsed_vt, (s, collapsed_vt)
            assert s["vt"] > broadphase.vt_capacity and s["ee"] > broadphase.ee_capacity
        else:
            check_against_reference(broadphase, state, label=f"replay {name}")
        out.append((name, s["vt"], s["ee"]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Timing (the one heavy run): the 401 x 401 demo sheet
# ---------------------------------------------------------------------------------------------------------------------


def demo_states(n=401):
    """Flat, folded in two (halves 5 mm apart) and crumpled states of the demo sheet (6 m, spacing 0.015)."""
    half = 0.5 * (n - 1) * SPACING
    rest, faces = grid_mesh(n, n, SPACING, origin=(-half, 2.2, -half))
    fold = rest.astype(np.float64).copy()
    top = fold[:, 2] > 1.0e-9
    fold[top, 2] = -fold[top, 2]
    fold[top, 1] += 0.005
    # Crumpled: squeezed to 70 % in the plane, the excess taken up by random folds and pleats (wavelengths 5-30 cm).
    rng = np.random.default_rng(7)
    x = rest.astype(np.float64)
    crumple = x * np.array([0.7, 1.0, 0.7])
    for _ in range(10):
        wavelength = rng.uniform(0.05, 0.3)
        angle = rng.uniform(0.0, np.pi)
        k = 2.0 * np.pi / wavelength * np.array([np.cos(angle), 0.0, np.sin(angle)])
        amplitude = rng.uniform(0.3, 0.6) / np.linalg.norm(k)
        direction = np.array([0.4 * rng.normal(), 1.0, 0.4 * rng.normal()])
        crumple += amplitude * np.sin(x @ k + rng.uniform(0, 2 * np.pi))[:, None] * direction
    return rest, faces, {"flat": rest, "folded": fold.astype(np.float32), "crumpled": crumple.astype(np.float32)}


def _ring_keys(faces, vertex_count):
    """Sorted keys ``min * N + max`` of the mesh edges, built from the faces (independent of the model)."""
    faces = np.asarray(faces, dtype=np.int64)
    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    return np.unique(np.minimum(a, b) * vertex_count + np.maximum(a, b))


def _near1(keys, vertex_count, a, b):
    """Whether ``b`` is ``a`` or a 1-ring neighbour of ``a`` (rings = 2 filter), vectorised."""
    query = np.minimum(a, b) * vertex_count + np.maximum(a, b)
    index = np.clip(np.searchsorted(keys, query), 0, len(keys) - 1)
    return (a == b) | (keys[index] == query)


def check_large(broadphase, positions, edge_fraction=0.25, band=1.0e-3, seed=0, chunk=10000):
    """Exactness at the demo size (rings = 2), float64, with k-d trees as the candidate search.

    Every vertex is checked for VT; for EE, every pair that involves a random ``edge_fraction`` of the edges. The
    queries run in chunks of ``chunk`` primitives to keep the memory small. Returns the numbers of VT and EE pairs
    compared.
    """
    from scipy.spatial import cKDTree

    assert broadphase.rings == 2
    model = broadphase.model
    radius, epsilon = broadphase.query_radius, broadphase.edge_epsilon
    x = np.asarray(positions, dtype=np.float64)
    count = len(x)
    faces = model.faces.astype(np.int64)
    edges = model.edges.astype(np.int64)
    keys = _ring_keys(faces, count)
    got_vt, got_ee = (a.astype(np.int64) for a in broadphase.pairs())
    assert not broadphase.summary()["incomplete"]

    # VT: faces whose centroid lies within radius + circumscribing radius of the vertex.
    corners = x[faces]
    centroid = corners.mean(axis=1)
    reach = np.linalg.norm(corners - centroid[:, None], axis=2).max()
    del corners
    face_tree = cKDTree(centroid)
    vt_keys, vt_distance = [], []
    for start in range(0, count, chunk):
        ids = np.arange(start, min(start + chunk, count))
        found = cKDTree(x[ids]).sparse_distance_matrix(face_tree, radius + reach + band, output_type="ndarray")
        v, f = ids[found["i"]].astype(np.int64), found["j"].astype(np.int64)
        keep = ~(_near1(keys, count, v, faces[f, 0]) | _near1(keys, count, v, faces[f, 1])
                 | _near1(keys, count, v, faces[f, 2]))
        v, f = v[keep], f[keep]
        tri = x[faces[f]]
        distance = point_triangle_distance(x[v], tri[:, 0], tri[:, 1], tri[:, 2])
        close = distance < radius + band
        vt_keys.append(v[close] * len(faces) + f[close])
        vt_distance.append(distance[close])
    vt_keys, vt_distance = np.concatenate(vt_keys), np.concatenate(vt_distance)
    _compare_keys("VT (demo size)", vt_keys, vt_distance, got_vt[:, 0] * len(faces) + got_vt[:, 1], radius, band)

    # EE: midpoints within radius + 2 * half the longest edge, for a random subset of the edges.
    middle = 0.5 * (x[edges[:, 0]] + x[edges[:, 1]])
    half = 0.5 * np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1).max()
    edge_tree = cKDTree(middle)
    subset = np.sort(np.random.default_rng(seed).choice(len(edges), int(edge_fraction * len(edges)), replace=False))
    ee_keys, ee_distance = [], []
    for start in range(0, len(subset), chunk):
        ids = subset[start:start + chunk]
        found = cKDTree(middle[ids]).sparse_distance_matrix(edge_tree, radius + 2.0 * half + band,
                                                            output_type="ndarray")
        i, j = ids[found["i"]].astype(np.int64), found["j"].astype(np.int64)
        first, second = np.minimum(i, j)[i != j], np.maximum(i, j)[i != j]
        a, b, c, d = edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1]
        keep = ~(_near1(keys, count, a, c) | _near1(keys, count, a, d) | _near1(keys, count, b, c)
                 | _near1(keys, count, b, d))
        first, second, a, b, c, d = first[keep], second[keep], a[keep], b[keep], c[keep], d[keep]
        distance = segment_distance(x[a], x[b], x[c], x[d], epsilon)
        close = distance < radius + band
        ee_keys.append(first[close] * len(edges) + second[close])
        ee_distance.append(distance[close])
    ee_keys, unique = np.unique(np.concatenate(ee_keys), return_index=True)
    ee_distance = np.concatenate(ee_distance)[unique]
    chosen = np.zeros(len(edges), dtype=bool)
    chosen[subset] = True
    got = got_ee[chosen[got_ee[:, 0]] | chosen[got_ee[:, 1]]]
    _compare_keys("EE (demo size)", ee_keys, ee_distance, got[:, 0] * len(edges) + got[:, 1], radius, band)
    return int(np.sum(vt_distance < radius)), int(np.sum(ee_distance < radius))


def _compare_keys(label, keys, distance, got, radius, band):
    """``got`` must equal the keys below ``radius``, up to keys within ``TOLERANCE`` of it."""
    order = np.argsort(keys)
    keys, distance = keys[order], distance[order]
    assert len(np.unique(got)) == len(got), f"{label}: duplicated pairs"
    expected = keys[distance < radius]
    for kind, diff in (("missing", np.setdiff1d(expected, got)), ("extra", np.setdiff1d(got, expected))):
        index = np.clip(np.searchsorted(keys, diff), 0, max(len(keys) - 1, 0))
        known = (keys[index] == diff) if len(keys) else np.zeros(len(diff), dtype=bool)
        gap = np.where(known, np.abs(distance[index] - radius), np.inf)
        assert np.all(gap <= TOLERANCE), f"{label}: {np.sum(gap > TOLERANCE)} {kind} pairs, e.g. {diff[gap > TOLERANCE][:5]}"


def time_graph(broadphase, x, batches=8, repeats=10):
    """Milliseconds per detection, from CUDA graph replays: the best of ``batches`` batches of ``repeats`` replays
    (the GPU is shared, the best batch is the least disturbed)."""
    with wp.ScopedCapture() as capture:
        broadphase.detect(x)
    wp.capture_launch(capture.graph)
    wp.synchronize()
    best = np.inf
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(repeats):
            wp.capture_launch(capture.graph)
        wp.synchronize()
        best = min(best, (time.perf_counter() - start) / repeats)
    return 1.0e3 * best


def test_timing_demo_size(radii=(0.018, 0.02), verify=True):
    """TIMING RUN (the one heavy test): one detection on the 401 x 401 sheet, from a CUDA graph replay.

    Prints the time and the pair counts of each state and radius. With ``verify``, the folded and crumpled states at
    the first radius are also checked for exactness against a float64 k-d tree reference (about a minute of CPU).
    """
    rest, faces, states = demo_states()
    model = ClothModel(rest, faces)
    x = wp.zeros(model.vertex_count, dtype=wp.vec3)
    lines = []
    for radius in radii:
        broadphase = Broadphase(model, radius, pair_layers=3.0)
        for name, state in states.items():
            x.assign(state)
            broadphase.detect(x)
            ms = time_graph(broadphase, x)
            s = broadphase.summary()
            assert not s["incomplete"], s
            line = (f"r={radius} {name:8s} {ms:6.3f} ms  VT {s['vt']:8d}  EE {s['ee']:8d}  "
                    f"entries {s['entries']}  oversized {s['oversized']}")
            if verify and radius == radii[0] and name != "flat":
                compared = check_large(broadphase, state)
                line += f"  exact (VT {compared[0]}, EE {compared[1]} pairs compared)"
            lines.append(line)
    return lines


def test_pairs_of_a_query_lie_together():
    """The pairs of one query, and of the others of its block of threads, follow each other in the lists, in the order
    of the queries (a query here has fewer pairs than one thread holds, so none is stored before the end)."""
    positions, faces = stacked(40, 3, 0.006)
    counts = []
    for way in (None, np.full_like(positions, 0.001)):
        model, broadphase = make(positions, faces, 0.012)
        x = wp.array(positions, dtype=wp.vec3)
        broadphase.detect(x, None if way is None else wp.array(way, dtype=wp.vec3))
        assert not broadphase.incomplete.numpy()[0]
        block = BLOCK_DIM // broadphase.query_lanes
        for pairs in broadphase.pairs():
            first = pairs[:, 0]
            starts = 1 + np.count_nonzero(np.diff(first))
            assert starts == len(np.unique(first)), (starts, len(np.unique(first)))
            blocks = first // block
            assert 1 + np.count_nonzero(np.diff(blocks)) == len(np.unique(blocks))
            assert np.all(np.diff(first)[np.diff(blocks) == 0] >= 0)
            counts.append(len(pairs))
    return counts


def test_sparse_searches():
    """The exactness tests once more with ``sparse`` objects: the same pairs from the other query kernels (on the CPU
    device a sparse object has the kernels of any other)."""
    from nedo_warp import broadphase as module

    names = globals()
    default = Broadphase
    made = []

    def sparse(*args, **kwargs):
        made.append(default(*args, sparse=True, **kwargs))
        return made[-1]

    tests = (test_flat_grid, test_compressed_grid, test_crumpled_grids, test_folded_sheets, test_stacked_sheets,
             test_stretched_primitives, test_grid_parameters, test_non_finite_vertex, test_overflow_is_counted,
             test_graph_capture_replay, test_exact_threshold, test_contract_at_the_radius, test_coordinate_limit,
             test_collapsed_to_a_point, test_all_primitives_oversized, test_oversized_levels,
             test_left_out_edges_on_the_levels, test_graph_replay_through_degenerate_states)
    names["Broadphase"] = sparse
    try:
        for test in tests:
            test()
    finally:
        names["Broadphase"] = default
    cuda = wp.get_device().is_cuda
    lanes, kernels = (module.SPARSE_LANES, module._QUERY_KERNELS_SPARSE) if cuda else (1, module._QUERY_KERNELS[1])
    assert made and all(b.sparse and b.query_lanes == lanes and b.query_kernels is kernels for b in made)
    try:
        made[0].detect(wp.zeros(made[0].model.vertex_count, dtype=wp.vec3), made[0].face_lo)
    except ValueError:
        pass
    else:
        raise AssertionError("a sparse object searched along ways")
    return [f"{len(tests)} tests, {len(made)} objects, kernels {[kernel.key for kernel in kernels]}"]


def test_sparse_and_default_in_a_graph():
    """A sparse search and a default one recorded in the same graph, each on its own lists: both lists are those of
    the searches launched one by one, and hold the same pairs. The kernels of a CUDA device are set by hand, so that
    the CPU device runs them too."""
    from nedo_warp import broadphase as module

    positions, faces = stacked(24, 3, 0.006)
    model, sparse = make(positions, faces, 0.012, rings=1, sparse=True)
    _, default = make(positions, faces, 0.012, rings=1)
    sparse.query_lanes, sparse.query_kernels = module.SPARSE_LANES, module._QUERY_KERNELS_SPARSE
    default.query_lanes, default.query_kernels = module.QUERY_LANES, module._QUERY_KERNELS[module.QUERY_LANES]
    x = wp.array(positions, dtype=wp.vec3, device=model.device)

    def lists():
        return [np.sort(pairs[:, 0].astype(np.int64) << 32 | pairs[:, 1])
                for search in (sparse, default) for pairs in search.pairs()]

    sparse.detect(x)
    default.detect(x)
    expected = lists()
    assert not sparse.incomplete.numpy()[0] and not default.incomplete.numpy()[0]
    assert len(expected[0]) > 0 and len(expected[1]) > 0
    with wp.ScopedCapture(device=model.device) as capture:
        sparse.detect(x)
        default.detect(x)
    far = wp.array(positions * 2.0, dtype=wp.vec3, device=model.device)
    sparse.detect(far)
    default.detect(far)
    assert not np.array_equal(lists()[1], expected[1])
    wp.capture_launch(capture.graph)
    for name, got, want in zip(("VT", "EE", "VT default", "EE default"), lists(), expected[2:] * 2):
        assert np.array_equal(got, want), f"{name}: {len(got)} pairs from the graph, {len(want)} launched"
    assert np.array_equal(expected[0], expected[2]) and np.array_equal(expected[1], expected[3])
    return [f"(VT, EE) {[len(pairs) for pairs in expected[2:]]} with either"]


if __name__ == "__main__":
    wp.init()
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        start = time.perf_counter()
        try:
            result = fn()
        except Exception as error:  # report every test, then fail at the end
            failed += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
            continue
        seconds = time.perf_counter() - start
        if isinstance(result, list) and result and isinstance(result[0], str):
            print(f"ok   {name} ({seconds:.1f} s)")
            for line in result:
                print(f"       {line}")
        else:
            print(f"ok   {name} ({seconds:.1f} s) {result if result is not None else ''}")
    sys.exit(1 if failed else 0)
