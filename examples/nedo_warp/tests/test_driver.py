# SPDX-License-Identifier: Apache-2.0
"""Tests of the frame-level driver: pointer pulls, held vertices, colliders, pair lists that overflow, and
inputs that make no sense (a vertex metres away, non-finite colliders and pointers).

Run from the ``examples`` directory: ``python nedo_warp/tests/test_driver.py``.
"""

import itertools
import math
import os
import sys
import warnings
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import warp as wp  # noqa: E402

from nedo_warp import diagnostics  # noqa: E402
from nedo_warp import driver as D  # noqa: E402
from nedo_warp import energy as E  # noqa: E402
from nedo_warp import network as N  # noqa: E402
from nedo_warp import solver as S  # noqa: E402
from nedo_warp.broadphase import Broadphase  # noqa: E402
from nedo_warp.driver import ClothDriver  # noqa: E402
from nedo_warp.model import Material, grid_mesh, merge_meshes  # noqa: E402
from nedo_warp.solver import NedoSolver  # noqa: E402

MATERIAL = dict(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003)
SPACING = 0.03
FINGER = 0.08


def _sheet(side: int, height: float, **config):
    """A square sheet of ``side`` vertices a side, flat at ``height``, centred on the y axis."""
    half = 0.5 * (side - 1) * SPACING
    rest, triangles = grid_mesh(side, side, SPACING, origin=(-half, height, -half))
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), **config)
    host = wp.array(rest, dtype=wp.vec3, device="cpu")
    inverse_mass = wp.ones(len(rest), dtype=float, device="cpu")
    return driver, host, inverse_mass, rest


def _colliders(driver, colliders):
    for step in range(driver.steps):
        driver.set_colliders(step, colliders)


def _patch(positions, centre: int):
    """Vertices within a fingertip of vertex ``centre`` (it comes first), and their places around it."""
    near = np.nonzero(np.linalg.norm(positions - positions[centre], axis=1) < FINGER)[0]
    ids = np.concatenate([[centre], near[near != centre]])
    return ids, positions[ids] - positions[centre]


def _frame(driver, host, inverse_mass, grabs=()):
    driver.frame(host, inverse_mass, grabs)
    wp.synchronize()
    return host.numpy()


def test_pull_follows_the_pointer():
    """A pulled patch follows its pointer, nothing is held, and the springs go when the pointer lets go."""
    side = 41
    driver, host, inverse_mass, rest = _sheet(side, 1.0, gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    centre = (side // 2) * side + side // 2
    ids, offsets = _patch(rest, centre)
    assert len(ids) > 10
    pointer = rest[centre].astype(np.float64)
    for frame in range(60):
        if frame < 30:
            pointer = pointer + [0.02, 0.01, 0.0]  # 0.67 m/s
        positions = _frame(driver, host, inverse_mass, [(pointer, ids, offsets)])
        assert np.isfinite(positions).all()
    here = (positions[ids] - offsets).mean(axis=0)
    lag = float(np.linalg.norm(here - pointer))
    assert lag < 0.01, f"the patch rests {lag:.3f} m from the pointer"
    assert (driver.solver.free.numpy() == 1).all(), "a pull must not hold any vertex"
    assert driver.solver.attach_stiffness.numpy().max() > 0.0
    strain = diagnostics.strain_summary(positions, driver.model)
    assert strain["max"] < 1.5, f"edge stretched to {strain['max']:.2f} of its rest length"
    _frame(driver, host, inverse_mass)
    assert driver.solver.attach_stiffness.numpy().max() == 0.0, "springs left after the release"
    return f"lag at rest {lag * 1e3:.2f} mm, largest edge ratio {strain['max']:.3f}, {len(ids)} vertices in the patch"


def test_pull_is_bounded():
    """A pointer that jumps far away pulls with a bounded force: the patch follows at a finite speed, in one piece."""
    side = 41
    driver, host, inverse_mass, rest = _sheet(side, 1.0, gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    centre = (side // 2) * side + side // 2
    ids, offsets = _patch(rest, centre)
    far = rest[centre].astype(np.float64) + [5.0, 0.0, 0.0]
    worst_step, worst_edge = 0.0, 0.0
    before = rest.copy()
    for _ in range(20):
        positions = _frame(driver, host, inverse_mass, [(far, ids, offsets)]).copy()
        assert np.isfinite(positions).all()
        worst_step = max(worst_step, float(np.linalg.norm(positions - before, axis=1).max()))
        worst_edge = max(worst_edge, float(driver.model.edge_ratios(positions).max()))
        before = positions
        assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    assert worst_step < driver.pull_reach, f"a vertex moved {worst_step:.3f} m in one frame"
    # No two runs are the same: over 56 runs the largest ratio was 1.7 in most, 2.0 to 2.6 in one of eight,
    # 3.0 once. An unbounded pull leaves edges stretched 40 to 60 times.
    assert worst_edge < 4.0, f"edge stretched to {worst_edge:.2f} of its rest length"
    travelled = float((positions[ids] - offsets).mean(axis=0)[0] - rest[centre][0])
    assert travelled > 0.5, f"the patch moved {travelled:.2f} m only"
    return f"largest move in a frame {worst_step:.3f} m (reach {driver.pull_reach}), largest edge ratio {worst_edge:.2f}"


def test_two_pointers_share_a_vertex():
    """Two pointers whose patches overlap: each vertex follows the first one that names it, and none is dropped."""
    side = 31
    driver, host, inverse_mass, rest = _sheet(side, 1.0, gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    first = (side // 2) * side + side // 2
    second = first + 3
    a, offsets_a = _patch(rest, first)
    b, offsets_b = _patch(rest, second)
    shared = np.intersect1d(a, b)
    assert len(shared) > 0
    pa, pb = rest[first].astype(np.float64), rest[second].astype(np.float64)
    for _ in range(20):
        pa = pa + [-0.01, 0.0, 0.0]
        pb = pb + [0.01, 0.0, 0.0]
        positions = _frame(driver, host, inverse_mass, [(pa, a, offsets_a), (pb, b, offsets_b)])
    assert np.isfinite(positions).all()
    assert driver.dropped_members == 0
    assert int(driver._member_count.numpy()[0]) == len(np.union1d(a, b))
    assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    return f"{len(shared)} shared vertices, {len(np.union1d(a, b))} springs"


def test_held_vertices_stay():
    """A vertex with inverse mass 0 stays exactly where the host has it, whatever the cloth does."""
    side = 31
    driver, host, inverse_mass, rest = _sheet(side, 1.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    corners = np.array([0, side - 1])
    inverse = inverse_mass.numpy()
    inverse[corners] = 0.0
    drop = 0.0
    for _ in range(45):
        positions = _frame(driver, host, inverse_mass)
        assert np.array_equal(positions[corners], rest[corners]), "a held vertex moved"
        drop = max(drop, float(rest[:, 1].max() - positions[:, 1].min()))  # it swings: keep the lowest point
    assert drop > 0.6, f"the rest of the sheet fell {drop:.2f} m only"
    assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    inverse[corners] = 1.0
    for _ in range(10):
        positions = _frame(driver, host, inverse_mass)
    assert (positions[corners, 1] < rest[corners, 1] - 0.05).all(), "a released vertex did not fall"
    return f"sheet swings {drop:.2f} m below its two held corners"


def test_held_member_is_not_pulled():
    """A held vertex named in a pulled patch is not pulled: it stays where the host has it."""
    side = 41
    driver, host, inverse_mass, rest = _sheet(side, 1.0, gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    centre = (side // 2) * side + side // 2
    ids, offsets = _patch(rest, centre)
    held = int(ids[len(ids) // 2])
    inverse_mass.numpy()[held] = 0.0
    pointer = rest[centre].astype(np.float64) + [0.3, 0.1, 0.0]
    for _ in range(12):
        positions = _frame(driver, host, inverse_mass, [(pointer, ids, offsets)])
        assert np.array_equal(positions[held], rest[held]), "the pull moved a held vertex"
    moved = float(np.linalg.norm(positions[centre] - rest[centre]))
    assert moved > 0.05, f"the rest of the patch moved {moved:.3f} m only"
    assert driver.solver.attach_stiffness.numpy()[held] == 0.0
    assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    return f"the patch moved {moved:.2f} m around its held vertex"


def test_host_moves_a_held_vertex():
    """A held vertex that the host moves goes there through the truncation, not through the cloth in its way;
    a position that is not finite is ignored."""
    side = 41
    half = 0.5 * (side - 1) * SPACING
    low = grid_mesh(side, side, SPACING, origin=(-half, 1.0, -half))
    top = grid_mesh(side, side, SPACING, origin=(-half, 1.01, -half))
    rest, triangles = merge_meshes([low, top])
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    host = wp.array(rest, dtype=wp.vec3, device="cpu")
    inverse_mass = wp.ones(len(rest), dtype=float, device="cpu")
    held = side * side + (side // 2) * side + side // 2  # middle of the upper sheet
    under = held - side * side
    inverse_mass.numpy()[held] = 0.0
    _frame(driver, host, inverse_mass)
    wanted = rest[held] - np.array([0.0, 0.02, 0.0], dtype=np.float32)  # 1 cm below the lower sheet
    for frame in range(12):
        host.numpy()[held] = wanted
        positions = _frame(driver, host, inverse_mass)
        crossings = diagnostics.count_intersections(driver.positions, driver.model)
        assert crossings == 0, f"{crossings} crossings {frame + 1} frames after the host moved a held vertex"
    short = float(np.linalg.norm(positions[held] - wanted))
    assert short < 1.0e-3, f"the held vertex stopped {short:.4f} m short of where the host wants it"
    assert positions[under, 1] < positions[held, 1], "the lower sheet is not under the held vertex any more"

    host.numpy()[5] = np.nan
    host.numpy()[held] = np.inf
    positions = _frame(driver, host, inverse_mass)
    assert np.isfinite(positions).all(), "a position that is not finite was taken"
    assert np.linalg.norm(positions[held] - wanted) < 1.0e-3
    scales = np.asarray(driver.solver.statistics()["log_scale"])
    assert scales.min() > -18.0, f"the step scales collapsed to {scales.min():.1f}"
    return (f"held vertex taken 2 cm down through the lower sheet's place: no crossing, it ends {short * 1e3:.2f} mm "
            f"from its target, the lower sheet {1e3 * float(positions[held, 1] - positions[under, 1]):.1f} mm under it")


def test_pull_next_to_a_held_vertex():
    """A pull right next to a single held vertex stretches the triangles between them into slivers a metre
    long. Cloth must still not pass through cloth (it did, where float32 lost the separator of a sliver)."""
    side = 61
    width = SPACING * (side - 1)
    rest, triangles = grid_mesh(side, side, SPACING, origin=(-0.5 * width, 0.2 + width, 0.0), axis_u=(1, 0, 0),
                                axis_v=(0, -1, 0))  # a curtain
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), query_radius=0.018, contact_radius=0.002,
                         cloth_friction=0.4)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0), friction=0.65), E.sphere((0.0, 0.8, 0.6), 0.3, friction=0.4)])
    host = wp.array(rest, dtype=wp.vec3, device="cpu")
    inverse_mass = wp.ones(len(rest), dtype=float, device="cpu")
    inverse_mass.numpy()[[0, side - 1]] = 0.0  # hung by its two top corners
    for _ in range(60):
        _frame(driver, host, inverse_mass)
    worst = 0.0
    for trial in range(4):
        for _ in range(20):
            start = _frame(driver, host, inverse_mass).copy()
        centre = side + 3  # one row and three columns from a held corner
        ids, offsets = _patch(start, centre)
        ids, offsets = ids[ids != 0], offsets[ids != 0]
        pointer = start[centre].astype(np.float64) + [1.5, 1.0, 1.0]
        for frame in range(75):
            positions = _frame(driver, host, inverse_mass, [(pointer, ids, offsets)] if frame < 55 else [])
            crossings = diagnostics.count_intersections(driver.positions, driver.model)
            assert crossings == 0, f"trial {trial}, frame {frame}: {crossings} crossings"
            worst = max(worst, float(driver.model.edge_ratios(positions).max()))
        driver.reset(start)
        host.assign(start)
    return f"4 pulls of 55 frames and their releases: no crossing, edges stretched up to {worst:.0f} times"


def _signed_distances(positions, colliders):
    """Least signed distance of the vertices to each collider ``(kind, point, direction, radius)``."""
    out = []
    for kind, point, direction, radius in colliders:
        offset = positions.astype(np.float64) - np.asarray(point, dtype=np.float64)
        axis = np.asarray(direction, dtype=np.float64)
        if kind == "plane":
            out.append(float((offset @ axis).min()))
        elif kind == "sphere":
            out.append(float(np.linalg.norm(offset, axis=1).min() - radius))
        else:
            across = offset - (offset @ axis)[:, None] * axis
            out.append(float(np.linalg.norm(across, axis=1).min() - radius))
    return out


def test_colliders_keep_the_cloth_out():
    """A sheet dropped on a sphere, then on a cylinder, over the ground: no vertex ends a frame inside a solid."""
    worst = {}
    for name in ("sphere", "cylinder"):
        side = 61
        driver, host, inverse_mass, rest = _sheet(side, 1.0)
        centre, radius = (0.0, 0.5, 0.0), 0.3
        if name == "sphere":
            body = E.sphere(centre, radius, friction=0.4)
        else:
            body = E.cylinder(centre, (0, 0, 1), radius, friction=0.4)
        _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0), friction=0.65), body])
        shapes = [("plane", (0, 0, 0), (0, 1, 0), 0.0), (name, centre, (0, 0, 1), radius)]
        least = [np.inf, np.inf]
        lowest = np.inf
        for _ in range(75):
            positions = _frame(driver, host, inverse_mass)
            assert np.isfinite(positions).all()
            least = np.minimum(least, _signed_distances(positions, shapes))
            lowest = min(lowest, float(positions[:, 1].min()))
        assert least[0] > -1.0e-5, f"{name}: a vertex {-least[0]:.2e} m under the ground"
        assert least[1] > -1.0e-5, f"{name}: a vertex {-least[1]:.2e} m inside the {name}"
        # Hanging straight down from the body, the edge of the sheet is 0.07 m above the ground.
        assert lowest < 0.15, f"{name}: the sheet hangs no lower than {lowest:.2f} m"
        assert diagnostics.count_intersections(driver.positions, driver.model) == 0
        worst[name] = least
    return ", ".join(f"{name}: ground {least[0]:+.1e} m, body {least[1]:+.1e} m" for name, least in worst.items())


def test_slide_stays_out_of_the_colliders():
    """DAT's slide (``dat_slide``) keeps the part of a step along a division plane, and under a triangle that leans
    over cloth lying on the ground that part leads into the ground. One projection by hand: a vertex 3 um over the
    ground and 3 um under a triangle leaning 30 degrees over it, asked to move 1 mm sideways under the triangle
    (the collider clip lets that step through). The solver takes the slid step back toward the step asked for
    until the ground accepts it (`solver._slid_back`): the vertex ends over the ground, and nothing crosses."""
    eps, h0 = 1.0e-6, 3.0e-6
    low, lt = grid_mesh(3, 3, SPACING, origin=(-SPACING, h0, -SPACING))
    centre = 4
    v = low[centre].astype(np.float64)
    u = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    w = np.array([0.0, 0.0, 1.0])
    p = v - 3.0 * eps * np.cross(u, w)  # the triangle's plane, 3 eps over the vertex along its normal
    tri = np.array([p - 2.0 * eps * u - 0.01 * w, p - 2.0 * eps * u + 0.01 * w, p + 0.02 * u], np.float32)
    rest, triangles = merge_meshes([(low, lt), (tri, np.array([[0, 1, 2]], np.int32))])
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), steps=1, dat_slide=True,
                         query_radius=0.018, contact_radius=0.002)
    s = driver.solver
    s.set_colliders([E.half_space((0, 0, 0), (0, 1, 0), friction=0.4)], 0)
    s._step_colliders = s.colliders[0]
    wp.copy(s.candidate, s.positions)
    s._detect()
    step = np.zeros((len(rest), 3), np.float32)
    step[centre] = (-1.0e-3, 0.0, 0.0)
    s.displacement.assign(step)
    s.fractions.fill_(1.0)
    s._clip_displacement()
    s._project(s.scratch)
    x = s.candidate.numpy()
    assert x[centre, 1] > 0.0, f"the vertex ended {-x[centre, 1]:.2e} m under the ground"
    assert diagnostics.count_intersections(s.candidate, driver.model) == 0
    return f"the vertex ends {x[centre, 1] * 1e6:+.2f} um over the ground (from {h0 * 1e6:.0f} um)"


def test_one_search_a_step():
    """`_searches_of_a_growing_ball`: one search a step at most."""
    searches, steps, at_edge, moved = _searches_of_a_growing_ball()
    assert 0 < searches <= steps, f"{searches} searches in {steps} steps"
    return f"{searches} searches in {steps} steps, ways up to {1e3 * moved:.1f} mm, 0 crossings"


def test_search_again():
    """The same with ``search_again``: more searches than steps, and no vertex ends a frame at the edge of its room."""
    searches, steps, at_edge, moved = _searches_of_a_growing_ball(search_again=True)
    assert searches > steps and at_edge == 0, f"{searches} searches in {steps} steps, {at_edge} vertices at the edge"
    return f"{searches} searches in {steps} steps, 0 crossings"


def test_search_for_the_few():
    """The same with ``search_few``: more searches than steps, and no vertex starts a step or an iteration at the edge
    of its room (one that the last iteration of a step took there has another before it moves again), but the first
    iteration of a step: a hop can end there."""
    searches, steps, at_edge, moved = _searches_of_a_growing_ball(watch=True, search_again=True, search_few=True)
    assert searches > steps and at_edge == 0, f"{searches} searches in {steps} steps, {at_edge} vertices at the edge"
    return f"{searches} searches in {steps} steps, 0 crossings"


def test_the_stack_with_the_search_for_the_few():
    """... and with ``stack``: whatever searches came before, it goes over every pair of cloth that lies against cloth
    and none farther apart than the query radius, each pair once, without a search of its own."""
    searches, steps, _, _ = _searches_of_a_growing_ball(watch=True, search_again=True, search_few=True, stack=True)
    assert searches > steps, f"{searches} searches in {steps} steps"
    return f"{searches} searches in {steps} steps, 0 crossings"


def test_the_stack_without_the_slide():
    """The stack writes its pairs into the list of the truncation's float64 pass: that must find it empty."""
    searches, steps, _, _ = _searches_of_a_growing_ball(watch=True, search_again=True, search_few=True, stack=True,
                                                        dat_slide=False)
    return f"{searches} searches in {steps} steps, 0 crossings"


def test_the_pairs_of_the_few_that_leave():
    """With ``search_few``, two sheets on the ground, a corner of the upper one moved by the host: after every frame
    each pair that the rooms let meet is listed, none twice, and nothing crosses."""
    rest, triangles = merge_meshes([grid_mesh(21, 21, SPACING, origin=(-0.3, 0.003 + 0.004 * k, -0.3))
                                    for k in range(2)])
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), query_radius=0.018, contact_radius=0.002,
                         dat_slide=True, search_again=True, search_few=True)
    for step in range(driver.steps):
        driver.set_colliders(step, [E.half_space((0, 0, 0), (0, 1, 0), friction=0.65)])
    host = wp.array(rest, dtype=wp.vec3, device="cpu")
    held = np.ones(len(rest), dtype=np.float32)
    corner = 21 * 21 + np.array([0, 1, 21, 22])
    held[corner] = 0.0
    inverse_mass = wp.array(held, dtype=float, device="cpu")
    s, frames, listed = driver.solver, 15, 0
    around = Broadphase(s.model, s.config.query_radius, rings=s.config.filter_rings, pair_layers=20.0)
    for frame in range(frames):
        host.numpy()[corner] += np.float32([0.05, 0.05, 0.0])
        _frame(driver, host, inverse_mass)
        around.detect(s.anchor, s.way)
        assert not around.summary()["incomplete"], around.summary()
        for got, want in zip(s.broadphase.pairs(), around.pairs()):
            got, want = (pairs.astype(np.int64) @ [1 << 32, 1] for pairs in (got, want))
            assert len(np.unique(got)) == len(got), f"frame {frame}: a pair is listed twice"
            assert np.isin(want, got).all(), f"frame {frame}: {(~np.isin(want, got)).sum()} pairs are not listed"
            listed += len(want)
        assert diagnostics.count_intersections(s.positions, driver.model) == 0, f"frame {frame}: crossings"
    whole, few = int(s.detections.numpy()[0]), int(s.nearby.searches.numpy()[0])
    assert whole > 0 and few > 0, f"{whole} searches of the whole cloth and {few} for the few"
    return f"{whole} searches of the whole cloth, {few} for the few in {frames * driver.steps} steps, {listed} pairs"


def test_ways_that_the_lists_cannot_hold():
    """A search along ways in the iterations whose pairs are more than the lists hold: the rooms are then taken around
    the places, the lists have the pairs of a plain search there, and nothing asks for longer ones. The search at the
    start of a step asks for longer lists instead: its hops go farther than a room around the places."""
    rest, triangles = merge_meshes([grid_mesh(11, 11, SPACING, origin=(-0.15, 0.3 + 0.012 * k, -0.15))
                                    for k in range(6)])
    options = dict(material=Material(**MATERIAL), query_radius=0.018, contact_radius=0.002, search_again=True,
                   search_few=True)
    model = ClothDriver(rest, triangles, **options).solver.model
    x = wp.array(rest, dtype=wp.vec3, device=model.device)
    step = np.zeros_like(rest)
    step[:, 1] = 0.009
    counts, around = [], Broadphase(model, 0.018, rings=1, pair_layers=50.0)
    for way in (wp.array(5.0 * step, dtype=wp.vec3, device=model.device), None):
        around.detect(x, way)
        counts.append(int(around.pair_counts.numpy()[1]))
    assert counts[0] > 1.5 * counts[1], f"pairs along the ways and around the places: {counts}"
    s = ClothDriver(rest, triangles, ee_capacity=sum(counts) // 2, **options).solver
    assert s.config.filter_rings == 1
    wp.copy(s.candidate, x)
    s._detect()
    s.displacement.assign(step)
    s.fractions.fill_(1.0)
    s._search_few(5.0)
    assert int(s.nearby.much.numpy()[0]) == 1, "the search for the few took the whole cloth"
    assert int(s.incomplete.numpy()[0]) == 0 and not s.way.numpy().any(), "the ways were kept in lists too short"
    for got, want in zip(s.broadphase.pairs(), around.pairs()):
        got, want = (np.unique(pairs.astype(np.int64) @ [1 << 32, 1]) for pairs in (got, want))
        assert np.array_equal(got, want), f"{len(got)} pairs listed, {len(want)} around the places"
    assert not s.needs.numpy().any(), "longer lists were asked for"
    s._planned.assign(5.0 * step)
    s._detect_along()
    assert int(s.incomplete.numpy()[0]) == 1 and int(s.needs.numpy()[2]) == counts[0], "the start of a step went on"
    assert s.grow_pairs()
    s._detect_along()
    assert int(s.incomplete.numpy()[0]) == 0 and s.way.numpy().any()
    assert int(s.broadphase.pair_counts.numpy()[1]) == counts[0], "the pairs of the ways"
    return f"{counts[0]} edge pairs along the ways, {counts[1]} around the places"


def _searches_of_a_growing_ball(watch=False, **options):
    """The searches for pairs of a run, its time steps, the most vertices at the edge of their room at a frame's end
    (with ``watch``, which runs the steps without a graph: before a projection moves them, but after a hop) and the
    longest way of a vertex to the start of the iterations [m]: two sheets on a ball that moves fast enough (15 mm a
    step, two balls) that every step hops on. After every frame each vertex is within a ball radius of its way from
    its anchor, and nothing crosses. With ``watch`` no iteration moves a vertex farther than a ball radius, and every
    stack goes over all pairs closer than the query radius less two balls that a search made here finds where the
    cloth is, and over none farther apart than the query radius."""
    rest, triangles = merge_meshes([grid_mesh(21, 21, SPACING, origin=(-0.3 + 0.007 * k, 0.32 + 0.004 * k, -0.3))
                                    for k in range(2)])
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), query_radius=0.018, contact_radius=0.002,
                         **{"dat_slide": True, **options})
    host = wp.array(rest, dtype=wp.vec3, device="cpu")
    inverse_mass = wp.ones(len(rest), dtype=float, device="cpu")
    s, frames, moved, at_edge = driver.solver, 12, 0.0, 0
    ball = s.config.ball_radius
    before = int(s.detections.numpy()[0])

    def out_of_way():
        x, anchor, way = (a.numpy().astype(np.float64) for a in (s.candidate, s.anchor, s.way))
        length = (way ** 2).sum(axis=1)
        t = np.clip(((x - anchor) * way).sum(axis=1) / np.where(length > 0.0, length, 1.0), 0.0, 1.0)
        return np.linalg.norm(x - anchor - t[:, None] * way, axis=1), length

    project, edge = s._project, ball * (1.0 - 1.0e-6)
    if watch:
        hopped = [False]

        def watched(applied):
            nonlocal at_edge
            if not hopped[0]:
                at_edge = max(at_edge, int((out_of_way()[0] >= edge).sum()))
            hopped[0] = s._hop > 0.0
            assert s._slide is not None or not s._close_vt.numpy()[0], "the list of close pairs is not empty"
            project(applied)
            if s._hop == 0.0:
                longest = float(np.linalg.norm(applied.numpy(), axis=1).max())
                assert longest <= ball * (1.0 + 1.0e-4), f"an iteration moves a vertex {1e3 * longest:.2f} mm"

        reach, stack = s.config.query_radius - 2.0 * ball, []
        near, wide = (Broadphase(s.model, radius, rings=s.config.filter_rings, pair_layers=layers)
                      for radius, layers in (((1.0 - 1.0e-4) * reach, 100.0),
                                             ((1.0 + 1.0e-4) * s.config.query_radius, 20.0)))

        def watched_stack(colliders, slot, body=s._stack_body):
            body(colliders, slot)
            entries = s._stack_list.numpy()
            got = s.broadphase.pairs()[0].astype(np.int64)[entries[1:1 + entries[0]]] @ [1 << 32, 1]
            near.detect(s.candidate)
            wide.detect(s.candidate)
            want, most = (b.pairs()[0].astype(np.int64) @ [1 << 32, 1] for b in (near, wide))
            assert np.isin(want, got).all() and len(np.unique(got)) == len(got), (
                f"the stack goes over {len(got)} pairs, not over all of the {len(want)} that lie against each other")
            assert np.isin(got, most).all(), "the stack goes over pairs farther apart than the query radius"
            stack.append(len(want))
        driver.capture, s._project, s._stack_body = False, watched, watched_stack
    for frame in range(frames):
        for step in range(driver.steps):
            k = frame * driver.steps + step
            driver.set_colliders(step, [E.half_space((0, 0, 0), (0, 1, 0)),
                                        E.sphere((0.0, 0.1 + 0.015 * min(k, 40), 0.0), 0.2, linear=(0.0, 0.015, 0.0))])
        _frame(driver, host, inverse_mass)
        out, length = out_of_way()
        if not watch:
            at_edge = max(at_edge, int((out >= edge).sum()))
        out = out.max()
        assert out <= ball * (1.0 + 1.0e-4), f"frame {frame}: a vertex is {1e3 * out:.3f} mm from its way"
        moved = max(moved, float(np.sqrt(length.max())))
        assert diagnostics.count_intersections(s.positions, driver.model) == 0, f"frame {frame}: crossings"
    assert not watch or (sum(stack) > 0) == s.config.stack, f"{len(stack)} stacks over {sum(stack)} pairs"
    searches = int(s.detections.numpy()[0]) - before + (int(s.nearby.searches.numpy()[0]) if s.nearby else 0)
    assert moved > ball, f"no way was longer than {1e3 * moved:.1f} mm: the hops were not tested"
    return searches, frames * driver.steps, at_edge, moved


def _cut_sphere_depth(positions, centre, radius, height):
    """How far each position is inside a sphere cut flat at ``height`` (its face facing down), 0 outside."""
    offset = positions.astype(np.float64) - np.asarray(centre, dtype=np.float64)
    return np.maximum(np.minimum(radius - np.linalg.norm(offset, axis=1), positions[:, 1] - height), 0.0)


def test_cut_sphere_presses_the_cloth():
    """A sphere cut flat 2 mm above the ground comes down on a sheet lying on it, presses it, carries it
    sideways and lifts off: no vertex ends a frame inside it or under the ground, no crossing."""
    side, radius, face = 41, 0.3, 0.002
    driver, host, inverse_mass, rest = _sheet(side, 0.002)
    ground = E.half_space((0, 0, 0), (0, 1, 0), friction=0.65)
    centre = np.array([0.0, 0.45, 0.0])
    path = ([np.array([0.0, -0.03, 0.0])] * 9 + [np.zeros(3)] * 3 + [np.array([0.01, 0.0, 0.0])] * 10
            + [np.zeros(3)] * 2 + [np.array([0.0, 0.03, 0.0])] * 6)
    under = np.abs(rest[:, 0]) + np.abs(rest[:, 2]) < 0.1  # under the face once it is down
    deepest, lowest, moved = 0.0, np.inf, 0.0
    for index, move in enumerate(path):
        start = centre.copy()
        centre = centre + move
        for step in range(driver.steps):
            at = start + (step + 1) / driver.steps * move
            driver.set_colliders(step, [ground, E.cut_sphere(at, radius, (0, -1, 0), at[1] - face, friction=0.4,
                                                             face_friction=2.0, linear=move / driver.steps)])
        positions = _frame(driver, host, inverse_mass)
        assert np.isfinite(positions).all()
        deepest = max(deepest, float(_cut_sphere_depth(positions, centre, radius, face).max()))
        lowest = min(lowest, float(positions[:, 1].min()))
        if index == 23:  # the end of the move sideways
            moved = float(np.median(positions[under, 0] - rest[under, 0]))
    assert lowest > -1.0e-5, f"a vertex {-lowest:.2e} m under the ground"
    assert deepest < 1.0e-5, f"a vertex {deepest:.2e} m inside the cut sphere"
    assert moved > 0.05, f"the pressed cloth went {moved:.3f} m of the 0.1 m the face went"
    assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    return f"deepest inside {deepest:.1e} m, lowest {lowest:+.1e} m, pressed cloth carried {moved:.3f} of 0.1 m"


def test_cut_sphere_keeps_edges_out():
    """With ``face_edges``, the end under a cut sphere's flat face of an edge that runs into the solid through the
    face (its other end on the round part) starts the iterations where the edge crosses the plane of the face a
    contact radius outside the rim, the end going at most one ball in the step; an edge that lies along the face
    (its upper end on the face within rounding), one that crosses the plane outside the rim and one under the face
    are left as they are."""
    radius, face, contact = 0.3, 0.002, 0.002
    centre = np.array([0.0, 0.093, 0.0])
    cut = centre[1] - face
    rim = math.sqrt(radius * radius - cut * cut)
    down = (0.02 - centre[1]) / radius
    on_round = centre + (radius + 0.001) * np.array([math.sqrt(1.0 - down * down), down, 0.0])
    points = np.array([[rim - 0.05, 0.001, 0.0],  # 0: under the face, its edge to 1 runs through the solid
                       on_round,  # 1: on the round part, 20 mm up
                       [rim + 0.05, 0.001, 0.0],  # 2: on the ground outside the rim (edge 1-2 crosses outside it)
                       [0.0, 0.001, rim - 0.1],  # 3: under the face, its edge to 4 lies along the face
                       [0.0, face + 1.0e-7, rim - 0.11],  # 4: on the face, inside the sphere by rounding
                       [rim - 0.12, 0.001, 0.01]], dtype=np.float32)  # 5: under the face, edge 5-0 under it too
    edges = np.array([[0, 1], [1, 2], [3, 4], [5, 0]], dtype=np.int32)
    colliders = wp.array([E.half_space((0, 0, 0), (0, 1, 0), contact_radius=contact),
                          E.cut_sphere(tuple(centre), radius, (0, -1, 0), cut, contact_radius=contact)],
                         dtype=E.Collider, device="cpu")
    guess = wp.array(points, dtype=wp.vec3, device="cpu")
    push = wp.zeros(len(points), dtype=float, device="cpu")
    wp.launch(S._rim_edges, dim=len(edges), inputs=[colliders, wp.array(edges, dtype=wp.int32, device="cpu"), guess,
                                                     1.0, push], device="cpu")
    wp.launch(S._rim_apply, dim=len(points), inputs=[colliders, push, guess], device="cpu")
    got = guess.numpy().astype(np.float64)
    moved = np.linalg.norm(got - points, axis=1)
    assert (moved[1:] == 0.0).all(), f"vertices that are no lower end of an edge through the solid moved {moved}"
    low, high = got[0], got[1]
    s = (face - low[1]) / (high[1] - low[1])
    crossing = math.hypot(*(low + s * (high - low))[[0, 2]])
    assert abs(crossing - (rim + contact)) < 1.0e-5, f"the edge crosses the plane {crossing - rim:+.2e} m from the rim"
    assert abs(got[0, 1] - points[0, 1]) < 1.0e-7 and abs(got[0, 2]) < 1.0e-7, "the end did not go straight out"
    ball = 0.01
    guess = wp.array(points, dtype=wp.vec3, device="cpu")
    push.zero_()
    wp.launch(S._rim_edges, dim=len(edges), inputs=[colliders, wp.array(edges, dtype=wp.int32, device="cpu"), guess,
                                                     ball, push], device="cpu")
    wp.launch(S._rim_apply, dim=len(points), inputs=[colliders, push, guess], device="cpu")
    held = np.linalg.norm(guess.numpy().astype(np.float64) - points, axis=1)
    assert abs(held[0] - ball) < 1.0e-6 and (held[1:] == 0.0).all(), f"held to {ball} m, the ends moved {held}"
    return f"the end under the face went {moved[0]:.4f} m out (it was {rim - points[0, 0]:.3f} m inside the rim)"


def test_pair_lists_grow():
    """Pair lists far too short: a frame that runs out of room is run again with longer lists, and it goes on."""
    side = 81
    driver, host, inverse_mass, rest = _sheet(side, 1.0, query_radius=0.018, vt_capacity=1000, ee_capacity=1500,
                                              dat_slide=True)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0)), E.sphere((0.0, 0.5, 0.0), 0.35)])
    for frame in range(90):
        positions = _frame(driver, host, inverse_mass)
        if frame % 6 == 5:
            assert diagnostics.count_intersections(driver.positions, driver.model) == 0, f"crossing at frame {frame}"
    statistics = driver.solver.statistics()
    assert driver.grown >= 2, f"the lists grew {driver.grown} times"
    assert not driver.stalled and statistics["incomplete"] == 0
    assert statistics["vt_pairs"] <= statistics["vt_capacity"] and statistics["ee_pairs"] <= statistics["ee_capacity"]
    assert positions[:, 1].min() < 0.05, "the sheet did not reach the ground"
    # The lists of pairs left to float64 grow alone, to twice what a projection asked for.
    solver, lists, asked = driver.solver, driver.solver.broadphase, 3 * driver.solver._slide_ee.close_capacity
    solver.needs.assign(np.array([0, 0, 0, 0, 0, 0, asked], np.int32))
    assert solver.grow_pairs() and solver.broadphase is lists and not solver.needs.numpy().any()
    long = solver._slide_ee.close_capacity
    assert long >= min(2 * asked, lists.ee_capacity)
    _frame(driver, host, inverse_mass)
    # None gets shorter when another grows, nor in a solver made anew.
    solver.needs.assign(np.array([0, 0, 0, 0, 0, 1, 0], np.int32))
    assert solver.grow_pairs() and solver._slide_ee.close_capacity == long
    solver.needs.assign(np.array([1, lists.vt_capacity + 1, 0, 0, 0, 0, 0], np.int32))
    assert solver.grow_pairs() and solver.broadphase is not lists and solver._slide_ee.close_capacity == long
    assert not driver.remesh(driver.model.faces, np.arange(len(rest))) and driver.solver is not solver
    assert driver.solver._slide_ee.close_capacity == long
    _frame(driver, host, inverse_mass)
    return (f"grown {driver.grown} times to {statistics['vt_capacity']} + {statistics['ee_capacity']} pairs "
            f"({statistics['vt_pairs']} + {statistics['ee_pairs']} in use)")


def test_pair_lists_at_their_limit():
    """Lists that cannot grow enough: the cloth stands still, says so, and a reset starts it again."""
    side = 81
    driver, host, inverse_mass, rest = _sheet(side, 1.0, query_radius=0.018, vt_capacity=1000, ee_capacity=1500)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0)), E.sphere((0.0, 0.5, 0.0), 0.35)])
    driver.solver.grow_pairs = lambda: NedoSolver.grow_pairs(driver.solver, limit=2000)
    for _ in range(60):
        positions = _frame(driver, host, inverse_mass).copy()
    assert driver.stalled, "the driver does not report the stall"
    for _ in range(5):
        later = _frame(driver, host, inverse_mass)
    assert np.array_equal(positions, later), "the cloth moved with incomplete pair lists"
    assert diagnostics.count_intersections(driver.positions, driver.model) == 0
    host.assign(rest)  # the host moves the cloth itself: its pairs fit again
    for _ in range(3):
        _frame(driver, host, inverse_mass)
    assert not driver.stalled, "the driver still reports a stall after the pairs fit again"
    driver.reset()
    host.assign(rest)
    for _ in range(5):
        positions = _frame(driver, host, inverse_mass)
    assert not driver.stalled
    assert positions[:, 1].max() < rest[:, 1].max() - 1.0e-3, "the cloth does not fall after the reset"
    return "stands still at the limit, falls again after a reset"


def test_step_between_two_colliders():
    """The collider clip between two colliders: what one takes off a step used to point back into the other
    (two half-spaces at an acute angle, two round bodies), and the vertex ended millimetres inside. No step
    may take a point that is outside to the inside of a collider."""
    rng = np.random.default_rng(5)
    count = 200000
    root = np.sqrt(3.0) / 2.0
    cases = []
    # A trough of 60 degrees: the free side of both planes is 0 <= angle <= 60 degrees about the z axis.
    angle = rng.uniform(0.0, np.pi / 3.0, count)
    reach = 10 ** rng.uniform(-6.0, -1.0, count)
    points = np.stack((reach * np.cos(angle), reach * np.sin(angle), rng.uniform(-0.1, 0.1, count)), 1)
    cases.append(("trough of 60 degrees", points,
                  [E.half_space((0, 0, 0), (0, 1, 0)), E.half_space((0, 0, 0), (root, -0.5, 0))],
                  [("plane", (0, 0, 0), (0, 1, 0), 0.0), ("plane", (0, 0, 0), (root, -0.5, 0), 0.0)]))
    # Two spheres that touch, and a sphere touching a cylinder: points around the place where they meet.
    points = np.stack((rng.uniform(-0.05, 0.05, count), 0.3 + rng.uniform(-0.1, 0.1, count),
                       rng.uniform(-0.05, 0.05, count)), 1)
    cases.append(("two spheres", points, [E.sphere((-0.3, 0.3, 0), 0.3), E.sphere((0.3, 0.3, 0), 0.3)],
                  [("sphere", (-0.3, 0.3, 0), (0, 0, 1), 0.3), ("sphere", (0.3, 0.3, 0), (0, 0, 1), 0.3)]))
    cases.append(("sphere and cylinder", points,
                  [E.sphere((-0.3, 0.3, 0), 0.3), E.cylinder((0.3, 0.3, 0), (0, 0, 1), 0.3)],
                  [("sphere", (-0.3, 0.3, 0), (0, 0, 1), 0.3), ("cylinder", (0.3, 0.3, 0), (0, 0, 1), 0.3)]))
    notes = []
    for name, points, colliders, shapes in cases:
        points = points.astype(np.float32)
        steps = rng.normal(size=(count, 3))
        steps *= (10 ** rng.uniform(-6.0, 0.0, count) / np.linalg.norm(steps, axis=1))[:, None]
        steps = steps.astype(np.float32)
        displacement = wp.array(steps, dtype=wp.vec3)
        wp.launch(S._clip_to_colliders, dim=count,
                  inputs=[wp.array(points, dtype=wp.vec3), E.collider_array(colliders, capacity=4), 0.85,
                          displacement])
        clipped = displacement.numpy().astype(np.float64)
        ends = points.astype(np.float64) + clipped
        start = _point_distances(points.astype(np.float64), shapes)
        end = _point_distances(ends, shapes)
        outside = (start > 0.0).all(axis=1)
        allowed = 2.0e-7 * np.linalg.norm(steps.astype(np.float64), axis=1) + 1.0e-9  # float32 dot products
        inside = outside & (end.min(axis=1) < -allowed)
        assert not inside.any(), (f"{name}: {int(inside.sum())} of {int(outside.sum())} points end inside a "
                                  f"collider, up to {-end.min(axis=1)[inside].min():.2e} m")
        moved = float((np.linalg.norm(clipped[outside], axis=1) > 0.0).mean())
        assert moved > 0.5, f"{name}: only {moved:.0%} of the steps are left"
        notes.append(f"{name}: {int(outside.sum())} points, least end distance {end.min(axis=1)[outside].min():+.1e} m")
    return "; ".join(notes)


def _nearest_allowed(steps, normals, rooms):
    """The step nearest to each of ``steps`` [n, 3] that goes toward no plane ``k`` by more than its room:
    ``-normals[k] . step <= rooms[k]``. Float64, by trying every set of planes the answer can lie on."""
    count = len(steps)
    best = np.full((count, 3), np.nan)
    least = np.full(count, np.inf)
    for size in range(0, min(len(normals), 3) + 1):
        for chosen in itertools.combinations(range(len(normals)), size):
            trial = steps.copy()
            ok = np.ones(count, dtype=bool)
            if size:
                planes = np.stack([-normals[k] for k in chosen], 1)  # [n, size, 3]
                excess = (planes @ steps[:, :, None])[:, :, 0] - np.stack([rooms[k] for k in chosen], 1)
                gram = planes @ planes.transpose(0, 2, 1)
                sound = np.abs(np.linalg.det(gram)) > 1.0e-12
                weight = np.zeros_like(excess)
                weight[sound] = np.linalg.solve(gram[sound], excess[sound][:, :, None])[:, :, 0]
                trial = steps - (planes.transpose(0, 2, 1) @ weight[:, :, None])[:, :, 0]
                ok = sound & (weight >= -1.0e-12).all(axis=1)
            for normal, room in zip(normals, rooms):
                ok &= -(normal * trial).sum(axis=1) <= room + 1.0e-12 * (1.0 + np.linalg.norm(steps, axis=1))
            off = np.linalg.norm(trial - steps, axis=1)
            better = ok & (off < least)
            best[better] = trial[better]
            least[better] = off[better]
    return best


def _cut_surface(offset, face, radius, cut):
    """Signed distance and outward normal of a sphere cut flat ``cut`` from its centre (face normal ``face``):
    the nearer of the round part and the face disc outside, the shallower of the two inside."""
    rim = np.sqrt(max(radius * radius - cut * cut, 0.0))
    length = np.linalg.norm(offset, axis=1)
    height = offset @ face
    across = offset - height[:, None] * face
    spread = np.linalg.norm(across, axis=1)
    disc = cut * face + across * np.minimum(1.0, rim / np.maximum(spread, 1e-300))[:, None]
    to_disc = np.linalg.norm(offset - disc, axis=1)
    to_ball = np.where(radius * height <= cut * length, np.abs(length - radius), np.inf)
    outside = (length > radius) | (height > cut)
    use_disc = np.where(outside, to_disc <= to_ball, cut - height <= radius - length)
    surface = np.where(use_disc[:, None], disc, radius * offset / length[:, None])
    distance = np.where(outside, np.minimum(to_disc, to_ball), -np.minimum(cut - height, radius - length))
    normal = np.where(outside[:, None], (offset - surface) / np.maximum(np.abs(distance), 1e-300)[:, None],
                      np.where(use_disc[:, None], face, offset / length[:, None]))
    return distance, normal


def _surface(shape, positions):
    """Signed distance and outward normal of a collider ``(kind, point, direction, radius[, cut])`` at each
    position."""
    kind, point, direction, radius = shape[:4]
    offset = positions - np.asarray(point, dtype=np.float64)
    axis = np.asarray(direction, dtype=np.float64)
    if kind == "cut":
        return _cut_surface(offset, axis / np.linalg.norm(axis), radius, shape[4])
    if kind == "plane":
        return offset @ axis, np.broadcast_to(axis, positions.shape)
    if kind == "cylinder":
        offset = offset - (offset @ axis)[:, None] * axis
    length = np.linalg.norm(offset, axis=1)
    return length - radius, offset / length[:, None]


LOST_LIMIT = 20  # measured: 0 or 1 in every set; before the nearest step was searched, 960 to 14000


def test_step_on_one_collider_next_to_another():
    """A vertex on a collider (or a millimetre off it, where the penalty holds cloth) whose step also
    reaches for another collider nearby: a ball resting on the ground, two balls, a ball and a rod, two
    planes; a vertex pinched in the gap under a ball or between two planes that nearly face each other;
    three colliders at once. Going through the colliders in turn left a step that one of them refused, and
    the vertex lost all of it, although the nearest step that all accept was most of what it asked for.
    The step is compared with that nearest step, worked out in float64. No step may be longer than twice
    the one asked for, nor end farther from it than no step at all: with three colliders the search for
    that nearest step returned steps of centimetres for steps of millimetres."""
    rng = np.random.default_rng(21)
    count = 200000
    gamma = 0.85
    radius = 0.3
    ball, ball_shape = E.sphere((0.0, radius, 0.0), radius), ("sphere", (0.0, radius, 0.0), (0, 0, 1), radius)
    ground, ground_shape = E.half_space((0, 0, 0), (0, 1, 0)), ("plane", (0, 0, 0), (0, 1, 0), 0.0)

    def on_ball(low, high, least_gap, most_gap):
        """Points around the lower part of the ball, ``least_gap`` to ``most_gap`` from its surface."""
        polar = np.radians(rng.uniform(low, high, count))  # from straight down
        turn = rng.uniform(0.0, 2.0 * np.pi, count)
        normal = np.stack((np.sin(polar) * np.cos(turn), -np.cos(polar), np.sin(polar) * np.sin(turn)), 1)
        return np.array([0.0, radius, 0.0]) + (radius + rng.uniform(least_gap, most_gap, count))[:, None] * normal

    def around(point, reach):
        return np.asarray(point) + rng.uniform(-reach, reach, (count, 3))

    def onto(shape, points, least_gap, most_gap):
        """``points`` moved along the collider's normal to ``least_gap`` .. ``most_gap`` from its surface."""
        distance, normal = _surface(shape, points)
        return points + (rng.uniform(least_gap, most_gap, count) - distance)[:, None] * normal

    left = ("sphere", (-0.3, 0.3, 0.0), (0, 0, 1), 0.3)
    right = ("sphere", (0.3, 0.3, 0.0), (0, 0, 1), 0.3)
    rod = ("cylinder", (0.3, 0.3, 0.0), (0, 0, 1), 0.3)
    cases = [("on a ball resting on the ground", [ball, ground], [ball_shape, ground_shape],
              on_ball(2.0, 60.0, -1.0e-6, 1.0e-6)),
             ("a millimetre off that ball", [ball, ground], [ball_shape, ground_shape],
              on_ball(2.0, 60.0, 1.0e-4, 2.0e-3)),
             ("on one of two balls", [E.sphere(left[1], 0.3), E.sphere(right[1], 0.3)], [left, right],
              onto(left, around((0.0, 0.3, 0.0), 0.05), -1.0e-6, 1.0e-6)),
             ("on a ball next to a rod", [E.sphere(left[1], 0.3), E.cylinder(rod[1], (0, 0, 1), 0.3)], [left, rod],
              onto(left, around((0.0, 0.3, 0.0), 0.05), -1.0e-6, 1.0e-6))]
    for degrees in (60.0, 20.0, 150.0, 120.0):  # the last two are creases: the two clips in turn overshoot there
        tilt = np.radians(degrees)
        side = (np.sin(tilt), -np.cos(tilt), 0.0)
        reach = 10 ** rng.uniform(-4.0, -1.0, count)  # on the ground, this far from the line where they meet
        points = np.stack((reach, rng.uniform(-1.0e-6, 1.0e-6, count), rng.uniform(-0.1, 0.1, count)), 1)
        cases.append((f"on one side of a trough of {degrees:.0f} degrees",
                      [ground, E.half_space((0, 0, 0), side)], [ground_shape, ("plane", (0, 0, 0), side, 0.0)],
                      points))
    # Pinched: both colliders within a fraction of a millimetre, their normals nearly opposite.
    gap = 3.0e-4
    lifted = ("sphere", (0.0, radius + gap, 0.0), (0, 0, 1), radius)
    out = 10 ** rng.uniform(-3.0, -1.5, count)  # from the point under the ball
    turn = rng.uniform(0.0, 2.0 * np.pi, count)
    cases.append(("pinched in a gap of 0.3 mm under a ball", [E.sphere(lifted[1], radius), ground],
                  [lifted, ground_shape],
                  np.stack((out * np.cos(turn), rng.uniform(2.0e-5, gap - 2.0e-5, count), out * np.sin(turn)), 1)))
    tilt = np.radians(1.0)
    lid = (np.sin(tilt), -np.cos(tilt), 0.0)
    along = rng.uniform(0.0, 0.05, count)
    cases.append(("between two planes that face each other at 1 degree",
                  [ground, E.half_space((0.0, 1.0e-3, 0.0), lid)], [ground_shape, ("plane", (0.0, 1.0e-3, 0.0), lid, 0.0)],
                  np.stack((along, rng.uniform(0.02, 0.98, count) * (1.0e-3 + along * np.tan(tilt)),
                            rng.uniform(-0.1, 0.1, count)), 1)))
    # A sphere cut flat 2 mm above the ground: pinched between its face and the ground, and around its rim.
    face = 2.0e-3
    flat_centre = (0.0, 0.25, 0.0)
    flat = ("cut", flat_centre, (0, -1, 0), 0.5, flat_centre[1] - face)
    flat_body = E.cut_sphere(flat_centre, 0.5, (0, -1, 0), flat_centre[1] - face)
    rim = np.sqrt(0.25 - (flat_centre[1] - face) ** 2)
    out = rim * np.sqrt(rng.uniform(0.0, 1.0, count))
    cases.append(("pinched in the gap of 2 mm under a flat face", [flat_body, ground], [flat, ground_shape],
                  np.stack((out * np.cos(turn), rng.uniform(2.0e-5, face - 2.0e-5, count), out * np.sin(turn)), 1)))
    out = rim + rng.uniform(-0.01, 0.01, count)
    cases.append(("around the rim of a flat face", [flat_body, ground], [flat, ground_shape],
                  onto(flat, np.stack((out * np.cos(turn), rng.uniform(0.0, 0.01, count), out * np.sin(turn)), 1),
                       -1.0e-6, 1.0e-4)))
    # Three colliders.
    wall = (-1.0, 0.0, 0.0)
    cases.append(("on a ball on the ground with a wall through it",
                  [ball, ground, E.half_space((0.25, 0.0, 0.0), wall)],
                  [ball_shape, ground_shape, ("plane", (0.25, 0.0, 0.0), wall, 0.0)],
                  onto(ball_shape, around((0.25, 0.15, 0.0), 0.05), -1.0e-4, 1.0e-4)))
    cases.append(("on one of two balls on the ground",
                  [E.sphere(left[1], 0.3), E.sphere(right[1], 0.3), ground], [left, right, ground_shape],
                  onto(left, around((0.0, 0.3, 0.0), 0.05), -1.0e-6, 1.0e-6)))
    cases.append(("under two balls on the ground",
                  [E.sphere(left[1], 0.3), E.sphere(right[1], 0.3), ground], [left, right, ground_shape],
                  onto(ground_shape, around((0.0, 0.0, 0.0), 0.05), -1.0e-6, 1.0e-3)))
    cases.append(("on a ball between two walls",
                  [ball, E.half_space((0.3, 0.0, 0.0), wall), E.half_space((-0.3, 0.0, 0.0), (1.0, 0.0, 0.0))],
                  [ball_shape, ("plane", (0.3, 0.0, 0.0), wall, 0.0), ("plane", (-0.3, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0)],
                  onto(ball_shape, around((0.3, 0.3, 0.0), 0.05), -1.0e-4, 1.0e-4)))
    # The ground with two ramps of 30 degrees that rise toward -x and -z: an obtuse corner.
    ramp_x, ramp_z = (0.5, np.sqrt(0.75), 0.0), (0.0, np.sqrt(0.75), 0.5)
    corner = np.stack((10 ** rng.uniform(-4.0, -1.0, count), rng.uniform(-1.0e-6, 1.0e-6, count),
                       10 ** rng.uniform(-4.0, -1.0, count)), 1)
    cases.append(("on the ground in an obtuse corner of two ramps",
                  [ground, E.half_space((0, 0, 0), ramp_x), E.half_space((0, 0, 0), ramp_z)],
                  [ground_shape, ("plane", (0, 0, 0), ramp_x, 0.0), ("plane", (0, 0, 0), ramp_z, 0.0)], corner))
    notes = []
    most = metres = 0
    # Steps of the size a cloth makes, then steps of up to 10 m on three colliders: what is left of those
    # by shortening the whole step ended farther from the step asked for than no step.
    for name, colliders, shapes, points, sizes in ([case + ((-5.0, -1.0),) for case in cases]
                                                    + [case + ((-1.0, 1.0),) for case in cases if len(case[1]) > 2]):
        points = points.astype(np.float32)
        steps = rng.normal(size=(count, 3))
        steps = (steps * (10 ** rng.uniform(*sizes, count) / np.linalg.norm(steps, axis=1))[:, None]).astype(np.float32)
        displacement = wp.array(steps, dtype=wp.vec3)
        wp.launch(S._clip_to_colliders, dim=count,
                  inputs=[wp.array(points, dtype=wp.vec3), E.collider_array(colliders, capacity=4), gamma,
                          displacement])
        clipped = displacement.numpy().astype(np.float64)
        where, asked = points.astype(np.float64), steps.astype(np.float64)
        eps = np.maximum(1.0e-6, 4.0 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(where).max(axis=1)))
        surfaces = [_surface(shape, where) for shape in shapes]
        nearest = _nearest_allowed(asked, [normal for _, normal in surfaces],
                                   [gamma * np.maximum(distance - eps, 0.0) for distance, _ in surfaces])
        length = np.linalg.norm(nearest, axis=1)
        worth = length > 0.5 * np.linalg.norm(asked, axis=1)
        lost = int((worth & (np.linalg.norm(clipped, axis=1) < 0.5 * length)).sum())
        start = np.stack([distance for distance, _ in surfaces], 1)
        end = _point_distances(where + clipped, shapes)
        allowed = 2.0e-7 * np.linalg.norm(asked, axis=1) + 1.0e-9  # float32 dot products
        inside = (start > 0.0).all(axis=1) & (end.min(axis=1) < -allowed)
        assert not inside.any(), f"{name}: {int(inside.sum())} points end inside a collider"
        # ... and the kernel's own tolerance for what a clip leaves of the part it took off
        deeper = (end < np.minimum(start, 0.0) - 5.0 * allowed[:, None]).any(axis=1)
        assert not deeper.any(), f"{name}: {int(deeper.sum())} points end deeper inside a collider than they were"
        size = np.linalg.norm(asked, axis=1)
        long = int((np.linalg.norm(clipped, axis=1) > 2.0 * size).sum())
        assert long == 0, f"{name}: {long} steps are more than twice as long as the step asked for"
        far = int((np.linalg.norm(clipped - asked, axis=1) > (1.0 + 1.0e-4) * size).sum())
        assert far == 0, f"{name}: {far} steps end farther from the step asked for than no step"
        # ... and between two planes no step is given up where the nearest allowed one gets 10 % nearer.
        stopped = int(((np.abs(clipped).max(axis=1) == 0.0)
                       & (np.linalg.norm(nearest - asked, axis=1) < 0.9 * size)).sum())
        assert "trough" not in name or stopped == 0, f"{name}: {stopped} steps are no step where one is worth making"
        if sizes[1] > 0.0:  # the limit below is for the steps of a cloth
            metres = max(metres, lost)
            continue
        most = max(most, lost)  # before: 960 to 14000 in every set
        notes.append(f"{name} {lost}")
    summary = (f"steps of {count} that lose more than half of what they may keep: " + ", ".join(notes)
               + f"; of steps of 0.1 to 10 m on three colliders, up to {metres}")
    assert most <= LOST_LIMIT, summary
    return summary


def _point_distances(positions, colliders):
    """Signed distance of every position to each collider ``(kind, point, direction, radius)``: ``[n, k]``."""
    out = []
    for shape in colliders:
        kind, point, direction, radius = shape[:4]
        offset = positions - np.asarray(point, dtype=np.float64)
        axis = np.asarray(direction, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        if kind == "cut":
            out.append(_cut_surface(offset, axis, radius, shape[4])[0])
        elif kind == "plane":
            out.append(offset @ axis)
        elif kind == "sphere":
            out.append(np.linalg.norm(offset, axis=1) - radius)
        else:
            out.append(np.linalg.norm(offset - (offset @ axis)[:, None] * axis, axis=1) - radius)
    return np.stack(out, 1)


def test_a_vertex_metres_away_for_a_frame():
    """One free vertex written 10 m away for a frame, then every position put back: the step scales of the
    optimiser ran away (to exp(+5) m per iteration) and the cloth tore itself apart afterwards. They have a
    ceiling now."""
    side = 41
    driver, host, inverse_mass, rest = _sheet(side, 0.01)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0), friction=0.65)])
    for _ in range(30):
        calm = _frame(driver, host, inverse_mass).copy()
    wild = calm.copy()
    wild[(side // 2) * side + side // 2, 0] = 10.0
    host.assign(wild)
    _frame(driver, host, inverse_mass)
    assert driver.solver.log_scale.numpy().max() <= N.MAX_LOG_SCALE + 1.0e-6
    host.assign(calm)
    worst = 1.0
    for _ in range(30):
        positions = _frame(driver, host, inverse_mass)
        assert np.isfinite(positions).all()
        worst = max(worst, diagnostics.strain_summary(positions, driver.model)["max"])
    # Over 110 runs the largest ratio was 1.1 to 1.5, with 1.8 once and 2.8 once; without the ceiling it is
    # 27 to 51.
    assert worst < 6.0, f"after the positions were put back, an edge stretched to {worst:.1f} times its length"
    return f"largest edge ratio in the 30 frames after: {worst:.2f}"


def test_slide_along_one_collider():
    """A vertex on a collider's surface, or inside it, whose step goes into the surface far more than
    along it, keeps the part along it. The pass that settles two colliders against each other took that
    part away as well: what float32 left of the part into the surface was more than its tolerance."""
    rng = np.random.default_rng(12)
    count = 200000
    centre, radius = np.array([0.1, 0.5, -0.2]), 0.5
    tilt = np.array([0.3, 1.0, -0.2]) / np.linalg.norm([0.3, 1.0, -0.2])
    notes = []
    for name, collider in (("sphere", E.sphere(tuple(centre), radius)),
                           ("tilted plane", E.half_space((0.0, 0.05, 0.0), tuple(tilt)))):
        for low, high in ((-1.0e-2, -1.0e-6), (-1.0e-6, 0.0), (0.0, 1.0e-6), (1.0e-6, 2.0e-3)):
            depth = rng.uniform(low, high, count)
            if name == "sphere":
                normal = rng.normal(size=(count, 3))
                normal /= np.linalg.norm(normal, axis=1)[:, None]
                points = centre + (radius + depth)[:, None] * normal
            else:
                normal = np.broadcast_to(tilt, (count, 3))
                points = rng.uniform(-2.0, 2.0, (count, 3))
                points += (depth - (points - [0.0, 0.05, 0.0]) @ tilt)[:, None] * tilt
            along = rng.normal(size=(count, 3))
            along -= (along * normal).sum(axis=1)[:, None] * normal
            along /= np.linalg.norm(along, axis=1)[:, None]
            into = 10 ** rng.uniform(-5.0, -1.0, count)
            slide = into * 10 ** rng.uniform(-5.0, 0.0, count)
            displacement = wp.array((slide[:, None] * along - into[:, None] * normal).astype(np.float32), dtype=wp.vec3)
            wp.launch(S._clip_to_colliders, dim=count,
                      inputs=[wp.array(points.astype(np.float32), dtype=wp.vec3),
                              E.collider_array([collider], capacity=4), 0.85, displacement])
            kept = (displacement.numpy().astype(np.float64) * along).sum(axis=1) / slide
            lost = int((kept < 0.9).sum())
            # A few slides a hundred thousand times smaller than the step into the surface still go.
            assert lost <= 20, (f"{name}, {low:+.0e} to {high:+.0e} m from the surface: {lost} of {count} "
                                f"slides lost")
            notes.append(lost)
    return f"8 sets of {count} steps on a sphere and a tilted plane: {sum(notes)} slides lost"


def test_non_finite_colliders_and_gradients():
    """A collider that is no collider is refused (a field that is not finite in float32, an unknown kind, a
    direction that is not a unit vector, a negative radius, stiffness or friction), and an iteration whose
    gradient is not finite leaves the optimiser history as it was (one frame with a sphere of infinite
    radius froze the cloth for good)."""
    driver, host, inverse_mass, rest = _sheet(21, 0.5)
    ground = E.half_space((0, 0, 0), (0, 1, 0))
    bad_colliders = []
    for bad in (float("inf"), float("nan"), 1.0e39):  # the last is finite in float64 only
        bad_colliders += [E.sphere((0.0, 0.2, 0.0), bad), E.sphere((bad, 0.2, 0.0), 0.1),
                          E.half_space((0, 0, 0), (0, 1, 0), linear=(0.0, bad, 0.0)),
                          E.sphere((0.0, 0.2, 0.0), 0.1, stiffness=bad)]
    unknown = E.sphere((0.0, 0.2, 0.0), 0.1)
    unknown.kind = 7
    flat = E.half_space((0, 0, 0), (0, 1, 0))
    flat.normal = wp.vec3(0.0, 0.0, 0.0)
    long_axis = E.cylinder((0.0, 0.2, 0.0), (0, 0, 1), 0.1)
    long_axis.normal = wp.vec3(0.0, 0.0, 2.0)
    bad_colliders += [unknown, flat, long_axis, E.sphere((0.0, 0.2, 0.0), -0.1),
                      E.sphere((0.0, 0.2, 0.0), 0.1, contact_radius=-0.001),
                      E.sphere((0.0, 0.2, 0.0), 0.1, stiffness=-1000.0),
                      E.half_space((0, 0, 0), (0, 1, 0), friction=-0.5)]
    refused = 0
    for collider in bad_colliders:
        try:
            driver.set_colliders(0, [ground, collider], key="a frame")
        except ValueError:
            refused += 1
    assert refused == len(bad_colliders), f"{refused} of {len(bad_colliders)} bad colliders refused"
    # A list that was refused leaves no trace: the next one is taken, with the same key as well.
    driver.set_colliders(0, [ground, E.sphere((0.0, 0.2, 0.0), 0.1)], key="a frame")
    assert driver.solver.colliders[0].numpy()["kind"].tolist()[:2] == [1, 2]
    # ... nor in the caller's structs: a normal off unit length ahead of a bad collider stays as it was.
    leaning = E.half_space((0, 0, 0), (0, 1, 0))
    leaning.normal = wp.vec3(0.0, 1.0007, 0.0)
    try:
        driver.set_colliders(0, [leaning, E.sphere((0.0, 0.2, 0.0), -0.1)])
        raise AssertionError("a sphere of negative radius was taken")
    except ValueError:
        pass
    assert float(leaning.normal[1]) == np.float32(1.0007), f"a refused list changed the caller's normal: {leaning.normal}"
    # A normal and an axis that are a little off unit length (the kernels take them for unit vectors) are
    # made unit, also in the caller's struct; one that is unit is left as it is, bit for bit.
    exact = E.half_space((0, 0, 0), (0.6, 0.8, 0.0))
    before = [float(x) for x in exact.normal]
    driver.set_colliders(0, [exact])
    assert [float(x) for x in exact.normal] == before
    tilted = E.half_space((0, 0, 0), (0, 1, 0))
    tilted.normal = wp.vec3(0.0, 0.9995, 0.0)
    rod = E.cylinder((0.0, 0.2, 0.0), (0, 0, 1), 0.1)
    rod.normal = wp.vec3(0.0, 0.0, 1.0008)
    driver.set_colliders(0, [tilted, rod])
    stored = driver.solver.colliders[0].numpy()["normal"][:2]
    assert np.abs(stored - [[0, 1, 0], [0, 0, 1]]).max() < 1e-7 and abs(tilted.normal[1] - 1.0) < 1e-7, stored
    # Colliders that come one by one are all taken (checking them used them up, and none was written).
    driver.set_colliders(0, iter([E.sphere((0.0, 0.2, 0.0), 0.1), ground]))
    assert driver.solver.colliders[0].numpy()["kind"].tolist()[:2] == [2, 1]
    solver = driver.solver
    n = solver.vertex_count
    kept = wp.array(np.full((n, 3), 0.25, dtype=np.float32), dtype=wp.vec3)
    update = wp.array(np.full((n, 3), 0.5, dtype=np.float32), dtype=wp.vec3)
    scale = wp.array(np.full(3, -7.0, dtype=np.float32), dtype=float)
    gradient = wp.array(np.full((n, 3), np.nan, dtype=np.float32), dtype=wp.vec3)
    applied = wp.zeros(n, dtype=wp.vec3)
    floor = wp.array(np.full(3, -20.0, dtype=np.float32), dtype=float)
    idle = wp.zeros(1, dtype=wp.int32)
    for rms, expect in ((float("inf"), (0.25, 0.5, -7.0)), (float("nan"), (0.25, 0.5, -7.0)), (1.0, None)):
        wp.launch(S._remember, dim=n, inputs=[idle, wp.array([rms], dtype=float), gradient, applied, floor,
                                              kept, update, scale])
        if expect is None:  # an iteration that counts: a gradient that is not finite is remembered as zero
            assert (kept.numpy() == 0.0).all() and (update.numpy() == 0.0).all() and (scale.numpy() == -20.0).all()
        else:
            assert ((kept.numpy() == expect[0]).all() and (update.numpy() == expect[1]).all()
                    and (scale.numpy() == expect[2]).all()), f"history changed by an iteration with rms {rms}"
    # The whole way: one NaN or infinite component in the gradient gives a root mean square that is not
    # finite (a maximum skips a NaN, and the value looked fine), and the history stays.
    for bad in (np.nan, np.inf):
        values = np.random.default_rng(2).normal(0.0, 1.0e-3, (n, 3)).astype(np.float32)
        values[n // 2, 1] = bad
        wp.copy(solver.gradient, wp.array(values, dtype=wp.vec3))
        before = [a.numpy().copy() for a in (solver.last_gradient, solver.last_update, solver.log_scale)]
        solver.network.forward(solver.gradient, solver.last_gradient, solver.last_update, solver.free,
                               solver.log_scale, solver.new_log_scale, solver.update)
        assert not np.isfinite(solver.network.rms.numpy()[0]), f"a gradient with a {bad} has a finite size"
        wp.launch(S._remember, dim=n, inputs=[solver.incomplete, solver.network.rms, solver.gradient,
                                              solver.scratch, solver.new_log_scale, solver.last_gradient,
                                              solver.last_update, solver.log_scale])
        after = [a.numpy() for a in (solver.last_gradient, solver.last_update, solver.log_scale)]
        assert all(np.array_equal(x, y) for x, y in zip(before, after)), f"a gradient with a {bad} is remembered"
        # The same component on a held vertex is not in the size, and the iteration counts: the next one,
        # with the vertex free again, must not find it in the history (its step scales fell to the floor).
        held = np.ones(n, dtype=np.int32)
        held[n // 2] = 0
        solver.network.forward(solver.gradient, solver.last_gradient, solver.last_update,
                               wp.array(held, dtype=wp.int32), solver.log_scale, solver.new_log_scale, solver.update)
        assert np.isfinite(solver.network.rms.numpy()[0])
        wp.launch(S._remember, dim=n, inputs=[solver.incomplete, solver.network.rms, solver.gradient,
                                              solver.scratch, solver.new_log_scale, solver.last_gradient,
                                              solver.last_update, solver.log_scale])
        assert np.isfinite(solver.last_gradient.numpy()).all(), f"a held vertex's {bad} gradient is remembered"
        values[n // 2, 1] = 0.0
        wp.copy(solver.gradient, wp.array(values, dtype=wp.vec3))
        solver.network.forward(solver.gradient, solver.last_gradient, solver.last_update, solver.free,
                               solver.log_scale, solver.new_log_scale, solver.update)
        assert np.isfinite(solver.update.numpy()).all() and solver.new_log_scale.numpy().min() > N.MIN_LOG_SCALE + 1.0
    return f"{refused} bad colliders refused; a non-finite gradient is not remembered"


def test_pointer_nowhere_pulls_nothing():
    """A pointer with a non-finite position pulls nothing and leaves no trace: the next frame, with the
    pointer back, pulls as if the bad frame had not been."""
    side = 41
    driver, host, inverse_mass, rest = _sheet(side, 1.0, gravity=0.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0))])
    centre = (side // 2) * side + side // 2
    ids, offsets = _patch(rest, centre)
    pointer = rest[centre].astype(np.float64) + [0.05, 0.03, 0.0]
    for bad in ((np.nan, 1.0, 0.0), (np.inf, 1.0, 0.0)):
        positions = _frame(driver, host, inverse_mass, [(np.array(bad), ids, offsets)])
        assert np.isfinite(positions).all()
        assert np.isfinite(driver.solver.last_gradient.numpy()).all(), "the history holds a non-finite gradient"
        assert driver.solver.log_scale.numpy().min() > -19.0, "the step scales fell to their floor"
        assert not driver._led, "the pointer that was nowhere is remembered"
    positions = _frame(driver, host, inverse_mass, [(pointer, ids, np.full_like(offsets, np.nan))])
    assert np.isfinite(positions).all() and not driver._led
    # A grabbed vertex whose host position is not finite (the host is not adopted there) is left out of
    # where the patch is.
    spoiled = host.numpy().copy()
    spoiled[ids[3]] = np.nan
    host.assign(spoiled)
    _frame(driver, host, inverse_mass, [(pointer, ids, offsets)])
    assert np.isfinite(driver.solver.last_gradient.numpy()).all(), "a grabbed vertex that is nowhere spoils the history"
    assert driver.solver.log_scale.numpy().min() > -19.0 and all(np.isfinite(v).all() for v in driver._led.values())
    for _ in range(20):
        positions = _frame(driver, host, inverse_mass, [(pointer, ids, offsets)])
    lag = float(np.linalg.norm((positions[ids] - offsets).mean(axis=0) - pointer))
    assert lag < 0.01, f"with the pointer back, the patch rests {lag:.3f} m from it"
    return f"patch {lag * 1e3:.1f} mm from the pointer 20 frames after it came back"


def test_a_pull_lifts_the_step_scales_when_its_pointer_first_moves():
    """With pull_wake, a pull lifts the step scales that are below the solver's initial one up to it, and leaves
    the others, when its pointer first goes farther than an edge of the cloth from where it pressed, and when its
    patch is farther from the pointer than the reach. A press, a pointer that trembles within an edge, the moves
    after the first, and a frame with no pull change none (see ClothDriver._pull_patches). Without pull_wake (the
    default) no case changes any, and the driver launches no kernel but the pull's. On the CPU and on the default
    device."""
    side = 21
    first = (side // 2) * side + side // 2
    second = first + 5
    launched = []
    launch = wp.launch

    def recorded(kernel, *args, **kwargs):
        launched.append(kernel)
        return launch(kernel, *args, **kwargs)

    for device in ("cpu", wp.get_device()):
        for wake in (True, False):
            driver, host, inverse_mass, rest = _sheet(side, 1.0, device=device, pull_wake=wake)
            scale = driver.solver.log_scale
            initial = np.float32(np.log(driver.config.initial_scale))
            low, lifted = (-20.0, -15.0, -5.0), (initial, initial, -5.0)

            def pull(k, rise):
                return rest[k].astype(np.float64) + [0.0, rise, 0.0], *_patch(rest, k)

            cases = (([], low, low, "no pull"),
                     ([pull(first, 0.0)], low, low, "a press"),
                     ([pull(first, 0.01)], low, low, "a tremor within an edge (3 cm)"),
                     ([pull(first, -0.01)], low, low, "the other way"),
                     ([pull(first, 0.04)], low, lifted, "its pointer's first move beyond an edge"),
                     ([pull(first, 0.08)], low, low, "its next move"),
                     ([pull(first, 0.08), pull(second, 0.0)], low, low, "a second press"),
                     ([pull(first, 0.08), pull(second, 0.04)], (-20.0, -6.0, -20.0), (initial, -6.0, initial),
                      "the second pointer's first move"),
                     ([pull(first, 0.08), pull(second, 0.04)], low, low, "both held"),
                     ([pull(first, 0.5), pull(second, 0.04)], low, lifted, "the first patch left beyond the reach"),
                     ([], low, low, "both let go"),
                     ([pull(first, 0.5)], low, lifted, "a press beyond the reach"))
            for pulls, before, after, name in cases:
                scale.assign(np.array(before, dtype=np.float32))
                launched.clear()
                wp.launch = recorded
                try:
                    driver._pull_patches(pulls, rest)
                finally:
                    wp.launch = launch
                got = scale.numpy()
                want = after if wake else before
                assert np.array_equal(got, np.array(want, dtype=np.float32)), (device, wake, name, before, got)
                others = [k for k in launched if k is not D._pull]
                if wake:
                    assert others == ([D._raise_scales] if after != before else []), (device, name, others)
                else:
                    assert not others, f"without pull_wake, {name} launched {others} ({device})"
    return (f"with pull_wake, scales below {float(initial):.2f} lifted to it at a pointer's first move beyond an "
            f"edge and beyond the reach, and only then; without it, never, and no kernel launched but the pull's")


def test_fast_collider_warning():
    """The warning is about a surface that advances on the cloth: not a plane sliding along itself or
    drawing back, not a cylinder moving along its axis, not a sphere that shrinks as fast as it moves. It is
    raised once, at the application's line."""
    driver, host, inverse_mass, rest = _sheet(11, 0.5)
    reach = driver.config.predictor_passes * driver.config.ball_radius
    quiet = [[E.half_space((0, 0, 0), (0, 1, 0), linear=(2.0 * reach, 0.0, 0.0))],
             [E.half_space((0, 0, 0), (0, 1, 0), linear=(0.0, -2.0 * reach, 0.0))],
             [E.cylinder((0.0, 0.2, 0.0), (0, 0, 1), 0.1, linear=(0.0, 0.0, 2.0 * reach))],
             [E.sphere((0.0, 0.2, 0.0), 0.1, growth=-1.2 * reach)],
             [E.sphere((0.0, 0.2, 0.0), 0.1, linear=(1.2 * reach, 0.0, 0.0), growth=-0.5 * reach)],
             [E.sphere((0.0, 0.2, 0.0), 0.1, linear=(0.5 * reach, 0.0, 0.0), growth=0.5 * reach)]]
    loud = [[E.half_space((0, 0, 0), (0, 1, 0), linear=(0.0, 1.01 * reach, 0.0))],
            [E.sphere((0.0, 0.2, 0.0), 0.1, linear=(0.6 * reach, 0.0, 0.0), growth=0.5 * reach)],
            [E.cylinder((0.0, 0.2, 0.0), (0, 0, 1), 0.1, linear=(1.01 * reach, 0.0, 5.0))]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for colliders in quiet:
            driver.set_colliders(0, colliders)
        assert not caught, f"warned about a collider that does not advance on the cloth: {caught[0].message}"
        driver.set_colliders(0, loud[0])
        assert len(caught) == 1 and caught[0].filename == __file__, [str(w.message) for w in caught]
        driver.set_colliders(0, loud[1])
        assert len(caught) == 1, "the warning is raised once per solver"
    # A list that is refused does not use the warning up.
    other, *_ = _sheet(11, 0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            other.set_colliders(0, loud[1] + [E.sphere((0.0, 0.2, 0.0), float("nan"))])
        except ValueError:
            pass
        # ... nor one that is too long, nor one for a step the solver does not have (-1 wrote the last step)
        for step, colliders in ((0, loud[1] * (other.config.max_colliders + 1)), (other.steps, loud[1]),
                                (-1, loud[1]), (0.5, loud[1]), (True, loud[1]), (None, loud[1])):
            before = [a.numpy().copy() for a in other.solver.colliders]
            try:
                other.set_colliders(step, colliders, key="same")
            except ValueError:
                pass
            else:
                raise AssertionError(f"{len(colliders)} colliders for step {step} were taken")
            assert all((a.numpy() == b).all() for a, b in zip(other.solver.colliders, before))
        assert not caught, "a list that is refused raised the warning"
        other.set_colliders(0, loud[1])
        assert len(caught) == 1
    for colliders in loud[1:]:
        other, *_ = _sheet(11, 0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            other.set_colliders(0, colliders)
            assert len(caught) == 1
    return (f"{len(quiet)} colliders that do not advance: silent; {len(loud)} that do: one warning per solver, at "
            f"the caller's line")


def _sign_of_volume(u, v, w, x) -> int:
    """Sign of the volume of the tetrahedron ``(u, v, w, x)``, in rational arithmetic (the test's own)."""
    u, v, w, x = ([Fraction(float(t)) for t in point] for point in (u, v, w, x))
    rows = [[s[k] - u[k] for k in range(3)] for s in (v, w, x)]
    value = sum(rows[0][i] * (rows[1][(i + 1) % 3] * rows[2][(i + 2) % 3] - rows[1][(i + 2) % 3] * rows[2][(i + 1) % 3])
                for i in range(3))
    return (value > 0) - (value < 0)


def _crossing_pairs(x, edges, faces):
    """Every (edge, triangle) pair without a common vertex that properly crosses, by exact arithmetic on
    every pair whose boxes meet: slow, and independent of the counter under test."""
    found = set()
    low_e, high_e = x[edges].min(axis=1), x[edges].max(axis=1)
    low_f, high_f = x[faces].min(axis=1), x[faces].max(axis=1)
    for e, (i, j) in enumerate(edges):
        near = np.nonzero(((low_f <= high_e[e]) & (high_f >= low_e[e])).all(axis=1) & (faces != i).all(axis=1)
                          & (faces != j).all(axis=1))[0]
        for f in near:
            a, b, c = x[faces[f]]
            if _sign_of_volume(a, b, c, x[i]) * _sign_of_volume(a, b, c, x[j]) >= 0:
                continue
            around = {_sign_of_volume(x[i], x[j], s, t) for s, t in ((a, b), (b, c), (c, a))}
            if around == {1} or around == {-1}:
                found.add((int(e), int(f)))
    return found


def test_crossing_counter():
    """The counter every "no crossing" above rests on: it finds the crossings of two sheets pushed through
    each other (the same pairs as exact arithmetic over every edge and triangle), with a candidate list that
    starts too short as well; an edge through the edge or the corner of a triangle, or ending on it, is a
    touch and not a crossing, to the last bit; and it gets through a large flat sheet, where every edge has
    coplanar neighbours."""
    side = 13
    low, triangles = grid_mesh(side, side, SPACING, origin=(0.0, 0.0, 0.0))
    high = low.copy()
    high[:, 1] = 0.3 * (high[:, 0] - 0.17) + 0.011 * np.sin(40.0 * high[:, 2])  # tilted and wavy, through y = 0
    high[:, 2] += 0.007
    points, faces = merge_meshes([(low, triangles), (high, triangles)])
    driver = ClothDriver(points, faces, material=Material(**MATERIAL))
    model = driver.model
    found = diagnostics.find_intersections(points, model)
    expected = _crossing_pairs(points.astype(np.float64), model.edges, model.faces)
    assert len(expected) > 20, f"the two sheets cross in {len(expected)} places only"
    assert {(int(e), int(f)) for e, f in found} == expected, f"{len(found)} found, {len(expected)} expected"
    short = diagnostics.find_intersections(points, model, capacity=3)
    assert {(int(e), int(f)) for e, f in short} == expected, "a short candidate list loses crossings"
    # Segments through a triangle a metre wide, 3 m from the origin: through its inside, through the middle
    # of an edge (a rounding to either side of it), through a corner, and ending on a corner.
    rng = np.random.default_rng(3)
    tri = (rng.uniform(-1.0, 1.0, (4000, 3, 3)) + rng.uniform(-3.0, 3.0, (4000, 1, 3))).astype(np.float32)
    a, b, c = (tri[:, k].astype(np.float64) for k in range(3))
    kind = np.arange(4000) % 4
    through = np.where((kind == 0)[:, None], (a + b + c) / 3.0, np.where((kind == 1)[:, None], 0.5 * (b + c), a))
    through = through.astype(np.float32).astype(np.float64)  # float32 coordinates, as the solver's
    reach = rng.normal(size=(4000, 3))
    start = (through - reach).astype(np.float32).astype(np.float64)
    end = np.where((kind == 3)[:, None], through, 2.0 * through - start).astype(np.float32).astype(np.float64)
    got = diagnostics._crosses(start, end, a, b, c)
    stacked = np.concatenate((start, end, a, b, c))
    edge_list = np.stack((np.arange(4000), 4000 + np.arange(4000)), 1)
    face_list = np.stack((8000 + np.arange(4000), 12000 + np.arange(4000), 16000 + np.arange(4000)), 1)
    want = np.zeros(4000, dtype=bool)
    for row in range(4000):  # each segment against its own triangle only
        want[row] = bool(_crossing_pairs(stacked, edge_list[row:row + 1], face_list[row:row + 1]))
    assert (got == want).all(), f"{int((got != want).sum())} of 4000 near-touching segments are told wrongly"
    assert want[kind == 0].all() and 0 < want[kind == 1].sum() < 1000, "the sample does not straddle the touch"
    # Segments that end inside their triangle, exactly on its plane, with coordinates so long (22 bits) that
    # float64 rounds the volume to something else than zero: a touch, which only exact arithmetic tells.
    whole = 4.0 * rng.integers(-(1 << 19), 1 << 19, (2000, 3, 3)).astype(np.float64)
    a, b, c = (whole[:, k] for k in range(3))
    on_plane = a + (b - a) / 4.0 + (c - a) / 2.0
    beyond = on_plane + rng.integers(-(1 << 20), 1 << 20, (2000, 3)).astype(np.float64)
    assert (np.concatenate((a, b, c, on_plane, beyond)).astype(np.float32) == np.concatenate((a, b, c, on_plane, beyond))).all()
    rounded = diagnostics._orient(a, b, c, on_plane)[0]
    assert (rounded != 0.0).mean() > 0.3, "float64 gets these volumes right: the sample tests nothing"
    for first, second in ((on_plane, beyond), (beyond, on_plane)):
        told = diagnostics._crosses(first, second, a, b, c)
        assert not told.any(), f"{int(told.sum())} of 2000 segments that end on their triangle are called crossings"
    lost = on_plane.copy()
    lost[::2, 1] = np.nan
    lost[1::2, 0] = np.inf
    assert not diagnostics._crosses(lost, beyond, a, b, c).any() and not diagnostics._crosses(beyond, lost, a, b, c).any()
    assert diagnostics.count_intersections(low, ClothDriver(low, triangles, material=Material(**MATERIAL)).model) == 0
    flat, flat_faces = grid_mesh(301, 301, SPACING, origin=(0.0, 1.0, 0.0))
    big = ClothDriver(flat, flat_faces, material=Material(**MATERIAL), self_contact=False)
    assert len(diagnostics.find_intersections(flat, big.model, capacity=1000)) == 0
    # The same sheet (smaller) in the plane x = y: level to the last bit, which float64 cannot tell.
    ramp, ramp_faces = grid_mesh(101, 101, SPACING, origin=(0.0, 1.0, 0.0))
    ramp[:, 1] = ramp[:, 0]
    tilted = ClothDriver(ramp, ramp_faces, material=Material(**MATERIAL), self_contact=False)
    assert len(diagnostics.find_intersections(ramp, tilted.model)) == 0
    return (f"{len(expected)} crossings of two sheets found, also from a list of 3; 4000 segments at the edge of "
            f"touching told exactly ({int(want.sum())} cross), 2000 that end on their triangle; a flat sheet of "
            f"90601 vertices, and a tilted one of 10201: 0")


def test_record_builds_every_graph():
    """After `record`, no frame of any number of time steps has a graph left to build, and the cloth is a new
    solver's."""
    driver, _, _, rest = _sheet(31, 1.0)
    solver = driver.solver
    names = ("positions", "velocity", "previous_velocity", "last_gradient", "last_update", "log_scale", "refresh")
    new = {name: getattr(solver, name).numpy().copy() for name in names}
    driver.record(every=True)
    for steps in range(1, driver.steps + 1):
        assert solver._graphs[steps].graph_exec is not None, f"the graph of {steps} time steps is not built"
    assert np.array_equal(driver.positions.numpy(), rest)
    for name in names:
        assert np.array_equal(getattr(solver, name).numpy(), new[name]), f"{name} differs from a new solver's"


def test_reset():
    """A reset gives back the state of a new solver: rest shape, no velocity, no optimiser history."""
    side = 31
    driver, host, inverse_mass, rest = _sheet(side, 1.0)
    _colliders(driver, [E.half_space((0, 0, 0), (0, 1, 0)), E.sphere((0.0, 0.5, 0.0), 0.2)])
    solver = driver.solver
    names = ("positions", "velocity", "previous_velocity", "last_gradient", "last_update", "log_scale", "refresh")
    new = {name: getattr(solver, name).numpy().copy() for name in names}
    first = _frame(driver, host, inverse_mass).copy()
    for _ in range(40):
        _frame(driver, host, inverse_mass)
    assert np.abs(solver.velocity.numpy()).max() > 0.1
    driver.reset()
    host.assign(rest)
    for name in names:
        assert np.array_equal(getattr(solver, name).numpy(), new[name]), f"{name} differs from a new solver's"
    # Two runs are never the same bits (sums on the device come in any order, and the optimiser has no
    # absolute scale to damp that); two new solvers differ by about 2e-5 m after one frame.
    again = _frame(driver, host, inverse_mass)
    difference = float(np.abs(again - first).max())
    assert difference < 2.0e-4, f"the first frame after a reset differs from the first frame by {difference:.2e} m"
    # A reset also ends a stall: the flags of the last detection say nothing about the new state.
    solver.incomplete.fill_(1)
    solver.starved.fill_(1)
    driver.reset()
    host.assign(rest)
    assert int(solver.incomplete.numpy()[0]) == 0 and int(solver.starved.numpy()[0]) == 0
    after = _frame(driver, host, inverse_mass)
    assert not driver.stalled, "the frame after a reset reports a stall"
    assert float(np.abs(after - rest).max()) > 1.0e-5, "the cloth does not move after a reset during a stall"
    return f"first frame after the reset within {difference:.1e} m of the first frame; a reset ends a stall"


def test_stack_keeps_the_layers_in_order():
    """``SolverConfig.stack`` at the start of a step, by hand: caps of cloth on spheres around a body that grows 5 mm
    in the step. `_keep_clear` keeps each start as far out of the grown surface as the cap was from it, but no
    farther than its room (the body's contact radius and the cloth's), and puts a cap that was inside on the surface;
    the stack then keeps each cap behind the one under it by the gap it had, up to the room of one layer (the
    cloth's contact radius). With it the starts keep their order; without it the outer caps start on one another.
    In the last case the outer cap is farther from the one under it than cloth that lies on cloth, and the growth
    would take the inner one onto it."""
    radius, growth, side = 0.3, 0.005, 7
    cases = (((-0.003, -0.001), (0.0, 0.0), (0.0, 0.002)),
             ((0.001, 0.003, 0.005, 0.007, 0.009), (0.001, 0.003, 0.004, 0.004, 0.004),
              (0.001, 0.003, 0.005, 0.007, 0.009)),
             ((0.004, 0.008), (0.004, 0.004), (0.004, 0.006)))
    out = []
    for gaps, without, wanted in cases:
        caps = []
        for k, gap in enumerate(gaps):
            shift = 0.011 * (k % 2) - 0.5 * (side - 1) * SPACING
            flat, triangles = grid_mesh(side, side, SPACING, origin=(shift, 0.0, shift))
            x, z = flat[:, 0].astype(np.float64), flat[:, 2].astype(np.float64)
            y = np.sqrt((radius - growth + gap) ** 2 - x * x - z * z)
            caps.append((np.stack([x, y, z], axis=1).astype(np.float32), triangles))
        rest, triangles = merge_meshes(caps)
        for stack in (False, True):
            driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), steps=1, query_radius=0.018,
                                 contact_radius=0.002, stack=stack)
            s = driver.solver
            s.set_colliders([E.sphere((0.0, 0.0, 0.0), radius, growth=growth)], 0)
            colliders = s._step_colliders = s.colliders[0]
            wp.copy(s.candidate, s.positions)
            wp.copy(s.guess, s.positions)
            wp.launch(S._keep_clear, dim=s.vertex_count,
                      inputs=[colliders, s.positions, s.guess, s.config.contact_radius, s._lifted, s._stacks],
                      device=s.device)
            s._detect_here()
            while int(s.starved.numpy()[0]):
                assert s.grow_pairs()
                s._detect_here()
            if stack:
                s._stack(colliders)
            clear = (np.linalg.norm(s.guess.numpy().astype(np.float64), axis=1) - radius).reshape(len(gaps), -1)
            expected = np.asarray(wanted if stack else without)[:, None]
            assert np.abs(clear - expected).max() < 1.0e-5, (
                f"stack={stack}: the caps start {np.round(1e3 * clear.min(axis=1), 3)} to "
                f"{np.round(1e3 * clear.max(axis=1), 3)} mm out, not {np.round(1e3 * expected[:, 0], 3)}")
            crossings = int(diagnostics.count_intersections(s.guess, driver.model))
            assert (crossings == 0) == stack, f"stack={stack}: {crossings} crossings between the starts"
            if stack:
                out.append("/".join(f"{1e3 * v:.0f}" for v in clear.mean(axis=1)))
    return f"the caps start {' and '.join(out)} mm out of the grown body"


def test_rounding_starts_no_stack():
    """``SolverConfig.stack`` with two layers that lie on a sphere: starts moved out by less than the rounding of
    float32 there (half a micrometre, a growth that small) make no pass of the stack, as on a sphere that stands
    still, where a device rounds the same gap two ways; a growth of 5 mm makes some."""
    radius, side = 0.3, 7
    caps = []
    for k, gap in enumerate((0.001, 0.003)):
        shift = 0.011 * k - 0.5 * (side - 1) * SPACING
        flat, triangles = grid_mesh(side, side, SPACING, origin=(shift, 0.0, shift))
        x, z = flat[:, 0].astype(np.float64), flat[:, 2].astype(np.float64)
        y = np.sqrt((radius + gap) ** 2 - x * x - z * z)
        caps.append((np.stack([x, y, z], axis=1).astype(np.float32), triangles))
    rest, triangles = merge_meshes(caps)
    passes = []
    for growth in (5.0e-7, 5.0e-3):
        driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), steps=1, query_radius=0.018,
                             contact_radius=0.002, gravity=0.0, stack=True)
        s = driver.solver
        s.set_colliders([E.sphere((0.0, 0.0, 0.0), radius + growth, growth=growth)], 0)
        s.simulate(1)
        passes.append(int(s.stack_passes.numpy()[1]))
    assert passes[0] == 0 and passes[1] > 0, passes
    return f"no pass at a growth of 0.5 micrometres, {passes[1]} at 5 mm"


def test_stack_lays_the_cloth_inside_at_the_surface():
    """``SolverConfig.stack`` with cloth that began the step inside the body, as a growth leaves a crumpled mass in
    it: five caps 9 to 1 mm deep and one 1 mm out, round a body that grows 5 mm in the step. Inside the body the gaps
    are depths, not layers: no start is carried farther out than its own gap where the step began (the surface, for
    the caps inside) and one room (the cloth's contact radius), so the caps inside start one room out at most, and
    the cap outside them at its own gap and one room; read as layers, they would be laid out 2 mm apart, 10 mm deep
    in front of the surface."""
    radius, growth, side, room = 0.3, 0.005, 7, 0.002
    gaps = (-0.009, -0.007, -0.005, -0.003, -0.001, 0.001)
    wanted = (0.0, room, room, room, room, 0.001 + room)
    caps = []
    for k, gap in enumerate(gaps):
        shift = 0.011 * (k % 2) - 0.5 * (side - 1) * SPACING
        flat, triangles = grid_mesh(side, side, SPACING, origin=(shift, 0.0, shift))
        x, z = flat[:, 0].astype(np.float64), flat[:, 2].astype(np.float64)
        y = np.sqrt((radius - growth + gap) ** 2 - x * x - z * z)
        caps.append((np.stack([x, y, z], axis=1).astype(np.float32), triangles))
    rest, triangles = merge_meshes(caps)
    driver = ClothDriver(rest, triangles, material=Material(**MATERIAL), steps=1, query_radius=0.018,
                         contact_radius=room, stack=True)
    s = driver.solver
    s.set_colliders([E.sphere((0.0, 0.0, 0.0), radius, growth=growth)], 0)
    colliders = s._step_colliders = s.colliders[0]
    wp.copy(s.candidate, s.positions)
    wp.copy(s.guess, s.positions)
    wp.launch(S._keep_clear, dim=s.vertex_count,
              inputs=[colliders, s.positions, s.guess, s.config.contact_radius, s._lifted, s._stacks],
              device=s.device)
    s._detect_here()
    while int(s.starved.numpy()[0]):
        assert s.grow_pairs()
        s._detect_here()
    s._stack(colliders)
    clear = (np.linalg.norm(s.guess.numpy().astype(np.float64), axis=1) - radius).reshape(len(gaps), -1)
    assert np.abs(clear - np.asarray(wanted)[:, None]).max() < 1.0e-5, (
        f"the caps start {np.round(1e3 * clear.min(axis=1), 3)} to {np.round(1e3 * clear.max(axis=1), 3)} mm out, "
        f"not {np.round(1e3 * np.asarray(wanted), 3)}")
    return f"the caps start {'/'.join(f'{1e3 * v:.0f}' for v in clear.mean(axis=1))} mm out of the grown body"


def test_held_force_has_its_own_size():
    """With `SolverConfig.held_out` the network reads the share of a gradient that acts by the size of what acts, and
    the share that the contact step holds by the size of the whole, as without the setting; a vertex that was asked nothing
    counts whole. Where nothing is held, and where everything is, it reads what it reads without the setting. On a CUDA
    device both forward passes of the network are tried."""
    said = [_held_force(network) for network in (("tiles", "native") if wp.get_device().is_cuda else ("tiles",))]
    plain = _sheet(12, 0.5)[0].solver
    assert not plain.asked and plain.read is plain.gradient and plain.last_read is plain.last_gradient
    return "; ".join(said)


def _held_force(network):
    driver, _, _, _ = _sheet(12, 0.5, held_out=True, network=network)
    s = driver.solver
    assert type(s.network).__name__ == {"tiles": "NedoNetwork", "native": "NativeNetwork"}[network]
    assert s.asked == ("update",)
    n = s.vertex_count
    rng = np.random.default_rng(5)
    gradient = rng.normal(0.0, 1.0e-3, (n, 3)).astype(np.float32)
    locked = np.arange(n) % 7 == 0
    gradient[locked] *= 1.0e4
    asked = rng.normal(0.0, 1.0e-4, (n, 3)).astype(np.float32)
    free = np.ones(n, dtype=np.int32)
    free[[7, 8]] = 0  # pinned vertices are in no size
    made = asked.copy()
    made[locked] = 0.0
    asked[1], made[1] = 0.0, 0.0
    made[2] *= -1.0
    made[3] *= 2.0
    made[4] *= 0.25
    share = np.ones(n)
    share[locked], share[2], share[4] = 0.0, 0.0, 0.25

    def size(vectors):
        return np.sqrt((vectors[free != 0].astype(np.float64) ** 2).mean())

    def times(made):
        """What the solver multiplies each gradient by, and the inputs that the network makes of it."""
        for array, value in ((s.gradient, gradient), (s.last_gradient, 2.0 * gradient), (s.update, asked),
                             (s.last_update, made), (s.free, free)):
            array.assign(value)
        s._read_held()
        s.network.forward(s.read, s.last_read, s.last_update, s.free, s.log_scale, s.new_log_scale, s.update,
                          sized_by=s.gradient)
        whole = float(s.network.rms.numpy()[0])
        assert abs(whole - size(gradient)) < 1.0e-4 * whole, f"size {whole}, not {size(gradient)}"
        assert np.isfinite(s.update.numpy()).all()
        read = s.read.numpy()
        assert np.allclose(s.last_read.numpy(), 2.0 * read, rtol=1.0e-5)
        return (read * gradient).sum(1) / (gradient * gradient).sum(1)

    ratio = size(gradient) / size(share[:, None] * gradient)
    assert ratio > 100.0
    assert np.allclose(times(made), 1.0 - share + share * ratio, rtol=1.0e-4)
    assert np.allclose(times(asked), 1.0, rtol=1.0e-5), "nothing held"
    everything = np.zeros_like(asked)
    asked[1] = 1.0e-4
    assert np.allclose(times(everything), 1.0, rtol=1.0e-5), "everything held"
    return f"{network}: what acts reads {ratio:.0f} times as much, what is held as before"


def test_slow_cloth_starts_from_its_inertial_position():
    """From "adaptive" a vertex starts below its inertial position by what it fell in the last step: whole from twice
    the sleep speed, nothing under the sleep speed, and whole at any speed without a sleep speed."""
    side, dt = 9, 1.0 / 150.0
    half = 0.5 * (side - 1) * SPACING
    rest, triangles = grid_mesh(side, side, SPACING, origin=(-half, 5.0, -half))
    for sleep, shares in ((0.05, {0.04: 0.0, 0.075: 0.5, 0.11: 1.0, 1.0: 1.0}), (0.0, {0.04: 1.0, 1.0: 1.0})):
        for speed, share in shares.items():
            s = ClothDriver(rest, triangles, material=Material(**MATERIAL), iterations=1, initialization="adaptive",
                            sleep_speed=sleep, sleep_rate=74.5).solver
            s.velocity.assign(np.tile(np.float32([speed, 0.0, 0.0]), (len(rest), 1)))
            s.previous_velocity.assign(np.tile(np.float32([speed, 0.03, 0.0]), (len(rest), 1)))
            s.step()
            fall = float(np.median(s.inertial.numpy()[:, 1] - s.guess.numpy()[:, 1])) / (0.03 * dt)
            assert abs(fall - share) < 0.02, f"{fall:.3f} of the fall at {speed} m/s, sleep speed {sleep}"


def main():
    failures = 0
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        try:
            detail = fn()
            print(f"PASS {name}: {detail}" if detail else f"PASS {name}", flush=True)
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
    print(f"{len(tests) - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
