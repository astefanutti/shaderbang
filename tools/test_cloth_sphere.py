"""Tests of the sphere of the cloth demo (examples/cloth_nedo.py): what a gesture may ask of it, and what the NeDO
cloth lets it do in a frame.

Run from anywhere::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_sphere.py

No cloth is simulated: `Sphere` is driven directly, and `Cloth.simulate` / `Cloth._sphere_room` /
`Cloth._sphere_slide` run on a stand-in for the cloth that holds a few hand-placed vertices and a solver that
does nothing.
"""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

import warp as wp  # noqa: E402

import cloth_nedo as C  # noqa: E402

C.sphereFlat = False  # the round sphere (NEDO_SPHERE_FLAT=0), whatever the environment says: the flat one's tests are
#                       in tools/test_cloth_flat_sphere.py
MARGIN = C.sphereFloorGap  # room the sphere leaves above the ground
HOP = 5 * 0.5 * 0.85 * 0.6 * 6.0 / 200  # the cloth's growth limit at 200 cells: one ball radius per time step
LIMITS = (7.0 * HOP / 3.0, HOP)  # its move and growth limits (Cloth._attach)
NOTES = {}


def _limits():
    C.sphereMoveLimit, C.sphereGrowLimit = LIMITS
    return LIMITS


def _resting(height=0.0, radius=0.5):
    return C.Sphere(center=wp.vec3(0.0, radius + MARGIN + height, 0.0), radius=radius)


def _stand_in(steps, points):
    """What `Cloth.simulate`, `_sphere_room` and `_sphere_slide` read of a cloth, around a solver that does
    nothing."""
    _limits()
    cloth = SimpleNamespace(
        driver=SimpleNamespace(steps=steps, stalled=False, frame=lambda *a, **k: None),
        _write_colliders=lambda count: None,
        hostPos=wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device="cpu"),
        hostInvMass=wp.zeros(4, dtype=float), activeGrabs=[], _stalled=False, tearing=None, stats=None)
    cloth._sphere_room = lambda share, under=None: C.Cloth._sphere_room(cloth, share, under)
    cloth._sphere_slide = lambda share, under=None: C.Cloth._sphere_slide(cloth, share, under)
    cloth._cloth_under = lambda: None  # no cloth under any vertex: the ground alone
    cloth._face_height = lambda: C.sphereCut  # nor under the flat face (NEDO_SPHERE_THICK): one layer's thickness
    cloth.slidePlanes, cloth.slideSlack = C.Cloth.slidePlanes, C.Cloth.slideSlack
    return cloth


def _rule(mode):
    """Set the sphere rule (NEDO_SPHERE_ROOM) whatever the environment says; returns the value to restore."""
    saved = C.nedoSphereRoom
    C.nedoSphereRoom = mode
    return saved


def _room(points, dc, dr=0.0, share=1.0):
    """The fraction `_sphere_room` leaves of a move ``dc`` and a growth ``dr`` of a sphere of 0.5 m at
    (0, 1.5, 0), next to the vertices ``points``."""
    C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.sphere.dc, C.sphere.dr = wp.vec3(*dc), dr
    return C.Cloth._sphere_room(_stand_in(5, points), share)


def test_translate_at_the_ground():
    """A move down and along the ground keeps the whole move along the ground, also when the two are asked
    for one after the other while paused; the part into the ground is taken off, and the speed limit is left
    to `Cloth.simulate`."""
    _limits()
    sphere = _resting()
    sphere.translate(wp.vec3(0.4, -0.4, 0.0))
    assert abs(sphere.dc[0] - 0.4) < 1e-6 and abs(sphere.dc[1]) < 1e-6, sphere.dc
    sphere = _resting()
    sphere.translate(wp.vec3(0.5, 0.0, 0.0))
    sphere.translate(wp.vec3(0.0, -0.5, 0.0))
    assert abs(sphere.dc[0] - 0.5) < 1e-6, f"{sphere.dc[0]:.4f} of the side move is left"


def test_ground_is_never_passed():
    """Whatever is asked while paused (moves and resizes in any order), the sphere asked for stays above the
    ground with its margin, and so does any common fraction of the move and the growth (what
    `Cloth.simulate` takes of them, a frame after the other)."""
    _limits()
    rng = np.random.default_rng(5)
    lowest = math.inf
    for _ in range(5000):
        sphere = _resting(height=rng.uniform(0.0, 0.3))
        for _ in range(int(rng.integers(1, 7))):
            if rng.random() < 0.6:
                sphere.translate(wp.vec3(*rng.uniform(-0.6, 0.6, 3)))
            else:
                sphere.resize(float(rng.uniform(-0.2, 0.2)))
        for keep in (1.0, 0.37, 0.2):
            lowest = min(lowest, sphere.center[1] + keep * sphere.dc[1] - (sphere.radius + keep * sphere.dr) - MARGIN)
    assert lowest > -1e-6, f"the sphere is asked {-lowest * 1e3:.3f} mm into its margin above the ground"
    NOTES["test_ground_is_never_passed"] = f"5000 paused sequences: lowest {lowest * 1e3:+.4f} mm"


def test_pinch_asks_within_range():
    """Pinches made while paused add up to a radius within the gesture's range (the handlers' own lines), with
    the cloth's growth limit and with none (where the range alone bounds them)."""
    for limits in (LIMITS, (LIMITS[0], math.inf)):
        C.sphereMoveLimit, C.sphereGrowLimit = limits
        sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        for scale in [1.3] * 10 + [0.5] * 10:
            asked = sphere.radius + sphere.dr
            sphere.resize(wp.clamp(asked * scale, 0.25, 1.25) - asked)
            assert 0.25 - 1e-6 <= sphere.radius + sphere.dr <= 1.25 + 1e-6, sphere.radius + sphere.dr


def test_time_steps_take_the_whole_edit():
    """An edit made while paused is taken over as many time steps as it needs, a fifth of the frame's limits
    each, its turn with it, and nothing of it is left afterwards; cloth in the way has a fifth of its room in
    a time step, and holds the move but not the turn; a running frame takes what the limits allow and
    leaves the rest of the edit for the next frames, and drops what cloth held back."""
    limit, _ = _limits()
    saved = C.state
    rule = _rule("1")
    try:
        C.state = C.State.STEP | C.State.TIME_STEP
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.08, 0.0, 0.0))
        C.sphere.resize(0.03)
        turned = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0)
        C.sphere.dq = turned * C.sphere.dq
        asked = turned * C.sphere.quat
        cloth = _stand_in(5, [[50.0, 0.0, 0.0]])
        steps = 0
        most = 0.0
        while (wp.length(C.sphere.dc) > 0.0 or C.sphere.dr != 0.0) and steps < 50:
            C.Cloth.simulate(cloth, steps=1)
            assert wp.length(C.sphere.dc) <= limit / 5.0 + 1e-6
            most = max(most, 2.0 * math.acos(min(1.0, abs(C.sphere.dq[3]))))
            C.sphere.post_render()
            steps += 1
        assert steps == 5 and abs(C.sphere.center[0] - 0.08) < 1e-6 and abs(C.sphere.radius - 0.53) < 1e-6, (
            steps, C.sphere.center[0], C.sphere.radius)
        assert most < 0.3, f"a step took {most:.2f} rad of a turn of 1 rad"
        assert abs(abs(wp.dot(wp.vec4(*C.sphere.quat), wp.vec4(*asked))) - 1.0) < 1e-5, "the turn is not the one asked for"
        # Nothing is left of the edit: one more step turns nothing.
        C.Cloth.simulate(cloth, steps=1)
        C.sphere.post_render()
        assert abs(C.sphere.dq[3]) > 1.0 - 1e-6 and abs(C.sphere.rest_dq[3]) > 1.0 - 1e-6
        assert abs(abs(wp.dot(wp.vec4(*C.sphere.quat), wp.vec4(*asked))) - 1.0) < 1e-5, "a step with no edit turned"
        # Cloth in the way of a time step: a vertex half a limit deep leaves a fifth of the other half.
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.08, 0.0, 0.0))
        C.Cloth.simulate(_stand_in(5, [[0.5 - 0.5 * limit, 1.5, 0.0]]), steps=1)
        assert abs(wp.length(C.sphere.dc) - 0.2 * 0.5 * limit) < 1e-6, wp.length(C.sphere.dc)
        # ... and what the limit and the cloth held back of the edit both wait for the next steps.
        assert abs(C.sphere.rest_dc[0] - (0.08 - 0.2 * 0.5 * limit)) < 1e-6, C.sphere.rest_dc
        # Cloth that leaves no room holds the move and not the turn, which does not pile up.
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        blocked = _stand_in(5, [[0.5 - limit, 1.5, 0.0]])
        for _ in range(3):  # the held moves add up, and stay under a time step's limit
            C.sphere.translate(wp.vec3(0.005, 0.0, 0.0))
            C.sphere.rotate(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3))
            C.Cloth.simulate(blocked, steps=1)
            assert wp.length(C.sphere.dc) == 0.0
            assert abs(2.0 * math.acos(min(1.0, abs(C.sphere.dq[3]))) - 0.3) < 1e-5, "the turn waits for the move"
            C.sphere.post_render()
        assert abs(C.sphere.center[0]) < 1e-9 and abs(C.sphere.dc[0] - 0.015) < 1e-6, "the held move waits"
        C.sphere.dc, C.sphere.dq = wp.vec3(), wp.quat_identity()  # what was held of the move
        # A growth that such cloth holds waits as well: all of it is made once the cloth has gone.
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.resize(0.03)
        for _ in range(2):
            C.Cloth.simulate(blocked, steps=1)
            assert C.sphere.dr == 0.0
            C.sphere.post_render()
        steps = 0
        while C.sphere.dr != 0.0 and steps < 50:
            C.Cloth.simulate(cloth, steps=1)
            C.sphere.post_render()
            steps += 1
        assert abs(C.sphere.radius - 0.53) < 1e-6, f"{(C.sphere.radius - 0.5) * 1e3:.2f} mm of 30 mm grown"
        # A running frame keeps nothing of what cloth held back: the next one, with no input, does not move.
        C.state = C.State.RUN
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.05, 0.0, 0.0))
        C.sphere.resize(0.01)
        C.Cloth.simulate(_stand_in(5, [[0.5 - 0.5 * limit, 1.5, 0.0]]))
        assert 0.0 < C.sphere.dc[0] < 0.05
        C.sphere.post_render()
        assert wp.length(C.sphere.dc) == 0.0 and C.sphere.dr == 0.0, (C.sphere.dc, C.sphere.dr)
        C.state = C.State.RUN
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.3, 0.0, 0.0))
        C.Cloth.simulate(cloth)
        C.sphere.post_render()
        assert abs(C.sphere.center[0] - limit) < 1e-6 and abs(C.sphere.dc[0] - (0.3 - limit)) < 1e-6, C.sphere.dc
        frames = 1
        while wp.length(C.sphere.dc) > 0.0 and frames < 50:
            C.Cloth.simulate(cloth)
            C.sphere.post_render()
            frames += 1
        assert frames == math.ceil(0.3 / limit) and abs(C.sphere.center[0] - 0.3) < 1e-6, (frames, C.sphere.center)
    finally:
        C.state = saved
        C.nedoSphereRoom = rule


def test_room_in_front_of_the_sphere():
    """The surface comes at a vertex by the gap between them and the frame's limit; by as much less as the
    vertex is still inside the sphere, so not at all at one a frame's limit deep; the sphere is free to move
    away from it or along it."""
    limit, hop = LIMITS
    rule = _rule("1")
    try:
        _room_in_front(limit, hop)
        # Switched off, the sphere goes where it is sent.
        C.nedoSphereRoom = "0"
        assert _room(_inside(limit), (0.05, 0, 0)) == 1.0
    finally:
        C.nedoSphereRoom = rule


def _inside(depth, direction=(1.0, 0.0, 0.0)):
    """A vertex ``depth`` inside the sphere of `_room`, in ``direction`` from its centre."""
    return [[(0.5 - depth) * direction[0], 1.5 + (0.5 - depth) * direction[1], (0.5 - depth) * direction[2]]]


def _room_in_front(limit, hop):
    inside = _inside
    assert _room([[0.6, 1.5, 0.0]], (0.05, 0, 0)) == 1.0
    assert abs(_room(inside(0.0), (0.2, 0, 0)) - limit / 0.2) < 1e-5
    assert abs(_room([[0.6, 1.5, 0.0]], (0.4, 0, 0)) - (0.1 + limit) / 0.4) < 1e-5
    for depth in (0.25 * limit, 0.5 * limit, 0.9 * limit):
        assert abs(_room(inside(depth), (0.2, 0, 0)) - (limit - depth) / 0.2) < 1e-4, depth
        assert abs(_room(inside(depth), (0, 0, 0), dr=hop) - min(1.0, (limit - depth) / hop)) < 1e-4, depth
    for depth in (limit, 3.0 * limit):
        assert _room(inside(depth), (0.05, 0, 0)) == 0.0 and _room(inside(depth), (0, 0, 0), dr=0.01) == 0.0
        assert _room(inside(depth), (-0.05, 0, 0)) == 1.0
        assert _room(inside(depth), (0, 0.05, 0)) == 1.0
        assert _room(inside(depth), (0, 0, 0), dr=-0.01) == 1.0
    # A vertex to the side of the move is in the way by the part of the move that runs at it only.
    assert abs(_room(inside(0.5 * limit, (0.6, -0.8, 0.0)), (0.2, 0, 0)) - 0.5 * limit / (0.6 * 0.2)) < 1e-4
    # A move and a growth share the room; a step of five has a fifth of it; the least room decides.
    assert abs(_room(inside(0.0), (limit, 0, 0), dr=hop) - limit / (limit + hop)) < 1e-5
    assert abs(_room(inside(0.0), (0.2, 0, 0), share=0.2) - 0.2 * limit / 0.2) < 1e-5
    assert abs(_room([[3.0, 1.5, 0.0]] + inside(0.5 * limit) + [[0.0, 2.5, 0.0]], (0.2, 0, 0)) - 0.5 * limit / 0.2) < 1e-4
    # A vertex that is nowhere is in nobody's way; nor is anything when the sphere does not move.
    assert _room([[np.nan, 1.5, 0.0], [3.0, 1.5, 0.0]], (0.05, 0, 0)) == 1.0
    assert _room(inside(limit), (0, 0, 0)) == 1.0


def test_room_is_on_the_safe_side():
    """If no vertex moves, no vertex ends deeper in the sphere than the frame's limit, unless it was deeper
    already, and then no deeper than it was: the room is worked out from each vertex's direction at the
    start, which never under-counts the gap."""
    limit, _ = LIMITS
    rng = np.random.default_rng(9)
    worst = 0.0
    rule = _rule("1")
    try:
        for _ in range(300):
            points, gap, dc, dr = _random_cloth(rng)
            keep = _room(points, dc, dr)
            after = np.linalg.norm(points - np.array([0.0, 1.5, 0.0]) - keep * dc, axis=1) - (0.5 + keep * dr)
            deepest = np.maximum(limit, -gap[:, 0])  # the limit, or the depth it had
            worst = max(worst, float((-after - deepest).max()))
    finally:
        C.nedoSphereRoom = rule
    assert worst < 1e-5, f"a vertex ends {worst * 1e3:.3f} mm deeper in the sphere than the frame's limit"
    NOTES["test_room_is_on_the_safe_side"] = f"300 random sets of vertices, moves and growths: at most {worst * 1e3:+.4f} mm over"


def _random_cloth(rng):
    """A few vertices around the sphere of `_room` (15 cm inside to 30 cm outside), a move and a growth."""
    count = int(rng.integers(1, 40))
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    gap = rng.uniform(-0.15, 0.3, (count, 1))
    points = np.array([0.0, 1.5, 0.0]) + (0.5 + gap) * direction
    return points, gap, rng.normal(size=3) * rng.uniform(0.0, 0.3), float(rng.uniform(-0.05, 0.05))


def test_nearest_move_within_planes():
    """`nearest_within` against Dykstra's alternating projections (which converge to the nearest point of an
    intersection of half-spaces): the same vector, also with planes that are nearly the same, and None when
    two planes leave nothing between them."""
    rng = np.random.default_rng(12)
    worst = 0.0
    for trial in range(300):
        count = int(rng.integers(1, 7))
        normals = rng.normal(size=(count, 3))
        if trial % 3 == 0 and count > 1:  # two vertices next to each other
            normals[1] = normals[0] + 0.05 * rng.normal(size=3)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        most = rng.uniform(0.0, 0.05, count) * (rng.random(count) < 0.5)  # half of them leave no room
        wanted = rng.normal(size=3) * 0.1
        found = C.nearest_within(wanted, normals, most)
        assert found is not None and (normals @ found <= most + 1e-9).all()
        point = wanted.copy()
        kept = np.zeros((count, 3))
        for _ in range(4000):
            for k in range(count):
                start = point + kept[k]
                point = start - max(normals[k] @ start - most[k], 0.0) * normals[k]
                kept[k] = start - point
        worst = max(worst, float(np.abs(found - point).max()))
    assert worst < 1e-6, f"{worst:.2e} m from the nearest allowed vector"
    facing = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    assert C.nearest_within(np.array([0.1, 0.0, 0.0]), facing, np.array([-0.01, -0.01])) is None
    assert np.abs(C.nearest_within(np.array([0.1, 0.2, 0.0]), facing, np.array([0.0, 0.0])) - [0.0, 0.2, 0.0]).max() < 1e-12
    NOTES["test_nearest_move_within_planes"] = f"300 sets of 1 to 6 planes: within {worst:.1e} m of Dykstra's answer"


def _slide(points, dc, dr=0.0, centre=(0.0, 1.5, 0.0), steps=None, planes=None):
    """A frame of the stand-in (``steps`` time steps of five; default: all): the move asked for, and the move
    and growth the sphere makes. ``planes`` lowers `Cloth.slidePlanes`."""
    C.sphere = C.Sphere(center=wp.vec3(*centre), radius=0.5)
    C.sphere.translate(wp.vec3(*[float(x) for x in dc]))
    C.sphere.resize(dr)
    asked = np.array([C.sphere.dc[0], C.sphere.dc[1], C.sphere.dc[2]])
    cloth = _stand_in(5, points)
    if planes is not None:
        cloth.slidePlanes = planes
    C.Cloth.simulate(cloth, steps=steps)
    return asked, np.array([C.sphere.dc[0], C.sphere.dc[1], C.sphere.dc[2]]), float(C.sphere.dr)


def _ring(limit, count=8, opening=0.6):
    """Vertices about a frame's limit deep on a ring around the way ahead (+x), their normals and their rooms."""
    ring = []
    for k in range(count):
        turn = 2.0 * math.pi * k / count
        normal = np.array([math.cos(opening), math.sin(opening) * math.cos(turn), math.sin(opening) * math.sin(turn)])
        ring.append((np.array([0.0, 1.5, 0.0]) + (0.5 - limit * (1.0 - 0.1 * k / count)) * normal).tolist())
    offset = np.array(ring) - [0.0, 1.5, 0.0]
    distance = np.linalg.norm(offset, axis=1)
    gap = distance - 0.5
    return ring, offset / distance[:, None], np.maximum(gap, 0.0) + np.clip(limit + gap, 0.0, limit)


def test_slide_goes_along_cloth_in_the_way():
    """Cloth that leaves no room takes off the move only the part that runs at it (NEDO_SPHERE_ROOM=slide,
    the default), where the room rule alone (1) holds the whole move; the sphere stays above the ground;
    one that grows backs off; and what it does is on the safe side as the room rule is."""
    limit, _ = _limits()
    saved = C.state
    rule = _rule("1")
    try:
        C.state = C.State.RUN
        ahead = _inside(limit)  # straight ahead along x, a frame's limit deep
        asked, made, _ = _slide(ahead, (0.05, 0.0, 0.05))
        assert np.abs(made).max() == 0.0, "the room rule alone holds the sphere"
        C.nedoSphereRoom = "slide"
        asked, made, _ = _slide(ahead, (0.05, 0.0, 0.05))
        assert abs(made[2] - 0.05) < 1e-6 and -1e-4 < made[0] <= 0.0, made
        asked, made, _ = _slide(ahead, (-0.05, 0.02, 0.0))
        assert np.abs(made - asked).max() < 1e-7, "a move away from the cloth is changed"
        # Two vertices in the way, to the left and to the right of the move: over them or not at all.
        pair = _inside(limit, (0.8, 0.0, 0.6)) + _inside(limit, (0.8, 0.0, -0.6))
        asked, made, _ = _slide(pair, (0.05, 0.02, 0.0))
        assert abs(made[1] - 0.02) < 1e-6 and -1e-4 < made[0] <= 0.0 and abs(made[2]) < 1e-6, made
        # At the ground, with cloth ahead and above the way: the sphere does not go down to get by.
        low = 0.5 + MARGIN
        above = [[0.0 + (0.5 - limit) * 0.8, low + (0.5 - limit) * 0.6, 0.0]]
        asked, made, _ = _slide(above, (0.05, 0.0, 0.0), centre=(0.0, low, 0.0))
        assert made[1] >= -1e-9 and made[0] <= 1e-4, made
        # A sphere that grows into cloth with no room backs off from it by its growth.
        asked, made, grown = _slide(ahead, (0.0, 0.0, 0.0), dr=0.01)
        assert grown > 0.0 and abs(made[0] + grown) < 1e-4, (made, grown)
        # Backing off does not make the move longer than the frame's limit ...
        asked, made, grown = _slide(ahead, (0.0, 0.0, limit), dr=0.03)
        assert made[0] < -0.02 and np.linalg.norm(made) <= limit + 1e-6, made
        # ... and the growth is kept whole where the move can make room for it (cloth at the surface).
        asked, made, grown = _slide(_inside(0.0), (limit, 0.0, 0.0), dr=0.03)
        assert abs(grown - 0.03) < 1e-6 and abs(made[0] - (limit - 0.03)) < 1e-4, (made, grown)
        # With such cloth on two opposite sides the way out is far: the sphere is held, as by the room rule.
        both = ahead + _inside(limit, (math.cos(math.radians(170.0)), math.sin(math.radians(170.0)), 0.0))
        asked, made, grown = _slide(both, (0.0, 0.0, 0.0), dr=0.03)
        assert np.abs(made).max() == 0.0 and grown == 0.0, (made, grown)
        # From cloth on two sides up to 120 degrees apart it backs off (by its growth over the cosine of
        # half that angle, at most twice the growth) and grows in full; past that it is held.
        for half, backs_off in ((10.0, True), (50.0, True), (66.0, False)):
            turn = math.radians(half)
            two = _inside(limit, (math.cos(turn), 0.0, math.sin(turn))) + _inside(limit, (math.cos(turn), 0.0, -math.sin(turn)))
            asked, made, grown = _slide(two, (0.0, 0.0, 0.0), dr=0.01)
            if backs_off:
                assert abs(grown - 0.01) < 1e-7 and abs(made[0] + 0.01 / math.cos(turn)) < 1e-4, (half, made, grown)
            else:
                assert np.abs(made).max() == 0.0 and grown == 0.0, (half, made, grown)
        # At the ground and growing, with cloth ahead and above: not into the room left above the ground.
        tilt = np.array([math.cos(math.radians(40.0)), math.sin(math.radians(40.0)), 0.0])
        asked, made, grown = _slide([(np.array([0.0, low, 0.0]) + (0.5 - limit) * tilt).tolist()], (0.05, 0.0, 0.0),
                                    dr=0.03, centre=(0.0, low, 0.0))
        assert grown > 0.0 and (low + made[1]) - (0.5 + grown) - MARGIN > -1e-7, (made, grown)
        # Eight vertices around the way ahead: the nearest move that all of them allow ...
        ring, normals, room = _ring(limit)
        wanted = np.array([0.08, 0.02, 0.01])
        nearest = C.nearest_within(wanted, normals, room - C.Cloth.slideSlack)
        asked, made, _ = _slide(ring, wanted)
        assert nearest is not None and np.abs(made - nearest).max() < 1e-6, (made, nearest)
        # ... and when fewer may be fitted than decide it, what is made is still cut to their rooms,
        # and still above the ground (cloth ahead and above a sphere at the ground, one vertex fitted).
        asked, made, _ = _slide(ring, wanted, planes=2)
        assert (normals @ made <= room + 1e-7).all() and np.abs(made - nearest).max() > 1e-4, made
        asked, made, _ = _slide(above, (0.05, 0.0, 0.0), centre=(0.0, low, 0.0), planes=1)
        assert made[1] >= -1e-9, made
        over = np.array([0.0, low, 0.0]) + (0.5 - 0.5 * limit) * np.array([0.6, 0.8, 0.0])
        asked, made, grown = _slide([over.tolist()], (0.05, 0.0, 0.0), dr=0.02, centre=(0.0, low, 0.0), planes=1)
        assert grown > 0.0 and (low + made[1]) - (0.5 + grown) - MARGIN > -1e-7, (made, grown)
        # A time step is fitted to its own share of the move: one that needs no turning goes straight
        # (a vertex at the surface, 45 degrees to the side of a move of the frame's limit), and the edit
        # arrives within millimetres of where it was sent (the vertex does not move: the last steps turn;
        # fitted to the whole move, every step turned and the edit arrived 45 mm off) ...
        C.state = C.State.STEP | C.State.TIME_STEP
        side = _inside(0.0, (math.sqrt(0.5), 0.0, math.sqrt(0.5)))
        asked, made, _ = _slide(side, (limit, 0.0, 0.0), steps=1)
        assert abs(made[0] - 0.2 * limit) < 1e-6 and abs(made[2]) < 1e-9, made
        cloth = _stand_in(5, side)
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(limit, 0.0, 0.0))
        C.sphere.rotate(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0))
        most = 0.0
        for _ in range(5):
            C.Cloth.simulate(cloth, steps=1)
            most = max(most, 2.0 * math.acos(min(1.0, abs(C.sphere.dq[3]))))
            C.sphere.post_render()
        assert abs(C.sphere.center[0] - limit) < 5e-3 and abs(C.sphere.center[2]) < 5e-3, C.sphere.center
        assert most < 0.3, f"a time step took {most:.2f} rad of a turn of 1 rad"
        # ... and the part of a time step's move that the slide takes off is dropped, not kept for later.
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.01, 0.0, 0.01))
        C.Cloth.simulate(_stand_in(5, ahead), steps=1)
        assert abs(C.sphere.dc[2] - 0.01) < 1e-6 and wp.length(C.sphere.rest_dc) == 0.0, (C.sphere.dc, C.sphere.rest_dc)
        # A time step that backs off from its growth stays within a time step's limit, and the growth
        # that this costs waits: a move of a frame's limit past cloth that a growth of 38 mm runs into.
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.sphere.translate(wp.vec3(0.0, 0.0, limit))
        C.sphere.resize(0.0382)
        cloth = _stand_in(5, ahead)
        steps = 0
        while (wp.length(C.sphere.dc) > 0.0 or C.sphere.dr != 0.0) and steps < 50:
            C.Cloth.simulate(cloth, steps=1)
            assert wp.length(C.sphere.dc) <= 0.2 * limit + 1e-6, f"a time step of {wp.length(C.sphere.dc) * 1e3:.2f} mm"
            C.sphere.post_render()
            steps += 1
        assert abs(C.sphere.radius - 0.5382) < 1e-6, f"{(C.sphere.radius - 0.5) * 1e3:.2f} mm of 38.2 mm grown"
        # Near the ground, under cloth that stays: a growth taken over time steps never puts the sphere
        # into the room kept for cloth under it (the slide backs off downward from that cloth while the
        # rest of the growth still waits).
        lowest, longest = math.inf, 0.0
        for pinch in (0.02, 0.0382):
            for height in (0.0, 0.02, 0.04, 0.08):
                for tilt in (0.0, 25.0, 50.0):
                    for depth in (0.3, 0.6, 1.0):
                        for side in (0.0, 0.03, limit):
                            start = np.array([0.0, 0.5 + MARGIN + height, 0.0])
                            C.sphere = C.Sphere(center=wp.vec3(*start), radius=0.5)
                            C.sphere.translate(wp.vec3(side, 0.0, 0.0))
                            C.sphere.resize(pinch)
                            up = np.array([math.sin(math.radians(tilt)), math.cos(math.radians(tilt)), 0.0])
                            cloth = _stand_in(5, [(start + (0.5 - depth * limit) * up).tolist()])
                            for _ in range(12):
                                C.Cloth.simulate(cloth, steps=1)
                                longest = max(longest, wp.length(C.sphere.dc))
                                C.sphere.post_render()
                                lowest = min(lowest, C.sphere.center[1] - C.sphere.radius - MARGIN)
        assert lowest > -1e-6, f"the sphere ends {-lowest * 1e3:.2f} mm into the room kept above the ground"
        assert longest <= 0.2 * limit + 1e-6, f"a time step of {longest * 1e3:.2f} mm"
        # A running frame keeps nothing of the growth that the second speed cut took off either.
        C.state = C.State.RUN
        asked, made, grown = _slide(ahead, (0.0, 0.0, limit), dr=0.03)
        assert 0.0 < grown < 0.03, grown
        C.sphere.post_render()
        assert wp.length(C.sphere.dc) == 0.0 and C.sphere.dr == 0.0, (C.sphere.dc, C.sphere.dr)
        C.state = C.State.RUN
        rng = np.random.default_rng(10)
        worst = 0.0
        moved = 0
        for _ in range(300):
            points, gap, dc, dr = _random_cloth(rng)
            asked, made, grown = _slide(points, dc, dr)
            after = np.linalg.norm(points - np.array([0.0, 1.5, 0.0]) - made, axis=1) - (0.5 + grown)
            worst = max(worst, float((-after - np.maximum(limit, -gap[:, 0])).max()))
            moved += bool(np.abs(made).max() > 1e-4)
    finally:
        C.state = saved
        C.nedoSphereRoom = rule
    assert worst < 1e-5, f"a vertex ends {worst * 1e3:.3f} mm deeper in the sphere than the frame's limit"
    NOTES["test_slide_goes_along_cloth_in_the_way"] = (
        f"300 random sets: at most {worst * 1e3:+.4f} mm over, the sphere moves in {moved}")


TESTS = [
    test_translate_at_the_ground,
    test_ground_is_never_passed,
    test_pinch_asks_within_range,
    test_time_steps_take_the_whole_edit,
    test_room_in_front_of_the_sphere,
    test_room_is_on_the_safe_side,
    test_nearest_move_within_planes,
    test_slide_goes_along_cloth_in_the_way,
]


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    failed = 0
    for test in TESTS:
        start = time.perf_counter()
        try:
            test()
        except Exception as error:  # report every test, then fail at the end
            failed += 1
            print(f"FAIL {test.__name__}: {type(error).__name__}: {error}")
            continue
        note = NOTES.get(test.__name__)
        print(f"PASS {test.__name__} ({time.perf_counter() - start:.1f} s)" + (f": {note}" if note else ""))
    sys.exit(1 if failed else 0)
