"""Tests of the flat sphere of the cloth demo (examples/cloth_nedo.py, NEDO_SPHERE_FLAT=1, the default): where it
may go, the collider it gives the solver, and its moves at the ground; then tools/test_cloth_sphere.py's tests, which
are those of the round sphere (NEDO_SPHERE_FLAT=0), whatever the environment says.

Run from anywhere::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_flat_sphere.py

No cloth is simulated: as in tools/test_cloth_sphere.py (whose stand-ins this uses), `Sphere` is driven directly,
and `Cloth.simulate` / `_sphere_room` / `_sphere_slide` / `_write_colliders` run on stand-ins, told what cloth lies
under each vertex; `Cloth.cloth_under`, which finds that cloth, runs on a few hand-placed triangles.
"""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_cloth_sphere as T  # noqa: E402  (puts examples/ on the path and imports cloth_nedo)

C, wp = T.C, T.wp
NOTES = {}
LOW = 0.25  # height of the centre of the sphere of 0.5 m pressed onto the ground in these tests [m]


def _flat(value):
    """Set NEDO_SPHERE_FLAT whatever the environment says; returns the value to restore."""
    saved = C.sphereFlat
    C.sphereFlat = value
    return saved


def _room_at(points, dc, dr=0.0, height=LOW, under=None):
    """The fraction `_sphere_room` leaves of a move ``dc`` and a growth ``dr`` of a sphere of 0.5 m at
    (0, ``height``, 0), next to the vertices ``points``, with cloth at the heights ``under`` under them (one a
    vertex; None: the ground alone)."""
    C.sphere = C.Sphere(center=wp.vec3(0.0, height, 0.0), radius=0.5)
    C.sphere.dc, C.sphere.dr = wp.vec3(*[float(x) for x in dc]), dr
    return C.Cloth._sphere_room(T._stand_in(5, points), 1.0, None if under is None else np.asarray(under, float))


def _slide_at(points, dc, dr, centre, under):
    """A frame of the stand-in (as tools/test_cloth_sphere.py's `_slide`), with cloth at the heights ``under`` under
    the vertices ``points``: the move asked for, and the move and growth the sphere makes."""
    C.sphere = C.Sphere(center=wp.vec3(*centre), radius=0.5)
    C.sphere.translate(wp.vec3(*[float(x) for x in dc]))
    C.sphere.resize(dr)
    asked = np.array([C.sphere.dc[0], C.sphere.dc[1], C.sphere.dc[2]])
    cloth = T._stand_in(5, points)
    cloth._cloth_under = lambda: np.asarray(under, float)
    C.Cloth.simulate(cloth)
    return asked, np.array([C.sphere.dc[0], C.sphere.dc[1], C.sphere.dc[2]]), float(C.sphere.dr)


def _at(angle, gap=0.0, height=LOW):
    """A vertex ``gap`` outside the sphere of `_room_at`, ``angle`` [rad] above its centre, on the +x side."""
    return [[(0.5 + gap) * math.cos(angle), height + (0.5 + gap) * math.sin(angle), 0.0]]


def test_flat_sphere_goes_down_to_the_ground():
    """The flat sphere goes down until its centre is a frame's limit above sphereLow (its face, at the ground,
    nearly as wide as the sphere: the cloth near the ground then lies below its centre), whatever is asked while
    paused, and so does any common fraction of the move and the growth; one that grows at the ground is not lifted:
    its face widens."""
    limit, _ = T._limits()
    saved = _flat(True)
    try:
        floor = C.sphereLow + limit
        assert abs(C.sphere_floor(0.5) - floor) < 1e-9 and abs(C.sphere_floor(0.3) - floor) < 1e-9
        rng = np.random.default_rng(15)
        lowest = math.inf
        for _ in range(5000):
            sphere = C.Sphere(center=wp.vec3(0.0, float(rng.uniform(floor, 0.8)), 0.0), radius=0.5)
            for _ in range(int(rng.integers(1, 7))):
                if rng.random() < 0.6:
                    sphere.translate(wp.vec3(*rng.uniform(-0.6, 0.6, 3)))
                else:
                    sphere.resize(float(rng.uniform(-0.2, 0.2)))
            for keep in (1.0, 0.37, 0.2):
                lowest = min(lowest, sphere.center[1] + keep * sphere.dc[1] - floor)
        assert lowest > -1e-7, f"the centre is asked {-lowest * 1e3:.4f} mm under its floor"
        sphere = C.Sphere(center=wp.vec3(0.0, 0.5 + C.sphereFloorGap, 0.0), radius=0.5)
        frames = 0
        while sphere.center[1] > floor + 1e-7 and frames < 20:
            sphere.translate(wp.vec3(0.0, -1.0, 0.0))
            sphere.post_render()
            frames += 1
        assert abs(sphere.center[1] - floor) < 1e-6, sphere.center
        sphere.resize(0.03)
        assert abs(sphere.dc[1]) < 1e-7 and sphere.dr > 0.0, (sphere.dc, sphere.dr)  # float32 rounding only
        # Switched off, the floor of the round sphere is back.
        C.sphereFlat = False
        sphere = C.Sphere(center=wp.vec3(0.0, 0.55 + C.sphereFloorGap, 0.0), radius=0.5)
        sphere.translate(wp.vec3(0.0, -1.0, 0.0))  # 5 cm to the floor: less than a frame's limit
        assert abs(sphere.center[1] + sphere.dc[1] - 0.5 - C.sphereFloorGap) < 1e-6, sphere.dc
    finally:
        C.sphereFlat = saved
    NOTES["test_flat_sphere_goes_down_to_the_ground"] = (f"5000 paused sequences: lowest {lowest * 1e3:+.4f} mm "
                                                         f"from the floor; down from the old floor in {frames} frames")


def test_flat_sphere_collider():
    """Flat, the solver gets in every time step a sphere cut flat sphereCut above the ground, its face facing down,
    with the face's friction and the sphere's (0.4) on its round part; switched off, the sphere of before."""
    captured = []
    driver = SimpleNamespace(set_colliders=lambda k, bodies, key=None: captured.append((k, bodies, key)))
    stand_in = SimpleNamespace(driver=driver, contactRadius=0.002)
    saved = _flat(True)
    try:
        for flat in (True, False):
            C.sphereFlat = flat
            captured.clear()
            C.sphere = C.Sphere(center=wp.vec3(0.1, 0.3, 0.0), radius=0.5)
            C.sphere.dc, C.sphere.dr = wp.vec3(0.0, -0.05, 0.02), 0.01
            C.Cloth._write_colliders(stand_in, 5)
            assert [k for k, _, _ in captured] == list(range(5))
            keys = set()
            for k, (ground, body), key in captured:
                end = np.array([0.1, 0.3 - 0.01 * (k + 1), 0.004 * (k + 1)])
                assert ground.kind == 1 and abs(ground.friction - 0.65) < 1e-7
                assert np.abs(np.array(body.point) - end).max() < 1e-6, (k, body.point)
                assert abs(body.radius - (0.5 + 0.002 * (k + 1))) < 1e-6 and abs(body.friction - 0.4) < 1e-7
                if flat:
                    assert body.kind == 4, body.kind
                    assert np.abs(np.array(body.normal) - [0.0, -1.0, 0.0]).max() < 1e-7, body.normal
                    assert abs(body.cut - (end[1] - C.sphereCut)) < 1e-6, (k, body.cut)
                    assert abs(body.face_friction - C.sphereFaceFriction) < 1e-6
                else:
                    assert body.kind == 2, body.kind
                keys.add(key)
            assert len(keys) == 5
    finally:
        C.sphereFlat = saved


def test_flat_rules_hold_at_the_ground_only():
    """Pressed onto the ground, the flat sphere never comes at cloth lower than sphereLow (it lies under its face),
    never runs ahead of cloth within a frame's limit of sphereLow that lies on other cloth (at its floor, all of it
    below its centre), and runs a frame's limit ahead of the cloth higher up, and of the cloth near the ground with
    only the ground under it, as the round sphere does; once its lowest point is
    more than a frame's limit above sphereLow, every vertex has the room the round sphere leaves it (a sphere under
    hanging cloth moves as before)."""
    limit, hop = T._limits()
    saved, rule = _flat(True), T._rule("1")
    try:
        # On the ground under the face (1 mm up, deep inside the whole sphere): in the way of no move or growth.
        for dc, dr in (((0.05, 0.0, 0.0), 0.0), ((0.0, -0.05, 0.0), 0.0), ((0.0, 0.0, 0.0), hop)):
            assert _room_at([[0.1, 0.001, 0.0], [0.4, 0.001, 0.1]], dc, dr) == 1.0, (dc, dr)
            assert _room_at([[0.1, 0.001, 0.0], [0.4, 0.001, 0.1]], dc, dr, under=[0.0005, 0.0005]) == 1.0
        # Below the centre, higher than sphereLow and within a frame's limit of it, lying on a fold (cloth 3 mm
        # under it): no room but its gap; the sphere is free to move away.
        fold = _at(-0.4)
        assert C.sphereLow < fold[0][1] - 0.003 and fold[0][1] < C.sphereLow + limit, fold
        on = [fold[0][1] - 0.003]
        assert _room_at(fold, (0.05, 0.0, 0.0), under=on) < 1e-5  # its gap: float32 rounding
        assert _room_at(fold, (0.0, 0.0, 0.0), dr=0.01, under=on) < 1e-5
        assert _room_at(fold, (-0.05, 0.0, 0.0), under=on) == 1.0 and _room_at(fold, (0.0, 0.05, 0.0), under=on) == 1.0
        approach = 0.05 * math.cos(-0.4)
        assert abs(_room_at(_at(-0.4, 0.02), (0.05, 0.0, 0.0), under=on) - 0.02 / approach) < 1e-4
        assert _room_at(_at(-0.4, -0.01), (0.05, 0.0, 0.0), under=on) == 0.0  # already inside: none
        # The same vertex with only the ground under it: the round sphere's room (the face presses it onto the
        # ground); on cloth that lies on the ground, none but its gap.
        assert _room_at(fold, (0.2, 0.0, 0.0), under=[0.0019]) < 1e-5
        for under in (None, [0.0]):
            assert abs(_room_at(fold, (0.2, 0.0, 0.0), under=under) - limit / (0.2 * math.cos(-0.4))) < 1e-4, under
        # Below the centre but higher up, and above the centre: the round sphere's room, whatever lies under them.
        for angle in (-0.2, 0.3):
            assert _at(angle)[0][1] > C.sphereLow + limit
            for under in (None, [0.1]):
                room = _room_at(_at(angle), (0.2, 0.0, 0.0), under=under)
                assert abs(room - limit / (0.2 * math.cos(angle))) < 1e-4, (angle, under)
        # At its floor: a vertex on a fold just under the centre, within a frame's limit of sphereLow, has no room
        # but its gap.
        floor = C.sphere_floor(0.5)
        side = [[0.5 * math.cos(0.01), floor - 0.5 * math.sin(0.01), 0.0]]
        assert C.sphereLow < side[0][1] < C.sphereLow + limit
        assert _room_at(side, (0.05, 0.0, 0.0), height=floor, under=[side[0][1] - 0.003]) < 1e-5
        # Where the rules switch: the lowest point within a frame's limit of sphereLow, or not (a vertex on a fold
        # just under it, met by a move down).
        border = 0.5 + C.sphereLow + limit
        low = _at(-math.pi / 2, height=border - 1e-4)
        assert _room_at(low, (0.0, -0.2, 0.0), height=border - 1e-4, under=[low[0][1] - 0.003]) < 1e-5
        high = _at(-math.pi / 2, height=border + 1e-4)
        out = _room_at(high, (0.0, -0.2, 0.0), height=border + 1e-4, under=[high[0][1] - 0.003])
        assert abs(out - limit / 0.2) < 1e-4, out
        # Away from the ground, flat or not: the same room for any vertices, move and growth.
        rng = np.random.default_rng(16)
        for _ in range(300):
            points, gap, dc, dr = T._random_cloth(rng)
            C.sphereFlat = True
            flat = T._room(points, dc, dr)
            C.sphereFlat = False
            assert flat == T._room(points, dc, dr)
    finally:
        C.sphereFlat = saved
        C.nedoSphereRoom = rule


def test_flat_slide_at_the_ground():
    """Pressed onto the ground and sent along it into cloth (NEDO_SPHERE_ROOM=slide), the flat sphere goes over a
    fold near the ground rather than into it, and into cloth that lies there on the ground alone; for random sets of
    vertices, cloth under them, moves and growths, with its centre at 0.25 m or at its floor, no vertex higher than
    sphereLow and within a frame's limit of it that lies on other cloth ends deeper in the whole sphere than it was
    (nor in it if it was out), no other one higher than sphereLow more than a frame's limit, and the centre stays at
    or above its floor."""
    limit, _ = T._limits()
    saved, state, rule = _flat(True), C.state, T._rule("slide")
    try:
        C.state = C.State.RUN
        fold = _at(-0.4)
        asked, made, _ = _slide_at(fold, (0.05, 0.0, 0.0), 0.0, (0.0, LOW, 0.0), [fold[0][1] - 0.003])
        assert made[1] > 0.0 and made[0] > 0.0, made  # over a fold near the ground
        asked, made, _ = _slide_at(fold, (0.05, 0.0, 0.0), 0.0, (0.0, LOW, 0.0), [0.0])
        assert np.allclose(made, (0.05, 0.0, 0.0)), made  # into a wrinkle on the ground, by up to a frame's limit
        asked, made, _ = _slide_at(_at(-0.2), (0.05, 0.0, 0.0), 0.0, (0.0, LOW, 0.0), [0.1])
        assert np.allclose(made, (0.05, 0.0, 0.0)), made  # into higher cloth, by up to a frame's limit
        rng = np.random.default_rng(17)
        worst_held, worst_free, lowest, moved, held_count = 0.0, 0.0, math.inf, 0, 0
        floor = C.sphere_floor(0.5)
        for trial in range(600):
            centre = np.array([0.0, LOW if trial % 2 else floor, 0.0])
            count = int(rng.integers(1, 40))
            direction = rng.normal(size=(count, 3))
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            gap = rng.uniform(-0.05, 0.1, count)
            points = centre + (0.5 + gap)[:, None] * direction
            points[:, 1] = np.maximum(points[:, 1], 0.0005)
            gap = np.linalg.norm(points - centre, axis=1) - 0.5
            under = np.where(rng.random(count) < 0.5, 0.0, points[:, 1] * rng.uniform(0.0, 1.0, count))
            dc = rng.normal(size=3) * rng.uniform(0.0, 0.2)
            dr = float(rng.uniform(-0.03, 0.03))
            asked, made, grown = _slide_at(points, dc, dr, tuple(centre), under)
            after = np.linalg.norm(points - centre - made, axis=1) - (0.5 + grown)
            band = (points[:, 1] < C.sphereLow + limit) & (points[:, 1] >= C.sphereLow)
            held = band & (under > 0.0)
            held_count += int(held.sum())
            if held.any():
                worst_held = max(worst_held, float((np.minimum(gap, 0.0) - after)[held].max()))
            free = (points[:, 1] >= C.sphereLow) & ~held
            if free.any():
                worst_free = max(worst_free, float((-after - np.maximum(limit, -gap))[free].max()))
            lowest = min(lowest, centre[1] + made[1] - floor)
            moved += bool(np.abs(made).max() > 1e-4)
    finally:
        C.sphereFlat, C.state, C.nedoSphereRoom = saved, state, rule
    assert worst_held < 1e-5, f"a vertex on a fold near the ground ends {worst_held * 1e3:.3f} mm deeper in the sphere"
    assert worst_free < 1e-5, f"another vertex ends {worst_free * 1e3:.3f} mm past a frame's limit"
    assert lowest > -1e-6, f"the centre ends {-lowest * 1e3:.4f} mm under its floor"
    NOTES["test_flat_slide_at_the_ground"] = (f"600 random sets ({held_count} vertices on folds near the ground): "
                                              f"those {worst_held * 1e3:+.4f} mm, the others {worst_free * 1e3:+.4f} "
                                              f"mm, the sphere moves in {moved}")


def test_cloth_under():
    """`Cloth.cloth_under` finds the cloth straight under each vertex near the ground: a sheet 2 mm up and a smaller
    one 6 mm up over part of it, and a vertex high up. The lower sheet's vertices have the ground alone under them
    (their own triangles do not count), so do the upper sheet's beyond the lower one; the others have the lower
    sheet; the vertex high up is not looked under."""
    def sheet(n, step, corner, height):
        points = [[corner[0] + i * step, height, corner[1] + j * step] for j in range(n) for i in range(n)]
        tris = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                tris += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
        return points, tris

    T._limits()
    lower, lower_tris = sheet(5, 0.03, (0.0, 0.0), 0.002)
    upper, upper_tris = sheet(5, 0.03, (0.015, 0.015), 0.006)
    points = np.array(lower + upper + [[0.05, 0.2, 0.05]], dtype=np.float32)
    tris = np.array(lower_tris + [[a + 25, b + 25, c + 25] for a, b, c in upper_tris], dtype=np.int32)
    stand_in = SimpleNamespace(numParticles=len(points), hostTriIds=tris, _mesh=None,
                               pos=wp.array(points, dtype=wp.vec3), triIds=wp.array(tris, dtype=wp.int32))
    under = C.Cloth._cloth_under(stand_in)
    assert np.all(under[:25] == 0.0), under[:25]
    inside = [25 + j * 5 + i for j in range(4) for i in range(4)]  # over the lower sheet (its last row and column
    beyond = [k for k in range(25, 50) if k not in inside]          # are 1.5 cm past it)
    assert np.abs(under[inside] - 0.002).max() < 1e-6, under[inside]
    assert np.all(under[beyond] == 0.0) and under[50] == 0.0, (under[beyond], under[50])
    NOTES["test_cloth_under"] = f"{len(inside)} of 25 upper vertices over the lower sheet"


BESIDE = (-0.45, LOW, 0.06)  # the sphere of 0.5 m pressed onto the ground just beside the sheets of `_sheets_stand_in`
TOWARD = (0.05, 0.0, 0.0)  # a move into them


def _sheets_stand_in(tearing=False):
    """A stand-in for the cloth (tools/test_cloth_sphere.py's, its solver doing nothing but take the positions of a
    new mesh) that is two sheets on the ground, as in `test_cloth_under`: 5 by 5 vertices 3 cm apart 2 mm up, and as
    many 6 mm up over most of it; with the cloth's own `_cloth_under`, `_face_height`, `_tear`, `_tear_due` and `_remesh` (and
    with ``tearing``, a `Tearing` of the sheets, so that `Cloth._remesh` and `Cloth.reset` can run on it)."""
    n, step = 5, 0.03
    points, tris = [], []
    for k, (corner, height) in enumerate((((0.0, 0.0), 0.002), ((0.015, 0.015), 0.006))):
        points += [[corner[0] + i * step, height, corner[1] + j * step] for j in range(n) for i in range(n)]
        for j in range(n - 1):
            for i in range(n - 1):
                a = k * n * n + j * n + i
                tris += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    points, tris = np.array(points, dtype=np.float32), np.array(tris, dtype=np.int32)
    cloth = T._stand_in(5, points)
    driver = cloth.driver

    def remesh(faces, origin, positions=None):
        driver.positions = wp.array(np.asarray(positions, dtype=np.float32), dtype=wp.vec3)

    driver.remesh, driver.reset, driver.positions = remesh, lambda positions=None: None, wp.array(points, dtype=wp.vec3)
    cloth.pos, cloth.restPos = driver.positions, wp.array(points, dtype=wp.vec3)
    cloth.numParticles, cloth.numTris, cloth.hostTriIds = len(points), len(tris), tris
    cloth.triIds, cloth.root = wp.array(tris, dtype=wp.int32), np.arange(len(points))
    cloth.hostInvMass = wp.ones(len(points), dtype=float, device="cpu")
    cloth.contactRadius, cloth._mesh, cloth.anchors, cloth.meshChanges, cloth._pos_gl = 0.002, None, [], 0, None
    cloth._cloth_under = lambda: C.Cloth._cloth_under(cloth)
    cloth._face_height = lambda: C.Cloth._face_height(cloth)
    cloth._tear = lambda: C.Cloth._tear(cloth)
    cloth._untested, cloth._tear_due = 0, lambda count: C.Cloth._tear_due(cloth, count)
    cloth._remesh = lambda faces, origin, positions: C.Cloth._remesh(cloth, faces, origin, positions)
    if tearing:
        cloth.tearing = C.tear.Tearing(points, tris, C.tearStretch)
        # the colliders the tear's search reads where a frame ends (none: the solver does nothing)
        driver.solver = SimpleNamespace(colliders=[wp.zeros(2, dtype=C.colliders.Collider)] * 5)
    return cloth


def _ground_frame(cloth, dc):
    """A frame of `Cloth.simulate` on the stand-in, the room rules sliding and the face resting on the cloth
    (NEDO_SPHERE_THICK=1), with the sphere at `BESIDE` asked to move by ``dc``: the move it makes."""
    C.sphere = C.Sphere(center=wp.vec3(*BESIDE), radius=0.5)
    C.sphere.translate(wp.vec3(*[float(x) for x in dc]))
    C.Cloth.simulate(cloth)
    return np.array([C.sphere.dc[0], C.sphere.dc[1], C.sphere.dc[2]])


def _cut_upper(cloth):
    """The upper sheet of the stand-in cut in two along its middle column of edges, as `Cloth._tear` cuts: the five
    vertices of that column are doubled."""
    tearing, count = cloth.tearing, cloth.numParticles
    ends = np.sort(tearing.sides[:, 0, :2], axis=1)
    column = [25 + 5 * j + 2 for j in range(5)]
    line = [int(np.nonzero((ends[:, 0] == a) & (ends[:, 1] == b))[0][0]) for a, b in zip(column, column[1:])]
    torn = tearing.cut(line, cloth.hostPos.numpy())
    assert torn is not None
    cloth._remesh(tearing.faces, *torn)
    assert cloth.numParticles == count + 5, cloth.numParticles


def _check_under(cloth):
    """`Cloth._cloth_under` of the stand-in: a height for each vertex of its mesh as it is, the lower sheet (2 mm)
    under the upper sheet's vertices over it, copies included, and the ground alone under the others."""
    under = C.Cloth._cloth_under(cloth)
    x = cloth.hostPos.numpy()
    over = (cloth.root >= 25) & (x[:, 0] > 0.0) & (x[:, 0] < 0.12) & (x[:, 2] > 0.0) & (x[:, 2] < 0.12)
    assert len(under) == cloth.numParticles, (len(under), cloth.numParticles)
    assert np.abs(under[over] - 0.002).max() < 1e-6 and np.all(under[~over] == 0.0), under
    return int(over.sum())


def _thick_slide():
    """Set the room rules to slide and the face on the cloth (NEDO_SPHERE_THICK=1); returns what to restore."""
    saved = (C.sphereThick, C.state, T._rule("slide"))
    C.sphereThick, C.state = True, C.State.RUN
    return saved


def test_cloth_under_after_the_face():
    """With the face resting on the cloth (NEDO_SPHERE_THICK=1) and the room rules on, a still frame at the ground
    makes the rays' mesh in `Cloth._face_height` before `Cloth._cloth_under` ever ran: the next frame that moves the
    sphere still has a height for every vertex, and the sphere makes the move it makes when its first frame moves."""
    saved = _thick_slide()
    try:
        first = _ground_frame(_sheets_stand_in(), TOWARD)
        cloth = _sheets_stand_in()
        _ground_frame(cloth, (0.0, 0.0, 0.0))
        assert cloth._mesh is not None
        made = _ground_frame(cloth, TOWARD)
        over = _check_under(cloth)
    finally:
        C.sphereThick, C.state, C.nedoSphereRoom = saved
    assert np.abs(made - first).max() < 1e-6, (made, first)
    NOTES["test_cloth_under_after_the_face"] = (f"moved {np.round(made * 1e3, 2)} mm (asked "
                                                f"{np.array(TOWARD) * 1e3} mm); {over} vertices over the lower sheet")


def test_cloth_under_after_a_tear():
    """With the face resting on the cloth and the room rules on, a cut that doubles vertices (`Cloth._remesh`) while
    the sphere stands still at the ground: the still frames make the rays' mesh of the torn cloth in
    `Cloth._face_height`, and the next frame that moves the sphere has the heights of every vertex of it, copies
    included; the sphere makes the move it made before the cut."""
    saved = _thick_slide()
    try:
        cloth = _sheets_stand_in(tearing=True)
        whole = _ground_frame(cloth, TOWARD)
        _cut_upper(cloth)
        _ground_frame(cloth, (0.0, 0.0, 0.0))
        torn = _ground_frame(cloth, TOWARD)
        over = _check_under(cloth)
    finally:
        C.sphereThick, C.state, C.nedoSphereRoom = saved
    assert np.abs(torn - whole).max() < 1e-6, (torn, whole)
    NOTES["test_cloth_under_after_a_tear"] = f"{cloth.numParticles} vertices after the cut, {over} over the lower sheet"


def test_cloth_under_after_a_reset():
    """The same after the reset of a torn cloth (`Cloth.reset`, the R key): the cloth whole again, a still frame at the
    ground, then a frame that moves the sphere."""
    saved = _thick_slide()
    try:
        cloth = _sheets_stand_in(tearing=True)
        whole = _ground_frame(cloth, TOWARD)
        _cut_upper(cloth)
        _ground_frame(cloth, TOWARD)
        C.Cloth.reset(cloth)
        assert cloth.numParticles == 50, cloth.numParticles
        _ground_frame(cloth, (0.0, 0.0, 0.0))
        again = _ground_frame(cloth, TOWARD)
        _check_under(cloth)
    finally:
        C.sphereThick, C.state, C.nedoSphereRoom = saved
    assert np.abs(again - whole).max() < 1e-6, (again, whole)


def _locked(cloth, vertex, group):
    """A locked anchor (Ctrl at a pointer's release) of the stand-in at ``vertex``, holding its patch ``group``."""
    anchor = C.Particle(id=vertex, screen=wp.vec2(0.0, 0.0), depth=1.0)
    anchor.flags, anchor.pulling = C.AnchorFlag.LOCKED, False
    anchor.group = [(mid, wp.vec3f(0.0, 0.0, 0.0)) for mid in group]
    cloth.anchors.append(anchor.drag())
    C.Cloth.update_anchors(cloth)
    return anchor


def _anchored_stand_in():
    """The tearing stand-in with what `Cloth._remesh` needs for the anchors: the model of each new mesh (the 1-ring of
    its vertices, `Cloth._joined`) and the cloth's own `update_anchors`."""
    from nedo_warp.model import ClothModel
    cloth = _sheets_stand_in(tearing=True)
    remesh = cloth.driver.remesh

    def remesh_model(faces, origin, positions=None):
        remesh(faces, origin, positions)
        cloth.driver.model = ClothModel(cloth.tearing.rest.astype(np.float32), np.asarray(faces, dtype=np.int32))

    cloth.driver.remesh = remesh_model
    cloth._joined = lambda vertex, among: C.Cloth._joined(cloth, vertex, among)
    # the pulls' rings (NEDO_PULL_HELD), in the sheets' own layout: 5 vertices a row, 3 cm apart
    cloth._held_pulls = lambda pos: C.Cloth._held_pulls(cloth, pos)
    cloth.spacing, cloth.numCols = 0.03, 5
    return cloth


def _held(cloth):
    """The vertices held (inverse mass 0), and those of them that no anchor lists."""
    held = set(np.nonzero(cloth.hostInvMass.numpy() == 0.0)[0].tolist())
    listed = {a.id for a in cloth.anchors} | {mid for a in cloth.anchors for mid, _ in a.group}
    return held, held - listed


def test_locked_patch_cut_in_two():
    """A cut through the patch of a locked anchor (`Cloth._remesh`): the part of the patch that the cut parts from the
    anchor's vertex is free, so that unlocking it (Delete) frees the whole patch."""
    cloth = _anchored_stand_in()
    upper = [25 + 5 * j + i for j in range(1, 4) for i in range(4)]  # rows 1-3, columns 0-3: across the cut
    anchor = _locked(cloth, 25 + 5 * 2 + 1, [v for v in upper if v != 25 + 5 * 2 + 1])
    assert _held(cloth) == (set(upper), set()), _held(cloth)
    _cut_upper(cloth)
    held, lone = _held(cloth)
    assert not lone and anchor.id in held, (held, lone)
    anchor.flags &= ~C.AnchorFlag.LOCKED  # Delete
    C.Cloth.update_anchors(cloth)
    assert not cloth.anchors and (cloth.hostInvMass.numpy() == 1.0).all(), _held(cloth)
    NOTES["test_locked_patch_cut_in_two"] = f"{len(held)} of 12 held after the cut, none after Delete"


def test_locked_copy_at_a_reset():
    """A locked anchor on a copy that a cut made, its patch on both sides of the copy's vertex: the reset of the torn
    cloth (`Cloth.reset`, the R key) takes the copy away; the next frame's anchors raise nothing and hold nothing."""
    cloth = _anchored_stand_in()
    _cut_upper(cloth)
    copy = 50 + 2  # a copy of the middle of the cut column (`_cut_upper` doubles its 5 vertices)
    _locked(cloth, copy, [v for v in (51, 53, 25 + 5 * 2 + 1, 25 + 5 * 2 + 3) if v != copy])
    assert len(_held(cloth)[0]) == 5, _held(cloth)
    C.Cloth.reset(cloth)
    C.Cloth.update_anchors(cloth)
    assert cloth.numParticles == 50 and not cloth.anchors, (cloth.numParticles, cloth.anchors)
    assert (cloth.hostInvMass.numpy() == 1.0).all(), _held(cloth)


def test_pointer_on_a_torn_edge_at_a_reset():
    """A pointer (a finger, or the mouse: both pull an anchor whose patch follows them) holding the cloth at a lip of
    a cut, on a copy that the cut made or on the vertex it is a copy of, when the reset of the torn cloth comes
    (`Cloth.reset`, the R key): the cloth is whole again, and in the next frames, the pointer moving on, then let go
    (with Ctrl: locked), nothing is pulled or held."""
    told = []
    for vertex in (50 + 2, 25 + 5 * 2 + 2):  # a copy of the middle of the cut column, then the vertex itself
        cloth = _anchored_stand_in()
        _cut_upper(cloth)
        cloth._pointer_target = lambda particle, pos: pos[particle.id] + np.array([0.0, 0.01, 0.0], np.float32)
        neighbours = sorted({int(u) for face in cloth.hostTriIds if vertex in face for u in face} - {vertex})
        anchor = C.Particle(id=vertex, screen=wp.vec2(0.0, 0.0), depth=1.0).drag()
        anchor.pulling = True
        anchor.group = [(mid, wp.vec3f(0.0, 0.0, 0.0)) for mid in neighbours]
        cloth.anchors.append(anchor)
        C.Cloth.update_anchors(cloth)
        assert len(cloth.activeGrabs) == 1, cloth.activeGrabs
        C.Cloth.reset(cloth)
        assert cloth.numParticles == 50 and not cloth.tearing.torn, cloth.numParticles
        anchor.screen = wp.vec2(40.0, 0.0)  # the pointer moves on, still pressed
        C.Cloth.update_anchors(cloth)
        _ground_frame(cloth, (0.0, 0.0, 0.0))
        anchor.flags = (anchor.flags & ~C.AnchorFlag.ACTIVE) | C.AnchorFlag.LOCKED  # let go, with Ctrl
        C.Cloth.update_anchors(cloth)
        _ground_frame(cloth, (0.0, 0.0, 0.0))
        assert not cloth.activeGrabs and not cloth.anchors, (cloth.activeGrabs, cloth.anchors)
        assert (cloth.hostInvMass.numpy() == 1.0).all(), _held(cloth)
        told.append(len(neighbours) + 1)
    NOTES["test_pointer_on_a_torn_edge_at_a_reset"] = f"patches of {told} vertices; none pulled or held after R"


TESTS = [
    test_flat_sphere_goes_down_to_the_ground,
    test_flat_sphere_collider,
    test_flat_rules_hold_at_the_ground_only,
    test_flat_slide_at_the_ground,
    test_cloth_under,
    test_cloth_under_after_the_face,
    test_cloth_under_after_a_tear,
    test_cloth_under_after_a_reset,
    test_locked_patch_cut_in_two,
    test_locked_copy_at_a_reset,
    test_pointer_on_a_torn_edge_at_a_reset,
]


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    failed = 0
    for test, flat in [(test, True) for test in TESTS] + [(test, False) for test in T.TESTS]:
        saved = _flat(flat)
        start = time.perf_counter()
        try:
            test()
        except Exception as error:  # report every test, then fail at the end
            failed += 1
            print(f"FAIL {test.__name__}: {type(error).__name__}: {error}")
            continue
        finally:
            C.sphereFlat = saved
        note = NOTES.get(test.__name__) or T.NOTES.get(test.__name__)
        print(f"PASS {test.__name__}{'' if flat else ' (NEDO_SPHERE_FLAT=0)'} ({time.perf_counter() - start:.1f} s)"
              + (f": {note}" if note else ""))
    sys.exit(1 if failed else 0)
