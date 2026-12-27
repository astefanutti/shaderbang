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


TESTS = [
    test_flat_sphere_goes_down_to_the_ground,
    test_flat_sphere_collider,
    test_flat_rules_hold_at_the_ground_only,
    test_flat_slide_at_the_ground,
    test_cloth_under,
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
