"""Tests of the sphere's mass in the cloth demo (examples/cloth_nedo.py, NEDO_SPHERE_MASS): what the sphere keeps of
its motion when the hand lets it go, what takes it back, and what slows it.

Run from anywhere::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_sphere_inertia.py

The mass is set here whatever the environment says. No cloth is simulated but in the last test: the others drive
`Sphere` and `Cloth.simulate` on tools/test_cloth_sphere.py's stand-in for the cloth (a few hand-placed vertices and a
solver that does nothing), with the cloth's push on the sphere given by hand. The last one weighs a small cloth on
the GPU (`Cloth._weigh`, `Cloth._given`).
"""

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_cloth_sphere as T  # noqa: E402  (puts examples/ on the path and imports cloth_nedo)

C, wp = T.C, T.wp
NOTES = {}
MASS = 2.0  # [kg] at 0.5 m
FAR = [[50.0, 0.0, 0.0]]  # a vertex that is nowhere near the sphere


class Setting:
    """The mass, the sphere rule (NEDO_SPHERE_ROOM) and the state of the demo for a test, put back after it."""

    def __init__(self, mass=MASS, room="slide", state=None):
        self.values = dict(nedoSphereMass=mass, nedoSphereRoom=room, state=state or C.State.RUN)

    def __enter__(self):
        self.saved = {name: getattr(C, name) for name in self.values}
        for name, value in self.values.items():
            setattr(C, name, value)
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            setattr(C, name, value)


def _cloth(points=FAR, steps=5):
    cloth = T._stand_in(steps, points)
    cloth._weigh = lambda row: None
    return cloth


def _sphere(center=(0.0, 1.5, 0.0), radius=0.5):
    C.sphere = C.Sphere(center=wp.vec3(*center), radius=radius)
    return C.sphere


def _frame(cloth, held=0, dc=None, turn=None, steps=None):
    """One frame as the demo runs it: the hand (``held`` fingers, asking for a move ``dc`` and a turn ``turn``, a
    rotation vector), the cloth's frame (or ``steps`` time steps of it), the sphere's commit."""
    if held:
        C.sphere.hold(held)
        if dc is not None:
            C.sphere.translate(wp.vec3(*[float(k) for k in dc]))
        if turn is not None:
            C.sphere.rotate(C.quat_from_rotation(wp.vec3(*[float(k) for k in turn])))
    if C.state & (C.State.RUN | C.State.STEP):
        C.Cloth.simulate(cloth, steps=steps)
    C.sphere.post_render()


def _x(sphere):
    return np.array([sphere.center[0], sphere.center[1], sphere.center[2]], dtype=np.float64)


def _angle(q):
    return 2.0 * math.acos(min(1.0, abs(float(q[3]))))


def test_thrown_sphere_flies_on():
    """Let go while it moves, the sphere goes on at the mean speed of its last three held frames, slowed by the air
    alone where it touches no cloth, and stops once slower than the cloth's sleep speed, after about its speed over
    the air's rate; without a mass it stops with the hand."""
    T._limits()
    decay = math.exp(-C.sphereAir * C.frameTime)
    for mass in (MASS, 0.0):
        with Setting(mass=mass):
            sphere = _sphere()
            cloth = _cloth()
            for _ in range(6):
                _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
            start = _x(sphere)
            for _ in range(300):
                _frame(cloth)
            gone = float(_x(sphere)[0] - start[0])
            if mass:
                tail = C.sphereSleep * C.frameTime / (1.0 - decay)  # what the air would still take from that speed
                assert 0.0 <= 0.05 / (1.0 - decay) - gone < tail + 1e-3, (gone, 0.05 / (1.0 - decay), tail)
                assert float(wp.length(sphere.velocity)) == 0.0
                assert abs(float(_x(sphere)[1]) - 1.5) < 1e-6, "the throw is level: the sphere has no weight"
                NOTES["test_thrown_sphere_flies_on"] = f"5 cm a frame let go: {gone:.3f} m on"
            else:
                assert gone == 0.0, gone


def test_the_hand_catches_it():
    """Fingers that land on the screen take a flying sphere over: it stops the frame they are counted, follows them,
    and stays where they let it go if they stood still."""
    T._limits()
    with Setting():
        sphere = _sphere()
        cloth = _cloth()
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
        for _ in range(10):
            _frame(cloth)
        assert float(sphere.velocity[0]) > 1.0
        _frame(cloth, held=4, dc=(0.0, 0.0, 0.0))  # the hand lands: no move asked
        caught = _x(sphere)
        assert float(wp.length(sphere.velocity)) == 0.0
        for _ in range(3):
            _frame(cloth, held=4, dc=(0.0, 0.0, 0.0))
        for _ in range(30):
            _frame(cloth)
        assert np.abs(_x(sphere) - caught).max() == 0.0, _x(sphere) - caught
        # Caught by 5 fingers that turn it: it stops moving and turns with them.
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
        _frame(cloth)
        for _ in range(4):
            _frame(cloth, held=5, turn=(0.0, 0.1, 0.0))
        here = _x(sphere)
        _frame(cloth)
        decay = math.exp(-C.sphereAir * C.frameTime)
        assert np.abs(_x(sphere) - here).max() < 1e-12 and abs(float(sphere.spin[1]) - 3.0 * decay) < 1e-4, sphere.spin


def test_fingers_that_lift_one_by_one():
    """A spin let go as a hand does, one finger first: the frames that count 4 fingers (1 or 2 of them) move the
    sphere by their swipe (as without a mass), but neither those moves nor those frames' stop of the turn are kept;
    the sphere turns on and does not fly off sideways."""
    T._limits()
    for frames_at_four in (1, 2):
        with Setting():
            sphere = _sphere()
            cloth = _cloth()
            for _ in range(5):
                _frame(cloth, held=5, turn=(0.0, 0.2, 0.0))
            for _ in range(frames_at_four):
                _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))  # the thumb is off, the others still swipe
            assert abs(float(_x(sphere)[0]) - 0.05 * frames_at_four) < 1e-6, frames_at_four  # float32
            after = _x(sphere)
            q = sphere.quat
            _frame(cloth)  # all off
            assert np.abs(_x(sphere) - after).max() < 1e-12, ("a sideways throw", frames_at_four)
            turned = _angle(sphere.quat * wp.quat_inverse(q))
            assert abs(turned - 0.2) < 1e-4, (turned, frames_at_four)


def test_the_carry_ends_with_the_hand():
    """A move faster than the limit while held is made at the limit and the rest waits (the carry); let go, the
    sphere flies on at the limit speed it had and what waited is dropped."""
    limit, _ = T._limits()
    decay = math.exp(-C.sphereAir * C.frameTime)
    with Setting():
        sphere = _sphere()
        cloth = _cloth()
        for _ in range(3):
            _frame(cloth, held=4, dc=(0.3, 0.0, 0.0))
        assert float(sphere.dc[0]) > 0.5, "the carry"
        start = _x(sphere)
        _frame(cloth)
        assert abs(float(_x(sphere)[0] - start[0]) - limit) < 1e-6
        assert float(wp.length(sphere.dc)) < limit, "what waited was dropped"
        x1 = _x(sphere)
        _frame(cloth)
        assert abs(float(_x(sphere)[0] - x1[0]) - limit * decay) < 1e-6


def test_a_hand_that_stops_throws_nothing():
    """A hand that swipes faster than the limit and then stands still with its fingers on (the 4, or a fifth that
    lands and turns it by nothing) gives the sphere no motion, although the moves that waited still carry it: let go
    3 frames or more after it stopped, the sphere ends where the hand sent it, as without a mass. Let go while still
    swiping, it flies on at the limit."""
    limit, _ = T._limits()
    for fingers in (4, 5):
        for still in (0, 3, 6):  # the moves that waited run 9 to 10 frames more
            with Setting():
                sphere = _sphere()
                cloth = _cloth()
                for _ in range(4):
                    _frame(cloth, held=4, dc=(0.3, 0.0, 0.0))
                for _ in range(still):
                    if fingers == 4:
                        _frame(cloth, held=4, dc=(0.0, 0.0, 0.0))
                    else:
                        _frame(cloth, held=5, turn=(0.0, 0.0, 0.0))
                assert float(sphere.dc[0]) > 0.0, "the moves that waited still carry it"
                speed = float(wp.length(sphere.velocity))
                for _ in range(60):
                    _frame(cloth)
                if still == 0:
                    assert abs(speed - limit / C.frameTime) < 1e-3, (fingers, still, speed)
                else:
                    assert speed == 0.0 and float(wp.length(sphere.velocity)) == 0.0, (fingers, still, speed)
                    sent = np.array([1.2, 1.5, 0.0])
                    assert np.abs(_x(sphere) - sent).max() < 1e-5, (fingers, still, _x(sphere) - sent)


def test_cloth_that_holds_it_stops_it():
    """Flying at cloth that leaves no room, the sphere's velocity becomes the move made along the move it was sent:
    with NEDO_SPHERE_ROOM=1 it stops one frame's limit into that cloth (the room `_sphere_room` leaves) and does not
    push at it for good; with slide what the slide turns aside or lifts is not kept, the sphere goes on the way it
    was thrown at the speed that it made that way; with 0 it goes through."""
    limit, _ = T._limits()
    decay = math.exp(-C.sphereAir * C.frameTime)
    wall = [[0.5 + 0.25 * limit + 0.001 * k, 1.5 + 0.01 * k, 0.0] for k in range(3)]
    for room in ("1", "slide", "0"):
        with Setting(room=room):
            sphere = _sphere()
            cloth = _cloth(wall)
            for _ in range(3):
                _frame(cloth, held=4, dc=(0.06, 0.0, 0.0))
            for _ in range(20):
                before = _x(sphere)
                _frame(cloth)
                made = max(float(_x(sphere)[0] - before[0]), 0.0) / C.frameTime * decay
                v = np.array(sphere.velocity, dtype=np.float64)
                assert abs(v[0] - made) < 1e-4 and np.abs(v[1:]).max() == 0.0, (room, made, v)
            speed = float(wp.length(sphere.velocity))
            if room == "0":
                assert float(_x(sphere)[0]) > 0.5 and speed > 0.5, (_x(sphere), speed)
            elif room == "1":
                assert speed < 1e-6 and float(_x(sphere)[0]) < 1.25 * limit + 1e-3, (_x(sphere), speed)


def test_the_floor():
    """Thrown down at a slant, the round sphere stops going down at its floor (sphere_floor) and glides on along the
    ground at the speed it had along it."""
    T._limits()
    with Setting():
        sphere = _sphere(center=(0.0, 0.7, 0.0))
        cloth = _cloth()
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.04, -0.04, 0.0))
        for _ in range(40):
            _frame(cloth)
        floor = C.sphere_floor(0.5)
        assert abs(float(sphere.center[1]) - floor) < 1e-6 and abs(float(sphere.velocity[1])) < 1e-5, sphere.velocity
        assert float(sphere.velocity[0]) > 0.2, sphere.velocity


def test_pause_and_time_steps():
    """Paused, a flying sphere stays where it is and keeps its velocity; in the time-step mode (S) a step moves it a
    fifth of a frame's flight and the air takes a fifth of a frame's share."""
    T._limits()
    with Setting():
        sphere = _sphere()
        cloth = _cloth()
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
        _frame(cloth)
        v = float(sphere.velocity[0])
        here = _x(sphere)
        C.state = C.State(0)
        for _ in range(10):
            _frame(cloth)
        assert np.abs(_x(sphere) - here).max() == 0.0 and float(sphere.velocity[0]) == v
        C.state = C.State.STEP | C.State.TIME_STEP
        _frame(cloth, steps=1)
        assert abs(float(_x(sphere)[0] - here[0]) - v * C.frameTime / 5.0) < 1e-6, (_x(sphere) - here, v)
        assert abs(float(sphere.velocity[0]) - v * math.exp(-C.sphereAir * C.frameTime / 5.0)) < 1e-4, sphere.velocity


def test_moved_while_paused():
    """A hand that moves the sphere while paused places it: once running again, the sphere goes all the way there, as
    without a mass (the limits spread it over frames), and has no motion after; a sphere caught while paused stops."""
    T._limits()
    for mass in (MASS, 0.0):
        with Setting(mass=mass):
            sphere = _sphere()
            cloth = _cloth()
            for _ in range(3):
                _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
            C.state = C.State(0)
            for _ in range(6):
                _frame(cloth, held=4, dc=(0.0, 0.0, 0.1))
            C.state = C.State.RUN
            for _ in range(20):
                _frame(cloth)
            assert abs(float(sphere.center[2]) - 0.6) < 1e-5, (mass, sphere.center)
            assert float(wp.length(sphere.velocity)) == 0.0 and not sphere.placed, (mass, sphere.velocity)
    with Setting():
        sphere = _sphere()
        cloth = _cloth()
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
        _frame(cloth)
        assert float(sphere.velocity[0]) > 1.0
        C.state = C.State(0)
        _frame(cloth, held=4)
        C.state = C.State.RUN
        here = _x(sphere)
        for _ in range(10):
            _frame(cloth)
        assert np.abs(_x(sphere) - here).max() == 0.0 and float(wp.length(sphere.velocity)) == 0.0


def test_growth_at_the_ground():
    """The round sphere (NEDO_SPHERE_FLAT=0) that grows on the ground is lifted by its floor (sphere_floor) as it
    grows: let go, it does not keep that lift as a motion, and stays on its floor."""
    T._limits()
    flat = C.sphereFlat
    C.sphereFlat = False
    try:
        with Setting():
            sphere = _sphere(center=(0.0, C.sphere_floor(0.5), 0.0))
            cloth = _cloth()
            for _ in range(6):
                sphere.hold(5)
                sphere.resize(0.02)
                _frame(cloth)
            assert float(sphere.center[1]) > C.sphere_floor(0.5) + 0.05, sphere.center
            for _ in range(20):
                _frame(cloth)
            assert float(wp.length(sphere.velocity)) == 0.0, sphere.velocity
            assert abs(float(sphere.center[1]) - C.sphere_floor(float(sphere.radius))) < 1e-5, (sphere.center,
                                                                                               sphere.radius)
    finally:
        C.sphereFlat = flat


def test_a_still_sphere_is_left_alone():
    """Let go and still, the sphere is not moved again, not even by the rounding of its floor (sphere_floor): the
    frames ask nothing of it, and the room rules do not look for the cloth under it, as without a mass."""
    T._limits()
    for mass in (MASS, 0.0):
        with Setting(mass=mass):
            sphere = _sphere(center=(0.0, float(C.sphere_floor(0.5)) - 1e-6, 0.0))
            cloth = _cloth()
            looked = []
            cloth._cloth_under = lambda: looked.append(1)
            here = _x(sphere)
            for _ in range(10):
                _frame(cloth)
            assert not looked and np.abs(_x(sphere) - here).max() == 0.0, (mass, len(looked), _x(sphere) - here)


def test_the_cloth_only_slows_it():
    """The cloth's push on the free sphere (Cloth._given, here given by hand) takes each part of the sphere's motion
    along the axes of the scene toward zero, never past it, and neither adds a part, nor speeds it up, nor moves it
    from rest; the same for the spin, by the moment of inertia, 2/5 m r^2."""
    T._limits()

    def near(a, b):
        return np.allclose(np.array(a, dtype=np.float64), np.array(b, dtype=np.float64), atol=1e-9)

    motion = wp.vec3(2.0, 0.0, 0.0)
    assert near(C.slowed(motion, wp.vec3(0.5, 3.0, 0.0)), motion)
    assert near(C.slowed(motion, wp.vec3(-0.5, 3.0, 0.0)), (1.5, 0.0, 0.0))
    assert near(C.slowed(motion, wp.vec3(-5.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
    assert near(C.slowed(wp.vec3(), wp.vec3(-5.0, 1.0, 0.0)), (0.0, 0.0, 0.0))
    # thrown down at a slant onto cloth on the ground: the fall stops, the slide goes on, slowed by its friction
    assert near(C.slowed(wp.vec3(1.5, -1.5, 0.0), wp.vec3(-0.5, 3.8, 0.0)), (1.0, 0.0, 0.0))
    # the weight of a drape on a sphere thrown sideways does not carry it down
    assert near(C.slowed(motion, wp.vec3(-0.2, -3.0, 0.4)), (1.8, 0.0, 0.0))
    decay = math.exp(-C.sphereAir * C.frameTime)
    with Setting():
        mass, inertia = C.Sphere.mass(0.5)
        assert mass == MASS and abs(inertia - 0.4 * MASS * 0.25) < 1e-12
        assert abs(C.Sphere.mass(1.0)[0] - 8.0 * MASS) < 1e-12, "the mass follows the cube of the radius"
        sphere = _sphere()
        cloth = _cloth()
        for _ in range(4):
            _frame(cloth, held=4, dc=(0.05, 0.0, 0.0))
        for _ in range(4):
            _frame(cloth, held=5, turn=(0.0, 0.1, 0.0))
        for _ in range(4):
            _frame(cloth, held=5, dc=(0.05, 0.0, 0.0), turn=(0.0, 0.1, 0.0))
        # Free: the sphere gave the cloth 1 N s along its motion, 5 N s up, and 0.05 N m s about its spin's axis.
        sphere.felt = lambda: (wp.vec3(1.0, 5.0, 0.0), wp.vec3(0.0, 0.05, 0.02))
        _frame(cloth)
        assert near(sphere.velocity, ((1.5 - 1.0 / MASS) * decay, 0.0, 0.0)), sphere.velocity
        assert near(sphere.spin, (0.0, (3.0 - 0.05 / inertia) * decay, 0.0)), sphere.spin
        # At rest, a push of the cloth does not move it.
        sphere = _sphere()
        for _ in range(2):
            sphere.felt = lambda: (wp.vec3(-3.0, -40.0, 0.0), wp.vec3(0.0, 2.0, 0.0))
            _frame(cloth)
        assert float(wp.length(sphere.velocity)) == 0.0 and float(wp.length(sphere.spin)) == 0.0
        assert np.abs(_x(sphere) - np.array([0.0, 1.5, 0.0])).max() == 0.0


def test_the_cloth_weighed():
    """The cloth's momentum budget on a cloth of 20 cells a side (GPU): falling through free air onto nothing, it
    gives the sphere nothing (no vertex touches it); draped on the still sphere and resting there 8 s after the start,
    what the sphere gives it is a part of the cloth's weight, up, and a few hundredths of it sideways (in the mean of
    the last 30 frames 0.1 to 1.3 N of the 70.6 N, at most 0.3 to 3.1 N in a frame: 4 runs, the solver's results
    differ from run to run); the sphere is not moved by it."""
    with Setting():
        C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        cloth = C.Cloth(y_offset=2.2, num_x=20, num_y=20, spacing=6.0 / 20)
        cloth.init_headless()
        run_frame = cloth.driver.frame

        def weighed(*args, **kwargs):  # the budget of every frame: the demo takes it only while the sphere flies
            cloth._weigh(0)
            run_frame(*args, **kwargs)
            cloth._weigh(1)

        cloth.driver.frame = weighed
        held = []
        for frame in range(240):
            cloth.update_anchors()
            C.Cloth.simulate(cloth)
            given = C.sphere.felt() if C.sphere.felt is not None else None
            held.append(None if given is None else np.array(given[0], dtype=np.float64) / C.frameTime)
            C.sphere.post_render()
        assert held[0] is None, "touched before the fall"
        rest = np.array([h for h in held[-30:] if h is not None])
        assert len(rest) == 30, "the drape does not touch the sphere"
        weight = float(cloth.driver.model.mass.sum()) * C.gravity
        side = rest[:, [0, 2]]
        assert np.abs(side.mean(axis=0)).max() < 0.05 * weight and np.abs(side).max() < 0.1 * weight, (
            side.mean(axis=0), np.abs(side).max(), weight)
        assert 0.05 * weight < rest[:, 1].min() and rest[:, 1].max() < weight, (rest[:, 1].min(), weight)
        assert np.abs(_x(C.sphere) - np.array([0.0, 1.5, 0.0])).max() == 0.0
    NOTES["test_the_cloth_weighed"] = (f"the sphere holds {rest[:, 1].mean():.2f} N of the cloth's {weight:.2f} N, "
                                       f"sideways {np.abs(side.mean(axis=0)).max():.2f} N in the mean of the last 30 "
                                       f"frames, {np.abs(side).max():.2f} N at most")


TESTS = [
    test_thrown_sphere_flies_on,
    test_the_hand_catches_it,
    test_fingers_that_lift_one_by_one,
    test_the_carry_ends_with_the_hand,
    test_a_hand_that_stops_throws_nothing,
    test_cloth_that_holds_it_stops_it,
    test_the_floor,
    test_pause_and_time_steps,
    test_moved_while_paused,
    test_growth_at_the_ground,
    test_a_still_sphere_is_left_alone,
    test_the_cloth_only_slows_it,
    test_the_cloth_weighed,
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
