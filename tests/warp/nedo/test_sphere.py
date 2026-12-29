# SPDX-License-Identifier: Apache-2.0
"""Tests of the sphere that a hand moves among the cloth (shaderbang/warp/nedo/sphere.py): its limits, the ground, its
colliders, and its motion with a mass.

Run from the root of the repository: ``python tests/warp/nedo/test_sphere.py``.

Most run on a stand-in for the driver; the rays run on small sheets, and the last test weighs a small simulated cloth.
"""

import math
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402

from helpers import grid_mesh, main, merge_meshes  # noqa: E402
from shaderbang.warp.nedo import energy  # noqa: E402
from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import Material  # noqa: E402
from shaderbang.warp.nedo.solver import SolverConfig  # noqa: E402
from shaderbang.warp.nedo.sphere import SphereBody, SphereConfig, quat_from_rotation, slowed  # noqa: E402
from shaderbang.warp.nedo.tear import Tearing  # noqa: E402

DEVICE = "cuda:0"
STEPS, FRAME = 5, 1.0 / 30.0
CONFIG = SolverConfig(dt=FRAME / STEPS, query_radius=0.018, contact_radius=0.002)  # those of a sheet of 3 cm cells
HOP = STEPS * CONFIG.ball_radius
LIMIT = 7.0 * HOP / 3.0  # the farthest the sphere moves in a frame
FLOOR = 0.004 + LIMIT  # the lowest height of its centre
MASS = 2.0  # [kg] at 0.5 m
DECAY = math.exp(-0.9 * FRAME)  # what the air leaves of a speed after a frame


class Ball(SphereBody):
    """A sphere on the stand-in: what it gave the cloth over each frame of its flight (`gives`) is given by hand."""

    gives = None

    def __init__(self, centre=(0.0, 1.5, 0.0), radius=0.5, **config):
        super().__init__(wp.vec3(*[float(x) for x in centre]), radius, SphereConfig(**config))
        self.colliders = {}
        self.attach(SimpleNamespace(
            steps=STEPS, frame_dt=FRAME, config=CONFIG, solver=SimpleNamespace(device=wp.get_device(DEVICE)),
            set_colliders=lambda k, bodies, key=None: self.colliders.__setitem__(k, (bodies, key))))

    def _weigh(self, row):
        pass

    def _given(self):
        return self.gives

    def ask(self, dc=(0.0, 0.0, 0.0), dr=0.0, turn=None):
        self.translate(wp.vec3(*[float(x) for x in dc]))
        self.resize(dr)
        if turn is not None:
            self.rotate(quat_from_rotation(wp.vec3(*[float(x) for x in turn])))
        return self

    def frame(self, steps=STEPS, by_hand=False, held=0, **asked):
        """A frame: the hand (``held`` fingers, asking for ``asked``)."""
        if held:
            self.held = held
        if asked:
            self.ask(**asked)
        self.start_frame(steps, by_hand)
        self.end_frame()
        self.commit()

    @property
    def x(self):
        return np.array(self.center, dtype=np.float64)


def _angle(q):
    return 2.0 * math.acos(min(1.0, abs(float(q[3]))))


def _same_turn(q, r):
    return abs(abs(wp.dot(wp.vec4(*q), wp.vec4(*r))) - 1.0) < 1e-5


def test_limits_of_a_frame():
    """The sphere moves and grows in a frame by what its time steps move cloth out of the way, half a metre at most."""
    ball = Ball()
    assert abs(ball.grow_limit - HOP) < 1e-12 and abs(ball.move_limit - LIMIT) < 1e-12
    assert abs(ball.floor() - FLOOR) < 1e-12
    ball.driver.steps = 100
    ball.attach(ball.driver)
    assert ball.move_limit == 0.5 and abs(ball.grow_limit - 20.0 * HOP) < 1e-9


def test_translate_at_the_ground():
    """A move down and along the ground keeps the whole move along the ground, also when the two are asked for one after
    the other while paused; the part into the ground is taken off, and the speed limit is left to the frame."""
    ball = Ball(centre=(0.0, FLOOR, 0.0)).ask((0.4, -0.4, 0.0))
    assert abs(ball.dc[0] - 0.4) < 1e-6 and abs(ball.dc[1]) < 1e-6, ball.dc
    ball = Ball(centre=(0.0, FLOOR, 0.0)).ask((0.5, 0.0, 0.0)).ask((0.0, -0.5, 0.0))
    assert abs(ball.dc[0] - 0.5) < 1e-6, f"{ball.dc[0]:.4f} of the side move is left"


def test_goes_down_to_its_floor():
    """The sphere goes down until its centre is a frame's limit and twice its face's height above the ground, whatever
    is asked while paused (moves and resizes in any order), and so does any common fraction of the move and the growth
    (what the frames take of them, one after the other); one that grows at the ground is not lifted: its face widens."""
    rng = np.random.default_rng(15)
    lowest = math.inf
    ball = Ball()
    for _ in range(5000):
        ball.center, ball.dc, ball.dr = wp.vec3(0.0, float(rng.uniform(FLOOR, 0.8)), 0.0), wp.vec3(), 0.0
        for _ in range(int(rng.integers(1, 7))):
            if rng.random() < 0.6:
                ball.translate(wp.vec3(*rng.uniform(-0.6, 0.6, 3)))
            else:
                ball.resize(float(rng.uniform(-0.2, 0.2)))
        for keep in (1.0, 0.37, 0.2):
            lowest = min(lowest, ball.center[1] + keep * ball.dc[1] - FLOOR)
    assert lowest > -1e-7, f"the centre is asked {-lowest * 1e3:.4f} mm under its floor"
    ball, frames = Ball(centre=(0.0, 0.55, 0.0)), 0
    while ball.center[1] > FLOOR + 1e-7 and frames < 20:
        ball.frame(dc=(0.0, -1.0, 0.0))
        frames += 1
    assert abs(ball.center[1] - FLOOR) < 1e-6, ball.center
    ball.ask(dr=0.03)
    assert abs(ball.dc[1]) < 1e-7 and ball.dr > 0.0, (ball.dc, ball.dr)  # float32 rounding only
    return f"5000 paused sequences: lowest {lowest * 1e3:+.4f} mm from the floor; down from 0.55 m in {frames} frames"


def test_time_steps_take_the_whole_edit():
    """An edit made while paused is taken over as many time steps by hand as it needs, a fifth of the frame's limits
    each, its turn with it, and nothing of it is left afterwards; a running frame takes what the limits allow and leaves
    the rest of the edit for the next frames."""
    turned = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0)
    ball = Ball().ask((0.08, 0.0, 0.0), 0.03)
    ball.rotate(turned)
    asked = turned * ball.quat
    steps, most = 0, 0.0
    while (wp.length(ball.dc) > 0.0 or ball.dr != 0.0) and steps < 50:
        before, q = ball.x, ball.quat
        ball.frame(steps=1, by_hand=True)
        assert np.linalg.norm(ball.x - before) <= LIMIT / 5.0 + 1e-6
        most = max(most, _angle(ball.quat * wp.quat_inverse(q)))
        steps += 1
    assert steps == 5 and abs(ball.center[0] - 0.08) < 1e-6 and abs(ball.radius - 0.53) < 1e-6, (
        steps, ball.center[0], ball.radius)
    assert most < 0.3, f"a step took {most:.2f} rad of a turn of 1 rad"
    assert _same_turn(ball.quat, asked), "the turn is not the one asked for"
    ball.frame(steps=1, by_hand=True)  # nothing is left of the edit: one more step turns nothing
    assert _angle(ball.dq) < 3e-3 and _same_turn(ball.quat, asked), "a step with no edit turned"
    ball = Ball().ask((0.3, 0.0, 0.0))
    ball.frame()
    assert abs(ball.center[0] - LIMIT) < 1e-6 and abs(ball.dc[0] - (0.3 - LIMIT)) < 1e-6, ball.dc
    frames = 1
    while wp.length(ball.dc) > 0.0 and frames < 50:
        ball.frame()
        frames += 1
    assert frames == math.ceil(0.3 / LIMIT) and abs(ball.center[0] - 0.3) < 1e-6, (frames, ball.center)


def test_a_frame_of_two_time_steps():
    """A running frame of two time steps has two fifths of the frame's limits and the rules of a running frame: what the
    limits cut waits, and the turn is made whole."""
    ball = Ball().ask((0.2, 0.0, 0.0), turn=(0.0, 0.5, 0.0))
    ball.frame(steps=2)
    assert abs(ball.center[0] - 0.4 * LIMIT) < 1e-6 and abs(ball.dc[0] - (0.2 - 0.4 * LIMIT)) < 1e-6, (ball.x, ball.dc)
    assert abs(_angle(ball.quat) - 0.5) < 1e-5, "the turn was cut"


# At the ground

def test_colliders():
    """The solver gets in every time step the ground and a sphere cut flat above it, its face facing down, with the
    face's friction and the sphere's on its round part, where the frame has taken them by then."""
    ball = Ball(centre=(0.1, 0.3, 0.0)).ask((0.0, -0.05, 0.02), 0.01, turn=(0.0, 0.5, 0.0))
    ball.start_frame(STEPS)
    assert sorted(ball.colliders) == list(range(5))
    for k, ((ground, body), _) in ball.colliders.items():
        end = np.array([0.1, 0.3 - 0.01 * (k + 1), 0.004 * (k + 1)])
        assert ground.kind == energy.COLLIDER_HALF_SPACE and abs(ground.friction - 0.65) < 1e-7
        assert body.kind == energy.COLLIDER_CUT_SPHERE, body.kind
        assert np.abs(np.array(body.point) - end).max() < 1e-6, (k, body.point)
        assert abs(body.radius - (0.5 + 0.002 * (k + 1))) < 1e-6 and abs(body.friction - 0.4) < 1e-7
        assert np.abs(np.array(body.normal) - [0.0, -1.0, 0.0]).max() < 1e-7, body.normal
        assert abs(body.cut - (end[1] - 0.002)) < 1e-6 and abs(body.face_friction - 2.0) < 1e-6, (k, body.cut)
        assert np.abs(np.array(body.linear) - [0.0, -0.01, 0.004]).max() < 1e-7 and abs(body.growth - 0.002) < 1e-7
        assert np.abs(np.array(body.angular) - [0.0, 0.1, 0.0]).max() < 1e-6, body.angular
    assert len({key for _, key in ball.colliders.values()}) == 5


def _sheets(room=64):
    """The driver of a cloth that is two sheets of 5 by 5 vertices 3 cm apart, 2 mm up and 6 mm up over most of the
    first, and a sphere whose face rests on the cloth."""
    points, faces = merge_meshes([grid_mesh(5, 5, 0.03, origin=(0.0, 0.002, 0.0)),
                                  grid_mesh(5, 5, 0.03, origin=(0.015, 0.006, 0.015))])
    driver = ClothDriver(points, faces, steps=STEPS, query_radius=0.018, contact_radius=0.002, room=room, device=DEVICE)
    ball = SphereBody(wp.vec3(), 0.5, SphereConfig(thick=True))
    ball.attach(driver)
    return driver, ball


def _layers(ball, centre):
    """The layers of cloth on which the face rests with the sphere at ``centre``."""
    ball.center, ball.face = wp.vec3(*centre), 0.005
    ball.start_frame(STEPS)
    return ball.next_face / 0.002


OVER = (0.06, 0.25, 0.06)  # the sphere pressed onto the ground over the sheets of `_sheets`


def test_face_rests_on_the_layers():
    """The face goes to one thickness for each layer of the thickest pile under it: two over both sheets, one beside
    them and with the sphere up."""
    _, ball = _sheets()
    for centre, layers in ((OVER, 2), ((-0.45, 0.25, 0.06), 1), ((0.06, 0.6, 0.06), 1)):
        assert abs(_layers(ball, centre) - layers) < 1e-6, (centre, ball.next_face)


def test_face_after_a_tear_and_a_reset():
    """`_tear_and_reset`, where the cut is written into the running solver (it has spare rows) and where it is not."""
    for room in (64, 0):
        _tear_and_reset(room)


def _tear_and_reset(room):
    """A cut that doubles vertices, after the face has looked for the layers with the rays' mesh: the face finds the
    layers of the torn cloth, copies included, and again those of the cloth made whole."""
    driver, ball = _sheets(room)
    assert abs(_layers(ball, OVER) - 2) < 1e-6
    tearing = Tearing(driver.model.rest, driver.model.faces, 6.0, device=DEVICE)
    ends = np.sort(tearing.sides[:, 0, :2], axis=1)
    column = [25 + 5 * j + 2 for j in range(5)]  # the upper sheet in two, along its middle column of edges
    line = [int(np.nonzero((ends[:, 0] == a) & (ends[:, 1] == b))[0][0]) for a, b in zip(column, column[1:])]
    origin, positions = tearing.cut(line, driver.model.rest)
    driver.remesh(tearing.faces, origin, positions=positions)
    assert len(driver.model.rest) == 55
    driver.ray_mesh()
    assert np.array_equal(driver._rays.indices.numpy(), tearing.faces.ravel()), "the rays' mesh is not the cut cloth's"
    # the parts of a patch across the cut are not joined
    patch = np.isin(tearing.root, [25 + 5 * j + i for j in range(1, 4) for i in range(5)])
    left = driver.model.joined(25 + 5 * 2 + 1, patch)
    middle = driver.model.rest[left, 0].max()
    assert left.sum() == 9 and abs(middle - 0.075) < 1e-6, (left.sum(), middle)
    assert abs(_layers(ball, OVER) - 2) < 1e-6
    # only the copies lie over the lower sheet: the rays go down from them, through the faces of the cut cloth
    x = driver.model.rest.copy()
    x[25:50, 1] += 0.2
    driver.positions[:55].assign(x)
    assert abs(_layers(ball, OVER) - 2) < 1e-6, "the copies are not looked at"
    tearing.reset()
    driver.remesh(tearing.faces, np.arange(50), positions=tearing.rest)
    driver.reset()
    driver.ray_mesh()
    assert np.array_equal(driver._rays.indices.numpy(), tearing.faces.ravel()), "the rays' mesh is not the whole one"
    assert abs(_layers(ball, OVER) - 2) < 1e-6
    x = driver.model.rest.copy()
    x[25:, 1] += 0.2
    driver.positions[:50].assign(x)
    assert abs(_layers(ball, OVER) - 1) < 1e-6, "the mesh is not the whole cloth's as it lies"


# With a mass


def _thrown(frames=4, move=0.05, **config):
    """A sphere that 4 fingers move along x by ``move`` a frame."""
    ball = Ball(mass=MASS, **config)
    for _ in range(frames):
        ball.frame(held=4, dc=(move, 0.0, 0.0))
    return ball


def test_thrown_sphere_flies_on():
    """Let go while it moves, the sphere goes on at the mean speed of its last three held frames, slowed by the air
    alone where it touches no cloth, and stops once slower than its sleep speed, after about its speed over the air's
    rate; without a mass it stops with the hand."""
    ball = _thrown(6)
    start = ball.x
    for _ in range(300):
        ball.frame()
    gone = float(ball.x[0] - start[0])
    tail = 0.05 * FRAME / (1.0 - DECAY)  # what the air would still take from the sleep speed
    assert 0.0 <= 0.05 / (1.0 - DECAY) - gone < tail + 1e-3, (gone, 0.05 / (1.0 - DECAY), tail)
    assert float(wp.length(ball.velocity)) == 0.0
    assert abs(float(ball.x[1]) - 1.5) < 1e-6, "the throw is level: the sphere has no weight"
    ball = Ball()
    for _ in range(6):
        ball.frame(held=4, dc=(0.05, 0.0, 0.0))
    start = ball.x
    for _ in range(10):
        ball.frame()
    assert np.abs(ball.x - start).max() == 0.0, ball.x - start
    return f"5 cm a frame let go: {gone:.3f} m on"


def test_the_hand_catches_it():
    """Fingers that land on the screen take a flying sphere over: it stops the frame they are counted, follows them, and
    stays where they let it go if they stood still."""
    ball = _thrown()
    for _ in range(10):
        ball.frame()
    assert float(ball.velocity[0]) > 1.0
    ball.frame(held=4)  # the hand lands: no move asked
    caught = ball.x
    assert float(wp.length(ball.velocity)) == 0.0
    for held in [4] * 3 + [0] * 30:
        ball.frame(held=held)
    assert np.abs(ball.x - caught).max() == 0.0, ball.x - caught
    # Caught by 5 fingers that turn it: it stops moving and turns with them.
    for _ in range(4):
        ball.frame(held=4, dc=(0.05, 0.0, 0.0))
    ball.frame()
    for _ in range(4):
        ball.frame(held=5, turn=(0.0, 0.1, 0.0))
    here = ball.x
    ball.frame()
    assert np.abs(ball.x - here).max() < 1e-12 and abs(float(ball.spin[1]) - 3.0 * DECAY) < 1e-4, ball.spin


def test_fingers_that_lift_one_by_one():
    """A spin let go as a hand does, one finger first: the frames that count 4 fingers (1 or 2 of them) move the sphere
    by their swipe (as without a mass), but neither those moves nor those frames' stop of the turn are kept; the sphere
    turns on and does not fly off sideways."""
    for frames_at_four in (1, 2):
        ball = Ball(mass=MASS)
        for _ in range(5):
            ball.frame(held=5, turn=(0.0, 0.2, 0.0))
        for _ in range(frames_at_four):
            ball.frame(held=4, dc=(0.05, 0.0, 0.0))  # the thumb is off, the others still swipe
        assert abs(float(ball.x[0]) - 0.05 * frames_at_four) < 1e-6, frames_at_four  # float32
        after, q = ball.x, ball.quat
        ball.frame()  # all off
        assert np.abs(ball.x - after).max() < 1e-12, ("a sideways throw", frames_at_four)
        turned = _angle(ball.quat * wp.quat_inverse(q))
        assert abs(turned - 0.2) < 1e-4, (turned, frames_at_four)


def test_what_waits_ends_with_the_hand():
    """A move faster than the limit while held is made at the limit and the rest waits; let go, the sphere flies on at
    the limit speed it had and what waited is dropped."""
    ball = _thrown(3, 0.3)
    assert float(ball.dc[0]) > 0.5, "what waits"
    start = ball.x
    ball.frame()
    assert abs(float(ball.x[0] - start[0]) - LIMIT) < 1e-6
    assert float(wp.length(ball.dc)) < LIMIT, "what waited was dropped"
    start = ball.x
    ball.frame()
    assert abs(float(ball.x[0] - start[0]) - LIMIT * DECAY) < 1e-6


def test_a_hand_that_stops_throws_nothing():
    """A hand that swipes faster than the limit and then stands still with its fingers on (the 4, or a fifth that lands
    and turns it by nothing) gives the sphere no motion, although the moves that waited still carry it: let go 3 frames
    or more after it stopped, the sphere ends where the hand sent it, as without a mass. Let go while still swiping, it
    flies on at the limit."""
    for fingers in (4, 5):
        for still in (0, 3, 6):  # the moves that waited run 9 to 10 frames more
            ball = _thrown(4, 0.3)
            for _ in range(still):
                ball.frame(held=fingers, **(dict(dc=(0.0, 0.0, 0.0)) if fingers == 4 else dict(turn=(0.0, 0.0, 0.0))))
            assert float(ball.dc[0]) > 0.0, "the moves that waited still carry it"
            speed = float(wp.length(ball.velocity))
            for _ in range(60):
                ball.frame()
            if still == 0:
                assert abs(speed - LIMIT / FRAME) < 1e-3, (fingers, still, speed)
            else:
                assert speed == 0.0 and float(wp.length(ball.velocity)) == 0.0, (fingers, still, speed)
                assert np.abs(ball.x - [1.2, 1.5, 0.0]).max() < 1e-5, (fingers, still, ball.x)


def test_the_floor():
    """Thrown down at a slant, the sphere stops going down at its floor and glides on along the ground at the speed it
    had along it."""
    ball = Ball(centre=(0.0, 0.7, 0.0), mass=MASS)
    for held in [4] * 4 + [0] * 40:
        ball.frame(held=held, **(dict(dc=(0.04, -0.04, 0.0)) if held else {}))
    assert abs(float(ball.center[1]) - FLOOR) < 1e-6, ball.center
    assert abs(float(ball.velocity[1])) < 1e-5, ball.velocity
    assert float(ball.velocity[0]) > 0.2, ball.velocity


def test_time_steps_of_a_flight():
    """A time step by hand moves a flying sphere a fifth of a frame's flight, and the air takes a fifth of a frame's
    share."""
    ball = _thrown()
    ball.frame()
    v, here = float(ball.velocity[0]), ball.x
    ball.frame(steps=1, by_hand=True)
    assert abs(float(ball.x[0] - here[0]) - v * FRAME / 5.0) < 1e-6, (ball.x - here, v)
    assert abs(float(ball.velocity[0]) - v * math.exp(-0.9 * FRAME / 5.0)) < 1e-4, ball.velocity


def test_moved_while_paused():
    """A hand that moves the sphere while paused (``placed``) places it: once running again, the sphere goes all the way
    there, as without a mass (the limits spread it over frames), and has no motion after; a sphere caught while paused
    stops."""
    for mass in (MASS, 0.0):
        ball = Ball(mass=mass)
        for _ in range(3):
            ball.frame(held=4, dc=(0.05, 0.0, 0.0))
        for _ in range(6):
            ball.held, ball.placed = 4, True
            ball.ask((0.0, 0.0, 0.1))
        for _ in range(20):
            ball.frame()
        assert abs(float(ball.center[2]) - 0.6) < 1e-5, (mass, ball.center)
        assert float(wp.length(ball.velocity)) == 0.0 and (not ball.placed or not mass), (mass, ball.velocity)
    # Taken by time steps by hand, with no finger on it any more: its turn waits with its move, and is made whole.
    ball = Ball(mass=MASS).ask((0.08, 0.0, 0.0), turn=(0.0, 1.0, 0.0))
    ball.held, ball.placed = 4, True
    for _ in range(5):
        ball.frame(steps=1, by_hand=True)
    assert abs(float(ball.center[0]) - 0.08) < 1e-5 and abs(_angle(ball.quat) - 1.0) < 1e-4, (ball.center, ball.quat)
    ball = _thrown()
    ball.frame()
    assert float(ball.velocity[0]) > 1.0
    ball.held, ball.placed = 4, True
    here = ball.x
    for _ in range(10):
        ball.frame()
    assert np.abs(ball.x - here).max() == 0.0 and float(wp.length(ball.velocity)) == 0.0


def test_a_still_sphere_is_left_alone():
    """Let go and still, the sphere is not moved again, not even by the rounding of its floor, with a mass as
    without."""
    for mass in (MASS, 0.0):
        ball = Ball(centre=(0.0, FLOOR - 1e-6, 0.0), mass=mass)
        here = ball.x
        for _ in range(10):
            ball.frame()
        assert np.abs(ball.x - here).max() == 0.0, (mass, ball.x - here)


def test_a_throw_has_the_hands_speed():
    """The sphere's speed is the hand's over the last three frames, however many time steps they had."""
    step = FRAME / STEPS
    for counts, moves in (((5, 5, 5), (0.05, 0.05, 0.05)), ((2, 3, 2), (0.02, 0.03, 0.02)),
                          ((2, 3, 2), (0.02, 0.02, 0.03))):
        ball = Ball(mass=MASS)
        ball.frame(held=4)  # the hand lands
        for n, move in zip(counts, moves):
            ball.frame(steps=n, held=4, dc=(move, 0.0, 0.0))
        assert abs(ball.velocity[0] - sum(moves) / (sum(counts) * step)) < 1e-4, (counts, ball.velocity)
    # Kept while the hand lets go: a finger lifts in a frame of another number of time steps than those kept had.
    for counts, last in (((2,), 3), ((2, 2), 3), ((3, 2, 3), 2), ((1, 1, 1), 5), ((5,), 5)):
        ball = Ball(mass=MASS)
        for n, fingers in [(5, 5)] + [(n, 5) for n in counts] + [(last, 4)]:
            ball.frame(steps=n, held=fingers, dc=(1.5 * n * step, 0.0, 0.0), turn=(0.0, 2.0 * n * step, 0.0))
        assert abs(ball.velocity[0] - 1.5) < 1e-4, (counts, last, ball.velocity)
        assert abs(ball.spin[1] - 2.0) < 1e-3, (counts, last, ball.spin)


def test_the_cloth_only_slows_it():
    """The cloth's push on the free sphere (here given by hand) takes each part of the sphere's motion along the axes of
    the scene toward zero, never past it, and neither adds a part, nor speeds it up, nor moves it from rest; the same
    for the spin, by the moment of inertia, 2/5 m r^2."""
    def near(a, b):
        return np.allclose(np.array(a, dtype=np.float64), np.array(b, dtype=np.float64), atol=1e-9)

    motion = wp.vec3(2.0, 0.0, 0.0)
    assert near(slowed(motion, wp.vec3(0.5, 3.0, 0.0)), motion)
    assert near(slowed(motion, wp.vec3(-0.5, 3.0, 0.0)), (1.5, 0.0, 0.0))
    assert near(slowed(motion, wp.vec3(-5.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
    assert near(slowed(wp.vec3(), wp.vec3(-5.0, 1.0, 0.0)), (0.0, 0.0, 0.0))
    # thrown down at a slant onto cloth on the ground: the fall stops, the slide goes on, slowed by its friction
    assert near(slowed(wp.vec3(1.5, -1.5, 0.0), wp.vec3(-0.5, 3.8, 0.0)), (1.0, 0.0, 0.0))
    # the weight of a drape on a sphere thrown sideways does not carry it down
    assert near(slowed(motion, wp.vec3(-0.2, -3.0, 0.4)), (1.8, 0.0, 0.0))
    ball = _thrown()
    mass, inertia = ball.inertia(0.5)
    assert mass == MASS and abs(inertia - 0.4 * MASS * 0.25) < 1e-12
    assert abs(ball.inertia(1.0)[0] - 8.0 * MASS) < 1e-12, "the mass follows the cube of the radius"
    for asked in [dict(turn=(0.0, 0.1, 0.0))] * 4 + [dict(dc=(0.05, 0.0, 0.0), turn=(0.0, 0.1, 0.0))] * 4:
        ball.frame(held=5, **asked)
    # Free: the sphere gave the cloth 1 N s along its motion, 5 N s up, and 0.05 N m s about its spin's axis.
    ball.gives = wp.vec3(1.0, 5.0, 0.0), wp.vec3(0.0, 0.05, 0.02)
    ball.frame()
    assert near(ball.velocity, ((1.5 - 1.0 / MASS) * DECAY, 0.0, 0.0)), ball.velocity
    assert near(ball.spin, (0.0, (3.0 - 0.05 / inertia) * DECAY, 0.0)), ball.spin
    ball = Ball(mass=MASS)  # at rest, a push of the cloth does not move it
    ball.gives = wp.vec3(-3.0, -40.0, 0.0), wp.vec3(0.0, 2.0, 0.0)
    for _ in range(2):
        ball.frame()
        assert float(wp.length(ball.velocity)) == 0.0 and float(wp.length(ball.spin)) == 0.0
    assert np.abs(ball.x - [0.0, 1.5, 0.0]).max() == 0.0


def test_the_cloth_weighed():
    """The cloth's momentum budget on a cloth of 20 cells a side: falling through free air onto nothing, it gives the
    sphere nothing (no vertex touches it); draped on the still sphere and resting there 8 s after the start, what the
    sphere gives it is a part of the cloth's weight, up, and a few hundredths of it sideways (in the mean of the last 30
    frames 0.1 to 1.3 N of the 70.6 N, at most 0.3 to 3.1 N in a frame: 4 runs, the solver's results differ from run to
    run); the sphere is not moved by it."""
    points, faces = grid_mesh(21, 21, 0.3, origin=(-3.0, 2.2, -3.0))
    driver = ClothDriver(points, faces, steps=STEPS, iterations=10, frame_dt=FRAME, gravity=9.80665, query_radius=0.02,
                         contact_radius=0.002, cloth_friction=0.4, search_few=True, damping_rate=0.9,
                         smoothing_rate=-300.0 * math.log(1.0 - 0.045), sleep_speed=0.05,
                         sleep_rate=-300.0 * math.log(0.78), device=DEVICE,
                         material=Material(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003))
    ball = SphereBody(wp.vec3(0.0, 1.5, 0.0), 0.5, SphereConfig(mass=MASS))
    ball.attach(driver)
    host = wp.array(points, dtype=wp.vec3, device="cpu", pinned=True)
    inverse_mass = wp.ones(len(points), dtype=float, device="cpu", pinned=True)
    held = []
    for _ in range(240):
        ball.start_frame(STEPS)
        ball._weigh(0)  # the budget of every frame: the sphere takes it only while it flies
        driver.frame(host, inverse_mass)
        ball._weigh(1)
        given = ball._given()
        held.append(None if given is None else np.array(given[0], dtype=np.float64) / FRAME)
        ball.commit()
    assert held[0] is None, "touched before the fall"
    rest = np.array([h for h in held[-30:] if h is not None])
    assert len(rest) == 30, "the drape does not touch the sphere"
    weight = float(driver.model.mass.sum()) * 9.80665
    side = rest[:, [0, 2]]
    assert np.abs(side.mean(axis=0)).max() < 0.05 * weight and np.abs(side).max() < 0.1 * weight, (
        side.mean(axis=0), np.abs(side).max(), weight)
    assert 0.05 * weight < rest[:, 1].min() and rest[:, 1].max() < weight, (rest[:, 1].min(), weight)
    assert np.abs(np.array(ball.center) - [0.0, 1.5, 0.0]).max() == 0.0
    return (f"the sphere holds {rest[:, 1].mean():.2f} N of the cloth's {weight:.2f} N, sideways "
            f"{np.abs(side.mean(axis=0)).max():.2f} N in the mean of the last 30 frames, {np.abs(side).max():.2f} N at "
            f"most")


if __name__ == "__main__":
    main(globals())
