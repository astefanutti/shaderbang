"""Tests of the pointers of the cloth demo (examples/cloth_nedo.py) on locked anchors: a press that does not move
leaves a locked anchor where it is, a drag of it starts from where it is, and a press picks only what is in
front of the camera; and a grab of cloth lying on the ground lifts it.

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_grab.py

The cloth is simulated (`Cloth.init_headless`, 200 cells), and the demo's own Mouse, Touchscreen and Keyboard
handlers run in the demo's frame order, with the pointer's ray of tools/cloth_headless.py. Runs of the
simulation do not repeat exactly, so the tests check what does not depend on the order the solver runs in:
which vertices are held and where they are while held, and the targets the pointers give the solver; how far
a dragged particle trails its pointer is compared with a grab's in the same run. Every test but the last starts
from one scene, made once (see _scene): the cloth settled on the sphere, then a patch of it pulled up beside the
sphere and locked there (Ctrl + release), with the cloth hanging from it and the patch out of the shape it had
when it was grabbed. The last one lets the cloth fall flat on the ground, the sphere out of its way.
"""

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

import warp as wp  # noqa: E402
from libevdev import EV_KEY  # noqa: E402
from shaderbang.keycodes import keycodes  # noqa: E402

import cloth_nedo as C  # noqa: E402
from cloth_headless import HEIGHT, TAN, WIDTH, ray_from_screen  # noqa: E402  (tools/, the folder of this file)

SCENE = {}
NOTES = {}
FRAME = [0]
DRAG = [(2.0 * k, -1.5 * k) for k in range(1, 31)]  # a pointer's move: 60 px right and 45 px up in 30 frames


def _frames(count=1):
    """Frames as the demo runs them: the input handlers, the cloth (a frame of the solver), the sphere's
    commit, then the handlers' post_render in reverse. Returns the cloth's positions after the last one. With
    NEDO_PACE the frames start 1/60 s apart by the clock that the cloth's pace reads, as on a 60 Hz display."""
    for _ in range(count):
        frame, now = FRAME[0], FRAME[0] / 30.0
        if C.cloth.pace is not None:
            C.cloth.pace.clock = lambda: FRAME[0] / 60.0
        try:
            for device in (C.keyboard, C.mouse, C.touchscreen):
                device.pre_render(frame=frame, time=now)
            C.cloth.pre_render(frame=frame, time=now)
            wp.synchronize()
            C.cloth.post_render(frame=frame, time=now)
            C.sphere.post_render(frame=frame, time=now)
            for device in (C.touchscreen, C.mouse, C.keyboard):
                device.post_render(frame=frame, time=now)
        finally:
            # A handler's pre_render takes its lock and its post_render gives it back: after an error in
            # between, the next frame would wait for it forever.
            for device in (C.keyboard, C.mouse, C.touchscreen):
                if device.lock.locked():
                    device.lock.release()
        FRAME[0] += 1
    return C.cloth.hostPos.numpy().copy()


def _key(code, down, pressed=False):
    """A key held down or let go (and pressed in this frame), as AsciiKeyboard writes it."""
    k = keycodes[code]
    C.keyboard.buffer[k] = 255 if down else 0
    if pressed:
        C.keyboard.buffer[256 + k] = 255


def _press(x, y):
    """The left button pressed at (x, y), as ButtonMouse writes it."""
    _move(x, y)
    C.mouse.button = EV_KEY.BTN_LEFT
    C.mouse.click = C.mouse.drag = True
    C.mouse.startX, C.mouse.startY = x, y


def _move(x, y):
    mouse = C.mouse
    mouse.deltaX += x - mouse.mouseX
    mouse.deltaY += y - mouse.mouseY
    mouse.mouseX, mouse.mouseY = x, y


def _release(ctrl=False):
    """The button let go, with Ctrl held or not, and the frame that sees it; returns the positions after it."""
    C.mouse.button, C.mouse.drag, C.mouse.startX, C.mouse.startY = None, False, None, None
    _key(EV_KEY.KEY_LEFTCTRL, ctrl)
    positions = _frames()
    _key(EV_KEY.KEY_LEFTCTRL, False)
    return positions


def _touch(slot, x, y):
    """A finger put down on the touchscreen in `slot`, as MultiTouchDevice writes it."""
    s = C.touchscreen.slots[slot]
    s.drag = s.touch = True
    s.touchX = s.startX = s._prevX = x
    s.touchY = s.startY = s._prevY = y


def _slide(slot, x, y):
    s = C.touchscreen.slots[slot]
    s.touchX, s.touchY = x, y


def _lift(slot):
    s = C.touchscreen.slots[slot]
    s.drag = False
    s.startX = s.startY = s.touchX = s.touchY = s.prevX = s.prevY = s._prevX = s._prevY = None
    s.deltaX = s.deltaY = 0


def _basis():
    """The camera's eye and its forward, side and up axes, as tools/cloth_headless.py works out the rays."""
    camera = C.camera
    eye = np.array([camera.pos[0], camera.pos[1], camera.pos[2]], dtype=np.float64)
    forward = np.array([camera.forward[0], camera.forward[1], camera.forward[2]], dtype=np.float64)
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, [camera.up[0], camera.up[1], camera.up[2]])
    side /= np.linalg.norm(side)
    return eye, forward, side, np.cross(side, forward)


def _screen(point):
    """The screen point whose ray goes through the world point `point`."""
    eye, forward, side, up = _basis()
    v = np.asarray(point, dtype=np.float64) - eye
    z = v @ forward
    x = (v @ side) / (z * TAN * WIDTH / HEIGHT)
    y = (v @ up) / (z * TAN)
    return float((x + 1.0) * WIDTH / 2.0), float(HEIGHT - 1.0 - (y + 1.0) * HEIGHT / 2.0)


def _ray(screen):
    origin, direction = ray_from_screen(*screen)
    return np.array(origin, dtype=np.float64), np.array(direction, dtype=np.float64)


def _pointer_move(start, end, point):
    """What a pointer moved from the screen point `start` to `end`, in the world, at the depth of the world
    point `point` along the ray of `start`."""
    o0, d0 = _ray(start)
    o1, d1 = _ray(end)
    depth = (np.asarray(point, dtype=np.float64) - o0) @ d0
    return (o1 + d1 * depth) - (o0 + d0 * depth)


def _pull(particle):
    """The pull the cloth gives the solver in this frame for the grab `particle` (its pointer's target, the
    ids and the offsets of its patch), or None."""
    for pointer, ids, offsets in C.cloth.activeGrabs:
        if ids[0] == particle.id:
            return np.asarray(pointer, dtype=np.float64), ids, offsets
    return None


def _patch(particle):
    return np.array([particle.id] + [mid for mid, _ in particle.group], dtype=np.int64)


def _mm(a, b):
    """Largest distance between the rows of `a` and `b`, in millimetres."""
    return 1e3 * float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64),
                                      axis=-1).max())


def _scene():
    """The demo's objects as its main block makes them (no GL), and the scene every test starts from: made
    once, its positions and its lock saved. The cloth around the lock does not fall the same way every time,
    and some ways put fabric in front of the lock's pick ball, where a press grabs that fabric instead (as it
    should): the scene is made again until every press of the tests picks the lock with a centimetre to
    spare."""
    if SCENE:
        return SCENE
    C.ray_from_screen = ray_from_screen
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.cloth = C.Cloth(y_offset=2.2, num_x=200, num_y=200, spacing=6.0 / 200)
    C.cloth.init_headless()
    C.keyboard, C.mouse, C.touchscreen = C.Keyboard(), C.Mouse(), C.Touchscreen()
    C.mouse.resolution = C.touchscreen.resolution = (WIDTH, HEIGHT)
    if C.cloth.pace is not None:
        _frames(C.cloth.pace.FRAMES + 1)  # they run one time step each, until the display's refresh is known
    clearances = []
    for attempt in range(1, 21):  # about one scene in two passes
        _build()
        lock = _restore()
        clear = [_clearance(lock, _ball_points(SCENE["positions"][lock.id]))]
        for _ in range(21):  # the clicks of test_clicks_do_not_drift press the centre for 42 frames
            _frames(2)
            clear.append(_clearance(lock, _ball_points(SCENE["positions"][lock.id])[:1]))
        clearances.append(min(clear))
        if clearances[-1] >= 0.01:
            break
        SCENE.clear()
    else:
        raise AssertionError(f"no scene of 20 lets every press pick its lock: clearances {clearances} m")
    NOTES["scene"] += (f"; made {attempt} times, the presses pick the lock with {100.0 * clearances[-1]:.1f} cm "
                       f"to spare")
    return SCENE


def _build():
    """The cloth from rest, fallen on the sphere for 50 frames; the skirt right of the sphere pulled up and
    out, then locked (Ctrl + release), and 25 frames more. Saves the scene."""
    cloth = C.cloth
    cloth.reset()
    cloth.anchors[:] = []
    cloth.hostInvMass.numpy()[:] = 1.0
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.mouse.particle, C.mouse.button, C.mouse.click, C.mouse.drag = None, None, False, False
    C.mouse.deltaX = C.mouse.deltaY = C.mouse.deltaW = 0
    C.mouse.mouseX, C.mouse.mouseY = WIDTH // 2, HEIGHT // 2
    C.touchscreen.slots = [C.ParticleSlot() for _ in range(10)]
    _frames(50)
    _press(1100, 640)
    _frames()
    grab = C.mouse.particle
    first = [np.array(offset) for _, offset in grab.group]
    for dx, dy in [(7 * k, -6 * k) for k in range(1, 26)]:
        _move(1100 + dx, 640 + dy)
        _frames()
    _frames(15)
    _release(ctrl=True)
    positions = _frames(25)
    assert grab.flags == C.AnchorFlag.LOCKED, grab.flags
    ids = _patch(grab)
    now = positions[ids[1:]] - positions[grab.id]
    SCENE.update(positions=positions, id=grab.id, group=list(grab.group), depth=grab.depth)
    NOTES["scene"] = (f"lock {grab.id} at {np.round(positions[grab.id], 3).tolist()}, patch of {len(ids)}, "
                      f"its members up to {_mm(now, first):.1f} mm off their offsets at the grab")


def _clearance(lock, points):
    """The least, over the screen points, of how far in front of the fabric that a press there would grab
    otherwise (or of nothing) its ray enters the pick ball of the locked anchor `lock` (8 cm, drag_anchor)
    [m]: a press picks the lock where this is not negative. The fabric is the one drag_anchor picks with the
    lock out of its search, as one that a pointer holds already."""
    host = C.cloth.hostPos.numpy()
    least = math.inf
    lock.flags |= C.AnchorFlag.ACTIVE
    for point in points:
        origin, direction = ray_from_screen(*point)
        entry = C.ray_to_sphere(origin, direction, wp.vec3f(host[lock.id]), 0.08)
        ball = C.ray_to_sphere(origin, direction, C.sphere.center, C.sphere.radius)
        fabric = C.cloth.drag_anchor(*point)
        if fabric is not None:
            C.cloth.anchors.remove(fabric)
        if not entry or (ball and ball[0] < entry[0]):
            least = -math.inf  # the ray misses the pick ball, or the sphere is in front of it
        elif fabric is not None:
            least = min(least, fabric.depth - entry[0])
    lock.flags &= ~C.AnchorFlag.ACTIVE
    return least


def _restore(locked=True):
    """The saved scene back in the cloth, at rest, with the demo's camera and sphere, nobody pressing anything;
    returns its lock (a new Particle, locked; with locked=False there is none and its patch is free)."""
    scene = _scene()
    cloth = C.cloth
    cloth.hostPos.numpy()[:] = scene["positions"]
    cloth.hostInvMass.numpy()[:] = 1.0
    cloth.driver.reset(scene["positions"])
    wp.synchronize()
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.state = C.State.RUN
    for k in range(len(C.keyboard.buffer)):
        C.keyboard.buffer[k] = 0
    C.mouse.particle, C.mouse.button, C.mouse.click, C.mouse.drag = None, None, False, False
    C.mouse.deltaX = C.mouse.deltaY = C.mouse.deltaW = 0
    C.touchscreen.slots = [C.ParticleSlot() for _ in range(10)]
    cloth.anchors[:] = []
    if not locked:
        return None
    lock = C.Particle(id=scene["id"], screen=wp.vec2(*_screen(scene["positions"][scene["id"]])),
                      depth=scene["depth"])
    lock.flags = C.AnchorFlag.LOCKED
    lock.group = list(scene["group"])
    cloth.anchors.append(lock.drag())
    return lock


def _ball_points(point, radius=0.05):
    """The screen points of a locked anchor at `point`: the centre of its pick ball (8 cm) and eight points
    spread over it, `radius` from its centre across the view."""
    _, _, side, up = _basis()
    points = [_screen(point)]
    for k in range(8):
        turn = 2.0 * math.pi * k / 8
        points.append(_screen(point + radius * (math.cos(turn) * side + math.sin(turn) * up)))
    return points


def test_a_press_that_does_not_move_leaves_a_lock_where_it_is():
    """A click, a long press (0.6 s) and a press held for 30 frames on a locked anchor, at the centre of its
    pick ball and at eight points over it, leave every vertex of its patch where it was, bit for bit, while
    the rest of the cloth moves on; the anchor stays locked, and a click toggles its selection (a long press
    does not). The press gives the solver no target for the patch."""
    lock = _restore()
    ids = _patch(lock)
    start = C.cloth.hostPos.numpy()[ids].copy()
    after = _frames(30)
    assert np.array_equal(after[ids], start), "a locked patch that nobody presses moves"
    rest = _mm(after, SCENE["positions"])
    problems, moved, targets = [], [], []
    for n, point in enumerate(_ball_points(SCENE["positions"][lock.id])):
        for kind in ("click", "long press", "press of 30 frames"):
            lock = _restore()
            start = C.cloth.hostPos.numpy()[ids].copy()
            _press(*point)
            _frames()
            if C.mouse.particle is not lock:
                problems.append(f"point {n}: the press did not pick the lock")
                _release()
                continue
            pull = _pull(lock)
            if pull is not None:
                targets.append(_mm(pull[0], start[0]))
            if kind == "long press":
                time.sleep(0.6)
                _frames()
            elif kind == "press of 30 frames":
                _frames(29)
            released = _release()
            later = _frames(3)
            moved.append(max(_mm(released[ids], start), _mm(later[ids], start)))
            if not (np.array_equal(released[ids], start) and np.array_equal(later[ids], start)):
                problems.append(f"point {n}, {kind}: the patch moved by {moved[-1]:.1f} mm")
            # A click toggles the selection, a long press does not; 30 frames may take less than a click's
            # half second or more.
            want = {"click": C.AnchorFlag.LOCKED | C.AnchorFlag.SELECTED, "long press": C.AnchorFlag.LOCKED}.get(
                kind, C.AnchorFlag.LOCKED | (lock.flags & C.AnchorFlag.SELECTED))
            if lock.flags != want:
                problems.append(f"point {n}, {kind}: flags {lock.flags} after the release, not {want}")
    assert not problems, (f"{len(problems)} problems; the patch moved by up to {max(moved):.1f} mm, a press "
                          f"sent its particle to a target {max(targets, default=0.0):.1f} mm away: "
                          + "; ".join(problems[:6]))
    NOTES["test_a_press_that_does_not_move_leaves_a_lock_where_it_is"] = (
        f"9 points x 3 presses: patch moved by at most {max(moved):.1f} mm, {len(targets)} targets given; the rest "
        f"of the cloth moved by up to {rest:.0f} mm in 30 frames")


def test_clicks_do_not_drift():
    """Twenty clicks on a locked anchor leave its patch where it was, bit for bit, and its selection as it
    was."""
    lock = _restore()
    ids = _patch(lock)
    start = C.cloth.hostPos.numpy()[ids].copy()
    point = _screen(start[0])
    for _ in range(20):
        _press(*point)
        _frames()
        _release()
    end = _frames(2)
    assert np.array_equal(end[ids], start), f"twenty clicks moved the patch by up to {_mm(end[ids], start):.1f} mm"
    assert lock.flags == C.AnchorFlag.LOCKED, lock.flags


def _drag(locked):
    """Press with the mouse at the screen point of the scene's lock, move by DRAG, hold the pointer still for
    45 frames, release without Ctrl. On the lock; or, with locked=False, on its patch freed, as a new grab of
    the lock's particle and patch (the same vertices at the offsets they have now, the depth where the press's
    ray meets the particle): the two pulls then differ only in how they start. (A press picks the first free
    vertex of the face it hits, up to a cell away from the lock's particle, pulls it to the point it hit, and
    takes the patch around it.) Returns what the drag did, as a dict."""
    lock = _restore(locked)
    positions = C.cloth.hostPos.numpy().copy()
    press = _screen(positions[SCENE["id"]])
    _press(*press)
    if not locked:
        origin, direction = _ray(press)
        center = positions[SCENE["id"]]
        made = C.Particle(id=SCENE["id"], screen=wp.vec2(*press), depth=float((center - origin) @ direction))
        made.group = [(mid, wp.vec3f(*(positions[mid] - center))) for mid, _ in SCENE["group"]]
        C.cloth.anchors.append(made.drag())
        C.mouse.particle = made  # the mouse holds it from this press on
    pressed = _frames()
    grab = C.mouse.particle
    assert grab is not None and (grab is lock or not locked), "the press did not pick the lock"
    out = dict(grab=grab, held_at_press=np.array_equal(pressed[_patch(grab)], positions[_patch(grab)]),
               pull_at_press=_pull(grab))
    start = positions[grab.id]  # where the pointer took the particle at the press
    lag, first = [], None
    for k, (dx, dy) in enumerate(DRAG + [DRAG[-1]] * 45):
        before = C.cloth.hostPos.numpy().copy()
        _move(press[0] + dx, press[1] + dy)
        after = _frames()
        pull = _pull(grab)
        if locked and k == 0 and pull is not None:
            # The first pull of the drag: from where the particle is, by what the pointer moved, and the
            # patch's members at the offsets they have now.
            want = before[grab.id] + _pointer_move(press, (press[0] + dx, press[1] + dy), before[grab.id])
            first = (_mm(pull[0], want), _mm(pull[2][1:], before[pull[1][1:]] - before[grab.id]))
        moved = _pointer_move(press, (press[0] + dx, press[1] + dy), start)
        lag.append(_mm(after[grab.id], start + moved))  # how far the particle is from where the pointer took it
    out.update(first=first, lag=lag, end=lag[-1])
    _release()
    out["flags"] = grab.flags
    released = _frames()
    later = _frames(20)
    out["kept"] = np.array_equal(later[_patch(grab)], released[_patch(grab)])
    return out


def test_a_drag_of_a_lock_starts_where_it_is():
    """A drag of a locked anchor (60 x 45 px) holds its patch until the pointer moves, then sends its particle
    to where it is plus what the pointer moved (at its depth along the ray) and the members of its patch to
    the offsets they have now; the particle then moves by what the pointer moved: at no frame is it farther
    from where the pointer took it than half as much again as a new grab of the same particle and patch, for
    the same move, is at its worst, and 5 mm (the cloth hangs from the patch, and the springs of a pull give
    by its weight; runs do not repeat exactly); released (no Ctrl), it is locked where it is."""
    grab = _drag(locked=False)
    lock = _drag(locked=True)
    tolerance = 1.5 * max(grab["lag"]) + 5.0  # [mm]: half as much again as the new grab's worst, and 5 mm
    numbers = (f"lock: at the press {'held' if lock['held_at_press'] else 'not held'}, its first target "
               f"{lock['first'][0]:.3f} mm off where it should be and its patch's offsets {lock['first'][1]:.3f} "
               f"mm off their shape" if lock["first"] else "lock: no pull in the first frame of the drag")
    for name, run in (("lock", lock), ("a new grab", grab)):
        numbers += (f"; {name} off its pointer by at most {max(run['lag']):.1f} mm (in the first 5 frames "
                    f"{max(run['lag'][:5]):.1f}), at the end {run['end']:.1f} mm")
    if lock["pull_at_press"] is not None:
        target = _mm(lock["pull_at_press"][0], SCENE["positions"][SCENE["id"]])
        numbers += f"; the press sent the lock's particle to a target {target:.1f} mm away"
    assert lock["held_at_press"] and lock["pull_at_press"] is None, "the press let the patch go: " + numbers
    assert lock["first"] is not None and lock["first"][0] < 0.01 and lock["first"][1] < 0.01, numbers
    assert max(lock["lag"]) < tolerance, f"more than {tolerance:.1f} mm: " + numbers
    assert lock["flags"] == C.AnchorFlag.LOCKED and lock["kept"], f"released: {lock['flags']}, held {lock['kept']}"
    NOTES["test_a_drag_of_a_lock_starts_where_it_is"] = numbers + f" (tolerance {tolerance:.1f} mm)"


def test_a_drag_from_off_the_particle_keeps_its_offset():
    """A drag of a locked anchor pressed 5 cm off its particle across the view (on its pick ball) sends the
    particle, at every frame, to where it was plus what the pointer moved, at its depth along the ray, not to a
    point of the pointer's own ray; brought back to where it pressed, the pointer still drags it. The targets
    depend only on the positions at the press (the patch is held until the drag starts): exact to 0.01 mm."""
    lock = _restore()
    ids = _patch(lock)
    here = C.cloth.hostPos.numpy()[lock.id].astype(np.float64)
    press = _ball_points(here)[1]
    _press(*press)
    _frames()
    assert C.mouse.particle is lock, "the press did not pick the lock"
    off = []
    for dx, dy in DRAG + DRAG[::-1] + [(0.0, 0.0)] * 5:  # out, back, and 5 frames at the press point
        point = (press[0] + dx, press[1] + dy)
        _move(*point)
        _frames()
        pull = _pull(lock)
        off.append(math.inf if pull is None else _mm(pull[0], here + _pointer_move(press, point, here)))
    held = bool((C.cloth.hostInvMass.numpy()[ids] == 0.0).any())
    _release()
    assert max(off) < 0.01 and not held, (
        f"targets off by up to {max(off):.3f} mm (inf: no pull), the first by {off[0]:.3f} mm; back at the press "
        f"point the patch is {'held' if held else 'pulled'}")
    assert lock.flags & C.AnchorFlag.LOCKED and not lock.flags & C.AnchorFlag.ACTIVE, lock.flags


def test_touches_on_a_lock():
    """A finger resting on a locked anchor, its contact jittering by less than a pixel, while a second finger
    drags fabric beside it, leaves the patch where it is, and the lift with Ctrl keeps it locked; a finger
    that moves by a pixel and a half drags it, from where it is."""
    lock = _restore()
    ids = _patch(lock)
    start = C.cloth.hostPos.numpy()[ids].copy()
    x, y = _screen(start[0])
    _touch(0, x, y)
    _touch(1, 700.0, 760.0)
    _frames()
    first, second = C.touchscreen.slots[0].particle, C.touchscreen.slots[1].particle
    assert first is lock and second is not None and second is not lock, (first, second)
    pulled = 0
    for k in range(30):
        _slide(0, x + 0.45 * (-1) ** k, y - 0.3 * (-1) ** k)
        _slide(1, 700.0 - 4.0 * k, 760.0 - 3.0 * k)
        _frames()
        pulled += _pull(second) is not None
    _key(EV_KEY.KEY_LEFTCTRL, True)
    _lift(0)
    _lift(1)
    released = _frames()
    _key(EV_KEY.KEY_LEFTCTRL, False)
    later = _frames(3)
    assert pulled == 30, f"the second finger pulled in {pulled} frames of 30"
    assert np.array_equal(released[ids], start) and np.array_equal(later[ids], start), (
        f"the patch moved by {_mm(later[ids], start):.1f} mm")
    assert lock.flags & C.AnchorFlag.LOCKED and not lock.flags & C.AnchorFlag.ACTIVE, lock.flags
    lock = _restore()
    before = C.cloth.hostPos.numpy().copy()
    _touch(0, x, y)
    _frames()
    assert _pull(lock) is None
    before = C.cloth.hostPos.numpy().copy()
    _slide(0, x + 1.5, y)
    _frames()
    pull = _pull(lock)
    assert pull is not None, "a finger that moved by 1.5 px does not drag the lock"
    want = before[lock.id] + _pointer_move((x, y), (x + 1.5, y), before[lock.id])
    assert _mm(pull[0], want) < 0.01, f"its first target is {_mm(pull[0], want):.2f} mm off"
    _lift(0)
    _frames()
    assert lock.flags == C.AnchorFlag.LOCKED, lock.flags


def test_keys_and_reset_while_a_lock_is_pressed():
    """Ctrl+A and Delete while a locked anchor is pressed and not moved select it, then unlock it: the pointer
    pulls it from where it is, and drops it at the release. R while one is pressed puts the cloth back at rest
    with no anchor, and the release with Ctrl that follows makes none."""
    lock = _restore()
    ids = _patch(lock)
    point = _screen(C.cloth.hostPos.numpy()[lock.id])
    _press(*point)
    _frames()
    _key(EV_KEY.KEY_LEFTCTRL, True)
    _key(EV_KEY.KEY_A, True, pressed=True)
    _frames()
    _key(EV_KEY.KEY_A, False)
    _key(EV_KEY.KEY_LEFTCTRL, False)
    assert lock.flags == C.AnchorFlag.ACTIVE | C.AnchorFlag.SELECTED | C.AnchorFlag.LOCKED, lock.flags
    before = C.cloth.hostPos.numpy().copy()
    _key(EV_KEY.KEY_DELETE, True, pressed=True)
    _frames()
    _key(EV_KEY.KEY_DELETE, False)
    assert lock.flags == C.AnchorFlag.ACTIVE, lock.flags
    pull = _pull(lock)
    assert pull is not None and _mm(pull[0], before[lock.id]) < 0.01, (
        "the pull of the unlocked anchor does not start where it is"
        + (f": {_mm(pull[0], before[lock.id]):.1f} mm away" if pull is not None else ""))
    _release()
    assert not lock.flags & (C.AnchorFlag.ACTIVE | C.AnchorFlag.LOCKED) and not C.cloth.anchors, (
        lock.flags, C.cloth.anchors)
    assert (C.cloth.hostInvMass.numpy()[ids] == 1.0).all()
    lock = _restore()
    _press(*point)
    _frames()
    _key(EV_KEY.KEY_R, True, pressed=True)
    after = _frames()
    _key(EV_KEY.KEY_R, False)
    assert not C.cloth.anchors and (C.cloth.hostInvMass.numpy() == 1.0).all() and np.isfinite(after).all()
    _move(point[0] + 30.0, point[1])
    _frames(2)
    _release(ctrl=True)
    _frames()
    assert not C.cloth.anchors and (C.cloth.hostInvMass.numpy() == 1.0).all(), C.cloth.anchors


def test_the_sphere_pushes_a_pressed_lock():
    """A locked anchor pressed and not moved is held as a lock is: the sphere moved into it pushes its patch
    away; the drag that follows starts from where the sphere left it (its target on the camera side of the
    sphere if that is still in the way, as for any pull: Cloth._pointer_target)."""
    lock = _restore()
    ids = _patch(lock)
    start = C.cloth.hostPos.numpy().copy()
    point = _screen(start[lock.id])
    _press(*point)
    _frames()
    away = start[lock.id] - np.array(C.sphere.center, dtype=np.float64)
    away /= np.linalg.norm(away)
    for _ in range(20):
        C.sphere.translate(wp.vec3(*(0.06 * away)))
        _frames()
        held = _pull(lock) is None and (C.cloth.hostInvMass.numpy()[ids] == 0.0).all()
        assert held, "the pressed patch is not held"
    before = C.cloth.hostPos.numpy().copy()
    pushed = _mm(before[ids], start[ids])
    center, radius = np.array(C.sphere.center, dtype=np.float64), float(C.sphere.radius) + C.thickness
    moved_to = (point[0] + 3.0, point[1] - 2.0)
    _move(*moved_to)
    _frames()
    pull = _pull(lock)
    assert pull is not None
    # The pointer's ray at the move, shifted to go through the particle where it was pressed, at its depth.
    (o0, d0), (o1, d1) = _ray(point), _ray(moved_to)
    here = before[lock.id].astype(np.float64)
    depth = (here - o0) @ d0
    o = o1 + (here - (o0 + d0 * depth))
    m = o - center
    b, c = m @ d1, m @ m - radius * radius
    inside = b * b - c > 0.0 and -b - math.sqrt(b * b - c) < depth < -b + math.sqrt(b * b - c)
    want = o + d1 * ((-b - math.sqrt(b * b - c)) if inside else depth)
    off = (_mm(pull[0], want), _mm(pull[2][1:], before[pull[1][1:]] - before[lock.id]))
    assert off[0] < 0.01 and off[1] < 0.01, f"the drag starts {off[0]:.1f} mm off, its patch {off[1]:.1f} mm off"
    _release()
    assert lock.flags == C.AnchorFlag.LOCKED, lock.flags
    NOTES["test_the_sphere_pushes_a_pressed_lock"] = (
        f"the sphere pushed the pressed patch by up to {pushed:.0f} mm; the drag's first target "
        + ("on the sphere's near side, " if inside else "") + f"{_mm(want, here):.1f} mm from the particle")


def test_more_pointers_than_grabs():
    """With a locked anchor pressed and not moved, maxGrabs fingers grab fabric: all of them pull (the pressed
    lock takes no pull), and the lock's patch stays where it is."""
    lock = _restore()
    ids = _patch(lock)
    start = C.cloth.hostPos.numpy()[ids].copy()
    _press(*_screen(start[0]))
    fingers = [(560.0 + 90.0 * k, 800.0) for k in range(C.maxGrabs)]
    for slot, (x, y) in enumerate(fingers):
        _touch(slot, x, y)
    _frames()
    grabs = [C.touchscreen.slots[slot].particle for slot in range(len(fingers))]
    assert all(g is not None for g in grabs), "a finger grabbed nothing"
    counts = []
    for k in range(10):
        for slot, (x, y) in enumerate(fingers):
            _slide(slot, x, y - 3.0 * (k + 1))
        after = _frames()
        taken = {int(ids[0]) for _, ids, _ in C.cloth.activeGrabs[:C.maxGrabs]}  # the pulls the solver takes
        counts.append((len(C.cloth.activeGrabs), sum(g.id in taken for g in grabs)))
    assert all(c == (C.maxGrabs, C.maxGrabs) for c in counts), f"(pulls, fingers that pull): {counts}"
    assert np.array_equal(after[ids], start), f"the patch moved by {_mm(after[ids], start):.1f} mm"


def test_presses_pick_only_in_front_of_the_camera():
    """The sphere behind the start of a press's ray, or around it (its near side is then not drawn), does not
    keep the press from grabbing the cloth in front of the camera; a sphere between the camera and the cloth
    does. A locked anchor on a press's line is not picked when it is behind the camera, nor between the eye and
    the near plane, where it is not drawn."""
    lock = _restore()
    cloth = C.cloth
    press = (960.0, 690.0)
    origin, direction = ray_from_screen(*press)
    centers = {"behind": (0.0, 1.0, 6.5), "around": (origin[0], origin[1], origin[2]), "between": (0.0, 0.9, 3.0)}
    found = {}
    for name, center in centers.items():
        C.sphere.center = wp.vec3(*center)
        hits = C.ray_to_sphere(origin, direction, C.sphere.center, C.sphere.radius)
        grab = cloth.drag_anchor(*press)
        found[name] = (None if hits is None else tuple(round(t, 2) for t in hits), grab)
        if grab is not None and grab is not lock:
            cloth.anchors.remove(grab)
    C.sphere.center = wp.vec3(0.0, 1.5, 0.0)
    behind, around, between = (found[name] for name in centers)
    assert behind[0][1] < 0.0 and around[0][0] < 0.0 < around[0][1] and 0.0 < between[0][0], (
        behind[0], around[0], between[0])
    problems = []
    for where, (hits, grab) in (("behind the camera", behind), ("around the start of the ray", around)):
        if grab is None:
            problems.append(f"the sphere {where} (at {hits} on the line) refuses the press")
    if between[1] is not None:
        problems.append(f"the sphere between the camera and the cloth lets the press grab {between[1].id}")
    # The camera on the line from the lock to the cloth that the press hit: the lock 30 cm behind its eye, then
    # in front of it, half way to the near plane.
    hit = float(cloth._pickDist.numpy()[0])
    assert hit < 1.0e5, "the press's ray misses the cloth"
    anchor = cloth.hostPos.numpy()[lock.id].astype(np.float64)
    target = np.array(origin, dtype=np.float64) + hit * np.array(direction)
    forward = (target - anchor) / np.linalg.norm(target - anchor)
    eye = np.array([C.camera.pos[0], C.camera.pos[1], C.camera.pos[2]], dtype=np.float64)
    near = float(np.linalg.norm(np.array(ray_from_screen(WIDTH / 2.0, HEIGHT / 2.0)[0], dtype=np.float64) - eye))
    picks = []
    for where, back in (("behind the camera", 0.3), ("between the eye and the near plane", -0.5 * near)):
        camera = C.camera
        camera.pos = wp.vec3(*(anchor + back * forward))
        camera.target = wp.vec3(*target)
        camera.forward = wp.vec3(*forward)
        camera.right = wp.normalize(wp.cross(camera.forward, C.Camera.UP))
        camera.up = wp.normalize(wp.cross(camera.right, camera.forward))
        o, d = ray_from_screen(WIDTH / 2.0, HEIGHT / 2.0)
        hits = C.ray_to_sphere(o, d, wp.vec3(*anchor), 0.08)
        grab = cloth.drag_anchor(WIDTH / 2.0, HEIGHT / 2.0)
        picked = ("the lock" if grab is lock else "nothing" if grab is None
                  else f"vertex {grab.id} at {grab.depth:.2f} m")
        if grab is lock:
            lock.flags &= ~C.AnchorFlag.ACTIVE
        elif grab is not None:
            cloth.anchors.remove(grab)
        C.camera = C.Camera()
        # The middle of the two distances is the lock's own: behind the start of the ray in both cases.
        assert hits is not None and hits[0] + hits[1] < 0.0, (where, hits)
        at = tuple(round(t, 3) for t in hits)
        if grab is lock:
            problems.append(f"the lock {where} (at {at} on the line) is picked")
        picks.append(f"lock {where} at {at}: {picked}")
    assert not problems, "; ".join(problems)
    NOTES["test_presses_pick_only_in_front_of_the_camera"] = (
        f"sphere behind at {behind[0]}: vertex {behind[1].id} at {behind[1].depth:.3f} m; around at {around[0]}: "
        f"vertex {around[1].id} at {around[1].depth:.3f} m; between at {between[0]}: refused; " + "; ".join(picks))


def test_a_grab_on_the_ground_lifts_the_cloth():
    """Cloth lying flat on the ground, grabbed and the pointer moved straight up the screen and held there, four
    times: with the demo's camera, a finger and then the mouse moved 200 px (10 px a frame); with the camera
    turned 45 degrees down, a finger moved 300 px (10 px a frame) and the mouse moved 300 px in one frame. At
    every frame the target is the point of the pointer's ray at the depth where the press hit the cloth, as in
    examples/cloth.py, so it rises with the pointer instead of following the ground away from the camera (exact
    to 0.01 mm), and the patch leaves the ground with it: by 30 frames after the pointer stopped, its lowest
    vertex has come within 5 cm of the target's height (the lifted cloth swings: one frame alone is no measure).
    The cloth has fallen there from its rest shape, the sphere out of its way, and is put back with the solver's
    history cleared (ClothDriver.reset) a frame before each press. Each press is at the centre of a triangle: a
    ray through a vertex can miss every triangle around it, and the press then takes the nearest vertex with
    no hit distance to compare with."""
    cloth = C.cloth
    away = wp.vec3(0.0, 1.5, -8.0)  # the sphere, behind the cloth
    _restore(locked=False)
    C.sphere = C.Sphere(center=away, radius=0.5)
    cloth.reset()
    flat = _frames(150)
    centres = flat[cloth.hostTriIds].mean(axis=1)
    numbers = []
    # (pointer, camera turned down by [rad], where the press takes the cloth (x, z), pixels a frame, pixels in all)
    for pointer, down, xz, speed, rise in (("finger", 0.0, (-0.3, 1.5), 10.0, 200.0),
                                           ("mouse", 0.0, (-0.3, 1.5), 10.0, 200.0),
                                           ("finger", math.pi / 4, (-0.3, 0.3), 10.0, 300.0),
                                           ("mouse", math.pi / 4, (-0.3, 0.3), 300.0, 300.0)):
        point = centres[np.argmin(np.linalg.norm(centres[:, [0, 2]] - xz, axis=1))]
        _restore(locked=False)
        C.camera.rotate(0.0, -down)
        C.sphere = C.Sphere(center=away, radius=0.5)
        cloth.hostPos.numpy()[:] = flat
        cloth.driver.reset(flat)
        wp.synchronize()
        before = _frames()
        assert before[:, 1].max() < 0.05, f"the cloth is not lying on the ground: up to {before[:, 1].max():.3f} m"
        press = _screen(point)
        assert 0.0 < press[0] < WIDTH and rise < press[1] < HEIGHT, f"the press point is off the screen: {press}"
        stop = math.ceil(rise / speed)  # the frame the pointer stops at
        if pointer == "finger":
            _touch(0, *press)
        else:
            _press(*press)
        _frames()
        grab = C.touchscreen.slots[0].particle if pointer == "finger" else C.mouse.particle
        assert grab is not None, f"the {pointer} grabbed nothing"
        assert cloth._pickFace.numpy()[0] >= 0, f"the {pointer}'s press hit no triangle"
        depth = float(cloth._pickDist.numpy()[0])  # where the press's ray hit the cloth
        ids = _patch(grab)
        assert before[ids, 1].max() < 0.005, f"the patch is not on the ground: up to {before[ids, 1].max():.3f} m"
        off, lows = [], []
        for k in range(1, stop + 31):
            moved_to = (press[0], press[1] - min(speed * k, rise))
            if pointer == "finger":
                _slide(0, *moved_to)
            else:
                _move(*moved_to)
            after = _frames()
            pull = _pull(grab)
            origin, direction = _ray(moved_to)
            want = origin + direction * depth
            off.append(math.inf if pull is None else _mm(pull[0], want))
            lows.append(float(after[ids, 1].min()))
        if pointer == "finger":
            _lift(0)
        else:
            _release()
        _frames()
        low = lows[-1]
        lifted = next((k + 1 for k, h in enumerate(lows) if h > want[1] - 0.05), None)
        last = (f"the last {pull[0][1]:.3f} m above the ground, {np.linalg.norm(pull[0] - before[grab.id]):.3f} m "
                f"from where the press took the cloth" if pull is not None else "no pull at the end")
        numbers.append(f"{pointer}, camera {math.degrees(down):.0f} degrees down, {rise:.0f} px at {speed:.0f} px a "
                       f"frame: targets off by up to {max(off):.3f} mm (inf: no pull), {last} (the pointer's "
                       f"ray at the press's depth: {want[1]:.3f} m above the ground); the patch's lowest vertex "
                       + (f"first within 5 cm of that height at frame {lifted} (the pointer stops at frame {stop})"
                          if lifted else "never within 5 cm of that height")
                       + f", at {low:.3f} m at the end")
        assert max(off) < 0.01 and lifted is not None, "; ".join(numbers)
    NOTES["test_a_grab_on_the_ground_lifts_the_cloth"] = "; ".join(numbers)


TESTS = [
    test_a_press_that_does_not_move_leaves_a_lock_where_it_is,
    test_clicks_do_not_drift,
    test_a_drag_of_a_lock_starts_where_it_is,
    test_a_drag_from_off_the_particle_keeps_its_offset,
    test_touches_on_a_lock,
    test_keys_and_reset_while_a_lock_is_pressed,
    test_the_sphere_pushes_a_pressed_lock,
    test_more_pointers_than_grabs,
    test_presses_pick_only_in_front_of_the_camera,
    test_a_grab_on_the_ground_lifts_the_cloth,
]


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    failed = 0
    start = time.perf_counter()
    _scene()
    print(f"scene ({time.perf_counter() - start:.1f} s): {NOTES['scene']}")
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
