"""Tests of pointers that pull the cloth apart in the cloth demo (examples/cloth_nedo.py).

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_pull.py
    NEDO_SPHERE_ROOM=0 PYTHONPATH=... python .../tools/test_cloth_pull.py

The demo reads its configuration from the environment (its docstring, under Settings), and so does this test: the
first line of its output names the configuration it runs. With tearing (NEDO_TEAR=1, the default with
NEDO_SPHERE_ROOM=0) a pull that the cloth holds the other way also pulls the cloth around its patch, out to
NEDO_PULL_HELD times the fingertip's radius (3 by default with tearing), and two pointers pulling apart must tear
the cloth between them; without tearing (NEDO_PULL_HELD=1, the default then) every pull is its fingertip's patch,
as before, and the cloth does not tear.

The cloth (`Cloth.init_headless`, 200 cells) falls flat from its rest shape, the sphere out of its way, and lies
still 30 frames; each gesture starts from a fall of its own. The demo's own Mouse, Touchscreen and Keyboard
handlers run in the demo's frame order, with the pointer's ray of tools/cloth_headless.py (the helpers of
tools/test_cloth_grab.py). Each press is at the centre of a triangle.

- the border: two fingers 30 cm apart, 5 cm inside the far border, lifted 20 cm in 10 frames and pulled apart
  along the border, 2 cm a frame each for 60 frames, held 30 frames, lifted;
- the same with the mouse in place of the left finger;
- the middle: two fingers 60 cm apart in the middle of the sheet, lifted 50 cm in 15 frames, pulled apart 3 cm a
  frame each for 60 frames, held 30 frames, lifted (pulled on for 30 frames more, the tear running on from its
  ends can take a finger's patch out of the sheet);
- after the border's tear, a finger put down on either side of the cut and pulled away from it, 1 cm a frame for
  30 frames; then R with the fingers down, 30 frames of the fingers moving on, and their release;
- one finger dragged along the ground 5 cm a frame for 40 frames: its pull is its fingertip's patch in every
  frame (nothing holds the cloth the other way);
- a finger lifted 30 cm in 10 frames and let go with Ctrl (a locked patch), a second one 60 cm from it lifted 30 cm
  and pulled away from it 3 cm a frame for 60 frames: its pull is its fingertip's patch in every frame (a lock does
  not hold a pull), the locked patch does not move, and the cloth is not cut;
- the sphere of 0.8 m sitting at the ground (its centre 35 cm up), the cloth fallen over it, one finger on the cloth
  on the ground beside it dragged away from it, 3 cm a frame for 30 frames: its pull is its fingertip's patch in
  every frame (nothing is under the sphere's face: the sphere holds no cloth to the ground);
- NEDO_PULL_HELD set below 1, to infinity or to no number: the demo refuses it when it is loaded.

With tearing, each pull apart must cut the cloth by the end of its hold; every vertex the first frame with cuts
doubled must lie, in the cloth's rest layout, between the two pressed vertices along the pull, to a cell of the grid
(for the border, within 40 cm of the border: the tear starts there; later cuts may run on past the fingers);
each pointer's patch must be in the largest piece of cloth after the release, and that piece must have nine
tenths of the vertices or more. After the tear, the patch of a finger put down on one side of the cut has no vertex
of the other side (no two copies of one vertex of the whole cloth), and it moves the way its finger goes; R gives
the whole cloth back (every vertex, nothing torn) with the fingers down. Without tearing, nothing is cut and every
pull is its fingertip's patch. In every case, after each release no edge of the cloth may cross a triangle and no
vertex may be under the ground. Every gesture is reported before the test fails.
"""

import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import warp as wp  # noqa: E402

wp.config.log_level = wp.LOG_WARNING  # no banner: the first line of the output is the configuration
import test_cloth_grab as T  # noqa: E402  (its helpers, and examples/cloth_nedo.py as T.C)
from cloth_headless import HEIGHT, WIDTH, ray_from_screen  # noqa: E402
from libevdev import EV_KEY  # noqa: E402
from nedo_warp import diagnostics  # noqa: E402

C = T.C
AWAY = wp.vec3(4.0, 1.5, 0.0)  # the sphere, beside the cloth
FALL = 90  # frames from the rest shape to cloth lying flat and still
TEARS = C.nedoTear == "1"


def configuration():
    return (f"NEDO_TEAR={C.nedoTear} NEDO_PULL_HELD={C.nedoPullHeld:g} NEDO_SPHERE_ROOM={C.nedoSphereRoom} "
            f"NEDO_PULL={C.nedoPull:g} NEDO_PULL_REACH={C.nedoPullReach:g}")


def _build():
    """The demo's objects as its main block makes them (no GL)."""
    C.ray_from_screen = ray_from_screen
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=AWAY, radius=0.5)
    C.cloth = C.Cloth(y_offset=2.2, num_x=200, num_y=200, spacing=6.0 / 200)
    C.cloth.init_headless()
    C.keyboard, C.mouse, C.touchscreen = C.Keyboard(), C.Mouse(), C.Touchscreen()
    C.mouse.resolution = C.touchscreen.resolution = (WIDTH, HEIGHT)


def _fall(center=AWAY, radius=0.5):
    """Nobody pressing, the sphere at `center` (out of the way by default), the whole cloth back in its rest shape
    (R) and FALL frames run. Returns the positions."""
    cloth = C.cloth
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=center, radius=radius)
    C.state = C.State.RUN
    for k in range(len(C.keyboard.buffer)):
        C.keyboard.buffer[k] = 0
    C.mouse.particle, C.mouse.button, C.mouse.click, C.mouse.drag = None, None, False, False
    C.mouse.deltaX = C.mouse.deltaY = C.mouse.deltaW = 0
    C.mouse.mouseX, C.mouse.mouseY = WIDTH // 2, HEIGHT // 2
    C.touchscreen.slots = [C.ParticleSlot() for _ in range(10)]
    cloth.anchors[:] = []
    cloth.reset()
    cloth.hostInvMass.numpy()[:] = 1.0
    return T._frames(FALL)


def _centre_at(positions, xz):
    """The centre of the triangle nearest above the ground point xz, on the screen."""
    centres = positions[C.cloth.hostTriIds].mean(axis=1)
    point = centres[np.argmin(np.linalg.norm(centres[:, [0, 2]] - np.asarray(xz), axis=1))]
    press = T._screen(point)
    assert 0.0 < press[0] < WIDTH and 0.0 < press[1] < HEIGHT, f"the press point is off the screen: {press}"
    return press, point


def _px_per_m(point):
    """Screen pixels of a metre along the camera's side, at the world point."""
    _, _, side, _ = T._basis()
    a, b = np.array(T._screen(point)), np.array(T._screen(np.asarray(point) + side))
    return float(np.linalg.norm(b - a))


class Pointers:
    """Pointers on the screen: fingers in touchscreen slots and, if asked, the mouse as the first one."""

    def __init__(self, presses, mouse=False):
        self.at = [list(p) for p in presses]
        self.mouse = mouse
        for k, p in enumerate(self.at):
            if k == 0 and mouse:
                T._press(*p)
            else:
                T._touch(k, *p)

    def move(self, k, dx, dy):
        self.at[k][0] += dx
        self.at[k][1] += dy
        if k == 0 and self.mouse:
            T._move(*self.at[k])
        else:
            T._slide(k, *self.at[k])

    def grabs(self):
        out = []
        for k in range(len(self.at)):
            out.append(C.mouse.particle if k == 0 and self.mouse else C.touchscreen.slots[k].particle)
        return out

    def lift(self):
        for k in range(len(self.at)):
            if k == 0 and self.mouse:
                C.mouse.button, C.mouse.drag, C.mouse.startX, C.mouse.startY = None, False, None, None
            else:
                T._lift(k)


def _pieces():
    """Label of the piece of cloth of each vertex (vertices joined by the mesh's edges)."""
    cloth = C.cloth
    label = np.full(cloth.numParticles, -1, dtype=np.int64)
    every = np.ones(cloth.numParticles, dtype=bool)
    for v in range(cloth.numParticles):
        if label[v] < 0:
            label[cloth._joined(v, every & (label < 0))] = v
    return label


def _after_release(report):
    """Frames after a release; adds the crossings and the vertices under the ground to the report and returns
    whether both are none."""
    released = T._frames(30)
    crossings = diagnostics.count_intersections(released, C.cloth.driver.model)
    under = int((released[:, 1] < 0.0).sum())
    report.append(f"after the release {crossings} crossings, {under} vertices under the ground")
    return crossings == 0 and under == 0


def _pull_apart(where, mouse=False):
    """Two pointers pressed at the ground points `where`, lifted and pulled apart along x, held, let go. Returns
    the report, whether it passed, and the presses (screen) and their rest points."""
    cloth = C.cloth
    border = where[0][1] < -2.5
    lift, lift_frames, speed, frames = (0.2, 10, 0.02, 60) if border else (0.5, 15, 0.03, 60)
    before = _fall()
    presses, points = zip(*(_centre_at(before, xz) for xz in where))
    k = [_px_per_m(p) for p in points]
    hand = Pointers(presses, mouse)
    T._frames()
    grabs = hand.grabs()
    assert all(g is not None for g in grabs), "a pointer grabbed nothing"
    rest = cloth.restPos.numpy()
    pressed = [rest[g.id] for g in grabs]
    first = [len(T._patch(g)) for g in grabs]
    widest = [0, 0]
    first_cut = None  # the vertices of the whole cloth that the first frame with cuts doubled
    weighted = False  # a frame whose pulls had factors on their springs (Cloth.heldWeights)

    def doubled():
        root = cloth.root
        counts = np.bincount(root, minlength=len(rest))
        return np.unique(root[counts[root] > 1])

    for _ in range(lift_frames):
        for j in range(2):
            hand.move(j, 0.0, -lift * k[j] / lift_frames)
        T._frames()
    for _ in range(frames + 30):
        if _ < frames:
            for j, side in enumerate((-1.0, 1.0)):
                hand.move(j, side * speed * k[j], 0.0)
        T._frames()
        if first_cut is None and cloth.tearing is not None and cloth.tearing.torn:
            first_cut = doubled()
        weighted |= bool(cloth.heldWeights)
        for j, g in enumerate(grabs):
            pull = T._pull(g)
            widest[j] = max(widest[j], 0 if pull is None else len(pull[1]))
    report = [f"{'mouse and finger' if mouse else 'two fingers'} at the {'border' if border else 'middle'}: "
              f"{cloth.tearing.cuts if cloth.tearing is not None else 0} edges cut"]
    ok = True
    patches = [T._patch(g) for g in grabs]
    hand.lift()
    if TEARS:
        lo, hi = sorted((pressed[0][0], pressed[1][0]))
        early = first_cut if first_cut is not None else np.zeros(0, dtype=np.int64)
        xs, zs = rest[early, 0], rest[early, 2]
        between = (xs > lo - cloth.spacing) & (xs < hi + cloth.spacing) & ((zs < -3.0 + 0.4) if border else True)
        last = doubled()
        label = _pieces()
        big = np.bincount(label).argmax()
        kept = [bool((label[ids] == big).any()) for ids in patches]
        share = float((label == big).mean())
        report.append(f"the first cuts doubled {len(early)} vertices of the whole cloth, {int(between.sum())} of them "
                      f"between the presses (rest x {lo:.2f} to {hi:.2f}, a cell of the grid either way"
                      + (", within 40 cm of the border)" if border else ")")
                      + (f"; at the end {len(last)} doubled, rest x {rest[last, 0].min():.2f} to "
                         f"{rest[last, 0].max():.2f}, z {rest[last, 2].min():.2f} to {rest[last, 2].max():.2f}"
                         if len(last) else "")
                      + f"; patches in the largest piece: {kept}, which has {100.0 * share:.1f} % of the vertices")
        ok &= len(early) > 0 and bool(between.all()) and all(kept) and share >= 0.9
    else:
        report.append(f"patches of {first} vertices at the press, at most {widest} pulled, "
                      f"{'with' if weighted else 'no'} factors on the springs")
        ok &= (cloth.tearing is None or cloth.tearing.cuts == 0) and widest == first
        ok &= not weighted or C.nedoPullHeld > 1.0
    ok &= _after_release(report)
    return "; ".join(report), ok, presses


def _lips():
    """After the border's tear: a finger on either side of the cut, pulled away from it, then R with the fingers
    down. Returns the report and whether it passed."""
    cloth = C.cloth
    report, ok = [], True
    x = cloth.hostPos.numpy().copy()
    root = cloth.root
    counts = np.bincount(root, minlength=len(cloth.tearing.rest))
    copies = np.nonzero(counts[root] > 1)[0]
    if not len(copies):
        return "no cut to press on", False
    # the doubled vertex nearest the border, and the triangle of each of its copies nearest along x
    rest = cloth.restPos.numpy()
    v = copies[np.argmin(rest[copies, 2])]
    pair = np.nonzero(root == root[v])[0][:2]
    faces = cloth.hostTriIds
    presses = []
    sides = []
    for c in pair:
        tris = np.nonzero((faces == c).any(axis=1))[0]
        centre = x[faces[tris]].mean(axis=1)
        side = np.sign(centre[:, 0].mean() - x[c, 0]) or 1.0
        sides.append(side)
        presses.append(T._screen(centre[np.argmax(side * (centre[:, 0] - x[c, 0]))]))
    order = np.argsort(sides)  # the left lip first
    presses = [presses[i] for i in order]
    k = _px_per_m(x[v])
    hand = Pointers(presses)
    T._frames()
    grabs = hand.grabs()
    if any(g is None for g in grabs):
        return "a finger on a lip grabbed nothing", False
    start = [x[T._patch(g)].mean(axis=0) for g in grabs]
    for _ in range(30):
        hand.move(0, -0.01 * k, 0.0)
        hand.move(1, 0.01 * k, 0.0)
        now = T._frames()
    for j, g in enumerate(grabs):
        ids = T._patch(g)
        mixed = len(np.unique(cloth.root[ids])) < len(ids)
        moved = float(now[ids].mean(axis=0)[0] - start[j][0])
        report.append(f"lip {j}: patch of {len(ids)}, {'with' if mixed else 'without'} both copies of a vertex, "
                      f"moved {100.0 * moved:+.1f} cm along x")
        ok &= not mixed and moved * (1.0 if j else -1.0) > 0.0
    T._key(EV_KEY.KEY_R, True, pressed=True)
    T._frames()
    T._key(EV_KEY.KEY_R, False)
    for _ in range(30):
        hand.move(0, -0.01 * k, 0.0)
        hand.move(1, 0.01 * k, 0.0)
        T._frames()
    whole = cloth.numParticles == len(cloth.tearing.whole_rest) and not cloth.tearing.torn
    report.append(f"R with the fingers down: {cloth.numParticles} vertices, {'whole' if whole else 'still torn'}")
    ok &= whole
    hand.lift()
    ok &= _after_release(report)
    return "; ".join(report), ok


def _one_finger():
    """One finger dragged along the ground: its pull is its fingertip's patch in every frame."""
    before = _fall()
    press, point = _centre_at(before, (0.0, 0.5))
    k = _px_per_m(point)
    hand = Pointers([press])
    T._frames()
    grab = hand.grabs()[0]
    assert grab is not None, "the finger grabbed nothing"
    first, widest = len(T._patch(grab)), 0
    for _ in range(40):
        hand.move(0, 0.05 * k, 0.0)
        T._frames()
        pull = T._pull(grab)
        widest = max(widest, 0 if pull is None else len(pull[1]))
    hand.lift()
    report = [f"one finger along the ground: patch of {first} at the press, at most {widest} pulled"]
    ok = widest == first
    ok &= _after_release(report)
    return "; ".join(report), ok


def _lock():
    """A finger pulled away from a locked patch: its pull stays its fingertip's patch, the lock stays still."""
    before = _fall()
    press, point = _centre_at(before, (-0.3, 0.0))
    k = _px_per_m(point)
    first = Pointers([press])
    T._frames()
    lock = first.grabs()[0]
    assert lock is not None, "the first finger grabbed nothing"
    for _ in range(10):
        first.move(0, 0.0, -0.03 * k)
        T._frames()
    T._key(EV_KEY.KEY_LEFTCTRL, True)
    first.lift()
    held = T._frames()
    T._key(EV_KEY.KEY_LEFTCTRL, False)
    assert lock.flags & C.AnchorFlag.LOCKED, f"the first finger's patch is not locked: {lock.flags}"
    ids = [lock.id] + [mid for mid, _ in lock.group]
    start = held[ids].copy()
    press, point = _centre_at(held, (0.3, 0.0))
    k = _px_per_m(point)
    T._touch(1, *press)
    T._frames()
    grab = C.touchscreen.slots[1].particle
    assert grab is not None and grab is not lock, "the second finger grabbed nothing of its own"
    at, patch, widest = list(press), len(T._patch(grab)), 0
    for step in range(70):
        at[0] += 0.03 * k if step >= 10 else 0.0
        at[1] -= 0.03 * k if step < 10 else 0.0
        T._slide(1, *at)
        positions = T._frames()
        pull = T._pull(grab)
        widest = max(widest, 0 if pull is None else len(pull[1]))
    moved = float(np.abs(positions[ids] - start).max())
    cuts = C.cloth.tearing.cuts if C.cloth.tearing is not None else 0
    T._lift(1)
    report = [f"away from a lock: patch of {patch}, at most {widest} pulled, the lock moved {moved * 1000:.1f} mm, "
              f"{cuts} edges cut"]
    ok = widest == patch and moved == 0.0 and cuts == 0
    ok &= _after_release(report)
    C.cloth.anchors[:] = []
    return "; ".join(report), ok


def _dome():
    """One finger dragging the cloth fallen over a sphere at the ground away from it: its fingertip's patch."""
    before = _fall(wp.vec3(0.0, 0.35, 0.0), 0.8)
    press, point = _centre_at(before, (1.6, 0.0))
    k = _px_per_m(point)
    hand = Pointers([press])
    T._frames()
    grab = hand.grabs()[0]
    assert grab is not None, "the finger grabbed nothing"
    first, widest = len(T._patch(grab)), 0
    for _ in range(30):
        hand.move(0, 0.03 * k, 0.0)
        T._frames()
        pull = T._pull(grab)
        widest = max(widest, 0 if pull is None else len(pull[1]))
    hand.lift()
    report = [f"one finger away from the sphere at the ground: patch of {first} at the press, at most {widest} pulled"]
    ok = widest == first
    ok &= _after_release(report)
    return "; ".join(report), ok


def _setting():
    """NEDO_PULL_HELD below 1, infinite or not a number: loading the demo must stop on it."""
    examples = os.path.dirname(os.path.abspath(C.__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([examples, os.environ.get("PYTHONPATH", "")]))
    report, ok = [], True
    for value in ("0.5", "inf", "nan"):
        run = subprocess.run([sys.executable, "-c", "import cloth_nedo"], env=dict(env, NEDO_PULL_HELD=value),
                             capture_output=True, text=True, timeout=120)
        refused = run.returncode != 0 and f"ValueError: NEDO_PULL_HELD={float(value)}" in run.stderr
        report.append(f"NEDO_PULL_HELD={value} {'refused' if refused else 'NOT refused'}")
        ok &= refused
    return "; ".join(report), ok


def main():
    print(f"configuration: {configuration()}", flush=True)
    start = time.perf_counter()
    _build()
    failed, count = [], 0
    gestures = [("border", lambda: _pull_apart([(-0.15, -2.95), (0.15, -2.95)])[:2]),
                ("lips", _lips if TEARS else None),
                ("mouse", lambda: _pull_apart([(-0.15, -2.95), (0.15, -2.95)], mouse=True)[:2]),
                ("middle", lambda: _pull_apart([(-0.3, 0.0), (0.3, 0.0)])[:2]),
                ("one", _one_finger),
                ("lock", _lock),
                ("dome", _dome),
                ("setting", _setting)]
    for name, gesture in gestures:
        if gesture is None:
            continue
        try:
            report, ok = gesture()
        except AssertionError as error:
            report, ok = f"{name}: {error}", False
        count += 1
        print(("ok     " if ok else "FAILED ") + report, flush=True)
        if not ok:
            failed.append(report)
    seconds = time.perf_counter() - start
    if failed:
        print(f"FAIL test_cloth_pull ({seconds:.1f} s): {len(failed)} of {count} gestures failed")
        return 1
    print(f"PASS test_cloth_pull ({seconds:.1f} s): {count} of {count} gestures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
