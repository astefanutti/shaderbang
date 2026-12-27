"""Test of the key N of the cloth demo (examples/cloth_nedo.py): the cloth locked where it is at its four corners.

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_nailed.py

The demo's own Keyboard, Mouse and Touchscreen handlers run in the demo's frame order, with the pointer's ray of
tools/cloth_headless.py (the helpers of tools/test_cloth_grab.py), in the variant that the environment gives, on a
cloth of 100 cells a side (--resolution).

After N, pressed while the cloth falls: four locked anchors and no other, none selected, each on the vertex one cell
inside both borders of its corner, every held vertex one of the border band's (the triangles within 0.06 m of the
border: NEDO_HEM's default) and held where it was while the rest of the cloth falls on. N again adds nothing; the
anchors are removed as any other (Ctrl+A and Delete, R); N locks while paused too; a pointer moves one of them and it
stays locked; a press near one takes it, at any slant and through what hides it, cloth or the sphere; a
corner dragged along the ground and let go is taken by the next press, also where the patch that it holds, crumpled,
lies before it; a corner that a pointer has is left to it.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import warp as wp  # noqa: E402
import test_cloth_grab as T  # noqa: E402  (its helpers, and examples/cloth_nedo.py as T.C)
from cloth_headless import HEIGHT, WIDTH, ray_from_screen  # noqa: E402
from libevdev import EV_KEY  # noqa: E402

C = T.C


def _build(cells):
    """The demo's objects as its main block makes them (no GL)."""
    C.ray_from_screen = ray_from_screen
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.cloth = C.Cloth(y_offset=2.2, num_x=cells, num_y=cells, spacing=6.0 / cells)
    C.cloth.init_headless()
    C.keyboard, C.mouse = C.Keyboard(), C.Mouse()
    C.touchscreen, C.trackpad = C.Touchscreen(), C.Trackpad()
    C.mouse.resolution = C.touchscreen.resolution = (WIDTH, HEIGHT)
    C.mouse.mouseX, C.mouse.mouseY = WIDTH // 2, HEIGHT // 2
    C.touchscreen.slots = [C.ParticleSlot() for _ in range(10)]


def _tap(code):
    """A key pressed and let go within a frame, and the frame that sees it."""
    T._key(code, False, pressed=True)
    return T._frames()


def _look(pos, target):
    """The camera at ``pos``, looking at ``target``."""
    camera = C.camera
    camera.pos, camera.target = wp.vec3(*pos), wp.vec3(*target)
    camera.forward = wp.normalize(camera.target - camera.pos)
    camera.right = wp.normalize(wp.cross(camera.forward, C.Camera.UP))
    camera.up = wp.normalize(wp.cross(camera.right, camera.forward))


def _corners(cells):
    """The vertex one cell inside both borders, at each corner."""
    return sorted(row * (cells + 1) + col for row in (1, cells - 1) for col in (1, cells - 1))


def _held():
    """The vertices that the anchors hold, each once."""
    held = np.concatenate([T._patch(anchor) for anchor in C.cloth.anchors])
    assert len(np.unique(held)) == len(held), "two anchors have one vertex"
    return held


def _remove_all():
    T._key(EV_KEY.KEY_LEFTCTRL, True)
    _tap(EV_KEY.KEY_A)
    T._key(EV_KEY.KEY_LEFTCTRL, False)
    _tap(EV_KEY.KEY_DELETE)
    assert not C.cloth.anchors and (C.cloth.hostInvMass.numpy() == 1.0).all(), "Ctrl+A and Delete left a lock"


def test_lock(cells):
    T._frames(3)  # the fall has started: the corners are in the air
    _tap(EV_KEY.KEY_N)
    anchors = C.cloth.anchors
    assert sorted(a.id for a in anchors) == _corners(cells), [a.id for a in anchors]
    assert [a.flags for a in anchors] == [C.AnchorFlag.LOCKED] * 4, [a.flags for a in anchors]
    rest = C.cloth.restPos.numpy()
    faces = C.cloth.hostTriIds
    middle = np.abs(rest[faces].mean(axis=1))[:, [0, 2]].max(axis=1)
    width = max(1, round(0.06 * cells / 6.0)) * 6.0 / cells
    band = np.unique(faces[middle > 3.0 - width])
    held = _held()
    assert np.isin(held, band).all(), "a patch holds cloth outside the band"
    assert (C.cloth.hostInvMass.numpy()[held] == 0.0).all()
    at = C.cloth.hostPos.numpy().copy()
    after = T._frames(30)
    assert T._mm(after[held], at[held]) < 0.01, f"the locks moved by {T._mm(after[held], at[held]):.3f} mm"
    border = (cells // 2) * (cells + 1)  # the middle of a border, between two corners
    sag = float(at[border][1] - after[border][1])
    assert sag > 0.1, f"the cloth between two corners fell by {sag:.3f} m only"
    return (f"patches of {', '.join(str(1 + len(a.group)) for a in anchors)} vertices at "
            f"{float(at[anchors[0].id][1]):.2f} m; the border between two fell {sag:.2f} m in a second")


def test_again(cells):
    _tap(EV_KEY.KEY_N)
    assert sorted(a.id for a in C.cloth.anchors) == _corners(cells), "N twice"
    _remove_all()
    _tap(EV_KEY.KEY_P)
    assert C.State.RUN not in C.state
    at = C.cloth.hostPos.numpy().copy()
    _tap(EV_KEY.KEY_N)
    assert sorted(a.id for a in C.cloth.anchors) == _corners(cells), "N while paused"
    assert (C.cloth.hostInvMass.numpy()[_held()] == 0.0).all()
    assert np.array_equal(C.cloth.hostPos.numpy(), at), "the cloth moved while paused"
    _tap(EV_KEY.KEY_P)
    T._frames(5)
    _tap(EV_KEY.KEY_R)
    assert not C.cloth.anchors, "R left a lock"
    return "N twice, Ctrl+A and Delete, paused, R"


def test_a_pointer_moves_one(cells):
    # From above: seen from the side, at a slant, a press on a corner finds free cloth in front of its anchor first.
    _look((0.0, 9.0, 6.0), (0.0, 2.0, 0.0))
    T._frames(3)
    _tap(EV_KEY.KEY_N)
    positions = C.cloth.hostPos.numpy().copy()
    anchor = min(C.cloth.anchors, key=lambda a: positions[a.id][2] - positions[a.id][0])
    press = T._screen(positions[anchor.id])
    T._press(*press)
    T._frames()
    assert C.mouse.particle is anchor, "the press did not pick the corner's anchor"
    for k in range(10):
        T._move(press[0], press[1] - 8.0 * (k + 1))
        T._frames()
    T._frames(10)
    T._release()
    released = T._frames()
    risen = float(released[anchor.id][1] - positions[anchor.id][1])
    assert risen > 0.1, f"the pointer took the anchor up by {risen:.3f} m only"
    assert anchor.flags == C.AnchorFlag.LOCKED and len(C.cloth.anchors) == 4, (anchor.flags, len(C.cloth.anchors))
    later = T._frames(10)
    assert np.array_equal(later[T._patch(anchor)], released[T._patch(anchor)]), "released, it is not held"
    _remove_all()
    return f"moved up by {risen:.2f} m with the mouse, still locked"


def _before(anchor, positions):
    """What lies on the way from the camera to the middle of the anchor's ball, 2 cm and more before it: 'nothing',
    'its patch' (cloth that the anchor holds), 'cloth' or 'the sphere'."""
    cloth = C.cloth
    eye = np.array([C.camera.pos[0], C.camera.pos[1], C.camera.pos[2]], dtype=np.float64)
    way = np.asarray(positions[anchor.id], dtype=np.float64) - eye
    reach = float(np.linalg.norm(way)) - 0.02
    origin, direction = wp.vec3(*eye), wp.vec3(*(way / np.linalg.norm(way)))
    dist = C.ray_to_sphere(origin, direction, C.sphere.center, C.sphere.radius)
    if dist and 0.0 < dist[0] < reach:
        return "the sphere"
    cloth._pickDist.fill_(1.0e6)
    cloth._pickFace.fill_(-1)
    wp.launch(kernel=C.Cloth.cast_ray, dim=cloth.numTris,
              inputs=[origin, direction, cloth.pos, cloth.triIds], outputs=[cloth._pickDist])
    if float(cloth._pickDist.numpy()[0]) >= reach:
        return "nothing"
    wp.launch(kernel=C.Cloth.cast_ray_face, dim=cloth.numTris,
              inputs=[origin, direction, cloth.pos, cloth.triIds, cloth._pickDist], outputs=[cloth._pickFace])
    face = int(cloth._pickFace.numpy()[0])
    return "its patch" if np.isin(np.asarray(cloth.hostTriIds)[face], T._patch(anchor)).any() else "cloth"


def _press_takes(anchor, at):
    """What a press at the world point ``at`` takes ('its anchor', 'cloth' or 'nothing'); all is left as it was."""
    count = len(C.cloth.anchors)
    got = C.cloth.drag_anchor(*T._screen(at))
    if got is anchor:  # as it was: locked, under no pointer
        got.flags &= ~C.AnchorFlag.ACTIVE
        got.pulling = True
    elif got is not None:
        C.cloth.anchors.remove(got)
    assert len(C.cloth.anchors) == count
    return "its anchor" if got is anchor else "nothing" if got is None else "cloth"


def _behind(anchor, positions, kind):
    """Put the camera where ``kind`` ('its patch': cloth that the anchor holds; 'cloth': other cloth; 'the
    sphere') lies 2 cm and more before the middle of the anchor's ball, and for cloth nothing else does: on the
    line from the ball through the middle of a triangle of that cloth that lies higher than it, 5 m from the ball
    for its patch and 0.3 m past the triangle for other cloth (the sphere stands behind much of that); for the
    sphere, on the line from the ball through its middle, 1 m past it. False: there is no such view."""
    centre = np.asarray(positions[anchor.id], dtype=np.float64)
    if kind == "the sphere":
        way = np.array([C.sphere.center[0], C.sphere.center[1], C.sphere.center[2]], dtype=np.float64) - centre
        _look(tuple(centre + (1.0 + (C.sphere.radius + 1.0) / np.linalg.norm(way)) * way), tuple(centre))
        return _before(anchor, positions) == kind
    faces = np.asarray(C.cloth.hostTriIds)[:C.cloth.numTris]
    own = np.isin(faces, T._patch(anchor)).any(axis=1)
    mids = positions[faces[own if kind == "its patch" else ~own]].astype(np.float64).mean(axis=1) - centre
    far = np.linalg.norm(mids, axis=1)
    rise = mids[:, 1] / np.maximum(far, 1.0e-9)
    ball = np.array([C.sphere.center[0], C.sphere.center[1], C.sphere.center[2]], dtype=np.float64)
    order = [k for k in np.argsort(-rise) if far[k] >= 0.03 and rise[k] > (0.0 if kind == "its patch" else 0.2)]
    for k in order[::max(1, len(order) // 300)]:
        eye = centre + (5.0 if kind == "its patch" else far[k] + 0.3) * mids[k] / far[k]
        if np.linalg.norm(eye - ball) < C.sphere.radius + 0.05:
            continue
        _look(tuple(eye), tuple(centre))
        if _before(anchor, positions) == kind:
            return True
    return False


def test_presses_at_a_slant(cells):
    """The sheet settled over the sphere and locked: from views 10 to 80 degrees above the ground, a press within
    4 cm of a corner's anchor takes the anchor, whatever lies before it, and a press 15 cm beside it does not. And
    seen from where other cloth lies before its ball, and from behind the sphere (the key X draws it through both), a
    press on an anchor takes it."""
    _tap(EV_KEY.KEY_R)
    T._frames(150)
    _tap(EV_KEY.KEY_N)
    T._frames(2)
    anchors = list(C.cloth.anchors)
    positions = C.cloth.hostPos.numpy().copy()
    presses = through = 0
    for elevation in (10, 15, 20, 30, 45, 60, 80):
        angle = math.radians(elevation)
        _look((0.0, 11.0 * math.sin(angle), 11.0 * math.cos(angle)), (0.0, 0.0, 0.0))
        _, _, side, up = T._basis()
        for anchor in anchors:
            at = np.asarray(positions[anchor.id], dtype=np.float64)
            kind = _before(anchor, positions)
            for off in (0.0 * up, 0.04 * up, -0.04 * up, 0.04 * side, -0.04 * side, 0.15 * side):
                took = _press_takes(anchor, at + off)
                wide = bool(np.abs(off).max() > 0.1)
                assert (took == "its anchor") != wide, (
                    f"from {elevation} degrees, with {kind} before it, a press {off.round(2)} m off the anchor of "
                    f"vertex {anchor.id} took {took}")
                presses += 1
                through += kind != "nothing" and not wide
    behind = {"cloth": 0, "the sphere": 0}
    for anchor in anchors:
        for kind in behind:
            if _behind(anchor, positions, kind):
                took = _press_takes(anchor, positions[anchor.id])
                assert took == "its anchor", (f"seen through {kind}, the press on the anchor of vertex {anchor.id} "
                                              f"took {took}")
                behind[kind] += 1
    _look((0.0, 1.0, 5.0), (0.0, 1.0, 0.0))
    assert min(behind.values()) > 0, f"no anchor could be seen through cloth, or through the sphere: {behind}"
    return (f"{presses} presses from 10 to 80 degrees ({through} of them through something); {behind['cloth']} more "
            f"through other cloth and {behind['the sphere']} through the sphere")


def test_dragged_along_the_ground(cells):
    """The sheet settled over the sphere and locked, seen from the camera of the start: each corner is dragged
    along the ground and let go, three times (the pointer comes down the screen: a far corner runs metres toward
    the camera and ends in a heap of cloth). It is then held as it was let go. Every press on it takes it, whatever
    lies before it by then; and seen from where the patch that it holds lies before its ball, a press takes it
    too."""
    start = (0.0, 1.0, 5.0), (0.0, 1.0, 0.0)
    _look(*start)
    _tap(EV_KEY.KEY_R)
    T._frames(300)
    _tap(EV_KEY.KEY_N)
    T._frames(2)
    kinds = {"nothing": 0, "its patch": 0, "cloth": 0, "the sphere": 0}
    drags = behind = 0
    for anchor in list(C.cloth.anchors):
        for _ in range(3):
            positions = C.cloth.hostPos.numpy().copy()
            kind = _before(anchor, positions)
            press = T._screen(positions[anchor.id])
            T._press(*press)
            T._frames()
            got = C.mouse.particle
            took = "its anchor" if got is anchor else "nothing" if got is None else "cloth"
            assert took == "its anchor", (f"with {kind} before the anchor of vertex {anchor.id}, after {drags} drags, "
                                          f"the press on it took {took}")
            kinds[kind] += 1
            for k in range(10):
                T._move(press[0], press[1] + 6.0 * (k + 1))
                T._frames()
            T._frames(8)
            T._release()
            positions = T._frames(15)
            assert anchor.flags == C.AnchorFlag.LOCKED and len(C.cloth.anchors) == 4, (
                anchor.flags, len(C.cloth.anchors))
            drags += 1
            if _behind(anchor, positions, "its patch"):
                took = _press_takes(anchor, positions[anchor.id])
                assert took == "its anchor", (f"seen through its own patch, the press on the anchor of vertex "
                                              f"{anchor.id} took {took}")
                behind += 1
            _look(*start)
    assert behind > 0, f"after {drags} drags no anchor could be seen through its own patch: the test tested nothing"
    _remove_all()
    return (f"{drags} drags along the ground, each from a press on the anchor ({kinds['cloth']} through other cloth, "
            f"{kinds['its patch']} through its own patch); {behind} more presses through its own patch from beside")


def test_a_pointer_has_a_corner(cells):
    _tap(EV_KEY.KEY_R)
    T._frames(3)
    positions = C.cloth.hostPos.numpy().copy()
    vertex = _corners(cells)[0]
    press = T._screen(positions[vertex])
    T._press(*press)
    origin, direction = T._ray(press)
    made = C.Particle(id=vertex, screen=wp.vec2(*press), depth=float((positions[vertex] - origin) @ direction))
    C.cloth.anchors.append(made.drag())
    C.mouse.particle = made  # the mouse holds that corner from this press on
    T._frames()
    _tap(EV_KEY.KEY_N)
    locked = [a for a in C.cloth.anchors if a is not made]
    assert sorted(a.id for a in locked) == _corners(cells)[1:], [a.id for a in locked]
    assert made.flags == C.AnchorFlag.ACTIVE, made.flags
    _held()
    T._release()
    T._frames()
    assert made not in C.cloth.anchors and len(C.cloth.anchors) == 3
    _tap(EV_KEY.KEY_N)
    assert sorted(a.id for a in C.cloth.anchors) == _corners(cells), "the freed corner is not locked"
    _held()
    _tap(EV_KEY.KEY_R)
    return "three locked beside a pointer's corner, the fourth once it is free"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resolution", type=int, default=100, help="cells along a side (default: 100)")
    cells = parser.parse_args().resolution
    _build(cells)
    print(f"NEDO_TEAR={C.nedoTear} NEDO_HEM={C.nedoHem} NEDO_SPHERE_ROOM={C.nedoSphereRoom}, {cells} cells")
    failed = 0
    for test in (test_lock, test_again, test_a_pointer_moves_one, test_presses_at_a_slant,
                 test_dragged_along_the_ground, test_a_pointer_has_a_corner):
        start = time.perf_counter()
        try:
            note = test(cells)
        except AssertionError as error:
            failed += 1
            print(f"FAIL {test.__name__}: {error}", flush=True)
        else:
            print(f"PASS {test.__name__} ({time.perf_counter() - start:.1f} s): {note}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
