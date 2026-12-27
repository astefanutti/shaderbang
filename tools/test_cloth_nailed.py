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
stays locked; a press near one that is in sight takes it, also at a slant; a corner that a pointer has is left to it.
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


def test_presses_at_a_slant(cells):
    """The sheet settled over the sphere and locked: a press within 4 cm of a corner's anchor takes the anchor from
    views 30 degrees above the ground and higher (lower, the cloth over the sphere can hide the far corners: the
    near ones then), and a press 15 cm beside it does not."""
    _tap(EV_KEY.KEY_R)
    T._frames(150)
    _tap(EV_KEY.KEY_N)
    T._frames(2)
    anchors = list(C.cloth.anchors)
    positions = C.cloth.hostPos.numpy().copy()
    near = sorted(anchors, key=lambda a: -positions[a.id][2])[:2]
    presses = 0
    for elevation in (10, 15, 20, 30, 45, 60, 80):
        angle = math.radians(elevation)
        _look((0.0, 11.0 * math.sin(angle), 11.0 * math.cos(angle)), (0.0, 0.0, 0.0))
        _, _, side, up = T._basis()
        for anchor in (anchors if elevation >= 30 else near):
            at = np.asarray(positions[anchor.id], dtype=np.float64)
            for off in (0.0 * up, 0.04 * up, -0.04 * up, 0.04 * side, -0.04 * side, 0.15 * side):
                count = len(C.cloth.anchors)
                got = C.cloth.drag_anchor(*T._screen(at + off))
                wide = bool(np.abs(off).max() > 0.1)
                assert (got is anchor) != wide, (f"from {elevation} degrees, a press {off.round(2)} m off the anchor "
                                                 f"of vertex {anchor.id} took {'it' if got is anchor else 'cloth'}")
                if got is anchor:  # as it was: locked, under no pointer
                    got.flags &= ~C.AnchorFlag.ACTIVE
                    got.pulling = True
                elif got is not None:
                    C.cloth.anchors.remove(got)
                assert len(C.cloth.anchors) == count
                presses += 1
    _look((0.0, 1.0, 5.0), (0.0, 1.0, 0.0))
    return f"{presses} presses"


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
                 test_a_pointer_has_a_corner):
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
