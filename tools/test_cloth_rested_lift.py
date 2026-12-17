"""Test of a grab of cloth that has lain still on the ground in the cloth demo (examples/cloth_nedo.py): the
pointer rises, and the patch must leave the ground with it.

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_rested_lift.py
    NEDO_START=gravity NEDO_STEPS=10 PYTHONPATH=... python .../tools/test_cloth_rested_lift.py
    NEDO_PULL_WAKE=0 PYTHONPATH=... python .../tools/test_cloth_rested_lift.py

The demo reads its configuration from the environment (its docstring, under Settings), and so does this test:
the first line of its output names the configuration it runs. What to expect:

- with the defaults (NEDO_PULL_WAKE=1) it passes, and with NEDO_START=gravity NEDO_STEPS=10 (the NeDO web demo's
  configuration);
- with NEDO_PULL_WAKE=0 alone it FAILS: the network's vertical step scale, one for the whole cloth, sinks to its
  floor on cloth at rest within 1 to 3 s of the landing, and the patch stays on the ground (2 mm up) under a
  pointer that rises (at most one gesture of the eight, one 1 s after the fall, lifts the cloth).

The cloth (`Cloth.init_headless`, 200 cells) falls flat from its rest shape, the sphere out of its way (the fall
is over by frame 60), and lies still 30 frames (1 s) and, from a new fall, 300 frames (10 s), with the solver's
history kept as in the demo (it clears it only on R): there is no ClothDriver.reset before the press. After each
rest, four gestures, each from a fall of its own: with the demo's camera, a finger moved 200 px straight up the
screen (10 px a frame), and the mouse held still for 30 frames and then moved 200 px (10 px a frame); with the
camera turned 45 degrees down, a finger moved 300 px (10 px a frame), and the mouse moved 300 px in one frame. The
demo's own Mouse, Touchscreen and Keyboard handlers run in the demo's frame order, with the pointer's ray of
tools/cloth_headless.py (the helpers of tools/test_cloth_grab.py). Each press is at the centre of a triangle.

Every gesture must give targets on the pointer's ray at the depth where the press hit the cloth (to 0.01 mm), and
bring the patch's lowest vertex within 5 cm of the target's height at some frame by 30 frames after the pointer
stopped (the lifted cloth swings: one frame alone is no measure); after the release, no edge of the cloth may
cross a triangle and no vertex may be under the ground. Every gesture is reported before the test fails.
Preconditions: the cloth within 10 cm of the ground and the patch within 5 cm of it at the press (with
NEDO_START=gravity the cloth lands in wrinkles 2 to 5 cm high).
"""

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import warp as wp  # noqa: E402

wp.config.log_level = wp.LOG_WARNING  # no banner: the first line of the output is the configuration
import test_cloth_grab as T  # noqa: E402  (its helpers, and examples/cloth_nedo.py as T.C)
from cloth_headless import HEIGHT, WIDTH, ray_from_screen  # noqa: E402
from nedo_warp import diagnostics  # noqa: E402

C = T.C
AWAY = wp.vec3(0.0, 1.5, -8.0)  # the sphere, behind the cloth
FALL = 60  # frames from the rest shape to cloth lying flat
RESTS = (30, 300)  # frames of rest after the fall
# (pointer, camera turned down by [rad], where the press takes the cloth (x, z), frames held still before the
# move, pixels a frame, pixels in all)
GESTURES = (("finger", 0.0, (-0.3, 1.5), 0, 10.0, 200.0),
            ("mouse", 0.0, (-0.3, 1.5), 30, 10.0, 200.0),
            ("finger", math.pi / 4, (-0.3, 0.3), 0, 10.0, 300.0),
            ("mouse", math.pi / 4, (-0.3, 0.3), 0, 300.0, 300.0))


def configuration():
    return (f"NEDO_START={C.nedoStart} NEDO_STEPS={C.nedoSteps} NEDO_PULL_WAKE={C.nedoPullWake} "
            f"NEDO_ITERATIONS={C.nedoIterations} NEDO_NETWORK={C.nedoNetwork} NEDO_DAMPING={C.nedoDamping}")


def _build():
    """The demo's objects as its main block makes them (no GL)."""
    C.ray_from_screen = ray_from_screen
    C.camera = C.Camera()
    C.sphere = C.Sphere(center=AWAY, radius=0.5)
    C.cloth = C.Cloth(y_offset=2.2, num_x=200, num_y=200, spacing=6.0 / 200)
    C.cloth.init_headless()
    C.keyboard, C.mouse, C.touchscreen = C.Keyboard(), C.Mouse(), C.Touchscreen()
    C.mouse.resolution = C.touchscreen.resolution = (WIDTH, HEIGHT)


def _fall(down, frames):
    """Nobody pressing, the camera turned `down` [rad], the sphere out of the way, the cloth back in its rest shape
    (as R does: the solver's history cleared) and `frames` frames run. Returns the positions."""
    cloth = C.cloth
    C.camera = C.Camera()
    C.camera.rotate(0.0, -down)
    C.sphere = C.Sphere(center=AWAY, radius=0.5)
    C.state = C.State.RUN
    for k in range(len(C.keyboard.buffer)):
        C.keyboard.buffer[k] = 0
    C.mouse.particle, C.mouse.button, C.mouse.click, C.mouse.drag = None, None, False, False
    C.mouse.deltaX = C.mouse.deltaY = C.mouse.deltaW = 0
    C.mouse.mouseX, C.mouse.mouseY = WIDTH // 2, HEIGHT // 2
    C.touchscreen.slots = [C.ParticleSlot() for _ in range(10)]
    cloth.anchors[:] = []
    cloth.hostInvMass.numpy()[:] = 1.0
    cloth.reset()
    return T._frames(frames)


def _gesture(rest, pointer, down, xz, wait, speed, rise):
    """One gesture after a fall and `rest` frames of rest. Returns its report and whether it lifted the cloth."""
    cloth = C.cloth
    before = _fall(down, FALL + rest)
    assert before[:, 1].max() < 0.1, f"the cloth has not come down: up to {before[:, 1].max():.3f} m"
    centres = before[cloth.hostTriIds].mean(axis=1)
    point = centres[np.argmin(np.linalg.norm(centres[:, [0, 2]] - xz, axis=1))]
    press = T._screen(point)
    assert 0.0 < press[0] < WIDTH and rise < press[1] < HEIGHT, f"the press point is off the screen: {press}"
    stop = wait + math.ceil(rise / speed)  # the frame the pointer stops at
    if pointer == "finger":
        T._touch(0, *press)
    else:
        T._press(*press)
    T._frames()
    grab = C.touchscreen.slots[0].particle if pointer == "finger" else C.mouse.particle
    assert grab is not None, f"the {pointer} grabbed nothing"
    assert cloth._pickFace.numpy()[0] >= 0, f"the {pointer}'s press hit no triangle"
    depth = float(cloth._pickDist.numpy()[0])  # where the press's ray hit the cloth
    ids = T._patch(grab)
    assert before[ids, 1].max() < 0.05, f"the patch is not on the ground: up to {before[ids, 1].max():.3f} m"
    off, lows = [], []
    for k in range(1, stop + 31):
        moved_to = (press[0], press[1] - min(speed * max(k - wait, 0), rise))
        if pointer == "finger":
            T._slide(0, *moved_to)
        else:
            T._move(*moved_to)
        after = T._frames()
        pull = T._pull(grab)
        origin, direction = T._ray(moved_to)
        want = origin + direction * depth
        off.append(math.inf if pull is None else T._mm(pull[0], want))
        lows.append(float(after[ids, 1].min()))
    if pointer == "finger":
        T._lift(0)
    else:
        T._release()
    released = T._frames()
    crossings = diagnostics.count_intersections(released, cloth.driver.model)
    under = int((released[:, 1] < 0.0).sum())
    lifted = next((k + 1 for k, h in enumerate(lows) if h > want[1] - 0.05), None)
    report = (f"{rest / 30.0:.0f} s at rest, {pointer}, camera {math.degrees(down):.0f} degrees down, {wait} frames "
              f"still, {rise:.0f} px at {speed:.0f} px a frame: targets off by up to {max(off):.3f} mm (inf: no pull); "
              f"the target {want[1]:.3f} m above the ground; the patch's lowest vertex "
              + (f"first within 5 cm of it at frame {lifted} (the pointer stops at frame {stop})" if lifted
                 else "never within 5 cm of it")
              + f", {want[1] - lows[-1]:.3f} m under it at the end; after the release {crossings} crossings, "
              f"{under} vertices under the ground")
    ok = max(off) < 0.01 and lifted is not None and crossings == 0 and under == 0
    return report, ok


def main():
    print(f"configuration: {configuration()}", flush=True)
    start = time.perf_counter()
    _build()
    missed, count = [], 0
    for rest in RESTS:
        for gesture in GESTURES:
            try:
                report, ok = _gesture(rest, *gesture)
            except AssertionError as error:
                pointer, down = gesture[:2]
                report, ok = (f"{rest / 30.0:.0f} s at rest, {pointer}, camera {math.degrees(down):.0f} degrees "
                              f"down: {error}"), False  # the next gesture starts from a fall of its own
            count += 1
            print(("ok     " if ok else "MISSED ") + report, flush=True)
            if not ok:
                missed.append(report)
    seconds = time.perf_counter() - start
    if missed:
        print(f"FAIL test_a_grab_of_cloth_at_rest_lifts_it ({seconds:.1f} s): {len(missed)} of {count} gestures "
              f"missed")
        if C.nedoStart == "adaptive" and C.nedoPullWake == "0":
            print("(a failure is expected with NEDO_PULL_WAKE=0: cloth at rest then stays on the ground under a "
                  "grab; the test passes with the defaults and with NEDO_START=gravity NEDO_STEPS=10)")
        return 1
    print(f"PASS test_a_grab_of_cloth_at_rest_lifts_it ({seconds:.1f} s): {count} of {count} gestures lifted the cloth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
