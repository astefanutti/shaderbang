"""Run the cloth demo (examples/cloth_nedo.py) with no display: its cloth, sphere and camera, built with
`Cloth.init_headless`, for a number of frames, with an optional scripted gesture. Prints the simulation time of
each frame, whether any position is NaN, and every few frames the number of (edge, triangle) pairs of the cloth
that cross (examples/nedo_warp/diagnostics.py; 0: the cloth does not pass through itself).

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> python <repository root>/tools/cloth_headless.py [--frames 150] [--drag] [--sphere]

--drag grabs the cloth where a pointer presses at the middle of a 1920 x 1080 screen, drags it up and to the
right for 30 frames and releases it (--lock: locks it there, as Ctrl does). --sphere then moves the sphere down
and to the left into the cloth for 20 frames. Exits with 1 when a position is NaN or the cloth crosses itself.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

import warp as wp  # noqa: E402

import cloth_nedo as C  # noqa: E402
from nedo_warp import diagnostics  # noqa: E402

WIDTH, HEIGHT = 1920, 1080
TAN = math.tan(math.radians(40.0) / 2.0)  # the demo's gluPerspective(40, width / height, ...)


def ray_from_screen(screen_x, screen_y):
    """The demo's pointer ray (gluUnProject of the camera's view), worked out from the camera with no GL."""
    camera = C.camera
    forward = np.array([camera.forward[0], camera.forward[1], camera.forward[2]], dtype=np.float64)
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, [camera.up[0], camera.up[1], camera.up[2]])
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    x = 2.0 * screen_x / WIDTH - 1.0
    y = 2.0 * (HEIGHT - screen_y - 1) / HEIGHT - 1.0
    direction = forward + x * TAN * (WIDTH / HEIGHT) * side + y * TAN * up
    origin = np.array([camera.pos[0], camera.pos[1], camera.pos[2]]) + C.nearPlane * direction  # the near plane
    return wp.vec3(*origin), wp.normalize(wp.vec3(*direction))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=int, default=150, help="frames to run (default: 150)")
    parser.add_argument("--resolution", type=int, default=200, help="cells along each side of the cloth (default: 200)")
    parser.add_argument("--drag", action="store_true", help="drag the cloth with a pointer from frame --at")
    parser.add_argument("--lock", action="store_true", help="lock the dragged cloth where it is released")
    parser.add_argument("--sphere", action="store_true", help="move the sphere into the cloth after the drag")
    parser.add_argument("--at", type=int, default=40, help="frame the gestures start at (default: 40)")
    parser.add_argument("--every", type=int, default=10, help="count crossings every N frames (default: 10)")
    args = parser.parse_args()
    if args.frames < 1 or args.every < 1 or args.resolution < 1:
        parser.error("--frames, --every and --resolution must be at least 1")

    # The demo's objects, as its main block makes them (GL-free: no Scene, Ground or input devices).
    C.ray_from_screen = ray_from_screen
    C.camera = C.Camera()
    C.sphere = sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    C.cloth = cloth = C.Cloth(y_offset=2.2, num_x=args.resolution, num_y=args.resolution,
                              spacing=6.0 / args.resolution)
    cloth.init_headless()

    drag_end = args.at + 30 if args.drag else args.at
    sphere_end = drag_end + 20 if args.sphere else drag_end
    grab = None
    times, crossings, nan = [], [], False
    print("frame      ms  nan  crossings  gesture")
    for frame in range(args.frames):
        gesture = ""
        # The pointer, as the demo's Mouse does it before the cloth's pre_render.
        if args.drag and frame == args.at:
            grab = cloth.drag_anchor(WIDTH // 2, HEIGHT // 2)
            gesture = f"press: vertex {grab.id}, patch of {len(grab.group) + 1}" if grab else "press: no cloth hit"
        elif grab is not None and frame < drag_end:
            grab.screen = wp.vec2(WIDTH // 2 + 10 * (frame - args.at), HEIGHT // 2 - 8 * (frame - args.at))
            gesture = "drag"
        elif grab is not None:
            grab.flags &= ~C.AnchorFlag.ACTIVE
            if args.lock:
                grab.flags |= C.AnchorFlag.LOCKED
            grab = None
            gesture = "release" + (" (locked)" if args.lock else "")
        if args.sphere and drag_end <= frame < sphere_end:
            sphere.translate(wp.vec3(-0.06, -0.04, 0.0))
            gesture = (gesture + ", " if gesture else "") + "sphere"

        start = time.perf_counter()
        cloth.pre_render()
        wp.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
        sphere.post_render()  # commits the sphere's move of the frame, as in the demo

        positions = cloth.hostPos.numpy()
        bad = bool(np.isnan(positions).any())
        nan |= bad
        count = ""
        if (frame + 1) % args.every == 0 or frame == args.frames - 1:
            crossings.append(diagnostics.count_intersections(positions, cloth.driver.model))
            count = str(crossings[-1])
        print(f"{frame:5d} {times[-1]:7.1f}  {'NaN' if bad else '-':>3}  {count:>9}  {gesture}", flush=True)

    steady = np.array(times[1:]) if len(times) > 1 else np.array(times)  # the first frame compiles the kernels
    print(f"frames {args.frames}: {np.median(steady):.1f} ms median, {np.percentile(steady, 90):.1f} ms 90th "
          f"percentile, {steady.max():.1f} ms most (first frame {times[0]:.0f} ms); NaN {'yes' if nan else 'no'}; "
          f"crossings at most {max(crossings)}; sphere at ({sphere.center[0]:.3f}, {sphere.center[1]:.3f}, "
          f"{sphere.center[2]:.3f}), radius {sphere.radius:.3f}")
    return 1 if nan or max(crossings) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
