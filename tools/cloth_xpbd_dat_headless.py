"""Run the cloth of examples/cloth_xpbd_dat.py with no display, through scripted gestures, and measure it.

The example's own objects (Camera, Sphere, Cloth with `Cloth.init_headless`) are stepped frame by frame as its
main loop does: the gesture of the frame (the same `Sphere.translate` / `rotate` / `resize` calls the 4- and
5-finger gestures make, and the pointer through `Cloth.drag_anchor` and `Particle.screen`), then
`cloth.pre_render()`, then `sphere.post_render()`. With `--module PATH` any other file with the same classes is
stepped instead (for example an importable copy of examples/cloth.py, for reference pictures).

Measured, and printed one row per frame (JSON):
- `ms`: wall time of `cloth.pre_render()` up to `wp.synchronize()` (the simulation of the frame);
- `cross`: (edge, triangle) pairs of the cloth that cross each other, by examples/nedo_warp/diagnostics.py
  (an exact geometric test of the positions alone, unrelated to the contact step), every `--check-every`
  frames and at the end;
- `in_ball`, `ball_depth`: vertices inside the sphere's solid (the part of the ball at or above `sphereCut`
  for a module that has it, the whole ball otherwise) by more than 0.1 mm, and the deepest [m];
- `under`, `y_min`: vertices below the ground (y < 0), and the lowest height [m];
- `strain`: largest edge length over rest length, and its 99th percentile (`p99`);
- `vmax`: the largest vertex speed of the frame [m/s];
- `hops`, `searches`: projections and pair searches of the contact step in the frame (when the module has them);
- in the spiral scenario, `turn`: how far the cloth near the sphere's axis turned in the frame, over the
  sphere's turn (the median over those vertices of their angle about the axis).

States are saved as .npz (positions, triangles, spheres, ground_y) that tools/cloth_snapshot.py draws.

Run (the shaderbang package's library must be built: make)::

    PYTHONPATH=<repository root> python tools/cloth_xpbd_dat_headless.py --scenario spiral [--resolution 200]
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")
sys.path.insert(0, EXAMPLES)

WIDTH, HEIGHT = 1920, 1080
TAN = math.tan(math.radians(40.0) / 2.0)  # the examples' gluPerspective(40, width / height, ...)


def load_module(path):
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def gpu_state():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


class Harness:
    def __init__(self, C, resolution, settings):
        import warp as wp
        self.wp, self.C = wp, C
        for name, value in settings.items():
            setattr(C, name, type(getattr(C, name))(value))
        C.ray_from_screen = self.ray_from_screen
        C.camera = self.camera = C.Camera()
        C.sphere = self.sphere = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        t0 = time.perf_counter()
        C.cloth = self.cloth = C.Cloth(y_offset=2.2, num_x=resolution, num_y=resolution, spacing=6.0 / resolution)
        self.cloth.init_headless()
        self.init_s = time.perf_counter() - t0
        from nedo_warp.model import ClothModel
        self.model = ClothModel(self.cloth.restPos.numpy(), self.cloth.hostTriIds)
        self.cut = getattr(C, "sphereCut", None)
        self.near = getattr(C, "nearPlane", 0.01)
        self.prev = self.cloth.hostPos.numpy().copy()
        self.pointer = None

    # ---- the pointer, as the examples' gluUnProject of the camera's view, with no GL
    def basis(self):
        cam = self.camera
        forward = np.array([cam.forward[0], cam.forward[1], cam.forward[2]], dtype=np.float64)
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, [cam.up[0], cam.up[1], cam.up[2]])
        side /= np.linalg.norm(side)
        up = np.cross(side, forward)
        return forward, side, up

    def ray_from_screen(self, screen_x, screen_y):
        wp = self.wp
        forward, side, up = self.basis()
        x = 2.0 * screen_x / WIDTH - 1.0
        y = 2.0 * (HEIGHT - screen_y - 1) / HEIGHT - 1.0
        direction = forward + x * TAN * (WIDTH / HEIGHT) * side + y * TAN * up
        origin = np.array([self.camera.pos[0], self.camera.pos[1], self.camera.pos[2]]) + self.near * direction
        return wp.vec3(*origin), wp.normalize(wp.vec3(*direction))

    def screen_of(self, point):
        forward, side, up = self.basis()
        d = np.asarray(point, dtype=np.float64) - np.array([self.camera.pos[0], self.camera.pos[1], self.camera.pos[2]])
        f = d @ forward
        x = (d @ side) / f / (TAN * WIDTH / HEIGHT)
        y = (d @ up) / f / TAN
        return (x + 1.0) * WIDTH / 2.0, HEIGHT - 1 - (y + 1.0) * HEIGHT / 2.0

    # ---- gestures (what the examples' Touchscreen does for 4 and 5 fingers, given its per-frame result)
    def move(self, dx, dy, dz):
        self.sphere.translate(self.wp.vec3(dx, dy, dz))

    def turn(self, angle, axis=(0.0, 1.0, 0.0)):
        self.sphere.rotate(self.wp.quat_from_axis_angle(self.wp.vec3(*axis), angle))

    def grow(self, dr):
        self.sphere.resize(dr)

    def press(self, x, y):
        self.pointer = self.cloth.drag_anchor(x, y)
        return self.pointer

    def drag(self, x, y):
        if self.pointer is not None:
            self.pointer.screen = self.wp.vec2(x, y)

    def release(self, lock=False):
        if self.pointer is not None:
            self.pointer.flags &= ~self.C.AnchorFlag.ACTIVE
            if lock:
                self.pointer.flags |= self.C.AnchorFlag.LOCKED
            self.pointer = None

    def lock_vertex(self, vid):
        """A locked anchor on a vertex, as a grab released with Ctrl leaves it."""
        C = self.C
        particle = C.Particle(id=int(vid), screen=self.wp.vec2(0.0, 0.0), mass=1.0, depth=0.0)
        particle.flags = C.AnchorFlag.LOCKED
        particle.drag()
        self.cloth.hostInvMass.numpy()[vid] = 0.0
        self.cloth.anchors.append(particle)

    # ---- one frame
    def frame(self):
        wp = self.wp
        start = time.perf_counter()
        self.cloth.pre_render()
        wp.synchronize()
        ms = 1e3 * (time.perf_counter() - start)
        self.sphere.post_render()
        return ms

    def measure(self, dt, check):
        x = self.cloth.hostPos.numpy().astype(np.float64)
        c = np.array([self.sphere.center[0], self.sphere.center[1], self.sphere.center[2]])
        R = float(self.sphere.radius)
        dist = np.linalg.norm(x - c, axis=1)
        depth = R - dist
        if self.cut is not None:
            depth = np.minimum(depth, x[:, 1] - self.cut)
        inside = depth > 1.0e-4
        ratios = self.model.edge_ratios(x)
        row = {"in_ball": int(inside.sum()), "ball_depth": round(float(max(depth.max(), 0.0)), 5),
               "under": int((x[:, 1] < 0.0).sum()), "y_min": round(float(x[:, 1].min()), 5),
               "strain": round(float(ratios.max()), 3), "p99": round(float(np.percentile(ratios, 99)), 4),
               "strain_at": np.round(x[self.model.edges[int(np.argmax(ratios))]].mean(0), 2).tolist(),
               "vmax": round(float(np.linalg.norm(x - self.prev, axis=1).max() / dt), 2),
               "nan": bool(not np.isfinite(x).all())}
        self.prev = x
        if check:
            from nedo_warp import diagnostics
            row["cross"] = int(diagnostics.count_intersections(x.astype(np.float32), self.model))
        counters = getattr(self.cloth, "hostCounters", None)
        if counters is not None:
            hc = counters.numpy()
            row["hops"], row["searches"] = int(hc[0]), int(hc[1])
        return row

    def save(self, path):
        x = self.cloth.hostPos.numpy()
        c = self.sphere.center
        np.savez(path, positions=x, triangles=self.cloth.hostTriIds,
                 spheres=np.array([[c[0], c[1], c[2], self.sphere.radius]]), ground_y=0.0,
                 cut=-1.0 if self.cut is None else self.cut)


# ------------------------------------------------------------------------------------------------ scenarios
# Each is a generator: it receives the harness, yields once per frame after making that frame's gesture, and
# may yield a label (a picture is saved for every label).

def clear_ball(h):
    """The sphere leaves (4 m along x in one frame, above the cloth's height), so that the cloth falls flat."""
    h.move(4.0, 0.0, 0.0)


def scenario_drop(h, frames=150):
    """The cloth dropped on the sphere (the examples' start), then rest."""
    for f in range(frames):
        yield "dropped" if f == frames - 1 else None


def scenario_rest(h):
    yield from scenario_drop(h, frames=300)


def pull(h, step_px, frames):
    for f in range(60):  # the drop
        yield None
    # grab the cloth where it hangs at the front of the sphere, and pull it toward the camera's right and up
    sx, sy = h.screen_of((0.0, 1.05, 0.55))
    if h.press(sx, sy) is None:
        sx, sy = h.screen_of((0.0, 1.5, 0.6))
        h.press(sx, sy)
    yield "grab"
    for f in range(frames):
        h.drag(sx + step_px * (f + 1), sy - 0.6 * step_px * (f + 1))
        yield None
    yield "pulled"
    h.release()
    for f in range(60):
        yield "after" if f == 59 else None


def scenario_pull_slow(h):
    yield from pull(h, 5.0, 60)


def scenario_pull_fast(h):
    yield from pull(h, 40.0, 12)


def through_hanging(h, speed):
    """Two corners of one edge locked where they start; the sphere, out of the way, then goes through the
    hanging cloth along z at its middle height."""
    n = int(round(math.sqrt(h.cloth.numParticles))) - 1
    h.lock_vertex(0)                     # (x, z) = (-3, -3)
    h.lock_vertex(n * (n + 1))           # (+3, -3)
    clear_ball(h)
    yield None
    for f in range(90):
        yield "hanging" if f == 89 else None
    # the sphere comes back on the far side of the curtain, then goes through it
    h.move(-4.0, -0.4, -4.6)            # centre (0, 1.1, -4.6)
    yield None
    distance = 3.0
    for f in range(int(round(distance / speed))):
        h.move(0.0, 0.0, speed)
        yield None
    yield "through"
    for f in range(45):
        yield "after" if f == 44 else None


def scenario_hanging_slow(h):
    yield from through_hanging(h, 0.02)


def scenario_hanging_fast(h):
    yield from through_hanging(h, 0.08)


def through_lying(h, speed):
    """The cloth falls flat on the ground; the sphere, pressed into it (centre 0.35 m up, so it is cut flat at
    the ground), goes across it along x."""
    clear_ball(h)
    yield None
    for f in range(60):
        yield "lying" if f == 59 else None
    h.move(-8.5, 0.0, 0.0)              # centre (-4.5, 1.5, 0): beside the cloth
    yield None
    for f in range(23):                 # down to 0.35, 5 cm a frame
        h.move(0.0, -0.05, 0.0)
        yield None
    distance = 9.0
    for f in range(int(round(distance / speed))):
        h.move(speed, 0.0, 0.0)
        yield "half" if abs((f + 1) * speed - 4.5) < 0.5 * speed else None
    yield "across"
    for f in range(23):
        h.move(0.0, 0.05, 0.0)
        yield None
    for f in range(30):
        yield "after" if f == 29 else None


def scenario_lying_slow(h):
    yield from through_lying(h, 0.02)


def scenario_lying_fast(h):
    yield from through_lying(h, 0.08)


def spiral(h, turns=4.0, rate=0.117, depth_center=0.25, resize=False, draped=False):
    """The spiral: the cloth falls flat on the ground; the sphere comes over its middle and is pressed down
    (4 fingers moving down at 30 px a frame: 6 cm a frame) until its centre is `depth_center` up; then 5 fingers
    turn it about the vertical by `rate` a frame (20 px a frame on a 1080 px display) for `turns` turns; then it
    is lifted back up. With `resize`, the pressed sphere grows to 0.8 m and back before it turns. With `draped`,
    the cloth is not laid flat first: it falls on the sphere as the examples start (61 frames), and the sphere is
    pressed down through it."""
    if draped:
        for f in range(61):
            yield None
    else:
        clear_ball(h)
        yield None
        for f in range(60):
            yield None
        h.move(-4.0, 0.0, 0.0)          # back over the middle, 1.5 m up (its bottom 1 m above the lying cloth)
        yield None
    yield "before"
    while h.sphere.center[1] + h.sphere.dc[1] > depth_center + 1e-6:
        h.move(0.0, max(-0.06, depth_center - (h.sphere.center[1] + h.sphere.dc[1])), 0.0)
        yield None
    for f in range(5):
        yield "pressed" if f == 4 else None
    if resize:
        for f in range(25):
            h.grow(0.012)
            yield None
        yield "grown"
        for f in range(25):
            h.grow(-0.012)
            yield None
        yield "shrunk"
    h.turning = True
    total = 0.0
    labels = {1.0: "turn1", 2.0: "turn2", 4.0: "turn4"}
    while total < turns * 2.0 * math.pi - 1e-9:
        a = min(rate, turns * 2.0 * math.pi - total)
        h.turn(a)
        total += a
        label = None
        for k, name in labels.items():
            if total >= k * 2.0 * math.pi - 1e-9 and total - a < k * 2.0 * math.pi - 1e-9:
                label = name
        yield label
    h.turning = False
    for f in range(5):
        yield None
    while h.sphere.center[1] + h.sphere.dc[1] < 1.5 - 1e-6:
        h.move(0.0, min(0.06, 1.5 - (h.sphere.center[1] + h.sphere.dc[1])), 0.0)
        yield None
    for f in range(30):
        yield "lifted" if f == 29 else None


def scenario_spiral(h):
    yield from spiral(h)


def scenario_spiral_draped(h):
    """Press and turn through the cloth draped on the sphere (as the examples start), and lift."""
    return spiral(h, draped=True)


def scenario_resize(h):
    yield from spiral(h, turns=1.0, resize=True)


SCENARIOS = {name[len("scenario_"):]: fn for name, fn in globals().items() if name.startswith("scenario_")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="drop",
                        help="the scripted gesture (default: drop)")
    parser.add_argument("--module", default=os.path.join(EXAMPLES, "cloth_xpbd_dat.py"),
                        help="the example file to step (default: examples/cloth_xpbd_dat.py)")
    parser.add_argument("--resolution", type=int, default=200,
                        help="cells along a side of the cloth, as the example's --resolution (default: 200)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="set a module constant before anything runs (numSubsteps, contactHops, ...)")
    parser.add_argument("--check-every", type=int, default=5,
                        help="count crossings every N frames and at the labelled frames (default: 5)")
    parser.add_argument("--out", default=None, help="folder for the states of the labelled frames")
    parser.add_argument("--tag", default="", help="prefix of the saved states' file names (default: none)")
    args = parser.parse_args()

    settings = dict(item.split("=", 1) for item in args.set)
    C = load_module(args.module)
    import warp as wp
    wp.config.quiet = True
    h = Harness(C, args.resolution, settings)
    h.turning = False
    dt = C.timeStep
    print(json.dumps({"module": os.path.basename(args.module), "scenario": args.scenario,
                      "resolution": args.resolution, "vertices": h.cloth.numParticles,
                      "substeps": C.numSubsteps, "iterations": C.numIterations,
                      "hops": getattr(C, "contactHops", None), "settings": settings,
                      "init_s": round(h.init_s, 1), "gpu_before": gpu_state()}), flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    rows = []
    angles = None
    gen = SCENARIOS[args.scenario](h)
    frame = 0
    for label in gen:
        # the turn of the cloth near the axis, against the sphere's own turn of the frame
        ball_turn = 0.0
        if h.turning:
            q = h.sphere.dq
            ball_turn = 2.0 * math.atan2(math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2), abs(q[3])) * (1 if q[1] >= 0 else -1)
        before = h.cloth.hostPos.numpy().astype(np.float64).copy() if h.turning else None
        c_before = np.array([h.sphere.center[0], h.sphere.center[2]])
        ms = h.frame()
        check = (frame + 1) % args.check_every == 0 or label is not None
        row = {"frame": frame, "ms": round(ms, 2), **h.measure(dt, check)}
        if h.turning:
            x = h.cloth.hostPos.numpy().astype(np.float64)
            rel0 = before[:, [0, 2]] - c_before
            rel1 = x[:, [0, 2]] - np.array([h.sphere.center[0], h.sphere.center[2]])
            near = (np.linalg.norm(rel0, axis=1) > 0.05) & (np.linalg.norm(rel0, axis=1) < 0.25) & (before[:, 1] < 0.05)
            if near.any():
                a0 = np.arctan2(rel0[near, 1], rel0[near, 0])
                a1 = np.arctan2(rel1[near, 1], rel1[near, 0])
                da = np.angle(np.exp(1j * (a0 - a1)))  # positive for a turn about +y (x toward -z)
                row["turn"] = round(float(np.median(da) / ball_turn), 3) if ball_turn else None
                row["near"] = int(near.sum())
        if label:
            row["label"] = label
            if args.out:
                path = os.path.join(args.out, f"{args.tag}{args.scenario}_{label}.npz")
                h.save(path)
        rows.append(row)
        print(json.dumps(row), flush=True)
        frame += 1

    ms = np.array([r["ms"] for r in rows[1:]])
    crosses = [r["cross"] for r in rows if "cross" in r]
    turns = [r["turn"] for r in rows if r.get("turn") is not None]
    summary = {"frames": len(rows), "ms_median": round(float(np.median(ms)), 2),
               "ms_p90": round(float(np.percentile(ms, 90)), 2), "ms_max": round(float(ms.max()), 2),
               "first_frame_ms": rows[0]["ms"], "cross_max": max(crosses), "cross_end": crosses[-1],
               "in_ball_max": max(r["in_ball"] for r in rows), "ball_depth_max": max(r["ball_depth"] for r in rows),
               "under_max": max(r["under"] for r in rows), "y_min": min(r["y_min"] for r in rows),
               "strain_max": max(r["strain"] for r in rows), "p99_max": max(r["p99"] for r in rows),
               "vmax": max(r["vmax"] for r in rows), "nan": any(r["nan"] for r in rows),
               "gpu_after": gpu_state()}
    if turns:
        summary["turn_median"] = round(float(np.median(turns)), 3)
        summary["turn_p10_p90"] = [round(float(np.percentile(turns, 10)), 3), round(float(np.percentile(turns, 90)), 3)]
    if "hops" in rows[-1]:
        summary["hops_median"] = float(np.median([r["hops"] for r in rows[1:]]))
        summary["searches_median"] = float(np.median([r["searches"] for r in rows[1:]]))
        summary["searches_max"] = max(r["searches"] for r in rows[1:])
    print(json.dumps({"summary": summary}), flush=True)
    return 1 if summary["nan"] or summary["cross_max"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
