"""Scripted touch gestures on the cloth demo (examples/cloth_nedo.py) with no display, for the sphere's
press, move and turn: the hand's fingers go through the demo's own Touchscreen handler (its 4- and 5-finger
formulas, and its rule that a finger landing on cloth grabs it), and every frame is recorded.

Run from anywhere (the repository's shaderbang package needs its library built)::

    PYTHONPATH=<repository root> python <repository root>/tools/cloth_gesture.py SEQUENCE [options]

SEQUENCE is how cloth comes to lie under the sphere before the press; each starts with the demo's own start
(the cloth falls on the sphere, 61 frames):

    draped    the sphere is pressed straight down through the cloth hanging on it
    cleared   4 fingers slide the sphere out from under the cloth (along the camera's right, to x = 3.9 m), the
              cloth settles on the ground (45 frames), 4 fingers bring the sphere back over the middle at its
              height and press it down: the sphere is set down on cloth lying on the ground
    pulloff   1 finger grabs the hanging cloth beside the sphere and drags it off to the right, lets go, the cloth
              settles, 4 fingers bring the sphere over the cloth's middle at its height and press it down
    reset     4 fingers slide the sphere out to x = 3.9 m (as cleared), the R key resets the cloth (the demos'
              Keyboard: the cloth starts again flat 2.2 m up, the sphere stays where it is), the cloth falls flat on
              the ground (61 frames), 4 fingers bring the sphere back over the middle and press it down
    flat      control, not a gesture: the sphere is put 4 m aside before the first frame, the cloth falls flat,
              4 fingers bring the sphere back over the middle and press it down
    throw     none of the steps below: 30 frames after the fall, 4 fingers swipe along the camera's right (--flick px
              a frame for --flick-frames frames) and leave the screen a finger or two a frame, still moving (--lift),
              then --rest frames: with NEDO_SPHERE_MASS the sphere flies on under the cloth
    spin      as throw with 5 fingers: the sphere is spun about the camera's up axis and let go turning

The state where the sphere is out (cleared, reset) or the cloth was pulled off (pulloff) is labelled "out".
Then, in every sequence: hold 5 frames ("pressed"), the 4-finger move (--move px along the camera's right,
"moved"; 0 for none), hold 10, the 5-finger turn (--turns screen heights of sideways swipe, one turn each;
labels "turnq", "turn1", "turn2", "turn4", "turn8" as they are passed), hold 5, the 4-finger lift ("lifted"),
--rest frames of rest ("rest").

The hand: 4 or 5 fingertips in a hand's pattern (about 300 px across), landed together where every finger
lands off the cloth (on the sphere in front of it, or on empty background: the handler then counts it for the
sphere gestures), nearest to the sphere's image; a stroke is at most --stroke px long, then the hand lifts
for --gap frames and lands again (a screen is that big). Speeds are px per frame (--press-speed, --move-speed,
--turn-speed). In the handler, 4 fingers move the sphere 2 mm per px of their mean motion along the camera's
right and up, and 5 fingers turn it by 2 pi px / screen height about the camera's up axis (and about its right
axis for vertical motion): with the default camera (--pitch 0) the turn is about the vertical.

Records (one JSON line a frame, then a summary): the frame's simulation time (pre_render + synchronize), pair
searches, the sphere, the fingers counted, cloth under the ground (y < 0), inside the sphere's solid (deeper than
0.1 mm; a sphere cut flat at the module's `sphereCut` [m] unless its `sphereFlat` is false, or the module's own
`solid_depth(points)` [m, > 0 inside] when it has one), the longest edge over its rest length, the vertices under
the face (within the disc where the solid sphere comes within 5 mm of the ground, and lower than 5 mm) and
touching the sphere's lower half (within 5 mm of its surface, or in it), crossings (nedo_warp.diagnostics, every
--check-every frames and at each label); at each label the follow of the pressed cloth and of radius bands (the
median angle turned about the sphere's vertical axis over the sphere's turn, and the median slide in x and z since
the turn began; for the move, the median distance moved along the move over the sphere's), and the state for
pictures (--out: <tag><label>.npz, as tools/cloth_snapshot.py reads it). With --module, another example with the
same classes (examples/cloth_xpbd_dat.py) is driven the same way.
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
W, H = 1920, 1080
TAN = math.tan(math.radians(40.0) / 2.0)  # the demos' gluPerspective(40, width / height, ...)
# The hand: fingertip offsets from its centre [px], thumb first (4-finger gestures leave the thumb out).
HAND = np.array([(-150.0, 70.0), (-75.0, -45.0), (0.0, -75.0), (70.0, -55.0), (135.0, -10.0)])
BANDS = ((0.05, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.3))
NEAR = 0.005  # [m] "under the face" and "touching": within this of the ground / of the sphere's surface


def gpu():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def load(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def twist_y(q):
    """The angle of the rotation ``q`` about +y (its twist), in (-pi, pi]."""
    a = 2.0 * math.atan2(float(q[1]), float(q[3]))
    return math.atan2(math.sin(a), math.cos(a))


class Keys:
    """No key is down (the handler asks for Ctrl when a finger lifts off a grab)."""

    def down(self, *args, **kwargs):
        return False

    def pressed(self, *args, **kwargs):
        return False


class Rig:
    def __init__(self, C, a):
        import warp as wp
        self.wp, self.C, self.a = wp, C, a
        C.ray_from_screen = self.ray
        C.camera = self.cam = C.Camera()
        if a.pitch:
            self.cam.rotate(0.0, -a.pitch)  # raised about its target, looking down by --pitch
        C.sphere = self.sph = C.Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
        C.keyboard = Keys()
        t = time.perf_counter()
        C.cloth = self.cloth = C.Cloth(y_offset=2.2, num_x=a.resolution, num_y=a.resolution,
                                       spacing=6.0 / a.resolution)
        if hasattr(self.cloth, "prepare"):
            self.cloth.prepare()
        self.cloth.init_headless()
        wp.synchronize()
        self.init_s = time.perf_counter() - t
        self.ts = C.Touchscreen()
        self.ts.resolution = (W, H)
        self.ts.slots = [C.ParticleSlot() for _ in range(10)]
        self.fingers = []  # slots of the hand on the screen
        self.spacing = 6.0 / a.resolution
        self._mesh()
        self.cut = getattr(C, "sphereCut", None) if getattr(C, "sphereFlat", True) else None
        self.dt = getattr(C, "frameTime", None) or getattr(C, "timeStep", 1.0 / 30.0)
        self.searches_seen = self.searches_total()
        self.prev = self.x()
        self.angle = 0.0       # the sphere's turn about +y since the turn started (committed frames)
        self.commanded = 0.0   # the turn the fingers asked for since the turn started
        self.track = None
        self.move_start = None
        self.landed = []       # (frame, what each finger landed on)

    def _mesh(self):
        """The cloth's mesh, its model and its solver as they are now (a torn cloth changes them, see
        examples/cloth_nedo.py's Cloth._remesh): ``True`` when they changed since the last call."""
        changes = getattr(self.cloth, "meshChanges", 0)
        if getattr(self, "_changes", None) == changes:
            return False
        self._changes = changes
        self.tris = np.asarray(self.cloth.hostTriIds, dtype=np.int64).copy()
        from nedo_warp.model import ClothModel
        rest = self.cloth.restPos.numpy() if hasattr(self.cloth.restPos, "numpy") else np.asarray(self.cloth.restPos)
        self.model = ClothModel(np.asarray(rest, dtype=np.float32), self.tris.astype(np.int32))
        self.solver = getattr(getattr(self.cloth, "driver", None), "solver", None)
        return True

    def _follow_mesh(self):
        """After a change of the mesh: the per-vertex records taken from the vertex each vertex comes from."""
        if not self._mesh():
            return
        origin = getattr(self.cloth, "lastOrigin", None)
        if origin is None or len(origin) != len(self.x()):
            origin = np.arange(len(self.x()))
        origin = np.minimum(origin, len(self.prev) - 1)  # a reset gives back the first vertices
        self.prev = self.prev[origin]
        if self.track is not None:
            for key in ("x0", "r0", "a", "cum", "r", "under", "touch", "over"):
                self.track[key] = self.track[key][origin]
        if self.move_start is not None:
            for key in ("x", "under", "touch", "over", "rho"):
                self.move_start[key] = self.move_start[key][origin]

    # ---------------------------------------------------------------- views and rays

    def basis(self):
        c = self.cam
        f = np.array([c.forward[0], c.forward[1], c.forward[2]], dtype=np.float64)
        f /= np.linalg.norm(f)
        s = np.cross(f, [c.up[0], c.up[1], c.up[2]])
        s /= np.linalg.norm(s)
        return f, s, np.cross(s, f)

    def ray_np(self, sx, sy):
        f, s, u = self.basis()
        x = 2.0 * sx / W - 1.0
        y = 2.0 * (H - sy - 1) / H - 1.0
        d = f + x * TAN * (W / H) * s + y * TAN * u
        o = np.array([self.cam.pos[0], self.cam.pos[1], self.cam.pos[2]]) + getattr(self.C, "nearPlane", 0.01) * d
        return o, d / np.linalg.norm(d)

    def ray(self, sx, sy):
        """The demos' pointer ray (gluUnProject of the camera's view), worked out from the camera with no GL."""
        o, d = self.ray_np(sx, sy)
        return self.wp.vec3(*o), self.wp.vec3(*d)

    def project(self, p):
        """Screen position of the world points ``p`` [k, 3] (and whether each is in front of the camera)."""
        f, s, u = self.basis()
        rel = np.asarray(p, dtype=np.float64) - np.array([self.cam.pos[0], self.cam.pos[1], self.cam.pos[2]])
        z = rel @ f
        zs = np.where(z > 1e-6, z, 1e-6)
        x = (rel @ s) / (zs * TAN * (W / H))
        y = (rel @ u) / (zs * TAN)
        return np.stack([(x + 1.0) * 0.5 * W, H - 1 - (y + 1.0) * 0.5 * H], axis=1), z > 1e-6

    def landing(self, points):
        """What a finger landing at each screen point meets, as the demos' drag_anchor decides it: 'cloth' (it
        grabs it), 'sphere' (the sphere is in front: no grab) or 'empty'. Locked anchors are not looked at."""
        x = self.x()
        screen, front = self.project(x)
        tri = self.tris
        lo = screen[tri].min(axis=1)
        hi = screen[tri].max(axis=1)
        behind = ~front[tri].all(axis=1)
        c = self.center()
        radius = float(self.sph.radius)
        finger_radius = getattr(self.C, "fingerRadius", None)
        out = []
        for sx, sy in points:
            o, d = self.ray_np(sx, sy)
            cand = np.nonzero(behind | ((lo[:, 0] <= sx + 1) & (hi[:, 0] >= sx - 1)
                                        & (lo[:, 1] <= sy + 1) & (hi[:, 1] >= sy - 1)))[0]
            t_cloth = math.inf
            if len(cand):
                a = x[tri[cand, 0]]
                e1 = x[tri[cand, 1]] - a
                e2 = x[tri[cand, 2]] - a
                h = np.cross(d, e2)
                det = np.einsum("ij,ij->i", e1, h)
                ok = np.abs(det) > 1e-12
                inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
                sv = o - a
                uu = np.einsum("ij,ij->i", sv, h) * inv
                q = np.cross(sv, e1)
                vv = (q @ d) * inv
                t = np.einsum("ij,ij->i", e2, q) * inv
                hit = ok & (uu >= 0) & (uu <= 1) & (vv >= 0) & (uu + vv <= 1) & (t > 1e-6)
                if hit.any():
                    t_cloth = float(t[hit].min())
            if not math.isfinite(t_cloth) and finger_radius:
                # cloth_nedo also grabs the frontmost particle within fingerRadius of a ray that hits no triangle
                rel = x - o
                tt = rel @ d
                perp2 = np.einsum("ij,ij->i", rel, rel) - tt * tt
                near = (tt > 0.0) & (perp2 < finger_radius * finger_radius)
                if near.any():
                    t_cloth = float(tt[near].min())
            m = o - c
            b = float(m @ d)
            disc = b * b - (float(m @ m) - radius * radius)
            t_sphere = -b - math.sqrt(disc) if disc >= 0.0 else math.inf
            if t_sphere > 0.0 and math.isfinite(t_sphere) and t_sphere < t_cloth:
                out.append("sphere")
            elif math.isfinite(t_cloth):
                out.append("cloth")
            else:
                out.append("empty")
        return out

    def find_landing(self, n, path, prefer):
        """A hand centre where all ``n`` fingers land off the cloth, and the stroke ``path`` [px] keeps them on the
        screen; the nearest to ``prefer`` [px] on a 40 px grid. None when there is none."""
        pattern = HAND if n == 5 else HAND[1:1 + n]
        lo = 10.0 - pattern.min(axis=0) - np.minimum(path, 0.0)
        hi = np.array([W - 10.0, H - 10.0]) - pattern.max(axis=0) - np.maximum(path, 0.0)
        if (lo > hi).any():
            return None
        xs = np.arange(lo[0], hi[0] + 1e-9, 40.0)
        ys = np.arange(lo[1], hi[1] + 1e-9, 40.0)
        if not len(xs) or not len(ys):
            return None
        grid = np.array([(x, y) for x in xs for y in ys])
        order = np.argsort(np.linalg.norm(grid - prefer, axis=1))
        for k in order[:400]:
            pts = grid[k] + pattern
            if all(w != "cloth" for w in self.landing(pts)):
                return grid[k]
        return None

    def find_cloth_point(self, prefer):
        """A screen point on cloth that is not behind the sphere, nearest to ``prefer``, on a 20 px grid."""
        grid = np.array([(x, y) for x in np.arange(20.0, W - 20.0, 20.0) for y in np.arange(20.0, H - 20.0, 20.0)])
        order = np.argsort(np.linalg.norm(grid - prefer, axis=1))
        for k in order[:600]:
            if self.landing([grid[k]])[0] == "cloth":
                return grid[k]
        return None

    # ---------------------------------------------------------------- the hand

    def land(self, n, centre, pattern=None):
        pattern = (HAND if n == 5 else HAND[1:1 + n]) if pattern is None else pattern
        pts = np.asarray(centre, dtype=np.float64) + pattern
        self.fingers = self.ts.slots[:n]
        for slot, (x, y) in zip(self.fingers, pts):
            slot.drag = True
            slot.touch = True
            slot.touchX, slot.touchY = float(x), float(y)
            slot.startX, slot.startY = float(x), float(y)
            slot._prevX, slot._prevY = float(x), float(y)
        return self.landing(pts)

    def move_fingers(self, dx, dy):
        for slot in self.fingers:
            slot.touchX += float(dx)
            slot.touchY += float(dy)

    def lift(self):
        for slot in self.fingers:
            slot.drag = False
            slot.startX = slot.startY = None
            slot.touchX = slot.touchY = None
            slot.prevX = slot.prevY = None
            slot._prevX = slot._prevY = None
            slot.deltaX = slot.deltaY = 0
        self.fingers = []

    def counted(self):
        """Fingers the handler counts this frame for the camera / sphere gestures (dragging, not on cloth)."""
        return sum(1 for s in self.ts.slots if s.drag and not s.touch and s.particle is None)

    def grabbing(self):
        return sum(1 for s in self.ts.slots if s.drag and s.particle is not None)

    # ---------------------------------------------------------------- a frame

    def searches_total(self):
        if self.solver is not None:
            return int(self.solver.detections.numpy()[0])
        return None

    def frame(self):
        """One frame as the demo's loop runs it: the touchscreen, the cloth, then the sphere commits its move. With
        NEDO_PACE the frames start 1/60 s apart by the clock that the cloth's pace reads, as on a 60 Hz display."""
        pace = getattr(self.cloth, "pace", None)
        if pace is not None:
            self.frames = getattr(self, "frames", 0) + 1
            pace.clock = lambda: self.frames / 60.0
        self.ts.pre_render()
        counted = self.counted()
        t = time.perf_counter()
        self.cloth.pre_render()
        self.wp.synchronize()
        ms = 1e3 * (time.perf_counter() - t)
        if pace is not None:
            self.cloth.post_render()
        self._follow_mesh()
        turned = twist_y(self.sph.dq)
        c0 = self.center()
        self.sph.post_render()
        self.ts.post_render()
        searches = None
        hc = getattr(self.cloth, "hostCounters", None)
        if self.solver is not None:
            total = self.searches_total()
            searches, self.searches_seen = total - self.searches_seen, total
        elif hc is not None:
            searches = int(hc.numpy()[1])
        if self.track is not None:
            self.angle += turned
        return ms, searches, counted, self.center() - c0

    def center(self):
        c = self.sph.center
        return np.array([c[0], c[1], c[2]], dtype=np.float64)

    def x(self):
        return self.cloth.hostPos.numpy().astype(np.float64)

    # ---------------------------------------------------------------- measures

    def sets(self, x):
        """Masks of the cloth under the sphere's face and touching its lower half."""
        c, R = self.center(), float(self.sph.radius)
        rho = np.linalg.norm(x[:, [0, 2]] - c[[0, 2]], axis=1)
        reach = R * R - (c[1] - NEAR) ** 2
        face = math.sqrt(reach) if reach > 0.0 else 0.0
        under = (rho < face) & (x[:, 1] < NEAR)
        dist = np.linalg.norm(x - c, axis=1) - R
        touch = (dist < NEAR) & (x[:, 1] < c[1])
        self.over = (dist < NEAR) & (x[:, 1] >= c[1])  # lying on the sphere's upper half
        return under, touch, face, rho

    def measure(self, count_crossings):
        x = self.x()
        c, R = self.center(), float(self.sph.radius)
        own = getattr(self.C, "solid_depth", None)
        if own is not None:
            depth = np.asarray(own(x), dtype=np.float64)
        else:
            depth = R - np.linalg.norm(x - c, axis=1)
            if self.cut is not None:
                depth = np.minimum(depth, x[:, 1] - self.cut)
        ratios = self.model.edge_ratios(x)
        v = np.linalg.norm(x - self.prev, axis=1) / self.dt
        self.prev = x
        under, touch, face, rho = self.sets(x)
        layer = math.pi * face * face / (self.spacing * self.spacing)
        row = {"c": [round(float(k), 4) for k in c], "R": round(R, 4),
               "under_face": int(under.sum()), "face_r": round(face, 4),
               "layers": round(float(under.sum()) / layer, 2) if layer > 0 else 0.0,
               "touch": int(touch.sum()), "over": int(self.over.sum()),
               "in_solid": int((depth > 1e-4).sum()), "depth": round(float(max(depth.max(), 0.0)), 5),
               "under_ground": int((x[:, 1] < 0.0).sum()), "ymin": round(float(x[:, 1].min()), 6),
               "edge": round(float(ratios.max()), 3), "n15": int((ratios > 1.5).sum()), "n2": int((ratios > 2.0).sum()),
               "p99": round(float(np.percentile(ratios, 99)), 4),
               "vmax": round(float(v.max()), 3), "moving": int((v > 0.05).sum()),
               "nan": bool(not np.isfinite(x).all())}
        if count_crossings:
            from nedo_warp import diagnostics
            row["cross"] = int(diagnostics.count_intersections(x.astype(np.float32), self.model))
        if self.track is not None:
            self.follow(x)
        return row

    def start_track(self):
        """Start following the turn: each vertex's angle about the sphere's vertical axis, and the pressed sets."""
        x = self.x()
        under, touch, face, rho = self.sets(x)
        rel = x[:, [0, 2]] - self.center()[[0, 2]]
        self.track = {"x0": x, "r0": np.linalg.norm(rel, axis=1), "a": np.arctan2(rel[:, 1], rel[:, 0]),
                      "cum": np.zeros(len(x)), "r": np.linalg.norm(rel, axis=1), "under": under, "touch": touch,
                      "over": self.over.copy()}
        self.angle = 0.0
        self.commanded = 0.0

    def follow(self, x):
        rel = x[:, [0, 2]] - self.center()[[0, 2]]
        a = np.arctan2(rel[:, 1], rel[:, 0])
        self.track["cum"] += np.angle(np.exp(1j * (a - self.track["a"])))
        self.track["a"] = a
        self.track["r"] = np.linalg.norm(rel, axis=1)

    def turn_report(self):
        t, ang = self.track, self.angle
        if abs(ang) < 1e-9:
            return None

        x = self.x()

        def part(m):
            if not m.any():
                return None
            f = -t["cum"][m] / ang
            drift = np.median(x[m][:, [0, 2]] - t["x0"][m][:, [0, 2]], axis=0)  # sideways slide since the turn began
            return {"n": int(m.sum()), "follow": round(float(np.median(f)), 3),
                    "drift_xz": [round(float(drift[0]), 4), round(float(drift[1]), 4)],
                    "follow_p10_p90": [round(float(np.percentile(f, 10)), 3), round(float(np.percentile(f, 90)), 3)],
                    "radius": round(float(np.median(t["r"][m] / np.maximum(t["r0"][m], 1e-9))), 3)}
        out = {"sphere_turns": round(ang / (2 * math.pi), 3),
               "commanded_turns": round(self.commanded / (2 * math.pi), 3),
               "under": part(t["under"]), "touch": part(t["touch"]), "over": part(t["over"]), "bands": []}
        for lo, hi in BANDS:
            m = (t["r0"] >= lo) & (t["r0"] < hi)
            p = part(m)
            if p:
                p["band"] = [lo, hi]
                p["r_med"] = round(float(np.median(t["r"][m])), 3)
                out["bands"].append(p)
        return out

    def start_move(self):
        x = self.x()
        under, touch, face, rho = self.sets(x)
        self.move_start = {"x": x, "c": self.center(), "under": under, "touch": touch, "over": self.over.copy(),
                           "rho": rho}

    def move_report(self):
        m0 = self.move_start
        move = self.center() - m0["c"]
        dist = float(np.linalg.norm(move[[0, 2]]))
        if dist < 1e-6:
            return {"sphere_moved": 0.0}
        u = np.array([move[0], 0.0, move[2]]) / dist
        along = (self.x() - m0["x"]) @ u / dist

        def part(m):
            return None if not m.any() else {"n": int(m.sum()), "follow": round(float(np.median(along[m])), 3),
                                             "follow_p10_p90": [round(float(np.percentile(along[m], 10)), 3),
                                                                round(float(np.percentile(along[m], 90)), 3)]}
        out = {"sphere_moved": round(dist, 4), "sphere_dy": round(float(move[1]), 4),
               "under": part(m0["under"]), "touch": part(m0["touch"]), "over": part(m0["over"]), "bands": []}
        for lo, hi in BANDS:
            p = part((m0["rho"] >= lo) & (m0["rho"] < hi))
            if p:
                p["band"] = [lo, hi]
                out["bands"].append(p)
        return out

    def save(self, path, solver_state=False):
        c = self.center()
        extra = {}
        if solver_state and self.solver is not None:
            for k in ("velocity", "previous_velocity", "last_gradient", "last_update", "log_scale"):
                extra[k] = getattr(self.solver, k).numpy()
        np.savez(path, positions=self.cloth.hostPos.numpy(), triangles=self.tris,
                 spheres=np.array([[c[0], c[1], c[2], self.sph.radius]]), ground_y=0.0,
                 cut=-1.0 if self.cut is None else self.cut, **extra)


# -------------------------------------------------------------------- gestures (generators: one yield a frame)


def stroke_drag(h, n, total, speed, phase, a, prefer=None, done=None):
    """Drag ``n`` fingers by ``total`` px [dx, dy] at ``speed`` px a frame, in strokes of at most --stroke px:
    land (a frame the handler does not count), move, lift, --gap frames without fingers. ``done()`` ends it."""
    remaining = np.asarray(total, dtype=np.float64)
    while np.linalg.norm(remaining) > 1e-6:
        length = min(float(np.linalg.norm(remaining)), a.stroke)
        u = remaining / np.linalg.norm(remaining)
        if prefer is None:
            sc, front = h.project(h.center()[None, :])
            target = sc[0] if front[0] else np.array([W / 2, H / 2])
        else:
            target = np.asarray(prefer, dtype=np.float64)
        centre = h.find_landing(n, u * length, target)
        while centre is None and length > 160.0:  # no room for the whole stroke: a shorter one
            length *= 0.5
            centre = h.find_landing(n, u * length, target)
        if centre is None:
            raise RuntimeError(f"{phase}: no place for {n} fingers off the cloth on the screen")
        what = h.land(n, centre)
        h.landed.append((phase, n, [round(float(k), 1) for k in centre], what))
        yield phase, None
        moved = 0.0
        while moved < length - 1e-9:
            step = min(speed, length - moved)
            h.move_fingers(*(u * step))
            moved += step
            if n >= 5:
                h.commanded += 2.0 * math.pi * float(u[0] * step) / H
            yield phase, None
            if done is not None and done():
                break
        h.lift()
        remaining = remaining - u * moved
        if done is not None and done():
            return
        for _ in range(a.gap):
            yield phase, None


def hold(phase, frames, label=None):
    for k in range(frames):
        yield phase, (label if k == frames - 1 else None)


def to_x(h, target_x, speed, phase, a):
    """4 fingers along the camera's right until the sphere's centre is at ``target_x`` (within 5 mm), at most
    6 rounds (the demo can hold the sphere back)."""
    for _ in range(6):
        gap = target_x - float(h.center()[0])
        if abs(gap) < 0.005:
            return
        yield from stroke_drag(h, 4, (gap / 0.002, 0.0), speed, phase, a)


def lift_by_turns(h, counts, step, phase):
    """The hand leaves the screen as a hand does: ``counts`` fingers lift in each frame, the others going on by
    ``step`` px a frame (the handler then counts fewer fingers for a frame or two)."""
    for k in counts:
        leaving = h.fingers[:k]
        for slot in leaving:
            slot.drag = False
            slot.startX = slot.startY = None
            slot.touchX = slot.touchY = None
            slot.prevX = slot.prevY = None
            slot._prevX = slot._prevY = None
            slot.deltaX = slot.deltaY = 0
        h.fingers = h.fingers[k:]
        h.move_fingers(*step)
        yield phase, None
    h.lift()


def fling(h, a):
    """throw, spin: the demo's start (61 frames), 30 more, then 4 (throw) or 5 (spin) fingers land off the cloth,
    swipe along the camera's right at --flick px a frame for --flick-frames frames and leave the screen still moving
    (--lift: how many fingers lift in each frame, or "all" at once), and --rest frames follow."""
    n = 4 if a.sequence == "throw" else 5
    yield from hold("fall", 61)
    yield from hold("still", 30, "before")
    step = np.array([a.flick, 0.0])
    sc, front = h.project(h.center()[None, :])
    centre = h.find_landing(n, step * (a.flick_frames + 3), sc[0] if front[0] else np.array([W / 2, H / 2]))
    if centre is None:
        raise RuntimeError(f"{a.sequence}: no place for {n} fingers off the cloth on the screen")
    h.landed.append((a.sequence, n, [round(float(k), 1) for k in centre], h.land(n, centre)))
    yield a.sequence, None
    if n >= 5:
        h.start_track()
    for _ in range(a.flick_frames):
        h.move_fingers(*step)
        if n >= 5:
            h.commanded += 2.0 * math.pi * a.flick / H
        yield a.sequence, None
    lift = a.lift or ("1,1,2" if n == 4 else "1,2,2")
    counts = [n] if lift == "all" else [int(k) for k in lift.split(",")]
    yield from lift_by_turns(h, counts, step, "release")
    yield from hold("free", a.rest, "rest")


FLINGS = ("throw", "spin")


def sequence(h, a):
    wp = h.wp
    if a.sequence in FLINGS:
        yield from fling(h, a)
        return
    if a.sequence == "flat":
        h.sph.center = wp.vec3(4.0, 1.5, 0.0)  # set up before the first frame (not a gesture)
    yield from hold("fall", 61)
    if a.sequence == "cleared":
        yield from to_x(h, 3.9, a.clear_speed, "clear", a)
        yield from hold("settle", 45, "out")
        yield from to_x(h, 0.0, a.move_speed, "return", a)
    elif a.sequence == "reset":
        yield from to_x(h, 3.9, a.clear_speed, "clear", a)
        yield from hold("aside", 5, "out")
        wp.synchronize_stream()  # the demos' R key
        h.cloth.reset()
        h._follow_mesh()  # a torn cloth is whole again
        h.prev = h.x()
        yield from hold("refall", 61)
        yield from to_x(h, 0.0, a.move_speed, "return", a)
    elif a.sequence == "flat":
        yield from hold("settle", 15)
        yield from to_x(h, 0.0, a.move_speed, "return", a)
    elif a.sequence == "pulloff":
        sc, _ = h.project(h.center()[None, :])
        point = h.find_cloth_point(sc[0] + np.array([260.0, 120.0]))
        if point is None:
            raise RuntimeError("pulloff: no cloth on the screen")
        what = h.land(1, point, pattern=np.zeros((1, 2)))
        h.landed.append(("pull", 1, [round(float(k), 1) for k in point], what))
        yield "pull", None
        u = np.array(a.pull_dir, dtype=np.float64)
        u /= np.linalg.norm(u)
        for _ in range(int(a.pull / a.move_speed)):
            h.move_fingers(*(a.move_speed * u))
            yield "pull", None
        h.lift()
        yield from hold("settle", 45, "out")
        x = h.x()
        low = x[:, 1] < 0.1
        middle = float(np.median(x[low, 0])) if low.any() else 0.0
        yield from to_x(h, middle, a.move_speed, "return", a)
    yield from hold("lying", 5, "before")
    # the press: 4 fingers down the screen
    yield from stroke_drag(h, 4, (0.0, a.press), a.press_speed, "press", a)
    yield from hold("hold", 5, "pressed")
    if a.move:
        h.start_move()
        yield from stroke_drag(h, 4, (a.move, 0.0), a.move_speed, "move", a)
        yield from hold("hold_move", 10, "moved")
    h.start_track()
    marks = [(0.25, "turnq"), (1.0, "turn1"), (2.0, "turn2"), (4.0, "turn4"), (8.0, "turn8")]
    total = a.turns * H
    sent = 0.0
    while sent < total - 1e-6:
        chunk = min(a.stroke, total - sent)
        for phase, label in stroke_drag(h, 5, (chunk, 0.0), a.turn_speed, "turn", a):
            due = None
            while marks and h.commanded >= marks[0][0] * 2.0 * math.pi - 1e-6:
                due = marks.pop(0)[1]
            yield phase, due
        sent += chunk
    yield from hold("hold2", 5)
    yield from stroke_drag(h, 4, (0.0, -a.press), a.press_speed, "lift", a)
    yield "lift", "lifted"
    yield from hold("rest", a.rest, "rest")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("sequence", choices=("draped", "cleared", "reset", "pulloff", "flat") + FLINGS)
    p.add_argument("--module", default=os.path.join(os.path.dirname(HERE), "examples", "cloth_nedo.py"),
                   help="the example to drive (default: examples/cloth_nedo.py next to this tools folder)")
    p.add_argument("--resolution", type=int, default=200, help="cells along a side of the cloth (default: 200)")
    p.add_argument("--pitch", type=float, default=0.0,
                   help="camera raised about its target by this angle [rad] (default: 0, the demo's view)")
    p.add_argument("--press", type=float, default=625.0, help="px of the 4-finger press and lift (default: 625)")
    p.add_argument("--move", type=float, default=250.0, help="px of the 4-finger move after the press (default: 250)")
    p.add_argument("--turns", type=float, default=4.0, help="screen heights of 5-finger swipe (default: 4)")
    p.add_argument("--press-speed", type=float, default=30.0, help="px a frame (default: 30)")
    p.add_argument("--move-speed", type=float, default=30.0, help="px a frame (default: 30)")
    p.add_argument("--turn-speed", type=float, default=20.0, help="px a frame (default: 20)")
    p.add_argument("--clear-speed", type=float, default=30.0,
                   help="px a frame of the slide out of cleared and reset (default: 30)")
    p.add_argument("--pull", type=float, default=900.0, help="px of the 1-finger pull of pulloff (default: 900)")
    p.add_argument("--pull-dir", type=float, nargs=2, default=(1.0, 0.15),
                   help="screen direction of the pull [px, px] (default: 1 0.15, right and a little down)")
    p.add_argument("--stroke", type=float, default=700.0, help="longest stroke before the hand lands again [px]")
    p.add_argument("--gap", type=int, default=2, help="frames between two strokes (default: 2)")
    p.add_argument("--rest", type=int, default=60, help="frames after the lift (default: 60)")
    p.add_argument("--check-every", type=int, default=10, help="count crossings every N frames (default: 10)")
    p.add_argument("--out", default=None, help="folder for the states at the labels")
    p.add_argument("--tag", default="", help="prefix of the state files")
    p.add_argument("--path", action="append", default=[], help="a folder to put on sys.path (for nedo_warp)")
    p.add_argument("--flick", type=float, default=60.0, help="px a frame of the swipe of throw and spin (default: 60)")
    p.add_argument("--flick-frames", type=int, default=8, help="frames of the swipe of throw and spin (default: 8)")
    p.add_argument("--lift", default=None,
                   help="fingers that leave the screen in each frame after the swipe of throw and spin, or all "
                        "(default: 1,1,2 for throw's 4, 1,2,2 for spin's 5)")
    a = p.parse_args()
    for folder in reversed(a.path):
        sys.path.insert(0, folder)

    C = load(a.module)
    import warp as wp
    g0 = gpu()
    h = Rig(C, a)
    print(json.dumps({"module": os.path.abspath(a.module), "sequence": a.sequence, "resolution": a.resolution,
                      "vertices": int(h.cloth.numParticles), "pitch": a.pitch, "press": a.press, "move": a.move,
                      "turns": a.turns, "speeds": [a.press_speed, a.move_speed, a.turn_speed], "stroke": a.stroke,
                      "init_s": round(h.init_s, 2), "gpu_before": g0, "cut": h.cut,
                      "room": getattr(C, "nedoSphereRoom", None),
                      "warp_cache": wp.config.kernel_cache_dir}), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    rows, labels = [], {}
    f = 0
    for phase, label in sequence(h, a):
        ms, searches, counted, moved = h.frame()
        check = (f + 1) % a.check_every == 0 or label is not None
        row = {"f": f, "ph": phase, "ms": round(ms, 3), "searches": searches, "fingers": counted,
               "grabs": h.grabbing(), "dc": [round(float(k), 4) for k in moved]}
        row.update(h.measure(check))
        if label:
            row["label"] = label
            info = {k: row.get(k) for k in ("c", "under_face", "layers", "touch", "over", "in_solid", "depth",
                                            "under_ground", "ymin", "edge", "n15", "n2", "moving", "cross")}
            if h.track is not None:
                info["turn"] = h.turn_report()
            if h.move_start is not None:
                info["move"] = h.move_report()
            labels[label] = info
            row["at_label"] = info
            if a.out:
                h.save(os.path.join(a.out, f"{a.tag}{label}.npz"), solver_state=(label == "before"))
        rows.append(row)
        print(json.dumps(row), flush=True)
        f += 1

    phases = {}
    for r in rows[1:]:
        phases.setdefault(r["ph"], []).append(r)
    cr = [r["cross"] for r in rows if "cross" in r]
    summ = {"frames": len(rows), "gpu_after": gpu(), "landed": h.landed,
            "phases": {k: {"n": len(v), "ms_median": round(float(np.median([r["ms"] for r in v])), 2),
                           "ms_p90": round(float(np.percentile([r["ms"] for r in v], 90)), 2),
                           "ms_max": round(float(max(r["ms"] for r in v)), 2),
                           "searches_median": (float(np.median([r["searches"] for r in v]))
                                               if v[0]["searches"] is not None else None),
                           "edge_max": max(r["edge"] for r in v), "in_solid_max": max(r["in_solid"] for r in v),
                           "depth_max": max(r["depth"] for r in v),
                           "under_ground_max": max(r["under_ground"] for r in v),
                           "under_face_max": max(r["under_face"] for r in v)}
                       for k, v in phases.items()},
            "cross_max": max(cr) if cr else None, "cross_end": cr[-1] if cr else None,
            "under_ground_max": max(r["under_ground"] for r in rows), "ymin": min(r["ymin"] for r in rows),
            "in_solid_max": max(r["in_solid"] for r in rows), "depth_max": max(r["depth"] for r in rows),
            "edge_max": max(r["edge"] for r in rows), "edge_end": rows[-1]["edge"], "n2_end": rows[-1]["n2"],
            "moving_end": rows[-1]["moving"], "nan": any(r["nan"] for r in rows),
            "grabs_max": max(r["grabs"] for r in rows),
            "sphere_end": rows[-1]["c"], "labels": labels}
    print(json.dumps({"summary": summ}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
