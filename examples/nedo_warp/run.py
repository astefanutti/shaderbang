# SPDX-License-Identifier: Apache-2.0
"""Run a test scene of the NeDO solver without a display, with timings, checks and snapshots.

    cd examples
    python -m nedo_warp.run sheets --seconds 5 --snapshots /tmp/out
    python -m nedo_warp.run drape --resolution 401 --dt 1/60 --iterations 6 --seconds 4

Every ``--report`` frames it prints the median and the largest time of a frame's simulation in that
window (a CUDA graph replay, waited for), the gradient root mean square, the step scales, the pair counts, the
number of detections, the edge strains and the number of self-intersections; at the end, the times over the
whole run.
"""

import argparse
import os
import sys
import time

import numpy as np
import warp as wp

from . import diagnostics
from .model import ClothModel
from .scenes import SCENES
from .solver import NedoSolver
from .weights import load_nedw

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "nedo_2026-12-05.nedw")


def _snapshot_module():
    tools = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import cloth_snapshot
    return cloth_snapshot


FRAME_DT = 1.0 / 30.0
"""Time of a frame [s]."""
MOST_STEPS = 500
"""Most time steps in a frame: they are recorded in one graph (500 took a minute to record, 1000 crashed)."""


class Runner:
    """A scene, its solver, and the per-frame driving of colliders and pin targets."""

    def __init__(self, scene, *, weights=DEFAULT_WEIGHTS, frame_dt=FRAME_DT, device="cuda:0"):
        self.scene = scene
        self.frame_dt = frame_dt
        self.steps = max(round(frame_dt / scene.config.dt), 1)
        scene.config.dt = frame_dt / self.steps
        self.model = ClothModel(scene.positions, scene.triangles, scene.material, device=device)
        tensors, _ = load_nedw(weights)
        self.solver = NedoSolver(self.model, tensors, scene.config, max_steps=self.steps)
        self.time = 0.0
        self.frame = 0
        if len(scene.pinned):
            free = np.ones(self.model.vertex_count, dtype=np.int32)
            free[scene.pinned] = 0
            self.solver.free.assign(free)
        self._targets = scene.positions.copy()

    def _write_targets(self, array, when):
        if len(self.scene.pinned):
            self._targets[self.scene.pinned] = self.scene.targets(when)
            array.assign(self._targets)

    def advance(self):
        """One frame. Returns the wall time of the simulation in milliseconds."""
        solver, scene, dt = self.solver, self.scene, self.scene.config.dt
        for s in range(self.steps):
            solver.set_colliders(scene.colliders(self.time + s * dt, self.time + (s + 1) * dt), s)
        self._write_targets(solver.target_start, self.time)
        self._write_targets(solver.target_end, self.time + self.frame_dt)
        if solver.broadphase is not None and int(solver.starved.numpy()[0]):
            solver.grow_pairs()  # the last frame ran out of room for its pairs and stood still: make room
        wp.synchronize_device(solver.device)
        start = time.perf_counter()
        solver.simulate(self.steps)
        wp.synchronize_device(solver.device)
        elapsed = (time.perf_counter() - start) * 1.0e3
        self.time += self.frame_dt
        self.frame += 1
        return elapsed

    def report(self) -> dict:
        solver = self.solver
        out = solver.statistics()
        out["strain"] = diagnostics.strain_summary(solver.positions, self.model)
        out["intersections"] = diagnostics.count_intersections(solver.positions, self.model)
        positions = solver.positions.numpy()
        out["finite"] = bool(np.isfinite(positions).all())
        out["lowest"] = float(positions[:, 1].min())
        out["speed_max"] = float(np.linalg.norm(solver.velocity.numpy(), axis=1).max())
        return out

    def snapshot(self, path, **kwargs):
        scene = self.scene
        options = dict(eye=scene.eye, target=scene.look_at, spheres=scene.spheres(self.time),
                       ground_y=scene.ground, size=(960, 720))
        options.update(kwargs)
        _snapshot_module().render(path, self.solver.positions.numpy(), self.model.faces, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=sorted(SCENES))
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--dt", type=str, default="1/300", help="time step, for example 1/300")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--report", type=int, default=30, help="frames between two reports")
    parser.add_argument("--snapshots", default=None, help="directory for PNG snapshots at every report")
    parser.add_argument("--wire", action="store_true")
    parser.add_argument("--no-self-contact", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a field of SolverConfig, for example query_radius=0.018")
    args = parser.parse_args(argv)

    if args.report < 1:
        parser.error("--report: at least 1 frame")
    if not 0.5 < args.seconds / FRAME_DT < 1.0e9:  # rounded to whole frames
        parser.error(f"--seconds: more than half a frame ({0.5 * FRAME_DT:.4f} s), and under a billion frames")
    if args.iterations < 1:
        parser.error("--iterations: at least 1")
    try:
        above, ratio, below = args.dt.partition("/")
        dt = float(above) / float(below) if ratio else float(above)  # "1/" is no ratio: float("") raises
    except (ValueError, ZeroDivisionError, OverflowError):
        parser.error(f"--dt {args.dt}: a time step in seconds, as a number or a ratio of two, for example 1/300")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    options = {"dt": dt, "iterations": args.iterations}
    if args.resolution is not None:
        if args.resolution < 2:
            parser.error("--resolution: at least 2 vertices a side")
        options["resolution"] = args.resolution
    if args.layers is not None:
        if args.scene != "sheets":
            parser.error("--layers applies to the sheets scene only")
        if args.layers < 1:
            parser.error("--layers: at least one sheet")
        options["layers"] = args.layers
    scene = SCENES[args.scene](**options)
    if args.no_self_contact:
        scene.config.self_contact = False
    for item in args.set:
        name, value = item.split("=", 1)
        current = getattr(scene.config, name)
        setattr(scene.config, name, type(current)(value) if not isinstance(current, bool) else value == "1")
    # After --set, which can change them as well. A frame is a whole number of time steps.
    if not FRAME_DT / (MOST_STEPS + 0.5) < scene.config.dt <= FRAME_DT:
        parser.error(f"a time step of {scene.config.dt:g} s: between 1/{MOST_STEPS} of a frame and a frame "
                     f"({FRAME_DT:.4f} s), for example --dt 1/300")
    if scene.config.iterations < 1:
        parser.error("at least 1 iteration")

    runner = Runner(scene, weights=args.weights)
    print(f"{args.scene}: {runner.model.vertex_count} vertices, {runner.model.face_count} triangles, "
          f"dt {scene.config.dt:.6f} s x {runner.steps} steps per frame, {scene.config.iterations} iterations")
    if args.snapshots:
        os.makedirs(args.snapshots, exist_ok=True)
    frames = round(args.seconds / runner.frame_dt)
    times = []
    for frame in range(frames):
        times.append(runner.advance())
        if (frame + 1) % args.report == 0 or frame + 1 == frames:
            r = runner.report()
            recent = np.array(times[-args.report:])
            pairs = (f"pairs vt {r['vt_pairs']} ee {r['ee_pairs']} " + ("INCOMPLETE " if r["incomplete"] else "")
                     if "vt_pairs" in r else "")
            print(f"frame {frame + 1:4d} t {runner.time:5.2f} s | sim {np.median(recent):6.2f} ms median, "
                  f"{recent.max():6.2f} max | rms {r['gradient_rms']:.2e} scale "
                  f"{np.exp(np.array(r['log_scale'])).round(6).tolist()} | {pairs}detections {r['detections']} | "
                  f"strain {r['strain']['min']:.3f}..{r['strain']['max']:.3f} "
                  f"(p99 {r['strain']['p99']:.3f}) | intersections {r['intersections']} | "
                  f"lowest {r['lowest']:.4f} speed {r['speed_max']:.2f} finite {r['finite']}")
            if args.snapshots:
                runner.snapshot(os.path.join(args.snapshots, f"{args.scene}_{frame + 1:04d}.png"), wire=args.wire)
    steady = np.array(times[1:]) if len(times) > 1 else np.array(times)
    print(f"simulation: median {np.median(steady):.2f} ms, mean {steady.mean():.2f} ms, max {steady.max():.2f} ms "
          f"per frame of {runner.frame_dt * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
