"""Clip of a test scene of the NeDO port (``examples/nedo_warp/scenes.py``), without a display.

The scene is simulated as ``python -m nedo_warp.run`` does it (``Runner``: one CUDA graph a frame, 30 frames
a second), every frame is drawn by the ray caster of ``tools/cloth_snapshot.py`` as in the demo's clips (the
side of the cloth that faces up at the start blue, the other side orange, grey spheres, a checkered ground),
and ``ffmpeg`` joins the frames into an mp4 that plays in real time. Each frame says the time, what the scene
is doing, the damping preset, and the most self-intersections (an edge of the cloth through one of its
triangles) found at once so far, counted on every 5th frame. At the end it prints the simulation time of a
frame (wall time of the GPU: indicative when other programs use it).

Scenes:

``sheets``
    square sheets 1.1 m wide fall on a sphere 0.2 m in radius that rests on the ground and turns once
    about the vertical. By default as the NeDO web demo has it: 3 sheets of 31 x 31 vertices, 8 mm apart, the
    sphere turning between 1 s and 3 s, 5 iterations a time step, the demo's "low" damping. With
    ``--release`` as the NeDO release has it (``examples/configs/sphere.yaml``): 5 sheets of 51 x 51, each
    turned 18 degrees from the one under it, the sphere turning between 2 s and 4 s, 15 iterations, no
    damping.
``hanging``
    a sheet 1 m wide (41 x 41 vertices) held by two corners; ``--sway`` moves the corners side to side.
    It starts flat at the height of the corners: without damping it swings up over them once or twice.
``drape``
    one large sheet falls on a sphere 0.5 m in radius above the ground: the layout of the interactive demo,
    6 m wide (``--side``), with ``--resolution`` vertices a side (401 by default; the demo runs 201).

Run it from the repository, with the Python that runs the demo (it needs ``warp``, ``numpy``, ``Pillow`` and,
to join the frames, ``ffmpeg``)::

    python tools/nedo_scene_clip.py sheets --out sheets_web.mp4
    python tools/nedo_scene_clip.py sheets --release --out sheets_release.mp4
    python tools/nedo_scene_clip.py hanging --sway 0.3 --damping low --out hanging.mp4
    python tools/nedo_scene_clip.py drape --resolution 201 --out drape.mp4
    python tools/nedo_scene_clip.py drape --resolution 201 --material edge_ke=0.03 --out drape_stiffer.mp4

The cloth: ``--material NAME=VALUE`` sets ``density`` [kg/m^2], ``tri_ke`` and ``tri_ka`` (stretching: the
membrane's mu and lambda [N/m]) or ``edge_ke`` (bending [N]); ``--damping`` one of the web demo's presets (as
``NEDO_DAMPING`` in ``examples/cloth_nedo.py``); ``--set NAME=VALUE`` any field of ``SolverConfig`` (as in
``run.py``). The camera: ``--eye``, ``--target``, ``--fov``, ``--size``; each scene has its own by default.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXAMPLES = os.path.join(ROOT, "examples")
FRAME_DT = 1.0 / 30.0
MOST_STEPS = 500  # time steps a frame that run.py records in one graph at most

# The web demo's damping presets for cloth, as rates (copied from ``nedoDampingPresets`` in examples/cloth_nedo.py):
# air drag [1/s], blend of a vertex's velocity toward its neighbours' [1/s], sleep speed [m/s], and the further
# decay [1/s] of the speeds under it.
DAMPING = {
    "off": (0.0, 0.0, 0.0, 0.0),
    "minimal": (0.4, -300.0 * math.log(1.0 - 0.025), 0.045, -300.0 * math.log(0.84)),
    "low": (0.9, -300.0 * math.log(1.0 - 0.045), 0.05, -300.0 * math.log(0.78)),
    "medium": (1.8, -300.0 * math.log(1.0 - 0.08), 0.055, -300.0 * math.log(0.72)),
    "high": (3.2, -300.0 * math.log(1.0 - 0.12), 0.06, -300.0 * math.log(0.65)),
}

# The camera of each scene: eye, target, vertical field of view [degrees].
# The web demo's own camera (direction and target), a little farther away (2.32 m there): the sheets fit.
WEB_EYE = tuple(t + 2.7 * d / math.sqrt(2.0 ** 2 + 1.2 ** 2 + 3.0 ** 2)
                for t, d in zip((0.0, 0.29, 0.0), (2.0, 1.2, 3.0)))
CAMERAS = {
    "sheets": (WEB_EYE, (0.0, 0.29, 0.0), 22.0),
    "hanging": ((1.6, 1.8, 3.0), (0.0, 1.0, -0.4), 34.0),
    "drape": ((4.6, 3.6, 6.2), (0.0, 0.7, 0.0), 40.0),
}


def _number(text: str) -> float:
    """A number, or a ratio of two such as 1/300."""
    above, ratio, below = text.partition("/")
    return float(above) / float(below) if ratio else float(above)


def _assign(target, item: str, what: str, parser):
    name, equal, value = item.partition("=")
    if not equal or not hasattr(target, name):
        parser.error(f"{what} {item}: NAME=VALUE with NAME a field of {type(target).__name__}")
    current = getattr(target, name)
    try:
        if isinstance(current, bool):
            new = value.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            new = int(value)
        elif isinstance(current, float):
            new = _number(value)
        else:
            new = type(current)(value)
    except (ValueError, ZeroDivisionError):
        parser.error(f"{what} {item}: {value!r} is not a {type(current).__name__}")
    setattr(target, name, new)


def build(args, parser):
    """The scene asked for, a title, and a line saying what it does."""
    from nedo_warp import scenes

    options = {}
    if args.dt is not None:
        try:
            options["dt"] = _number(args.dt)
        except (ValueError, ZeroDivisionError):
            parser.error(f"--dt {args.dt}: a number or a ratio such as 1/300")
    if args.scene == "sheets":
        if args.release:
            options.update(layers=5, resolution=51, twist_degrees=18.0, iterations=15)
        if args.layers is not None:
            options["layers"] = args.layers
        if args.resolution is not None:
            options["resolution"] = args.resolution
        if args.twist is not None:
            options["twist_degrees"] = args.twist
        if args.iterations is not None:
            options["iterations"] = args.iterations
        scene = scenes.sheets(**options)
        if args.release:
            scene.turn_start = 2.0  # the release lets the sheets settle for 2 s
        layers = options.get("layers", 3)
        n = options.get("resolution", 31)
        title = (f"NeDO port: sheets as the {'release' if args.release else 'web demo'} has them "
                 f"({layers} of {n} x {n} vertices)")
        doing = f"the sphere turns once between {scene.turn_start:g} s and {scene.turn_start + scene.turn_seconds:g} s"
    elif args.scene == "hanging":
        for name in ("resolution", "iterations"):
            if getattr(args, name) is not None:
                options[name] = getattr(args, name)
        sway = args.sway or 0.0
        period = 2.0 if args.period is None else args.period
        scene = scenes.hanging(sway=sway, **options)
        scene.period = period
        n = options.get("resolution", 41)
        title = f"NeDO port: a sheet held by two corners ({n} x {n} vertices)"
        doing = (f"the corners sway {sway:g} m to each side and back every {period:g} s" if sway
                 else "the corners stay where they are")
    else:
        n = args.resolution or 401
        options["resolution"] = n
        side = 6.0 if args.side is None else args.side
        options["spacing"] = side / (n - 1)
        if args.iterations is not None:
            options["iterations"] = args.iterations
        scene = scenes.drape(**options)
        title = f"NeDO port: drape, {side:g} m wide ({n} x {n} vertices)"
        doing = "falls on the sphere"
    damping = args.damping or ("low" if args.scene == "sheets" and not args.release else "off")  # the web demo's
    for name, value in zip(("damping_rate", "smoothing_rate", "sleep_speed", "sleep_rate"), DAMPING[damping]):
        setattr(scene.config, name, value)
    doing += f"   (damping {damping})"
    for item in args.material:
        _assign(scene.material, item, "--material", parser)
    for item in args.set:
        _assign(scene.config, item, "--set", parser)
    if not FRAME_DT / (MOST_STEPS + 0.5) < scene.config.dt <= FRAME_DT:
        parser.error(f"a time step of {scene.config.dt:g} s: between 1/{MOST_STEPS} of a frame and a frame")
    if scene.config.iterations < 1:
        parser.error("at least 1 iteration")
    return scene, title, doing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=("sheets", "hanging", "drape"))
    parser.add_argument("--out", default=None, help="the clip to write (default: <scene>.mp4)")
    parser.add_argument("--seconds", type=float, default=None, help="simulated time (default 6 s; 8 s hanging, drape)")
    parser.add_argument("--release", action="store_true", help="sheets: as the NeDO release has them")
    parser.add_argument("--layers", type=int, default=None, help="sheets: how many")
    parser.add_argument("--twist", type=float, default=None, help="sheets: turn of each from the one under it [deg]")
    parser.add_argument("--resolution", type=int, default=None, help="vertices along a side of a sheet")
    parser.add_argument("--side", type=float, default=None, help="drape: side of the sheet [m] (default 6)")
    parser.add_argument("--sway", type=float, default=None,
                        help="hanging: how far the corners go to each side [m] (default 0)")
    parser.add_argument("--period", type=float, default=None, help="hanging: period of the sway [s] (default 2)")
    parser.add_argument("--dt", default=None, help="time step, for example 1/300 (the network was trained at 1/300)")
    parser.add_argument("--iterations", type=int, default=None, help="network iterations a time step")
    parser.add_argument("--damping", choices=sorted(DAMPING), default=None,
                        help="damping preset (default: low for the web demo's sheets, off otherwise)")
    parser.add_argument("--material", action="append", default=[], metavar="NAME=VALUE",
                        help="a field of Material: density, tri_ke, tri_ka, edge_ke")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a field of SolverConfig")
    parser.add_argument("--eye", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--fov", type=float, default=None, help="vertical field of view [degrees]")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 960), metavar=("W", "H"))
    parser.add_argument("--wire", action="store_true", help="draw the triangle edges")
    parser.add_argument("--weights", default=None, help="NEDW weight file (default: the converted release checkpoint)")
    parser.add_argument("--keep-frames", action="store_true", help="keep the PNG frames in <out>.frames/")
    args = parser.parse_args(argv)
    for scene_name, names in (("sheets", ("release", "layers", "twist")), ("hanging", ("sway", "period")),
                              ("drape", ("side",))):
        for name in names:
            if args.scene != scene_name and getattr(args, name) not in (None, False):
                parser.error(f"--{name} is for the {scene_name} scene")
    if args.side is not None and not args.side > 0.0:
        parser.error("--side: more than 0")
    if args.period is not None and not args.period > 0.0:
        parser.error("--period: more than 0")
    if args.resolution is not None and args.resolution < 2:
        parser.error("--resolution: at least 2 vertices a side")
    seconds = args.seconds if args.seconds is not None else (6.0 if args.scene == "sheets" else 8.0)
    if not 0.5 < seconds / FRAME_DT < 1.0e6:
        parser.error("--seconds: at least a frame")
    out = os.path.abspath(args.out or f"{args.scene}.mp4")

    for path in (EXAMPLES, HERE):
        if path not in sys.path:
            sys.path.insert(0, path)
    import time

    import numpy as np
    import warp as wp
    from PIL import Image, ImageDraw, ImageFont

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    import cloth_snapshot as snap
    from nedo_warp import diagnostics
    from nedo_warp.run import DEFAULT_WEIGHTS, Runner

    scene, title, doing = build(args, parser)
    eye, target, fov = CAMERAS[args.scene]
    eye = tuple(args.eye) if args.eye else eye
    target = tuple(args.target) if args.target else target
    fov = args.fov or fov
    runner = Runner(scene, weights=args.weights or DEFAULT_WEIGHTS)
    frames = round(seconds / FRAME_DT)
    print(f"{title}: {runner.model.vertex_count} vertices, {runner.model.face_count} triangles, "
          f"dt {scene.config.dt:.6f} s x {runner.steps} steps a frame, {scene.config.iterations} iterations, "
          f"{frames} frames", flush=True)

    # The scenes' grids face up (cloth_snapshot draws the side their winding points to orange): drawn the other
    # way round, the side that faces up at the start is blue, as in the demo's clips.
    faces = np.ascontiguousarray(runner.model.faces[:, [0, 2, 1]])
    font = small = ImageFont.load_default()
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        if os.path.exists(name):
            font = ImageFont.truetype(name, 26)
            small = ImageFont.truetype(name, 22)
    folder = out + ".frames"
    os.makedirs(folder, exist_ok=True)
    times, worst, now = [], 0, 0
    for frame in range(frames):
        times.append(runner.advance())
        positions = runner.solver.positions.numpy()
        if frame % 5 == 0 or frame + 1 == frames:
            now = diagnostics.count_intersections(runner.solver.positions, runner.model)
            worst = max(worst, now)
        image = snap.render(None, positions, faces, eye=eye, target=target, fov=fov,
                            size=tuple(args.size), spheres=scene.spheres(runner.time), ground_y=scene.ground,
                            wire=args.wire)
        picture = Image.fromarray(image)
        canvas = ImageDraw.Draw(picture)
        canvas.text((16, 12), title, fill=(20, 20, 20), font=font)
        canvas.text((16, 46), f"t = {runner.time:4.2f} s   {doing}", fill=(60, 60, 60), font=font)
        canvas.text((16, 80), f"self-intersections, most at once so far: {worst}", fill=(60, 60, 60), font=small)
        picture.save(os.path.join(folder, f"{frame:04d}.png"))
        if (frame + 1) % 30 == 0:
            print(f"  t {runner.time:5.2f} s, simulation {np.median(times[-30:]):6.1f} ms a frame (median of the "
                  f"last 30), self-intersections {now}", flush=True)
    ms = np.array(times[1:] if len(times) > 1 else times)  # the first frame records the graph
    lowest = float(runner.solver.positions.numpy()[:, 1].min())
    print(f"simulation a frame: median {np.median(ms):.1f} ms, 90 % under {np.percentile(ms, 90):.1f} ms, most "
          f"{ms.max():.1f} ms ({int((ms > 1000 * FRAME_DT).sum())} of {len(ms)} frames over {1000 * FRAME_DT:.1f} ms); "
          f"self-intersections, most at once: {worst}; lowest vertex {lowest:.4f} m")
    if shutil.which("ffmpeg") is None:
        print(f"ffmpeg not found: the frames are in {folder}")
        return 0
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(folder, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out], check=True)
    if not args.keep_frames:
        shutil.rmtree(folder)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
