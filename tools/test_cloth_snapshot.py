"""Tests of tools/cloth_snapshot.py.

Run from the repository root or anywhere::

    WARP_CACHE_PATH=... python tools/test_cloth_snapshot.py

The rays are checked against a numpy float64 ray caster written here (camera, Moller-Trumbore triangles,
spheres, ground plane): what each ray hits first, cloth front or back, and the distance. The images are
checked for size, content and colours. The PNG files go to ``$CLOTH_SNAPSHOT_OUT`` (a folder under the system
temporary folder by default) for a look by eye.
"""

import math
import os
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

import cloth_snapshot as cs  # noqa: E402
from nedo_warp.model import grid_mesh  # noqa: E402

OUT = os.environ.get("CLOTH_SNAPSHOT_OUT", os.path.join(tempfile.gettempdir(), "cloth_snapshot_test"))
NOTES = {}

SPHERE = ((0.15, 0.2, 0.0), 0.18)
GROUND_Y = 0.0
ABOVE = dict(eye=(0.6, 1.8, 1.2), target=(0.0, 0.35, 0.0))
BELOW = dict(eye=(-0.3, 0.03, 0.35), target=(0.05, 0.45, -0.1), fov=80.0)
SIDE = dict(eye=(0.6, 0.465, 0.5), target=(0.0, 0.43, 0.0))


def wavy_grid(n=60, amplitude=0.03, flip_patch=False):
    """A 1 m sheet of ``n x n`` vertices at height 0.45 with waves; front side (winding) up.

    With ``flip_patch`` the triangles whose centroid lies in ``x in [-0.3, 0], z in [0, 0.3]`` get the opposite
    winding, as an inverted region would.
    """
    positions, triangles = grid_mesh(n, n, 1.0 / (n - 1), origin=(-0.5, 0.45, -0.5))
    p = positions.astype(np.float64)
    p[:, 1] += amplitude * np.sin(3.0 * np.pi * p[:, 0] + 1.0) * np.cos(2.0 * np.pi * p[:, 2])
    triangles = triangles.copy()
    if flip_patch:
        centroid = p[triangles].mean(axis=1)
        patch = (centroid[:, 0] > -0.3) & (centroid[:, 0] < 0.0) & (centroid[:, 2] > 0.0) & (centroid[:, 2] < 0.3)
        triangles[patch] = triangles[patch][:, ::-1]
    return p.astype(np.float32), triangles


# ---------------------------------------------------------------- numpy float64 reference ray caster

def reference_rays(eye, target, up, fov, width, height, samples):
    """Unit ray directions [height * samples, width * samples, 3] of the pinhole camera.

    Ray ``(r, c)`` goes through the image point ``((c + 0.5) / samples, (r + 0.5) / samples)`` in pixel
    units, row 0 at the top; the vertical field of view spans the image height.
    """
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    tan_half = np.tan(np.radians(fov) / 2.0)
    x = (np.arange(width * samples) + 0.5) / samples
    y = (np.arange(height * samples) + 0.5) / samples
    sx = (2.0 * x / width - 1.0) * tan_half * width / height
    sy = (1.0 - 2.0 * y / height) * tan_half
    d = forward + sx[None, :, None] * right + sy[:, None, None] * true_up
    return d / np.linalg.norm(d, axis=2, keepdims=True)


def reference_trace(eye, directions, positions, triangles, spheres, ground_y, chunk=256):
    """First hit of each ray: kind, distance (-1 for none), face, barycentric weights of the face vertices."""
    o = np.asarray(eye, dtype=np.float64)
    d_all = directions.reshape(-1, 3)
    m = len(d_all)
    kind = np.zeros(m, dtype=np.int32)
    depth = np.full(m, np.inf)
    face = np.full(m, -1)
    bary = np.zeros((m, 3))
    p = np.asarray(positions, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    e1, e2 = b - a, c - a
    normal = np.cross(e1, e2)
    tvec = o - a
    qvec = np.cross(tvec, e1)
    for start in range(0, m, chunk):
        d = d_all[start:start + chunk]
        pvec = np.cross(d[:, None, :], e2[None, :, :])
        det = np.einsum("tk,rtk->rt", e1, pvec)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            u = np.einsum("tk,rtk->rt", tvec, pvec) * inv
            v = (d @ qvec.T) * inv
            t = np.einsum("tk,tk->t", e2, qvec)[None, :] * inv
            ok = (np.abs(det) > 1e-18) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
        t = np.where(ok, t, np.inf)
        best = np.argmin(t, axis=1)
        rows = np.arange(len(d))
        tb = t[rows, best]
        hit = np.isfinite(tb)
        index = start + rows[hit]
        depth[index] = tb[hit]
        face[index] = best[hit]
        ub, vb = u[rows, best][hit], v[rows, best][hit]
        bary[index] = np.stack((1.0 - ub - vb, ub, vb), axis=1)
        back = np.einsum("rk,rk->r", normal[best[hit]], d[hit]) > 0.0
        kind[index] = np.where(back, cs.KIND_BACK, cs.KIND_FRONT)
    for centre, radius in spheres:
        oc = o - np.asarray(centre, dtype=np.float64)
        bb = d_all @ oc
        cc = oc @ oc - radius * radius
        disc = bb * bb - cc
        with np.errstate(invalid="ignore"):
            root = np.sqrt(disc)
        t0, t1 = -bb - root, -bb + root
        t = np.where(t0 > 1e-6, t0, np.where(t1 > 1e-6, t1, np.inf))
        t = np.where(disc >= 0.0, t, np.inf)
        closer = t < depth
        depth[closer], kind[closer], face[closer] = t[closer], cs.KIND_SPHERE, -1
    if ground_y is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ground_y - o[1]) / d_all[:, 1]
        t = np.where(t > 1e-6, t, np.inf)
        closer = t < depth
        depth[closer], kind[closer], face[closer] = t[closer], cs.KIND_GROUND, -1
    depth[~np.isfinite(depth)] = -1.0
    shape = directions.shape[:2]
    return kind.reshape(shape), depth.reshape(shape), face.reshape(shape), bary.reshape(shape + (3,))


def colour_classes(image):
    """Masks of warm (front-like) and cool (back-like) pixels of a uint8 image."""
    rgb = image.astype(np.int32)
    warm = (rgb[..., 0] - rgb[..., 2] > 40) & (rgb[..., 0] > 90)
    cool = (rgb[..., 2] - rgb[..., 0] > 40) & (rgb[..., 2] > 90)
    return warm, cool


def save(name, image):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    Image.fromarray(image).save(path)
    return path


# ---------------------------------------------------------------- tests

def test_rays_match_reference():
    """Hit kind and distance of every ray (2 x 2 samples per pixel) equal the float64 reference."""
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    spheres = [SPHERE]
    total, mismatched, worst = 0, 0, 0.0
    for name, view in (("above", ABOVE), ("below", BELOW), ("side", SIDE)):
        width, height, samples = 64, 48, 2
        _, kinds, depths = cs.render_buffers(positions, triangles, **view, size=(width, height), samples=samples,
                                             spheres=spheres, ground_y=GROUND_Y)
        assert kinds.shape == (height * samples, width * samples)
        dirs = reference_rays(view["eye"], view["target"], (0, 1, 0), view.get("fov", 40.0), width, height,
                              samples)
        ref_kind, ref_depth, _, _ = reference_trace(view["eye"], dirs, positions, triangles, spheres, GROUND_Y)
        same = kinds == ref_kind
        total += kinds.size
        mismatched += int((~same).sum())
        hit = same & (ref_kind != cs.KIND_BACKGROUND)
        error = np.abs(depths[hit] - ref_depth[hit]) / ref_depth[hit]
        worst = max(worst, float(error.max()))
        assert (depths[same & (ref_kind == cs.KIND_BACKGROUND)] == -1.0).all()
        if name == "side":
            present = set(np.unique(ref_kind).tolist())
            assert {cs.KIND_FRONT, cs.KIND_BACK, cs.KIND_SPHERE, cs.KIND_GROUND} <= present, present
    # Rays that graze a boundary between two kinds may fall either way in float32.
    assert mismatched <= 0.002 * total, f"{mismatched} of {total} rays differ"
    assert worst < 1e-4, worst
    NOTES["test_rays_match_reference"] = (f"{total} rays, {mismatched} kind mismatches, "
                                          f"max relative depth error {worst:.1e}")


def test_colours_by_kind():
    """Front warm, back cool, sphere and ground grey, background light (one ray per pixel)."""
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    counts = {}
    for view in (ABOVE, BELOW, SIDE):
        image, kinds, _ = cs.render_buffers(positions, triangles, **view, size=(160, 120), samples=1,
                                            spheres=[SPHERE], ground_y=GROUND_Y)
        rgb = image.astype(np.int32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        for kind in range(5):
            counts[kind] = counts.get(kind, 0) + int((kinds == kind).sum())
        front, back = kinds == cs.KIND_FRONT, kinds == cs.KIND_BACK
        assert (r[front] >= b[front]).all() and np.mean(r[front] - b[front] > 30) > 0.95
        assert (b[back] >= r[back]).all() and np.mean(b[back] - r[back] > 30) > 0.95
        grey = (kinds == cs.KIND_SPHERE) | (kinds == cs.KIND_GROUND)
        assert (np.abs(r[grey] - b[grey]) <= 8).all() and (np.abs(r[grey] - g[grey]) <= 8).all()
        sky = kinds == cs.KIND_BACKGROUND
        assert (rgb[sky] > 150).all()
    assert all(counts[kind] > 50 for kind in range(5)), counts


def test_flipped_patch_shows_cool_from_above():
    """An inverted patch of triangles seen from above is cool in the middle of a warm sheet."""
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    image, kinds, _ = cs.render_buffers(positions, triangles, **ABOVE, size=(160, 120), samples=1,
                                        spheres=[SPHERE], ground_y=GROUND_Y)
    dirs = reference_rays(ABOVE["eye"], ABOVE["target"], (0, 1, 0), 40.0, 160, 120, 1)
    ref_kind, ref_depth, _, _ = reference_trace(ABOVE["eye"], dirs, positions, triangles, [SPHERE], GROUND_Y)
    hit = ref_kind == cs.KIND_BACK
    points = np.asarray(ABOVE["eye"]) + dirs[hit] * ref_depth[hit][:, None]
    # Every back hit seen from above lies in the flipped patch.
    assert hit.sum() > 100
    assert (points[:, 0] > -0.3 - 0.04).all() and (points[:, 0] < 0.04).all()
    assert (points[:, 2] > -0.04).all() and (points[:, 2] < 0.34).all()
    _, cool = colour_classes(image)
    assert np.mean(cool[hit]) > 0.95 and np.mean(cool[~hit]) < 0.002


def test_wireframe_against_reference_edge_distance():
    """With ``wire`` only the pixels within about half a pixel of an edge darken (checks the barycentrics).

    Front faces from above, back faces from below.
    """
    positions, triangles = wavy_grid(12, amplitude=0.05)
    width, height = 160, 120
    for name, view, side in (("above", ABOVE, cs.KIND_FRONT), ("below", BELOW, cs.KIND_BACK)):
        kw = dict(**view, size=(width, height), samples=1, spheres=[SPHERE], ground_y=GROUND_Y)
        plain, kinds, _ = cs.render_buffers(positions, triangles, **kw)
        wired, _, _ = cs.render_buffers(positions, triangles, wire=True, **kw)
        fov = view.get("fov", 40.0)
        dirs = reference_rays(view["eye"], view["target"], (0, 1, 0), fov, width, height, 1)
        ref_kind, ref_depth, ref_face, ref_bary = reference_trace(view["eye"], dirs, positions, triangles,
                                                                  [SPHERE], GROUND_Y)
        cloth = (ref_kind == side) & (kinds == side)
        p = positions.astype(np.float64)
        tri = triangles[ref_face[cloth]]
        a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
        double_area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        heights = double_area[:, None] / np.stack((np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1),
                                                   np.linalg.norm(b - a, axis=1)), axis=1)
        pixel = ref_depth[cloth] * 2.0 * np.tan(np.radians(fov) / 2.0) / height
        edge_pixels = (ref_bary[cloth] * heights).min(axis=1) / pixel
        lum_plain = plain[cloth].astype(np.float64).sum(axis=1)
        lum_wired = wired[cloth].astype(np.float64).sum(axis=1)
        ratio = lum_wired / lum_plain
        near, far = edge_pixels < 0.25, edge_pixels > 0.85
        assert near.sum() > 100 and far.sum() > 100, (name, near.sum(), far.sum())
        # 0.28 in linear light is 0.56 after gamma.
        assert (ratio[near] < 0.6).all(), (name, ratio[near].max())
        assert (np.abs(lum_wired[far] - lum_plain[far]) <= 3).all(), name
        other = ~cloth & (ref_kind != side)
        assert (wired[other] == plain[other]).all(), name
        save(f"snapshot_wire_{name}.png", wired)


def test_wavy_grid_two_sides():
    """The brief's test: a wavy 60 x 60 grid above a ground with a sphere, seen from above, below and the side."""
    positions, triangles = wavy_grid(60)
    width, height = 640, 480
    fractions = {}
    paths = []
    for name, view in (("above", ABOVE), ("below", BELOW), ("side", SIDE)):
        path = os.path.join(OUT, f"snapshot_{name}.png")
        image = cs.render(path, positions, triangles, **view, size=(width, height), samples=2, spheres=[SPHERE],
                          ground_y=GROUND_Y)
        paths.append(path)
        assert image.shape == (height, width, 3) and image.dtype == np.uint8
        with Image.open(path) as saved:
            assert saved.size == (width, height)
            assert (np.asarray(saved.convert("RGB")) == image).all()
        assert image.reshape(-1, 3).std(axis=0).min() > 10.0
        assert len(np.unique(image.reshape(-1, 3), axis=0)) > 500
        warm, cool = colour_classes(image)
        fractions[name] = (warm.mean(), cool.mean())
    assert fractions["above"][0] > 0.10 and fractions["above"][1] < 0.001, fractions
    assert fractions["below"][1] > 0.10 and fractions["below"][0] < 0.001, fractions
    assert fractions["side"][0] > 0.02 and fractions["side"][1] > 0.02, fractions
    cs.contact_sheet(paths, os.path.join(OUT, "snapshot_sheet.png"), columns=3)
    NOTES["test_wavy_grid_two_sides"] = "warm/cool fractions " + ", ".join(
        f"{k} {w:.3f}/{c:.3f}" for k, (w, c) in fractions.items())


def test_degenerate_inputs():
    """Non-finite vertices, no triangles, Warp arrays, the up vector along the view: no crash, sensible output."""
    positions, triangles = wavy_grid(20)
    broken = positions.copy()
    broken[37] = np.nan
    broken[200] = (1e30, 0.0, 0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, kinds, _ = cs.render_buffers(broken, triangles, **ABOVE, size=(80, 60), samples=1, ground_y=GROUND_Y)
    assert any("not drawn" in str(w.message) for w in caught)
    assert (kinds == cs.KIND_FRONT).sum() > 500

    image, kinds, _ = cs.render_buffers(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), **ABOVE,
                                        size=(80, 60), samples=1, spheres=[SPHERE], ground_y=GROUND_Y)
    assert set(np.unique(kinds).tolist()) <= {cs.KIND_BACKGROUND, cs.KIND_SPHERE, cs.KIND_GROUND}
    assert (kinds == cs.KIND_SPHERE).any() and (kinds == cs.KIND_GROUND).any()

    image_np = cs.render(None, positions, triangles, **SIDE, size=(80, 60), samples=1)
    image_wp = cs.render(None, wp.array(positions, dtype=wp.vec3), wp.array(triangles, dtype=wp.int32), **SIDE,
                         size=(80, 60), samples=1)
    assert (image_np == image_wp).all()

    # Straight down onto the sheet with the default up (0, 1, 0) along the view.
    _, kinds, _ = cs.render_buffers(positions, triangles, eye=(0.0, 3.0, 0.0), target=(0.0, 0.0, 0.0),
                                    size=(80, 60), samples=1)
    assert (kinds == cs.KIND_FRONT).mean() > 0.2 and not (kinds == cs.KIND_BACK).any()

    for bad in (dict(size=(0, 10)), dict(samples=0), dict(fov=180.0)):
        args = dict(eye=(0.0, 1.0, 1.0), target=(0.0, 0.0, 0.0), size=(8, 8), samples=1) | bad
        try:
            cs.render(None, positions, triangles, **args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"no error for {bad}")


def test_frame_shows_everything():
    """``frame`` puts every vertex inside the image."""
    positions, triangles = wavy_grid(20)
    positions = positions * np.array([2.0, 1.0, 0.5], dtype=np.float32) + np.array([3.0, -1.0, 2.0],
                                                                                   dtype=np.float32)
    sphere = ((3.0, -0.2, 2.6), 0.3)
    spans = []
    for direction, fov, size, spheres in (((0.0, 0.6, 1.0), 40.0, (160, 120), []),
                                          ((1.0, -0.3, 0.2), 60.0, (120, 160), []),
                                          ((0.2, 1.0, 0.0), 30.0, (160, 120), [sphere])):
        eye, target = cs.frame(positions, direction=direction, fov=fov, size=size, spheres=spheres)
        assert np.allclose(np.cross(np.subtract(eye, target), direction), 0.0, atol=1e-9)
        _, kinds, _ = cs.render_buffers(positions, triangles, eye=eye, target=target, fov=fov, size=size,
                                        samples=1, spheres=spheres)
        seen = kinds != cs.KIND_BACKGROUND
        assert not seen[0].any() and not seen[-1].any() and not seen[:, 0].any() and not seen[:, -1].any()
        # Not lost in the middle either: the scene spans most of the width or of the height.
        columns, rows = np.flatnonzero(seen.any(axis=0)), np.flatnonzero(seen.any(axis=1))
        spans.append(max((columns[-1] - columns[0] + 1) / seen.shape[1], (rows[-1] - rows[0] + 1) / seen.shape[0]))
        assert spans[-1] > 0.8, spans
        if spheres:
            assert (kinds == cs.KIND_SPHERE).any()
    NOTES["test_frame_shows_everything"] = "spans " + ", ".join(f"{s:.2f}" for s in spans)


def test_contact_sheet_and_cli():
    """The command line renders an .npz (one frame of several) and tiles PNGs with labels."""
    positions, triangles = wavy_grid(20)
    state = os.path.join(OUT, "state.npz")
    os.makedirs(OUT, exist_ok=True)
    frames = np.stack((positions, positions + np.float32(0.1)))
    np.savez(state, positions=frames, triangles=triangles, spheres=np.array([[0.15, 0.2, 0.0, 0.18]]),
             ground_y=0.0)
    outputs = []
    for k, extra in enumerate(([], ["--wire", "--frame", "0"],
                               ["--eye", "0", "1.5", "1.5", "--target", "0", "0.4", "0", "--no-ground"])):
        out = os.path.join(OUT, f"cli_{k}.png")
        assert cs.main([state, out, "--size", "160", "120", "--samples", "1", *extra]) == 0
        with Image.open(out) as image:
            assert image.size == (160, 120)
        outputs.append(out)
    sheet = os.path.join(OUT, "cli_sheet.png")
    assert cs.main(["sheet", sheet, *outputs, "--columns", "2"]) == 0
    with Image.open(sheet) as image:
        width, height = image.size
        pixels = np.asarray(image.convert("RGB"))
    assert width == 2 * 160 and height > 2 * 120 and height < 2 * 120 + 2 * 60
    band = pixels[120:height // 2]
    assert (band < 128).any() and (band == 255).any()
    tiled = cs.contact_sheet(outputs, sheet, columns=3, labels=["a", "b", "c"])
    assert tiled.size[0] == 3 * 160


# ---------------------------------------------------------------- adversarial tests (review)

def big_sheet(n=61, width=6.0, height=0.8):
    """A ``width`` m square sheet of ``n x n`` vertices centred on the y axis at ``height``, with a large and a
    fine ripple (coordinates up to ``width / 2``)."""
    positions, triangles = grid_mesh(n, n, width / (n - 1), origin=(-width / 2, height, -width / 2))
    p = positions.astype(np.float64)
    p[:, 1] += (0.05 * width * np.sin(1.3 * p[:, 0] * 6.0 / width) * np.cos(0.9 * p[:, 2] * 6.0 / width)
                + 0.01 * width * np.sin(7.0 * p[:, 0] * 6.0 / width + 3.0 * p[:, 2] * 6.0 / width))
    return p, triangles


def compare_with_reference(positions, triangles, view, size, samples, spheres, ground_y):
    """(rays, kind mismatches, worst relative depth error, kinds present in the reference) of one render."""
    _, kinds, depths = cs.render_buffers(positions, triangles, **view, size=size, samples=samples,
                                         spheres=spheres, ground_y=ground_y)
    width, height = size
    assert kinds.shape == (height * samples, width * samples)
    dirs = reference_rays(view["eye"], view["target"], view.get("up", (0, 1, 0)), view.get("fov", 40.0), width,
                          height, samples)
    ref_kind, ref_depth, _, _ = reference_trace(view["eye"], dirs, positions, triangles, spheres, ground_y)
    same = kinds == ref_kind
    hit = same & (ref_kind != cs.KIND_BACKGROUND)
    worst = float((np.abs(depths[hit] - ref_depth[hit]) / ref_depth[hit]).max()) if hit.any() else 0.0
    assert (depths[same & (ref_kind == cs.KIND_BACKGROUND)] == -1.0).all()
    return kinds.size, int((~same).sum()), worst, set(np.unique(ref_kind).tolist())


def test_rays_match_reference_more_cameras():
    """Rays against the float64 reference for odd sample counts, a portrait image, a z-up and a tilted up
    vector, a wide field of view at a grazing angle, a 6 m sheet (coordinates up to 3 m), the same scene moved
    1 km away from the origin, and scaled down to 18 mm."""
    p, triangles = big_sheet(41)
    spheres = [((0.8, 0.4, -0.5), 0.4), ((-1.5, 1.6, 1.0), 0.25)]
    cases = [
        ("samples 3", dict(eye=(5.0, 4.0, 6.0), target=(0.0, 0.5, 0.0)), (32, 24), 3),
        ("portrait z-up", dict(eye=(0.5, 7.0, 0.3), target=(0.0, 0.6, 0.0), up=(0.0, 0.0, 1.0)), (24, 40), 2),
        ("grazing fov 100", dict(eye=(-3.5, 0.9, 0.2), target=(3.0, 0.7, -0.5), up=(0.2, 1.0, 0.1), fov=100.0),
         (40, 28), 2),
        ("from below", dict(eye=(1.0, 0.2, 4.5), target=(-0.5, 1.0, 0.0), fov=60.0), (40, 30), 2),
    ]
    results = []
    for name, view, size, samples in cases:
        for scale, shift, label in ((1.0, 0.0, ""), (1.0, np.array([1000.0, 0.0, -500.0]), " +1 km"),
                                    (0.003, 0.0, " x0.003")):
            def move(v):
                return tuple(np.asarray(v, dtype=np.float64) * scale + shift)
            moved = dict(view, eye=move(view["eye"]), target=move(view["target"]))
            positions = (p * scale + shift).astype(np.float32)
            moved_spheres = [(move(c), r * scale) for c, r in spheres]
            ground = 0.0 if np.isscalar(shift) else float(shift[1])  # the ground plane y = 0, moved
            rays, mismatched, worst, present = compare_with_reference(positions, triangles, moved, size, samples,
                                                                      moved_spheres, ground)
            # Rays that graze a boundary between two kinds may fall either way in float32. 1 km away the eye
            # and the vertices are rounded to about 3e-5 m, which a grazing ray turns into a larger depth error.
            assert mismatched <= 0.005 * rays, (name + label, mismatched, rays)
            assert worst < (5e-4 if label == " +1 km" else 1e-4), (name + label, worst)
            assert {cs.KIND_FRONT, cs.KIND_BACK} & present, (name + label, present)
            results.append((name + label, mismatched, rays, worst))
    total = sum(r[2] for r in results)
    NOTES["test_rays_match_reference_more_cameras"] = (
        f"{len(results)} renders, {total} rays, {sum(r[1] for r in results)} kind mismatches, max relative depth "
        f"error {max(r[3] for r in results):.1e} ({max(results, key=lambda r: r[3])[0]})")


def test_camera_orientation_and_scale():
    """Independent of the camera formulas: +x is on the right and +y at the top when looking down -z, +z is on
    the left when looking down -x, and a sphere covers the area its angular radius and the vertical field of
    view give."""
    nothing = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    width, height = 120, 90
    _, kinds, _ = cs.render_buffers(*nothing, eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), size=(width, height),
                                    samples=1, spheres=[((1.2, 0.0, 0.0), 0.3)])
    rows, cols = np.nonzero(kinds == cs.KIND_SPHERE)
    assert len(cols) > 20 and cols.min() > width / 2 and rows.min() < height / 2 < rows.max()
    _, kinds, _ = cs.render_buffers(*nothing, eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), size=(width, height),
                                    samples=1, spheres=[((0.0, 0.9, 0.0), 0.2)])
    rows, cols = np.nonzero(kinds == cs.KIND_SPHERE)
    assert len(rows) > 20 and rows.max() < height / 2 and cols.min() < width / 2 < cols.max()
    _, kinds, _ = cs.render_buffers(*nothing, eye=(5.0, 0.0, 0.0), target=(0.0, 0.0, 0.0), size=(width, height),
                                    samples=1, spheres=[((0.0, 0.0, 1.2), 0.3)])
    rows, cols = np.nonzero(kinds == cs.KIND_SPHERE)
    assert len(cols) > 20 and cols.max() < width / 2
    # A sphere of radius 0.5 at distance 5 in the middle of the view: its outline is a circle of radius
    # tan(asin(0.1)) / tan(fov / 2) * height / 2 pixels.
    samples = 4
    for fov in (40.0, 90.0):
        _, kinds, _ = cs.render_buffers(*nothing, eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), fov=fov,
                                        size=(width, height), samples=samples, spheres=[((0.0, 0.0, 0.0), 0.5)])
        radius = math.tan(math.asin(0.1)) / math.tan(math.radians(fov) / 2.0) * height / 2.0
        area = (kinds == cs.KIND_SPHERE).sum() / samples ** 2
        assert abs(area / (math.pi * radius ** 2) - 1.0) < 0.03, (fov, area, math.pi * radius ** 2)


def test_degenerate_triangles():
    """Zero-area, collinear and needle triangles among good ones: rays still match the reference, no pixel
    goes black (a NaN in the shading), and a fully collapsed sheet draws nothing and does not hang."""
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    p = positions.astype(np.float64)
    extra_points = np.array([[0.1, 0.5, 0.1], [0.1, 0.5, 0.1], [0.1, 0.5, 0.1],      # one point
                             [-0.2, 0.52, 0.0], [0.0, 0.52, 0.0], [0.2, 0.52, 0.0],  # collinear
                             [-0.3, 0.55, -0.2], [0.3, 0.55, -0.2], [0.3, 0.55, -0.2 + 1e-7]])  # needle
    base = len(p)
    p = np.concatenate((p, extra_points))
    extra = np.array([[base, base + 1, base + 2], [base + 3, base + 4, base + 5], [base + 6, base + 7, base + 8],
                      [0, 0, 0], [5, 5, 6]])
    triangles = np.concatenate((triangles, extra)).astype(np.int32)
    positions = p.astype(np.float32)
    rays, mismatched, worst, _ = compare_with_reference(positions, triangles, ABOVE, (64, 48), 2, [SPHERE],
                                                        GROUND_Y)
    assert mismatched <= 0.002 * rays and worst < 1e-4, (mismatched, worst)
    for wire in (False, True):
        image, kinds, _ = cs.render_buffers(positions, triangles, **SIDE, size=(160, 120), samples=1,
                                            spheres=[SPHERE], ground_y=GROUND_Y, wire=wire)
        cloth = (kinds == cs.KIND_FRONT) | (kinds == cs.KIND_BACK)
        assert cloth.sum() > 500 and image[cloth].astype(np.int32).sum(axis=1).min() > 30
    collapsed = np.zeros_like(positions) + np.float32(0.4)
    start = time.perf_counter()
    image, kinds, _ = cs.render_buffers(collapsed, triangles, **ABOVE, size=(160, 120), samples=1,
                                        ground_y=GROUND_Y, wire=True)
    assert time.perf_counter() - start < 5.0
    assert not ((kinds == cs.KIND_FRONT) | (kinds == cs.KIND_BACK)).any()


def test_nonfinite_camera_and_input_thresholds():
    """Non-finite camera vectors raise; non-finite spheres are skipped with a warning (and by ``frame``);
    ``frame`` with nothing to show still looks along ``direction``; the 1e6 coordinate limit; indices out of
    range; a fully non-finite cloth."""
    positions, triangles = wavy_grid(20)
    base = dict(eye=(0.0, 1.0, 1.0), target=(0.0, 0.0, 0.0), size=(16, 12), samples=1)
    for bad in (dict(eye=(np.nan, 1.0, 1.0)), dict(eye=(np.inf, 1.0, 1.0)), dict(target=(0.0, np.nan, 0.0)),
                dict(target=(0.0, 0.0, -np.inf)), dict(up=(0.0, np.nan, 0.0)), dict(up=(np.inf, 1.0, 0.0))):
        try:
            cs.render(None, positions, triangles, **(base | bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"no error for {bad}")
    for bad in ((-1, 0, 1), (0, 1, len(positions))):
        try:
            cs.render(None, positions, np.array([bad], dtype=np.int32), **base)
        except ValueError:
            pass
        else:
            raise AssertionError(f"no error for the triangle {bad}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, kinds, _ = cs.render_buffers(positions, triangles, **ABOVE, size=(80, 60), samples=1,
                                        spheres=[((np.nan, 0.2, 0.0), 0.18), SPHERE, ((0.0, 0.2, 0.0), np.inf)])
    assert any("sphere" in str(w.message) for w in caught)
    _, kinds_one, _ = cs.render_buffers(positions, triangles, **ABOVE, size=(80, 60), samples=1, spheres=[SPHERE])
    assert (kinds == kinds_one).all()

    eye, target = cs.frame(positions, spheres=[((np.nan, 0.0, 0.0), 0.2), ((0.0, 0.0, 0.0), np.inf)])
    assert np.isfinite(eye).all() and np.isfinite(target).all()
    assert (eye, target) == cs.frame(positions)
    eye, target = cs.frame(np.full((4, 3), np.nan), direction=(2.0, 0.0, 0.0))
    assert np.allclose(np.subtract(eye, target), (1.0, 0.0, 0.0))
    for bad in ((0.0, 0.0, 0.0), (np.nan, 1.0, 0.0), (np.inf, 0.0, 0.0)):
        try:
            cs.frame(positions, direction=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"no error for the direction {bad}")

    # The coordinate limit: exactly 1e6 is drawn, just above it is not (with a warning).
    far = positions.astype(np.float64)
    far[0] = (1.0e6, 0.45, -0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cs.render(None, far, triangles, **base)
        far[0, 0] = 1.0e6 * (1.0 + 1e-9)
        cs.render(None, far, triangles, **base)
    messages = [str(w.message) for w in caught if "not drawn" in str(w.message)]
    touching = int((triangles == 0).any(axis=1).sum())
    assert len(messages) == 1 and messages[0].startswith(f"cloth_snapshot: {touching} triangle(s)"), messages

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, kinds, _ = cs.render_buffers(np.full_like(positions, np.nan), triangles, **ABOVE, size=(80, 60),
                                        samples=1, spheres=[SPHERE], ground_y=GROUND_Y)
    assert any("not drawn" in str(w.message) for w in caught)
    present = set(np.unique(kinds).tolist())
    assert {cs.KIND_SPHERE, cs.KIND_GROUND} <= present <= {cs.KIND_BACKGROUND, cs.KIND_SPHERE, cs.KIND_GROUND}


def test_ground_shadow_matches_reference():
    """The ground is darkened exactly where a vertical line from it meets the cloth or a sphere (float64
    reference), and is unchanged elsewhere."""
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    width, height = 160, 120
    kw = dict(**ABOVE, size=(width, height), samples=1, ground_y=GROUND_Y, checker=0.25)
    full, kinds, _ = cs.render_buffers(positions, triangles, spheres=[SPHERE], **kw)
    empty, empty_kinds, _ = cs.render_buffers(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), **kw)
    dirs = reference_rays(ABOVE["eye"], ABOVE["target"], (0, 1, 0), 40.0, width, height, 1)
    ref_kind, ref_depth, _, _ = reference_trace(ABOVE["eye"], dirs, positions, triangles, [SPHERE], GROUND_Y)
    ground = (ref_kind == cs.KIND_GROUND) & (kinds == cs.KIND_GROUND)
    assert (empty_kinds[ground] == cs.KIND_GROUND).all()
    hit = np.asarray(ABOVE["eye"]) + dirs[ground] * ref_depth[ground][:, None]

    p = positions.astype(np.float64)
    a, b, c = (p[triangles[:, k]][:, [0, 2]] for k in range(3))
    (cx, cy, cz), radius = SPHERE

    def shadowed(xz):
        """Does the vertical line through each ground point (x, z) meet a triangle or the sphere?"""
        out = ((xz[:, 0] - cx) ** 2 + (xz[:, 1] - cz) ** 2 < radius ** 2) & (cy + radius > GROUND_Y)
        for start in range(0, len(xz), 512):
            q = xz[start:start + 512, None, :]
            d = (b - a)[None]
            e = (c - a)[None]
            w = q - a[None]
            det = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / det
                v = (d[..., 0] * w[..., 1] - d[..., 1] * w[..., 0]) / det
            inside = (np.abs(det) > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1)
            out[start:start + 512] |= inside.any(axis=1)  # the whole sheet is above the ground
        return out

    xz = hit[:, [0, 2]]
    centre = shadowed(xz)
    agree = np.ones(len(xz), dtype=bool)
    step = 0.01  # about two ground pixels: keeps only points clearly inside or outside a shadow
    for offset in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
        agree &= shadowed(xz + np.asarray(offset)) == centre
    lum_full = full[ground].astype(np.float64).sum(axis=1)
    lum_empty = empty[ground].astype(np.float64).sum(axis=1)
    inside, outside = agree & centre, agree & ~centre
    assert inside.sum() > 100 and outside.sum() > 100, (inside.sum(), outside.sum())
    assert (full[ground][outside] == empty[ground][outside]).all()
    assert (lum_full[inside] < 0.9 * lum_empty[inside]).all(), (lum_full[inside] / lum_empty[inside]).max()


def test_kernels_capture_and_replay():
    """The two render kernels in a CUDA graph, replayed after new positions are copied in (and the mesh
    refitted outside the graph), give the image and hits of a fresh render of those positions."""
    device = wp.get_device()
    if not device.is_cuda:
        return
    positions, triangles = wavy_grid(30, amplitude=0.05, flip_patch=True)
    other = positions.astype(np.float64)
    other[:, 1] += 0.08 * np.cos(4.0 * other[:, 0]) * np.sin(3.0 * other[:, 2] + 0.5)
    other = other.astype(np.float32)
    width, height, samples = 96, 72, 2
    points_wp = wp.array(positions, dtype=wp.vec3, device=device)
    indices_wp = wp.array(triangles.reshape(-1), dtype=wp.int32, device=device)
    normals_wp = wp.zeros(len(positions), dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points=points_wp, indices=indices_wp)
    scene = cs._Scene()
    scene.mesh = mesh.id
    scene.has_mesh = 1
    scene.points, scene.indices, scene.normals = points_wp, indices_wp, normals_wp
    centre, radius = SPHERE
    scene.centres = wp.array([centre], dtype=wp.vec3, device=device)
    scene.radii = wp.array([radius], dtype=wp.float32, device=device)
    scene.sphere_count = 1
    scene.has_ground, scene.ground_y, scene.checker, scene.wire = 1, GROUND_Y, 0.2, 1
    camera, eye, target = cs._camera(ABOVE["eye"], ABOVE["target"], (0.0, 1.0, 0.0), 40.0, width, height)
    scene.fade = max(4.0, 3.0 * float(np.linalg.norm(target - eye)))
    image = wp.empty((height, width), dtype=wp.vec3, device=device)
    kinds = wp.zeros((height * samples, width * samples), dtype=wp.int32, device=device)
    depths = wp.zeros((height * samples, width * samples), dtype=wp.float32, device=device)

    def launches():
        normals_wp.zero_()
        wp.launch(cs._vertex_normals, dim=len(triangles), inputs=[points_wp, indices_wp, normals_wp],
                  device=device)
        wp.launch(cs._render_pixels, dim=(height, width),
                  inputs=[scene, camera, samples, image, kinds, depths, 1], device=device)

    launches()  # compiles outside the capture
    with wp.ScopedCapture(device=device) as capture:
        launches()
    for state in (other, positions, other):
        wp.copy(points_wp, wp.array(state, dtype=wp.vec3, device=device))
        mesh.refit()
        wp.capture_launch(capture.graph)
        rgb = np.clip(np.rint(image.numpy() * 255.0), 0, 255).astype(np.uint8)
        fresh, fresh_kinds, fresh_depths = cs.render_buffers(
            state, triangles, **ABOVE, size=(width, height), samples=samples, spheres=[SPHERE],
            ground_y=GROUND_Y, checker=0.2, wire=True)
        same = kinds.numpy() == fresh_kinds
        assert same.mean() > 0.999, same.mean()
        assert np.abs(depths.numpy()[same] - fresh_depths[same]).max() < 1e-5
        whole = same.reshape(height, samples, width, samples).all(axis=(1, 3))
        assert np.abs(rgb[whole].astype(int) - fresh[whole].astype(int)).max() <= 1


def test_stray_vertex_uses_sah_and_stays_fast():
    """One vertex flown far away (a solver blow-up) squeezes the cloth into a few Morton cells of Warp's LBVH:
    the renderer must notice and build with SAH, draw the right hits, and stay fast."""
    n = 201
    p, triangles = big_sheet(n)
    middle = n * (n // 2) + n // 2
    far = p.copy()
    far[middle] = (1.0e5, 1.0e5, 1.0e5)
    near = p.copy()
    near[middle] = (10.0, 10.0, 10.0)
    collapsed = np.zeros_like(p) + 0.5

    def choice(points):
        pts, faces = cs._clean_mesh(points, triangles)
        return cs._bvh_constructor(wp.array(pts, dtype=wp.vec3), wp.array(faces.reshape(-1), dtype=wp.int32),
                                   pts.min(axis=0), pts.max(axis=0), wp.get_device())

    if wp.get_device().is_cuda:
        assert choice(p) == "lbvh" and choice(near) == "lbvh"
        assert choice(far) == "sah" and choice(collapsed) == "sah"

    # The hits stay right with the far vertex (its long triangles included).
    small, small_triangles = big_sheet(31)
    small[31 * 15 + 15] = (1.0e5, 1.0e5, 1.0e5)
    rays, mismatched, worst, _ = compare_with_reference(
        small.astype(np.float32), small_triangles, dict(eye=(4.0, 6.0, 7.0), target=(0.0, 1.0, 0.0)), (48, 36), 2,
        [], 0.0)
    assert mismatched <= 0.005 * rays and worst < 1e-4, (mismatched, rays, worst)

    view = dict(eye=(4.0, 6.0, 7.0), target=(0.0, 1.0, 0.0), size=(160, 120), samples=1, ground_y=0.0)
    times = {}
    for name, points in (("clean", p), ("far", far)):
        points = points.astype(np.float32)
        best = math.inf
        for _ in range(2):
            start = time.perf_counter()
            cs.render(None, points, triangles, **view)
            best = min(best, time.perf_counter() - start)
        times[name] = best
    if wp.get_device().is_cuda:
        original = cs._bvh_constructor
        cs._bvh_constructor = lambda *args: "lbvh"  # what the renderer did before the check
        try:
            start = time.perf_counter()
            cs.render(None, far.astype(np.float32), triangles, **view)
            times["far, LBVH forced"] = time.perf_counter() - start
        finally:
            cs._bvh_constructor = original
        assert times["far"] < 0.5 * times["far, LBVH forced"], times
    NOTES["test_stray_vertex_uses_sah_and_stays_fast"] = (
        f"{n} x {n} sheet at 160 x 120: " + ", ".join(f"{k} {1e3 * v:.0f} ms" for k, v in times.items()))


def test_cpu_device_matches_cuda():
    """``device="cpu"`` (Warp's CPU mesh, built with SAH) gives the same hits and image as the GPU."""
    if not wp.get_device().is_cuda:
        return
    positions, triangles = wavy_grid(20, amplitude=0.05, flip_patch=True)
    kw = dict(**ABOVE, size=(48, 36), samples=2, spheres=[SPHERE], ground_y=GROUND_Y, wire=True)
    image_cpu, kinds_cpu, depths_cpu = cs.render_buffers(positions, triangles, device="cpu", **kw)
    image_gpu, kinds_gpu, depths_gpu = cs.render_buffers(positions, triangles, **kw)
    same = kinds_cpu == kinds_gpu
    assert same.mean() > 0.999
    assert np.abs(depths_cpu[same] - depths_gpu[same]).max() < 1e-5
    assert np.abs(image_cpu.astype(int) - image_gpu.astype(int)).max() <= 2


def test_timing_demo_size():
    """TIMING (one run at the demo's size): a 401 x 401 sheet, 320,000 triangles, 1280 x 960 at 2 x 2 samples."""
    n = 401
    positions, triangles = grid_mesh(n, n, 0.015, origin=(-3.0, 1.0, -3.0))
    p = positions.astype(np.float64)
    p[:, 1] += 0.3 * np.sin(1.3 * p[:, 0]) * np.cos(0.9 * p[:, 2]) + 0.05 * np.sin(7.0 * p[:, 0] + 3.0 * p[:, 2])
    positions = p.astype(np.float32)
    spheres = [((0.5, 0.4, 0.3), 0.4)]
    eye, target = cs.frame(positions, direction=(0.5, 0.7, 1.0), size=(1280, 960), spheres=spheres)
    view = dict(eye=eye, target=target, size=(1280, 960), samples=2, spheres=spheres, ground_y=0.0)
    cs.render(None, positions, triangles, **view)
    wp.synchronize()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        cs.render(None, positions, triangles, **view)
        times.append(time.perf_counter() - start)
    path = os.path.join(OUT, "snapshot_demo_size.png")
    start = time.perf_counter()
    cs.render(path, positions, triangles, **view, wire=False)
    with_png = time.perf_counter() - start
    NOTES["test_timing_demo_size"] = (f"render {1e3 * min(times):.0f} ms (best of 3, no file), "
                                      f"{1e3 * with_png:.0f} ms with the PNG")


TESTS = [test_rays_match_reference, test_colours_by_kind, test_flipped_patch_shows_cool_from_above,
         test_wireframe_against_reference_edge_distance, test_wavy_grid_two_sides, test_degenerate_inputs,
         test_frame_shows_everything, test_contact_sheet_and_cli, test_rays_match_reference_more_cameras,
         test_camera_orientation_and_scale, test_degenerate_triangles, test_nonfinite_camera_and_input_thresholds,
         test_ground_shadow_matches_reference, test_kernels_capture_and_replay,
         test_stray_vertex_uses_sah_and_stays_fast, test_cpu_device_matches_cuda, test_timing_demo_size]


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    failed = 0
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
    print(f"images in {OUT}")
    sys.exit(1 if failed else 0)
