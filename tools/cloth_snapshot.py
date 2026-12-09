"""Headless snapshot of a cloth state: positions and triangles to a PNG, ray cast with Warp on the GPU.

It is a tool for eye checks of the solver, with no window and no OpenGL. The cloth is a ``wp.Mesh`` hit by
``wp.mesh_query_ray`` (its BVH built with LBVH, or with SAH for a state that would make the LBVH slow, such as
one vertex flown far away); spheres and the ground plane are analytic.

What the image shows:

- two-sided cloth: the front side (the side the winding ``cross(b - a, c - a)`` points to) is warm orange, the
  back side is cool blue, so that a fold, an inverted triangle, or a layer poking through a layer seen from
  its other side, shows at once (two layers seen from the same side have the same colour: their crossing
  shows only as a crease in the shading);
- smooth shading from area-weighted vertex normals, a key light and a fill light that both follow the camera
  (whatever side is seen is lit), a small highlight;
- optional wireframe: pixels within about half a pixel of a triangle edge are darkened;
- spheres as solid grey balls, an optional checkered ground plane ``y = ground_y`` with the vertical shadow of
  the cloth and of the spheres (it shows where the cloth lies above the ground), fading into the background
  far away;
- ``samples x samples`` supersampling per pixel.

Command line::

    python tools/cloth_snapshot.py state.npz out.png [--eye X Y Z] [--target X Y Z] [--up X Y Z]
        [--direction X Y Z] [--fov DEG] [--size W H] [--samples S] [--wire] [--ground-y Y | --no-ground]
        [--checker METRES] [--frame I]
    python tools/cloth_snapshot.py sheet out.png a.png b.png ... [--columns C] [--labels A B ...]

The ``.npz`` holds ``positions`` [N, 3] (or [F, N, 3], ``--frame`` picks one, the last by default) and
``triangles`` [T, 3] (or ``faces``), and optionally ``spheres`` [K, 4] as ``(x, y, z, radius)`` and
``ground_y``. Without ``--eye`` and ``--target`` the camera frames the cloth with ``frame``.
"""

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont

wp.set_module_options({"enable_backward": False})

__all__ = ["render", "render_buffers", "frame", "contact_sheet", "main",
           "KIND_BACKGROUND", "KIND_FRONT", "KIND_BACK", "KIND_SPHERE", "KIND_GROUND"]

# What a ray hit first, as written in the ``kinds`` buffer of ``render_buffers``.
KIND_BACKGROUND = 0
KIND_FRONT = 1
KIND_BACK = 2
KIND_SPHERE = 3
KIND_GROUND = 4

_KIND_BACKGROUND = wp.constant(KIND_BACKGROUND)
_KIND_FRONT = wp.constant(KIND_FRONT)
_KIND_BACK = wp.constant(KIND_BACK)
_KIND_SPHERE = wp.constant(KIND_SPHERE)
_KIND_GROUND = wp.constant(KIND_GROUND)

# Coordinates beyond this magnitude are treated like non-finite ones: their triangles are not drawn.
_COORDINATE_LIMIT = 1.0e6

# Warp's GPU LBVH sorts the triangles by the Morton code of their box centre on a 1024^3 grid spanning the
# bounds of the whole mesh. When many triangles share one code (one stray vertex far away squeezes the
# cloth into a few cells; a collapsed cloth puts every triangle in one cell), the tree has leaves of
# thousands of triangles and a render takes seconds to minutes. The renderer counts the triangles per cell
# (hashed into buckets: an upper bound) and builds the BVH with SAH instead when a cell holds more than
# ``_LBVH_CELL_LIMIT`` of them. Measured on a 401 x 401 sheet: about 100 per cell cost the LBVH ray casts
# 1.6 times the clean sheet, 800 per cell 10 times, the whole sheet in one cell 300 times (and 0.55 s to
# build); SAH builds in about 60 ms whatever the state.
_MORTON_CELLS = wp.constant(1024)
_CELL_BUCKETS = wp.constant(1048573)  # a prime near 2^20
_LBVH_CELL_LIMIT = wp.constant(64)
_WARP_EDGE_PADDING = 1.0e-4           # added by Warp to the edges of the mesh bounds before quantising

_NO_HIT = wp.constant(1.0e30)
_HIT_EPS = wp.constant(1.0e-6)
_SHADOW_OFFSET = wp.constant(1.0e-4)


def _linear(srgb):
    """Colour constant from sRGB components in [0, 1] to linear light (gamma 2.2)."""
    return wp.constant(wp.vec3(*(float(c) ** 2.2 for c in srgb)))


_FRONT_ALBEDO = _linear((0.95, 0.58, 0.28))
_BACK_ALBEDO = _linear((0.30, 0.55, 0.92))
_SPHERE_ALBEDO = _linear((0.60, 0.60, 0.60))
_GROUND_LIGHT = _linear((0.84, 0.84, 0.82))
_GROUND_DARK = _linear((0.68, 0.68, 0.66))
_SKY_TOP = _linear((0.76, 0.80, 0.85))
_SKY_HORIZON = _linear((0.93, 0.93, 0.94))
_SKY_BELOW = _linear((0.74, 0.74, 0.75))

_AMBIENT = wp.constant(0.16)
_KEY = wp.constant(0.85)
_FILL = wp.constant(0.30)
_SHADOW = wp.constant(0.55)
_WIRE_DARK = wp.constant(0.28)


@wp.struct
class _Camera:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    tan_half: float      # tan of half the vertical field of view
    aspect: float        # width / height
    width: float
    height: float
    pixel_angle: float   # height of one output pixel at unit distance
    key: wp.vec3         # unit direction towards the key light
    fill: wp.vec3        # unit direction towards the fill light


@wp.struct
class _Scene:
    mesh: wp.uint64
    has_mesh: int
    points: wp.array(dtype=wp.vec3)
    indices: wp.array(dtype=wp.int32)     # flattened triangles, 3 per face
    normals: wp.array(dtype=wp.vec3)      # area-weighted vertex normals, not normalised
    centres: wp.array(dtype=wp.vec3)
    radii: wp.array(dtype=float)
    sphere_count: int
    has_ground: int
    ground_y: float
    checker: float
    fade: float          # distance scale over which the ground fades into the background
    wire: int


@wp.kernel
def _vertex_normals(points: wp.array(dtype=wp.vec3), indices: wp.array(dtype=wp.int32),
                    normals: wp.array(dtype=wp.vec3)):
    """Add each face normal, weighted by twice the face area, to its three vertices."""
    f = wp.tid()
    a = indices[3 * f]
    b = indices[3 * f + 1]
    c = indices[3 * f + 2]
    n = wp.cross(points[b] - points[a], points[c] - points[a])
    wp.atomic_add(normals, a, n)
    wp.atomic_add(normals, b, n)
    wp.atomic_add(normals, c, n)


@wp.kernel
def _crowded_cells(points: wp.array(dtype=wp.vec3), indices: wp.array(dtype=wp.int32), lower: wp.vec3,
                   inv_edges: wp.vec3, counts: wp.array(dtype=wp.int32), crowded: wp.array(dtype=wp.int32)):
    """Count the triangles per LBVH Morton cell (as Warp quantises them) and flag a cell above the limit.

    ``counts`` holds hashed buckets, so a bucket count is an upper bound of the count of each of its cells.
    """
    f = wp.tid()
    a = points[indices[3 * f]]
    b = points[indices[3 * f + 1]]
    c = points[indices[3 * f + 2]]
    centre = 0.5 * (wp.min(wp.min(a, b), c) + wp.max(wp.max(a, b), c))
    local = wp.cw_mul(centre - lower, inv_edges)
    cells = float(_MORTON_CELLS)
    ix = wp.clamp(int(local[0] * cells), 0, _MORTON_CELLS - 1)
    iy = wp.clamp(int(local[1] * cells), 0, _MORTON_CELLS - 1)
    iz = wp.clamp(int(local[2] * cells), 0, _MORTON_CELLS - 1)
    key = (ix * _MORTON_CELLS + iy) * _MORTON_CELLS + iz
    previous = wp.atomic_add(counts, key % _CELL_BUCKETS, 1)
    if previous + 1 > _LBVH_CELL_LIMIT:
        crowded[0] = 1


@wp.func
def _unit_or_zero(v: wp.vec3):
    length = wp.length(v)
    if length > 1.0e-30:
        return v / length
    return wp.vec3(0.0)


@wp.func
def _ray_sphere(origin: wp.vec3, direction: wp.vec3, centre: wp.vec3, radius: float):
    """Nearest positive distance along the unit ``direction`` to the sphere, -1 when there is none."""
    oc = origin - centre
    b = wp.dot(oc, direction)
    c = wp.dot(oc, oc) - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return -1.0
    s = wp.sqrt(disc)
    t = -b - s
    if t > _HIT_EPS:
        return t
    t = -b + s
    if t > _HIT_EPS:
        return t
    return -1.0


@wp.func
def _trace(scene: _Scene, origin: wp.vec3, direction: wp.vec3):
    """First hit of a ray: ``(kind, distance, face or sphere index, bary_u, bary_v)``.

    ``bary_u`` and ``bary_v`` weigh the first and second vertex of the hit face.
    """
    kind = _KIND_BACKGROUND
    best = _NO_HIT
    index = int(-1)
    bary_u = float(0.0)
    bary_v = float(0.0)
    if scene.has_mesh != 0:
        query = wp.mesh_query_ray(scene.mesh, origin, direction, _NO_HIT)
        if query.result:
            best = query.t
            index = query.face
            bary_u = query.u
            bary_v = query.v
            a = scene.points[scene.indices[3 * index]]
            b = scene.points[scene.indices[3 * index + 1]]
            c = scene.points[scene.indices[3 * index + 2]]
            if wp.dot(wp.cross(b - a, c - a), direction) > 0.0:
                kind = _KIND_BACK
            else:
                kind = _KIND_FRONT
    for k in range(scene.sphere_count):
        t = _ray_sphere(origin, direction, scene.centres[k], scene.radii[k])
        if t > 0.0 and t < best:
            best = t
            index = k
            kind = _KIND_SPHERE
    if scene.has_ground != 0 and wp.abs(direction[1]) > 1.0e-12:
        t = (scene.ground_y - origin[1]) / direction[1]
        if t > _HIT_EPS and t < best:
            best = t
            index = -1
            kind = _KIND_GROUND
    return kind, best, index, bary_u, bary_v


@wp.func
def _background(direction: wp.vec3):
    y = direction[1]
    if y >= 0.0:
        return wp.lerp(_SKY_HORIZON, _SKY_TOP, wp.min(y * 1.5, 1.0))
    return wp.lerp(_SKY_HORIZON, _SKY_BELOW, wp.min(-y * 3.0, 1.0))


@wp.func
def _lit(camera: _Camera, normal: wp.vec3, direction: wp.vec3, albedo: wp.vec3, specular: float,
         shininess: float):
    """Ambient, key and fill diffuse light, and a white highlight of the key light."""
    diffuse = (_AMBIENT + _KEY * wp.max(wp.dot(normal, camera.key), 0.0)
               + _FILL * wp.max(wp.dot(normal, camera.fill), 0.0))
    half = wp.normalize(camera.key - direction)
    highlight = specular * wp.pow(wp.max(wp.dot(normal, half), 0.0), shininess)
    return albedo * diffuse + wp.vec3(highlight)


@wp.func
def _shade_cloth(scene: _Scene, camera: _Camera, direction: wp.vec3, distance: float, face: int,
                 bary_u: float, bary_v: float, back: bool):
    ia = scene.indices[3 * face]
    ib = scene.indices[3 * face + 1]
    ic = scene.indices[3 * face + 2]
    a = scene.points[ia]
    b = scene.points[ib]
    c = scene.points[ic]
    cross = wp.cross(b - a, c - a)
    double_area = wp.length(cross)
    geometric = _unit_or_zero(cross)
    bary_w = 1.0 - bary_u - bary_v
    smooth = (bary_u * _unit_or_zero(scene.normals[ia]) + bary_v * _unit_or_zero(scene.normals[ib])
              + bary_w * _unit_or_zero(scene.normals[ic]))
    # The smooth normal is only trusted when it stays near the face normal: across a sharp fold or a
    # flipped triangle the vertex normals cancel or point the wrong way.
    normal = geometric
    smooth_length = wp.length(smooth)
    if smooth_length > 1.0e-6:
        smooth = smooth / smooth_length
        if wp.dot(smooth, geometric) > 0.25:
            normal = smooth
    albedo = _FRONT_ALBEDO
    if back:
        normal = -normal
        albedo = _BACK_ALBEDO
    color = _lit(camera, normal, direction, albedo, 0.22, 40.0)
    if scene.wire != 0:
        # Distance from the hit point to each edge: the barycentric weight of the opposite vertex times
        # that vertex's height over the edge. Compared with the size of one output pixel at that distance.
        to_bc = bary_u * double_area / wp.max(wp.length(c - b), 1.0e-30)
        to_ca = bary_v * double_area / wp.max(wp.length(a - c), 1.0e-30)
        to_ab = bary_w * double_area / wp.max(wp.length(b - a), 1.0e-30)
        nearest = wp.min(wp.min(to_bc, to_ca), to_ab)
        pixels = nearest / wp.max(distance * camera.pixel_angle, 1.0e-30)
        color = color * wp.lerp(_WIRE_DARK, 1.0, wp.smoothstep(0.3, 0.8, pixels))
    return color


@wp.func
def _shade_sphere(scene: _Scene, camera: _Camera, origin: wp.vec3, direction: wp.vec3, distance: float,
                  index: int):
    normal = _unit_or_zero(origin + distance * direction - scene.centres[index])
    if wp.dot(normal, direction) > 0.0:
        normal = -normal
    return _lit(camera, normal, direction, _SPHERE_ALBEDO, 0.35, 60.0)


@wp.func
def _shade_ground(scene: _Scene, camera: _Camera, origin: wp.vec3, direction: wp.vec3, distance: float):
    p = origin + distance * direction
    cells = wp.floor(p[0] / scene.checker) + wp.floor(p[2] / scene.checker)
    parity = cells - 2.0 * wp.floor(0.5 * cells)
    albedo = wp.lerp(_GROUND_LIGHT, _GROUND_DARK, parity)
    # Average the two colours where one pixel covers about a checker cell (no moire far away).
    footprint = distance * camera.pixel_angle / wp.max(wp.abs(direction[1]), 0.02)
    albedo = wp.lerp(albedo, 0.5 * (_GROUND_LIGHT + _GROUND_DARK),
                     wp.clamp(footprint / scene.checker - 0.25, 0.0, 1.0))
    # Vertical shadow on the side the camera is on.
    side = 1.0
    if origin[1] < scene.ground_y:
        side = -1.0
    up = wp.vec3(0.0, side, 0.0)
    shadow_kind, shadow_t, shadow_index, shadow_u, shadow_v = _trace(
        scene, wp.vec3(p[0], scene.ground_y, p[2]) + _SHADOW_OFFSET * up, up)
    if shadow_kind != _KIND_BACKGROUND:
        albedo = albedo * _SHADOW
    fog = wp.exp(-(distance / scene.fade) * (distance / scene.fade))
    return wp.lerp(_background(direction), albedo, fog)


@wp.kernel
def _render_pixels(scene: _Scene, camera: _Camera, samples: int, image: wp.array2d(dtype=wp.vec3),
                   kinds: wp.array2d(dtype=wp.int32), depths: wp.array2d(dtype=float), write_aux: int):
    """One thread per output pixel: trace ``samples x samples`` rays, average in linear light, then gamma.

    Sub-sample ``(sy, sx)`` of pixel ``(row, col)`` goes through the image point
    ``(col + (sx + 0.5) / samples, row + (sy + 0.5) / samples)`` in pixel units, row 0 at the top. With
    ``write_aux`` its hit kind and distance go to ``kinds`` and ``depths`` at ``[row * samples + sy,
    col * samples + sx]``.
    """
    row, col = wp.tid()
    total = wp.vec3(0.0)
    step = 1.0 / float(samples)
    for sy in range(samples):
        for sx in range(samples):
            px = float(col) + (float(sx) + 0.5) * step
            py = float(row) + (float(sy) + 0.5) * step
            screen_x = (2.0 * px / camera.width - 1.0) * camera.tan_half * camera.aspect
            screen_y = (1.0 - 2.0 * py / camera.height) * camera.tan_half
            direction = wp.normalize(camera.forward + screen_x * camera.right + screen_y * camera.up)
            kind, distance, index, bary_u, bary_v = _trace(scene, camera.eye, direction)
            color = _background(direction)
            if kind == _KIND_FRONT or kind == _KIND_BACK:
                color = _shade_cloth(scene, camera, direction, distance, index, bary_u, bary_v,
                                     kind == _KIND_BACK)
            elif kind == _KIND_SPHERE:
                color = _shade_sphere(scene, camera, camera.eye, direction, distance, index)
            elif kind == _KIND_GROUND:
                color = _shade_ground(scene, camera, camera.eye, direction, distance)
            total = total + color
            if write_aux != 0:
                aux_row = row * samples + sy
                aux_col = col * samples + sx
                kinds[aux_row, aux_col] = kind
                if kind == _KIND_BACKGROUND:
                    depths[aux_row, aux_col] = -1.0
                else:
                    depths[aux_row, aux_col] = distance
    mean = total * (step * step)
    gamma = 1.0 / 2.2
    image[row, col] = wp.vec3(wp.pow(wp.clamp(mean[0], 0.0, 1.0), gamma),
                              wp.pow(wp.clamp(mean[1], 0.0, 1.0), gamma),
                              wp.pow(wp.clamp(mean[2], 0.0, 1.0), gamma))


def _as_numpy(values, dtype):
    if isinstance(values, wp.array):
        values = values.numpy()
    return np.asarray(values, dtype=dtype)


def _clean_mesh(positions, triangles):
    """Host copies of the mesh with the triangles that touch a non-finite or huge coordinate removed.

    Returns ``(points float32 [N, 3], faces int32 [T', 3])``; the bad points are set to 0.
    """
    points = _as_numpy(positions, np.float64).reshape(-1, 3)
    faces = _as_numpy(triangles, np.int64).reshape(-1, 3)
    if len(faces) and (faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("triangle indices out of range")
    good = np.isfinite(points).all(axis=1) & (np.abs(points) <= _COORDINATE_LIMIT).all(axis=1)
    keep = good[faces].all(axis=1) if len(faces) else np.zeros(0, dtype=bool)
    if not keep.all():
        warnings.warn(f"cloth_snapshot: {int((~keep).sum())} triangle(s) with a non-finite or huge coordinate "
                      "are not drawn", stacklevel=4)
    points = np.where(good[:, None], points, 0.0)
    return points.astype(np.float32), faces[keep].astype(np.int32)


def _spheres_array(spheres, warn=False):
    """``spheres`` as a float64 array [K, 4] of ``(x, y, z, radius)``, without the non-finite rows.

    Accepts a sequence of ``(centre, radius)`` pairs or of 4-tuples, or an array [K, 4] or [4]. With ``warn``
    a warning says how many rows were dropped.
    """
    if spheres is None:
        return np.zeros((0, 4))
    if isinstance(spheres, np.ndarray):
        rows = np.asarray(spheres, dtype=np.float64).reshape(-1, 4)
    else:
        rows = []
        for item in spheres:
            if len(item) == 2:
                centre, radius = item
                rows.append([*np.asarray(centre, dtype=np.float64).reshape(3), float(radius)])
            else:
                rows.append(np.asarray(item, dtype=np.float64).reshape(4))
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    finite = np.isfinite(rows).all(axis=1)
    if warn and not finite.all():
        warnings.warn(f"cloth_snapshot: {int((~finite).sum())} sphere(s) with a non-finite centre or radius are "
                      "not drawn", stacklevel=4)
    return rows[finite]


def _nice_checker(extent):
    """A round checker size, about a sixth of ``extent``, the horizontal extent of the cloth (0.1 if none)."""
    if not extent > 0.0:
        return 0.1
    target = extent / 6.0
    base = 10.0 ** math.floor(math.log10(target))
    return max(m * base for m in (1.0, 2.0, 5.0) if m * base <= target)


def _basis(forward, up):
    """Unit ``(forward, right, up)`` of a view along ``forward`` (any length) with ``up`` as the up hint."""
    forward = np.asarray(forward, dtype=np.float64).reshape(3)
    if np.linalg.norm(forward) == 0.0:
        raise ValueError("eye and target coincide")
    forward = forward / np.linalg.norm(forward)
    up = np.asarray(up, dtype=np.float64).reshape(3)
    if not np.isfinite(up).all():
        raise ValueError("up must be finite")
    right = np.cross(forward, up)
    if np.linalg.norm(right) <= 1.0e-6 * max(np.linalg.norm(up), 1.0e-30):
        # Looking along ``up``: take the world axis least aligned with the view as the up direction.
        right = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
    right /= np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def _camera(eye, target, up, fov, width, height):
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    if not (np.isfinite(eye).all() and np.isfinite(target).all()):
        # A non-finite camera gives an empty image with no error: refuse it (``_basis`` checks ``up``).
        raise ValueError("eye and target must be finite")
    forward, right, true_up = _basis(target - eye, up)
    if not 0.0 < fov < 180.0:
        raise ValueError("fov must be in (0, 180) degrees")
    tan_half = math.tan(math.radians(fov) / 2.0)

    def unit(v):
        return wp.vec3(*(v / np.linalg.norm(v)))

    camera = _Camera()
    camera.eye = wp.vec3(*eye)
    camera.forward = wp.vec3(*forward)
    camera.right = wp.vec3(*right)
    camera.up = wp.vec3(*true_up)
    camera.tan_half = tan_half
    camera.aspect = width / height
    camera.width = float(width)
    camera.height = float(height)
    camera.pixel_angle = 2.0 * tan_half / height
    # Both lights follow the camera, so that whatever side is seen is lit: the key from the upper left about
    # 50 degrees off the view axis (it showed small ripples best among the placements tried), the fill from
    # the right of the camera.
    camera.key = unit(-0.60 * forward + 0.65 * true_up - 0.45 * right)
    camera.fill = unit(-0.70 * forward + 0.60 * right - 0.25 * true_up)
    return camera, eye, target


def _bvh_constructor(points_wp, indices_wp, lower, upper, device):
    """BVH builder for the mesh: ``"lbvh"`` (fast GPU build), or ``"sah"`` when a Morton cell of the LBVH
    would hold more than ``_LBVH_CELL_LIMIT`` triangles (see ``_LBVH_CELL_LIMIT``).

    ``lower`` and ``upper`` are the bounds of the drawn vertices (float32), as Warp computes them.
    """
    if device.is_cpu:
        return "sah"  # Warp builds CPU meshes with SAH anyway
    lower = np.asarray(lower, dtype=np.float32)
    edges = (np.asarray(upper, dtype=np.float32) - lower) + np.float32(_WARP_EDGE_PADDING)
    counts = wp.zeros(_CELL_BUCKETS, dtype=wp.int32, device=device)
    crowded = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(_crowded_cells, dim=len(indices_wp) // 3,
              inputs=[points_wp, indices_wp, wp.vec3(*lower), wp.vec3(*(1.0 / edges)), counts, crowded],
              device=device)
    return "sah" if int(crowded.numpy()[0]) else "lbvh"


def _render(positions, triangles, *, eye, target, up, fov, size, spheres, ground_y, wire, samples, checker,
            device, aux):
    width, height = (int(s) for s in size)
    samples = int(samples)
    if width < 1 or height < 1 or samples < 1:
        raise ValueError("size and samples must be positive")
    device = wp.get_device(device)
    points, faces = _clean_mesh(positions, triangles)
    sphere_rows = _spheres_array(spheres, warn=True)
    camera, eye, target = _camera(eye, target, up, fov, width, height)

    scene = _Scene()
    mesh = None  # kept referenced until the image is read back: the kernel uses its BVH
    if len(faces):
        # Bounds of the drawn vertices (transposed: numpy reduces a contiguous axis much faster).
        drawn = np.bincount(faces.reshape(-1), minlength=len(points)) > 0
        coordinates = np.ascontiguousarray(points[drawn].T)
        lower, upper = coordinates.min(axis=1), coordinates.max(axis=1)
        points_wp = wp.array(points, dtype=wp.vec3, device=device)
        indices_wp = wp.array(faces.reshape(-1), dtype=wp.int32, device=device)
        normals_wp = wp.zeros(len(points), dtype=wp.vec3, device=device)
        wp.launch(_vertex_normals, dim=len(faces), inputs=[points_wp, indices_wp, normals_wp], device=device)
        constructor = _bvh_constructor(points_wp, indices_wp, lower, upper, device)
        mesh = wp.Mesh(points=points_wp, indices=indices_wp, bvh_constructor=constructor)
        scene.mesh = mesh.id
        scene.has_mesh = 1
    else:
        lower = upper = np.zeros(3)
        points_wp = wp.zeros(1, dtype=wp.vec3, device=device)
        indices_wp = wp.zeros(3, dtype=wp.int32, device=device)
        normals_wp = wp.zeros(1, dtype=wp.vec3, device=device)
        scene.mesh = 0
        scene.has_mesh = 0
    scene.points = points_wp
    scene.indices = indices_wp
    scene.normals = normals_wp
    count = len(sphere_rows)
    padded = np.zeros((max(count, 1), 4), dtype=np.float32)
    padded[:count] = sphere_rows
    scene.centres = wp.array(padded[:, :3], dtype=wp.vec3, device=device)
    scene.radii = wp.array(padded[:, 3], dtype=wp.float32, device=device)
    scene.sphere_count = count
    scene.has_ground = 0 if ground_y is None else 1
    scene.ground_y = 0.0 if ground_y is None else float(ground_y)
    size_xyz = upper.astype(np.float64) - lower.astype(np.float64)
    scene.checker = float(checker) if checker else _nice_checker(max(size_xyz[0], size_xyz[2]))
    extent = float(size_xyz.max()) if len(faces) else 1.0
    scene.fade = max(4.0 * extent, 3.0 * float(np.linalg.norm(target - eye)), 1.0e-3)
    scene.wire = 1 if wire else 0

    image = wp.empty((height, width), dtype=wp.vec3, device=device)
    aux_shape = (height * samples, width * samples) if aux else (1, 1)
    kinds = wp.zeros(aux_shape, dtype=wp.int32, device=device)
    depths = wp.zeros(aux_shape, dtype=wp.float32, device=device)
    wp.launch(_render_pixels, dim=(height, width),
              inputs=[scene, camera, samples, image, kinds, depths, 1 if aux else 0], device=device)
    rgb = np.clip(np.rint(image.numpy() * 255.0), 0, 255).astype(np.uint8)
    del mesh
    if aux:
        return rgb, kinds.numpy(), depths.numpy()
    return rgb, None, None


def render(path, positions, triangles, *, eye, target, up=(0.0, 1.0, 0.0), fov=40.0, size=(1280, 960),
           spheres=(), ground_y=None, wire=False, samples=2, checker=None, device=None):
    """Render a cloth state to a PNG and return the image.

    Args:
        path: output PNG file (its folder is created), or ``None`` to only return the image.
        positions: vertex positions [N, 3] (numpy or ``wp.array`` of ``wp.vec3``).
        triangles: vertex indices [T, 3] (numpy or ``wp.array``). Triangles with a non-finite coordinate, or
            one above 1e6 in magnitude, are skipped with a warning.
        eye, target, up: camera position, the point looked at, and the up direction (any vector not along
            the view; when it is along the view a world axis is used). All finite, or ValueError.
        fov: vertical field of view in degrees.
        size: ``(width, height)`` in pixels.
        spheres: ``(centre, radius)`` pairs (or ``(x, y, z, radius)`` rows) drawn as solid grey spheres.
            Spheres with a non-finite value are skipped with a warning.
        ground_y: height of a checkered ground plane, or ``None`` for no ground.
        wire: darken pixels near triangle edges.
        samples: ``samples x samples`` rays per pixel.
        checker: side of a ground checker cell in metres; by default a round number near a sixth of the
            horizontal extent of the cloth.
        device: Warp device, the default device by default.

    Returns:
        uint8 array [height, width, 3], RGB.
    """
    rgb, _, _ = _render(positions, triangles, eye=eye, target=target, up=up, fov=fov, size=size,
                        spheres=spheres, ground_y=ground_y, wire=wire, samples=samples, checker=checker,
                        device=device, aux=False)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, "RGB").save(path)
    return rgb


def render_buffers(positions, triangles, *, eye, target, up=(0.0, 1.0, 0.0), fov=40.0, size=(1280, 960),
                   spheres=(), ground_y=None, wire=False, samples=2, checker=None, device=None):
    """Like ``render`` without a file, also returning what each ray hit.

    Returns:
        ``(image, kinds, depths)``: the uint8 image [height, width, 3]; ``kinds`` int32 and ``depths`` float32,
        both [height * samples, width * samples], one entry per ray: ``KIND_*`` of the first hit and its
        distance from the eye (-1 for the background). Ray ``(r, c)`` goes through the image point
        ``((c + 0.5) / samples, (r + 0.5) / samples)`` in pixel units, row 0 at the top, with the vertical
        field of view ``fov`` spanning the image height.
    """
    return _render(positions, triangles, eye=eye, target=target, up=up, fov=fov, size=size, spheres=spheres,
                   ground_y=ground_y, wire=wire, samples=samples, checker=checker, device=device, aux=True)


def frame(positions, *, direction=(0.0, 0.6, 1.0), fov=40.0, size=(1280, 960), margin=1.1, spheres=(),
          up=(0.0, 1.0, 0.0)):
    """An ``(eye, target)`` that shows every finite vertex (and the spheres) from ``direction``.

    The target is the centre of the bounding box, moved across the view so that the image of the points is
    about centred. The eye is on ``direction`` from the target, at the smallest distance where every vertex,
    and the bounding box of each sphere, is inside the image with ``margin`` to spare (with 1.1 the point
    nearest to a border of the image keeps a tenth of its distance to the image centre line). Use the same
    ``fov``, ``size`` and ``up`` in ``render``.
    """
    away = np.asarray(direction, dtype=np.float64).reshape(3)
    if not (np.isfinite(away).all() and np.linalg.norm(away) > 0.0):
        raise ValueError("direction must be a finite non-zero vector")
    away = away / np.linalg.norm(away)
    points = _as_numpy(positions, np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1) & (np.abs(points) <= _COORDINATE_LIMIT).all(axis=1)]
    rows = _spheres_array(spheres)  # non-finite spheres are left out, as render leaves them out
    if len(rows):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
        boxes = rows[:, None, :3] + rows[:, None, 3:] * corners[None]
        points = np.concatenate((points, boxes.reshape(-1, 3)))
    if len(points) == 0:
        # Nothing to frame: look at the origin from ``direction``, one unit away.
        return tuple(float(v) for v in away), (0.0, 0.0, 0.0)
    low, high = points.min(axis=0), points.max(axis=0)
    target = 0.5 * (low + high)
    _, right, true_up = _basis(-away, up)
    tan_v = math.tan(math.radians(fov) / 2.0)
    tan_h = tan_v * size[0] / size[1]
    extent = max(float(np.linalg.norm(high - low)), 1.0e-3)

    def fit(target):
        offset = points - target
        along = offset @ away
        sideways, upward = offset @ right, offset @ true_up
        # A point at ``offset`` is at depth ``distance - along``; its sideways coordinates must stay within
        # depth * tan / margin.
        need = np.maximum(along + margin * np.abs(sideways) / tan_h, along + margin * np.abs(upward) / tan_v)
        distance = max(float(need.max()), float(along.max()) + 1.0e-3 * extent)
        return distance, distance - along, sideways, upward

    def centring_shift(depth, coordinate):
        # Sideways move of the camera that puts the two extreme points of the image symmetric about its centre.
        ratio = coordinate / depth
        high, low = np.argmax(ratio), np.argmin(ratio)
        return ((coordinate[high] * depth[low] + coordinate[low] * depth[high])
                / (depth[high] + depth[low]))

    # In perspective the near side of the box looks larger: move the target across the view a few times so
    # that the image of the points is centred, then fit the distance to the final target.
    for _ in range(4):
        distance, depth, sideways, upward = fit(target)
        target = target + centring_shift(depth, sideways) * right + centring_shift(depth, upward) * true_up
    distance, _, _, _ = fit(target)
    eye = target + away * distance
    return tuple(float(v) for v in eye), tuple(float(v) for v in target)


def contact_sheet(paths, out, columns=3, *, labels=None, background=(255, 255, 255)):
    """Tile images into one PNG, ``columns`` per row, with a small label under each.

    Args:
        paths: image files, or uint8 arrays [H, W, 3].
        out: output PNG file (its folder is created).
        columns: images per row.
        labels: one text per image; by default the file name without extension (the index for arrays).

    Returns:
        The tiled ``PIL.Image``.
    """
    images, names = [], []
    for k, item in enumerate(paths):
        if isinstance(item, np.ndarray):
            images.append(Image.fromarray(np.asarray(item, dtype=np.uint8)).convert("RGB"))
            names.append(str(k))
        else:
            with Image.open(item) as opened:
                images.append(opened.convert("RGB"))
            names.append(Path(item).stem)
    if not images:
        raise ValueError("contact_sheet needs at least one image")
    if labels is not None:
        names = [str(label) for label in labels]
    columns = max(1, min(int(columns), len(images)))
    rows = (len(images) + columns - 1) // columns
    cell_width = max(image.width for image in images)
    cell_height = max(image.height for image in images)
    font_size = max(12, min(28, cell_width // 40))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    band = font_size + 10
    sheet = Image.new("RGB", (columns * cell_width, rows * (cell_height + band)), background)
    draw = ImageDraw.Draw(sheet)
    for k, image in enumerate(images):
        x = (k % columns) * cell_width
        y = (k // columns) * (cell_height + band)
        sheet.paste(image, (x + (cell_width - image.width) // 2, y))
        text = names[k] if k < len(names) else ""
        text_width = draw.textlength(text, font=font)
        draw.text((x + (cell_width - text_width) / 2, y + cell_height + 4), text, fill=(30, 30, 30), font=font)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return sheet


def _load_state(path, frame_index):
    with np.load(path) as data:
        positions = np.asarray(data["positions"])
        if positions.ndim == 3:
            positions = positions[frame_index]
        triangles = np.asarray(data["triangles"] if "triangles" in data else data["faces"])
        spheres = np.asarray(data["spheres"]) if "spheres" in data else np.zeros((0, 4))
        ground_y = float(data["ground_y"]) if "ground_y" in data else None
    return positions, triangles, spheres, ground_y


def main(argv=None):
    """Command line entry point (see the module docstring)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sheet":
        parser = argparse.ArgumentParser(prog="cloth_snapshot.py sheet",
                                         description="Tile PNG files into one, with labels.")
        parser.add_argument("out")
        parser.add_argument("images", nargs="+")
        parser.add_argument("--columns", type=int, default=3)
        parser.add_argument("--labels", nargs="+", default=None)
        args = parser.parse_args(argv[1:])
        contact_sheet(args.images, args.out, args.columns, labels=args.labels)
        return 0

    parser = argparse.ArgumentParser(prog="cloth_snapshot.py",
                                     description="Render a cloth state (.npz) to a PNG with Warp ray casting.")
    parser.add_argument("state", help=".npz with positions [N, 3] or [F, N, 3] and triangles [T, 3]")
    parser.add_argument("out", help="output PNG")
    parser.add_argument("--eye", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--up", type=float, nargs=3, metavar=("X", "Y", "Z"), default=(0.0, 1.0, 0.0))
    parser.add_argument("--direction", type=float, nargs=3, metavar=("X", "Y", "Z"), default=(0.0, 0.6, 1.0),
                        help="view direction from the target when --eye is not given")
    parser.add_argument("--fov", type=float, default=40.0)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 960), metavar=("W", "H"))
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--wire", action="store_true")
    parser.add_argument("--ground-y", type=float, default=None, help="overrides ground_y of the file")
    parser.add_argument("--no-ground", action="store_true")
    parser.add_argument("--checker", type=float, default=None)
    parser.add_argument("--frame", type=int, default=-1, help="frame of a [F, N, 3] positions array")
    args = parser.parse_args(argv)

    wp.config.log_level = wp.LOG_WARNING
    positions, triangles, spheres, ground_y = _load_state(args.state, args.frame)
    if args.ground_y is not None:
        ground_y = args.ground_y
    if args.no_ground:
        ground_y = None
    eye, target = frame(positions, direction=args.direction, fov=args.fov, size=args.size, spheres=spheres,
                        up=args.up)
    if args.target is not None:
        # Keep the framing distance and direction around the given target.
        eye = tuple(np.asarray(args.target) + np.subtract(eye, target))
        target = args.target
    if args.eye is not None:
        eye = args.eye
    render(args.out, positions, triangles, eye=eye, target=target, up=args.up, fov=args.fov, size=args.size,
           spheres=spheres, ground_y=ground_y, wire=args.wire, samples=args.samples, checker=args.checker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
