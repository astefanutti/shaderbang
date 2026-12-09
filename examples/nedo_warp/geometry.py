# SPDX-License-Identifier: Apache-2.0
#
# Geometric helpers shared by the energy, truncation and detection kernels.
#
# Adapted from NeDO (https://github.com/zhojyu/nedo, Apache-2.0), files
# nedo/collision/body.py and nedo/collision/separators.py, both themselves
# adapted from Newton (Copyright (c) 2025-2026 The Newton Developers, Apache-2.0).
# Changes: gathered in one module, no PyTorch; triangle_offset (from the triangle
# closest point of body.py) returns the point minus the closest point, with every
# candidate formed from the point.

import warp as wp

wp.set_module_options({"enable_backward": False})

SEPARATION_EPS = wp.constant(1.0e-6)
FP32_EPS = wp.constant(1.1920929e-7)
ULP_FACTOR = wp.constant(4.0)


@wp.func
def separation_eps(scale: float):
    """Smallest separation that float32 resolves at coordinates of magnitude ``scale`` [m]."""
    return wp.max(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale)


@wp.func
def coordinate_scale4(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    """``max(1, largest absolute coordinate of the four points)``."""
    m = wp.max(wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b))), wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d))))
    return wp.max(1.0, m)


@wp.func
def triangle_offset(a: wp.vec3, b: wp.vec3, c: wp.vec3, point: wp.vec3):
    """``point - closest point of the triangle abc`` and the barycentric coordinates of the closest point.

    The face region first, then the best clamped edge projection. Every candidate is formed and compared as an
    offset from ``point``, never as an absolute position. At coordinates of 3 m an absolute closest point is
    rounded by 2.4e-7 m: near a corner this picks the wrong edge and, for a gap of 1 to 10 um, tilts the
    separation by degrees.
    """
    ab = b - a
    ac = c - a
    ap = point - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(ap, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, ap), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return ap - (v * ab + w * ac), wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    offset = ap
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(ap)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            from_start = point - vertices[i]
            t = wp.clamp(wp.dot(from_start, edge) / length_sq, 0.0, 1.0)
            candidate = from_start - t * edge
            distance = wp.length_sq(candidate)
            if distance < best:
                best = distance
                offset = candidate
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return offset, bary


@wp.func
def in_closed_ring(a: int, b: int, offsets: wp.array[wp.int32], adjacency: wp.array[wp.int32]):
    """Whether ``b`` is ``a`` or one of its 1-ring neighbours (CSR adjacency of the model)."""
    if a == b:
        return True
    for k in range(offsets[a], offsets[a + 1]):
        if adjacency[k] == b:
            return True
    return False
