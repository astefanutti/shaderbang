# SPDX-License-Identifier: Apache-2.0
"""Checks of a cloth state that do not depend on the solver: self-intersections and strain.

These run outside the solver's graph (they build a ``wp.Mesh`` and read results back).
"""

import numpy as np
import warp as wp


@wp.kernel(enable_backward=False)
def _find_crossings(mesh: wp.uint64, positions: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                    faces: wp.array2d[wp.int32], count: wp.array[wp.int32], found: wp.array2d[wp.int32]):
    """Candidate (edge, face) crossings, in float32 with a generous tolerance: the host confirms them."""
    e = wp.tid()
    i, j = edges[e, 0], edges[e, 1]
    p, q = positions[i], positions[j]
    pad = wp.vec3(1.0e-4)
    query = wp.mesh_query_aabb(mesh, wp.min(p, q) - pad, wp.max(p, q) + pad)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
        if a == i or a == j or b == i or b == j or c == i or c == j:
            continue
        pa, pb, pc = positions[a], positions[b], positions[c]
        normal = wp.cross(pb - pa, pc - pa)
        side_p = wp.dot(p - pa, normal)
        side_q = wp.dot(q - pa, normal)
        slack = 1.0e-4 * wp.length(normal)
        if (side_p > slack and side_q > slack) or (side_p < -slack and side_q < -slack):
            continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < found.shape[0]:
            found[slot, 0] = e
            found[slot, 1] = face


def _orient(u, v, w, x):
    """Six times the signed volume of each tetrahedron ``(u, v, w, x)`` in float64, and a bound on the
    rounding error of that value (ten times the bound of a careful analysis: the differences of float32
    coordinates are almost always exact in float64, and this covers those that are not)."""
    a, b, c = v - u, w - u, x - u
    value = np.einsum("ij,ij->i", np.cross(a, b), c)
    size = np.einsum("ij,ij->i", np.abs(a[:, [1, 2, 0]] * b[:, [2, 0, 1]]) + np.abs(a[:, [2, 0, 1]] * b[:, [1, 2, 0]]),
                     np.abs(c))
    return value, 1.0e-14 * size


def _orient_exact(u, v, w, x) -> int:
    """Sign of the volume of the tetrahedron ``(u, v, w, x)``, exactly: in integers, the coordinates (finite
    floats) written over the power of two that is their common denominator."""
    ratios = [float(t).as_integer_ratio() for point in (u, v, w, x) for t in point]
    scale = max(denominator for _, denominator in ratios)
    whole = [numerator * (scale // denominator) for numerator, denominator in ratios]
    u, v, w, x = (whole[k:k + 3] for k in (0, 3, 6, 9))
    a, b, c = ([s[k] - u[k] for k in range(3)] for s in (v, w, x))
    value = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
             + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return (value > 0) - (value < 0)


def _crosses(p, q, a, b, c) -> np.ndarray:
    """Whether each segment ``pq`` properly crosses its triangle ``abc`` (float64 [K, 3] each): bool [K].

    The two ends are strictly on either side of the triangle's plane, and the segment passes strictly
    inside the three edges: an end on the plane, or a segment through an edge or a corner, is a touch, not
    a crossing. The five orientation signs are taken in float64 where its rounding cannot change them and
    in exact arithmetic elsewhere, so the answer is exact for float32 coordinates (and for any float64
    coordinates whose products of three differences neither overflow nor underflow). A segment or a
    triangle with a coordinate that is not finite crosses nothing.
    """
    corners = ((a, b, c, p), (a, b, c, q), (p, q, a, b), (p, q, b, c), (p, q, c, a))
    crossing = np.isfinite(np.concatenate((p, q, a, b, c), axis=1)).all(axis=1)
    signs = np.zeros((5, len(p)), dtype=np.int64)
    sure = np.zeros((5, len(p)), dtype=bool)

    def rule_out(ks):
        """No crossing where signs that are known say so: an end on the plane, a segment through an edge's line, both
        ends on one side, or two edges passed on different sides."""
        for k in ks:
            crossing[sure[k] & (signs[k] == 0)] = False
            for m in ((1 - k,) if k < 2 else (2, 3, 4)):
                same = sure[k] & sure[m] & (signs[k] != 0)
                crossing[same & (signs[k] == signs[m] if k < 2 else signs[k] == -signs[m])] = False

    for ks in ((0, 1), (2, 3, 4)):
        rows = np.nonzero(crossing)[0]
        for k in ks:
            value, bound = _orient(*(points[rows] for points in corners[k]))
            signs[k, rows] = np.sign(value)
            sure[k, rows] = (np.abs(value) > bound) | (bound == 0.0)  # a bound of zero: every product was zero, exactly
        rule_out(ks)
    for row in np.nonzero(crossing & ~sure.all(axis=0))[0]:
        for k in range(5):
            if not sure[k, row]:
                signs[k, row] = _orient_exact(*(points[row] for points in corners[k]))
            if signs[k, row] == 0 or signs[k, row] == (signs[0, row] if k == 1 else -signs[2, row] if k > 2 else 0):
                crossing[row] = False
                break
    return crossing


def find_intersections(positions, model, capacity: int = 1 << 20) -> np.ndarray:
    """The (edge, triangle) pairs of the mesh that cross, pairs sharing a vertex excluded: int [K, 2].

    Candidates come from a float32 pass on the device; each is confirmed on the host in float64.
    ``capacity`` is a first guess: a flat sheet makes a candidate of every edge and its coplanar
    neighbours, and the pass is then run again with room for all of them. A flat sheet that is not
    horizontal can cost seconds: tilted about one of its grid lines, every candidate is level to the last
    bit without float64 knowing it, and is decided in exact arithmetic (a million of them for 300 x 300
    cells, a few microseconds each). No simulated state is like that.
    """
    d = model.device
    points = positions if isinstance(positions, wp.array) else wp.array(positions, dtype=wp.vec3, device=d)
    mesh = wp.Mesh(points=wp.clone(points), indices=wp.array(model.faces.ravel(), dtype=wp.int32, device=d))
    count = wp.zeros(1, dtype=wp.int32, device=d)
    while True:
        found = wp.zeros((max(capacity, 1), 2), dtype=wp.int32, device=d)
        count.zero_()
        wp.launch(_find_crossings, dim=len(model.edges),  # the mesh's edges (a model with room has more rows)
                  inputs=[mesh.id, points, model.edges_wp, model.faces_wp], outputs=[count, found], device=d)
        total = int(count.numpy()[0])
        if total <= found.shape[0]:
            break
        capacity = total
    candidates = found.numpy()[:total]
    x = points.numpy().astype(np.float64)
    keep = np.zeros(total, dtype=bool)
    for start in range(0, total, 1 << 18):  # bounded host memory
        part = candidates[start:start + (1 << 18)]
        ends, corners = model.edges[part[:, 0]], model.faces[part[:, 1]]
        keep[start:start + len(part)] = _crosses(x[ends[:, 0]], x[ends[:, 1]], x[corners[:, 0]], x[corners[:, 1]],
                                                 x[corners[:, 2]])
    return candidates[keep]


def count_intersections(positions, model) -> int:
    """Number of (edge, triangle) pairs of the mesh that cross. Zero: the surface does not pass through itself."""
    return len(find_intersections(positions, model))


def strain_summary(positions, model) -> dict:
    """Edge length over rest length: smallest, largest, and the 1st and 99th percentiles."""
    p = positions.numpy() if isinstance(positions, wp.array) else np.asarray(positions)
    ratios = model.edge_ratios(p)
    return {"min": float(ratios.min()), "p01": float(np.percentile(ratios, 1)),
            "p99": float(np.percentile(ratios, 99)), "max": float(ratios.max())}
