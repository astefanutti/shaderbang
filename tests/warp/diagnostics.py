# SPDX-License-Identifier: Apache-2.0
"""The self-intersections of a cloth, found apart from the solver (on a ``wp.Mesh``, read back to the host)."""

import numpy as np
import warp as wp

from shaderbang.warp.nedo.tear import _crosses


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
