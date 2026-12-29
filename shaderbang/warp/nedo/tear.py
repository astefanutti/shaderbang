# SPDX-License-Identifier: Apache-2.0
"""Tearing of a cloth along the edges of its mesh, as NeDO's fracture examples do it ("We cut an edge when the
stretch across it is larger than a threshold."; the release has no code for it).

The stretch across an edge is that of its two triangles in the direction that pulls them apart: in each triangle,
the length that the unit vector of its rest plane perpendicular to the edge has once deformed (``|F n|``), and of
the two triangles the smaller. An edge that only one of its triangles pulls on (a sliver beside a rest triangle)
is not cut: both sides must be pulled apart. Cloth held inside a solid is not tested (`stretch_across`).

A cut edge is no longer shared by its two triangles once its ends are doubled. A vertex is doubled where the cut
edges at it split the fan of triangles round it into parts (one copy for each part, the first part keeping the
vertex): an edge cut inside the sheet opens nothing until a second cut, or the rim, meets it at one of its ends;
until then it stays cut, waiting (:attr:`Tearing.waiting`). The mesh that results is like any other: the caller
makes its model, its solver and its drawing anew from it (``driver.ClothDriver.remesh``).
"""

import numpy as np
import warp as wp

from . import energy as _energy
from .model import side_keys, sorted_sides

wp.set_module_options({"enable_backward": False})


def shared_edges(faces: np.ndarray, vertex_count: int):
    """The edges that two faces share, each once: ``(sides, pairs)``.

    ``sides`` int32 [E, 2, 3]: for each edge, in each of its two faces, the edge's two vertices and the opposite
    one, ``(p, q, o)`` (the same ``p, q`` on both sides); ``pairs`` int64 [E, 2]: the two faces, the smaller first.
    """
    key, face, opposite, start, count = sorted_sides(faces, vertex_count)
    two = start[count == 2]
    sides = np.empty((len(two), 2, 3), dtype=np.int32)
    for s, at in enumerate((two, two + 1)):
        sides[:, s, 0], sides[:, s, 1], sides[:, s, 2] = key[at] // vertex_count, key[at] % vertex_count, opposite[at]
    pairs = np.stack((face[two], face[two + 1]), axis=1)
    return sides, np.sort(pairs, axis=1)


class Fans:
    """The triangles round each vertex of a mesh, for the mesh and every mesh that cuts make of it. A cut renames
    corners of triangles to copies of their vertex: the triangles round a vertex are then some of those round the
    vertex it is a copy of (its root), and nothing has to be made again."""

    def __init__(self, faces: np.ndarray, vertex_count: int):
        corners = np.asarray(faces, dtype=np.int64).ravel()
        self.corners = np.argsort(corners, kind="stable")  # corner c of triangle f is 3 f + c
        self.offsets = np.concatenate(([0], np.cumsum(np.bincount(corners, minlength=vertex_count))))

    def corners_of(self, faces: np.ndarray, vertices: np.ndarray, roots: np.ndarray):
        """``(k, face, corner)``: the corners of ``faces`` (the mesh as it is) at each vertex ``vertices[k]``, a copy
        of ``roots[k]``, by ``k``, then by triangle."""
        start, count = self.offsets[roots], self.offsets[roots + 1] - self.offsets[roots]
        k = np.repeat(np.arange(len(roots)), count)
        at = self.corners[np.repeat(start - (np.cumsum(count) - count), count) + np.arange(len(k))]
        face, corner = at // 3, at % 3
        mine = faces[face, corner] == vertices[k]
        return k[mine], face[mine], corner[mine]


def across_coefficients(rest: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """``(a, b)`` of each side [E, 2, 2] float32: the unit vector of the side's rest plane perpendicular to its edge
    is ``a (q - p) + b (o - p)`` in rest positions, so that ``|a (x_q - x_p) + b (x_o - x_p)|`` is the stretch
    across the edge in the deformed positions ``x``."""
    rest = np.asarray(rest, dtype=np.float64)
    p, q, o = rest[sides[..., 0]], rest[sides[..., 1]], rest[sides[..., 2]]
    edge, other = q - p, o - p
    along = np.einsum("...i,...i->...", other, edge) / np.einsum("...i,...i->...", edge, edge)
    height = np.linalg.norm(other - along[..., None] * edge, axis=-1)
    b = 1.0 / height
    return np.stack((-along * b, b), axis=-1).astype(np.float32)


@wp.func
def held_inside(point: wp.vec3, colliders: wp.array[_energy.Collider]):
    """1 when ``point`` is deeper inside a collider than its contact radius, or under the flat face of a cut sphere
    (lower than its contact radius above the face, and farther than that radius inside its rim), else 0."""
    for c in range(colliders.shape[0]):
        collider = colliders[c]
        if collider.kind == _energy.COLLIDER_NONE:
            continue
        reach = collider.contact_radius
        distance, normal, motion = _energy.collider_surface(collider, point)
        if distance < -reach:
            return 1
        if collider.kind == _energy.COLLIDER_CUT_SPHERE and collider.cut < collider.radius:
            level, across = _energy.face_offset(collider, point)
            if level > -reach and wp.length(across) < _energy.face_rim(collider) - reach:
                return 1
    return 0


@wp.kernel
def stretch_across(x: wp.array[wp.vec3], sides: wp.array3d[wp.int32], coefficients: wp.array3d[float],
                   threshold: float, colliders: wp.array[_energy.Collider], count: wp.array[wp.int32],
                   found: wp.array[wp.int32], found_stretch: wp.array[float]):
    """The shared edges whose stretch across passes ``threshold`` and whose middle no collider holds
    (`held_inside`): their indices and stretches in ``found`` and ``found_stretch`` (in no order), their number in
    ``count`` (it can pass the capacity of the lists)."""
    e = wp.tid()
    least = float(1.0e30)
    for s in range(2):
        p = x[sides[e, s, 0]]
        across = coefficients[e, s, 0] * (x[sides[e, s, 1]] - p) + coefficients[e, s, 1] * (x[sides[e, s, 2]] - p)
        least = wp.min(least, wp.length(across))
    if least > threshold:
        if held_inside(0.5 * (x[sides[e, 0, 0]] + x[sides[e, 0, 1]]), colliders) == 0:
            slot = wp.atomic_add(count, 0, 1)
            if slot < found.shape[0]:
                found[slot] = e
                found_stretch[slot] = least


@wp.kernel
def _put_rows(rows: wp.array[wp.int32], new_sides: wp.array3d[wp.int32], new_coefficients: wp.array3d[float],
              sides: wp.array3d[wp.int32], coefficients: wp.array3d[float]):
    """Row ``rows[k]`` of the search's tables takes row ``k`` of the new ones."""
    k = wp.tid()
    for i in range(2):
        for j in range(3):
            sides[rows[k], i, j] = new_sides[k, i, j]
        for j in range(2):
            coefficients[rows[k], i, j] = new_coefficients[k, i, j]


def _still_shared(faces: np.ndarray, pairs) -> set:
    """The pairs ``(f, g)`` whose faces still share two vertices."""
    if not pairs:
        return set()
    both = np.array(list(pairs), dtype=np.int64)
    common = (faces[both[:, 0]][:, :, None] == faces[both[:, 1]][:, None, :]).sum(axis=(1, 2))
    return set(map(tuple, both[common == 2].tolist()))


def splits(faces: np.ndarray, cut: set, vertices, fans: dict) -> dict:
    """The vertices of ``vertices`` where the cut edges split the fan of faces round them into parts, each with its
    parts (lists of faces, the largest first, the one with the smallest face among equals: the first keeps the
    vertex). ``cut``: face pairs ``(f, g)``, ``f < g``, whose shared edge is cut. Whether a vertex splits depends only
    on the cut edges at it. ``fans``: the faces round each of ``vertices``, sorted."""
    faces = np.asarray(faces, dtype=np.int64)
    vertices = np.asarray(sorted(vertices), dtype=np.int64)
    round_each = [fans.get(v, []) for v in vertices.tolist()]
    face = np.array([f for fan in round_each for f in fan], dtype=np.int64)
    if not len(face):
        return {}
    at = np.repeat(np.arange(len(vertices)), [len(fan) for fan in round_each])
    count = len(face)
    # Two faces round a vertex are neighbours when they share another vertex too: each row has two others.
    corner = np.argmax(faces[face] == vertices[at][:, None], axis=1)
    others = np.concatenate((faces[face, (corner + 1) % 3], faces[face, (corner + 2) % 3]))
    key = np.tile(at, 2) * (int(faces.max()) + 1) + others
    order = np.argsort(key, kind="stable")
    same = key[order[1:]] == key[order[:-1]]
    one, two = order[:-1][same], order[1:][same]
    f, g = face[one % count], face[two % count]
    if cut:
        pairs = np.array(list(cut), dtype=np.int64)
        joined = ~np.isin(np.minimum(f, g) * len(faces) + np.maximum(f, g), pairs[:, 0] * len(faces) + pairs[:, 1])
        one, two = one[joined], two[joined]
    beside = np.tile(np.arange(count), 2)  # a row's neighbour across each of its two others, or itself
    beside[one], beside[two] = two % count, one % count
    first = np.arange(count)  # the first row of each row's part: its smallest face
    while True:
        lower = np.minimum(first, np.minimum(first[beside[:count]], first[beside[count:]]))
        if np.array_equal(lower, first):
            break
        first = lower
    heads = np.nonzero(first == np.arange(count))[0]
    split = np.bincount(at[heads], minlength=len(vertices)) >= 2
    out = {int(v): {} for v in vertices[split]}
    rows = np.nonzero(split[at])[0]
    for v, head, f in zip(vertices[at[rows]].tolist(), first[rows].tolist(), face[rows].tolist()):
        out[v].setdefault(head, []).append(f)
    return {v: sorted(parts.values(), key=lambda part: (-len(part), part[0])) for v, parts in out.items()}


def double(faces: np.ndarray, vertex_count: int, cut: set, split: dict, chosen):
    """The mesh with the vertices of ``chosen`` (keys of ``split``, from `splits`) doubled: ``(faces, origin,
    waiting)``: the new faces (the same faces, in the same order, some corners renamed), ``origin`` int64 [N']: the
    vertex each vertex of the new mesh is a copy of (``origin[i] = i`` for the first ``vertex_count``), and the pairs of
    ``cut`` that still share their edge (neither end split between them)."""
    parts = [(v, part) for v in sorted(chosen) for part in split[v][1:]]
    copies = np.array([v for v, _ in parts], dtype=np.int64)
    renamed = np.array([f for _, part in parts for f in part], dtype=np.int64)
    copy = np.repeat(np.arange(len(parts)), [len(part) for _, part in parts])
    corner = np.argmax(faces[renamed] == copies[copy][:, None], axis=1)
    faces = np.array(faces, dtype=np.int32)
    faces[renamed, corner] = vertex_count + copy
    origin = np.concatenate((np.arange(vertex_count, dtype=np.int64), copies))
    return faces, origin, _still_shared(faces, cut)


LIP_GAP = 1.0e-5
"""How far apart the two lips of a fresh cut start [m] (`open_lips`): a limit of the method, above DAT's separation
tolerance (1e-6 m) and the rounding of float32 at the cloth's coordinates (2.4e-7 m at 3 m), and far below the
contact radius."""


@wp.func
def _apart_along(axis: wp.vec3, p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, slack: float):
    """Whether the segment ``pq`` and the triangle ``(0, a, b)`` are farther apart than ``slack`` along ``axis`` (any
    length; one of no length tells nothing)."""
    size = wp.length(axis)
    if size < 1.0e-20:
        return False
    along_p = wp.dot(axis, p)
    along_q = wp.dot(axis, q)
    along_a = wp.dot(axis, a)
    along_b = wp.dot(axis, b)
    room = slack * size
    return (wp.min(along_p, along_q) > wp.max(wp.max(along_a, along_b), 0.0) + room
            or wp.max(along_p, along_q) < wp.min(wp.min(along_a, along_b), 0.0) - room)


@wp.func
def _boxes_apart(least: wp.vec3, most: wp.vec3, low: wp.vec3, high: wp.vec3):
    """Whether two boxes do not meet (they do not either when a side of ``low`` or ``high`` is not a number)."""
    return not (least[0] <= high[0] and most[0] >= low[0] and least[1] <= high[1] and most[1] >= low[1]
                and least[2] <= high[2] and most[2] >= low[2])


@wp.func
def _within(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, slack: float):
    """False only when the segment ``pq`` and the triangle ``abc`` are farther apart than ``slack``: along the
    triangle's normal, or along a direction perpendicular to the segment and to a side of the triangle."""
    u, v = b - a, c - a
    s, t = p - a, q - a
    d = t - s
    return not (_apart_along(wp.cross(u, v), s, t, u, v, slack) or _apart_along(wp.cross(d, u), s, t, u, v, slack)
                or _apart_along(wp.cross(d, v), s, t, u, v, slack)
                or _apart_along(wp.cross(d, v - u), s, t, u, v, slack))


BLOCK = 16
"""Parts of a block of `near_pairs`: a triangle looks at the parts of a block when it meets the box round them. Any
number finds the same pairs."""


@wp.kernel
def _near_pairs(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], parts: wp.array[wp.vec3i],
                block_lo: wp.array[wp.vec3], block_hi: wp.array[wp.vec3], lo: wp.vec3, hi: wp.vec3, slack: float,
                count: wp.array[wp.int32], found: wp.array[wp.vec2i]):
    """The pairs of a part and a primitive of the mesh that may come within ``slack`` of each other: a part that is an
    edge ``(p, q, -1)`` and a triangle, a part that is a triangle and a side of a triangle; none that share a vertex.
    ``found``: the part and ``3 f + k`` (triangle ``f``; for a triangle part its side ``k``, from corner ``k`` to the
    next), in no order; ``count`` can pass the length of ``found``. ``block_lo``, ``block_hi``: the box round each
    `BLOCK` parts, in their order; ``lo``, ``hi``: the box round all of them."""
    f = wp.tid()
    corner = wp.vec3i(faces[f, 0], faces[f, 1], faces[f, 2])
    a, b, c = x[corner[0]], x[corner[1]], x[corner[2]]
    least, most = wp.min(a, wp.min(b, c)) - wp.vec3(slack), wp.max(a, wp.max(b, c)) + wp.vec3(slack)
    if not (wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c)):
        return
    if _boxes_apart(least, most, lo, hi):
        return
    for block in range(block_lo.shape[0]):
        if _boxes_apart(least, most, block_lo[block], block_hi[block]):
            continue
        for k in range(BLOCK * block, wp.min(BLOCK * (block + 1), parts.shape[0])):
            part = parts[k]
            p, q = x[part[0]], x[part[1]]
            r = q
            if part[2] >= 0:
                r = x[part[2]]
            if _boxes_apart(least, most, wp.min(p, wp.min(q, r)), wp.max(p, wp.max(q, r))):
                continue
            if part[2] < 0:
                if (corner[0] == part[0] or corner[1] == part[0] or corner[2] == part[0] or corner[0] == part[1]
                        or corner[1] == part[1] or corner[2] == part[1]):
                    continue
                if _within(p, q, a, b, c, slack):
                    slot = wp.atomic_add(count, 0, 1)
                    if slot < found.shape[0]:
                        found[slot] = wp.vec2i(k, 3 * f)
            else:
                for side in range(3):
                    u, v = corner[side], corner[(side + 1) % 3]
                    if (u == part[0] or u == part[1] or u == part[2] or v == part[0] or v == part[1] or v == part[2]):
                        continue
                    if _within(x[u], x[v], p, q, r, slack):
                        slot = wp.atomic_add(count, 0, 1)
                        if slot < found.shape[0]:
                            found[slot] = wp.vec2i(k, 3 * f + side)


def near_pairs(positions: np.ndarray, faces: np.ndarray, parts: np.ndarray, slack: float, capacity: int = 1 << 14):
    """The pairs that `_near_pairs` finds, int [P, 2] (it waits for the device). Parts that are near each other are best
    given one after the other."""
    x = wp.array(np.ascontiguousarray(positions, dtype=np.float32), dtype=wp.vec3)
    tri = wp.array(np.ascontiguousarray(faces, dtype=np.int32), dtype=wp.int32)
    corners = positions[np.where(parts < 0, parts[:, :1], parts)]
    starts = np.arange(0, len(parts), BLOCK)
    # fmin and fmax leave out coordinates that are not numbers
    block_lo = np.fmin.reduceat(np.fmin.reduce(corners, axis=1), starts, axis=0)
    block_hi = np.fmax.reduceat(np.fmax.reduce(corners, axis=1), starts, axis=0)
    lo, hi = np.fmin.reduce(block_lo, axis=0), np.fmax.reduce(block_hi, axis=0)
    parts_wp = wp.array(np.ascontiguousarray(parts, dtype=np.int32), dtype=wp.vec3i)
    block_lo, block_hi = (wp.array(box.astype(np.float32), dtype=wp.vec3) for box in (block_lo, block_hi))
    while True:
        count, found = wp.zeros(1, dtype=wp.int32), wp.empty(capacity, dtype=wp.vec2i)
        wp.launch(_near_pairs, dim=len(faces), inputs=[x, tri, parts_wp, block_lo, block_hi, wp.vec3(*lo.tolist()),
                                                       wp.vec3(*hi.tolist()), slack], outputs=[count, found])
        total = int(count.numpy()[0])
        if total <= capacity:
            return found[:total].numpy() if total else np.zeros((0, 2), dtype=np.int32)
        capacity = total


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


def open_lips(positions: np.ndarray, faces: np.ndarray, old_faces: np.ndarray, origin: np.ndarray,
              gap: float = LIP_GAP):
    """The positions of a mesh that `double` just made from ``old_faces``, with each doubled vertex's copies
    moved apart: the two lips of each cut start apart. Returns ``(positions, shut)``, ``shut`` the set of doubled
    vertices whose copies were left where they were (see below).

    At zero distance a pair imposes nothing on the truncation (`dat.truncation`: the two primitives touch), so lips that
    start where they were joined can pass through each other in the first steps after the cut. Each copy goes
    ``gap`` into its own triangles, along the inward normals of its lips (the edges that it alone has now), or
    else along the difference of the mean directions of its own triangles and of the other copies'. A move is
    kept when it takes every two copies of the vertex at least half of ``gap`` apart, and no edge or triangle at
    the copies then crosses the mesh (checked exactly against every triangle and edge whose box meets theirs):
    where the cloth is folded at the vertex, or pressed onto other cloth, a move can put an edge through a
    triangle near the vertex. The first condition matters where a copy has no lip of its own (a part whose edges
    at the vertex were already open, as when the vertex was held while the other ends of its cuts were split): it
    does not move along the lips, and two such copies would start at the same point. When neither move passes,
    that vertex's copies stay where they were: lips that start at zero distance can cross, so the caller should
    not double that vertex yet (`Tearing.cut` holds it back).
    """
    moved = np.array(positions, dtype=np.float32)
    origin = np.asarray(origin, dtype=np.int64)
    count, old_count = len(origin), int(np.max(old_faces)) + 1
    if count == old_count:
        return moved, set()
    # the groups (the doubled vertices, each with its copies), and their members, group after group
    copies = np.arange(old_count, count)
    vertices, group_of_copy = np.unique(origin[copies], return_inverse=True)
    groups = len(vertices)
    group_of = np.concatenate((np.arange(groups), group_of_copy))
    order = np.argsort(group_of, kind="stable")
    members, group_of = np.concatenate((vertices, copies))[order], group_of[order]
    sizes = np.bincount(group_of)
    starts = np.cumsum(sizes) - sizes
    member_of = np.full(count, -1, dtype=np.int64)
    member_of[members] = group_of
    slot = np.full(count, -1, dtype=np.int64)
    slot[members] = np.arange(len(members))

    # A lip has a doubled vertex or a copy at one of its ends at least: only the edges at those are looked at
    # (all the faces of such an edge are then among them, so that its count is exact). They are the edges of the
    # faces at a doubled vertex (the same rows before and after the split), in the faces' order.
    doubled = np.zeros(old_count, dtype=bool)
    doubled[vertices] = True
    a, b, c = np.take(doubled, old_faces).T
    rows = np.nonzero(a | b | c)[0]
    near_corner = np.asarray(faces)[rows].astype(np.int64)
    old_keys, old_p, old_q, _ = side_keys(old_faces[rows], old_count)
    unique, times = np.unique(old_keys[doubled[old_p] | doubled[old_q]], return_counts=True)
    shared_before = unique[times == 2]
    keys, p, q, o = side_keys(near_corner, count)
    near = (slot[p] >= 0) | (slot[q] >= 0)
    keys, p, q, o = keys[near], p[near], q[near], o[near]
    unique, once, times = np.unique(keys, return_index=True, return_counts=True)
    edges = np.stack((p[once], q[once], np.full(len(once), -1)), axis=1)  # each edge at a member once
    before = np.minimum(origin[p], origin[q]) * old_count + np.maximum(origin[p], origin[q])
    lip = np.isin(keys, unique[times == 1]) & np.isin(before, shared_before)
    p, q, o = p[lip], q[lip], o[lip]

    def place(at):
        """The vertices ``at`` as the solver gets them (float32), in float64."""
        return moved[at].astype(np.float64)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-30)

    from_p = place(p)
    along = unit(place(q) - from_p)
    inward = place(o) - from_p
    inward = unit(inward - np.einsum("ij,ij->i", inward, along)[:, None] * along)
    hint = np.zeros((len(members), 3))
    for end in (p, q):
        at = slot[end]
        np.add.at(hint, at[at >= 0], inward[at >= 0])

    # each member's own triangles, and the mean of the directions to their other corners
    at_member = slot[near_corner]
    row, col = np.nonzero(at_member >= 0)
    pairs = np.unique((at_member[row, col][:, None] * count + near_corner[row]).ravel())
    owner, other = pairs // count, pairs % count
    others = other != members[owner]
    owner, other = owner[others], other[others]
    direction = unit(place(other) - place(origin[members[owner]]))
    spread = np.zeros((len(members), 3))
    np.add.at(spread, owner, direction)
    spread /= np.bincount(owner, minlength=len(members))[:, None]
    # every two members of a group: the i-th and the j-th of the groups that have as many
    twos = [(starts[both] + i, starts[both] + j, both) for j in range(int(sizes.max())) for i in range(j)
            for both in [np.nonzero(sizes > j)[0]]]
    rest = np.zeros_like(spread)  # the sum over the other members of the group
    for i, j, _ in twos:
        rest[i] += spread[j]
        rest[j] += spread[i]
    mean = spread - rest / (sizes[group_of] - 1)[:, None]
    trials = np.stack((gap * unit(hint), gap * unit(mean), np.zeros((len(members), 3))))

    # a move that leaves two members of a group nearer than half the gap is not tried
    usable = np.ones((groups, 3), dtype=bool)
    for i, j, both in twos:
        usable[both, :2] &= (np.linalg.norm(trials[:2, i] - trials[:2, j], axis=-1) >= 0.5 * gap).T

    # An edge can cross a triangle after the moves only if the two come within twice the gap of each other before them
    # (a move takes a vertex ``gap`` away, and float32 rounds it by far less): only such pairs, one of the two at a
    # copy, are tested. They are found once, on the device, the parts near one vertex after the other.
    parts = np.concatenate((edges, near_corner))
    parts = parts[np.argsort(np.where(parts < 0, -1, member_of[parts]).max(axis=1), kind="stable")]
    reach = np.abs(moved[near_corner])
    largest = float(reach.max(initial=0.0, where=np.isfinite(reach)))
    found = near_pairs(moved, faces, parts, 2.0 * gap + 1.0e-6 * max(1.0, largest))
    k, f, side = found[:, 0], found[:, 1] // 3, found[:, 1] % 3
    of_edge = (parts[k, 2] < 0)[:, None]
    ends = np.where(of_edge, parts[k, :2], np.stack((faces[f, side], faces[f, (side + 1) % 3]), axis=1))
    tris = np.where(of_edge, faces[f], parts[k])
    pair_group = member_of[np.concatenate((ends, tris), axis=1)]  # [P, 5], -1: not a group

    # Each group's move: along its lips (0), else along the means (1), else none (2), until nothing crosses. A group
    # whose copies cross something takes its next move; the pairs at the groups that changed are looked at again.
    choice = np.argmax(usable, axis=1)
    start = place(members)
    hit = np.zeros(len(pair_group), dtype=bool)
    look = np.ones(len(pair_group), dtype=bool)
    while True:
        # Checked as the solver gets them, in float32: lips folded flat onto each other can cross by its last bit.
        moved[members] = (start + trials[choice[group_of], np.arange(len(members))]).astype(np.float32)
        seg, tri = place(ends[look]), place(tris[look])
        hit[look] = _crosses(seg[:, 0], seg[:, 1], tri[:, 0], tri[:, 1], tri[:, 2])
        failed = np.zeros(groups + 1, dtype=bool)  # the last one for -1: not a group
        failed[pair_group[hit]] = True
        failed[:-1] &= choice < 2
        failed[-1] = False
        if not failed.any():
            break
        first = choice == 0
        choice = np.where(failed[:-1], np.where(first & usable[:, 1], 1, 2), choice)
        look = failed[pair_group].any(axis=1)
    return moved, set(vertices[choice == 2].tolist())


class Tearing:
    """Cuts a cloth along its edges where the stretch across them passes ``threshold``.

    Args:
        rest: rest positions [N, 3] of the whole cloth.
        faces: int [T, 3] of the whole cloth.
        threshold: the stretch across an edge (deformed over rest length of the rest plane's perpendicular to it)
            beyond which it is cut.
        capacity: most edges read back from one search; more are cut at the next ones.
        every: time steps of the cloth from one search of :meth:`ran` to the next.

    :meth:`ran` (or :meth:`launch`) and :meth:`found` search the cloth's positions on the device; :meth:`cut` changes
    the mesh. ``faces``, ``rest`` and ``root`` (the vertex of the whole cloth each vertex is a copy of) describe the
    mesh as it is.
    """

    def __init__(self, rest, faces, threshold: float, *, capacity: int = 4096, every: int = 1, device=None):
        self.device = wp.get_device(device)
        self.threshold = float(threshold)
        self.every = self.until_search = int(every)
        self.whole_rest = np.ascontiguousarray(rest, dtype=np.float32).reshape(-1, 3)
        self.whole_faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
        self._count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._found = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self._found_stretch = wp.zeros(capacity, dtype=float, device=self.device)
        pinned = self.device.is_cuda
        self._host = [wp.zeros_like(array, device="cpu", pinned=pinned)
                      for array in (self._count, self._found, self._found_stretch)]
        self._no_colliders = wp.zeros(1, dtype=_energy.Collider, device=self.device)
        self._whole_fans = Fans(self.whole_faces, len(self.whole_rest))
        self.reset()

    def reset(self):
        """The whole cloth again."""
        self.faces = self.whole_faces.copy()
        self.rest = self.whole_rest.copy()
        self.root = np.arange(len(self.rest), dtype=np.int64)
        self.waiting = set()
        self.held = set()
        """Vertices that cuts split but that are not doubled yet: their lips could not start apart (`open_lips`)."""
        self._ring_v, self._ring_u = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self._ring_x = np.zeros((0, 3), dtype=np.float32)
        """Where each held vertex's ring (it and the vertices of the faces round it) was at its last try."""
        self._tables()

    @property
    def torn(self) -> bool:
        return len(self.rest) != len(self.whole_rest) or bool(self.waiting)

    def _tables(self, old_faces=None):
        """The shared edges of the mesh and what the search reads of them, in no order. With ``old_faces`` (the faces
        before the last change, the same faces with some corners renamed), only the rows of the edges of the faces that
        changed are written again: a cut opens shared edges and makes none, so the new rows take the place of the old
        ones, and the last rows fill the places left."""
        if old_faces is None or not len(getattr(self, "sides", ())):
            self._all_sides, self._all_pairs = shared_edges(self.faces, len(self.rest))
            self._all_coefficients = across_coefficients(self.rest, self._all_sides)
            self._all_cut = self._waits(self._all_pairs)
            self._row_of = np.full((len(self.faces), 3), -1, dtype=np.int64)  # of the edge opposite each corner
            self._note_rows(np.arange(len(self._all_pairs)))
            self._sides_wp = wp.array(self._all_sides, dtype=wp.int32, device=self.device)
            self._coefficients_wp = wp.array(self._all_coefficients, dtype=float, device=self.device)
            self._shown(len(self._all_pairs))
            return
        a, b, c = (self.faces != old_faces).T
        changed = np.nonzero(a | b | c)[0]
        stale = np.unique(self._row_of[changed])
        stale = stale[stale >= 0]
        subset = np.unique(np.concatenate((changed, self._pairs[stale].ravel())))
        sides, pairs = shared_edges(self.faces[subset], len(self.rest))
        pairs = subset[pairs]
        fresh = np.isin(pairs, changed).any(axis=1)
        sides, pairs = sides[fresh], pairs[fresh]
        count = len(self._pairs) - (len(stale) - len(pairs))  # the rows after the cut
        last = np.arange(count, len(self._pairs))
        last = last[~np.isin(last, stale)]
        at = self._pairs[stale].ravel()
        noted = self._row_of[at]
        noted[np.isin(noted, stale)] = -1
        self._row_of[at] = noted
        free = stale[stale < count]
        into, moved = free[:len(pairs)], free[len(pairs):]
        for table, new in ((self._all_sides, sides), (self._all_pairs, pairs), (self._all_cut, self._waits(pairs)),
                           (self._all_coefficients, across_coefficients(self.rest, sides))):
            table[moved] = table[last]
            table[into] = new
        rows = np.concatenate((into, moved))
        self._note_rows(rows)
        if len(rows):
            d = self.device
            wp.launch(_put_rows, dim=len(rows),
                      inputs=[wp.array(rows, dtype=wp.int32, device=d),
                              wp.array(self._all_sides[rows], dtype=wp.int32, device=d),
                              wp.array(self._all_coefficients[rows], dtype=float, device=d)],
                      outputs=[self._sides_wp, self._coefficients_wp], device=d)
        self._shown(count)

    def _shown(self, count):
        """The tables' first ``count`` rows are the mesh's shared edges."""
        self.sides, self._pairs = self._all_sides[:count], self._all_pairs[:count]
        self._cut = self._all_cut[:count]

    def _waits(self, pairs):
        """Which of the shared edges ``pairs`` are cut and wait to open."""
        if not self.waiting:
            return np.zeros(len(pairs), dtype=bool)
        count = len(self.faces)
        waiting = np.array(sorted(self.waiting), dtype=np.int64)
        return np.isin(pairs[:, 0] * count + pairs[:, 1], waiting[:, 0] * count + waiting[:, 1])

    def _note_rows(self, rows):
        """Where the edges of the rows ``rows`` are, for each of their two faces and the corner opposite the edge."""
        for s in range(2):
            face, opposite = self._side_faces(rows, s)
            corner = np.argmax(self.faces[face] == opposite[:, None], axis=1)
            self._row_of[face, corner] = rows

    def _side_faces(self, rows, s):
        """The face of side ``s`` of each row's edge, and the corner opposite the edge in it."""
        opposite = self._all_sides[rows, s, 2]
        pairs, faces = self._all_pairs[rows], self.faces
        mine = (faces[pairs[:, 0]] == opposite[:, None]).any(axis=1)
        return np.where(mine, pairs[:, 0], pairs[:, 1]), opposite

    def _fan(self, vertices) -> dict:
        """The faces round each of ``vertices``, sorted."""
        vertices = np.asarray(sorted(vertices), dtype=np.int64)
        k, face, _ = self._whole_fans.corners_of(self.faces, vertices, self.root[vertices])
        bounds = np.searchsorted(k, np.arange(len(vertices) + 1)).tolist()
        face = face.tolist()
        return {v: face[bounds[i]:bounds[i + 1]] for i, v in enumerate(vertices.tolist())}

    def ran(self, steps: int, positions: wp.array, colliders: wp.array | None = None) -> bool:
        """The cloth ran ``steps`` time steps, `every` at most: start the search (`launch`) if one is due, and return
        whether it was. How fast the cloth tears then does not depend on how many time steps a frame has.
        ``until_search`` is the time steps until the next one."""
        self.until_search -= steps
        if self.until_search > 0:
            return False
        self.until_search += self.every
        self.launch(positions, colliders)
        return True

    def launch(self, positions: wp.array, colliders: wp.array | None = None):
        """Start the search on the device, and the copy of what it finds to the host (no wait). An edge whose middle a
        collider of ``colliders`` (an array of ``energy.Collider``, such as the solver's colliders of the last time
        step) holds is left out: deeper inside it than its contact radius, or under the flat face of a cut sphere
        (`held_inside`). Cloth that the solid holds and that nothing can see is not what a hand tears."""
        self._count.zero_()
        if len(self.sides):
            wp.launch(stretch_across, dim=len(self.sides),
                      inputs=[positions, self._sides_wp, self._coefficients_wp, self.threshold,
                              self._no_colliders if colliders is None else colliders],
                      outputs=[self._count, self._found, self._found_stretch], device=self.device)
        for host, array in zip(self._host, (self._count, self._found, self._found_stretch)):
            wp.copy(host, array)

    def found(self):
        """The shared edges, not yet cut, whose stretch across passed the threshold at the last `launch`, and their
        stretches (it waits for the device)."""
        if self.device.is_cuda:
            wp.synchronize_stream(self.device)
        total, found, stretch = (array.numpy() for array in self._host)
        count = min(int(total[0]), len(found))
        if count == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        edges, stretch = found[:count].astype(np.int64), stretch[:count].astype(np.float64)
        fresh = ~self._cut[edges]
        return edges[fresh], stretch[fresh]

    def cut(self, edges, positions=None):
        """Cut these shared edges (indices of the last search; none: the held vertices are tried again).

        Without ``positions``: returns ``origin`` (see `double`), or None when no vertex was doubled (the
        cuts wait for others). With ``positions`` [N, 3] of the mesh as it is, the lips are opened too
        (`open_lips`), and a vertex whose lips cannot start apart is not doubled this time but held (`held`; its
        cuts wait): returns ``(origin, positions)`` of the new mesh, or None. Every other vertex that the cuts split
        is doubled at once: a cut edge that is not open yet still pulls on its two triangles, and cuts that waited
        for their turn would have the cloth between them stretched on.
        A held vertex is tried again when it or a vertex of the faces round it has moved by more than `LIP_GAP` since
        its last try (where none of them moved, the lips' check says the same unless the other cloth near the copies
        moved: a vertex held still, as in a locked patch, waits for its own ring to move). Cloth that keeps moving
        round a vertex that stays shut has it tried at every call. An edge of ``edges`` with a triangle at a held
        vertex is not cut yet (it is found again): cuts round a vertex that cannot open would leave the triangles
        between them hanging on it, free as soon as it opens.
        """
        edges = np.asarray(edges, dtype=np.int64)
        if len(edges) and self.held:
            # no new cut at a triangle of a held vertex until that vertex is doubled
            mark = np.zeros(len(self.rest), dtype=bool)
            mark[np.asarray(sorted(self.held), dtype=np.int64)] = True
            quad = np.concatenate((self.sides[edges, 0], self.sides[edges, 1, 2:3]), axis=1)
            edges = edges[~mark[quad].any(axis=1)]
        retry = self._moved_held(positions)
        if not len(edges) and not retry:
            return None
        self._cut[edges] = True
        cut = self.waiting | set(map(tuple, self._pairs[edges].tolist()))
        ends = retry | set(self.sides[edges, 0, :2].ravel().tolist())
        n = len(self.rest)
        split = splits(self.faces, cut, ends, self._fan(ends))
        chosen, shut = set(split), set()
        while True:  # a try leaves out those whose lips the last one could not start apart
            faces, origin, waiting = double(self.faces, n, cut, split, chosen)
            if len(origin) == n or positions is None:
                break
            positions = np.asarray(positions)
            moved, still = open_lips(np.concatenate((positions, positions[origin[n:]])), faces, self.faces, origin)
            if not still:
                break
            shut |= still
            chosen -= still
        self.waiting, self.held = waiting, (self.held - ends) | shut
        self._ring_at(shut, positions)
        self._keep_rings()
        if len(origin) == n:
            return None
        old_faces, self.faces = self.faces, faces
        self.rest = np.concatenate((self.rest, self.rest[origin[n:]]))
        self.root = np.concatenate((self.root, self.root[origin[n:]]))
        self._tables(old_faces)
        return origin if positions is None else (origin, moved)

    def _ring_at(self, vertices, positions):
        """Note where ``vertices`` and the vertices of the faces round them are, at their try."""
        if positions is None or not vertices:
            return
        tried = np.asarray(sorted(vertices), dtype=np.int64)
        k, face, _ = self._whole_fans.corners_of(self.faces, tried, self.root[tried])
        count = len(positions)
        key = np.unique(np.repeat(tried[k], 3) * count + self.faces[face].ravel())
        old = ~np.isin(self._ring_v, tried)
        at = np.asarray(positions, dtype=np.float32)[key % count]
        self._ring_v = np.concatenate((self._ring_v[old], key // count))
        self._ring_u = np.concatenate((self._ring_u[old], key % count))
        self._ring_x = np.concatenate((self._ring_x[old], at))

    def _keep_rings(self):
        """Forget the rings of vertices that are not held any more."""
        mine = np.isin(self._ring_v, np.asarray(sorted(self.held), dtype=np.int64))
        self._ring_v, self._ring_u, self._ring_x = self._ring_v[mine], self._ring_u[mine], self._ring_x[mine]

    def _moved_held(self, positions):
        """The held vertices to try again: all of them without ``positions``, else those whose ring moved."""
        if positions is None or not self.held:
            return set(self.held)
        x = np.asarray(positions, dtype=np.float32)
        moved = np.abs(x[self._ring_u] - self._ring_x).max(axis=1) > LIP_GAP
        return set(self._ring_v[moved].tolist()) & self.held
