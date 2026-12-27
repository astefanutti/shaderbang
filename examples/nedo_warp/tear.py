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

wp.set_module_options({"enable_backward": False})


def shared_edges(faces: np.ndarray, vertex_count: int):
    """The edges that two faces share, each once: ``(sides, pairs)``.

    ``sides`` int32 [E, 2, 3]: for each edge, in each of its two faces, the edge's two vertices and the opposite
    one, ``(p, q, o)`` (the same ``p, q`` on both sides); ``pairs`` int64 [E, 2]: the two faces, the smaller first.
    """
    faces = np.asarray(faces, dtype=np.int64)
    count = len(faces)
    face = np.tile(np.arange(count), 3)
    p = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    q = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    o = np.concatenate((faces[:, 2], faces[:, 0], faces[:, 1]))
    first, second = np.minimum(p, q), np.maximum(p, q)
    key = first * vertex_count + second
    order = np.argsort(key, kind="stable")
    key, face, first, second, o = key[order], face[order], first[order], second[order], o[order]
    unique, start, counts = np.unique(key, return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("cloth edges must belong to at most two triangles")
    two = start[counts == 2]
    sides = np.empty((len(two), 2, 3), dtype=np.int32)
    for s, at in enumerate((two, two + 1)):
        sides[:, s, 0], sides[:, s, 1], sides[:, s, 2] = first[at], second[at], o[at]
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


def stretch_across_host(positions: np.ndarray, sides: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """The stretch across each shared edge [E] (float64), as `stretch_across` computes it on the device."""
    x = np.asarray(positions, dtype=np.float64)
    p, q, o = x[sides[..., 0]], x[sides[..., 1]], x[sides[..., 2]]
    c = coefficients.astype(np.float64)
    across = np.linalg.norm(c[..., 0:1] * (q - p) + c[..., 1:2] * (o - p), axis=-1)
    return across.min(axis=1)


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
            offset = point - collider.point
            level = wp.dot(offset, collider.normal) - collider.cut
            across = offset - wp.dot(offset, collider.normal) * collider.normal
            rim = wp.sqrt(wp.max(collider.radius * collider.radius - collider.cut * collider.cut, 0.0))
            if level > -reach and wp.length(across) < rim - reach:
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


def _fans(faces: np.ndarray, vertices) -> dict:
    """The faces round each of ``vertices`` (sorted), from the faces' corners."""
    vertices = np.asarray(sorted(vertices), dtype=np.int64)
    if not len(vertices):
        return {}
    mark = np.zeros(int(max(faces.max(), vertices.max())) + 1, dtype=bool)
    mark[vertices] = True
    rows, cols = np.nonzero(mark[faces])
    at = faces[rows, cols]
    order = np.argsort(at, kind="stable")
    at, rows = at[order], rows[order]
    bounds = np.searchsorted(at, np.concatenate((vertices, [vertices[-1] + 1])))
    return {int(v): rows[bounds[k]:bounds[k + 1]].tolist() for k, v in enumerate(vertices)}


def _parts(faces: np.ndarray, v: int, fan: list, cut: set):
    """The parts that the cut pairs split the fan of ``v`` into: lists of faces, the largest first (the one with the
    smallest face among equals)."""
    parent = {f: f for f in fan}

    def root(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f

    others = {f: set(corners) - {v} for f, corners in zip(fan, faces[fan].tolist())}
    for i, f in enumerate(fan):
        for g in fan[i + 1:]:
            if others[f] & others[g] and (min(f, g), max(f, g)) not in cut:
                parent[root(f)] = root(g)
    parts = {}
    for f in fan:
        parts.setdefault(root(f), []).append(f)
    return sorted(parts.values(), key=lambda part: (-len(part), min(part)))


def _still_shared(faces: np.ndarray, pairs) -> set:
    """The pairs ``(f, g)`` whose faces still share two vertices."""
    if not pairs:
        return set()
    both = np.array(sorted(pairs), dtype=np.int64)
    common = (faces[both[:, 0]][:, :, None] == faces[both[:, 1]][:, None, :]).sum(axis=(1, 2))
    return {(int(f), int(g)) for f, g in both[common == 2]}


def splits(faces: np.ndarray, cut: set, vertices, fans: dict | None = None) -> dict:
    """The vertices of ``vertices`` where the cut edges split the fan of faces round them into parts, each with its
    parts (lists of faces, the largest first: the one that keeps the vertex). ``cut``: face pairs ``(f, g)``,
    ``f < g``, whose shared edge is cut. Whether a vertex splits depends only on the cut edges at it. ``fans``: the
    faces round each of ``vertices``, sorted, when the caller has them."""
    if fans is None:
        faces = np.asarray(faces, dtype=np.int64)
        fans = _fans(faces, vertices)
    out = {}
    for v in sorted(vertices):
        ranked = _parts(faces, v, fans.get(v, []), cut)
        if len(ranked) >= 2:
            out[v] = ranked
    return out


def double(faces: np.ndarray, vertex_count: int, cut: set, split: dict, chosen):
    """The mesh with the vertices of ``chosen`` (keys of ``split``, from `splits`) doubled: ``(faces, origin,
    waiting)`` as `split_vertices` returns them."""
    faces = np.array(faces, dtype=np.int32)
    copies = []
    for v in sorted(chosen):
        for part in split[v][1:]:
            corners = faces[part]
            corners[corners == v] = vertex_count + len(copies)
            faces[part] = corners
            copies.append(v)
    origin = np.concatenate((np.arange(vertex_count, dtype=np.int64), np.asarray(copies, dtype=np.int64)))
    return faces, origin, _still_shared(faces, cut)


def split_vertices(faces: np.ndarray, vertex_count: int, cut: set, keep=frozenset(), *, ends=None):
    """Double the vertices where the cut edges split the fan of faces round them into parts.

    ``cut``: face pairs ``(f, g)``, ``f < g``, whose shared edge is cut; ``keep``: vertices not to double this time.
    Returns ``(faces, origin, waiting)``: the new faces (the same faces, in the same order, some corners renamed),
    ``origin`` int64 [N']: the vertex each vertex of the new mesh is a copy of (``origin[i] = i`` for the first
    ``vertex_count``), and the pairs of ``cut`` that still share their edge (neither end split between them).
    ``ends``: the vertices to look at (default: every end of a cut edge); the ends of edges that were cut and looked
    at before, with no new cut at them since, can be left out (`splits`).
    """
    if ends is None:
        faces = np.asarray(faces, dtype=np.int64)
        ends = set()
        for f, g in cut:
            ends.update(set(faces[f].tolist()) & set(faces[g].tolist()))
    split = splits(faces, cut, set(ends) - set(keep))
    return double(faces, vertex_count, cut, split, split)


LIP_GAP = 1.0e-5
"""How far apart the two lips of a fresh cut start [m] (`open_lips`): a limit of the method, above DAT's separation
tolerance (1e-6 m) and the rounding of float32 at the cloth's coordinates (2.4e-7 m at 3 m), and far below the
contact radius."""


def _edge_keys(faces: np.ndarray, vertex_count: int):
    """The key ``min * vertex_count + max`` of each corner's edge (faces' edges ``(0, 1), (1, 2), (2, 0)``), and
    the opposite corner of each."""
    faces = np.asarray(faces, dtype=np.int64)
    p = faces.T.ravel()
    q = faces[:, (1, 2, 0)].T.ravel()
    o = faces[:, (2, 0, 1)].T.ravel()
    return np.minimum(p, q) * vertex_count + np.maximum(p, q), p, q, o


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
def _within(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, slack: float):
    """False only when the segment ``pq`` and the triangle ``abc`` are farther apart than ``slack``: along the
    triangle's normal, or along a direction perpendicular to the segment and to a side of the triangle."""
    u, v = b - a, c - a
    s, t = p - a, q - a
    d = t - s
    return not (_apart_along(wp.cross(u, v), s, t, u, v, slack) or _apart_along(wp.cross(d, u), s, t, u, v, slack)
                or _apart_along(wp.cross(d, v), s, t, u, v, slack)
                or _apart_along(wp.cross(d, v - u), s, t, u, v, slack))


@wp.kernel
def _near_pairs(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], parts: wp.array[wp.vec3i], lo: wp.vec3, hi: wp.vec3,
                slack: float, count: wp.array[wp.int32], found: wp.array[wp.vec2i]):
    """The pairs of a part and a primitive of the mesh that may come within ``slack`` of each other: a part that is an
    edge ``(p, q, -1)`` and a triangle, a part that is a triangle and a side of a triangle; none that share a vertex.
    ``found``: the part and ``3 f + k`` (triangle ``f``; for a triangle part its side ``k``, from corner ``k`` to the
    next), in no order; ``count`` can pass the length of ``found``. ``lo``, ``hi``: the box round the parts."""
    f = wp.tid()
    corner = wp.vec3i(faces[f, 0], faces[f, 1], faces[f, 2])
    a, b, c = x[corner[0]], x[corner[1]], x[corner[2]]
    least, most = wp.min(a, wp.min(b, c)) - wp.vec3(slack), wp.max(a, wp.max(b, c)) + wp.vec3(slack)
    if not (wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c)):
        return
    for i in range(3):
        if least[i] > hi[i] or most[i] < lo[i]:
            return
    for k in range(parts.shape[0]):
        part = parts[k]
        p, q = x[part[0]], x[part[1]]
        r = q
        if part[2] >= 0:
            r = x[part[2]]
        low, high = wp.min(p, wp.min(q, r)), wp.max(p, wp.max(q, r))
        if not (least[0] <= high[0] and most[0] >= low[0] and least[1] <= high[1] and most[1] >= low[1]
                and least[2] <= high[2] and most[2] >= low[2]):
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
    """The pairs that `_near_pairs` finds, int [P, 2] (it waits for the device)."""
    x = wp.array(np.ascontiguousarray(positions, dtype=np.float32), dtype=wp.vec3)
    tri = wp.array(np.ascontiguousarray(faces, dtype=np.int32), dtype=wp.int32)
    corners = positions[np.where(parts < 0, parts[:, :1], parts)]
    lo, hi = np.nanmin(corners, axis=(0, 1)), np.nanmax(corners, axis=(0, 1))
    parts_wp = wp.array(np.ascontiguousarray(parts, dtype=np.int32), dtype=wp.vec3i)
    while True:
        count, found = wp.zeros(1, dtype=wp.int32), wp.empty(capacity, dtype=wp.vec2i)
        wp.launch(_near_pairs, dim=len(faces), inputs=[x, tri, parts_wp, wp.vec3(*lo.tolist()), wp.vec3(*hi.tolist()),
                                                       slack], outputs=[count, found])
        total = int(count.numpy()[0])
        if total <= capacity:
            return found[:total].numpy() if total else np.zeros((0, 2), dtype=np.int32)
        capacity = total


def open_lips(positions: np.ndarray, faces: np.ndarray, old_faces: np.ndarray, origin: np.ndarray,
              gap: float = LIP_GAP):
    """The positions of a mesh that `split_vertices` just made from ``old_faces``, with each doubled vertex's copies
    moved apart: the two lips of each cut start apart. Returns ``(positions, shut)``, ``shut`` the set of doubled
    vertices whose copies were left where they were (see below).

    At zero distance a pair imposes nothing on the truncation (dat.py: the two primitives touch), so lips that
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
    from .diagnostics import _crosses

    x = np.array(positions, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.int64)
    count, old_count = len(origin), int(np.max(old_faces)) + 1
    groups = {}
    for copy, v in enumerate(origin[old_count:].tolist(), old_count):
        groups.setdefault(v, [v]).append(copy)
    if not groups:
        return x.astype(np.float32), set()
    # A lip has a doubled vertex or a copy at one of its ends at least: only the edges at those are looked at
    # (all the faces of such an edge are then among them, so that its count is exact). They are the edges of the
    # faces at a doubled vertex (the same rows before and after the split), in the faces' order.
    doubled = np.zeros(old_count, dtype=bool)
    doubled[list(groups)] = True
    a, b, c = np.take(doubled, old_faces).T
    rows = np.nonzero(a | b | c)[0]
    faces = np.asarray(faces)
    old_keys, old_p, old_q, _ = _edge_keys(old_faces[rows], old_count)
    near = doubled[old_p] | doubled[old_q]
    unique, times = np.unique(old_keys[near], return_counts=True)
    shared_before = unique[times == 2]
    keys, p, q, o = _edge_keys(faces[rows], count)
    near = doubled[origin[p]] | doubled[origin[q]]
    keys, p, q, o = keys[near], p[near], q[near], o[near]
    unique, times = np.unique(keys, return_counts=True)
    before = np.minimum(origin[p], origin[q]) * old_count + np.maximum(origin[p], origin[q])
    lip = np.isin(keys, unique[times == 1]) & np.isin(before, shared_before)
    p, q, o = p[lip], q[lip], o[lip]

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-30)

    # the members of the groups (the doubled vertices and their copies), group after group
    group_index = {v: k for k, v in enumerate(groups)}
    members = np.array([u for group in groups.values() for u in group], dtype=np.int64)
    sizes = np.array([len(group) for group in groups.values()])
    starts = np.cumsum(sizes) - sizes
    group_of = np.repeat(np.arange(len(groups)), sizes)
    member_of = np.full(count, -1, dtype=np.int64)
    member_of[members] = group_of
    slot = np.full(count, -1, dtype=np.int64)
    slot[members] = np.arange(len(members))

    along = unit(x[q] - x[p])
    inward = x[o] - x[p]
    inward = unit(inward - np.einsum("ij,ij->i", inward, along)[:, None] * along)
    hint = np.zeros((len(members), 3))
    for end in (p, q):
        at = slot[end]
        np.add.at(hint, at[at >= 0], inward[at >= 0])

    # each member's own triangles, and the mean of the directions to their other corners
    near_corner = faces[rows].astype(np.int64)
    at_member = slot[near_corner]
    row, col = np.nonzero(at_member >= 0)
    fan_slot, fan_row = at_member[row, col], row
    pairs = np.unique((fan_slot[:, None] * count + near_corner[fan_row]).ravel())
    owner, other = pairs // count, pairs % count
    others = other != members[owner]
    owner, other = owner[others], other[others]
    direction = unit(x[other] - x[origin[members[owner]]])
    spread = np.zeros((len(members), 3))
    np.add.at(spread, owner, direction)
    spread /= np.bincount(owner, minlength=len(members))[:, None]
    mean = np.empty_like(spread)
    for k, start in enumerate(starts.tolist()):
        if sizes[k] == 2:
            mean[start], mean[start + 1] = spread[start] - spread[start + 1], spread[start + 1] - spread[start]
        else:
            group = range(start, start + int(sizes[k]))
            for i in group:
                mean[i] = spread[i] - np.mean([spread[j] for j in group if j != i], axis=0)
    trials = (gap * unit(hint), gap * unit(mean))

    # An edge can cross a triangle after the moves only if the two come within twice the gap of each other before them
    # (a move takes a vertex ``gap`` away, and float32 rounds it by far less): only such pairs, one of the two at a
    # copy, are tested. They are found once, on the device.
    keys, p, q, _ = _edge_keys(near_corner, count)
    near = (member_of[p] >= 0) | (member_of[q] >= 0)
    keys, p, q = keys[near], p[near], q[near]
    _, once = np.unique(keys, return_index=True)
    parts = np.concatenate((np.stack((p[once], q[once], np.full(len(once), -1)), axis=1), near_corner))
    largest = float(np.abs(x[near_corner]).max(initial=0.0, where=np.isfinite(x[near_corner])))
    found = near_pairs(positions, faces, parts, 2.0 * gap + 1.0e-6 * max(1.0, largest))
    k, f, side = found[:, 0], found[:, 1] // 3, found[:, 1] % 3
    of_edge = (k < len(once))[:, None]
    ends = np.where(of_edge, parts[k, :2], np.stack((faces[f, side], faces[f, (side + 1) % 3]), axis=1))
    tris = np.where(of_edge, faces[f], parts[k])
    pair_group = member_of[np.concatenate((ends, tris), axis=1)]  # [P, 5], -1: not a group

    def crossing(at, which):
        """The groups of ``which`` where an edge or a triangle at one of the copies (the vertex too) crosses a
        triangle or an edge of the mesh."""
        if not which:
            return set()
        active = np.zeros(len(groups) + 1, dtype=bool)  # the last one for -1: not a group
        active[[group_index[v] for v in which]] = True
        mine = active[pair_group].any(axis=1)
        seg, tri = at[ends[mine]], at[tris[mine]]
        hit = _crosses(seg[:, 0], seg[:, 1], tri[:, 0], tri[:, 1], tri[:, 2])
        hit_groups = set(np.unique(pair_group[mine][hit]).tolist())
        return {v for v in which if group_index[v] in hit_groups}

    def parted(steps):
        return all(np.linalg.norm(steps[i] - steps[j]) >= 0.5 * gap
                   for i in range(len(steps)) for j in range(i + 1, len(steps)))

    usable = [[parted(trial[start:start + size]) for trial in trials]
              for start, size in zip(starts.tolist(), sizes.tolist())]

    def next_choice(k, trial):
        while trial < 2 and not usable[k][trial]:
            trial += 1
        return trial

    choice = np.array([next_choice(k, 0) for k in range(len(groups))])
    moved, start = x, x[members]
    for _ in range(4):
        # Checked as the solver gets them, in float32: lips folded flat onto each other can cross by its last bit.
        chosen = choice[group_of][:, None]
        to = np.where(chosen == 0, start + trials[0], np.where(chosen == 1, start + trials[1], start))
        moved[members] = to.astype(np.float32)
        failed = crossing(moved, [v for v, k in group_index.items() if choice[k] < 2])
        if not failed:
            break
        for v in failed:
            k = group_index[v]
            choice[k] = next_choice(k, int(choice[k]) + 1)
    else:
        for v in crossing(moved, [v for v, k in group_index.items() if choice[k] < 2]):  # what still crosses stays shut
            k = group_index[v]
            choice[k] = 2
            moved[groups[v]] = start[starts[k]:starts[k] + sizes[k]]
    return moved.astype(np.float32), {v for v, k in group_index.items() if choice[k] >= 2}


DOUBLED_LIMIT = 32
"""Most vertices `Tearing.cut` doubles in one call: the others that its cuts split wait, held, for the next calls
(the most stretched go first). It bounds how many groups of copies the lips' check moves and tests, not the pairs
that it tests, which grow with how packed and how stretched the cloth round them is. A limit of the method; its
value is chosen on runs: with 16 the cuts fall behind a sphere grown inside a twist of two and a half turns."""

TRIES = 3
"""Most splits of one call to `Tearing.cut` (each try leaves out the vertices whose lips the last one could not
open): when the last still shuts some, nothing is doubled in that call. A limit of the method."""


class Tearing:
    """Cuts a cloth along its edges where the stretch across them passes ``threshold``.

    Args:
        rest: rest positions [N, 3] of the whole cloth.
        faces: int [T, 3] of the whole cloth.
        threshold: the stretch across an edge (deformed over rest length of the rest plane's perpendicular to it)
            beyond which it is cut.
        capacity: most edges read back from one search; more are cut at the next ones.

    :meth:`launch` and :meth:`found` search the cloth's positions on the device; :meth:`cut` changes the mesh.
    ``faces``, ``rest`` and ``root`` (the vertex of the whole cloth each vertex is a copy of) describe the mesh as it
    is.
    """

    def __init__(self, rest, faces, threshold: float, *, capacity: int = 4096, device=None):
        self.device = wp.get_device(device)
        self.threshold = float(threshold)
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
        self.cuts = 0
        """Edges cut since the start (or the last reset)."""
        self.reset()

    def reset(self):
        """The whole cloth again."""
        self.faces = self.whole_faces.copy()
        self.rest = self.whole_rest.copy()
        self.root = np.arange(len(self.rest), dtype=np.int64)
        self.waiting = set()
        self.held = set()
        """Vertices that cuts split but that are not doubled yet: their lips could not start apart (`open_lips`), or
        the call had doubled `DOUBLED_LIMIT` vertices already."""
        self._rank = {}
        self._ring_v, self._ring_u = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self._ring_x = np.zeros((0, 3), dtype=np.float32)
        """Where each held vertex's ring (it and the vertices of the faces round it) was at its last try."""
        self.cuts = 0
        self.shut_calls = 0
        """Calls whose last try still shut vertices (`TRIES`): nothing was doubled in them."""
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
        self.coefficients, self._cut = self._all_coefficients[:count], self._all_cut[:count]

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

    def cut(self, edges, positions=None, stretch=None):
        """Cut these shared edges (indices of the last search; none: the held vertices are tried again).

        Without ``positions``: returns ``origin`` (see `split_vertices`), or None when no vertex was doubled (the
        cuts wait for others). With ``positions`` [N, 3] of the mesh as it is, the lips are opened too
        (`open_lips`), and a vertex whose lips cannot start apart is not doubled this time but held (`held`; its
        cuts wait): returns ``(origin, positions)`` of the new mesh, or None. At most `DOUBLED_LIMIT` vertices are
        doubled, those at the edges of largest ``stretch`` (the stretches of ``edges``) first; the others are held
        too, and tried at the next call. A vertex held because its lips could not start apart is tried again when
        it or a vertex of the faces round it has moved by more than `LIP_GAP` since its last try (where none of
        them moved, the lips' check says the same unless the other cloth near the copies moved: a vertex held still,
        as in a locked patch, waits for its own ring to move). Cloth that keeps moving round a vertex that stays
        shut has it tried at every call. At most `TRIES` splits are made. An edge of ``edges`` with a
        triangle at a held vertex is not cut yet (it is found again): cuts round a vertex that cannot open would
        leave the triangles between them hanging on it, free as soon as it opens.
        """
        edges = np.asarray(edges, dtype=np.int64)
        if len(edges) and self.held:
            # no new cut at a triangle of a held vertex until that vertex is doubled
            mark = np.zeros(len(self.rest), dtype=bool)
            mark[np.asarray(sorted(self.held), dtype=np.int64)] = True
            quad = np.concatenate((self.sides[edges, 0], self.sides[edges, 1, 2:3]), axis=1)
            near = mark[quad].any(axis=1)
            edges = edges[~near]
            stretch = None if stretch is None else np.asarray(stretch)[~near]
        retry = self._moved_held(positions)
        if not len(edges) and not retry:
            return None
        self.cuts += len(edges)
        self._cut[edges] = True
        cut = self.waiting | {(int(f), int(g)) for f, g in self._pairs[edges]}
        ends = set(retry)
        if len(edges):
            tips = self.sides[edges, 0, :2].astype(np.int64)
            ends.update(np.unique(tips).tolist())
            if stretch is not None:
                for (a, b), s in zip(tips.tolist(), np.asarray(stretch, dtype=np.float64).tolist()):
                    self._rank[a] = max(self._rank.get(a, 0.0), s)
                    self._rank[b] = max(self._rank.get(b, 0.0), s)
        n = len(self.rest)
        split = splits(self.faces, cut, ends, self._fan(ends))
        ranked = sorted(split, key=lambda u: (-self._rank.get(u, 0.0), u))
        chosen, deferred, keep = set(ranked[:DOUBLED_LIMIT]), set(ranked[DOUBLED_LIMIT:]), set()
        for _ in range(TRIES):
            faces, origin, waiting = double(self.faces, n, cut, split, chosen)
            if len(origin) == n or positions is None:
                break
            positions = np.asarray(positions)
            moved, shut = open_lips(np.concatenate((positions, positions[origin[n:]])), faces, self.faces, origin)
            if not shut:
                break
            keep |= shut
            chosen -= shut  # the next try leaves them out, and takes in no other
        else:
            # The last try still shut some: the others were checked beside their moves, so none is doubled now.
            self.shut_calls += 1
            keep |= chosen
            faces, origin = self.faces, np.arange(n, dtype=np.int64)
            waiting = _still_shared(faces, cut)
        self.waiting, self.held = waiting, (self.held - ends) | keep | deferred
        self._rank = {v: self._rank[v] for v in self.held if v in self._rank}
        self._ring_at(keep, deferred, positions)
        self._keep_rings()
        if len(origin) == n:
            return None
        old_faces, self.faces = self.faces, faces
        self.rest = np.concatenate((self.rest, self.rest[origin[n:]]))
        self.root = np.concatenate((self.root, self.root[origin[n:]]))
        self._tables(old_faces)
        return origin if positions is None else (origin, moved)

    def _ring_at(self, vertices, untried, positions):
        """Note where ``vertices`` and the vertices of the faces round them are, at their try; forget the rings of
        ``untried`` (held without a try: they are tried at the next call)."""
        if positions is None or not (vertices or untried):
            return
        tried = np.asarray(sorted(vertices), dtype=np.int64)
        k, face, _ = self._whole_fans.corners_of(self.faces, tried, self.root[tried])
        count = len(positions)
        key = np.unique(np.repeat(tried[k], 3) * count + self.faces[face].ravel())
        old = ~np.isin(self._ring_v, np.asarray(sorted(vertices | untried), dtype=np.int64))
        at = np.asarray(positions, dtype=np.float32)[key % count]
        self._ring_v = np.concatenate((self._ring_v[old], key // count))
        self._ring_u = np.concatenate((self._ring_u[old], key % count))
        self._ring_x = np.concatenate((self._ring_x[old], at))

    def _keep_rings(self):
        """Forget the rings of vertices that are not held any more."""
        mine = np.isin(self._ring_v, np.asarray(sorted(self.held), dtype=np.int64))
        self._ring_v, self._ring_u, self._ring_x = self._ring_v[mine], self._ring_u[mine], self._ring_x[mine]

    def _moved_held(self, positions):
        """The held vertices to try again: all of them without ``positions``, else those whose ring moved, and those
        with no ring noted (left out by `DOUBLED_LIMIT`)."""
        if positions is None or not self.held:
            return set(self.held)
        x = np.asarray(positions, dtype=np.float32)
        moved = np.abs(x[self._ring_u] - self._ring_x).max(axis=1) > LIP_GAP if len(self._ring_u) else np.zeros(0, bool)
        return (set(np.unique(self._ring_v[moved]).tolist()) & self.held) | (self.held - set(self._ring_v.tolist()))
