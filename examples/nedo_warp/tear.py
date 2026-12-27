# SPDX-License-Identifier: Apache-2.0
"""Tearing of a cloth along the edges of its mesh, as NeDO's fracture examples do it ("We cut an edge when the
stretch across it is larger than a threshold."; the release has no code for it).

The stretch across an edge is that of its two triangles in the direction that pulls them apart: in each triangle,
the length that the unit vector of its rest plane perpendicular to the edge has once deformed (``|F n|``), and of
the two triangles the smaller. An edge that only one of its triangles pulls on (a sliver beside a rest triangle)
is not cut: both sides must be pulled apart.

A cut edge is no longer shared by its two triangles once its ends are doubled. A vertex is doubled where the cut
edges at it split the fan of triangles round it into parts (one copy for each part, the first part keeping the
vertex): an edge cut inside the sheet opens nothing until a second cut, or the rim, meets it at one of its ends;
until then it stays cut, waiting (:attr:`Tearing.waiting`). The mesh that results is like any other: the caller
makes its model, its solver and its drawing anew from it (``driver.ClothDriver.remesh``).
"""

import numpy as np
import warp as wp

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


@wp.kernel
def stretch_across(x: wp.array[wp.vec3], sides: wp.array3d[wp.int32], coefficients: wp.array3d[float],
                   threshold: float, count: wp.array[wp.int32], found: wp.array[wp.int32],
                   found_stretch: wp.array[float]):
    """The shared edges whose stretch across passes ``threshold``: their indices and stretches in ``found`` and
    ``found_stretch`` (in no order), their number in ``count`` (it can pass the capacity of the lists)."""
    e = wp.tid()
    least = float(1.0e30)
    for s in range(2):
        p = x[sides[e, s, 0]]
        across = coefficients[e, s, 0] * (x[sides[e, s, 1]] - p) + coefficients[e, s, 1] * (x[sides[e, s, 2]] - p)
        least = wp.min(least, wp.length(across))
    if least > threshold:
        slot = wp.atomic_add(count, 0, 1)
        if slot < found.shape[0]:
            found[slot] = e
            found_stretch[slot] = least


def split_vertices(faces: np.ndarray, vertex_count: int, cut: set, keep=frozenset()):
    """Double the vertices where the cut edges split the fan of faces round them into parts.

    ``cut``: face pairs ``(f, g)``, ``f < g``, whose shared edge is cut; ``keep``: vertices not to double this time.
    Returns ``(faces, origin, waiting)``: the
    new faces (the same faces, in the same order, some corners renamed), ``origin`` int64 [N']: the vertex each
    vertex of the new mesh is a copy of (``origin[i] = i`` for the first ``vertex_count``), and the pairs of
    ``cut`` that still share their edge (neither end split between them).
    """
    faces = np.array(faces, dtype=np.int64)
    ends = set()
    for f, g in cut:
        ends.update(set(faces[f].tolist()) & set(faces[g].tolist()))
    corner_vertex = faces.ravel()
    order = np.argsort(corner_vertex, kind="stable")
    start = np.searchsorted(corner_vertex[order], np.arange(vertex_count + 1))
    origin = list(range(vertex_count))
    for v in sorted(ends - set(keep)):
        fan = (order[start[v]:start[v + 1]] // 3).tolist()
        parent = {f: f for f in fan}

        def root(f):
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        others = {f: set(faces[f].tolist()) - {v} for f in fan}
        for i, f in enumerate(fan):
            for g in fan[i + 1:]:
                if others[f] & others[g] and (min(f, g), max(f, g)) not in cut:
                    parent[root(f)] = root(g)
        parts = {}
        for f in fan:
            parts.setdefault(root(f), []).append(f)
        if len(parts) < 2:
            continue
        # The largest part keeps the vertex (the one with the smallest face among equals).
        ranked = sorted(parts.values(), key=lambda part: (-len(part), min(part)))
        for part in ranked[1:]:
            copy = len(origin)
            origin.append(v)
            for f in part:
                faces[f][faces[f] == v] = copy
    waiting = {(f, g) for f, g in cut if len(set(faces[f].tolist()) & set(faces[g].tolist())) == 2}
    return faces.astype(np.int32), np.asarray(origin, dtype=np.int64), waiting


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
    the copies then crosses the mesh (checked exactly): where the cloth is folded at the vertex, or pressed onto
    other cloth, a move can put an edge through a triangle near the vertex. The first condition matters where a
    copy has no lip of its own (a part whose edges at the vertex were already open, as when the vertex was held
    while the other ends of its cuts were split): it does not move along the lips, and two such copies would start
    at the same point. When neither move passes, that vertex's copies stay where they were: lips that start at
    zero distance can cross, so the caller should not double that vertex yet (`Tearing.cut` holds it back).
    """
    from .diagnostics import _crosses

    x = np.array(positions, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.int64)
    count, old_count = len(origin), int(np.asarray(old_faces).max()) + 1
    groups = {}
    for copy in range(old_count, count):
        groups.setdefault(int(origin[copy]), [int(origin[copy])]).append(copy)
    if not groups:
        return x.astype(np.float32), set()
    # A lip has a doubled vertex or a copy at one of its ends at least: only the edges at those are looked at
    # (all the faces of such an edge are then among them, so that its count is exact).
    doubled = np.zeros(old_count, dtype=bool)
    doubled[list(groups)] = True
    old_keys, old_p, old_q, _ = _edge_keys(old_faces, old_count)
    near = doubled[old_p] | doubled[old_q]
    unique, times = np.unique(old_keys[near], return_counts=True)
    shared_before = unique[times == 2]
    keys, p, q, o = _edge_keys(faces, count)
    near = doubled[origin[p]] | doubled[origin[q]]
    keys, p, q, o = keys[near], p[near], q[near], o[near]
    unique, times = np.unique(keys, return_counts=True)
    before = np.minimum(origin[p], origin[q]) * old_count + np.maximum(origin[p], origin[q])
    lip = np.isin(keys, unique[times == 1]) & np.isin(before, shared_before)
    p, q, o = p[lip], q[lip], o[lip]

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-30)

    along = unit(x[q] - x[p])
    inward = x[o] - x[p]
    inward = unit(inward - np.einsum("ij,ij->i", inward, along)[:, None] * along)
    hint = np.zeros_like(x)
    np.add.at(hint, p, inward)
    np.add.at(hint, q, inward)

    corner = np.asarray(faces, dtype=np.int64)
    order = np.argsort(corner.ravel(), kind="stable")
    start = np.searchsorted(corner.ravel()[order], np.arange(count + 1))

    def fan(v):
        return order[start[v]:start[v + 1]] // 3

    trials = {}
    for v, members in groups.items():
        spread = {u: unit(x[np.setdiff1d(corner[fan(u)].ravel(), [u])] - x[v]).mean(axis=0) for u in members}
        mean = {u: spread[u] - np.mean([spread[w] for w in members if w != u], axis=0) for u in members}
        trials[v] = [{u: gap * unit(hint[u]) for u in members}, {u: gap * unit(mean[u]) for u in members}]

    keys_all, p_all, q_all, _ = _edge_keys(faces, count)
    _, first = np.unique(keys_all, return_index=True)
    edges = np.stack((p_all[first], q_all[first]), axis=1)
    member_of = np.full(count, -1, dtype=np.int64)
    for k, (v, members) in enumerate(groups.items()):
        member_of[members] = k
    group_index = {v: k for k, v in enumerate(groups)}

    def touching(ends):
        """For each group, the rows of ``ends`` (vertex ids) with a vertex of the group."""
        rows, cols = np.nonzero(member_of[ends] >= 0)
        k = member_of[ends[rows, cols]]
        order = np.argsort(k, kind="stable")
        bounds = np.searchsorted(k[order], np.arange(len(groups) + 1))
        return [np.unique(rows[order[bounds[g]:bounds[g + 1]]]) for g in range(len(groups))]

    group_edges, group_faces = touching(edges), touching(corner)

    def crossing(at, which):
        """The groups of ``which`` where an edge or a triangle at one of the copies (the vertex too) crosses a
        triangle or an edge of the mesh."""
        if not which:
            return set()
        tri, seg = at[corner], at[edges]
        face_lo, face_hi, edge_lo, edge_hi = tri.min(axis=1), tri.max(axis=1), seg.min(axis=1), seg.max(axis=1)
        ks = [group_index[v] for v in which]
        lo = np.array([edge_lo[group_edges[k]].min(axis=0) for k in ks]) - gap
        hi = np.array([edge_hi[group_edges[k]].max(axis=0) for k in ks]) + gap
        # what can meet any of the groups, then each group
        some_f = np.nonzero(((face_hi >= lo.min(axis=0)) & (face_lo <= hi.max(axis=0))).all(axis=1))[0]
        some_e = np.nonzero(((edge_hi >= lo.min(axis=0)) & (edge_lo <= hi.max(axis=0))).all(axis=1))[0]
        meet_f = ((face_hi[some_f][None] >= lo[:, None]) & (face_lo[some_f][None] <= hi[:, None])).all(axis=2)
        meet_e = ((edge_hi[some_e][None] >= lo[:, None]) & (edge_lo[some_e][None] <= hi[:, None])).all(axis=2)
        out = set()
        for row, (v, k) in enumerate(zip(which, ks)):
            near_f, near_e = some_f[meet_f[row]], some_e[meet_e[row]]
            mine_e, mine_f = group_edges[k], group_faces[k]
            e = np.concatenate((np.repeat(mine_e, len(near_f)), np.tile(near_e, len(mine_f))))
            f = np.concatenate((np.tile(near_f, len(mine_e)), np.repeat(mine_f, len(near_e))))
            ends, tris = edges[e], corner[f]
            apart = ~(ends[:, :, None] == tris[:, None, :]).any(axis=(1, 2))  # sharing a vertex, they cannot cross
            ends, tris = ends[apart], tris[apart]
            if _crosses(at[ends[:, 0]], at[ends[:, 1]], at[tris[:, 0]], at[tris[:, 1]], at[tris[:, 2]]).any():
                out.add(v)
        return out

    def parted(trial):
        steps = list(trial.values())
        return all(np.linalg.norm(steps[i] - steps[j]) >= 0.5 * gap
                   for i in range(len(steps)) for j in range(i + 1, len(steps)))

    usable = {v: [parted(trial) for trial in trials[v]] for v in groups}

    def next_choice(v, k):
        while k < 2 and not usable[v][k]:
            k += 1
        return k

    choice = {v: next_choice(v, 0) for v in groups}
    for _ in range(4):
        moved = x.copy()
        for v, members in groups.items():
            if choice[v] < 2:
                for u, step in trials[v][choice[v]].items():
                    moved[u] = x[u] + step
        # Checked as the solver gets them, in float32: lips folded flat onto each other can cross by its last bit.
        moved = moved.astype(np.float32).astype(np.float64)
        failed = crossing(moved, [v for v in groups if choice[v] < 2])
        if not failed:
            break
        for v in failed:
            choice[v] = next_choice(v, choice[v] + 1)
    else:
        for v in crossing(moved, [v for v in groups if choice[v] < 2]):  # what still crosses stays shut
            choice[v] = 2
            for u in groups[v]:
                moved[u] = x[u]
    return moved.astype(np.float32), {v for v in groups if choice[v] >= 2}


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
        """Vertices that cuts split but that are not doubled yet: their lips could not start apart (`open_lips`)."""
        self.cuts = 0
        self._tables()

    @property
    def torn(self) -> bool:
        return len(self.rest) != len(self.whole_rest) or bool(self.waiting)

    def _tables(self):
        sides, self._pairs = shared_edges(self.faces, len(self.rest))
        self.sides = sides
        self.coefficients = across_coefficients(self.rest, sides)
        self._sides_wp = wp.array(sides, dtype=wp.int32, device=self.device)
        self._coefficients_wp = wp.array(self.coefficients, dtype=float, device=self.device)
        self._cut = np.zeros(len(self._pairs), dtype=bool)
        if self.waiting:
            count = len(self.faces)
            waiting = np.array(sorted(self.waiting), dtype=np.int64)
            self._cut = np.isin(self._pairs[:, 0] * count + self._pairs[:, 1], waiting[:, 0] * count + waiting[:, 1])

    def launch(self, positions: wp.array):
        """Start the search on the device (no wait)."""
        self._count.zero_()
        if len(self.sides):
            wp.launch(stretch_across, dim=len(self.sides),
                      inputs=[positions, self._sides_wp, self._coefficients_wp, self.threshold],
                      outputs=[self._count, self._found, self._found_stretch], device=self.device)

    def found(self):
        """The shared edges, not yet cut, whose stretch across passed the threshold at the last `launch`, and their
        stretches (it waits for the device)."""
        count = min(int(self._count.numpy()[0]), self._found.shape[0])
        if count == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        edges = self._found.numpy()[:count].astype(np.int64)
        stretch = self._found_stretch.numpy()[:count].astype(np.float64)
        fresh = ~self._cut[edges]
        return edges[fresh], stretch[fresh]

    def cut(self, edges, positions=None):
        """Cut these shared edges (indices of the last search; none: the held vertices are tried again).

        Without ``positions``: returns ``origin`` (see `split_vertices`), or None when no vertex was doubled (the
        cuts wait for others). With ``positions`` [N, 3] of the mesh as it is, the lips are opened too
        (`open_lips`), and a vertex whose lips cannot start apart is not doubled this time but held (`held`; its
        cuts wait and are tried again at the next call): returns ``(origin, positions)`` of the new mesh, or None.
        """
        edges = np.asarray(edges, dtype=np.int64)
        if not len(edges) and not self.held:
            return None
        self.cuts += len(edges)
        self._cut[edges] = True
        cut = self.waiting | {(int(f), int(g)) for f, g in self._pairs[edges]}
        keep = set()
        while True:
            faces, origin, waiting = split_vertices(self.faces, len(self.rest), cut, keep)
            if len(origin) == len(self.rest) or positions is None:
                break
            moved, shut = open_lips(np.asarray(positions)[origin], faces, self.faces, origin)
            if not shut:
                break
            keep |= shut
        self.waiting, self.held = waiting, keep
        if len(origin) == len(self.rest):
            return None
        self.faces = faces
        self.rest = self.rest[origin]
        self.root = self.root[origin]
        self._tables()
        return origin if positions is None else (origin, moved)
