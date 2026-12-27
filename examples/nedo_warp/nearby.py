# SPDX-License-Identifier: Apache-2.0
"""A pair search for the few vertices that reached the edge of their room, into the lists of the last whole search.

A step is safe as long as every pair that can meet is listed while each vertex stays in its room
(`solver.NedoSolver._detect`): within one ball of the way it was given. When a vertex reaches the edge of its room it
needs another room, and the pairs that can meet from there. Nothing else changes: the pairs of two primitives whose
vertices keep their rooms are in the lists already. So the search here gives new rooms to the vertices that ask, meets
their edges and faces with those of the whole cloth, and appends the pairs that the lists do not hold yet. No pair is
taken out: a pair too many costs its share of the passes over the lists until the next whole search, and nothing else.
(A pair twice would count its contact force twice: the listed pairs of the asking vertices are noted in a hash table
first, and looked up.)

The cells of space that the faces of the asking vertices reach into on their new ways are marked first (every edge and
vertex that moved to a new room lies in one of those faces). A primitive of the cloth looks at the marks of its own
cells, and only one that finds a mark is held against the boxes of all that moved. That is cheap while those are few
and close together: past `MOST` vertices or `COUPLES` the caller makes a whole search.
"""

import warp as wp

from .broadphase import (_box_gap_sq, _bucket, _cell, _max_abs, _near_ee, _near_vt, _open_ee, _open_vt, _reserve,
                         _ROUNDING, _valid_point, pair_threads)

wp.set_module_options({"enable_backward": False})

MOST = 1024
"""Vertices one search here takes; with more, `much` is set and the caller searches the whole cloth. Set for speed
alone, the pairs that can meet are listed with any: on states of a tearing knot of 200 x 200 cells, a search for the
1024 vertices nearest one of those that asked took 0.2 to 0.4 ms of the GPU, one of the whole cloth 1.0 to 1.3 (medians
of 5, four states)."""

COUPLES = 512
"""Couples of a primitive that moved and one near a marked cell that a search here goes through, per vertex, edge and
face of the cloth; with more, `much` is set. Vertices that ask all over the cloth mark all of it: 192 of them spread at
random made 115 and 129 million couples (0.7 ms), 1024 made a billion (9 ms and more), on the states above. At 200 x
200 cells this stops at 124 million. For speed alone, as `MOST`."""

_SHARE = 8
"""Edges or faces the lists here hold per vertex: about six edges and six faces meet at one of a triangle mesh."""

_NOTES = 1 << 19
"""Places of the hash table of the listed pairs (a power of two)."""

_PROBES = wp.constant(64)
"""Places tried for one pair; a table so full that one finds none sets `much`."""

_NONE = wp.constant(wp.int64(-1))

_MARKS = 1 << 16
"""Places of the hashed table of marked cells (a power of two). Two cells at one place only cost extra reads."""

_CELLS = wp.constant(512)
"""Most cells one box is looked up in, or marks. A larger box is taken as near everything that moved, and one that
moved as near everything (`wide`): both only cost extra reads."""


@wp.func
def _key(kind: int, a: int, b: int):
    return (wp.int64(kind) << wp.int64(62)) | (wp.int64(a) << wp.int64(31)) | wp.int64(b)


@wp.func
def _place(key: wp.int64, places: int):
    h = wp.uint64(key) * wp.uint64(0x9E3779B97F4A7C15)
    return int(h >> wp.uint64(40)) & (places - 1)


@wp.func
def _note(key: wp.int64, notes: wp.array[wp.int64], much: wp.array[wp.int32]):
    at = _place(key, notes.shape[0])
    for k in range(_PROBES):
        old = wp.atomic_cas(notes, at, _NONE, key)
        if old == _NONE or old == key:
            return
        at = (at + 1) & (notes.shape[0] - 1)
    much[0] = 1


@wp.func
def _noted(key: wp.int64, notes: wp.array[wp.int64]):
    at = _place(key, notes.shape[0])
    for k in range(_PROBES):
        old = notes[at]
        if old == key:
            return True
        if old == _NONE:
            return False
        at = (at + 1) & (notes.shape[0] - 1)
    return False


@wp.func
def _cells(lo: wp.vec3, hi: wp.vec3, inv_cell: float):
    """The first cell of a box, and how many it has along each axis (0: more than `_CELLS` in all)."""
    first = _cell(lo, inv_cell)
    span = _cell(hi, inv_cell) - first + wp.vec3i(1)
    if wp.max(span[0], wp.max(span[1], span[2])) > _CELLS or span[0] * span[1] * span[2] > _CELLS:
        span = wp.vec3i(0)
    return first, span


@wp.func
def _beside(lo: wp.vec3, hi: wp.vec3, reach: float, inv_cell: float, marks: wp.array[wp.int32],
            wide: wp.array[wp.int32]):
    """False only when no box that marked its cells comes within ``reach`` of this one."""
    if wide[0] != 0:
        return True
    first, span = _cells(lo - wp.vec3(reach), hi + wp.vec3(reach), inv_cell)
    if span[0] == 0:
        return True
    mask = wp.uint32(marks.shape[0] - 1)
    for z in range(span[2]):
        for y in range(span[1]):
            for x in range(span[0]):
                if marks[_bucket(first[0] + x, first[1] + y, first[2] + z, mask)] != 0:
                    return True
    return False


@wp.kernel
def _new_rooms(candidate: wp.array[wp.vec3], planned: wp.array[wp.vec3], asks: wp.array[wp.int32],
               anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], vertices: wp.array[wp.int32],
               count: wp.array[wp.int32], much: wp.array[wp.int32]):
    """The new rooms of the vertices that ask: along ``planned`` from where they are. ``much``: they are too many."""
    i = wp.tid()
    if asks[i] == 0:
        return
    slot = wp.atomic_add(count, 0, 1)
    if slot < vertices.shape[0]:
        vertices[slot] = i
        anchor[i] = candidate[i]
        way[i] = planned[i]
    else:
        much[0] = 1


@wp.kernel
def _new_boxes(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
               faces: wp.array2d[wp.int32], asks: wp.array[wp.int32], edge_lo: wp.array[wp.vec3],
               edge_hi: wp.array[wp.vec3], face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3],
               edge_asks: wp.array[wp.int32], face_asks: wp.array[wp.int32], new_edges: wp.array[wp.int32],
               new_faces: wp.array[wp.int32], count: wp.array[wp.int32], much: wp.array[wp.int32], inv_cell: float,
               marks: wp.array[wp.int32], wide: wp.array[wp.int32]):
    """The edges and the faces of the asking vertices (``edge_asks``, ``face_asks``), their boxes along their new ways,
    and the marks of the cells that the boxes of the faces overlap. Thread ``t`` takes edge ``t`` and face ``t``."""
    t = wp.tid()
    if t < edges.shape[0]:
        i = edges[t, 0]
        j = edges[t, 1]
        edge_asks[t] = 0
        if asks[i] != 0 or asks[j] != 0:
            edge_asks[t] = 1
            a = anchor[i]
            b = anchor[j]
            lo = wp.min(wp.min(a, b), wp.min(a + way[i], b + way[j]))
            hi = wp.max(wp.max(a, b), wp.max(a + way[i], b + way[j]))
            slot = wp.atomic_add(count, 1, 1)
            if slot < new_edges.shape[0] and _valid_point(lo) and _valid_point(hi):
                new_edges[slot] = t
                edge_lo[t] = lo
                edge_hi[t] = hi
            else:
                much[0] = 1
    if t < faces.shape[0]:
        i = faces[t, 0]
        j = faces[t, 1]
        k = faces[t, 2]
        face_asks[t] = 0
        if asks[i] != 0 or asks[j] != 0 or asks[k] != 0:
            face_asks[t] = 1
            a = anchor[i]
            b = anchor[j]
            c = anchor[k]
            lo = wp.min(wp.min(wp.min(a, b), c), wp.min(wp.min(a + way[i], b + way[j]), c + way[k]))
            hi = wp.max(wp.max(wp.max(a, b), c), wp.max(wp.max(a + way[i], b + way[j]), c + way[k]))
            slot = wp.atomic_add(count, 2, 1)
            if not (slot < new_faces.shape[0] and _valid_point(lo) and _valid_point(hi)):
                much[0] = 1
                return
            new_faces[slot] = t
            face_lo[t] = lo
            face_hi[t] = hi
            first, span = _cells(lo, hi, inv_cell)
            if span[0] == 0:
                wide[0] = 1
            mask = wp.uint32(marks.shape[0] - 1)
            for z in range(span[2]):
                for y in range(span[1]):
                    for x in range(span[0]):
                        marks[_bucket(first[0] + x, first[1] + y, first[2] + z, mask)] = 1


@wp.kernel
def _note_listed(vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
                 ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32], asks: wp.array[wp.int32],
                 edge_asks: wp.array[wp.int32], face_asks: wp.array[wp.int32], threads: int,
                 notes: wp.array[wp.int64], much: wp.array[wp.int32]):
    """Note the listed pairs that have an asking vertex. Thread ``t`` of ``threads`` takes the pairs ``t``,
    ``t + threads``, ... of the two lists, one after the other."""
    k = int(wp.tid())
    vt = wp.min(pair_counts[0], vt_vertex.shape[0])
    total = vt + wp.min(pair_counts[1], ee_first.shape[0])
    while k < total:
        if k < vt:
            v = vt_vertex[k]
            f = vt_face[k]
            if asks[v] != 0 or face_asks[f] != 0:
                _note(_key(0, v, f), notes, much)
        else:
            a = ee_first[k - vt]
            b = ee_second[k - vt]
            if edge_asks[a] != 0 or edge_asks[b] != 0:
                _note(_key(1, a, b), notes, much)
        k += threads


@wp.kernel
def _look_round(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edge_lo: wp.array[wp.vec3],
                edge_hi: wp.array[wp.vec3], edge_status: wp.array[wp.int32], face_lo: wp.array[wp.vec3],
                face_hi: wp.array[wp.vec3], face_status: wp.array[wp.int32], face_asks: wp.array[wp.int32],
                pad: float, inv_cell: float, marks: wp.array[wp.int32], wide: wp.array[wp.int32],
                edges_round: wp.array[wp.int32], vertices_round: wp.array[wp.int32], faces_round: wp.array[wp.int32],
                round: wp.array[wp.int32]):
    """The primitives of the cloth that may come near one that moved (`_beside`), and their numbers in ``round``: the
    edges, the vertices, and the faces with no asking vertex. Thread ``t`` takes edge, vertex and face ``t``."""
    t = wp.tid()
    if t < edge_lo.shape[0] and edge_status[t] != 0:
        lo = edge_lo[t]
        hi = edge_hi[t]
        if _beside(lo, hi, pad + _ROUNDING * _max_abs(lo, hi), inv_cell, marks, wide):
            edges_round[wp.atomic_add(round, 0, 1)] = t
    if t < anchor.shape[0]:
        p = anchor[t]
        lo = wp.min(p, p + way[t])
        hi = wp.max(p, p + way[t])
        if _valid_point(lo) and _valid_point(hi):
            if _beside(lo, hi, pad + _ROUNDING * _max_abs(lo, hi), inv_cell, marks, wide):
                vertices_round[wp.atomic_add(round, 1, 1)] = t
    if t < face_lo.shape[0] and face_status[t] != 0 and face_asks[t] == 0:
        lo = face_lo[t]
        hi = face_hi[t]
        if _beside(lo, hi, pad + _ROUNDING * _max_abs(lo, hi), inv_cell, marks, wide):
            faces_round[wp.atomic_add(round, 2, 1)] = t


@wp.kernel
def _look_size(count: wp.array[wp.int32], round: wp.array[wp.int32], most: int, much: wp.array[wp.int32]):
    """``much`` when `_meet` would have more than ``most`` couples to look at."""
    couples = wp.int64(round[0]) * wp.int64(count[1]) + wp.int64(round[1]) * wp.int64(count[2])
    if couples + wp.int64(round[2]) * wp.int64(count[0]) > wp.int64(most):
        much[0] = 1


@wp.func
def _meet_vt(v: int, f: int, anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
             face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3], radius: float, pad: float, use_filter: int,
             near_offsets: wp.array[wp.int32], near: wp.array[wp.int32], notes: wp.array[wp.int64],
             vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32]):
    p = anchor[v]
    lo = wp.min(p, p + way[v])
    hi = wp.max(p, p + way[v])
    reach = pad + _ROUNDING * _max_abs(lo, hi)
    if _box_gap_sq(lo, hi, face_lo[f], face_hi[f]) >= reach * reach:
        return
    if not _open_vt(v, f, faces, use_filter, near_offsets, near) or not _near_vt(v, f, anchor, way, faces, radius):
        return
    if _noted(_key(0, v, f), notes):
        return
    slot = _reserve(pair_counts, 0, 1)
    if slot >= 0 and slot < vt_vertex.shape[0]:
        vt_vertex[slot] = v
        vt_face[slot] = f


@wp.func
def _meet_ee(e: int, other: int, anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
             edge_asks: wp.array[wp.int32], edge_lo: wp.array[wp.vec3], edge_hi: wp.array[wp.vec3], radius: float,
             pad: float, use_filter: int, near_offsets: wp.array[wp.int32], near: wp.array[wp.int32],
             notes: wp.array[wp.int64], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
             pair_counts: wp.array[wp.int32]):
    if other <= e and edge_asks[e] != 0:  # two that moved: once
        return
    lo = edge_lo[e]
    hi = edge_hi[e]
    reach = pad + _ROUNDING * _max_abs(lo, hi)
    if _box_gap_sq(lo, hi, edge_lo[other], edge_hi[other]) >= reach * reach:
        return
    if (not _open_ee(edges[e, 0], edges[e, 1], other, edges, use_filter, near_offsets, near)
            or not _near_ee(e, other, anchor, way, edges, radius)):
        return
    first = wp.min(e, other)
    second = wp.max(e, other)
    if _noted(_key(1, first, second), notes):
        return
    slot = _reserve(pair_counts, 1, 1)
    if slot >= 0 and slot < ee_first.shape[0]:
        ee_first[slot] = first
        ee_second[slot] = second


@wp.kernel
def _meet(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
          faces: wp.array2d[wp.int32], edge_asks: wp.array[wp.int32], edge_lo: wp.array[wp.vec3],
          edge_hi: wp.array[wp.vec3], face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3],
          vertices: wp.array[wp.int32], new_edges: wp.array[wp.int32], new_faces: wp.array[wp.int32],
          count: wp.array[wp.int32], edges_round: wp.array[wp.int32], vertices_round: wp.array[wp.int32],
          faces_round: wp.array[wp.int32], round: wp.array[wp.int32], radius: float, pad: float, use_filter: int,
          near_offsets: wp.array[wp.int32], near: wp.array[wp.int32], notes: wp.array[wp.int64], threads: int,
          vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
          ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32]):
    """The pairs that can meet and are not listed yet: every edge round the new ones with each of those, every vertex
    round with each new face, every other face round with each asking vertex. Thread ``t`` of ``threads`` takes the
    couples ``t``, ``t + threads``, ... of the three products, one after the other."""
    k = int(wp.tid())
    ee = round[0] * count[1]
    vf = ee + round[1] * count[2]
    total = vf + round[2] * count[0]
    while k < total:
        if k < ee:
            _meet_ee(edges_round[k // count[1]], new_edges[k % count[1]], anchor, way, edges, edge_asks, edge_lo,
                     edge_hi, radius, pad, use_filter, near_offsets, near, notes, ee_first, ee_second, pair_counts)
        elif k < vf:
            _meet_vt(vertices_round[(k - ee) // count[2]], new_faces[(k - ee) % count[2]], anchor, way, faces, face_lo,
                     face_hi, radius, pad, use_filter, near_offsets, near, notes, vt_vertex, vt_face, pair_counts)
        else:
            _meet_vt(vertices[(k - vf) % count[0]], faces_round[(k - vf) // count[0]], anchor, way, faces, face_lo,
                     face_hi, radius, pad, use_filter, near_offsets, near, notes, vt_vertex, vt_face, pair_counts)
        k += threads


@wp.kernel
def _look_done(vt_capacity: int, ee_capacity: int,
               pair_counts: wp.array[wp.int32], much: wp.array[wp.int32], incomplete: wp.array[wp.int32],
               starved: wp.array[wp.int32], refresh: wp.array[wp.int32], searches: wp.array[wp.int32]):
    """After the search: ``much`` when it could not take all that ask, else no vertex asks any more. Lists too short
    stop the cloth (``incomplete``), as after a whole search (`broadphase._finish`), until the caller searches again."""
    if much[0] != 0:
        return
    refresh[0] = 0
    searches[0] = searches[0] + 1
    if pair_counts[0] > vt_capacity or pair_counts[1] > ee_capacity:
        incomplete[0] = 1
        starved[0] = 1


class Nearby:
    """The search for the asking vertices on the lists of ``broadphase``. ``much`` (int32 [1], on the device): the last
    `search` could not take them all, and the lists and rooms are only good for a whole search."""

    def __init__(self, broadphase):
        self.broadphase = b = broadphase
        d, n = b.device, b.model.vertex_count
        most = min(MOST, n)
        self.asks = wp.zeros(n, dtype=wp.int32, device=d)
        """1 for each vertex that asks for a new room at the next `search` (written by the caller)."""
        self.vertices = wp.zeros(most, dtype=wp.int32, device=d)
        self.edges = wp.zeros(_SHARE * most, dtype=wp.int32, device=d)
        self.faces = wp.zeros(_SHARE * most, dtype=wp.int32, device=d)
        self.count = wp.zeros(3, dtype=wp.int32, device=d)
        self.much = wp.zeros(1, dtype=wp.int32, device=d)
        self.notes = wp.zeros(_NOTES, dtype=wp.int64, device=d)
        self.edge_asks = wp.zeros(b.model.edge_count, dtype=wp.int32, device=d)
        self.face_asks = wp.zeros(b.model.face_count, dtype=wp.int32, device=d)
        self.edges_round = wp.zeros(b.model.edge_count, dtype=wp.int32, device=d)
        self.vertices_round = wp.zeros(n, dtype=wp.int32, device=d)
        self.faces_round = wp.zeros(b.model.face_count, dtype=wp.int32, device=d)
        self.round = wp.zeros(3, dtype=wp.int32, device=d)
        self.marks = wp.zeros(_MARKS, dtype=wp.int32, device=d)
        self.wide = wp.zeros(1, dtype=wp.int32, device=d)
        self.searches = wp.zeros(1, dtype=wp.int32, device=d)
        """Number of these searches since the solver was created (a diagnostic)."""

    def search(self, candidate, planned, anchor, way, starved, refresh):
        """New rooms (``anchor``, ``way``) for the vertices that ask (``asks``), along ``planned`` from where they are
        (``candidate``), and the pairs that can meet there. Capturable in a CUDA graph."""
        m, d = self.broadphase.model, self.broadphase.device
        self.count.zero_()
        self.much.zero_()
        wp.launch(_new_rooms, dim=m.vertex_count, device=d,
                  inputs=[candidate, planned, self.asks, anchor, way, self.vertices, self.count, self.much])
        wp.capture_if(self.much, on_false=self._look, anchor=anchor, way=way, starved=starved, refresh=refresh)

    def _look(self, anchor, way, starved, refresh):
        b = self.broadphase
        m, d = b.model, b.device
        self.notes.fill_(-1)
        self.marks.zero_()
        self.wide.zero_()
        inv_cell = 1.0 / b.cell_size
        self.round.zero_()
        wp.launch(_new_boxes, dim=max(m.edge_count, m.face_count), device=d,
                  inputs=[anchor, way, m.edges_wp, m.faces_wp, self.asks, b.edge_lo, b.edge_hi, b.face_lo, b.face_hi,
                          self.edge_asks, self.face_asks, self.edges, self.faces, self.count, self.much, inv_cell,
                          self.marks, self.wide])
        threads = pair_threads(b.vt_capacity + b.ee_capacity, d)
        wp.launch(_note_listed, dim=threads, device=d,
                  inputs=[b.vt_vertex, b.vt_face, b.ee_first, b.ee_second, b.pair_counts, self.asks, self.edge_asks,
                          self.face_asks, threads, self.notes, self.much])
        wp.launch(_look_round, dim=max(m.edge_count, m.face_count, m.vertex_count), device=d,
                  inputs=[anchor, way, b.edge_lo, b.edge_hi, b.edge_status, b.face_lo, b.face_hi, b.face_status,
                          self.face_asks, b.pad, inv_cell, self.marks, self.wide, self.edges_round,
                          self.vertices_round, self.faces_round, self.round])
        most = min(COUPLES * (m.vertex_count + m.edge_count + m.face_count), 1 << 30)  # 1 << 30: an index counts them
        wp.launch(_look_size, dim=1, inputs=[self.count, self.round, most, self.much], device=d)
        wp.capture_if(self.much, on_false=self._meet, anchor=anchor, way=way, starved=starved, refresh=refresh)

    def _meet(self, anchor, way, starved, refresh):
        b = self.broadphase
        m, d = b.model, b.device
        threads = pair_threads(1 << 30, d)
        wp.launch(_meet, dim=threads, device=d,
                  inputs=[anchor, way, m.edges_wp, m.faces_wp, self.edge_asks, b.edge_lo, b.edge_hi, b.face_lo,
                          b.face_hi, self.vertices, self.edges, self.faces, self.count, self.edges_round,
                          self.vertices_round, self.faces_round, self.round, b.query_radius, b.pad,
                          1 if b.rings >= 2 else 0,
                          b.near_offsets_wp, b.near_wp, self.notes, threads, b.vt_vertex, b.vt_face, b.ee_first,
                          b.ee_second, b.pair_counts])
        wp.launch(_look_done, dim=1, device=d,
                  inputs=[b.vt_capacity, b.ee_capacity, b.pair_counts, self.much, b.incomplete,
                          starved, refresh, self.searches])
