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

The searches have no grid: every edge of the cloth is held against the box of every edge that moved to a new room, and
the vertices and faces likewise. That is cheap while those are few, and past `MOST` of them the caller makes a whole
search.
"""

import warp as wp

from .broadphase import (_flush_ee, _flush_vt, _box_gap_sq, _max_abs, _near_ee, _near_vt, _open_ee, _open_vt,
                         _PAIR_BUFFER, _ROUNDING, _valid_point, _vec_buffer, pair_threads)

wp.set_module_options({"enable_backward": False})

MOST = 128
"""Vertices one search here takes; with more, `much` is set and the caller searches the whole cloth. A search
here costs the more the more vertices ask, and in loose cloth the whole search is the cheaper one sooner than in a
knot: a number set for speed alone, the pairs that can meet are listed with any."""

_SHARE = 8
"""Edges or faces the lists here hold per vertex: about six edges and six faces meet at one of a triangle mesh."""

_NOTES = 1 << 19
"""Places of the hash table of the listed pairs (a power of two)."""

_PROBES = wp.constant(64)
"""Places tried for one pair; a table so full that one finds none sets `much`."""

_NONE = wp.constant(wp.int64(-1))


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
def _new_edges(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edges: wp.array2d[wp.int32], asks: wp.array[wp.int32],
               edge_lo: wp.array[wp.vec3], edge_hi: wp.array[wp.vec3], found: wp.array[wp.int32],
               count: wp.array[wp.int32], much: wp.array[wp.int32]):
    """The edges of the asking vertices, and their boxes along their new ways."""
    e = wp.tid()
    i = edges[e, 0]
    j = edges[e, 1]
    if asks[i] == 0 and asks[j] == 0:
        return
    slot = wp.atomic_add(count, 1, 1)
    if slot >= found.shape[0]:
        much[0] = 1
        return
    found[slot] = e
    a = anchor[i]
    b = anchor[j]
    lo = wp.min(wp.min(a, b), wp.min(a + way[i], b + way[j]))
    hi = wp.max(wp.max(a, b), wp.max(a + way[i], b + way[j]))
    if not (_valid_point(lo) and _valid_point(hi)):
        much[0] = 1
    edge_lo[e] = lo
    edge_hi[e] = hi


@wp.kernel
def _new_faces(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], faces: wp.array2d[wp.int32], asks: wp.array[wp.int32],
               face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3], found: wp.array[wp.int32],
               count: wp.array[wp.int32], much: wp.array[wp.int32]):
    """`_new_edges` for the faces."""
    f = wp.tid()
    i = faces[f, 0]
    j = faces[f, 1]
    k = faces[f, 2]
    if asks[i] == 0 and asks[j] == 0 and asks[k] == 0:
        return
    slot = wp.atomic_add(count, 2, 1)
    if slot >= found.shape[0]:
        much[0] = 1
        return
    found[slot] = f
    a = anchor[i]
    b = anchor[j]
    c = anchor[k]
    lo = wp.min(wp.min(wp.min(a, b), c), wp.min(wp.min(a + way[i], b + way[j]), c + way[k]))
    hi = wp.max(wp.max(wp.max(a, b), c), wp.max(wp.max(a + way[i], b + way[j]), c + way[k]))
    if not (_valid_point(lo) and _valid_point(hi)):
        much[0] = 1
    face_lo[f] = lo
    face_hi[f] = hi


@wp.kernel
def _note_listed(vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
                 ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32], faces: wp.array2d[wp.int32],
                 edges: wp.array2d[wp.int32], asks: wp.array[wp.int32], threads: int, notes: wp.array[wp.int64],
                 much: wp.array[wp.int32]):
    """Note the listed pairs that have an asking vertex. Thread ``t`` of ``threads`` takes the pairs ``t``,
    ``t + threads``, ... of the two lists, one after the other."""
    k = int(wp.tid())
    vt = wp.min(pair_counts[0], vt_vertex.shape[0])
    total = vt + wp.min(pair_counts[1], ee_first.shape[0])
    while k < total:
        if k < vt:
            v = vt_vertex[k]
            f = vt_face[k]
            if asks[v] != 0 or asks[faces[f, 0]] != 0 or asks[faces[f, 1]] != 0 or asks[faces[f, 2]] != 0:
                _note(_key(0, v, f), notes, much)
        else:
            a = ee_first[k - vt]
            b = ee_second[k - vt]
            if (asks[edges[a, 0]] != 0 or asks[edges[a, 1]] != 0 or asks[edges[b, 0]] != 0
                    or asks[edges[b, 1]] != 0):
                _note(_key(1, a, b), notes, much)
        k += threads


@wp.kernel
def _meet_edges(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                asks: wp.array[wp.int32], edge_lo: wp.array[wp.vec3], edge_hi: wp.array[wp.vec3],
                edge_status: wp.array[wp.int32], found: wp.array[wp.int32], count: wp.array[wp.int32], radius: float,
                pad: float, use_filter: int, near_offsets: wp.array[wp.int32], near: wp.array[wp.int32],
                notes: wp.array[wp.int64], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                pair_counts: wp.array[wp.int32]):
    """Every edge of the cloth against the edges of the asking vertices (of two of those, once)."""
    e = wp.tid()
    a = edges[e, 0]
    b = edges[e, 1]
    if edge_status[e] == 0:
        return
    asking = asks[a] != 0 or asks[b] != 0
    lo = edge_lo[e]
    hi = edge_hi[e]
    reach = pad + _ROUNDING * _max_abs(lo, hi)
    buffer = _vec_buffer()
    n = int(0)
    for k in range(wp.min(count[1], found.shape[0])):
        other = found[k]
        if asking and other <= e:
            continue
        if _box_gap_sq(lo, hi, edge_lo[other], edge_hi[other]) >= reach * reach:
            continue
        if not _open_ee(a, b, other, edges, use_filter, near_offsets, near):
            continue
        if not _near_ee(e, other, anchor, way, edges, radius):
            continue
        if _noted(_key(1, wp.min(e, other), wp.max(e, other)), notes):
            continue
        buffer[n] = other
        n += 1
        if n == _PAIR_BUFFER:
            _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_first.shape[0])
            n = 0
    if n > 0:
        _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_first.shape[0])


@wp.kernel
def _meet_faces(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3], found: wp.array[wp.int32],
                count: wp.array[wp.int32], radius: float, pad: float, use_filter: int,
                near_offsets: wp.array[wp.int32], near: wp.array[wp.int32], notes: wp.array[wp.int64],
                vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32]):
    """Every vertex of the cloth against the faces of the asking vertices."""
    v = wp.tid()
    p = anchor[v]
    lo = wp.min(p, p + way[v])
    hi = wp.max(p, p + way[v])
    if not (_valid_point(lo) and _valid_point(hi)):
        return
    reach = pad + _ROUNDING * _max_abs(lo, hi)
    buffer = _vec_buffer()
    n = int(0)
    for k in range(wp.min(count[2], found.shape[0])):
        f = found[k]
        if _box_gap_sq(lo, hi, face_lo[f], face_hi[f]) >= reach * reach:
            continue
        if not _open_vt(v, f, faces, use_filter, near_offsets, near):
            continue
        if not _near_vt(v, f, anchor, way, faces, radius):
            continue
        if _noted(_key(0, v, f), notes):
            continue
        buffer[n] = f
        n += 1
        if n == _PAIR_BUFFER:
            _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_vertex.shape[0])
            n = 0
    if n > 0:
        _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_vertex.shape[0])


@wp.kernel
def _meet_vertices(anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                   asks: wp.array[wp.int32], face_lo: wp.array[wp.vec3], face_hi: wp.array[wp.vec3],
                   face_status: wp.array[wp.int32], vertices: wp.array[wp.int32], count: wp.array[wp.int32],
                   radius: float, pad: float, use_filter: int, near_offsets: wp.array[wp.int32],
                   near: wp.array[wp.int32], notes: wp.array[wp.int64], vt_vertex: wp.array[wp.int32],
                   vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32]):
    """Every face of the cloth that has no asking vertex (`_meet_faces` takes those) against the asking vertices."""
    f = wp.tid()
    if face_status[f] == 0 or asks[faces[f, 0]] != 0 or asks[faces[f, 1]] != 0 or asks[faces[f, 2]] != 0:
        return
    lo = face_lo[f]
    hi = face_hi[f]
    reach = pad + _ROUNDING * _max_abs(lo, hi)
    for k in range(wp.min(count[0], vertices.shape[0])):
        v = vertices[k]
        p = anchor[v]
        if _box_gap_sq(lo, hi, wp.min(p, p + way[v]), wp.max(p, p + way[v])) >= reach * reach:
            continue
        if not _open_vt(v, f, faces, use_filter, near_offsets, near):
            continue
        if not _near_vt(v, f, anchor, way, faces, radius):
            continue
        if _noted(_key(0, v, f), notes):
            continue
        buffer = _vec_buffer()
        buffer[0] = f
        _flush_vt(v, buffer, 1, vt_vertex, vt_face, pair_counts, vt_vertex.shape[0])


@wp.kernel
def _look_done(vt_capacity: int, ee_capacity: int,
               pair_counts: wp.array[wp.int32], much: wp.array[wp.int32], incomplete: wp.array[wp.int32],
               starved: wp.array[wp.int32], refresh: wp.array[wp.int32], searches: wp.array[wp.int32]):
    """After the search: ``much`` when it could not take all that ask, else no vertex asks any more. Lists too short
    stop the cloth, as after a whole search (`broadphase._finish`, `solver._detected`)."""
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
        wp.capture_if(self.much, on_false=self._meet, anchor=anchor, way=way, starved=starved, refresh=refresh)

    def _meet(self, anchor, way, starved, refresh):
        b = self.broadphase
        m, d = b.model, b.device
        self.notes.fill_(-1)
        wp.launch(_new_edges, dim=m.edge_count, device=d,
                  inputs=[anchor, way, m.edges_wp, self.asks, b.edge_lo, b.edge_hi, self.edges, self.count, self.much])
        wp.launch(_new_faces, dim=m.face_count, device=d,
                  inputs=[anchor, way, m.faces_wp, self.asks, b.face_lo, b.face_hi, self.faces, self.count, self.much])
        threads = pair_threads(b.vt_capacity + b.ee_capacity, d)
        wp.launch(_note_listed, dim=threads, device=d,
                  inputs=[b.vt_vertex, b.vt_face, b.ee_first, b.ee_second, b.pair_counts, m.faces_wp, m.edges_wp,
                          self.asks, threads, self.notes, self.much])
        rule = [b.query_radius, b.pad, 1 if b.rings >= 2 else 0, b.near_offsets_wp, b.near_wp, self.notes]
        wp.launch(_meet_edges, dim=m.edge_count, device=d,
                  inputs=[anchor, way, m.edges_wp, self.asks, b.edge_lo, b.edge_hi, b.edge_status, self.edges,
                          self.count, *rule, b.ee_first, b.ee_second, b.pair_counts])
        wp.launch(_meet_faces, dim=m.vertex_count, device=d,
                  inputs=[anchor, way, m.faces_wp, b.face_lo, b.face_hi, self.faces, self.count, *rule, b.vt_vertex,
                          b.vt_face, b.pair_counts])
        wp.launch(_meet_vertices, dim=m.face_count, device=d,
                  inputs=[anchor, way, m.faces_wp, self.asks, b.face_lo, b.face_hi, b.face_status, self.vertices,
                          self.count, *rule, b.vt_vertex, b.vt_face, b.pair_counts])
        wp.launch(_look_done, dim=1, device=d,
                  inputs=[b.vt_capacity, b.ee_capacity, b.pair_counts, self.much, b.incomplete,
                          starved, refresh, self.searches])
