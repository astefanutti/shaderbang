# SPDX-License-Identifier: Apache-2.0
#
# Exact detection of the vertex-triangle and edge-edge contact pairs within the
# query radius, for the NeDO solver.
#
# The pair definition is adapted from NeDO (https://github.com/zhojyu/nedo,
# Apache-2.0), files nedo/collision/hash_kernels.py (segment_distance, the
# order of the tests in query_contacts), nedo/collision/hash.py (one undirected
# EE pair per couple of edges, stored as (min, max)) and
# nedo/collision/topology.py (contact_filter_keys: the topological filter).
# Changes: a new implementation in Warp kernels instead of Triton and PyTorch.
# The release bins every primitive by the centre of its box into cells as wide
# as the largest primitive, in a 64^3 periodic hash; here every primitive is
# inserted in each cell its box overlaps (cells sized from the rest mesh, a
# hashed table without periodic aliasing), queries report each pair once by a
# reference-cell rule, unusually large primitives go to a separate list (read
# whole while it is short, else through coarser levels of cells), and the pair
# lists are flat arrays with a device count
# that saturates instead of wrapping. segment_distance also takes the minimum
# with the four endpoint-to-segment distances (nearly parallel edges), and by
# default measures every edge as a segment (the release replaces an edge of
# squared length at most 1e-5 by its first vertex).

"""Vertex-triangle (VT) and edge-edge (EE) pair detection within a query radius.

The pair set is exactly:

- VT ``(v, f)``: ``v`` is not a vertex of face ``f``, the distance from ``v`` to the triangle is below the query
  radius, and no vertex of ``f`` lies within ``rings - 1`` edge hops of ``v``.
- EE ``(e1, e2)`` with ``e1 < e2``, each unordered couple once: the edges share no vertex, the segment distance is
  below the query radius, and no endpoint of ``e1`` lies within ``rings - 1`` hops of an endpoint of ``e2``. With
  ``edge_epsilon > 0`` an edge whose squared length is at most that is replaced by its first vertex, as
  ``segment_distance`` of the release does with 1e-5: the pair of such an edge with another that is within the
  radius of it but not of that vertex is then missing (an edge of 3.1 mm and one 15.2 mm from it, 18.0 mm from
  its first vertex, at a radius of 18 mm: ``tests/test_broadphase.py::test_short_edge_within_the_radius``), and
  DAT can then let the two cross (``test_short_edge_pair_holds_under_dat``).
- A primitive with a non-finite coordinate, or one above ``1e4`` in magnitude, takes no part.

:meth:`Broadphase.detect` can also be given the way that each vertex is about to go: it then lists every pair that can
come within the radius on those ways, by the same method, with the boxes of the primitives on their ways and
`_near_vt` and `_near_ee` in place of the distance test.

The distances are float32 values compared with the radius. A pair within a few float32 roundings of the radius
(about 14 nm at 18 mm) is listed or not by how the compiler rounded its distance, which can change with the GPU, the
compiler and any edit of the query kernels. The solver needs nothing material of those pairs:
``tests/test_broadphase.py::test_contract_at_the_radius`` says why, and checks the search up to a band of
1 micrometre around the radius on the device it runs on.

Method, all in Warp kernels with fixed launch dimensions (the whole :meth:`Broadphase.detect` can be captured in a
CUDA graph):

1. Each face and each edge gets its axis-aligned box. A primitive whose box spans at most ``max_span`` cells along
   every axis is inserted in every cell its box overlaps (a counting sort into a hashed table of buckets); a larger
   one goes to an "oversized" list. The cell size comes from the rest mesh and the query radius, so a stretched
   primitive never enlarges the cells of the others. When an oversized list holds more than ``_SHORT_LIST``
   primitives, the listed primitives are also inserted, the same way, in a second hashed table of coarse levels:
   level ``l`` has cells ``2^l`` times as wide, and a primitive goes to the first level on which its box spans at
   most ``max(max_span, 2)`` cells along every axis.
2. A query (a vertex for VT, an edge for EE) visits the cells overlapped by its own box inflated by the radius.
   A candidate primitive is examined only in the cell that contains the lowest corner of the intersection of the
   two boxes: that cell is overlapped by both boxes, so the candidate is examined exactly once. Two cells that share
   a bucket only cost extra reads. Each query also reads the short oversized lists whole, or else visits, by the
   same rule, its cells on each coarse level that holds any primitive (an oversized edge: on its own level, the
   oversized edges of larger id; on the levels above, all of them), and reads a level that holds few primitives
   from that level's own list. On a CUDA device a query is shared by ``QUERY_LANES`` threads, each taking every
   ``QUERY_LANES``-th candidate of each cell and list (``SPARSE_LANES`` for a ``sparse`` object).
3. Candidates pass the box gap test, the incidence test, the topological filter and the exact distance test, in
   this order. Survivors are appended to flat pair lists through a device counter, those of a block of threads
   together, in the order of the threads: the pairs of one query lie next to each other in the list. Every pass over
   the pairs reads the vertices of 32 neighbouring entries at a time, and entries that share vertices are read
   faster. The order of the blocks, and so of the list, differs from run to run. The threads of a ``sparse`` object
   append their pairs each by itself.

Every capacity that can overflow is counted on the device (:attr:`Broadphase.pair_counts`,
:attr:`Broadphase.overflow`, :attr:`Broadphase.incomplete`): nothing is dropped silently.
"""

import math

import numpy as np
import warp as wp

from .geometry import in_closed_ring, triangle_offset

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
"""Block dimension of every kernel of this module. One value for all: in Warp 1.17 a module launched with two block
dimensions can fail on a fresh compile."""

_SCAN_TILE = 4096
"""Elements per block of the prefix sum; the table may hold up to ``_SCAN_TILE ** 2`` buckets."""

_PAIR_BUFFER = 16
"""Pairs a query thread holds: when they are this many it stores them by itself, with an atomic add of its own; what it
holds at its end is stored together with the rest of its block (`_reserve_together`)."""

QUERY_LANES = 32
"""Threads per query (a vertex or an edge) on a CUDA device: each takes every ``QUERY_LANES``-th entry of the cells
and of the oversized list. A query's time is that of its longest candidate list, and contact queries have the
longest ones, so sharing them out is what makes the search fast. The threads of a block wait for each other before
they store their pairs (`_reserve_together`), and shorter shares keep that wait short. The CPU device runs one thread
per query."""

SPARSE_LANES = 16
"""Threads per query of a ``sparse`` `Broadphase` on a CUDA device. A search that finds next to nothing is paid by the
thread and by the wait of its blocks: fewer threads, none of which waits for another (`_reserve_alone`), make it
shorter."""

_QUERY_REGISTERS = 72
"""Registers per thread of the query kernels: with short per-thread lists, more resident threads pay. 64 makes one
search 0.94 times as long on two recorded states of wound cloth, but the searches and the passes over the pairs of a
time step together only 1.3 to 1.7 % shorter. A cap, like any edit of these kernels, can change how the compiler
rounds a distance, and so whether a pair within a few float32 roundings of the radius is listed: the solver needs
nothing material of those pairs (``tests/test_broadphase.py::test_contract_at_the_radius``)."""

COORDINATE_LIMIT = wp.constant(1.0e4)
"""Primitives with a coordinate above this magnitude (or not finite) take no part in the detection."""

_COARSE_BUCKETS = 8
"""Buckets of the coarse levels' table per primitive the oversized lists can hold, of each kind."""

_SHORT_LIST = 256
"""Oversized lists of at most this many primitives of each kind are read whole by every query, and not binned into
the coarse levels: binning has a fixed cost that a short list does not repay."""

_ROUNDING = wp.constant(4.8e-7)
"""Relative widening of the query boxes, four float32 ulps: the box tests must never reject a pair that the exact
distance test would accept."""

_vec_buffer = wp.types.vector(length=_PAIR_BUFFER, dtype=wp.int32)

COUNT_LIMIT = 1 << 30
"""Pair counts saturate here (a sheet collapsed to a point has more than 2^31 EE pairs at 150 x 150 vertices; an
int32 count would wrap and the negative slots would be written out of bounds). Capacities must stay below it, so a
saturated count always raises ``incomplete``."""

_COUNT_LIMIT = wp.constant(COUNT_LIMIT)

_MIN_CELL = 2.0 * 1.0e4 / float(1 << 30)
"""Smallest cell edge [m]: the cell coordinates of points within the coordinate limit must fit in int32."""

CELL_SCALE = 1.6
"""Default cell edge over ``max(2 * (query_radius + 1e-6), longest rest edge)``. Larger cells mean fewer grid entries
(a primitive overlaps fewer cells) and fewer cells per query, but longer candidate lists, which the query threads
share. Chosen for speed alone, on recorded positions of the 201 x 201 demo: the pairs listed are the same with any."""


# ---------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def _point_segment_sq(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    """Squared distance from ``p`` to the segment ``ab``, in coordinates local to ``a``."""
    w = p - a
    ab = b - a
    length_sq = wp.dot(ab, ab)
    t = float(0.0)
    if length_sq > 0.0:
        t = wp.clamp(wp.dot(w, ab) / length_sq, 0.0, 1.0)
    x = w - t * ab
    return wp.dot(x, x)


_PARALLEL = wp.constant(1.0e-3)
"""``sin^2`` of the angle between two segments (``(a e - b^2) / (a e)``) at or below which Ericson's parameters may be
wrong in float32. Above it the plain formula is within 1e-8 m of float64 for segments up to 0.1 m."""

_PARALLEL_SLACK = wp.constant(0.04)
"""Bound of ``sin`` of that angle (``sqrt(1e-3) = 0.032`` plus rounding): Ericson's result then overestimates the
distance by at most ``_PARALLEL_SLACK`` times the longer segment."""


@wp.func
def _ericson(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, epsilon: float):
    """Port of ``segment_distance`` of the release (Ericson's clamped closest points), squared.

    Also returns whether both segments were kept and are nearly parallel (the result may then overestimate).
    """
    u = q - p
    v = d - c
    r = p - c
    a = wp.dot(u, u)
    e = wp.dot(v, v)
    f = wp.dot(v, r)
    cr = wp.dot(u, r)
    s = float(0.0)
    t = float(0.0)
    loose = False
    if a <= epsilon:
        if e > epsilon:
            t = wp.clamp(f / e, 0.0, 1.0)
    elif e <= epsilon:
        s = wp.clamp(-cr / a, 0.0, 1.0)
    else:
        b = wp.dot(u, v)
        denom = a * e - b * b
        loose = denom <= _PARALLEL * (a * e)
        if denom > 0.0:
            s = wp.clamp((b * f - cr * e) / denom, 0.0, 1.0)
        t = (b * s + f) / e
        if t < 0.0:
            s = wp.clamp(-cr / a, 0.0, 1.0)
            t = 0.0
        elif t > 1.0:
            s = wp.clamp((b - cr) / a, 0.0, 1.0)
            t = 1.0
    # Edge-local coordinates avoid cancellation far from the origin.
    x = t * v - s * u - r
    return wp.dot(x, x), loose


@wp.func
def _endpoint_distance_sq(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3):
    """Smallest squared distance from an endpoint of one segment to the other segment."""
    return wp.min(wp.min(_point_segment_sq(p, c, d), _point_segment_sq(q, c, d)),
                  wp.min(_point_segment_sq(c, p, q), _point_segment_sq(d, p, q)))


@wp.func
def segment_distance_sq(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, epsilon: float):
    """Squared distance between the segments ``pq`` and ``cd``.

    Port of ``segment_distance`` of the release (Ericson's clamped closest points). A segment whose squared length is
    at most ``epsilon`` is replaced by its first point (``p`` or ``c``).

    Change: for nearly parallel segments (``sin^2`` of the angle at most ``_PARALLEL``) the result is also the minimum
    with the four endpoint-to-segment distances. There the float32 ``a e - b^2`` is noise, Ericson's parameters can
    stop at a point pair that is not the closest, and the distance came out up to ``length * angle`` too large
    (5.6e-6 m for 15 mm edges, 4e-4 m for 1 m edges; the release's float32 formula does the same). Every candidate is
    a pair of points of the two segments, so the minimum never undershoots; when the true minimum is on the boundary
    of the parameter square it is one of the four endpoint distances, which are well conditioned, and when it is
    inside, nearly parallel segments keep the boundary within ``length^2 sin^2 / (2 d)`` of it.
    """
    distance_sq, loose = _ericson(p, q, c, d, epsilon)
    if loose:
        distance_sq = wp.min(distance_sq, _endpoint_distance_sq(p, q, c, d))
    return distance_sq


@wp.func
def _segments_within(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, epsilon: float, radius: float,
                     radius_sq: float):
    """``segment_distance_sq(p, q, c, d, epsilon) < radius_sq``, with the endpoint distances computed only when they
    can change the answer: Ericson rejected a nearly parallel pair by less than its error bound.

    On the valley ``t = t_opt(s)`` the distance changes by at most ``|u| sin(angle)`` per unit of ``s``, so a wrong
    ``s`` costs at most the longer length times ``sin(angle) <= _PARALLEL_SLACK``; the clamped branches of Ericson
    return the minimum over one side of the parameter square, which keeps the same bound. The test
    ``test_segment_distance_near_parallel`` checks the bound on random nearly parallel segments up to 1 m.
    """
    distance_sq, loose = _ericson(p, q, c, d, epsilon)
    if distance_sq < radius_sq:
        return True
    if not loose:
        return False
    reach = radius + _PARALLEL_SLACK * wp.sqrt(wp.max(wp.length_sq(q - p), wp.length_sq(d - c)))
    if distance_sq >= reach * reach:
        return False
    return _endpoint_distance_sq(p, q, c, d) < radius_sq


@wp.func
def _valid_point(p: wp.vec3):
    """Finite and within the coordinate limit (a NaN fails every comparison)."""
    return wp.abs(p[0]) <= COORDINATE_LIMIT and wp.abs(p[1]) <= COORDINATE_LIMIT and wp.abs(p[2]) <= COORDINATE_LIMIT


@wp.func
def _max_abs(lo: wp.vec3, hi: wp.vec3):
    return wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))


@wp.func
def _cell(p: wp.vec3, inv_cell: float):
    return wp.vec3i(int(wp.floor(p[0] * inv_cell)), int(wp.floor(p[1] * inv_cell)), int(wp.floor(p[2] * inv_cell)))


@wp.func
def _bucket(ix: int, iy: int, iz: int, mask: wp.uint32):
    """Bucket of a cell: a multiplicative hash with a murmur-style finaliser, masked to the table size."""
    h = (wp.uint32(ix) * wp.uint32(0x8DA6B343) + wp.uint32(iy) * wp.uint32(0xD8163841)
         + wp.uint32(iz) * wp.uint32(0xCB1AB31F))
    h = h ^ (h >> wp.uint32(16))
    h = h * wp.uint32(0x85EBCA6B)
    h = h ^ (h >> wp.uint32(13))
    return int(h & mask)


@wp.func
def _first_in_box(c0: wp.vec3i, span: wp.vec3i, n: int, bucket: int, mask: wp.uint32):
    """Whether no cell before the ``n``-th one of the box (x fastest) falls in the same bucket.

    A primitive is stored once per bucket, so a query never sees it twice in one bucket.
    """
    for m in range(n):
        mx = m % span[0]
        my = (m // span[0]) % span[1]
        mz = m // (span[0] * span[1])
        if _bucket(c0[0] + mx, c0[1] + my, c0[2] + mz, mask) == bucket:
            return False
    return True


@wp.func
def _box_gap_sq(lo: wp.vec3, hi: wp.vec3, other_lo: wp.vec3, other_hi: wp.vec3):
    g = wp.max(wp.max(lo - other_hi, other_lo - hi), wp.vec3(0.0))
    return wp.dot(g, g)


# ---------------------------------------------------------------------------------------------------------------------
# Binning: boxes, counting sort into the buckets
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def _classify(lo: wp.vec3, hi: wp.vec3, valid: bool, inv_cell: float, max_span: int, prim: int,
              prim_lo: wp.array(dtype=wp.vec3), prim_hi: wp.array(dtype=wp.vec3),
              status: wp.array(dtype=wp.int32), over_list: wp.array(dtype=wp.int32),
              over_count: wp.array(dtype=wp.int32), kind: int, over_capacity: int,
              overflow: wp.array(dtype=wp.int32)):
    """Store the box and the status (0 skipped, 1 in the grid, 2 oversized) of a primitive."""
    prim_lo[prim] = lo
    prim_hi[prim] = hi
    if not valid:
        status[prim] = 0
        return 0
    span = _cell(hi, inv_cell) - _cell(lo, inv_cell) + wp.vec3i(1)
    if span[0] > max_span or span[1] > max_span or span[2] > max_span:
        status[prim] = 2
        slot = wp.atomic_add(over_count, kind, 1)
        if slot < over_capacity:
            over_list[kind * over_capacity + slot] = prim
        else:
            wp.atomic_add(overflow, 2 + kind, 1)
        return 2
    status[prim] = 1
    return 1


@wp.func
def _count_cells(lo: wp.vec3, hi: wp.vec3, inv_cell: float, mask: wp.uint32, table_offset: int,
                 bucket_count: wp.array(dtype=wp.int32)):
    c0 = _cell(lo, inv_cell)
    span = _cell(hi, inv_cell) - c0 + wp.vec3i(1)
    n = int(0)
    for iz in range(span[2]):
        for iy in range(span[1]):
            for ix in range(span[0]):
                b = _bucket(c0[0] + ix, c0[1] + iy, c0[2] + iz, mask)
                if _first_in_box(c0, span, n, b, mask):
                    wp.atomic_add(bucket_count, table_offset + b, 1)
                n += 1


@wp.func
def _scatter_cells(prim: int, lo: wp.vec3, hi: wp.vec3, inv_cell: float, mask: wp.uint32, table_offset: int,
                   kind: int, bucket_start: wp.array(dtype=wp.int32), bucket_count: wp.array(dtype=wp.int32),
                   entries: wp.array(dtype=wp.int32), entry_capacity: int, overflow: wp.array(dtype=wp.int32)):
    c0 = _cell(lo, inv_cell)
    span = _cell(hi, inv_cell) - c0 + wp.vec3i(1)
    n = int(0)
    for iz in range(span[2]):
        for iy in range(span[1]):
            for ix in range(span[0]):
                b = _bucket(c0[0] + ix, c0[1] + iy, c0[2] + iz, mask)
                if _first_in_box(c0, span, n, b, mask):
                    slot = bucket_start[table_offset + b] + wp.atomic_sub(bucket_count, table_offset + b, 1) - 1
                    if slot < entry_capacity:
                        entries[slot] = prim
                    else:
                        wp.atomic_add(overflow, kind, 1)
                n += 1


@wp.kernel
def _bin_faces(positions: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), inv_cell: float,
               mask: wp.uint32, max_span: int, face_lo: wp.array(dtype=wp.vec3), face_hi: wp.array(dtype=wp.vec3),
               face_status: wp.array(dtype=wp.int32), over_list: wp.array(dtype=wp.int32),
               over_count: wp.array(dtype=wp.int32), over_capacity: int, overflow: wp.array(dtype=wp.int32),
               bucket_count: wp.array(dtype=wp.int32)):
    f = wp.tid()
    a = positions[faces[f, 0]]
    b = positions[faces[f, 1]]
    c = positions[faces[f, 2]]
    lo = wp.min(wp.min(a, b), c)
    hi = wp.max(wp.max(a, b), c)
    valid = _valid_point(a) and _valid_point(b) and _valid_point(c)
    state = _classify(lo, hi, valid, inv_cell, max_span, f, face_lo, face_hi, face_status, over_list, over_count, 0,
                      over_capacity, overflow)
    if state == 1:
        _count_cells(lo, hi, inv_cell, mask, 0, bucket_count)


@wp.kernel
def _bin_edges(positions: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32), inv_cell: float,
               mask: wp.uint32, max_span: int, table_offset: int, edge_lo: wp.array(dtype=wp.vec3),
               edge_hi: wp.array(dtype=wp.vec3), edge_status: wp.array(dtype=wp.int32),
               over_list: wp.array(dtype=wp.int32), over_count: wp.array(dtype=wp.int32), over_capacity: int,
               overflow: wp.array(dtype=wp.int32), bucket_count: wp.array(dtype=wp.int32)):
    e = wp.tid()
    a = positions[edges[e, 0]]
    b = positions[edges[e, 1]]
    lo = wp.min(a, b)
    hi = wp.max(a, b)
    valid = _valid_point(a) and _valid_point(b)
    state = _classify(lo, hi, valid, inv_cell, max_span, e, edge_lo, edge_hi, edge_status, over_list, over_count, 1,
                      over_capacity, overflow)
    if state == 1:
        _count_cells(lo, hi, inv_cell, mask, table_offset, bucket_count)


@wp.kernel
def _bin_faces_along(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
                     faces: wp.array2d(dtype=wp.int32), inv_cell: float, mask: wp.uint32, max_span: int,
                     face_lo: wp.array(dtype=wp.vec3), face_hi: wp.array(dtype=wp.vec3),
                     face_status: wp.array(dtype=wp.int32), over_list: wp.array(dtype=wp.int32),
                     over_count: wp.array(dtype=wp.int32), over_capacity: int,
                     overflow: wp.array(dtype=wp.int32), bucket_count: wp.array(dtype=wp.int32)):
    """`_bin_faces` with the box of each face on its way: it holds the three corners where they are and at the end
    of their ways."""
    f = wp.tid()
    a = positions[faces[f, 0]]
    b = positions[faces[f, 1]]
    c = positions[faces[f, 2]]
    a1 = a + way[faces[f, 0]]
    b1 = b + way[faces[f, 1]]
    c1 = c + way[faces[f, 2]]
    lo = wp.min(wp.min(wp.min(a, b), c), wp.min(wp.min(a1, b1), c1))
    hi = wp.max(wp.max(wp.max(a, b), c), wp.max(wp.max(a1, b1), c1))
    valid = (_valid_point(a) and _valid_point(b) and _valid_point(c)
             and _valid_point(a1) and _valid_point(b1) and _valid_point(c1))
    state = _classify(lo, hi, valid, inv_cell, max_span, f, face_lo, face_hi, face_status, over_list, over_count, 0,
                      over_capacity, overflow)
    if state == 1:
        _count_cells(lo, hi, inv_cell, mask, 0, bucket_count)


@wp.kernel
def _bin_edges_along(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
                     edges: wp.array2d(dtype=wp.int32), inv_cell: float, mask: wp.uint32, max_span: int,
                     table_offset: int,
                     edge_lo: wp.array(dtype=wp.vec3), edge_hi: wp.array(dtype=wp.vec3),
                     edge_status: wp.array(dtype=wp.int32), over_list: wp.array(dtype=wp.int32),
                     over_count: wp.array(dtype=wp.int32), over_capacity: int, overflow: wp.array(dtype=wp.int32),
                     bucket_count: wp.array(dtype=wp.int32)):
    """`_bin_edges` with the box of each edge on its way."""
    e = wp.tid()
    a = positions[edges[e, 0]]
    b = positions[edges[e, 1]]
    a1 = a + way[edges[e, 0]]
    b1 = b + way[edges[e, 1]]
    lo = wp.min(wp.min(a, b), wp.min(a1, b1))
    hi = wp.max(wp.max(a, b), wp.max(a1, b1))
    valid = _valid_point(a) and _valid_point(b) and _valid_point(a1) and _valid_point(b1)
    state = _classify(lo, hi, valid, inv_cell, max_span, e, edge_lo, edge_hi, edge_status, over_list, over_count, 1,
                      over_capacity, overflow)
    if state == 1:
        _count_cells(lo, hi, inv_cell, mask, table_offset, bucket_count)


@wp.kernel
def _scatter(prim_lo: wp.array(dtype=wp.vec3), prim_hi: wp.array(dtype=wp.vec3), status: wp.array(dtype=wp.int32),
             inv_cell: float, mask: wp.uint32, table_offset: int, kind: int, bucket_start: wp.array(dtype=wp.int32),
             bucket_count: wp.array(dtype=wp.int32), entries: wp.array(dtype=wp.int32), entry_capacity: int,
             overflow: wp.array(dtype=wp.int32)):
    prim = wp.tid()
    if status[prim] != 1:
        return
    _scatter_cells(prim, prim_lo[prim], prim_hi[prim], inv_cell, mask, table_offset, kind, bucket_start,
                   bucket_count, entries, entry_capacity, overflow)


@wp.func
def _coarse_bucket(ix: int, iy: int, iz: int, level: int, mask: wp.uint32):
    """Bucket of a cell of a coarse level: `_bucket`'s hash with the level mixed in."""
    h = (wp.uint32(ix) * wp.uint32(0x8DA6B343) + wp.uint32(iy) * wp.uint32(0xD8163841)
         + wp.uint32(iz) * wp.uint32(0xCB1AB31F) + wp.uint32(level) * wp.uint32(0x9E3779B1))
    h = h ^ (h >> wp.uint32(16))
    h = h * wp.uint32(0x85EBCA6B)
    h = h ^ (h >> wp.uint32(13))
    return int(h & mask)


@wp.func
def _first_in_coarse_box(c0: wp.vec3i, span: wp.vec3i, n: int, level: int, bucket: int, mask: wp.uint32):
    """`_first_in_box` for the cells of a coarse level, walked in the same order without its divisions: a box there
    spans up to ``coarse_span`` cells along each axis, and this runs for every one of them."""
    m = int(0)
    for mz in range(span[2]):
        for my in range(span[1]):
            for mx in range(span[0]):
                if m >= n:
                    return True
                if _coarse_bucket(c0[0] + mx, c0[1] + my, c0[2] + mz, level, mask) == bucket:
                    return False
                m += 1
    return True


@wp.func
def _coarse_level(lo: wp.vec3, hi: wp.vec3, coarse_inv: wp.array(dtype=float), levels: int, max_span: int):
    """The first coarse level whose cells a box spans at most ``max_span`` of along every axis (the last one if
    none: a box within the coordinate limit spans at most two of its cells)."""
    level = int(1)
    while level < levels:
        inv = coarse_inv[level]
        span = _cell(hi, inv) - _cell(lo, inv) + wp.vec3i(1)
        if span[0] <= max_span and span[1] <= max_span and span[2] <= max_span:
            return level
        level += 1
    return levels


@wp.kernel
def _coarse_reset(over_count: wp.array(dtype=wp.int32), over_capacity: int, short_list: int,
                  level_counts: wp.array(dtype=wp.int32), level_top: wp.array(dtype=wp.int32),
                  listed: wp.array(dtype=wp.int32)):
    """Empty coarse levels, and ``listed`` set when an oversized list holds more than ``short_list`` primitives:
    both kinds are then binned into them (else the queries read the lists whole)."""
    i = wp.tid()
    level_counts[i] = 0
    if i < 2:
        level_top[i] = 0
    if i == 0:
        longest = wp.max(wp.min(over_count[0], over_capacity), wp.min(over_count[1], over_capacity))
        listed[0] = wp.where(longest > short_list, 1, 0)


@wp.kernel
def _bin_coarse(face_lo: wp.array(dtype=wp.vec3), face_hi: wp.array(dtype=wp.vec3), edge_lo: wp.array(dtype=wp.vec3),
                edge_hi: wp.array(dtype=wp.vec3), over_list: wp.array(dtype=wp.int32),
                over_count: wp.array(dtype=wp.int32), over_capacity: int, coarse_inv: wp.array(dtype=float),
                levels: int, max_span: int, mask: wp.uint32, table_size: int, face_level: wp.array(dtype=wp.int32),
                edge_level: wp.array(dtype=wp.int32), level_counts: wp.array(dtype=wp.int32),
                level_top: wp.array(dtype=wp.int32), coarse_count: wp.array(dtype=wp.int32)):
    """The level of each listed oversized primitive (faces, then edges), and its cells' counts in the coarse table."""
    t = wp.tid()
    kind = t // over_capacity
    k = t - kind * over_capacity
    if k >= wp.min(over_count[kind], over_capacity):
        return
    prim = over_list[t]
    lo = wp.vec3()
    hi = wp.vec3()
    if kind == 0:
        lo = face_lo[prim]
        hi = face_hi[prim]
    else:
        lo = edge_lo[prim]
        hi = edge_hi[prim]
    level = _coarse_level(lo, hi, coarse_inv, levels, max_span)
    if kind == 0:
        face_level[prim] = level
    else:
        edge_level[prim] = level
    wp.atomic_add(level_counts, kind * (levels + 1) + level, 1)
    wp.atomic_max(level_top, kind, level)
    inv = coarse_inv[level]
    c0 = _cell(lo, inv)
    span = _cell(hi, inv) - c0 + wp.vec3i(1)
    n = int(0)
    for iz in range(span[2]):
        for iy in range(span[1]):
            for ix in range(span[0]):
                b = _coarse_bucket(c0[0] + ix, c0[1] + iy, c0[2] + iz, level, mask)
                if _first_in_coarse_box(c0, span, n, level, b, mask):
                    wp.atomic_add(coarse_count, kind * table_size + b, 1)
                n += 1


@wp.kernel
def _level_starts(level_counts: wp.array(dtype=wp.int32), level_start: wp.array(dtype=wp.int32),
                  level_fill: wp.array(dtype=wp.int32)):
    """Where each level's own list starts (faces' levels, then edges'), one thread."""
    total = int(0)
    for j in range(level_counts.shape[0]):
        level_start[j] = total
        level_fill[j] = 0
        total += level_counts[j]


@wp.kernel
def _scatter_coarse(face_lo: wp.array(dtype=wp.vec3), face_hi: wp.array(dtype=wp.vec3),
                    edge_lo: wp.array(dtype=wp.vec3), edge_hi: wp.array(dtype=wp.vec3),
                    over_list: wp.array(dtype=wp.int32), over_count: wp.array(dtype=wp.int32), over_capacity: int,
                    coarse_inv: wp.array(dtype=float), mask: wp.uint32, table_size: int,
                    face_level: wp.array(dtype=wp.int32), edge_level: wp.array(dtype=wp.int32),
                    coarse_start: wp.array(dtype=wp.int32), coarse_count: wp.array(dtype=wp.int32),
                    coarse_entries: wp.array(dtype=wp.int32), coarse_capacity: int, levels: int,
                    level_start: wp.array(dtype=wp.int32), level_fill: wp.array(dtype=wp.int32),
                    level_list: wp.array(dtype=wp.int32)):
    t = wp.tid()
    kind = t // over_capacity
    k = t - kind * over_capacity
    if k >= wp.min(over_count[kind], over_capacity):
        return
    prim = over_list[t]
    lo = wp.vec3()
    hi = wp.vec3()
    level = int(0)
    if kind == 0:
        lo = face_lo[prim]
        hi = face_hi[prim]
        level = face_level[prim]
    else:
        lo = edge_lo[prim]
        hi = edge_hi[prim]
        level = edge_level[prim]
    j = kind * (levels + 1) + level
    level_list[level_start[j] + wp.atomic_add(level_fill, j, 1)] = prim
    inv = coarse_inv[level]
    c0 = _cell(lo, inv)
    span = _cell(hi, inv) - c0 + wp.vec3i(1)
    n = int(0)
    for iz in range(span[2]):
        for iy in range(span[1]):
            for ix in range(span[0]):
                b = _coarse_bucket(c0[0] + ix, c0[1] + iy, c0[2] + iz, level, mask)
                if _first_in_coarse_box(c0, span, n, level, b, mask):
                    slot = (coarse_start[kind * table_size + b]
                            + wp.atomic_sub(coarse_count, kind * table_size + b, 1) - 1)
                    if slot < coarse_capacity:  # never false: the capacity holds coarse_span^3 cells a primitive
                        coarse_entries[slot] = prim
                n += 1


# ---------------------------------------------------------------------------------------------------------------------
# Prefix sum (block scans, a scan of the block sums in one block, then a per-element fix-up)
# ---------------------------------------------------------------------------------------------------------------------


@wp.kernel
def _scan_blocks(values: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32), sums: wp.array(dtype=wp.int32)):
    block = wp.tid()
    t = wp.tile_load(values, shape=_SCAN_TILE, offset=block * _SCAN_TILE)
    wp.tile_store(out, wp.tile_scan_exclusive(t), offset=block * _SCAN_TILE)
    wp.tile_store(sums, wp.tile_sum(t), offset=block)


@wp.kernel
def _scan_sums(sums: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    t = wp.tile_load(sums, shape=_SCAN_TILE)
    wp.tile_store(out, wp.tile_scan_exclusive(t))


@wp.kernel
def _scan_add(out: wp.array(dtype=wp.int32), block_offsets: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = out[i] + block_offsets[i // _SCAN_TILE]


# ---------------------------------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def _reserve(pair_counts: wp.array(dtype=wp.int32), kind: int, n: int):
    """First slot of ``n`` new pairs, or -1 once the count has reached ``COUNT_LIMIT`` (the reservation is undone).

    The first refused reservation saw only successful ones before it, so the final count is at least the limit. Each
    thread holds at most one pending reservation of at most ``_PAIR_BUFFER``, so the counter stays far below 2^31
    (an int32 count that wraps gives negative slots, written out of bounds).
    """
    base = wp.atomic_add(pair_counts, kind, n)
    if base >= _COUNT_LIMIT:
        wp.atomic_sub(pair_counts, kind, n)
        return -1
    return base


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    __shared__ int sums[32];  // of the warps: at most 1024 threads a block
    int upto = n;  // the pairs of the warp's threads up to this one
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += other;
    }
    if (lane == 31) sums[warp] = upto;
    __syncthreads();
    int before = upto - n, all = 0;
    for (int k = 0; k < warps; ++k) {
        if (k < warp) before += sums[k];
        all += sums[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int first = 0;
        if (all > 0) {
            first = atomicAdd(&wp::index(pair_counts, kind), all);
            if (first >= limit) {
                atomicSub(&wp::index(pair_counts, kind), all);
                first = -1;
            }
        }
        sums[0] = first;
    }
    __syncthreads();
    return sums[0] < 0 ? -1 : sums[0] + before;
#else
    if (n == 0) return 0;
    const int first = wp::atomic_add(pair_counts, kind, n);
    if (first < limit) return first;
    wp::atomic_sub(pair_counts, kind, n);
    return -1;
#endif
""")
def _reserve_together(pair_counts: wp.array(dtype=wp.int32), kind: int, n: int, limit: int) -> int:
    """`_reserve` for all the threads of a block at once: one atomic add, and the rooms of the threads follow each
    other in their order. ``n``: the pairs of the calling thread, which may be none; ``limit``: ``COUNT_LIMIT``. Every
    thread of the block must come here, once: the launch is of whole blocks (`_whole_blocks`) and no thread returns
    before. On the CPU device, whose threads run one after the other, each reserves its own room."""
    ...


@wp.func
def _reserve_alone(pair_counts: wp.array(dtype=wp.int32), kind: int, n: int, limit: int) -> int:
    """`_reserve` in the place of `_reserve_together`: each thread for itself, and only when it has pairs."""
    base = -1
    if n > 0:
        base = _reserve(pair_counts, kind, n)
    return base


@wp.func
def _flush_vt(v: int, buffer: _vec_buffer, n: int, vt_vertex: wp.array(dtype=wp.int32),
              vt_face: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32), capacity: int):
    """Store the buffered pairs (nothing once the count is saturated)."""
    _store_vt(v, buffer, n, _reserve(pair_counts, 0, n), vt_vertex, vt_face, capacity)


@wp.func
def _store_vt(v: int, buffer: _vec_buffer, n: int, base: int, vt_vertex: wp.array(dtype=wp.int32),
              vt_face: wp.array(dtype=wp.int32), capacity: int):
    if base >= 0:
        for j in range(n):
            slot = base + j
            if slot < capacity:
                vt_vertex[slot] = v
                vt_face[slot] = buffer[j]


@wp.func
def _flush_ee(e: int, buffer: _vec_buffer, n: int, ee_first: wp.array(dtype=wp.int32),
              ee_second: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32), capacity: int):
    """Store the buffered pairs as (min, max) (nothing once the count is saturated)."""
    _store_ee(e, buffer, n, _reserve(pair_counts, 1, n), ee_first, ee_second, capacity)


@wp.func
def _store_ee(e: int, buffer: _vec_buffer, n: int, base: int, ee_first: wp.array(dtype=wp.int32),
              ee_second: wp.array(dtype=wp.int32), capacity: int):
    if base >= 0:
        for j in range(n):
            slot = base + j
            if slot < capacity:
                other = buffer[j]
                ee_first[slot] = wp.min(e, other)
                ee_second[slot] = wp.max(e, other)


@wp.func
def _store_vt_alone(v: int, buffer: _vec_buffer, n: int, base: int, vt_vertex: wp.array(dtype=wp.int32),
                    vt_face: wp.array(dtype=wp.int32), capacity: int):
    """`_store_vt` after `_reserve_alone`. Without this test, which `_store_vt` does not need, a search that finds
    nothing took 1.04 to 1.11 times as long (the falling sheet of examples/cloth_xpbd_dat.py, RTX 5090)."""
    if n > 0:
        _store_vt(v, buffer, n, base, vt_vertex, vt_face, capacity)


@wp.func
def _store_ee_alone(e: int, buffer: _vec_buffer, n: int, base: int, ee_first: wp.array(dtype=wp.int32),
                    ee_second: wp.array(dtype=wp.int32), capacity: int):
    """`_store_ee` after `_reserve_alone`, as `_store_vt_alone`."""
    if n > 0:
        _store_ee(e, buffer, n, base, ee_first, ee_second, capacity)


@wp.func
def _open_vt(v: int, f: int, faces: wp.array2d(dtype=wp.int32), use_filter: int,
             near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32)):
    """Whether the mesh lets the pair be one: the incidence test and the topological filter."""
    i0 = faces[f, 0]
    i1 = faces[f, 1]
    i2 = faces[f, 2]
    if v == i0 or v == i1 or v == i2:
        return False
    if use_filter != 0:
        if (in_closed_ring(v, i0, near_offsets, near) or in_closed_ring(v, i1, near_offsets, near)
                or in_closed_ring(v, i2, near_offsets, near)):
            return False
    return True


@wp.func
def _open_ee(a: int, b: int, e2: int, edges: wp.array2d(dtype=wp.int32), use_filter: int,
             near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32)):
    """`_open_vt` for the edge ``ab`` and the edge ``e2``."""
    c = edges[e2, 0]
    d = edges[e2, 1]
    if a == c or a == d or b == c or b == d:
        return False
    if use_filter != 0:
        if (in_closed_ring(a, c, near_offsets, near) or in_closed_ring(a, d, near_offsets, near)
                or in_closed_ring(b, c, near_offsets, near) or in_closed_ring(b, d, near_offsets, near)):
            return False
    return True


@wp.func
def _accept_vt(v: int, p: wp.vec3, f: int, positions: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
               use_filter: int, near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32),
               radius_sq: float):
    """Incidence, topological filter (on the CSR near lists) and exact distance of a VT candidate whose boxes are
    close."""
    i0 = faces[f, 0]
    i1 = faces[f, 1]
    i2 = faces[f, 2]
    if v == i0 or v == i1 or v == i2:
        return False
    if use_filter != 0:
        if (in_closed_ring(v, i0, near_offsets, near) or in_closed_ring(v, i1, near_offsets, near)
                or in_closed_ring(v, i2, near_offsets, near)):
            return False
    offset, bary = triangle_offset(positions[i0], positions[i1], positions[i2], p)
    return wp.length_sq(offset) < radius_sq


@wp.func
def _accept_ee(a: int, b: int, p: wp.vec3, q: wp.vec3, e2: int, positions: wp.array(dtype=wp.vec3),
               edges: wp.array2d(dtype=wp.int32), use_filter: int, near_offsets: wp.array(dtype=wp.int32),
               near: wp.array(dtype=wp.int32), radius: float, radius_sq: float, epsilon: float):
    """Incidence, topological filter (on the CSR near lists) and exact distance of an EE candidate whose boxes are
    close."""
    c = edges[e2, 0]
    d = edges[e2, 1]
    if a == c or a == d or b == c or b == d:
        return False
    if use_filter != 0:
        if (in_closed_ring(a, c, near_offsets, near) or in_closed_ring(a, d, near_offsets, near)
                or in_closed_ring(b, c, near_offsets, near) or in_closed_ring(b, d, near_offsets, near)):
            return False
    return _segments_within(p, q, positions[c], positions[d], epsilon, radius, radius_sq)


@wp.func
def _near_vt(v: int, f: int, positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
             faces: wp.array2d(dtype=wp.int32), radius: float):
    """Whether vertex ``v`` and face ``f`` may come nearer than ``radius`` on their ways (`Broadphase.detect`): no
    direction ``n`` is known along which every point of the vertex's way is ``radius`` or more from every point of
    the ways of the face's corners. ``n`` is the direction between the closest points of the two halfway; without
    ways, that is their distance against the radius."""
    i0 = faces[f, 0]
    i1 = faces[f, 1]
    i2 = faces[f, 2]
    h = 0.5 * way[v]
    h0 = 0.5 * way[i0]
    h1 = 0.5 * way[i1]
    h2 = 0.5 * way[i2]
    p = positions[v]
    a = (positions[i0] - p) + (h0 - h)
    b = (positions[i1] - p) + (h1 - h)
    c = (positions[i2] - p) + (h2 - h)
    offset, bary = triangle_offset(a, b, c, wp.vec3(0.0))
    distance = wp.length(offset)
    if distance < radius:
        return True
    n = offset / distance
    reach = wp.max(wp.max(wp.dot(n, a) + wp.abs(wp.dot(n, h0)), wp.dot(n, b) + wp.abs(wp.dot(n, h1))),
                   wp.dot(n, c) + wp.abs(wp.dot(n, h2)))
    return -reach - wp.abs(wp.dot(n, h)) < radius


@wp.func
def _near_ee(e1: int, e2: int, positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
             edges: wp.array2d(dtype=wp.int32), radius: float):
    """`_near_vt` for the edges ``e1`` and ``e2``."""
    i0 = edges[e1, 0]
    i1 = edges[e1, 1]
    j0 = edges[e2, 0]
    j1 = edges[e2, 1]
    g0 = 0.5 * way[i0]
    g1 = 0.5 * way[i1]
    h0 = 0.5 * way[j0]
    h1 = 0.5 * way[j1]
    p = positions[i0]
    a = g0
    b = (positions[i1] - p) + g1
    c = (positions[j0] - p) + h0
    d = (positions[j1] - p) + h1
    st = wp.closest_point_edge_edge(a, b, c, d, 1.0e-18)
    offset = (a + st[0] * (b - a)) - (c + st[1] * (d - c))
    distance = wp.length(offset)
    if distance < radius:
        return True
    n = offset / distance
    low = wp.min(wp.dot(n, a) - wp.abs(wp.dot(n, g0)), wp.dot(n, b) - wp.abs(wp.dot(n, g1)))
    high = wp.max(wp.dot(n, c) + wp.abs(wp.dot(n, h0)), wp.dot(n, d) + wp.abs(wp.dot(n, h1)))
    return low - high < radius


def _query_kernels(lanes: int, along: bool = False, _reserve_together=_reserve_together, _store_vt=_store_vt,
                   _store_ee=_store_ee):
    """The VT and EE query kernels with ``lanes`` threads per query; ``along``: those of a search along the ways of
    the vertices (`Broadphase.detect`). The last three: how a thread stores what it holds at its end, together with its
    block or, with `_reserve_alone` and its stores, by itself. The kernels call them by these names, so that their
    source, and with it the module that holds the others, is the same with either. Those of `_reserve_alone` get a
    module each, compiled at their first launch: only a program that uses them pays for them.

    ``lanes`` is a compile-time constant: with the step passed at launch (as the step of the range, in a ``while``
    loop, or as a loop over each thread's share) a search took longer (Warp 1.17, RTX 5090).
    """
    LANES = wp.constant(lanes)
    alone = _reserve_together is _reserve_alone
    suffix = "_along" if along else "_alone" if alone else ""

    def kernel(function):
        # A graph captured on Warp's CPU device finds its kernels by name (Warp 1.17): of two with the same name, the
        # last recorded runs for both, and a time step records both searches.
        function.__name__ = function.__qualname__ = f"{function.__name__}{suffix}_{lanes}"
        if alone:
            return wp.kernel(function, module="unique", enable_backward=False, cuda_max_registers=_QUERY_REGISTERS)
        return wp.kernel(function, cuda_max_registers=_QUERY_REGISTERS)

    if along:
        @wp.func
        def ends(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3), v: int):
            p = positions[v]
            return wp.min(p, p + way[v]), wp.max(p, p + way[v])

        @wp.func
        def accept_vt(v: int, p: wp.vec3, f: int, positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
                      faces: wp.array2d(dtype=wp.int32), use_filter: int, near_offsets: wp.array(dtype=wp.int32),
                      near: wp.array(dtype=wp.int32), radius_sq: float, radius: float):
            return (_open_vt(v, f, faces, use_filter, near_offsets, near)
                    and _near_vt(v, f, positions, way, faces, radius))

        @wp.func
        def accept_ee(e: int, a: int, b: int, p: wp.vec3, q: wp.vec3, e2: int, positions: wp.array(dtype=wp.vec3),
                      way: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32), use_filter: int,
                      near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32), radius: float,
                      radius_sq: float, epsilon: float):
            return (_open_ee(a, b, e2, edges, use_filter, near_offsets, near)
                    and _near_ee(e, e2, positions, way, edges, radius))
    else:
        @wp.func
        def ends(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3), v: int):
            return positions[v], positions[v]

        @wp.func
        def accept_vt(v: int, p: wp.vec3, f: int, positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3),
                      faces: wp.array2d(dtype=wp.int32), use_filter: int, near_offsets: wp.array(dtype=wp.int32),
                      near: wp.array(dtype=wp.int32), radius_sq: float, radius: float):
            return _accept_vt(v, p, f, positions, faces, use_filter, near_offsets, near, radius_sq)

        @wp.func
        def accept_ee(e: int, a: int, b: int, p: wp.vec3, q: wp.vec3, e2: int, positions: wp.array(dtype=wp.vec3),
                      way: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32), use_filter: int,
                      near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32), radius: float,
                      radius_sq: float, epsilon: float):
            return _accept_ee(a, b, p, q, e2, positions, edges, use_filter, near_offsets, near, radius, radius_sq,
                              epsilon)

    @kernel
    def _query_vt(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
                  face_lo: wp.array(dtype=wp.vec3), face_hi: wp.array(dtype=wp.vec3),
                  bucket_start: wp.array(dtype=wp.int32), entries: wp.array(dtype=wp.int32), entry_capacity: int,
                  inv_cell: float, mask: wp.uint32, radius: float, pad: float,
                  over_list: wp.array(dtype=wp.int32), over_count: wp.array(dtype=wp.int32), over_capacity: int,
                  face_level: wp.array(dtype=wp.int32), coarse_start: wp.array(dtype=wp.int32),
                  coarse_entries: wp.array(dtype=wp.int32), coarse_capacity: int, coarse_mask: wp.uint32,
                  coarse_inv: wp.array(dtype=float), levels: int, level_counts: wp.array(dtype=wp.int32),
                  level_top: wp.array(dtype=wp.int32), level_start: wp.array(dtype=wp.int32),
                  level_list: wp.array(dtype=wp.int32),
                  use_filter: int, near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32),
                  vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                  pair_counts: wp.array(dtype=wp.int32), vt_capacity: int):
        """``LANES`` threads per vertex: thread ``t`` takes the candidates ``t % LANES``, ``t % LANES + LANES``, ...
        of every cell (of the grid and of the coarse levels) of vertex ``t // LANES``. The tests are those of one
        thread per vertex, so the pair set is the same; the filter reads the CSR lists (a copy in registers would cost
        the registers)."""
        t = wp.tid()
        v = t // LANES
        lane = t - v * LANES
        buffer = _vec_buffer()
        n = int(0)
        p = wp.vec3()
        lo = wp.vec3(wp.nan)
        hi = wp.vec3(wp.nan)
        # Once the count is saturated the result is incomplete anyway: later threads skip their work.
        if v < positions.shape[0] and pair_counts[0] < _COUNT_LIMIT:
            p = positions[v]
            lo, hi = ends(positions, way, v)
        if _valid_point(lo) and _valid_point(hi):
            radius_sq = radius * radius
            reach = pad + _ROUNDING * _max_abs(lo, hi)
            reach_sq = reach * reach
            qlo = lo - wp.vec3(reach)
            qhi = hi + wp.vec3(reach)
            c0 = _cell(qlo, inv_cell)
            c1 = _cell(qhi, inv_cell)
            for iz in range(c0[2], c1[2] + 1):
                for iy in range(c0[1], c1[1] + 1):
                    for ix in range(c0[0], c1[0] + 1):
                        b = _bucket(ix, iy, iz, mask)
                        begin = wp.min(bucket_start[b], entry_capacity)
                        end = wp.min(bucket_start[b + 1], entry_capacity)
                        for k in range(begin + lane, end, LANES):
                            f = entries[k]
                            flo = face_lo[f]
                            fhi = face_hi[f]
                            # Examined only in the cell that holds the lowest corner of the intersection of the boxes.
                            corner = wp.max(qlo, flo)
                            upper = wp.min(qhi, fhi)
                            if corner[0] > upper[0] or corner[1] > upper[1] or corner[2] > upper[2]:
                                continue
                            rc = _cell(corner, inv_cell)
                            if rc[0] != ix or rc[1] != iy or rc[2] != iz:
                                continue
                            if _box_gap_sq(lo, hi, flo, fhi) >= reach_sq:
                                continue
                            if accept_vt(v, p, f, positions, way, faces, use_filter, near_offsets, near, radius_sq,
                                         radius):
                                buffer[n] = f
                                n += 1
                                if n == _PAIR_BUFFER:
                                    _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_capacity)
                                    n = 0
            # Oversized faces: read from the list while it is short (no level then); else the cells of their own coarse
            # level, by the same rule, and a level that holds no more faces than the lanes can take in one pass over the
            # cells the query covers from its own list.
            if level_top[0] == 0:
                for k in range(lane, wp.min(over_count[0], over_capacity), LANES):
                    f = over_list[k]
                    if _box_gap_sq(lo, hi, face_lo[f], face_hi[f]) >= reach_sq:
                        continue
                    if accept_vt(v, p, f, positions, way, faces, use_filter, near_offsets, near, radius_sq, radius):
                        buffer[n] = f
                        n += 1
                        if n == _PAIR_BUFFER:
                            _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_capacity)
                            n = 0
            for level in range(1, level_top[0] + 1):
                count = level_counts[level]
                if count == 0:
                    continue
                inv = coarse_inv[level]
                d0 = _cell(qlo, inv)
                d1 = _cell(qhi, inv)
                # The cells counted in floating point, as in the edges' query (an int32 product can wrap).
                cells = float(d1[0] - d0[0] + 1) * float(d1[1] - d0[1] + 1) * float(d1[2] - d0[2] + 1)
                if float(count) <= float(LANES) * cells:
                    first = level_start[level]
                    for k in range(first + lane, first + count, LANES):
                        f = level_list[k]
                        if _box_gap_sq(lo, hi, face_lo[f], face_hi[f]) >= reach_sq:
                            continue
                        if accept_vt(v, p, f, positions, way, faces, use_filter, near_offsets, near, radius_sq, radius):
                            buffer[n] = f
                            n += 1
                            if n == _PAIR_BUFFER:
                                _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_capacity)
                                n = 0
                    continue
                for iz in range(d0[2], d1[2] + 1):
                    for iy in range(d0[1], d1[1] + 1):
                        for ix in range(d0[0], d1[0] + 1):
                            b = _coarse_bucket(ix, iy, iz, level, coarse_mask)
                            begin = wp.min(coarse_start[b], coarse_capacity)
                            end = wp.min(coarse_start[b + 1], coarse_capacity)
                            for k in range(begin + lane, end, LANES):
                                f = coarse_entries[k]
                                if face_level[f] != level:
                                    continue
                                flo = face_lo[f]
                                fhi = face_hi[f]
                                corner = wp.max(qlo, flo)
                                upper = wp.min(qhi, fhi)
                                if corner[0] > upper[0] or corner[1] > upper[1] or corner[2] > upper[2]:
                                    continue
                                rc = _cell(corner, inv)
                                if rc[0] != ix or rc[1] != iy or rc[2] != iz:
                                    continue
                                if _box_gap_sq(lo, hi, flo, fhi) >= reach_sq:
                                    continue
                                if accept_vt(v, p, f, positions, way, faces, use_filter, near_offsets, near, radius_sq,
                                             radius):
                                    buffer[n] = f
                                    n += 1
                                    if n == _PAIR_BUFFER:
                                        _flush_vt(v, buffer, n, vt_vertex, vt_face, pair_counts, vt_capacity)
                                        n = 0
        room = _reserve_together(pair_counts, 0, n, _COUNT_LIMIT)
        _store_vt(v, buffer, n, room, vt_vertex, vt_face, vt_capacity)

    @kernel
    def _query_ee(positions: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32),
                  edge_lo: wp.array(dtype=wp.vec3), edge_hi: wp.array(dtype=wp.vec3),
                  edge_status: wp.array(dtype=wp.int32), bucket_start: wp.array(dtype=wp.int32),
                  entries: wp.array(dtype=wp.int32), entry_capacity: int, table_offset: int, inv_cell: float,
                  mask: wp.uint32, radius: float, pad: float, epsilon: float,
                  over_list: wp.array(dtype=wp.int32), over_count: wp.array(dtype=wp.int32), over_capacity: int,
                  edge_level: wp.array(dtype=wp.int32), coarse_start: wp.array(dtype=wp.int32),
                  coarse_entries: wp.array(dtype=wp.int32), coarse_capacity: int, coarse_mask: wp.uint32,
                  coarse_offset: int, coarse_inv: wp.array(dtype=float), levels: int,
                  level_counts: wp.array(dtype=wp.int32), level_top: wp.array(dtype=wp.int32),
                  level_start: wp.array(dtype=wp.int32), level_list: wp.array(dtype=wp.int32),
                  use_filter: int, near_offsets: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32),
                  ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32),
                  pair_counts: wp.array(dtype=wp.int32), ee_capacity: int):
        """``LANES`` threads per edge, as `_query_vt`."""
        t = wp.tid()
        e = t // LANES
        lane = t - e * LANES
        buffer = _vec_buffer()
        n = int(0)
        state = int(0)
        if e < edges.shape[0] and pair_counts[1] < _COUNT_LIMIT:
            state = edge_status[e]
        if state != 0:
            a = edges[e, 0]
            b = edges[e, 1]
            p = positions[a]
            q = positions[b]
            lo = edge_lo[e]
            hi = edge_hi[e]
            radius_sq = radius * radius
            reach = pad + _ROUNDING * _max_abs(lo, hi)
            reach_sq = reach * reach
            qlo = lo - wp.vec3(reach)
            qhi = hi + wp.vec3(reach)
            if state == 1:
                # Grid edges: the other grid edges with a larger id, through the cells.
                c0 = _cell(qlo, inv_cell)
                c1 = _cell(qhi, inv_cell)
                for iz in range(c0[2], c1[2] + 1):
                    for iy in range(c0[1], c1[1] + 1):
                        for ix in range(c0[0], c1[0] + 1):
                            bucket = table_offset + _bucket(ix, iy, iz, mask)
                            begin = wp.min(bucket_start[bucket], entry_capacity)
                            end = wp.min(bucket_start[bucket + 1], entry_capacity)
                            for k in range(begin + lane, end, LANES):
                                e2 = entries[k]
                                if e2 <= e:
                                    continue
                                lo2 = edge_lo[e2]
                                hi2 = edge_hi[e2]
                                corner = wp.max(qlo, lo2)
                                upper = wp.min(qhi, hi2)
                                if corner[0] > upper[0] or corner[1] > upper[1] or corner[2] > upper[2]:
                                    continue
                                rc = _cell(corner, inv_cell)
                                if rc[0] != ix or rc[1] != iy or rc[2] != iz:
                                    continue
                                if _box_gap_sq(lo, hi, lo2, hi2) >= reach_sq:
                                    continue
                                if accept_ee(e, a, b, p, q, e2, positions, way, edges, use_filter, near_offsets,
                                              near, radius, radius_sq, epsilon):
                                    buffer[n] = e2
                                    n += 1
                                    if n == _PAIR_BUFFER:
                                        _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_capacity)
                                        n = 0
            # Oversized edges, from the list while it is short, else through the cells of their own coarse level: every
            # one for a grid edge; for an oversized edge, those with a larger id (on the levels: of its own level, and
            # every one of the levels above, a pair of two levels being the lower one's to find).
            if level_top[1] == 0:
                for k in range(lane, wp.min(over_count[1], over_capacity), LANES):
                    e2 = over_list[over_capacity + k]
                    if state == 2 and e2 <= e:
                        continue
                    if _box_gap_sq(lo, hi, edge_lo[e2], edge_hi[e2]) >= reach_sq:
                        continue
                    if accept_ee(e, a, b, p, q, e2, positions, way, edges, use_filter, near_offsets, near,
                                  radius, radius_sq, epsilon):
                        buffer[n] = e2
                        n += 1
                        if n == _PAIR_BUFFER:
                            _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_capacity)
                            n = 0
            own = int(0)
            if state == 2:
                own = edge_level[e]
            for level in range(wp.max(own, 1), level_top[1] + 1):
                count = level_counts[levels + 1 + level]
                if count == 0:
                    continue
                inv = coarse_inv[level]
                d0 = _cell(qlo, inv)
                d1 = _cell(qhi, inv)
                # The cells counted in floating point: an oversized edge that the full list left out (a search
                # flagged incomplete) starts from a level its box spans billions of cells of, which wraps an int32.
                cells = float(d1[0] - d0[0] + 1) * float(d1[1] - d0[1] + 1) * float(d1[2] - d0[2] + 1)
                if float(count) <= float(LANES) * cells:
                    first = level_start[levels + 1 + level]
                    for k in range(first + lane, first + count, LANES):
                        e2 = level_list[k]
                        if level == own and e2 <= e:
                            continue
                        if _box_gap_sq(lo, hi, edge_lo[e2], edge_hi[e2]) >= reach_sq:
                            continue
                        if accept_ee(e, a, b, p, q, e2, positions, way, edges, use_filter, near_offsets, near,
                                      radius, radius_sq, epsilon):
                            buffer[n] = e2
                            n += 1
                            if n == _PAIR_BUFFER:
                                _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_capacity)
                                n = 0
                    continue
                for iz in range(d0[2], d1[2] + 1):
                    for iy in range(d0[1], d1[1] + 1):
                        for ix in range(d0[0], d1[0] + 1):
                            bucket = coarse_offset + _coarse_bucket(ix, iy, iz, level, coarse_mask)
                            begin = wp.min(coarse_start[bucket], coarse_capacity)
                            end = wp.min(coarse_start[bucket + 1], coarse_capacity)
                            for k in range(begin + lane, end, LANES):
                                e2 = coarse_entries[k]
                                if edge_level[e2] != level or (level == own and e2 <= e):
                                    continue
                                lo2 = edge_lo[e2]
                                hi2 = edge_hi[e2]
                                corner = wp.max(qlo, lo2)
                                upper = wp.min(qhi, hi2)
                                if corner[0] > upper[0] or corner[1] > upper[1] or corner[2] > upper[2]:
                                    continue
                                rc = _cell(corner, inv)
                                if rc[0] != ix or rc[1] != iy or rc[2] != iz:
                                    continue
                                if _box_gap_sq(lo, hi, lo2, hi2) >= reach_sq:
                                    continue
                                if accept_ee(e, a, b, p, q, e2, positions, way, edges, use_filter, near_offsets, near,
                                              radius, radius_sq, epsilon):
                                    buffer[n] = e2
                                    n += 1
                                    if n == _PAIR_BUFFER:
                                        _flush_ee(e, buffer, n, ee_first, ee_second, pair_counts, ee_capacity)
                                        n = 0
        room = _reserve_together(pair_counts, 1, n, _COUNT_LIMIT)
        _store_ee(e, buffer, n, room, ee_first, ee_second, ee_capacity)

    return _query_vt, _query_ee


QUERY_LANE_CHOICES = (1, QUERY_LANES)
"""Threads per query that kernels are compiled for."""

_QUERY_KERNELS = {lanes: _query_kernels(lanes) for lanes in QUERY_LANE_CHOICES}
_QUERY_KERNELS_ALONG = {lanes: _query_kernels(lanes, along=True) for lanes in QUERY_LANE_CHOICES}
_QUERY_KERNELS_SPARSE = _query_kernels(SPARSE_LANES, _reserve_together=_reserve_alone, _store_vt=_store_vt_alone,
                                       _store_ee=_store_ee_alone)


@wp.kernel
def _finish(pair_counts: wp.array(dtype=wp.int32), vt_capacity: int, ee_capacity: int,
            overflow: wp.array(dtype=wp.int32), incomplete: wp.array(dtype=wp.int32)):
    flag = int(0)
    if pair_counts[0] > vt_capacity or pair_counts[1] > ee_capacity:
        flag = 1
    for k in range(4):
        if overflow[k] > 0:
            flag = 1
    incomplete[0] = flag


# ---------------------------------------------------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------------------------------------------------


def near_lists(adjacency_offsets: np.ndarray, adjacency: np.ndarray, hops: int):
    """For each vertex, the sorted vertices at 1 to ``hops`` edge hops (the vertex itself excluded), in CSR form.

    ``hops = 1`` returns the 1-ring itself.
    """
    offsets = np.asarray(adjacency_offsets, dtype=np.int64)
    adjacency = np.asarray(adjacency, dtype=np.int64)
    count = len(offsets) - 1
    degree = np.diff(offsets)
    source = np.repeat(np.arange(count, dtype=np.int64), degree)
    keys = np.unique(source * count + adjacency)
    for _ in range(hops - 1):
        first, middle = keys // count, keys % count
        reach = degree[middle]
        total = int(reach.sum())
        starts = np.repeat(offsets[middle], reach)
        local = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(reach) - reach, reach)
        last = adjacency[starts + local]
        extended = np.repeat(first, reach) * count + last
        keys = np.unique(np.concatenate((keys, extended[np.repeat(first, reach) != last])))
    first, second = keys // count, keys % count
    near_offsets = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(first, minlength=count), out=near_offsets[1:])
    return near_offsets.astype(np.int32), second.astype(np.int32)


def _next_pow2(value: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(1, value)))))


PAIR_THREADS_PER_SM = 2048
"""Threads per multiprocessor of the launches over a pair list on a CUDA device (`pair_threads`): more than a
multiprocessor of an RTX 5090 holds at once (1536), the rest wait their turn."""


def pair_threads(capacity: int, device) -> int:
    """Threads of a launch over a pair list of ``capacity`` entries whose count is on the device: each thread takes
    every ``threads``-th pair below the count, so that a list larger than its pairs costs no more than its pairs.
    ``PAIR_THREADS_PER_SM`` threads a multiprocessor, never more than the capacity; one on the CPU, whose launches
    run their threads one after the other."""
    device = wp.get_device(device)
    if not device.is_cuda:
        return min(1, int(capacity))
    return max(1, min(int(capacity), PAIR_THREADS_PER_SM * device.sm_count))


def _whole_blocks(threads: int) -> int:
    """The threads of the blocks that hold ``threads`` of them."""
    return -(-threads // BLOCK_DIM) * BLOCK_DIM


class Broadphase:
    """Exact VT and EE pair detection within ``query_radius``; capturable in a CUDA graph.

    Args:
        model: a :class:`~nedo_warp.model.ClothModel`.
        query_radius: pairs closer than this are listed [m].
        rings: topological filter. A pair is dropped when a vertex of one primitive lies within ``rings - 1`` edge
            hops of a vertex of the other (``rings = 1``: only incident pairs are dropped; ``rings = 2``: the 1-ring
            as well, the release's default). Any ``rings >= 1`` works.
        edge_epsilon: squared length [m^2] at or below which an edge counts as its first vertex in the EE distance.
            Default 0: every edge by its segment, so that the pair set holds every pair within the radius (DAT's
            ball relies on that); the release uses 1e-5.
        vt_capacity, ee_capacity: lengths of the pair lists, below ``COUNT_LIMIT``. Default: ``pair_layers`` times the
            pairs of one extra layer of cloth lying on the whole mesh (:meth:`pair_estimate`, from the rest mesh and
            the radius).
        pair_layers: number of extra cloth layers the default capacities are sized for. The 401 x 401 sheet folded in
            two (halves 5 mm apart, radius 18 mm) needs 1.09.
        cell_size: edge of the grid cells [m], finite and at least about 1.9e-5 (cell coordinates must fit in int32).
            Default: ``CELL_SCALE * max(2 * (query_radius + 1e-6), longest rest edge)``.
        table_size: number of hash buckets per primitive kind, a power of two (at least 1). Default: the next power of
            two of the larger of the face and edge counts.
        entry_capacity: total number of (cell, primitive) entries of faces and edges together. Default
            ``4 * (faces + edges)``; a cloth near its rest shape uses about 2 per primitive.
        max_span: a primitive whose box spans more cells than this along an axis goes to the oversized list. One
            thread bins a box, checking each of its cells against the earlier ones for a shared bucket: its cost
            grows as the square of the box's cells (27 at most at 3; at 10, a few edges of a 301 x 301 cloth
            stretched 10 to 19 times made its search 11 times as long as at 3).
        oversized_capacity: length of the oversized list of each kind; the coarse levels hold the listed ones.
        sparse: for searches that mostly find few pairs. The pairs are the same; on a CUDA device a query is shared by
            ``SPARSE_LANES`` threads and each stores its pairs by itself, so that those of one query do not lie
            together in the lists. Such an object does not search along ways.

    Device outputs (allocated once, overwritten by :meth:`detect`):
        vt_vertex, vt_face: int32 [vt_capacity]; pair ``k`` is vertex ``vt_vertex[k]`` against face ``vt_face[k]``.
        ee_first, ee_second: int32 [ee_capacity]; edge ids with ``ee_first[k] < ee_second[k]``, each couple once.
        pair_counts: int32 [2], the numbers of VT and EE pairs found. They can exceed the capacities: readers use
            ``min(count, capacity)``. A count saturates at about ``COUNT_LIMIT`` (2^30), which is always above the
            capacity, so ``incomplete`` is raised; query threads that start after that do nothing. (A 401 x 401 sheet
            collapsed to one point then takes about 0.9 s.)
        overflow: int32 [4], what was dropped: face grid entries and edge grid entries beyond ``entry_capacity``
            (one array holds both kinds, faces first), oversized faces and oversized edges beyond
            ``oversized_capacity``. When any is nonzero some pairs may be missing.
        oversized_counts: int32 [2], the numbers of oversized faces and edges (can exceed the capacity).
        entry_total: int32 [1] view of the total number of grid entries (can exceed ``entry_capacity``).
        incomplete: int32 [1], 1 when a pair list overflowed or anything was dropped, else 0.

    The pair order within the lists is not deterministic.
    """

    def __init__(self, model, query_radius: float, *, rings: int = 2, edge_epsilon: float = 0.0,
                 vt_capacity: int | None = None, ee_capacity: int | None = None, pair_layers: float = 1.25,
                 cell_size: float | None = None, table_size: int | None = None, entry_capacity: int | None = None,
                 max_span: int = 3, oversized_capacity: int = 4096, sparse: bool = False):
        if rings < 1:
            raise ValueError("rings must be at least 1")
        if not (math.isfinite(query_radius) and query_radius > 0.0):
            raise ValueError("query_radius must be positive and finite")
        self.model = model
        self.device = model.device
        self.query_radius = float(query_radius)
        self.rings = int(rings)
        self.edge_epsilon = float(edge_epsilon)
        self.pad = self.query_radius + 1.0e-6

        rest = model.rest.astype(np.float64)
        edge_length = np.linalg.norm(rest[model.edges[:, 1]] - rest[model.edges[:, 0]], axis=1)
        self.cell_size = (float(cell_size) if cell_size is not None
                          else CELL_SCALE * max(2.0 * self.pad, float(edge_length.max())))
        if not (math.isfinite(self.cell_size) and self.cell_size >= _MIN_CELL):
            # A negative cell reverses the cell ranges (nothing would be inserted); a tiny one overflows int32.
            raise ValueError(f"cell_size must be finite and at least {_MIN_CELL:.3g} m")
        self.max_span = int(max_span)

        face_count, edge_count = model.face_count, model.edge_count
        self.table_size = int(table_size) if table_size is not None else _next_pow2(max(face_count, edge_count, 1024))
        if self.table_size < 1 or self.table_size & (self.table_size - 1):
            raise ValueError("table_size must be a power of two")
        if 2 * self.table_size + 1 > _SCAN_TILE * _SCAN_TILE:
            raise ValueError(f"table_size above {(_SCAN_TILE * _SCAN_TILE - 1) // 2}")
        self.entry_capacity = int(entry_capacity) if entry_capacity is not None else 4 * (face_count + edge_count)
        self.oversized_capacity = int(oversized_capacity)

        vt_estimate, ee_estimate = self.pair_estimate(model, self.query_radius)
        self.vt_capacity = int(vt_capacity) if vt_capacity is not None else max(
            1024, int(math.ceil(pair_layers * vt_estimate)))
        self.ee_capacity = int(ee_capacity) if ee_capacity is not None else max(
            1024, int(math.ceil(pair_layers * ee_estimate)))
        for name in ("vt_capacity", "ee_capacity", "entry_capacity", "oversized_capacity"):
            if not 0 <= getattr(self, name) < COUNT_LIMIT:
                raise ValueError(f"{name} must be in [0, {COUNT_LIMIT})")
        # Threads per query: 1 on the CPU, sparse or not (where a thread per lane only adds work).
        self.sparse = bool(sparse)
        cuda = wp.get_device(self.device).is_cuda
        self.query_lanes = (SPARSE_LANES if self.sparse else QUERY_LANES) if cuda else 1
        if _whole_blocks(self.query_lanes * max(model.vertex_count, model.edge_count)) >= 1 << 31:
            raise ValueError("too many query threads for int32 thread indices")
        # The VT and EE kernels `detect` launches.
        self.query_kernels = _QUERY_KERNELS_SPARSE if self.sparse and cuda else _QUERY_KERNELS[self.query_lanes]

        d = self.device
        if self.rings <= 2:
            # rings = 1 never reads them (the filter is off); rings = 2 filters the closed 1-ring.
            self.near_offsets_wp = model.adjacency_offsets_wp
            self.near_wp = model.adjacency_wp
        else:
            offsets, near = near_lists(model.adjacency_offsets, model.adjacency, self.rings - 1)
            self.near_offsets_wp = wp.array(offsets, dtype=wp.int32, device=d)
            self.near_wp = wp.array(near, dtype=wp.int32, device=d)

        self.vt_vertex = wp.zeros(self.vt_capacity, dtype=wp.int32, device=d)
        self.vt_face = wp.zeros(self.vt_capacity, dtype=wp.int32, device=d)
        self.ee_first = wp.zeros(self.ee_capacity, dtype=wp.int32, device=d)
        self.ee_second = wp.zeros(self.ee_capacity, dtype=wp.int32, device=d)
        self.pair_counts = wp.zeros(2, dtype=wp.int32, device=d)
        self.overflow = wp.zeros(4, dtype=wp.int32, device=d)
        self.oversized_counts = wp.zeros(2, dtype=wp.int32, device=d)
        self.incomplete = wp.zeros(1, dtype=wp.int32, device=d)

        self.face_lo = wp.zeros(face_count, dtype=wp.vec3, device=d)
        self.face_hi = wp.zeros(face_count, dtype=wp.vec3, device=d)
        self.face_status = wp.zeros(face_count, dtype=wp.int32, device=d)
        self.edge_lo = wp.zeros(edge_count, dtype=wp.vec3, device=d)
        self.edge_hi = wp.zeros(edge_count, dtype=wp.vec3, device=d)
        self.edge_status = wp.zeros(edge_count, dtype=wp.int32, device=d)
        self.oversized = wp.zeros(2 * self.oversized_capacity, dtype=wp.int32, device=d)

        # The coarse levels of the oversized primitives: level l has cells 2^l times the grid's, enough of them
        # that a box within the coordinate limit spans at most two cells of the last one. A primitive goes to the
        # first level on which it spans at most `coarse_span` cells along every axis: there is one, since a box
        # spans at most two cells of any level whose cells are at least as large as the box.
        self.coarse_span = max(self.max_span, 2)
        self.levels = max(1, int(math.ceil(math.log2(4.0 * COORDINATE_LIMIT / self.cell_size))))
        self.coarse_inv = wp.array([1.0 / (self.cell_size * 2.0 ** level) for level in range(self.levels + 1)],
                                   dtype=float, device=d)
        listed = min(self.oversized_capacity, max(face_count, edge_count))
        self.coarse_table_size = min(_next_pow2(max(1024, _COARSE_BUCKETS * listed)), _SCAN_TILE * _SCAN_TILE // 4)
        self.coarse_capacity = ((min(self.oversized_capacity, face_count) + min(self.oversized_capacity, edge_count))
                                * self.coarse_span ** 3)
        coarse_length = 2 * self.coarse_table_size + 1
        self._coarse_blocks = (coarse_length + _SCAN_TILE - 1) // _SCAN_TILE
        self.coarse_count = wp.zeros(coarse_length, dtype=wp.int32, device=d)
        self.coarse_start = wp.zeros(coarse_length, dtype=wp.int32, device=d)
        self._coarse_sums = wp.zeros(self._coarse_blocks, dtype=wp.int32, device=d)
        self._coarse_offsets = wp.zeros(self._coarse_blocks, dtype=wp.int32, device=d)
        self.coarse_entries = wp.zeros(max(1, self.coarse_capacity), dtype=wp.int32, device=d)
        self.face_level = wp.zeros(face_count, dtype=wp.int32, device=d)
        self.edge_level = wp.zeros(edge_count, dtype=wp.int32, device=d)
        self.level_counts = wp.zeros(2 * (self.levels + 1), dtype=wp.int32, device=d)
        self.level_top = wp.zeros(2, dtype=wp.int32, device=d)
        self._listed = wp.zeros(1, dtype=wp.int32, device=d)
        self.level_start = wp.zeros(2 * (self.levels + 1), dtype=wp.int32, device=d)
        self._level_fill = wp.zeros(2 * (self.levels + 1), dtype=wp.int32, device=d)
        self.level_list = wp.zeros(max(1, 2 * self.oversized_capacity), dtype=wp.int32, device=d)

        table_length = 2 * self.table_size + 1
        self._scan_blocks = (table_length + _SCAN_TILE - 1) // _SCAN_TILE
        self.bucket_count = wp.zeros(table_length, dtype=wp.int32, device=d)
        self.bucket_start = wp.zeros(table_length, dtype=wp.int32, device=d)
        self._block_sums = wp.zeros(self._scan_blocks, dtype=wp.int32, device=d)
        self._block_offsets = wp.zeros(self._scan_blocks, dtype=wp.int32, device=d)
        self.entry_total = self.bucket_start[table_length - 1:]
        self.entries = wp.zeros(max(1, self.entry_capacity), dtype=wp.int32, device=d)

    @staticmethod
    def pair_estimate(model, query_radius: float):
        """Pairs expected when one extra layer of cloth lies on the whole mesh at zero distance.

        VT: every vertex meets the faces whose Minkowski sum with the disk of radius ``r`` covers it, i.e.
        ``N * (1 + P r / A + pi r^2 / A)`` with ``A`` and ``P`` the mean face area and perimeter. EE: two segments of
        lengths ``l1``, ``l2`` at angle ``theta`` meet within ``r`` over an area
        ``l1 l2 |sin theta| + 2 r (l1 + l2) + pi r^2``, with a mean ``|sin theta|`` of 2/pi.
        """
        rest = model.rest.astype(np.float64)
        corner = rest[model.faces]
        sides = np.linalg.norm(corner[:, (1, 2, 0)] - corner, axis=2)
        area = float(np.mean(model.area))
        perimeter = float(sides.sum(axis=1).mean())
        r = float(query_radius)
        vt = model.vertex_count * (1.0 + perimeter * r / area + math.pi * r * r / area)
        length = float(np.linalg.norm(rest[model.edges[:, 1]] - rest[model.edges[:, 0]], axis=1).mean())
        density = model.edge_count / float(np.sum(model.area))
        ee = 0.5 * model.edge_count * density * (
            length * length * 2.0 / math.pi + 4.0 * r * length + math.pi * r * r)
        return vt, ee

    def _bin_coarse_levels(self):
        d, cap = self.device, self.oversized_capacity
        mask = wp.uint32(self.coarse_table_size - 1)
        self.coarse_count.zero_()
        wp.launch(_bin_coarse, dim=2 * cap, block_dim=BLOCK_DIM, device=d,
                  inputs=[self.face_lo, self.face_hi, self.edge_lo, self.edge_hi, self.oversized, self.oversized_counts,
                          cap, self.coarse_inv, self.levels, self.coarse_span, mask, self.coarse_table_size,
                          self.face_level, self.edge_level, self.level_counts, self.level_top, self.coarse_count])
        wp.launch(_level_starts, dim=1, device=d, inputs=[self.level_counts, self.level_start, self._level_fill])
        wp.launch_tiled(_scan_blocks, dim=[self._coarse_blocks], block_dim=BLOCK_DIM, device=d,
                        inputs=[self.coarse_count, self.coarse_start, self._coarse_sums])
        wp.launch_tiled(_scan_sums, dim=[1], block_dim=BLOCK_DIM, device=d,
                        inputs=[self._coarse_sums, self._coarse_offsets])
        wp.launch(_scan_add, dim=self.coarse_start.shape[0], block_dim=BLOCK_DIM, device=d,
                  inputs=[self.coarse_start, self._coarse_offsets])
        wp.launch(_scatter_coarse, dim=2 * cap, block_dim=BLOCK_DIM, device=d,
                  inputs=[self.face_lo, self.face_hi, self.edge_lo, self.edge_hi, self.oversized, self.oversized_counts,
                          cap, self.coarse_inv, mask, self.coarse_table_size, self.face_level, self.edge_level,
                          self.coarse_start, self.coarse_count, self.coarse_entries, self.coarse_capacity,
                          self.levels, self.level_start, self._level_fill, self.level_list])

    def detect(self, positions: wp.array, way: wp.array | None = None):
        """Fill the pair lists for ``positions`` (wp.array of vec3, length N). Capturable in a CUDA graph.

        With ``way`` (vec3 [N], finite), vertex ``i`` may be anywhere on the segment from ``positions[i]`` to
        ``positions[i] + way[i]``, whatever the others do: the lists then hold every pair whose primitives can come
        nearer than the query radius. A pair is left out only when a direction is found along which its two
        primitives stay that far apart (`_near_vt`), so some pairs are listed that never come so near; without ways
        the pairs are the same as without the argument, but for the rounding of a distance at the radius."""
        if positions.shape[0] != self.model.vertex_count:
            raise ValueError(f"expected {self.model.vertex_count} positions, got {positions.shape[0]}")
        if way is not None and self.sparse:
            raise ValueError("a sparse Broadphase does not search along ways")
        d = self.device
        mask = wp.uint32(self.table_size - 1)
        inv_cell = 1.0 / self.cell_size
        use_filter = 1 if self.rings >= 2 else 0
        faces, edges = self.model.faces_wp, self.model.edges_wp
        cap = self.oversized_capacity

        self.bucket_count.zero_()
        self.pair_counts.zero_()
        self.overflow.zero_()
        self.oversized_counts.zero_()

        at = [positions] if way is None else [positions, way]
        bin_faces, bin_edges = (_bin_faces, _bin_edges) if way is None else (_bin_faces_along, _bin_edges_along)
        wp.launch(bin_faces, dim=self.model.face_count, block_dim=BLOCK_DIM, device=d,
                  inputs=at + [faces, inv_cell, mask, self.max_span, self.face_lo, self.face_hi,
                          self.face_status, self.oversized, self.oversized_counts, cap, self.overflow,
                          self.bucket_count])
        wp.launch(bin_edges, dim=self.model.edge_count, block_dim=BLOCK_DIM, device=d,
                  inputs=at + [edges, inv_cell, mask, self.max_span, self.table_size, self.edge_lo,
                          self.edge_hi, self.edge_status, self.oversized, self.oversized_counts, cap, self.overflow,
                          self.bucket_count])

        # The listed oversized primitives into the coarse levels, unless the lists are short enough to read whole.
        wp.launch(_coarse_reset, dim=self.level_counts.shape[0], block_dim=BLOCK_DIM, device=d,
                  inputs=[self.oversized_counts, cap, _SHORT_LIST, self.level_counts, self.level_top, self._listed])
        wp.capture_if(self._listed, on_true=self._bin_coarse_levels)

        wp.launch_tiled(_scan_blocks, dim=[self._scan_blocks], block_dim=BLOCK_DIM, device=d,
                        inputs=[self.bucket_count, self.bucket_start, self._block_sums])
        wp.launch_tiled(_scan_sums, dim=[1], block_dim=BLOCK_DIM, device=d,
                        inputs=[self._block_sums, self._block_offsets])
        wp.launch(_scan_add, dim=self.bucket_start.shape[0], block_dim=BLOCK_DIM, device=d,
                  inputs=[self.bucket_start, self._block_offsets])

        wp.launch(_scatter, dim=self.model.face_count, block_dim=BLOCK_DIM, device=d,
                  inputs=[self.face_lo, self.face_hi, self.face_status, inv_cell, mask, 0, 0, self.bucket_start,
                          self.bucket_count, self.entries, self.entry_capacity, self.overflow])
        wp.launch(_scatter, dim=self.model.edge_count, block_dim=BLOCK_DIM, device=d,
                  inputs=[self.edge_lo, self.edge_hi, self.edge_status, inv_cell, mask, self.table_size, 1,
                          self.bucket_start, self.bucket_count, self.entries, self.entry_capacity, self.overflow])

        lanes = self.query_lanes
        query_vt, query_ee = self.query_kernels if way is None else _QUERY_KERNELS_ALONG[lanes]
        coarse_mask = wp.uint32(self.coarse_table_size - 1)
        wp.launch(query_vt, dim=_whole_blocks(self.model.vertex_count * lanes), block_dim=BLOCK_DIM, device=d,
                  inputs=[positions, way, faces, self.face_lo, self.face_hi, self.bucket_start, self.entries,
                          self.entry_capacity, inv_cell, mask, self.query_radius, self.pad, self.oversized,
                          self.oversized_counts, cap, self.face_level,
                          self.coarse_start, self.coarse_entries, self.coarse_capacity, coarse_mask, self.coarse_inv,
                          self.levels, self.level_counts, self.level_top, self.level_start, self.level_list,
                          use_filter, self.near_offsets_wp,
                          self.near_wp, self.vt_vertex, self.vt_face, self.pair_counts, self.vt_capacity])
        wp.launch(query_ee, dim=_whole_blocks(self.model.edge_count * lanes), block_dim=BLOCK_DIM, device=d,
                  inputs=[positions, way, edges, self.edge_lo, self.edge_hi, self.edge_status, self.bucket_start,
                          self.entries, self.entry_capacity, self.table_size, inv_cell, mask, self.query_radius,
                          self.pad, self.edge_epsilon, self.oversized, self.oversized_counts, cap, self.edge_level,
                          self.coarse_start, self.coarse_entries,
                          self.coarse_capacity, coarse_mask, self.coarse_table_size, self.coarse_inv, self.levels,
                          self.level_counts, self.level_top, self.level_start, self.level_list, use_filter,
                          self.near_offsets_wp, self.near_wp, self.ee_first, self.ee_second, self.pair_counts,
                          self.ee_capacity])
        wp.launch(_finish, dim=1, block_dim=BLOCK_DIM, device=d,
                  inputs=[self.pair_counts, self.vt_capacity, self.ee_capacity, self.overflow, self.incomplete])

    def summary(self) -> dict:
        """Host copy of the counters of the last detection (synchronises; not for the hot path)."""
        counts = self.pair_counts.numpy()
        return {
            "vt": int(counts[0]), "ee": int(counts[1]),
            "vt_capacity": self.vt_capacity, "ee_capacity": self.ee_capacity,
            "entries": int(self.entry_total.numpy()[0]), "entry_capacity": self.entry_capacity,
            "oversized": tuple(int(x) for x in self.oversized_counts.numpy()),
            "overflow": tuple(int(x) for x in self.overflow.numpy()),
            "incomplete": bool(self.incomplete.numpy()[0]),
        }

    def pairs(self):
        """Host copies ``(vt [k, 2], ee [k, 2])`` of the stored pairs (synchronises; for tests and tools)."""
        vt_count, ee_count = (int(x) for x in self.pair_counts.numpy())
        vt_count, ee_count = min(vt_count, self.vt_capacity), min(ee_count, self.ee_capacity)
        vt = np.stack((self.vt_vertex.numpy()[:vt_count], self.vt_face.numpy()[:vt_count]), axis=1)
        ee = np.stack((self.ee_first.numpy()[:ee_count], self.ee_second.numpy()[:ee_count]), axis=1)
        return vt, ee
