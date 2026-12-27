# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
#
# Divide and Truncate (DAT): certified separating planes, division planes, per-vertex truncation
# fractions and the ball bound around the detection anchor.
#
# Ported from NeDO (https://github.com/zhojyu/nedo, Apache-2.0), files nedo/collision/separators.py
# and nedo/collision/dat.py, themselves adapted from Newton as stated above. Changes: no PyTorch;
# both files in one module; the float32 passes over a pair list (truncate_vt, truncate_ee, the slide's
# first pass) loop over the count clamped to the capacity, with broadphase.pair_threads threads, and
# the other kernels over a pair list take one thread per entry of their own lists; the swept boxes of
# the pre-cull computed per pair in the truncation kernels instead of being stored per vertex and per
# primitive (same values, except that the vertex box is no longer computed with FMA contraction
# disabled: it can differ by one float32 ulp); pairs with an out-of-range index are skipped; a
# non-finite displacement is replaced by zero when a projection starts, also for a step written
# directly into the displacement (begin_projection, new); the ball kernel also writes the applied
# displacement, computes its refresh threshold in float32 from the ball radius (the release passes it
# from float64: the two can differ by one float32 ulp) and drops the moved-body flag of the joint
# cloth-body variant; the separator of a pair is searched in coordinates relative to one of its
# vertices, and the closest-point axis of a VT pair comes from geometry.triangle_offset; a pair for
# which that search certifies less than twice the separation tolerance is searched again in float64
# (vt_separator_exact, ee_separator_exact, new) by a second kernel (truncate_vt_close, truncate_ee_close,
# new), which clips its vertices against the float64 plane (plane_truncation_t_exact, new); a pair with a
# non-finite position imposes nothing; the slide moves a vertex off the division planes that its step
# comes too close to, keeping the part of the step along them, before the fractions apply (slide_begin to
# slide_again, launch_slide, new; used when SolverConfig.dat_slide is set). The float32 results agree with
# the release's to rounding, not bit for bit: where the compiler contracts a product and a sum into one
# operation depends on the layout of the kernel.

"""Divide and Truncate for the NeDO solver.

The solver proposes ``origin + displacement`` from the accepted, intersection-free iterate ``origin``.
For every listed vertex-triangle (VT) and edge-edge (EE) pair, a separating plane is certified at
``origin`` and placed between the two primitives in proportion to their approach speeds. Each vertex of
the pair gets the largest fraction of its own displacement that keeps it on its side of the plane
(relaxed by ``gamma``); a vertex keeps the smallest fraction over its pairs. Then each vertex is kept in
the ball of radius ``gamma * query_radius / 2`` around its anchor (its position at the last detection),
and a device flag asks for a new detection when a vertex reached that ball. The solver keeps it within that radius
of the way it was about to go at the last detection instead, whose pairs are searched along the ways
(``apply_truncation_along``, ``broadphase.Broadphase.detect``).

A pair imposes nothing only when its two primitives touch at ``origin``, to the rounding of float64 (or
when one of its positions is not finite). The float32 search of the separator loses a gap of a few
micrometres when a primitive is a sliver a metre long (a cloth stretched 30 times over): such a pair
used to pass for touching, and its vertex then went through the face. The search is therefore repeated
in float64 when float32 certifies less than twice the separation tolerance, and the vertices of the pair
are clipped against that plane in float64, normal and position unrounded. That search certifies the whole distance of a pair to the
rounding of float64, also between edges that are parallel and from a triangle that is flat but for the
rounding of their positions (`_normal_to`): the plane float32 reported is not kept when float64
finds no gap, since so close it is float32's own rounding. Measured on primitives of a micrometre to
kilometres: every pair farther apart than 1e-15 of its size gets a plane that separates it; closer, some
get none, and some a plane that does not. (An axis shorter than 1e-150 is not used. The axis along a
face normal, or along the common normal of two edges, is a cross product, in square metres: with that
cut at 1e-30, nearly parallel primitives of up to about 2e-11 m got no plane however far apart for
their size.) A cloth driven by this projection does not get that close anyway:
pairs pushed together stop at about the separation tolerance.

Order of one projection (all launches have fixed sizes, so it can be captured in a CUDA graph): start
(fractions 1, a non-finite displacement zeroed), ``truncate_vt`` and ``truncate_vt_close``, ``truncate_ee``
and ``truncate_ee_close``, ``apply_truncation``. The pairs that need float64 have their own kernels: they
are few, and compiled into the kernel of all pairs their float64 state slows that kernel down by half.
The first kernel lists them (`close_list`) and the second works through the list, so that its threads
all have work when there is any: a thread that met one such pair among many it skipped held its
neighbours up, and cloth pressed flat cost ten times more.
The solver starts a projection in its own kernels (``solver._toward_guess``, ``solver._toward_update``);
``init_projection``, ``begin_projection`` and the class ``DAT`` are the stand-alone entry points, which
the tests use.
"""

import warp as wp

from .broadphase import pair_threads
from .geometry import coordinate_scale4, separation_eps, triangle_offset

wp.set_module_options({"enable_backward": False})

SMALL_LEN_EPS = wp.constant(1.0e-9)
"""Shortest separating axis, and edge length below which an edge is a point, in the separator search [m]."""

MARGIN_SCALE = wp.constant(1.0 / 0.94)
"""Slack of the swept-box pre-cull for the 5 % minimum share of the gap given to each side."""

CLOSE_SHARE = 8
"""Entries of a pair list per thread of the float64 pass: it is launched over the capacity divided by this (on a
CUDA device, no more threads than `pair_threads` gives the lists of the slide), and over no fewer than
``CLOSE_THREADS`` threads (or one per entry). With close pairs that few, a thread
seldom has two to decide one after the other."""

CLOSE_THREADS = 32768
"""Fewest threads of the float64 pass (read at every launch): a list of up to this many close pairs has a
thread per pair, however short the pair list (a small scene where every pair is close took five times
as long over a share of its capacity). Thread ``t`` of ``T`` decides the entries ``t, t + T, ...``."""

REFRESH_SCALE = wp.constant(1.0 - 1.0e-6)
"""A vertex at ``ball_radius * REFRESH_SCALE`` or more from its anchor asks for a new detection."""


# --------------------------------------------------------------------------------------------------------------
# Separators (nedo/collision/separators.py)
# --------------------------------------------------------------------------------------------------------------


@wp.func
def certify_separator(raw_n: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    """Test the axis ``raw_n`` as the normal of a plane with the positive primitive on its positive side.

    The rows of ``pos_verts`` (``pos_n`` of them) and ``neg_verts`` (``neg_n``) are the vertices of the
    two primitives. Returns ``(valid, n, neg_support, gap)``: the unit axis, the vertex of the negative
    primitive that reaches farthest along it, and the gap between the two projections. The separator is
    certified when ``gap > 0``. An axis shorter than ``SMALL_LEN_EPS`` is rejected.
    """
    length = wp.length(raw_n)
    if length <= SMALL_LEN_EPS:
        return False, wp.vec3(0.0), neg_verts[0], float(0.0)
    n = raw_n / length

    origin = neg_verts[0]
    pos_min = wp.dot(n, pos_verts[0] - origin)
    for i in range(1, pos_n):
        proj = wp.dot(n, pos_verts[i] - origin)
        if proj < pos_min:
            pos_min = proj

    neg_support = neg_verts[0]
    neg_max = float(0.0)
    for i in range(1, neg_n):
        v = neg_verts[i]
        proj = wp.dot(n, v - origin)
        if proj > neg_max:
            neg_max = proj
            neg_support = v

    gap = pos_min - neg_max
    return gap > 0.0, n, neg_support, gap


@wp.func
def certify_unoriented(axis: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    """``certify_separator`` with ``axis``, then with ``-axis`` if the first orientation fails."""
    valid, n, support, gap = certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n)
    if valid:
        return valid, n, support, gap
    return certify_separator(-axis, pos_verts, pos_n, neg_verts, neg_n)


@wp.func
def feature_cross(u: wp.vec3, v: wp.vec3):
    """Unit ``u x v``, or zero when ``u`` or ``v`` is shorter than ``SMALL_LEN_EPS`` or they are near parallel."""
    u2 = wp.length_sq(u)
    v2 = wp.length_sq(v)
    if u2 <= SMALL_LEN_EPS * SMALL_LEN_EPS or v2 <= SMALL_LEN_EPS * SMALL_LEN_EPS:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.length_sq(c)
    if c2 <= 1.0e-8 * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
def closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    """Closest point of the segment ``ab`` to ``p``, measured from the nearer endpoint to limit cancellation."""
    d = b - a
    d2 = wp.length_sq(d)
    if d2 <= SMALL_LEN_EPS * SMALL_LEN_EPS:
        return a
    if wp.length_sq(p - a) <= wp.length_sq(p - b):
        t = wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0)
        return a + t * d
    t = wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0)
    return b - t * d


@wp.func
def vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    """Separating plane between the vertex ``v`` (positive side) and the triangle ``abc`` (negative side).

    The closest-point direction is taken when it certifies a gap of at least ``2 eps``. Otherwise the
    largest certified gap among that direction, the face normal and the three in-plane edge normals.
    Returns ``(n, support, gap)``; ``gap <= 0`` when nothing certifies.
    """
    pv = wp.mat33(0.0)
    pv[0] = v
    tri = wp.mat33(0.0)
    tri[0] = a
    tri[1] = b
    tri[2] = c

    axis0, _bary = triangle_offset(a, b, c, v)
    valid, best_n, best_support, best_gap = certify_unoriented(axis0, pv, 1, tri, 3)
    if valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not valid:
        best_n, best_support, best_gap = wp.vec3(0.0), a, float(0.0)

    face_n = feature_cross(b - a, c - a)
    for i in range(4):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        valid, n, support, gap = certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float):
    """Separating plane between the edge ``a0 a1`` (positive side) and the edge ``b0 b1`` (negative side).

    The closest-point direction is taken when it certifies a gap of at least ``2 eps``. Otherwise the
    largest certified gap among that direction, the edge cross product, the four endpoint-to-segment
    directions and the closest-point direction made normal to either edge. Returns ``(n, support, gap)``;
    ``gap <= 0`` when nothing certifies.
    """
    ea = wp.mat33(0.0)
    ea[0] = a0
    ea[1] = a1
    eb = wp.mat33(0.0)
    eb[0] = b0
    eb[1] = b1

    da = a1 - a0
    db = b1 - b0
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, SMALL_LEN_EPS * SMALL_LEN_EPS)
    axis0 = a0 + st[0] * da - b0 - st[1] * db

    best_valid, best_n, best_support, best_gap = certify_unoriented(axis0, ea, 2, eb, 2)
    if best_valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not best_valid:
        best_gap = float(0.0)

    da2 = wp.length_sq(da)
    db2 = wp.length_sq(db)
    cross_axis = feature_cross(db, da)

    for i in range(1, 8):
        axis = cross_axis
        if i == 2:
            axis = a0 - closest_on_segment(a0, b0, b1)
        elif i == 3:
            axis = a1 - closest_on_segment(a1, b0, b1)
        elif i == 4:
            axis = closest_on_segment(b0, a0, a1) - b0
        elif i == 5:
            axis = closest_on_segment(b1, a0, a1) - b1
        elif i == 6:
            axis = wp.vec3(0.0)
            if da2 > SMALL_LEN_EPS * SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, da) / da2 * da
        elif i == 7:
            axis = wp.vec3(0.0)
            if db2 > SMALL_LEN_EPS * SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, db) / db2 * db

        valid, n, support, gap = certify_unoriented(axis, ea, 2, eb, 2)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap

    return best_n, best_support, best_gap


@wp.func
def _double(v: wp.vec3):
    return wp.vec3d(wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2]))


@wp.func
def _single(v: wp.vec3d):
    return wp.vec3(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))


@wp.func
def _single_gap(gap: wp.float64):
    """A positive float64 gap as a positive, finite float32."""
    if gap > wp.float64(0.0):
        return wp.max(wp.float32(wp.min(gap, wp.float64(3.0e38))), 1.0e-30)
    return 0.0


@wp.func
def _from_segment_d(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    """The vector to ``p`` from the closest point of the segment ``ab``, in float64.

    Inside the segment this is the part of ``p - a`` normal to the segment, taken as a double cross
    product, whose rounding is normal to the segment as well. Subtracting the closest point instead
    tilts the direction along the segment by the rounding of the segment's length over the distance:
    for a metre-long segment a few nanometres away, its far end then rises above the plane that should
    separate it.
    """
    d = b - a
    d2 = wp.dot(d, d)
    if d2 <= wp.float64(0.0):
        return p - a
    t = wp.dot(p - a, d) / d2
    if t <= wp.float64(0.0):
        return p - a
    if t >= wp.float64(1.0):
        return p - b
    return wp.cross(d, wp.cross(p - a, d)) / d2


@wp.func
def _normal_to(n: wp.vec3d, u: wp.vec3d):
    """The cross product ``n`` of ``u`` and another direction, made normal to both to the rounding of float64.

    Two directions that are parallel but for the rounding of their float32 positions (the edges of a
    triangle whose vertices are on a line, two edges side by side) differ by 1e-7: their cross product is
    that small, and its own rounding tilts it by 1e-9. Over a metre that is a nanometre, and a pair closer
    than that got no plane. Taking off its part along ``u`` leaves a direction along which ``u`` is level
    to 1e-16 of its length; so is the other direction then, since the tilt that is left is toward what it
    has across ``u``, which is 1e-7 of it.
    """
    uu = wp.dot(u, u)
    if uu <= wp.float64(0.0):
        return n
    return n - (wp.dot(n, u) / uu) * u


@wp.func
def vt_separator_exact(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """`vt_separator` in float64, for the pairs on which float32 certified less than ``2 eps``.

    The arguments are the stored positions; the result is in float64 and relative to ``v``, as that of
    ``vt_separator`` called with the vertex at the origin. The closest point of a triangle to a vertex
    lies on one of its edges or the direction to it is the face normal, so one of the four axes tried
    certifies the whole distance between the two, to the rounding of float64 (see the module docstring):
    ``gap > 0`` unless the vertex touches the triangle or is within that rounding of it.

    The point returned in place of the support vertex is the point of the support plane under the vertex:
    the same plane, held where the pair is close instead of at a vertex that can be metres away.
    """
    zero = wp.float64(0.0)
    o = _double(v)
    ra = _double(a) - o
    rb = _double(b) - o
    rc = _double(c) - o
    here = wp.vec3d(zero, zero, zero)
    best_n = wp.vec3d(zero, zero, zero)
    best_support = ra
    best_gap = wp.float64(0.0)
    for i in range(4):
        axis = _normal_to(wp.cross(rb - ra, rc - ra), rb - ra)
        if i == 1:
            axis = _from_segment_d(here, ra, rb)
        elif i == 2:
            axis = _from_segment_d(here, rb, rc)
        elif i == 3:
            axis = _from_segment_d(here, rc, ra)
        length = wp.length(axis)
        if length > wp.float64(1.0e-150):
            n = axis / length
            pa = wp.dot(n, ra)
            pb = wp.dot(n, rb)
            pc = wp.dot(n, rc)
            high = wp.max(pa, wp.max(pb, pc))
            low = wp.min(pa, wp.min(pb, pc))
            if -high > best_gap:  # the triangle is below the vertex along n
                best_gap = -high
                best_n = n
                best_support = ra
                if pb == high:
                    best_support = rb
                elif pc == high:
                    best_support = rc
            elif low > best_gap:  # ... or above it: the normal is -n
                best_gap = low
                best_n = -n
                best_support = ra
                if pb == low:
                    best_support = rb
                elif pc == low:
                    best_support = rc
    return best_n, wp.dot(best_n, best_support) * best_n, best_gap


@wp.func
def ee_separator_exact(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3):
    """`ee_separator` in float64, for the pairs on which float32 certified less than ``2 eps``.

    The arguments are the stored positions; the result is in float64 and relative to ``a0``. The closest
    points of two segments are both inside them, and the direction between them is then normal to both,
    or one of them is an endpoint: one of the five axes tried certifies the whole distance, to the
    rounding of float64, and ``gap > 0`` unless the edges touch, or come that close to it. The point
    returned in place of the support vertex is the point of the support plane under the point of edge
    ``a`` that the axis came from (see `vt_separator_exact`).
    """
    zero = wp.float64(0.0)
    o = _double(a0)
    p0 = wp.vec3d(zero, zero, zero)
    p1 = _double(a1) - o
    q0 = _double(b0) - o
    q1 = _double(b1) - o
    best_n = wp.vec3d(zero, zero, zero)
    best_support = q0
    best_near = p0
    best_gap = wp.float64(0.0)
    # Where the lines of the two edges are closest, on edge a (its start if they are parallel).
    db = q1 - q0
    aa = wp.dot(p1, p1)
    bb = wp.dot(db, db)
    ab = wp.dot(p1, db)
    along = wp.float64(0.0)
    if aa * bb - ab * ab > wp.float64(1.0e-12) * aa * bb:
        along = wp.clamp((ab * wp.dot(db, -q0) + bb * wp.dot(p1, q0)) / (aa * bb - ab * ab),
                         wp.float64(0.0), wp.float64(1.0))
    for i in range(5):
        axis = _normal_to(wp.cross(db, p1), p1)
        near = along * p1
        if i == 1:
            axis = _from_segment_d(p0, q0, q1)
            near = p0
        elif i == 2:
            axis = _from_segment_d(p1, q0, q1)
            near = p1
        elif i == 3:
            axis = -_from_segment_d(q0, p0, p1)
            near = q0 + axis
        elif i == 4:
            axis = -_from_segment_d(q1, p0, p1)
            near = q1 + axis
        length = wp.length(axis)
        if length > wp.float64(1.0e-150):
            n = axis / length
            pa = wp.dot(n, p1)
            a_low = wp.min(zero, pa)
            a_high = wp.max(zero, pa)
            s0 = wp.dot(n, q0)
            s1 = wp.dot(n, q1)
            b_low = wp.min(s0, s1)
            b_high = wp.max(s0, s1)
            if a_low - b_high > best_gap:  # edge b is below edge a along n
                best_gap = a_low - b_high
                best_n = n
                best_near = near
                best_support = q0
                if s1 > s0:
                    best_support = q1
            elif b_low - a_high > best_gap:  # ... or above it: the normal is -n
                best_gap = b_low - a_high
                best_n = -n
                best_near = near
                best_support = q0
                if s1 < s0:
                    best_support = q1
    under = best_near - wp.dot(best_n, best_near - best_support) * best_n
    return best_n, under, best_gap


@wp.func
def division_plane(n: wp.vec3, neg_support: wp.vec3, gap: float, pos_approach: float, neg_approach: float,
                   eps: float):
    """A point of the division plane of normal ``n``, and the share of the gap given to the negative side.

    The gap is split in proportion to the approach speeds: the faster side gets the larger share, and each
    side keeps at least ``max(5 %, eps / gap)``. Below ``2 eps`` of gap the plane is in the middle.
    """
    ratio = float(0.5)
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            ratio = neg_approach / total
        lo = wp.max(0.05, eps / gap)
        ratio = wp.clamp(ratio, lo, 1.0 - lo)
    return neg_support + (ratio * gap) * n, ratio


@wp.func
def plane_truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3, gamma: float, min_dist: float):
    """Fraction of the displacement ``dv`` that keeps ``v`` at ``min_dist`` or more on the side ``n`` of the plane.

    The plane goes through ``d`` with normal ``n``. A vertex already closer than ``min_dist`` may only move
    away (fraction 1) or stay (fraction 0). Otherwise it covers at most ``gamma`` of its distance to the
    ``min_dist`` band.
    """
    s0 = wp.dot(n, v - d) - min_dist
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)


@wp.func
def plane_truncation_t_exact(v: wp.vec3, dv: wp.vec3, n: wp.vec3d, d: wp.vec3d, gamma: float, min_dist: float):
    """`plane_truncation_t` against a plane held in float64. The fraction is rounded down to float32."""
    s0 = wp.dot(n, _double(v) - d) - wp.float64(min_dist)
    s1 = s0 + wp.dot(n, _double(dv))
    if s0 < wp.float64(0.0):
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= wp.float64(0.0):
        return 1.0
    t = wp.clamp(s0 / (s0 - s1) * wp.float64(gamma), wp.float64(0.0), wp.float64(1.0))
    rounded = wp.float32(t)
    if wp.float64(rounded) > t:
        rounded = rounded * (1.0 - 1.2e-7)
    return rounded


PLANE_NONE = wp.constant(0)
"""The pair has no division plane: it imposes nothing."""
PLANE_SINGLE = wp.constant(1)
"""The division plane holds float32 values (the release's search)."""
PLANE_CLOSE = wp.constant(2)
"""The float32 search certifies less than ``2 eps``: the pair is left to the float64 search."""
PLANE_DOUBLE = wp.constant(3)
"""The division plane comes from the float64 search: its vertices are clipped in float64."""


@wp.func
def vt_division_plane(v: wp.vec3, dv: wp.vec3, t0: wp.vec3, dt0: wp.vec3,
                      t1: wp.vec3, dt1: wp.vec3, t2: wp.vec3, dt2: wp.vec3):
    """Division plane of a VT pair, in float32. Returns ``(kind, n, plane_point, eps)``; ``n`` points toward
    the vertex.

    ``kind`` is ``PLANE_SINGLE``, ``PLANE_CLOSE`` (no plane here: see `vt_division_plane_close`) or
    ``PLANE_NONE`` (a position is not finite).

    The separator is searched in coordinates relative to the vertex: the axes and the gap then carry the
    rounding of the pair's size, not of its distance to the origin (see `ee_division_plane`). When that
    search certifies less than ``2 eps``, float32 cannot tell how close the pair is, or whether it is
    apart at all.
    """
    eps = separation_eps(coordinate_scale4(v, t0, t1, t2))
    if not (wp.isfinite(v) and wp.isfinite(t0) and wp.isfinite(t1) and wp.isfinite(t2)):
        return PLANE_NONE, wp.vec3(0.0), v, eps
    n, support, gap = vt_separator(wp.vec3(0.0), t0 - v, t1 - v, t2 - v, eps)
    if gap < 2.0 * eps:
        return PLANE_CLOSE, wp.vec3(0.0), v, eps
    v_approach = wp.max(-wp.dot(n, dv), 0.0)
    t_approach = wp.max(wp.vec4(wp.dot(n, dt0), wp.dot(n, dt1), wp.dot(n, dt2), 0.0))
    plane, _ratio = division_plane(n, support, gap, v_approach, t_approach, eps)
    return PLANE_SINGLE, n, v + plane, eps


@wp.func
def vt_division_plane_close(v: wp.vec3, dv: wp.vec3, t0: wp.vec3, dt0: wp.vec3,
                            t1: wp.vec3, dt1: wp.vec3, t2: wp.vec3, dt2: wp.vec3):
    """Division plane of a VT pair that `vt_division_plane` left (``PLANE_CLOSE``). Returns ``(kind, n,
    plane_point, exact_n, exact_point, eps)``.

    ``kind`` is ``PLANE_DOUBLE`` (the plane is ``exact_n``, ``exact_point``, from the float64 search and
    kept in float64: a normal rounded to float32 no longer separates a metre-long primitive a few
    nanometres away; ``n`` is that normal rounded and ``plane_point`` the vertex) or ``PLANE_NONE`` (the
    vertex touches the triangle, to the rounding of float64: whatever gap float32 reported was its own
    rounding, and a plane made of it stopped a move through the pair one time in two).
    """
    eps = separation_eps(coordinate_scale4(v, t0, t1, t2))
    none = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    exact_n, under, exact_gap = vt_separator_exact(v, t0, t1, t2)
    if exact_gap > wp.float64(0.0):
        rough = _single(exact_n)  # precise enough for the approach speeds, which only place the plane
        v_approach = wp.max(-wp.dot(rough, dv), 0.0)
        t_approach = wp.max(wp.vec4(wp.dot(rough, dt0), wp.dot(rough, dt1), wp.dot(rough, dt2), 0.0))
        _plane, ratio = division_plane(rough, wp.vec3(0.0), _single_gap(exact_gap), v_approach, t_approach, eps)
        return PLANE_DOUBLE, rough, v, exact_n, _double(v) + under + (wp.float64(ratio) * exact_gap) * exact_n, eps
    return PLANE_NONE, wp.vec3(0.0), v, none, none, eps


@wp.func
def ee_division_plane(a0: wp.vec3, da0: wp.vec3, a1: wp.vec3, da1: wp.vec3,
                      b0: wp.vec3, db0: wp.vec3, b1: wp.vec3, db1: wp.vec3):
    """Division plane of an EE pair, in float32. Returns ``(kind, n, plane_point, eps)``, as
    `vt_division_plane`; ``n`` points toward edge ``a``.

    The separator is searched in coordinates relative to ``a0``. Searched at the absolute positions, 3 m
    from the origin, the closest-point axis of a pair 0.1 mm apart is off by milliradians, and the gap it
    certifies is a fraction of the true one: safe, but the pair then stops steps it has room for. ``eps``
    still comes from the absolute coordinates, in which the positions are stored and moved.
    """
    eps = separation_eps(coordinate_scale4(a0, a1, b0, b1))
    if not (wp.isfinite(a0) and wp.isfinite(a1) and wp.isfinite(b0) and wp.isfinite(b1)):
        return PLANE_NONE, wp.vec3(0.0), a0, eps
    n, support, gap = ee_separator(wp.vec3(0.0), a1 - a0, b0 - a0, b1 - a0, eps)
    if gap < 2.0 * eps:
        return PLANE_CLOSE, wp.vec3(0.0), a0, eps
    a_approach = wp.max(wp.vec3(-wp.dot(n, da0), -wp.dot(n, da1), 0.0))
    b_approach = wp.max(wp.vec3(wp.dot(n, db0), wp.dot(n, db1), 0.0))
    plane, _ratio = division_plane(n, support, gap, a_approach, b_approach, eps)
    return PLANE_SINGLE, n, a0 + plane, eps


@wp.func
def ee_division_plane_close(a0: wp.vec3, da0: wp.vec3, a1: wp.vec3, da1: wp.vec3,
                            b0: wp.vec3, db0: wp.vec3, b1: wp.vec3, db1: wp.vec3):
    """Division plane of an EE pair that `ee_division_plane` left, as `vt_division_plane_close`
    (``PLANE_NONE``: the edges touch, to the rounding of float64)."""
    eps = separation_eps(coordinate_scale4(a0, a1, b0, b1))
    none = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    exact_n, under, exact_gap = ee_separator_exact(a0, a1, b0, b1)
    if exact_gap > wp.float64(0.0):
        rough = _single(exact_n)
        a_approach = wp.max(wp.vec3(-wp.dot(rough, da0), -wp.dot(rough, da1), 0.0))
        b_approach = wp.max(wp.vec3(wp.dot(rough, db0), wp.dot(rough, db1), 0.0))
        _plane, ratio = division_plane(rough, wp.vec3(0.0), _single_gap(exact_gap), a_approach, b_approach, eps)
        return PLANE_DOUBLE, rough, a0, exact_n, _double(a0) + under + (wp.float64(ratio) * exact_gap) * exact_n, eps
    return PLANE_NONE, wp.vec3(0.0), a0, none, none, eps


# --------------------------------------------------------------------------------------------------------------
# Truncation (nedo/collision/dat.py)
# --------------------------------------------------------------------------------------------------------------


@wp.func
def expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    """The box ``[lo, hi]`` grown by ``motion`` plus a margin, so that it holds the primitive during its move."""
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def boxes_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    """Whether two axis-aligned boxes are disjoint."""
    return (hi0[0] < lo1[0] or hi1[0] < lo0[0]
            or hi0[1] < lo1[1] or hi1[1] < lo0[1]
            or hi0[2] < lo1[2] or hi1[2] < lo0[2])


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    atomicMin(reinterpret_cast<int*>(&wp::index(values, i)), __float_as_int(value));
#else
    float& there = wp::index(values, i);
    there = wp::min(there, value);
#endif
""")
def lower_to(values: wp.array[float], i: int, value: float):
    """``values[i] = min(values[i], value)``, atomic, for numbers from 0 to infinity only: they order as their bits
    do, and the GPU has the integer minimum in one instruction, where ``wp.atomic_min`` of floats tries again until
    no other thread came between (Warp 1.17). Neither the number written nor the one there may be negative or NaN:
    on the GPU the larger of two negative numbers would stay, and a NaN could stay where ``wp.atomic_min`` drops it."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    atomicMax(reinterpret_cast<int*>(&wp::index(values, i)), __float_as_int(value));
#else
    float& there = wp::index(values, i);
    there = wp::max(there, value);
#endif
""")
def raise_to(values: wp.array[float], i: int, value: float):
    """``values[i] = max(values[i], value)``, as `lower_to` and with its limits."""
    ...


@wp.func
def clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                gamma: float, eps: float, fractions: wp.array[float]):
    """Lower the fraction of ``vertex`` to what the plane allows, if that is less than 1."""
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        lower_to(fractions, vertex, t)


@wp.func
def clip_vertex_exact(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3d, plane: wp.vec3d,
                      gamma: float, eps: float, fractions: wp.array[float]):
    """`clip_vertex` against a plane held in float64."""
    t = plane_truncation_t_exact(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        lower_to(fractions, vertex, t)


@wp.kernel
def init_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                    fractions: wp.array[float], refresh: wp.array[wp.int32]):
    """Start a projection: ``displacement = proposed - origin``, ``fractions = 1``, ``refresh[0] = 0``.

    One thread per vertex. A non-finite displacement becomes zero (the vertex stays). ``displacement``
    may alias ``proposed``.
    """
    i = wp.tid()
    d = proposed[i] - origin[i]
    if not wp.isfinite(d):
        d = wp.vec3(0.0)
    displacement[i] = d
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0


@wp.kernel
def begin_projection(displacement: wp.array[wp.vec3], fractions: wp.array[float], refresh: wp.array[wp.int32]):
    """Start a projection whose displacement the caller wrote: zero its non-finite rows, ``fractions = 1``,
    ``refresh[0] = 0``. One thread per vertex."""
    i = wp.tid()
    if not wp.isfinite(displacement[i]):
        displacement[i] = wp.vec3(0.0)
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0


@wp.func
def _truncate_vt_pair(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                      faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32],
                      gamma: float, fractions: wp.array[float], close: wp.array[wp.int32]):
    v = vt_vertex[pair]
    f = vt_face[pair]
    if v < 0 or v >= origin.shape[0] or f < 0 or f >= faces.shape[0]:
        return
    t0 = faces[f, 0]
    t1 = faces[f, 1]
    t2 = faces[f, 2]
    dv = displacement[v]
    dt0 = displacement[t0]
    dt1 = displacement[t1]
    dt2 = displacement[t2]
    if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
            and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
        return
    pv = origin[v]
    p0 = origin[t0]
    p1 = origin[t1]
    p2 = origin[t2]

    # Swept-box pre-cull: boxes that hold each primitive during its whole move.
    vlo, vhi = expand_box(pv, pv, wp.length(dv))
    motion = wp.sqrt(wp.max(wp.length_sq(dt0), wp.max(wp.length_sq(dt1), wp.length_sq(dt2))))
    flo, fhi = expand_box(wp.min(p0, wp.min(p1, p2)), wp.max(p0, wp.max(p1, p2)), motion)
    if boxes_separated(vlo, vhi, flo, fhi):
        return

    kind, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
    if kind == PLANE_SINGLE:
        clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
        clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
        clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
        clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)
    elif kind == PLANE_CLOSE:
        slot = 1 + wp.atomic_add(close, 0, 1)
        if slot < close.shape[0]:  # always, for a list as long as `launch_truncate_vt` asks
            close[slot] = pair


@wp.kernel
def truncate_vt(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32],
                gamma: float, threads: int, fractions: wp.array[float], close: wp.array[wp.int32]):
    """Truncation fractions from the VT pairs. Thread ``t`` of ``threads`` takes the entries ``t``, ``t +
    threads``, ... below the count (`broadphase.pair_threads`).

    Pair ``k < min(pair_counts[0], capacity)`` is vertex ``vt_vertex[k]`` against face ``vt_face[k]``.
    ``fractions`` must hold 1 for every vertex before the first truncation kernel; it is lowered with
    ``atomic_min``. A pair on which float32 certifies less than ``2 eps`` is added to ``close`` (see
    `close_list`) and left to `truncate_vt_close`, which must run after this kernel (see
    `launch_truncate_vt`): the float64 arithmetic of these few pairs, compiled into this kernel, slows every
    pair down by half.
    """
    pair = int(wp.tid())
    count = wp.min(pair_counts[0], vt_vertex.shape[0])
    while pair < count:
        _truncate_vt_pair(pair, origin, displacement, faces, vt_vertex, vt_face, gamma, fractions, close)
        pair += threads


@wp.func
def _truncate_close_vt(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                       faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32],
                       gamma: float, fractions: wp.array[float]):
    v = vt_vertex[pair]
    f = vt_face[pair]
    t0 = faces[f, 0]
    t1 = faces[f, 1]
    t2 = faces[f, 2]
    dv = displacement[v]
    dt0 = displacement[t0]
    dt1 = displacement[t1]
    dt2 = displacement[t2]
    pv = origin[v]
    p0 = origin[t0]
    p1 = origin[t1]
    p2 = origin[t2]
    kind, normal, plane, exact_normal, exact_plane, eps = vt_division_plane_close(pv, dv, p0, dt0, p1, dt1, p2, dt2)
    if kind == PLANE_DOUBLE:
        clip_vertex_exact(v, pv, dv, exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(t0, p0, dt0, -exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(t1, p1, dt1, -exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(t2, p2, dt2, -exact_normal, exact_plane, gamma, eps, fractions)


@wp.kernel
def truncate_vt_close(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                      vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], gamma: float,
                      close: wp.array[wp.int32], threads: int, fractions: wp.array[float]):
    """The VT pairs that `truncate_vt` left in ``close``, decided in float64.

    Launched over ``threads`` threads: thread ``t`` takes the entries ``t``, ``t + threads``, ... of the
    list. Most projections list no pair, and a thread then only reads the count.
    """
    entry = int(wp.tid())
    count = wp.min(close[0], close.shape[0] - 1)
    while entry < count:
        _truncate_close_vt(close[1 + entry], origin, displacement, faces, vt_vertex, vt_face, gamma, fractions)
        entry += threads


@wp.func
def _truncate_ee_pair(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                      edges: wp.array2d[wp.int32], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                      gamma: float, fractions: wp.array[float], close: wp.array[wp.int32]):
    ea = ee_first[pair]
    eb = ee_second[pair]
    if ea < 0 or ea >= edges.shape[0] or eb < 0 or eb >= edges.shape[0]:
        return
    a0 = edges[ea, 0]
    a1 = edges[ea, 1]
    b0 = edges[eb, 0]
    b1 = edges[eb, 1]
    da0 = displacement[a0]
    da1 = displacement[a1]
    db0 = displacement[b0]
    db1 = displacement[b1]
    if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
            and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
        return
    pa0 = origin[a0]
    pa1 = origin[a1]
    pb0 = origin[b0]
    pb1 = origin[b1]

    alo, ahi = expand_box(wp.min(pa0, pa1), wp.max(pa0, pa1),
                          wp.sqrt(wp.max(wp.length_sq(da0), wp.length_sq(da1))))
    blo, bhi = expand_box(wp.min(pb0, pb1), wp.max(pb0, pb1),
                          wp.sqrt(wp.max(wp.length_sq(db0), wp.length_sq(db1))))
    if boxes_separated(alo, ahi, blo, bhi):
        return

    kind, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
    if kind == PLANE_SINGLE:
        clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
        clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
        clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
        clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)
    elif kind == PLANE_CLOSE:
        slot = 1 + wp.atomic_add(close, 0, 1)
        if slot < close.shape[0]:
            close[slot] = pair


@wp.kernel
def truncate_ee(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32],
                gamma: float, threads: int, fractions: wp.array[float], close: wp.array[wp.int32]):
    """Truncation fractions from the EE pairs, ``threads`` threads as `truncate_vt`.

    Pair ``k < min(pair_counts[1], capacity)`` is edge ``ee_first[k]`` against edge ``ee_second[k]``. As
    `truncate_vt`: `truncate_ee_close` must run after this kernel (see `launch_truncate_ee`).
    """
    pair = int(wp.tid())
    count = wp.min(pair_counts[1], ee_first.shape[0])
    while pair < count:
        _truncate_ee_pair(pair, origin, displacement, edges, ee_first, ee_second, gamma, fractions, close)
        pair += threads


@wp.func
def _truncate_close_ee(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                       edges: wp.array2d[wp.int32], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                       gamma: float, fractions: wp.array[float]):
    ea = ee_first[pair]
    eb = ee_second[pair]
    a0 = edges[ea, 0]
    a1 = edges[ea, 1]
    b0 = edges[eb, 0]
    b1 = edges[eb, 1]
    da0 = displacement[a0]
    da1 = displacement[a1]
    db0 = displacement[b0]
    db1 = displacement[b1]
    pa0 = origin[a0]
    pa1 = origin[a1]
    pb0 = origin[b0]
    pb1 = origin[b1]
    kind, normal, plane, exact_normal, exact_plane, eps = ee_division_plane_close(pa0, da0, pa1, da1,
                                                                                  pb0, db0, pb1, db1)
    if kind == PLANE_DOUBLE:
        clip_vertex_exact(a0, pa0, da0, exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(a1, pa1, da1, exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(b0, pb0, db0, -exact_normal, exact_plane, gamma, eps, fractions)
        clip_vertex_exact(b1, pb1, db1, -exact_normal, exact_plane, gamma, eps, fractions)


@wp.kernel
def truncate_ee_close(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                      ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32], gamma: float,
                      close: wp.array[wp.int32], threads: int, fractions: wp.array[float]):
    """The EE pairs that `truncate_ee` left in ``close``, decided in float64, as `truncate_vt_close`."""
    entry = int(wp.tid())
    count = wp.min(close[0], close.shape[0] - 1)
    while entry < count:
        _truncate_close_ee(close[1 + entry], origin, displacement, edges, ee_first, ee_second, gamma, fractions)
        entry += threads


@wp.kernel
def empty_close_list(close: wp.array[wp.int32]):
    """Empty a list of pairs left to float64 (one thread)."""
    close[0] = 0


# --------------------------------------------------------------------------------------------------------------
# Slide: the part of a step that comes too close to a division plane is taken off, the part along it is kept (new)
# --------------------------------------------------------------------------------------------------------------

SLIDE_GATHER = wp.constant(0)
"""`slide_gather` and `slide_close`: the first pass of `launch_slide`."""
SLIDE_AGAIN = wp.constant(1)
"""`slide_again` adds to the pushes (see `launch_slide`)."""
SLIDE_CUT = wp.constant(2)
"""`slide_again` lowers the fractions, as `truncate_vt` and `truncate_ee` do."""

SLIDE_MARGIN = wp.constant(1.0e-5)
"""Share of the length of its step by which a slid vertex is moved off its plane beyond what the plane needs."""
SLIDE_ROUNDING = wp.constant(1.0e-6)
"""... and share of its distance to the point that places the plane: eight times the rounding of float32, which
a kernel that computes the same distance in another order (another contraction into fused multiply-adds) may
round otherwise. With both, the cut that follows (``SLIDE_CUT``) leaves a slid step whole."""


@wp.func
def slide_need(s0: float, along: float, length: float, reach: float, gamma: float):
    """How far a vertex must be moved along the normal of its plane for its step to be kept whole.

    ``s0``: its distance to the ``min_dist`` band of the plane (negative inside it), ``along``: its step along
    the normal, ``length``: the length of its step, ``reach``: its distance to the point that places the plane.
    The step may take the vertex ``gamma`` of its way to the band, and must take one already inside it ``gamma``
    of its way out: one rule on both sides, which `plane_truncation_t` passes whole (``s0 + along >= 0`` outside
    the band, ``along >= 0`` inside it), with ``SLIDE_MARGIN`` of the step and ``SLIDE_ROUNDING`` of the reach to
    spare. Positive when the step must change. Keeping vertices out of the band keeps the float32 rounding of
    where they end from bringing them nearer to their plane, step after step."""
    return -gamma * s0 + SLIDE_MARGIN * length + SLIDE_ROUNDING * reach - along


@wp.func
def slide_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3, gamma: float,
                 eps: float, push: wp.array[wp.vec3d], worst: wp.array[float]):
    """Add what the plane needs of ``vertex`` to its push (the normal weighted by the need) and to its worst need;
    returns the need."""
    offset = pos - plane
    need = slide_need(wp.dot(normal, offset) - eps, wp.dot(normal, delta), wp.length(delta), wp.length(offset),
                      gamma)
    if need > 0.0:
        wp.atomic_add(push, vertex, wp.float64(need) * _double(normal))
        raise_to(worst, vertex, need)
    return need


@wp.func
def slide_vertex_exact(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3d, plane: wp.vec3d, gamma: float,
                       eps: float, push: wp.array[wp.vec3d], worst: wp.array[float]):
    """`slide_vertex` against a plane held in float64 (whose distances float64 rounds far below the margin)."""
    s0 = wp.dot(normal, _double(pos) - plane) - wp.float64(eps)
    need = (-wp.float64(gamma) * s0 + wp.float64(SLIDE_MARGIN * wp.length(delta))
            - wp.dot(normal, _double(delta)))
    if need > wp.float64(0.0):
        rounded = wp.float32(need) * (1.0 + 1.2e-7)  # never less than the need
        wp.atomic_add(push, vertex, need * normal)
        raise_to(worst, vertex, rounded)


@wp.func
def _untouched(changed: wp.array[wp.int32], a: int, b: int, c: int, d: int):
    return changed[a] == 0 and changed[b] == 0 and changed[c] == 0 and changed[d] == 0


@wp.func
def _within_reach(need: float, asked: wp.vec3):
    """Whether a step that slid, as far as `slide_move` lets it from the step ``asked``, could come too close to a
    plane that this one needs ``need`` of (negative: the room it leaves)."""
    return need > -(1.0 + 4.0 * SLIDE_MARGIN) * wp.length(asked)


@wp.func
def _add_to(entries: wp.array[wp.int32], pair: int):
    """Append ``pair`` to a list in the format of `close_list`; returns its entry (-1: no room)."""
    slot = 1 + wp.atomic_add(entries, 0, 1)
    if slot < entries.shape[0]:  # always, for a list as long as the pair list
        entries[slot] = pair
        return slot - 1
    return -1


@wp.func
def _keep_near(pair: int, near: wp.array[wp.int32], near_normal: wp.array[wp.vec3], near_point: wp.array[wp.vec3],
               normal: wp.vec3, plane: wp.vec3):
    """List ``pair`` in ``near`` with its plane (a zero normal: none was placed)."""
    entry = _add_to(near, pair)
    if entry >= 0:
        near_normal[entry] = normal
        near_point[entry] = plane


@wp.func
def _freeze(fractions: wp.array[float], a: int, b: int, c: int, d: int):
    lower_to(fractions, a, 0.0)
    lower_to(fractions, b, 0.0)
    lower_to(fractions, c, 0.0)
    lower_to(fractions, d, 0.0)


@wp.func
def _slide_vt_pair(pair: int, origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                   vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], gamma: float,
                   near: wp.array[wp.int32], near_normal: wp.array[wp.vec3], near_point: wp.array[wp.vec3],
                   close: wp.array[wp.int32], push: wp.array[wp.vec3d], worst: wp.array[float]):
    """The first pass of the slide over VT pair ``pair``: its division plane, placed with the steps asked for
    (``proposal``, which ``displacement`` still holds), and the needs of its vertices."""
    v = vt_vertex[pair]
    f = vt_face[pair]
    if v < 0 or v >= origin.shape[0] or f < 0 or f >= faces.shape[0]:
        return
    t0 = faces[f, 0]
    t1 = faces[f, 1]
    t2 = faces[f, 2]
    qv = proposal[v]
    q0 = proposal[t0]
    q1 = proposal[t1]
    q2 = proposal[t2]
    if (wp.length_sq(qv) == 0.0 and wp.length_sq(q0) == 0.0
            and wp.length_sq(q1) == 0.0 and wp.length_sq(q2) == 0.0):
        return  # a step that slid is no longer than twice the step asked for (`slide_move`)
    pv = origin[v]
    p0 = origin[t0]
    p1 = origin[t1]
    p2 = origin[t2]
    lo = wp.min(p0, wp.min(p1, p2))
    hi = wp.max(p0, wp.max(p1, p2))
    motion = wp.sqrt(wp.max(wp.length_sq(q0), wp.max(wp.length_sq(q1), wp.length_sq(q2))))
    vlo, vhi = expand_box(pv, pv, 2.0 * wp.length(qv))  # boxes that hold the steps as they may slide
    flo, fhi = expand_box(lo, hi, 2.0 * motion)
    if boxes_separated(vlo, vhi, flo, fhi):
        return
    vlo, vhi = expand_box(pv, pv, wp.length(qv))
    flo, fhi = expand_box(lo, hi, motion)
    if boxes_separated(vlo, vhi, flo, fhi):  # out of reach of the steps as asked, maybe not of steps that slid
        _keep_near(pair, near, near_normal, near_point, wp.vec3(0.0), wp.vec3(0.0))
        return
    kind, normal, plane, eps = vt_division_plane(pv, qv, p0, q0, p1, q1, p2, q2)
    if kind == PLANE_SINGLE:
        nv = slide_vertex(v, pv, qv, normal, plane, gamma, eps, push, worst)
        n0 = slide_vertex(t0, p0, q0, -normal, plane, gamma, eps, push, worst)
        n1 = slide_vertex(t1, p1, q1, -normal, plane, gamma, eps, push, worst)
        n2 = slide_vertex(t2, p2, q2, -normal, plane, gamma, eps, push, worst)
        if _within_reach(nv, qv) or _within_reach(n0, q0) or _within_reach(n1, q1) or _within_reach(n2, q2):
            _keep_near(pair, near, near_normal, near_point, normal, plane)
    elif kind == PLANE_CLOSE:  # `slide_close` places its plane in float64
        _add_to(close, pair)


@wp.func
def _slide_vt_near(entry: int, mode: int, origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3],
                   displacement: wp.array[wp.vec3], faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32],
                   vt_face: wp.array[wp.int32], gamma: float, changed: wp.array[wp.int32],
                   near: wp.array[wp.int32], near_normal: wp.array[wp.vec3], near_point: wp.array[wp.vec3],
                   push: wp.array[wp.vec3d], worst: wp.array[float], fractions: wp.array[float]):
    """A later pass over entry ``entry`` of ``near`` (VT), against the plane the first pass kept for it: the
    same plane in every pass, whatever the compiler makes of the search in each kernel."""
    pair = near[1 + entry]
    v = vt_vertex[pair]
    f = vt_face[pair]
    t0 = faces[f, 0]
    t1 = faces[f, 1]
    t2 = faces[f, 2]
    if _untouched(changed, v, t0, t1, t2):
        return
    pv = origin[v]
    p0 = origin[t0]
    p1 = origin[t1]
    p2 = origin[t2]
    dv = displacement[v]
    dt0 = displacement[t0]
    dt1 = displacement[t1]
    dt2 = displacement[t2]
    normal = near_normal[entry]
    plane = near_point[entry]
    eps = separation_eps(coordinate_scale4(pv, p0, p1, p2))
    if normal[0] == 0.0 and normal[1] == 0.0 and normal[2] == 0.0:
        # No plane yet: the steps as asked could not reach. With the steps as they are now?
        vlo, vhi = expand_box(pv, pv, wp.length(dv))
        flo, fhi = expand_box(wp.min(p0, wp.min(p1, p2)), wp.max(p0, wp.max(p1, p2)),
                              wp.sqrt(wp.max(wp.length_sq(dt0), wp.max(wp.length_sq(dt1), wp.length_sq(dt2)))))
        if boxes_separated(vlo, vhi, flo, fhi):
            return
        kind, n, pl, e = vt_division_plane(pv, proposal[v], p0, proposal[t0], p1, proposal[t1], p2, proposal[t2])
        if kind == PLANE_CLOSE and mode == SLIDE_CUT:
            # float32 cannot place a plane, and every step is shorter than the gap (which is less than
            # ``2 eps``): these steps are not made.
            _freeze(fractions, v, t0, t1, t2)
        if kind != PLANE_SINGLE:
            return
        normal = n
        plane = pl
    if mode == SLIDE_CUT:
        clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
        clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
        clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
        clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)
    else:
        slide_vertex(v, pv, dv, normal, plane, gamma, eps, push, worst)
        slide_vertex(t0, p0, dt0, -normal, plane, gamma, eps, push, worst)
        slide_vertex(t1, p1, dt1, -normal, plane, gamma, eps, push, worst)
        slide_vertex(t2, p2, dt2, -normal, plane, gamma, eps, push, worst)


@wp.func
def _slide_vt_close_pair(entry: int, mode: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                         faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32],
                         gamma: float, changed: wp.array[wp.int32], close: wp.array[wp.int32],
                         plane_normal: wp.array[wp.vec3d], plane_point: wp.array[wp.vec3d], push: wp.array[wp.vec3d],
                         worst: wp.array[float], fractions: wp.array[float]):
    """A VT pair left to float64 (entry ``entry`` of ``close``), against the plane kept for it."""
    pair = close[1 + entry]
    n64 = plane_normal[entry]
    if n64[0] == wp.float64(0.0) and n64[1] == wp.float64(0.0) and n64[2] == wp.float64(0.0):
        return  # the pair touches: it imposes nothing
    v = vt_vertex[pair]
    f = vt_face[pair]
    t0 = faces[f, 0]
    t1 = faces[f, 1]
    t2 = faces[f, 2]
    if mode != SLIDE_GATHER and _untouched(changed, v, t0, t1, t2):
        return
    plane64 = plane_point[entry]
    pv = origin[v]
    p0 = origin[t0]
    p1 = origin[t1]
    p2 = origin[t2]
    eps = separation_eps(coordinate_scale4(pv, p0, p1, p2))
    dv = displacement[v]
    dt0 = displacement[t0]
    dt1 = displacement[t1]
    dt2 = displacement[t2]
    if mode == SLIDE_CUT:
        clip_vertex_exact(v, pv, dv, n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(t0, p0, dt0, -n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(t1, p1, dt1, -n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(t2, p2, dt2, -n64, plane64, gamma, eps, fractions)
    else:
        slide_vertex_exact(v, pv, dv, n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(t0, p0, dt0, -n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(t1, p1, dt1, -n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(t2, p2, dt2, -n64, plane64, gamma, eps, push, worst)


@wp.func
def _slide_ee_pair(pair: int, origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                   ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32], gamma: float,
                   near: wp.array[wp.int32], near_normal: wp.array[wp.vec3], near_point: wp.array[wp.vec3],
                   close: wp.array[wp.int32], push: wp.array[wp.vec3d], worst: wp.array[float]):
    """`_slide_vt_pair` for EE pair ``pair``."""
    ea = ee_first[pair]
    eb = ee_second[pair]
    if ea < 0 or ea >= edges.shape[0] or eb < 0 or eb >= edges.shape[0]:
        return
    a0 = edges[ea, 0]
    a1 = edges[ea, 1]
    b0 = edges[eb, 0]
    b1 = edges[eb, 1]
    qa0 = proposal[a0]
    qa1 = proposal[a1]
    qb0 = proposal[b0]
    qb1 = proposal[b1]
    if (wp.length_sq(qa0) == 0.0 and wp.length_sq(qa1) == 0.0
            and wp.length_sq(qb0) == 0.0 and wp.length_sq(qb1) == 0.0):
        return
    pa0 = origin[a0]
    pa1 = origin[a1]
    pb0 = origin[b0]
    pb1 = origin[b1]
    a_lo = wp.min(pa0, pa1)
    a_hi = wp.max(pa0, pa1)
    b_lo = wp.min(pb0, pb1)
    b_hi = wp.max(pb0, pb1)
    a_motion = wp.sqrt(wp.max(wp.length_sq(qa0), wp.length_sq(qa1)))
    b_motion = wp.sqrt(wp.max(wp.length_sq(qb0), wp.length_sq(qb1)))
    alo, ahi = expand_box(a_lo, a_hi, 2.0 * a_motion)
    blo, bhi = expand_box(b_lo, b_hi, 2.0 * b_motion)
    if boxes_separated(alo, ahi, blo, bhi):
        return
    alo, ahi = expand_box(a_lo, a_hi, a_motion)
    blo, bhi = expand_box(b_lo, b_hi, b_motion)
    if boxes_separated(alo, ahi, blo, bhi):
        _keep_near(pair, near, near_normal, near_point, wp.vec3(0.0), wp.vec3(0.0))
        return
    kind, normal, plane, eps = ee_division_plane(pa0, qa0, pa1, qa1, pb0, qb0, pb1, qb1)
    if kind == PLANE_SINGLE:
        na0 = slide_vertex(a0, pa0, qa0, normal, plane, gamma, eps, push, worst)
        na1 = slide_vertex(a1, pa1, qa1, normal, plane, gamma, eps, push, worst)
        nb0 = slide_vertex(b0, pb0, qb0, -normal, plane, gamma, eps, push, worst)
        nb1 = slide_vertex(b1, pb1, qb1, -normal, plane, gamma, eps, push, worst)
        if (_within_reach(na0, qa0) or _within_reach(na1, qa1) or _within_reach(nb0, qb0)
                or _within_reach(nb1, qb1)):
            _keep_near(pair, near, near_normal, near_point, normal, plane)
    elif kind == PLANE_CLOSE:
        _add_to(close, pair)


@wp.func
def _slide_ee_near(entry: int, mode: int, origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3],
                   displacement: wp.array[wp.vec3], edges: wp.array2d[wp.int32], ee_first: wp.array[wp.int32],
                   ee_second: wp.array[wp.int32], gamma: float, changed: wp.array[wp.int32],
                   near: wp.array[wp.int32], near_normal: wp.array[wp.vec3], near_point: wp.array[wp.vec3],
                   push: wp.array[wp.vec3d], worst: wp.array[float], fractions: wp.array[float]):
    """`_slide_vt_near` for entry ``entry`` of ``near`` (EE)."""
    pair = near[1 + entry]
    a0 = edges[ee_first[pair], 0]
    a1 = edges[ee_first[pair], 1]
    b0 = edges[ee_second[pair], 0]
    b1 = edges[ee_second[pair], 1]
    if _untouched(changed, a0, a1, b0, b1):
        return
    pa0 = origin[a0]
    pa1 = origin[a1]
    pb0 = origin[b0]
    pb1 = origin[b1]
    da0 = displacement[a0]
    da1 = displacement[a1]
    db0 = displacement[b0]
    db1 = displacement[b1]
    normal = near_normal[entry]
    plane = near_point[entry]
    eps = separation_eps(coordinate_scale4(pa0, pa1, pb0, pb1))
    if normal[0] == 0.0 and normal[1] == 0.0 and normal[2] == 0.0:
        alo, ahi = expand_box(wp.min(pa0, pa1), wp.max(pa0, pa1), wp.sqrt(wp.max(wp.length_sq(da0), wp.length_sq(da1))))
        blo, bhi = expand_box(wp.min(pb0, pb1), wp.max(pb0, pb1), wp.sqrt(wp.max(wp.length_sq(db0), wp.length_sq(db1))))
        if boxes_separated(alo, ahi, blo, bhi):
            return
        kind, n, pl, e = ee_division_plane(pa0, proposal[a0], pa1, proposal[a1], pb0, proposal[b0], pb1,
                                           proposal[b1])
        if kind == PLANE_CLOSE and mode == SLIDE_CUT:
            _freeze(fractions, a0, a1, b0, b1)
        if kind != PLANE_SINGLE:
            return
        normal = n
        plane = pl
    if mode == SLIDE_CUT:
        clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
        clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
        clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
        clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)
    else:
        slide_vertex(a0, pa0, da0, normal, plane, gamma, eps, push, worst)
        slide_vertex(a1, pa1, da1, normal, plane, gamma, eps, push, worst)
        slide_vertex(b0, pb0, db0, -normal, plane, gamma, eps, push, worst)
        slide_vertex(b1, pb1, db1, -normal, plane, gamma, eps, push, worst)


@wp.func
def _slide_ee_close_pair(entry: int, mode: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                         edges: wp.array2d[wp.int32], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                         gamma: float, changed: wp.array[wp.int32], close: wp.array[wp.int32],
                         plane_normal: wp.array[wp.vec3d], plane_point: wp.array[wp.vec3d], push: wp.array[wp.vec3d],
                         worst: wp.array[float], fractions: wp.array[float]):
    """An EE pair left to float64 (entry ``entry`` of ``close``), against the plane kept for it."""
    pair = close[1 + entry]
    n64 = plane_normal[entry]
    if n64[0] == wp.float64(0.0) and n64[1] == wp.float64(0.0) and n64[2] == wp.float64(0.0):
        return
    a0 = edges[ee_first[pair], 0]
    a1 = edges[ee_first[pair], 1]
    b0 = edges[ee_second[pair], 0]
    b1 = edges[ee_second[pair], 1]
    if mode != SLIDE_GATHER and _untouched(changed, a0, a1, b0, b1):
        return
    plane64 = plane_point[entry]
    pa0 = origin[a0]
    pa1 = origin[a1]
    pb0 = origin[b0]
    pb1 = origin[b1]
    eps = separation_eps(coordinate_scale4(pa0, pa1, pb0, pb1))
    da0 = displacement[a0]
    da1 = displacement[a1]
    db0 = displacement[b0]
    db1 = displacement[b1]
    if mode == SLIDE_CUT:
        clip_vertex_exact(a0, pa0, da0, n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(a1, pa1, da1, n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(b0, pb0, db0, -n64, plane64, gamma, eps, fractions)
        clip_vertex_exact(b1, pb1, db1, -n64, plane64, gamma, eps, fractions)
    else:
        slide_vertex_exact(a0, pa0, da0, n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(a1, pa1, da1, n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(b0, pb0, db0, -n64, plane64, gamma, eps, push, worst)
        slide_vertex_exact(b1, pb1, db1, -n64, plane64, gamma, eps, push, worst)


@wp.kernel
def slide_gather(origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                 edges: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32],
                 ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32],
                 gamma: float, vt_near: wp.array[wp.int32], ee_near: wp.array[wp.int32],
                 vt_near_normal: wp.array[wp.vec3], vt_near_point: wp.array[wp.vec3],
                 ee_near_normal: wp.array[wp.vec3], ee_near_point: wp.array[wp.vec3], vt_close: wp.array[wp.int32],
                 ee_close: wp.array[wp.int32], push: wp.array[wp.vec3d], worst: wp.array[float], threads: int):
    """The first pass of the slide (see `launch_slide`): thread ``t`` of ``threads`` takes the entries ``t, t +
    threads, ...`` of the VT pairs followed by the EE pairs, below their counts. Each pair adds to the pushes of its
    vertices, and lists itself, with its plane, in ``*_near`` when a step that slid could bring it too close, or in
    ``*_close`` when float32 certifies less than ``2 eps`` of it (`slide_close` then decides it in float64). The
    lists must be empty."""
    t = int(wp.tid())
    vt_count = wp.min(pair_counts[0], vt_vertex.shape[0])
    count = vt_count + wp.min(pair_counts[1], ee_first.shape[0])
    while t < count:
        if t < vt_count:
            _slide_vt_pair(t, origin, proposal, faces, vt_vertex, vt_face, gamma, vt_near, vt_near_normal,
                           vt_near_point, vt_close, push, worst)
        else:
            _slide_ee_pair(t - vt_count, origin, proposal, edges, ee_first, ee_second, gamma, ee_near,
                           ee_near_normal, ee_near_point, ee_close, push, worst)
        t += threads


@wp.kernel
def slide_again(origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32],
                vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                gamma: float, mode: int, threads: int, changed: wp.array[wp.int32], vt_near: wp.array[wp.int32],
                ee_near: wp.array[wp.int32], vt_near_normal: wp.array[wp.vec3], vt_near_point: wp.array[wp.vec3],
                ee_near_normal: wp.array[wp.vec3], ee_near_point: wp.array[wp.vec3], vt_close: wp.array[wp.int32],
                ee_close: wp.array[wp.int32], vt_normal: wp.array[wp.vec3d], vt_point: wp.array[wp.vec3d],
                ee_normal: wp.array[wp.vec3d], ee_point: wp.array[wp.vec3d], push: wp.array[wp.vec3d],
                worst: wp.array[float], fractions: wp.array[float], needed: wp.array[wp.int32]):
    """A later pass of the slide (``SLIDE_AGAIN``: pushes, ``SLIDE_CUT``: fractions) over the pairs that the
    first one listed, those none of whose vertices had its step changed left out: ``threads`` threads over the
    entries of the ``*_near`` lists, then of the ``*_close`` lists, each against the plane kept for it, thread
    ``t`` taking ``t``, ``t + threads``, ... Where more pairs were left to float64 than a ``*_close`` list holds, the
    last pass holds every vertex where it is, and ``needed`` (VT, EE) gets the length the lists should have had."""
    t = int(wp.tid())
    if mode == SLIDE_CUT and (vt_close[0] >= vt_close.shape[0] or ee_close[0] >= ee_close.shape[0]):
        if t == 0:
            needed[0] = wp.max(needed[0], vt_close[0])
            needed[1] = wp.max(needed[1], ee_close[0])
        while t < fractions.shape[0]:
            fractions[t] = 0.0
            t += threads
        return
    nv = wp.min(vt_near[0], vt_near.shape[0] - 1)
    ne = nv + wp.min(ee_near[0], ee_near.shape[0] - 1)
    cv = ne + wp.min(vt_close[0], vt_close.shape[0] - 1)
    ce = cv + wp.min(ee_close[0], ee_close.shape[0] - 1)
    while t < ce:
        if t < nv:
            _slide_vt_near(t, mode, origin, proposal, displacement, faces, vt_vertex, vt_face, gamma, changed,
                           vt_near, vt_near_normal, vt_near_point, push, worst, fractions)
        elif t < ne:
            _slide_ee_near(t - nv, mode, origin, proposal, displacement, edges, ee_first, ee_second, gamma, changed,
                           ee_near, ee_near_normal, ee_near_point, push, worst, fractions)
        elif t < cv:
            _slide_vt_close_pair(t - ne, mode, origin, displacement, faces, vt_vertex, vt_face, gamma, changed,
                                 vt_close, vt_normal, vt_point, push, worst, fractions)
        else:
            _slide_ee_close_pair(t - cv, mode, origin, displacement, edges, ee_first, ee_second, gamma, changed,
                                 ee_close, ee_normal, ee_point, push, worst, fractions)
        t += threads


@wp.kernel
def slide_close(origin: wp.array[wp.vec3], proposal: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32],
                vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32],
                gamma: float, threads: int, changed: wp.array[wp.int32], vt_close: wp.array[wp.int32],
                ee_close: wp.array[wp.int32], vt_normal: wp.array[wp.vec3d], vt_point: wp.array[wp.vec3d],
                ee_normal: wp.array[wp.vec3d], ee_point: wp.array[wp.vec3d], push: wp.array[wp.vec3d],
                worst: wp.array[float], fractions: wp.array[float]):
    """The first pass of the slide over the pairs that `slide_gather` left to float64: their planes are searched
    and kept (entry by entry; a zero normal for a pair that touches, which imposes nothing), and their vertices
    pushed. ``threads`` threads over the VT entries, then the EE entries (as in `truncate_vt_close`)."""
    t = int(wp.tid())
    cv = wp.min(vt_close[0], vt_close.shape[0] - 1)
    ce = cv + wp.min(ee_close[0], ee_close.shape[0] - 1)
    while t < ce:
        if t < cv:
            pair = vt_close[1 + t]
            f = vt_face[pair]
            v = vt_vertex[pair]
            t0 = faces[f, 0]
            t1 = faces[f, 1]
            t2 = faces[f, 2]
            kind, normal, plane, n64, plane64, eps = vt_division_plane_close(
                origin[v], proposal[v], origin[t0], proposal[t0], origin[t1], proposal[t1], origin[t2], proposal[t2])
            if kind != PLANE_DOUBLE:
                n64 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
            vt_normal[t] = n64
            vt_point[t] = plane64
            _slide_vt_close_pair(t, SLIDE_GATHER, origin, displacement, faces, vt_vertex, vt_face, gamma, changed,
                                 vt_close, vt_normal, vt_point, push, worst, fractions)
        else:
            e = t - cv
            pair = ee_close[1 + e]
            a0 = edges[ee_first[pair], 0]
            a1 = edges[ee_first[pair], 1]
            b0 = edges[ee_second[pair], 0]
            b1 = edges[ee_second[pair], 1]
            kind, normal, plane, n64, plane64, eps = ee_division_plane_close(
                origin[a0], proposal[a0], origin[a1], proposal[a1], origin[b0], proposal[b0], origin[b1], proposal[b1])
            if kind != PLANE_DOUBLE:
                n64 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
            ee_normal[e] = n64
            ee_point[e] = plane64
            _slide_ee_close_pair(e, SLIDE_GATHER, origin, displacement, edges, ee_first, ee_second, gamma, changed,
                                 ee_close, ee_normal, ee_point, push, worst, fractions)
        t += threads


@wp.kernel
def slide_begin(displacement: wp.array[wp.vec3], proposal: wp.array[wp.vec3], changed: wp.array[wp.int32],
                push: wp.array[wp.vec3d], worst: wp.array[float], vt_near: wp.array[wp.int32],
                ee_near: wp.array[wp.int32], vt_close: wp.array[wp.int32], ee_close: wp.array[wp.int32]):
    """Start a slide: ``proposal = displacement``, nothing changed, nothing pushed, the four lists empty. One
    thread per vertex."""
    i = wp.tid()
    proposal[i] = displacement[i]
    changed[i] = 0
    push[i] = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    worst[i] = 0.0
    if i == 0:
        vt_near[0] = 0
        ee_near[0] = 0
        vt_close[0] = 0
        ee_close[0] = 0


@wp.kernel
def slide_move(proposal: wp.array[wp.vec3], push: wp.array[wp.vec3d], worst: wp.array[float],
               displacement: wp.array[wp.vec3], changed: wp.array[wp.int32]):
    """Move the step of each pushed vertex off its planes: by its worst need, along the sum of their normals
    weighted by their needs (all of the need of planes that are parallel, part of it at a crease, which the
    next pass sees again), and never farther from the step asked for than that step is long. Then clear the
    pushes. One thread per vertex.

    The pushes are summed in float64, so that the order of the additions almost never shows in the float32
    step (the cut checks whatever step comes). A pushed vertex is marked as changed even when its step could not
    be moved (needs that cancel out): the cut then looks at it."""
    i = wp.tid()
    need = worst[i]
    if need > 0.0:
        changed[i] = 1
        direction = push[i]
        length = wp.length(direction)
        if length > wp.float64(0.0):
            asked = proposal[i]
            change = _double(displacement[i] - asked) + (wp.float64(need) / length) * direction
            room = wp.float64(wp.length(asked))
            size = wp.length(change)
            if size > room:  # within the reach that `slide_gather` gave the lists
                change = change * (room / size * wp.float64(1.0 - 1.0e-6))
            moved = asked + _single(change)
            if wp.isfinite(moved):
                displacement[i] = moved
        push[i] = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        worst[i] = 0.0


@wp.func
def _ball_move(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], fractions: wp.array[float],
              anchor: wp.array[wp.vec3], ball_radius: float, positions: wp.array[wp.vec3],
              applied: wp.array[wp.vec3], i: int):
    """The move of vertex ``i`` by `apply_truncation`; returns whether it reached its ball."""
    point = origin[i]
    direction = displacement[i] * fractions[i]
    reference = anchor[i]
    offset = point - reference
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - ball_radius * ball_radius
    budget = float(1.0)
    if wp.length(offset + direction) > ball_radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # The root of a s^2 + b s + c = 0 where the step leaves the ball, without cancellation.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    positions[i] = pos
    applied[i] = pos - point
    return budget < 1.0 or wp.length(pos - reference) >= ball_radius * REFRESH_SCALE


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def apply_truncation(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], fractions: wp.array[float],
                     anchor: wp.array[wp.vec3], ball_radius: float, positions: wp.array[wp.vec3],
                     applied: wp.array[wp.vec3], refresh: wp.array[wp.int32]):
    """Move each vertex by its truncated displacement, kept in the ball of radius ``ball_radius`` around its anchor.

    One thread per vertex. ``positions[i] = origin[i] + budget * fractions[i] * displacement[i]``, where
    ``budget`` in [0, 1] is the exact largest step that stays in the ball, and ``applied[i] = positions[i]
    - origin[i]``. Sets ``refresh[0] = 1`` when the ball cut the step or the vertex ended at
    ``ball_radius * (1 - 1e-6)`` or more from its anchor. ``positions`` may alias ``origin`` and ``applied``
    may alias ``displacement``. Compiled without FMA contraction, as the release.
    """
    i = wp.tid()
    if _ball_move(origin, displacement, fractions, anchor, ball_radius, positions, applied, i):
        wp.atomic_max(refresh, 0, 1)


@wp.func
def way_offset(p: wp.vec3, way: wp.vec3):
    """``p`` minus its closest point on the segment from the origin to ``way``."""
    length_sq = wp.dot(way, way)
    if length_sq > 0.0:
        return p - wp.clamp(wp.dot(p, way) / length_sq, 0.0, 1.0) * way
    return p


@wp.func
def _leaves_ball(o: wp.vec3, d: wp.vec3, radius: float):
    """The ``s`` at which the line ``o + s d`` leaves the ball of ``radius`` around the origin; 0 if it misses it."""
    a = wp.dot(d, d)
    b = wp.dot(o, d)
    c = wp.dot(o, o) - radius * radius
    root = b * b - a * c
    if a == 0.0 or root < 0.0:
        return 0.0
    if b >= 0.0:
        return -c / wp.max(b + wp.sqrt(root), 1.0e-30)  # without cancellation
    return (wp.sqrt(root) - b) / a


@wp.func
def _leaves_way(o: wp.vec3, d: wp.vec3, way: wp.vec3, radius: float):
    """The ``s`` in [0, 1] at which ``o + s d`` leaves the points within ``radius`` of the segment from the origin to
    ``way``, for an ``o`` among them and an ``o + d`` that is not. That set is convex, two balls around the ends and
    the round tube between them: the line leaves it where it leaves the last of the three."""
    s = wp.max(_leaves_ball(o, d, radius), _leaves_ball(o - way, d, radius))
    length_sq = wp.dot(way, way)
    if length_sq > 0.0:
        t0 = wp.dot(o, way) / length_sq
        t1 = wp.dot(d, way) / length_sq
        tube = _leaves_ball(o - t0 * way, d - t1 * way, radius)
        t = t0 + tube * t1
        if t >= 0.0 and t <= 1.0:  # past an end of the tube, the ball there decides
            s = wp.max(s, tube)
    return wp.clamp(s, 0.0, 1.0)


@wp.kernel
def apply_truncation_along(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], fractions: wp.array[float],
                           anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], ball_radius: float, longest: float,
                           ahead: int, positions: wp.array[wp.vec3], applied: wp.array[wp.vec3],
                           refresh: wp.array[wp.int32], held: wp.array[wp.int32]):
    """`apply_truncation` for pairs searched along the ways of the vertices (`broadphase.Broadphase.detect`): each
    vertex is kept within ``ball_radius`` of the segment from its anchor to ``anchor + way``, and ``refresh[0]`` is
    set when that cut a step or a vertex ended there. With ``longest > 0`` (a hop, whose steps were no longer than
    that when asked), ``held[0]`` is set when one is still as long: it may have farther to go. With ``ahead``,
    ``refresh[0]`` is also set when another step like this one would take a vertex out of its room (it can then have a
    new one before the room cuts a step of it), and no step is longer than ``ball_radius``, however long the way: from
    a room around where it is no vertex goes farther either, and in cloth that springs back longer ones overshoot."""
    i = wp.tid()
    point = origin[i]
    step = displacement[i] * fractions[i]
    if longest > 0.0 and wp.length(step) >= longest * REFRESH_SCALE:
        wp.atomic_max(held, 0, 1)
    o = point - anchor[i]
    if ahead != 0 and wp.length(step) > ball_radius:
        step = step * (ball_radius / wp.length(step))
    end = o + step
    offset = way_offset(end, way[i])
    if wp.length(offset) > ball_radius:
        step = _leaves_way(o, step, way[i], ball_radius) * step
        wp.atomic_max(refresh, 0, 1)
    elif wp.length(offset) >= ball_radius * REFRESH_SCALE:
        wp.atomic_max(refresh, 0, 1)
    elif ahead != 0 and wp.length(way_offset(end + step, way[i])) > ball_radius:
        wp.atomic_max(refresh, 0, 1)
    pos = point + step
    positions[i] = pos
    applied[i] = pos - point


# --------------------------------------------------------------------------------------------------------------
# Launches
# --------------------------------------------------------------------------------------------------------------


def close_list(capacity: int, device=None):
    """An empty list of the pairs that the float32 pass of a truncation leaves to the float64 pass, for a
    pair list of ``capacity`` entries: int32 [capacity + 1], their number first, then their indices in the
    pair list (in no order). The launches below fill it and leave it empty."""
    return wp.zeros(capacity + 1, dtype=wp.int32, device=device)


def _close_threads(size, pairs, close):
    """Threads of the float64 pass for the first ``size`` entries of a pair list (the list of close pairs
    is checked: a list too short would drop pairs; the kernels themselves count every close pair in
    ``close[0]`` and write only those that fit)."""
    if close.shape[0] < min(size, pairs.shape[0]) + 1:
        raise ValueError(f"the list of close pairs has {close.shape[0]} entries: "
                         f"{min(size, pairs.shape[0]) + 1} are needed (see close_list)")
    return max((size + CLOSE_SHARE - 1) // CLOSE_SHARE, min(size, CLOSE_THREADS))


def launch_truncate_vt(size, origin, displacement, faces, vt_vertex, vt_face, pair_counts, gamma, fractions,
                       close, device=None):
    """The two passes of the VT truncation over the first ``size`` entries of the list: `truncate_vt`, then
    `truncate_vt_close`. ``close``: a `close_list` for ``size`` entries or more, empty (it is left empty)."""
    threads = _close_threads(size, vt_vertex, close)
    pairs = pair_threads(size, device)
    wp.launch(truncate_vt, pairs, inputs=[origin, displacement, faces, vt_vertex, vt_face, pair_counts, gamma, pairs],
              outputs=[fractions, close], device=device)
    wp.launch(truncate_vt_close, threads,
              inputs=[origin, displacement, faces, vt_vertex, vt_face, gamma, close, threads], outputs=[fractions],
              device=device)
    wp.launch(empty_close_list, 1, outputs=[close], device=device)


def launch_truncate_ee(size, origin, displacement, edges, ee_first, ee_second, pair_counts, gamma, fractions,
                       close, device=None):
    """The two passes of the EE truncation, as `launch_truncate_vt`."""
    threads = _close_threads(size, ee_first, close)
    pairs = pair_threads(size, device)
    wp.launch(truncate_ee, pairs, inputs=[origin, displacement, edges, ee_first, ee_second, pair_counts, gamma, pairs],
              outputs=[fractions, close], device=device)
    wp.launch(truncate_ee_close, threads,
              inputs=[origin, displacement, edges, ee_first, ee_second, gamma, close, threads], outputs=[fractions],
              device=device)
    wp.launch(empty_close_list, 1, outputs=[close], device=device)


SLIDE_PASSES = 2
"""Passes of `launch_slide` that move steps off their planes before the last one cuts what is left."""


class SlideBuffers:
    """The per-vertex arrays of `launch_slide` for ``count`` vertices: the step as asked (``proposal``), whether
    it was changed (``changed``), and the pushes of a pass (``push``, ``worst``)."""

    def __init__(self, count: int, device=None):
        self.proposal = wp.zeros(count, dtype=wp.vec3, device=device)
        self.changed = wp.zeros(count, dtype=wp.int32, device=device)
        self.push = wp.zeros(count, dtype=wp.vec3d, device=device)
        self.worst = wp.zeros(count, dtype=float, device=device)
        self.needed = wp.zeros(2, dtype=wp.int32, device=device)


class SlideLists:
    """The lists of `launch_slide` for a pair list of ``capacity`` entries: the pairs left to float64 (``close``,
    as `close_list`) with their planes (``normal``, ``point``), and the pairs that a step that slid could bring
    too close (``near``, in the format of `close_list`) with theirs (``near_normal``, ``near_point``). The close pairs
    are few and their planes long, so ``close_capacity`` can make their lists shorter than the pair list (by default
    they are as long): a projection with more of them moves nothing and says how many there were (``needed`` of
    `launch_slide`)."""

    def __init__(self, capacity: int, device=None, close_capacity: int | None = None):
        self.capacity = int(capacity)
        self.close_capacity = self.capacity if close_capacity is None else min(int(close_capacity), self.capacity)
        self.close = close_list(self.close_capacity, device)
        self.near = close_list(capacity, device)
        self.normal = wp.zeros(self.close_capacity, dtype=wp.vec3d, device=device)
        self.point = wp.zeros(self.close_capacity, dtype=wp.vec3d, device=device)
        self.near_normal = wp.zeros(capacity, dtype=wp.vec3, device=device)
        self.near_point = wp.zeros(capacity, dtype=wp.vec3, device=device)


def launch_slide(origin, displacement, faces, edges, vt_vertex, vt_face, ee_first, ee_second, pair_counts, gamma,
                 fractions, vt_lists, ee_lists, buffers, passes=None, before_cut=None, device=None, needed=None):
    """Truncation that keeps the part of a step along the division planes: what `launch_truncate_vt` and
    `launch_truncate_ee` do, with the steps first moved off the planes they come too close to.

    The release scales the whole step of a vertex by one fraction, the smallest over its pairs: a vertex at the
    separation tolerance of another layer whose step leans the least bit into it does not move at all, not
    even along it, however hard it is pulled. Here every listed pair first says how far each of its vertices
    must be moved off its plane for its step to be kept whole (`slide_need`), and the step of each such vertex
    is moved by that much (`slide_move`): its part along the planes is kept, its part toward them is what the
    fractions would let it go. ``passes`` such passes (default `SLIDE_PASSES`), the later ones only over the
    pairs that need it; then those pairs cut what is still too close as the release does (fractions in
    ``fractions``, which must hold 1). ``displacement`` holds the changed steps.

    The guarantee is the release's: the plane of a pair separates its two primitives at ``origin``, and the
    vertices of each primitive end on their side of it, whatever their steps along it (the side of a plane is
    convex, and each vertex moves on a straight line from a point on that side). The planes are placed with
    the steps as asked (kept in ``buffers.proposal``). A step is moved no farther from the step asked for than
    that step is long, so that the first pass knows which pairs the later ones must see again (``near``): those
    whose swept boxes meet with steps twice as long as asked, and whose plane leaves one of their vertices less
    room than its step could change. Each of the others, and each pair none of whose vertices had its step
    changed, met its plane in the first pass with the steps its vertices end with. Scaling a step by a fraction
    or by the ball (`apply_truncation`) keeps it on the same side.

    The first pass keeps the plane of each pair it lists, and the later passes use that plane. Searched again
    in another kernel, it can come out otherwise in its last bits (the compiler contracts the arithmetic of each
    kernel into fused multiply-adds in its own way), and a pair at ``2 eps`` can then lose its float32 plane
    altogether: that left pairs uncut, and edges went through each other. A listed pair that the steps as asked
    could not reach has no plane yet: the later passes search one; when float32 cannot place it, its vertices
    are not moved.

    ``vt_lists``, ``ee_lists``: `SlideLists` of at least the capacities of the two pair lists (emptied at the
    start). ``buffers``: a `SlideBuffers` for the vertex count.

    ``needed`` (int32 [2] on the device), when given, is raised to the numbers of VT and EE pairs left to float64 when
    a list of theirs (``SlideLists.close``) was too short for them: such a projection moves no vertex.

    ``before_cut(asked, changed)``, when given, is called after the last move, before the cut, with the steps as
    asked (``buffers.proposal``) and the flags of the changed ones (``buffers.changed``): it may take a changed
    step back toward the step asked for (to ``asked + s (step - asked)``, ``0 <= s <= 1``), never farther from it
    and never a step that is not flagged. The solver takes back what the colliders refuse: DAT does not know them.
    """
    passes = SLIDE_PASSES if passes is None else passes
    n = displacement.shape[0]
    b = buffers
    for lists, size in ((vt_lists, vt_vertex.shape[0]), (ee_lists, ee_first.shape[0])):
        if lists.capacity < size:
            raise ValueError(f"the slide's lists hold {lists.capacity} pairs: {size} are needed (see SlideLists)")
    size = vt_vertex.shape[0] + ee_first.shape[0]
    close_threads = max((size + CLOSE_SHARE - 1) // CLOSE_SHARE, min(size, CLOSE_THREADS), 1)
    if wp.get_device(device).is_cuda:  # no more threads than `pair_threads` gives
        close_threads = max(min(close_threads, pair_threads(size, device)), min(size, CLOSE_THREADS), 1)
    # In the first hops of a step nearly every pair of cloth wound tight is in the near lists: millions.
    threads = pair_threads(size, device) if wp.get_device(device).is_cuda else max(min(size, CLOSE_THREADS), 1)
    near = [vt_lists.near, ee_lists.near, vt_lists.near_normal, vt_lists.near_point, ee_lists.near_normal,
            ee_lists.near_point]
    close = [vt_lists.close, ee_lists.close, vt_lists.normal, vt_lists.point, ee_lists.normal, ee_lists.point]
    wp.launch(slide_begin, n, inputs=[displacement],
              outputs=[b.proposal, b.changed, b.push, b.worst, vt_lists.near, ee_lists.near, vt_lists.close,
                       ee_lists.close], device=device)
    shared = [origin, b.proposal, displacement, faces, edges, vt_vertex, vt_face, ee_first, ee_second]
    gather = pair_threads(size, device)
    wp.launch(slide_gather, gather,
              inputs=[origin, b.proposal, faces, edges, vt_vertex, vt_face, ee_first, ee_second, pair_counts, gamma],
              outputs=near + close[:2] + [b.push, b.worst, gather], device=device)
    wp.launch(slide_close, close_threads, inputs=shared + [gamma, close_threads, b.changed],
              outputs=close + [b.push, b.worst, fractions], device=device)
    for mode in [SLIDE_AGAIN] * (passes - 1) + [SLIDE_CUT]:
        wp.launch(slide_move, n, inputs=[b.proposal, b.push, b.worst], outputs=[displacement, b.changed],
                  device=device)
        if mode == SLIDE_CUT and before_cut is not None:
            before_cut(b.proposal, b.changed)
        wp.launch(slide_again, threads, inputs=shared + [gamma, int(mode), threads, b.changed],
                  outputs=near + close + [b.push, b.worst, fractions, b.needed if needed is None else needed],
                  device=device)


class DAT:
    """Divide and Truncate for one cloth model: the per-vertex buffers of a projection and its launches.

    Every launch has a fixed size (vertex count, or the capacity of a pair list), so any of the methods
    can be recorded in a CUDA graph. A recorded graph holds the addresses of the arrays it was given and
    keeps none of them alive: the buffers made here are never freed while the object lives, and the pair
    lists are the caller's to keep. One buffer per pair list (vertex-triangle, edge-edge) is made on the
    first ``truncate`` with it (and again for a longer one): that call must not be made while Warp
    records a graph on the device (on any of its streams), and ``truncate`` then raises ``RuntimeError``.
    On a CUDA device memory made during a recording belongs to its graph (and the allocation fails when
    another stream records); on the CPU device the buffer is not zeroed until the graph runs, and a
    projection made before that read a count of anything from it and wrote out of bounds.

    Attributes:
        displacement: vec3 [N], the step being truncated (written by ``begin``).
        fractions: float32 [N], the per-vertex fractions after ``truncate``.
        refresh: int32 [1], 1 after ``apply`` when a vertex reached the ball (a new detection is due).
        applied: vec3 [N], default output of the applied displacement.
    """

    def __init__(self, model, *, query_radius: float = 0.02, gamma: float = 0.85, slide: bool = False):
        """``model``: a ``ClothModel`` (uses ``vertex_count``, ``faces_wp``, ``edges_wp`` and ``device``).
        ``slide``: truncate with `launch_slide` (steps keep their part along the planes) instead of the release's
        fractions alone."""
        self.device = model.device
        self.vertex_count = model.vertex_count
        self.faces = model.faces_wp
        self.edges = model.edges_wp
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        n, d = self.vertex_count, self.device
        self.displacement = wp.zeros(n, dtype=wp.vec3, device=d)
        self.fractions = wp.ones(n, dtype=wp.float32, device=d)
        self.refresh = wp.zeros(1, dtype=wp.int32, device=d)
        self.applied = wp.zeros(n, dtype=wp.vec3, device=d)
        self._close = {}
        self._retired = []
        self.slide = SlideBuffers(n, d) if slide else None

    def _close_list(self, name, size):
        """The list of the pairs left to the float64 pass, for a pair list of ``size`` entries (kept, empty).
        A longer pair list gets a new one, of twice the length at least; the old one stays alive for the
        graphs recorded with it."""
        pairs = self._close.get(name)
        if pairs is None or pairs.shape[0] < size + 1:
            # On any device: a CUDA graph owns what is made while it is recorded, and a list made while
            # a CPU graph is recorded is not zeroed before that graph runs (its count is then anything).
            if wp.get_device(self.device).is_capturing:
                raise RuntimeError("the first truncation with a pair list (or with a longer one) makes a "
                                   "buffer: call truncate or project once with it before recording a graph")
            if pairs is not None:
                self._retired.append(pairs)
                size = max(size, 2 * (pairs.shape[0] - 1))
            pairs = self._close[name] = close_list(size, self.device)
        return pairs

    def _slide_lists(self, name, size):
        """The `SlideLists` for a pair list of ``size`` entries, made as `_close_list` makes its lists."""
        lists = self._close.get("slide " + name)
        if lists is None or lists.capacity < size:
            if wp.get_device(self.device).is_capturing:
                raise RuntimeError("the first truncation with a pair list (or with a longer one) makes a "
                                   "buffer: call truncate or project once with it before recording a graph")
            if lists is not None:
                self._retired.append(lists)
                size = max(size, 2 * lists.capacity)
            lists = self._close["slide " + name] = SlideLists(size, self.device)
        return lists

    @property
    def ball_radius(self) -> float:
        """Radius of the ball around the anchor, ``gamma * query_radius / 2``."""
        return self.gamma * self.query_radius * 0.5

    def begin(self, proposed, origin):
        """``displacement = proposed - origin`` (non-finite rows zeroed), ``fractions = 1``, ``refresh = 0``."""
        wp.launch(init_projection, self.vertex_count, inputs=[proposed, origin],
                  outputs=[self.displacement, self.fractions, self.refresh], device=self.device)

    def begin_from_displacement(self):
        """Start a projection of the step already written into ``self.displacement``."""
        wp.launch(begin_projection, self.vertex_count, inputs=[],
                  outputs=[self.displacement, self.fractions, self.refresh], device=self.device)

    def truncate(self, origin, vt_vertex, vt_face, ee_first, ee_second, pair_counts):
        """Lower ``fractions`` with every listed VT and EE pair (and, with ``slide``, change ``displacement``).
        Launch sizes are the list capacities."""
        if self.slide is not None:
            launch_slide(origin, self.displacement, self.faces, self.edges, vt_vertex, vt_face, ee_first, ee_second,
                         pair_counts, self.gamma, self.fractions, self._slide_lists("vt", vt_vertex.shape[0]),
                         self._slide_lists("ee", ee_first.shape[0]), self.slide, device=self.device)
            return
        if vt_vertex.shape[0] > 0:
            launch_truncate_vt(vt_vertex.shape[0], origin, self.displacement, self.faces, vt_vertex, vt_face,
                               pair_counts, self.gamma, self.fractions,
                               self._close_list("vt", vt_vertex.shape[0]), self.device)
        if ee_first.shape[0] > 0:
            launch_truncate_ee(ee_first.shape[0], origin, self.displacement, self.edges, ee_first, ee_second,
                               pair_counts, self.gamma, self.fractions,
                               self._close_list("ee", ee_first.shape[0]), self.device)

    def apply(self, origin, anchor, positions, applied=None):
        """Write the truncated, ball-bounded positions; returns the ``applied`` array used."""
        applied = self.applied if applied is None else applied
        wp.launch(apply_truncation, self.vertex_count,
                  inputs=[origin, self.displacement, self.fractions, anchor, self.ball_radius],
                  outputs=[positions, applied, self.refresh], device=self.device)
        return applied

    def project(self, proposed, origin, anchor, pairs, positions, applied=None):
        """Full projection of ``proposed`` from ``origin``: ``begin``, ``truncate``, ``apply``.

        ``pairs`` is any object with the attributes ``vt_vertex``, ``vt_face``, ``ee_first``,
        ``ee_second`` and ``pair_counts`` (for example the broadphase). ``positions`` may alias ``origin``
        or ``proposed``. Returns the ``applied`` array; ``self.refresh`` holds the flag.
        """
        self.begin(proposed, origin)
        self.truncate(origin, pairs.vt_vertex, pairs.vt_face, pairs.ee_first, pairs.ee_second, pairs.pair_counts)
        return self.apply(origin, anchor, positions, applied)
