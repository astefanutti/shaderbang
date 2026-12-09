# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
#
# Divide and Truncate (DAT): certified separating planes, division planes, per-vertex truncation
# fractions and the ball bound around the detection anchor.
#
# Ported from NeDO (https://github.com/zhojyu/nedo, Apache-2.0), files nedo/collision/separators.py
# and nedo/collision/dat.py, themselves adapted from Newton as stated above. Changes: no PyTorch;
# both files in one module; one thread per pair, launched over the capacity of the pair list, with
# the count clamped to the capacity, instead of a grid-stride loop over the count; the swept boxes of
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
# non-finite position imposes nothing. The float32 results agree with the release's to rounding, not bit
# for bit: where the compiler contracts a product and a sum into one operation depends on the layout of
# the kernel.

"""Divide and Truncate for the NeDO solver.

The solver proposes ``origin + displacement`` from the accepted, intersection-free iterate ``origin``.
For every listed vertex-triangle (VT) and edge-edge (EE) pair, a separating plane is certified at
``origin`` and placed between the two primitives in proportion to their approach speeds. Each vertex of
the pair gets the largest fraction of its own displacement that keeps it on its side of the plane
(relaxed by ``gamma``); a vertex keeps the smallest fraction over its pairs. Then each vertex is kept in
the ball of radius ``gamma * query_radius / 2`` around its anchor (its position at the last detection),
and a device flag asks for a new detection when a vertex reached that ball.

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

from .geometry import coordinate_scale4, separation_eps, triangle_offset

wp.set_module_options({"enable_backward": False})

SMALL_LEN_EPS = wp.constant(1.0e-9)
"""Shortest separating axis, and edge length below which an edge is a point, in the separator search [m]."""

MARGIN_SCALE = wp.constant(1.0 / 0.94)
"""Slack of the swept-box pre-cull for the 5 % minimum share of the gap given to each side."""

CLOSE_SHARE = 8
"""Entries of a pair list per thread of the float64 pass: it is launched over the capacity divided by this,
and over no fewer than ``CLOSE_THREADS`` threads (or one per entry). With close pairs that few, a thread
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


@wp.func
def clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                gamma: float, eps: float, fractions: wp.array[float]):
    """Lower the fraction of ``vertex`` to what the plane allows, if that is less than 1."""
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.func
def clip_vertex_exact(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3d, plane: wp.vec3d,
                      gamma: float, eps: float, fractions: wp.array[float]):
    """`clip_vertex` against a plane held in float64."""
    t = plane_truncation_t_exact(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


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


@wp.kernel
def truncate_vt(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32],
                gamma: float, fractions: wp.array[float], close: wp.array[wp.int32]):
    """Truncation fractions from the VT pairs. One thread per entry of the list (launch over its capacity).

    Pair ``k < min(pair_counts[0], capacity)`` is vertex ``vt_vertex[k]`` against face ``vt_face[k]``.
    ``fractions`` must hold 1 for every vertex before the first truncation kernel; it is lowered with
    ``atomic_min``. A pair on which float32 certifies less than ``2 eps`` is added to ``close`` (see
    `close_list`) and left to `truncate_vt_close`, which must run after this kernel (see
    `launch_truncate_vt`): the float64 arithmetic of these few pairs, compiled into this kernel, slows every
    pair down by half.
    """
    pair = wp.tid()
    if pair >= wp.min(pair_counts[0], vt_vertex.shape[0]):
        return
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


@wp.kernel
def truncate_ee(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
                ee_first: wp.array[wp.int32], ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32],
                gamma: float, fractions: wp.array[float], close: wp.array[wp.int32]):
    """Truncation fractions from the EE pairs. One thread per entry of the list (launch over its capacity).

    Pair ``k < min(pair_counts[1], capacity)`` is edge ``ee_first[k]`` against edge ``ee_second[k]``. As
    `truncate_vt`: `truncate_ee_close` must run after this kernel (see `launch_truncate_ee`).
    """
    pair = wp.tid()
    if pair >= wp.min(pair_counts[1], ee_first.shape[0]):
        return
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
    if budget < 1.0 or wp.length(pos - reference) >= ball_radius * REFRESH_SCALE:
        wp.atomic_max(refresh, 0, 1)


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
    wp.launch(truncate_vt, size, inputs=[origin, displacement, faces, vt_vertex, vt_face, pair_counts, gamma],
              outputs=[fractions, close], device=device)
    wp.launch(truncate_vt_close, threads,
              inputs=[origin, displacement, faces, vt_vertex, vt_face, gamma, close, threads], outputs=[fractions],
              device=device)
    wp.launch(empty_close_list, 1, outputs=[close], device=device)


def launch_truncate_ee(size, origin, displacement, edges, ee_first, ee_second, pair_counts, gamma, fractions,
                       close, device=None):
    """The two passes of the EE truncation, as `launch_truncate_vt`."""
    threads = _close_threads(size, ee_first, close)
    wp.launch(truncate_ee, size, inputs=[origin, displacement, edges, ee_first, ee_second, pair_counts, gamma],
              outputs=[fractions, close], device=device)
    wp.launch(truncate_ee_close, threads,
              inputs=[origin, displacement, edges, ee_first, ee_second, gamma, close, threads], outputs=[fractions],
              device=device)
    wp.launch(empty_close_list, 1, outputs=[close], device=device)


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

    def __init__(self, model, *, query_radius: float = 0.02, gamma: float = 0.85):
        """``model``: a ``ClothModel`` (uses ``vertex_count``, ``faces_wp``, ``edges_wp`` and ``device``)."""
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
        """Lower ``fractions`` with every listed VT and EE pair. Launch sizes are the list capacities."""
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
