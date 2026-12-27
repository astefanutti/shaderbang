# SPDX-License-Identifier: Apache-2.0
#
# The float64 reference rules (functions ``r_*``) restate the rules of NeDO (https://github.com/zhojyu/nedo,
# Apache-2.0), files nedo/collision/separators.py and nedo/collision/dat.py; the former is itself adapted from
# Newton (Copyright (c) 2025-2026 The Newton Developers, Apache-2.0). Changes: pure Python float64, with an
# optional float32-sized rounding of the intermediate points; no Warp.
"""Tests of ``nedo_warp.dat``: separators, truncation fractions, rules at their thresholds, safety over many
iterations (meshes, isolated pairs, slivers, pairs nanometres apart, degenerate triangles, coordinates up to
3 m), non-finite positions, ball bound, extreme displacements, pair-list bounds and bad indices, CUDA graph
capture and replay with other data, and one timing run.

Run from the ``examples`` directory::

    WARP_CACHE_PATH=<cache> python nedo_warp/tests/test_dat.py [test names]

The reference is written here in float64 (pure Python floats for the per-pair rules, numpy for the
geometry checks), independently of the Warp code, but for the float64 separator search (``r_normal_to``,
``r_vt_separator_exact``, ``r_ee_separator_exact``): those follow the kernels step by step, so that the
fractions can be compared bit for bit, and what the search itself is worth is checked in rational
arithmetic (``test_safety_level_primitives``).
"""

import math
import os
import sys
import time
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

EXAMPLES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import warp as wp  # noqa: E402

from nedo_warp import dat, diagnostics  # noqa: E402
from nedo_warp.geometry import coordinate_scale4, separation_eps  # noqa: E402
from nedo_warp.model import ClothModel, grid_mesh, merge_meshes  # noqa: E402

GAMMA = 0.85

NOTES = {}
"""One line of results per test, printed by the ``__main__`` block (tests return nothing, for pytest)."""


def _note(text):
    NOTES["last"] = text


# ==============================================================================================================
# float64 reference of the DAT rules (pure Python floats)
# ==============================================================================================================

ZERO = (0.0, 0.0, 0.0)
SMALL = 1.0e-9


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _neg(a):
    return (-a[0], -a[1], -a[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _clamp(x, lo, hi):
    return min(max(x, lo), hi)


class _Rounding:
    """Optional noise of float32 size on the points the release computes (closest points, plane points).

    Off (``amplitude = 0``) for the reference itself. ``r_rounded`` turns it on to measure how much
    float32 rounding of these intermediate points can move the result: a closest-point direction computed
    in float32 is off by about ``ulp(coordinates) / distance``, which input perturbations alone do not show.
    """

    amplitude = 0.0
    gap_amplitude = 0.0
    rng = None

    def point(self, p):
        if self.amplitude == 0.0:
            return p
        return tuple(c + self.rng.uniform(-1.0, 1.0) * self.amplitude for c in p)

    def tie(self):
        """Noise on a certified gap when two axes are compared: the search keeps the largest gap, and between
        gaps equal within the rounding of their dot products, rounding decides."""
        if self.gap_amplitude == 0.0:
            return 0.0
        return self.rng.uniform(-1.0, 1.0) * self.gap_amplitude


ROUNDING = _Rounding()


def r_sep_eps(points):
    scale = max(1.0, max(abs(c) for p in points for c in p))
    return max(1.0e-6, 4.0 * 1.1920929e-7 * scale)


def r_triangle_closest(a, b, c, p):
    """Closest point of the triangle: the projection when it falls inside, else the nearest edge point."""
    ab, ac = _sub(b, a), _sub(c, a)
    nrm = _cross(ab, ac)
    area_sq = _dot(nrm, nrm)
    if area_sq > 0.0:
        ap = _sub(p, a)
        v = _dot(_cross(ap, ac), nrm) / area_sq
        w = _dot(_cross(ab, ap), nrm) / area_sq
        if min(1.0 - v - w, v, w) >= 0.0:
            return _add(a, _add(_mul(ab, v), _mul(ac, w)))
    verts = (a, b, c)
    closest, best = a, _dot(_sub(p, a), _sub(p, a))
    for i in range(3):
        e = _sub(verts[(i + 1) % 3], verts[i])
        l2 = _dot(e, e)
        if l2 > 0.0:
            q = _add(verts[i], _mul(e, _clamp(_dot(_sub(p, verts[i]), e) / l2, 0.0, 1.0)))
            dq = _dot(_sub(p, q), _sub(p, q))
            if dq < best:
                best, closest = dq, q
    return closest


def r_closest_edge_edge(p1, q1, p2, q2, eps):
    """Parameters ``(s, t)`` of the closest points of two segments (the clamped rule of Warp 1.17)."""
    d1, d2, r = _sub(q1, p1), _sub(q2, p2), _sub(p1, p2)
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    s = t = 0.0
    if a <= eps and e <= eps:
        pass
    elif a <= eps:
        t = _clamp(f / e, 0.0, 1.0)
    elif e <= eps:
        s = _clamp(-_dot(d1, r) / a, 0.0, 1.0)
    else:
        c, b = _dot(d1, r), _dot(d1, d2)
        denom = a * e - b * b
        s0 = _clamp((b * f - c * e) / denom, 0.0, 1.0) if denom > 0.0 else 0.0
        t0 = (b * s0 + f) / e
        if t0 < 0.0:
            s = _clamp(-c / a, 0.0, 1.0)
        elif t0 > 1.0:
            s, t = _clamp((b - c) / a, 0.0, 1.0), 1.0
        else:
            s, t = s0, t0
    return s, t


def r_certify(raw, pos, neg):
    length = _len(raw)
    if length <= SMALL:
        return False, ZERO, neg[0], 0.0
    n = _mul(raw, 1.0 / length)
    o = neg[0]
    pos_min = min(_dot(n, _sub(p, o)) for p in pos)
    support, neg_max = neg[0], 0.0
    for q in neg[1:]:
        proj = _dot(n, _sub(q, o))
        if proj > neg_max:
            neg_max, support = proj, q
    gap = pos_min - neg_max
    return gap > 0.0, n, support, gap


def r_certify_unoriented(axis, pos, neg):
    result = r_certify(axis, pos, neg)
    return result if result[0] else r_certify(_neg(axis), pos, neg)


def r_feature_cross(u, v):
    u2, v2 = _dot(u, u), _dot(v, v)
    if u2 <= SMALL * SMALL or v2 <= SMALL * SMALL:
        return ZERO
    c = _cross(u, v)
    c2 = _dot(c, c)
    if c2 <= 1.0e-8 * u2 * v2:
        return ZERO
    return _mul(c, 1.0 / math.sqrt(c2))


def r_closest_on_segment(p, a, b):
    d = _sub(b, a)
    d2 = _dot(d, d)
    if d2 <= SMALL * SMALL:
        return a
    if _dot(_sub(p, a), _sub(p, a)) <= _dot(_sub(p, b), _sub(p, b)):
        return _add(a, _mul(d, _clamp(_dot(_sub(p, a), d) / d2, 0.0, 1.0)))
    return _sub(b, _mul(d, _clamp(_dot(_sub(p, b), _neg(d)) / d2, 0.0, 1.0)))


def r_vt_separator(v, a, b, c, eps):
    pos, tri = (v,), (a, b, c)
    closest = ROUNDING.point(r_triangle_closest(a, b, c, v))
    valid, n, support, gap = r_certify_unoriented(_sub(v, closest), pos, tri)
    if valid and gap >= 2.0 * eps:
        return n, support, gap
    if not valid:
        n, support, gap = ZERO, a, 0.0
    fn = r_feature_cross(_sub(b, a), _sub(c, a))
    for axis in (fn, _cross(fn, _sub(b, a)), _cross(fn, _sub(c, a)), _cross(fn, _sub(c, b))):
        ok, n2, s2, g2 = r_certify_unoriented(axis, pos, tri)
        if ok and g2 + ROUNDING.tie() > gap:
            n, support, gap = n2, s2, g2
    return n, support, gap


def r_ee_separator(a0, a1, b0, b1, eps):
    ea, eb = (a0, a1), (b0, b1)
    da, db = _sub(a1, a0), _sub(b1, b0)
    s, t = r_closest_edge_edge(a0, a1, b0, b1, SMALL * SMALL)
    axis0 = _sub(ROUNDING.point(_add(a0, _mul(da, s))), ROUNDING.point(_add(b0, _mul(db, t))))
    valid, n, support, gap = r_certify_unoriented(axis0, ea, eb)
    if valid and gap >= 2.0 * eps:
        return n, support, gap
    if not valid:
        gap = 0.0
    da2, db2 = _dot(da, da), _dot(db, db)
    axes = [r_feature_cross(db, da),
            _sub(a0, ROUNDING.point(r_closest_on_segment(a0, b0, b1))),
            _sub(a1, ROUNDING.point(r_closest_on_segment(a1, b0, b1))),
            _sub(ROUNDING.point(r_closest_on_segment(b0, a0, a1)), b0),
            _sub(ROUNDING.point(r_closest_on_segment(b1, a0, a1)), b1),
            _sub(axis0, _mul(da, _dot(axis0, da) / da2)) if da2 > SMALL * SMALL else ZERO,
            _sub(axis0, _mul(db, _dot(axis0, db) / db2)) if db2 > SMALL * SMALL else ZERO]
    for axis in axes:
        ok, n2, s2, g2 = r_certify_unoriented(axis, ea, eb)
        if ok and g2 + ROUNDING.tie() > gap:
            n, support, gap = n2, s2, g2
    return n, support, gap


def r_from_segment(p, a, b):
    """The vector to ``p`` from the closest point of the segment ``ab``."""
    d = _sub(b, a)
    d2 = _dot(d, d)
    if d2 <= 0.0:
        return _sub(p, a)
    t = _dot(_sub(p, a), d) / d2
    if t <= 0.0:
        return _sub(p, a)
    if t >= 1.0:
        return _sub(p, b)
    return _mul(_cross(d, _cross(_sub(p, a), d)), 1.0 / d2)


def r_normal_to(n, u):
    """The cross product ``n`` of ``u`` and another direction without its part along ``u`` (`dat._normal_to`)."""
    uu = _dot(u, u)
    if uu <= 0.0:
        return n
    return _sub(n, _mul(u, _dot(n, u) / uu))


def r_vt_separator_exact(v, a, b, c):
    """The float64 search of a pair that float32 certifies by less than 2 eps (not in the release): the face
    normal and the directions to the closest point of each edge. Returns the normal, the point of the support
    plane under the vertex, and the gap."""
    ra, rb, rc = _sub(a, v), _sub(b, v), _sub(c, v)
    n, support, gap = ZERO, ra, 0.0
    for axis in (r_normal_to(_cross(_sub(rb, ra), _sub(rc, ra)), _sub(rb, ra)),
                 r_from_segment(ZERO, ra, rb),
                 r_from_segment(ZERO, rb, rc), r_from_segment(ZERO, rc, ra)):
        length = _len(axis)
        if length <= 1.0e-150:
            continue
        unit_axis = _mul(axis, 1.0 / length)
        heights = [_dot(unit_axis, r) for r in (ra, rb, rc)]
        high, low = max(heights), min(heights)
        if -high > gap:
            n, support, gap = unit_axis, (ra, rb, rc)[heights.index(high)], -high
        elif low > gap:
            n, support, gap = _neg(unit_axis), (ra, rb, rc)[heights.index(low)], low
    return n, _add(v, _mul(n, _dot(n, support))), gap


def r_ee_separator_exact(a0, a1, b0, b1):
    """As ``r_vt_separator_exact``: the cross product of the edges and the four endpoint-to-edge directions.
    Returns the normal, the point of the support plane under the point of edge ``a`` the axis came from, and
    the gap."""
    p1, q0, q1 = _sub(a1, a0), _sub(b0, a0), _sub(b1, a0)
    db = _sub(q1, q0)
    aa, bb, ab = _dot(p1, p1), _dot(db, db), _dot(p1, db)
    along = 0.0
    if aa * bb - ab * ab > 1.0e-12 * aa * bb:
        along = _clamp((ab * _dot(db, _neg(q0)) + bb * _dot(p1, q0)) / (aa * bb - ab * ab), 0.0, 1.0)
    axis3 = _neg(r_from_segment(q0, ZERO, p1))
    axis4 = _neg(r_from_segment(q1, ZERO, p1))
    candidates = ((r_normal_to(_cross(db, p1), p1), _mul(p1, along)),
                  (r_from_segment(ZERO, q0, q1), ZERO),
                  (r_from_segment(p1, q0, q1), p1),
                  (axis3, _add(q0, axis3)),
                  (axis4, _add(q1, axis4)))
    n, support, near, gap = ZERO, q0, ZERO, 0.0
    for axis, witness in candidates:
        length = _len(axis)
        if length <= 1.0e-150:
            continue
        unit_axis = _mul(axis, 1.0 / length)
        pa = _dot(unit_axis, p1)
        s0, s1 = _dot(unit_axis, q0), _dot(unit_axis, q1)
        if min(0.0, pa) - max(s0, s1) > gap:
            n, support, near, gap = unit_axis, (q1 if s1 > s0 else q0), witness, min(0.0, pa) - max(s0, s1)
        elif min(s0, s1) - max(0.0, pa) > gap:
            n, support, near, gap = _neg(unit_axis), (q1 if s1 < s0 else q0), witness, min(s0, s1) - max(0.0, pa)
    under = _sub(near, _mul(n, _dot(n, _sub(near, support))))
    return n, _add(a0, under), gap


def r_division_plane(n, support, gap, pos_approach, neg_approach, eps):
    ratio = 0.5
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            ratio = neg_approach / total
        lo = max(0.05, eps / gap)
        ratio = _clamp(ratio, lo, 1.0 - lo)
    return ROUNDING.point(_add(support, _mul(n, ratio * gap)))


def r_plane_t(x, dx, n, d, gamma, min_dist):
    """Fraction and branch: 0 inside the band moving away, 1 inside the band approaching, 2 not reaching
    the band, 3 cut."""
    s0 = _dot(n, _sub(x, d)) - min_dist
    s1 = s0 + _dot(n, dx)
    if s0 < 0.0:
        return (1.0, 0) if s1 >= s0 else (0.0, 1)
    if s1 >= 0.0:
        return 1.0, 2
    return _clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0), 3


def r_expand_box(lo, hi, motion):
    scale = max(1.0, max(abs(c) for c in lo + hi))
    extent = max(h - l for l, h in zip(lo, hi))
    pad = (motion + 24.0 * max(1.0e-6, 4.0 * 1.1920929e-7 * scale) + 0.01 * extent) / 0.94 + 1.0e-5 * scale
    return tuple(x - pad for x in lo), tuple(x + pad for x in hi)


def r_box(points):
    return (tuple(min(p[k] for p in points) for k in range(3)), tuple(max(p[k] for p in points) for k in range(3)))


def r_boxes_separated(box0, box1):
    return any(box0[1][k] < box1[0][k] or box1[1][k] < box0[0][k] for k in range(3))


def r_plane(kind, pts, disp):
    """Division plane of the release for one pair (no pre-cull). ``pts``/``disp``: 4 tuples, ``(v, t0, t1, t2)``
    for VT and ``(a0, a1, b0, b1)`` for EE. Returns ``(valid, wide, n, plane, eps)``; ``wide``: gap >= 2 eps."""
    eps = r_sep_eps(pts)
    n, support, gap = (r_vt_separator if kind == "vt" else r_ee_separator)(*pts, eps)
    if gap < 2.0 * eps:  # too close for float32: the port searches again in float64, and that decides
        n, support, gap = (r_vt_separator_exact if kind == "vt" else r_ee_separator_exact)(*pts)
    if gap <= 0.0:
        return False, False, None, None, eps
    if kind == "vt":
        pos_app = max(-_dot(n, disp[0]), 0.0)
        neg_app = max(_dot(n, disp[1]), _dot(n, disp[2]), _dot(n, disp[3]), 0.0)
    else:
        pos_app = max(-_dot(n, disp[0]), -_dot(n, disp[1]), 0.0)
        neg_app = max(_dot(n, disp[2]), _dot(n, disp[3]), 0.0)
    return True, gap >= 2.0 * eps, n, r_division_plane(n, support, gap, pos_app, neg_app, eps), eps


def r_pair(kind, pts, disp, gamma=GAMMA):
    """The release's rules for one pair. Returns ``(tag, fractions, (valid, n, offset))``: the discrete outcome,
    the fraction of each of the four vertices, and the division plane without the pre-cull, with
    ``offset = n . (plane - pts[1])``."""
    valid, wide, n, plane, eps = r_plane(kind, pts, disp)
    plane_info = (valid, n, _dot(n, _sub(plane, pts[1])) if valid else None)
    ones = (1.0,) * 4
    if all(_dot(d, d) == 0.0 for d in disp):
        return ("zero",), ones, plane_info
    if kind == "vt":
        first = r_expand_box(pts[0], pts[0], _len(disp[0]))
        second = r_expand_box(*r_box(pts[1:]), math.sqrt(max(_dot(d, d) for d in disp[1:])))
        sides = (1.0, -1.0, -1.0, -1.0)
    else:
        first = r_expand_box(*r_box(pts[:2]), math.sqrt(max(_dot(d, d) for d in disp[:2])))
        second = r_expand_box(*r_box(pts[2:]), math.sqrt(max(_dot(d, d) for d in disp[2:])))
        sides = (1.0, 1.0, -1.0, -1.0)
    if r_boxes_separated(first, second):
        return ("culled",), ones, plane_info
    if not valid:
        return ("invalid",), ones, plane_info
    fractions = tuple(r_plane_t(p, d, _mul(n, side), plane, gamma, eps)[0] for p, d, side in zip(pts, disp, sides))
    # The tag keeps which vertices are cut, not the branch: the branches meet continuously at s0 = 0.
    return ("valid", wide, *(t < 1.0 for t in fractions)), fractions, plane_info


ROUNDING_LADDER = (0.01, 0.03, 0.1, 0.3, 1.0)
"""Sizes of the simulated float32 rounding, in units of 8 ulps of the largest coordinate (see ``r_rounded``)."""


def r_rounded(kind, pts, disp, rng, level, scale=None):
    """``r_pair`` with float32-sized rounding: every input coordinate, and every closest point and plane
    point the rules compute, moves by up to ``level * 8`` float32 ulps of the largest coordinate of the
    pair (the displacements by as much of the largest displacement). A closest-point direction computed in
    float32 is off by about ``ulp(coordinates) / distance``; a small error can keep the closest-point axis
    where a larger one falls back to another axis, hence the ladder of sizes. ``scale`` replaces the largest
    coordinate when the points are relative to one of them (the positions they come from are not)."""
    ulp = 8.0 * 2.0 ** -24 * level
    if scale is None:
        scale = max(abs(c) for p in pts for c in p)
    scale = max(scale, 1.0e-30)
    dscale = max(max(abs(c) for d in disp for c in d), 1.0e-30)
    moved = {}  # coincident vertices stay coincident, as in float32
    for p in pts:
        if p not in moved:
            moved[p] = tuple(c + rng.uniform(-1, 1) * ulp * scale for c in p)
    jp = [moved[p] for p in pts]
    jd = [tuple(c + rng.uniform(-1, 1) * ulp * dscale if c != 0.0 else 0.0 for c in d) for d in disp]
    ROUNDING.amplitude, ROUNDING.rng = ulp * scale, rng
    ROUNDING.gap_amplitude = ulp * max(abs(c) for p in pts for c in p)  # dot products of the points as given
    try:
        return r_pair(kind, jp, jd)
    finally:
        ROUNDING.amplitude = ROUNDING.gap_amplitude = 0.0


def r_pair_with_spread(kind, pts, disp, rng, scale=None):
    """Reference result and its spread under float32-sized rounding (two runs per ladder level).

    A pair whose discrete outcome changes, or whose normal swings by more than 1e-2, is ill-conditioned:
    float32 may legitimately decide either way. Returns ``(base, fragile, spread_n, spread_offset,
    spread_t)``."""
    base = r_pair(kind, pts, disp)
    spread_n = spread_off = spread_t = 0.0
    fragile = False
    for level in ROUNDING_LADDER:
        for _ in range(2):
            tag, ts, (valid, n, off) = r_rounded(kind, pts, disp, rng, level, scale)
            if tag != base[0] or valid != base[2][0]:
                fragile = True
                continue
            if valid:
                spread_n = max(spread_n, _len(_sub(n, base[2][1])))
                spread_off = max(spread_off, abs(off - base[2][2]))
            spread_t = max(spread_t, max(abs(x - y) for x, y in zip(ts, base[1])))
    return base, fragile or spread_n > 1.0e-2, spread_n, spread_off, spread_t


def r_within_rounding(kind, pts, disp, rng, valid_k, n_k, off_k, t_k, runs=1500, scale=None):
    """Whether the kernel's outputs lie in the range that the float64 rules give under float32-sized rounding
    (``runs`` evaluations with rounding sizes log-uniform between 0.003 and 1 times 8 ulps): its plane
    validity occurs, and its normal, offset and fractions are inside the envelope of the evaluations (with
    a float32 margin)."""
    results = [r_pair(kind, pts, disp)]
    results += [r_rounded(kind, pts, disp, rng, 10.0 ** rng.uniform(-2.5, 0.0), scale) for _ in range(runs)]
    if valid_k not in {r[2][0] for r in results}:
        return False
    ts = np.array([r[1] for r in results])
    if ((t_k < ts.min(0) - 2e-5) | (t_k > ts.max(0) + 2e-5)).any():
        return False
    if valid_k:
        normals = np.array([r[2][1] for r in results if r[2][0]])
        offsets = np.array([r[2][2] for r in results if r[2][0]])
        if scale is None:
            scale = max(abs(c) for p in pts for c in p)
        margin = 1e-8 + 2e-7 * scale
        if ((n_k < normals.min(0) - 2e-5) | (n_k > normals.max(0) + 2e-5)).any():
            return False
        if off_k < offsets.min() - margin or off_k > offsets.max() + margin:
            return False
    return True


def r_apply(origin, displacement, fractions, anchor, radius):
    """The release's ball bound in float64 (numpy). Returns ``(positions, budget, flag, fragile)``.

    ``fragile`` marks vertices whose decisions sit within float32 resolution of a threshold."""
    origin, displacement, anchor = (np.asarray(a, np.float64) for a in (origin, displacement, anchor))
    direction = displacement * np.asarray(fractions, np.float64)[:, None]
    offset = origin - anchor
    a = (direction * direction).sum(1)
    b = 2.0 * (offset * direction).sum(1)
    c = (offset * offset).sum(1) - radius * radius
    end = np.linalg.norm(offset + direction, axis=1)
    cut = (end > radius) & (a > 0.0)
    disc = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.where(b >= 0.0, -2.0 * c / np.maximum(b + disc, 1e-30), (-b + disc) / np.maximum(2.0 * a, 1e-30))
    budget = np.where(cut, np.clip(root, 0.0, 1.0), 1.0)
    positions = origin + direction * budget[:, None]
    distance = np.linalg.norm(positions - anchor, axis=1)
    refresh_radius = radius * (1.0 - 1.0e-6)
    flag = (budget < 1.0) | (distance >= refresh_radius)
    resolution = 8.0 * 2.0 ** -24 * np.maximum(np.abs(np.concatenate((origin, anchor, positions), 1)).max(1), 1e-30)
    resolution += 4.0 * 2.0 ** -24 * radius
    fragile = ((np.abs(end - radius) < 4.0 * resolution)
               | (cut & ((1.0 - budget) * np.sqrt(a) < 4.0 * resolution))
               | (~cut & (np.abs(distance - refresh_radius) < 4.0 * resolution)))
    return positions, budget, flag, fragile


# ==============================================================================================================
# float64 geometry (numpy): distances, brute-force pairs, continuous collision check
# ==============================================================================================================


def _rows_dot(a, b):
    return (a * b).sum(-1)


def point_segment_distance(p, a, b):
    ab = b - a
    l2 = _rows_dot(ab, ab)
    safe = np.where(l2 > 0.0, l2, 1.0)
    t = np.where(l2 > 0.0, np.clip(_rows_dot(p - a, ab) / safe, 0.0, 1.0), 0.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def point_triangle_distance(p, a, b, c):
    """Distance from points to (possibly degenerate) triangles: face projection when inside, else edges."""
    nrm = np.cross(b - a, c - a)
    n2 = _rows_dot(nrm, nrm)
    d = np.minimum(np.minimum(point_segment_distance(p, a, b), point_segment_distance(p, b, c)),
                   point_segment_distance(p, c, a))
    inside = ((_rows_dot(np.cross(b - a, p - a), nrm) >= 0.0) & (_rows_dot(np.cross(c - b, p - b), nrm) >= 0.0)
              & (_rows_dot(np.cross(a - c, p - c), nrm) >= 0.0) & (n2 > 1e-40))
    face = np.abs(_rows_dot(p - a, nrm)) / np.sqrt(np.where(n2 > 0.0, n2, 1.0))
    return np.where(inside, np.minimum(d, face), d)


def segment_distance(a0, a1, b0, b1):
    """Distance between segments: the endpoint-to-segment distances, and the common perpendicular when its
    feet are interior to both."""
    d = np.minimum(np.minimum(point_segment_distance(a0, b0, b1), point_segment_distance(a1, b0, b1)),
                   np.minimum(point_segment_distance(b0, a0, a1), point_segment_distance(b1, a0, a1)))
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    aa, ee, bb = _rows_dot(da, da), _rows_dot(db, db), _rows_dot(da, db)
    cc, ff = _rows_dot(da, r), _rows_dot(db, r)
    den = aa * ee - bb * bb
    ok = den > 1e-14 * aa * ee
    safe = np.where(ok, den, 1.0)
    s = (bb * ff - cc * ee) / safe
    t = (aa * ff - bb * cc) / safe
    ok &= (s > 0.0) & (s < 1.0) & (t > 0.0) & (t < 1.0)
    interior = np.linalg.norm(a0 + s[..., None] * da - b0 - t[..., None] * db, axis=-1)
    return np.where(ok, np.minimum(d, interior), d)


def quad_distance(kind, q):
    """Distance of each pair; ``q`` [..., 4, 3] is ``(v, a, b, c)`` for VT and ``(a0, a1, b0, b1)`` for EE."""
    if kind == "vt":
        return point_triangle_distance(q[..., 0, :], q[..., 1, :], q[..., 2, :], q[..., 3, :])
    return segment_distance(q[..., 0, :], q[..., 1, :], q[..., 2, :], q[..., 3, :])


def all_pairs(faces, edges, vertex_count):
    """Every VT pair with the vertex not on the face and every EE pair without a shared vertex (e1 < e2)."""
    v, f = np.meshgrid(np.arange(vertex_count), np.arange(len(faces)), indexing="ij")
    v, f = v.ravel(), f.ravel()
    keep = (faces[f] != v[:, None]).all(1)
    e1, e2 = np.triu_indices(len(edges), 1)
    shared = ((edges[e1][:, :, None] == edges[e2][:, None, :]).any((1, 2)))
    return (v[keep].astype(np.int32), f[keep].astype(np.int32),
            e1[~shared].astype(np.int32), e2[~shared].astype(np.int32))


def pair_quads(faces, edges, vt, ee):
    """Vertex ids [K, 4] of the VT and EE pairs, in the order used by ``quad_distance``."""
    vt_q = np.concatenate((vt[0][:, None], faces[vt[1]]), 1)
    ee_q = np.concatenate((edges[ee[0]], edges[ee[1]]), 1)
    return vt_q, ee_q


def ccd_min_distance(kind, x0, x1, quads, reach=1.0e-3):
    """Distance of each pair while every vertex moves on the segment from ``x0`` to ``x1`` (float64).

    Two primitives can only touch when their four points are coplanar, i.e. at a root of the cubic
    ``det[q1 - q0, q2 - q0, q3 - q0](tau)``. The roots are bracketed between the critical points of the cubic
    and refined by bisection; the distance is evaluated at every root, every critical point, both ends and
    17 uniform samples. A contact at any time gives zero (exactly, up to float64). Otherwise the value is the
    smallest distance seen at those times. Pairs whose swept boxes stay more than ``reach`` apart get the
    box separation instead, a lower bound of their distance.
    """
    if len(quads) == 0:
        return np.zeros(0)
    p = x0[quads]
    d = x1[quads] - p
    lo = np.minimum(p, p + d)
    hi = np.maximum(p, p + d)
    first, second = (slice(0, 1), slice(1, 4)) if kind == "vt" else (slice(0, 2), slice(2, 4))
    separation = np.maximum(lo[:, first].min(1) - hi[:, second].max(1), lo[:, second].min(1) - hi[:, first].max(1))
    separation = separation.max(1)
    near = separation <= reach
    result = np.maximum(separation, 0.0)
    if not near.any():
        return result
    p, d = p[near], d[near]
    a0, a1 = p[:, 1] - p[:, 0], d[:, 1] - d[:, 0]
    b0, b1 = p[:, 2] - p[:, 0], d[:, 2] - d[:, 0]
    c0, c1 = p[:, 3] - p[:, 0], d[:, 3] - d[:, 0]
    bc0, bc1, bc2 = np.cross(b0, c0), np.cross(b0, c1) + np.cross(b1, c0), np.cross(b1, c1)
    k0 = _rows_dot(a0, bc0)
    k1 = _rows_dot(a1, bc0) + _rows_dot(a0, bc1)
    k2 = _rows_dot(a0, bc2) + _rows_dot(a1, bc1)
    k3 = _rows_dot(a1, bc2)

    def cubic(tau):
        return ((k3 * tau + k2) * tau + k1) * tau + k0

    # Critical points: 3 k3 t^2 + 2 k2 t + k1 = 0.
    qa, qb, qc = 3.0 * k3, 2.0 * k2, k1
    crit = np.full((len(p), 2), np.nan)
    disc = qb * qb - 4.0 * qa * qc
    quad = (np.abs(qa) > 1e-300) & (disc >= 0.0)
    sq = np.sqrt(np.where(quad, disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        qq = -0.5 * (qb + np.copysign(sq, qb))
        crit[quad, 0] = (qq / qa)[quad]
        crit[quad, 1] = (qc / qq)[quad]
        lin = (np.abs(qa) <= 1e-300) & (np.abs(qb) > 1e-300)
        crit[lin, 0] = (-qc / qb)[lin]
    crit = np.where((crit > 0.0) & (crit < 1.0), crit, 1.0)
    knots = np.sort(np.concatenate((np.zeros((len(p), 1)), crit, np.ones((len(p), 1))), 1), 1)
    # Bisection on each monotone piece [knot_k, knot_k+1] that brackets a sign change.
    roots = []
    for k in range(3):
        lo_t, hi_t = knots[:, k].copy(), knots[:, k + 1].copy()
        flo, fhi = cubic(lo_t), cubic(hi_t)
        bracket = flo * fhi <= 0.0
        for _ in range(64):
            mid = 0.5 * (lo_t + hi_t)
            fm = cubic(mid)
            go_right = np.sign(fm) == np.sign(flo)
            lo_t = np.where(go_right, mid, lo_t)
            flo = np.where(go_right, fm, flo)
            hi_t = np.where(go_right, hi_t, mid)
        roots.append(np.where(bracket, 0.5 * (lo_t + hi_t), 0.0))
    knots = np.concatenate((knots, np.stack(roots, 1)), 1)
    samples = np.broadcast_to(np.linspace(0.0, 1.0, 17), (len(p), 17))
    times = np.concatenate((knots, samples), 1)
    q = p[:, None] + times[:, :, None, None] * d[:, None]
    result[near] = quad_distance(kind, q).min(1)
    return result


# ==============================================================================================================
# Meshes and helpers
# ==============================================================================================================


def stacked_sheets(rng, count=3, size=7, spacing=0.01, gap=0.004, noise=0.0008):
    meshes = []
    for k in range(count):
        p, t = grid_mesh(size, size, spacing, origin=(0.3 * spacing * k, gap * k, 0.2 * spacing * k))
        p = p.astype(np.float64)
        p[:, 1] += rng.uniform(-noise, noise, len(p))
        meshes.append((p, t))
    p, t = merge_meshes(meshes)
    return p.astype(np.float32), t


def accordion(rng, layers=2, columns=6, rows=5, spacing=0.01, gap=0.003, noise=0.0005):
    """A strip folded ``layers - 1`` times like an accordion, layers ``gap`` apart, as one connected sheet."""
    num_x = layers * columns
    p, t = grid_mesh(num_x, rows, spacing)
    p = p.astype(np.float64)
    k = np.arange(len(p)) % num_x
    layer, c = k // columns, k % columns
    x = np.where(layer % 2 == 0, c, columns - 1 - c) * spacing
    p[:, 0] = x
    p[:, 1] = layer * gap + rng.uniform(-noise, noise, len(p))
    return p.astype(np.float32), t


def crumpled_sheet(rng, size=9, spacing=0.01, amplitude=0.012):
    """A height field ``y = f(x, z)``: a graph, hence free of self-intersection, with steep folds."""
    p, t = grid_mesh(size, size, spacing)
    p = p.astype(np.float64)
    for _ in range(4):
        k = rng.normal(0.0, 250.0, 2)
        p[:, 1] += amplitude * 0.5 * np.sin(k[0] * p[:, 0] + k[1] * p[:, 2] + rng.uniform(0, 6.3))
    return p.astype(np.float32), t


def triangle_soup(rng, cells=(4, 3, 4), cell=0.012, margin=1.0e-4):
    """One random triangle in each cell of a grid, inside the cell shrunk by ``margin``: no two intersect."""
    points = []
    for i in range(cells[0]):
        for j in range(cells[1]):
            for k in range(cells[2]):
                lo = np.array((i, j, k)) * cell + margin
                while True:
                    tri = lo + rng.uniform(0.0, cell - 2.0 * margin, (3, 3))
                    if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) > 1e-5:
                        break
                points.append(tri)
    p = np.concatenate(points)
    t = np.arange(len(p), dtype=np.int32).reshape(-1, 3)
    return p.astype(np.float32), t


def pairs_on_device(vt_vertex, vt_face, ee_first, ee_second, counts=None, capacity=None):
    """A pair list as the broadphase stores it (capacity at least 1 so that the arrays exist)."""
    vt_cap = max(1, len(vt_vertex) if capacity is None else capacity[0])
    ee_cap = max(1, len(ee_first) if capacity is None else capacity[1])
    vv = np.zeros(vt_cap, np.int32)
    vf = np.zeros(vt_cap, np.int32)
    ea = np.zeros(ee_cap, np.int32)
    eb = np.zeros(ee_cap, np.int32)
    vv[:len(vt_vertex)], vf[:len(vt_face)] = vt_vertex, vt_face
    ea[:len(ee_first)], eb[:len(ee_second)] = ee_first, ee_second
    if counts is None:
        counts = (len(vt_vertex), len(ee_first))
    return SimpleNamespace(vt_vertex=wp.array(vv, dtype=wp.int32), vt_face=wp.array(vf, dtype=wp.int32),
                           ee_first=wp.array(ea, dtype=wp.int32), ee_second=wp.array(eb, dtype=wp.int32),
                           pair_counts=wp.array(np.asarray(counts, np.int32), dtype=wp.int32))


def vec3_array(x):
    return wp.array(np.ascontiguousarray(x, dtype=np.float32), dtype=wp.vec3)


def launch_pairs(kind, size, origin, displacement, primitives, first, second, pair_counts, fractions):
    """The truncation of a pair list by the real kernels: the float32 pass, then the float64 pass of the pairs
    it left (``dat.launch_truncate_vt``, ``dat.launch_truncate_ee``)."""
    launch = dat.launch_truncate_vt if kind == "vt" else dat.launch_truncate_ee
    close = dat.close_list(size)
    launch(size, origin, displacement, primitives, first, second, pair_counts, GAMMA, fractions, close)
    assert close.numpy()[0] == 0, "the float64 pass left its list filled"


# ==============================================================================================================
# Test kernels exposing the per-pair functions
# ==============================================================================================================


@wp.kernel
def _separator_kernel(points: wp.array2d[wp.vec3], is_vt: int, normal: wp.array[wp.vec3],
                      support: wp.array[wp.vec3], gap: wp.array[float]):
    k = wp.tid()
    p0, p1, p2, p3 = points[k, 0], points[k, 1], points[k, 2], points[k, 3]
    eps = separation_eps(coordinate_scale4(p0, p1, p2, p3))
    if is_vt != 0:
        n, s, g = dat.vt_separator(p0, p1, p2, p3, eps)
    else:
        n, s, g = dat.ee_separator(p0, p1, p2, p3, eps)
    normal[k] = n
    support[k] = s
    gap[k] = g


@wp.kernel
def _plane_kernel(points: wp.array2d[wp.vec3], disp: wp.array2d[wp.vec3], is_vt: int,
                  valid: wp.array[wp.int32], normal: wp.array[wp.vec3], offset: wp.array[float]):
    k = wp.tid()
    p0, p1, p2, p3 = points[k, 0], points[k, 1], points[k, 2], points[k, 3]
    d0, d1, d2, d3 = disp[k, 0], disp[k, 1], disp[k, 2], disp[k, 3]
    exact_n = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    exact_plane = exact_n
    if is_vt != 0:
        kind, n, plane, eps = dat.vt_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
        if kind == dat.PLANE_CLOSE:
            kind, n, plane, exact_n, exact_plane, eps = dat.vt_division_plane_close(p0, d0, p1, d1, p2, d2, p3, d3)
    else:
        kind, n, plane, eps = dat.ee_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
        if kind == dat.PLANE_CLOSE:
            kind, n, plane, exact_n, exact_plane, eps = dat.ee_division_plane_close(p0, d0, p1, d1, p2, d2, p3, d3)
    valid[k] = kind  # dat.PLANE_NONE (0), PLANE_SINGLE (float32 certified 2 eps or more) or PLANE_DOUBLE
    normal[k] = n
    offset[k] = wp.dot(n, plane - p1)
    if kind == dat.PLANE_DOUBLE:
        normal[k] = dat._single(exact_n)
        offset[k] = wp.float32(wp.dot(exact_n, exact_plane - dat._double(p1)))


@wp.kernel
def _plane_t_kernel(v: wp.array[wp.vec3], dv: wp.array[wp.vec3], n: wp.array[wp.vec3], d: wp.array[wp.vec3],
                    gamma: float, min_dist: float, out: wp.array[float]):
    k = wp.tid()
    out[k] = dat.plane_truncation_t(v[k], dv[k], n[k], d[k], gamma, min_dist)


@wp.kernel
def _division_kernel(gap: wp.array[float], approach: wp.array[wp.vec2], eps: float, height: wp.array[float],
                     ratio: wp.array[float]):
    k = wp.tid()
    plane, r = dat.division_plane(wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0), gap[k], approach[k][0], approach[k][1], eps)
    height[k] = plane[1]
    ratio[k] = r


def run_separators(kind, quads):
    quads = np.asarray(quads, np.float32)
    pts = wp.array(quads, dtype=wp.vec3)
    n = wp.zeros(len(quads), dtype=wp.vec3)
    s = wp.zeros(len(quads), dtype=wp.vec3)
    g = wp.zeros(len(quads), dtype=wp.float32)
    wp.launch(_separator_kernel, len(quads), inputs=[pts, 1 if kind == "vt" else 0], outputs=[n, s, g])
    return n.numpy().astype(np.float64), s.numpy().astype(np.float64), g.numpy().astype(np.float64)


def certified_gap(kind, quad, n):
    """Independent check of a separator: ``min n.p`` over the positive primitive minus ``max n.q`` over the
    negative one (float64), with ``n`` renormalised."""
    q = np.asarray(quad, np.float64)
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n)
    pos, neg = (q[:1], q[1:]) if kind == "vt" else (q[:2], q[2:])
    return (pos @ n).min() - (neg @ n).max()


# ==============================================================================================================
# Tests
# ==============================================================================================================


def test_separators_hand_built():
    """Separators on hand-built VT and EE cases, against expected normals and gaps and an independent
    float64 certification of every returned plane."""
    L = 0.02
    a, b, c = (0.0, 0.0, 0.0), (L, 0.0, 0.0), (0.0, 0.0, L)
    up = (0.0, 1.0, 0.0)

    def unit(x):
        x = np.asarray(x, np.float64)
        return x / np.linalg.norm(x)

    # (name, quad, expected: None = no certified separator, or (normal, gap); normal None = any)
    vt_cases = [
        ("above interior", [(0.005, 0.003, 0.005), a, b, c], (up, 0.003)),
        ("below interior", [(0.005, -0.002, 0.005), a, b, c], ((0, -1, 0), 0.002)),
        ("above edge region", [(0.01, 0.002, -0.004), a, b, c], (unit((0, 0.002, -0.004)), math.hypot(0.002, 0.004))),
        ("corner region", [(-0.003, 0.001, -0.002), a, b, c], (unit((-0.003, 0.001, -0.002)), math.sqrt(1.4e-5))),
        ("coplanar outside hypotenuse", [(0.02, 0.0, 0.02), a, b, c], (unit((1, 0, 1)), 0.01 * math.sqrt(2.0))),
        ("coplanar outside edge", [(0.01, 0.0, -0.003), a, b, c], ((0, 0, -1), 0.003)),
        ("coplanar inside (touching)", [(0.005, 0.0, 0.005), a, b, c], None),
        ("on a corner (touching)", [a, a, b, c], None),
        ("on an edge (touching)", [(0.01, 0.0, 0.0), a, b, c], None),
        ("below 2 eps above interior", [(0.005, 1.5e-6, 0.005), a, b, c], (up, 1.5e-6)),
        ("below 2 eps beside edge", [(0.01, 0.0, -1.2e-6), a, b, c], ((0, 0, -1), 1.2e-6)),
        ("collinear triangle", [(0.01, 0.003, 0.0), a, b, (2 * L, 0.0, 0.0)], (up, 0.003)),
        ("collinear triangle, below 2 eps", [(0.01, 1.5e-6, 0.0), a, b, (2 * L, 0.0, 0.0)], (up, 1.5e-6)),
        ("point triangle", [(0.001, 0.002, 0.002), a, a, a], (unit((0.001, 0.002, 0.002)), 0.003)),
        ("point triangle, touching", [a, a, a, a], None),
        ("far coordinates", [(3.005, 2.003, -2.995), (3.0, 2.0, -3.0), (3.02, 2.0, -3.0), (3.0, 2.0, -2.98)],
         (up, None)),
    ]
    x0, x1 = (-0.01, 0.0, 0.0), (0.01, 0.0, 0.0)
    z0, z1 = (0.0, 0.0, -0.01), (0.0, 0.0, 0.01)
    lift = lambda p, h: (p[0], p[1] + h, p[2])  # noqa: E731
    ee_cases = [
        ("crossed", [lift(x0, 0.002), lift(x1, 0.002), z0, z1], (up, 0.002)),
        ("crossed, a below", [lift(x0, -0.002), lift(x1, -0.002), z0, z1], ((0, -1, 0), 0.002)),
        ("parallel above", [lift(x0, 0.002), lift(x1, 0.002), x0, x1], (up, 0.002)),
        ("parallel beside", [(-0.01, 0.002, 0.003), (0.01, 0.002, 0.003), x0, x1],
         (unit((0, 0.002, 0.003)), math.hypot(0.002, 0.003))),
        ("collinear apart", [(0.01, 0.0, 0.0), (0.02, 0.0, 0.0), (-0.01, 0.0, 0.0), (0.0, 0.0, 0.0)],
         ((1, 0, 0), 0.01)),
        ("collinear overlapping (touching)", [(0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (-0.01, 0.0, 0.0),
                                              (0.01, 0.0, 0.0)], None),
        ("crossing (touching)", [x0, x1, z0, z1], None),
        ("T junction (touching)", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.01), x0, x1], None),
        ("end to end, skew", [(0.0, 0.001, 0.0), (0.0, 0.01, 0.0), x1, (0.02, 0.0, 0.0)],
         (unit((-0.01, 0.001, 0.0)), math.hypot(0.01, 0.001))),
        ("crossed, below 2 eps", [lift(x0, 1.2e-6), lift(x1, 1.2e-6), z0, z1], (up, 1.2e-6)),
        ("parallel, below 2 eps", [lift(x0, 1.2e-6), lift(x1, 1.2e-6), x0, x1], (up, 1.2e-6)),
        ("point edge", [(0.0, 0.002, 0.0), (0.0, 0.002, 0.0), x0, x1], (up, 0.002)),
        ("two points", [(0.0, 0.003, 0.0), (0.0, 0.003, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], (up, 0.003)),
        ("two points, touching", [(0.0, 0.0, 0.0)] * 4, None),
    ]
    failures = []
    for kind, cases in (("vt", vt_cases), ("ee", ee_cases)):
        normals, _supports, gaps = run_separators(kind, [q for _, q, _ in cases])
        for (name, quad, expected), n, g in zip(cases, normals, gaps):
            if expected is None:
                if g > 0.0:
                    failures.append(f"{kind} {name}: gap {g:.3g} > 0 for touching primitives")
                continue
            if g <= 0.0:
                failures.append(f"{kind} {name}: no separator")
                continue
            check = certified_gap(kind, quad, n)
            if not check > 0.0 or abs(check - g) > 1e-7 + 1e-5 * g:
                failures.append(f"{kind} {name}: float64 gap {check:.6g} vs kernel {g:.6g}")
            exp_n, exp_g = expected
            if exp_n is not None and np.linalg.norm(n - unit(exp_n)) > 1e-4:
                failures.append(f"{kind} {name}: normal {n} vs {unit(exp_n)}")
            if exp_g is not None and abs(g - exp_g) > 2e-8 + 1e-5 * exp_g:
                failures.append(f"{kind} {name}: gap {g:.8g} vs {exp_g:.8g}")
    assert not failures, "; ".join(failures)
    _note(f"{len(vt_cases)} VT and {len(ee_cases)} EE cases")


def random_pair_inputs(rng, kind, count):
    """Random pairs at distances from 0 to 3 cm, at three coordinate scales, with degenerate primitives
    and random displacements (zero, approaching, separating, tangential, large)."""
    quads, disps = [], []
    for _ in range(count):
        regime = rng.random()
        if regime < 0.5:
            centre, size, dist = rng.uniform(-0.05, 0.05, 3), 10 ** rng.uniform(-2.5, -1.5), 10 ** rng.uniform(-6.3, -1.5)
        elif regime < 0.75:  # the demo's coordinates: float32 resolves the closest-point axis only far enough
            centre, size, dist = rng.uniform(-3.0, 3.0, 3), 10 ** rng.uniform(-2.5, -1.5), 10 ** rng.uniform(-3.7, -1.5)
        else:  # tiny primitives near the origin: separations around 2 eps, where the fallback axes are used
            centre, size, dist = rng.uniform(-1e-4, 1e-4, 3), 10 ** rng.uniform(-5.0, -3.5), rng.uniform(0.0, 4e-6)
        prim = centre + size * rng.normal(size=(3, 3))
        shape = rng.random()
        if shape < 0.05:  # collinear triangle / parallel edges
            prim[2] = prim[0] + rng.uniform(-1, 2) * (prim[1] - prim[0])
        elif shape < 0.08:  # a point
            prim[1] = prim[0]
        if kind == "vt":
            tri = prim
            probe = centre + size * rng.normal(size=3)
            closest = np.asarray(r_triangle_closest(*map(tuple, tri), tuple(probe)))
            direction = probe - closest
            if np.linalg.norm(direction) == 0.0:
                continue
            v = closest + direction / np.linalg.norm(direction) * dist
            quad = np.vstack((v, tri))
        else:
            ea = prim[:2]
            eb = centre + size * rng.normal(size=(2, 3))
            if shape < 0.05:
                eb = ea + size * rng.normal(size=3)  # parallel
            s, t = r_closest_edge_edge(*map(tuple, ea), *map(tuple, eb), 1e-18)
            ca, cb = ea[0] + s * (ea[1] - ea[0]), eb[0] + t * (eb[1] - eb[0])
            link = ca - cb
            if np.linalg.norm(link) == 0.0:
                continue
            eb = eb + link - link / np.linalg.norm(link) * dist  # move b along the link to the distance
            quad = np.vstack((ea, eb))
        motion = rng.random()
        mag = 10 ** rng.uniform(-5.0, -1.3) if regime < 0.75 else 10 ** rng.uniform(-7.0, -4.5)
        disp = rng.normal(size=(4, 3)) * mag
        if motion < 0.3:  # approaching along the link
            link = quad[0] - (quad[1:].mean(0) if kind == "vt" else quad[2:].mean(0))
            link /= max(np.linalg.norm(link), 1e-30)
            sides = (1, -1, -1, -1) if kind == "vt" else (1, 1, -1, -1)
            disp = -np.outer(sides, link) * mag * rng.uniform(0.2, 3.0, (4, 1)) + 0.3 * disp
        elif motion < 0.4:  # some vertices still
            disp[rng.random(4) < 0.5] = 0.0
        elif motion < 0.45:
            disp[:] = 0.0
        quads.append(quad)
        disps.append(disp)
    return np.asarray(quads, np.float32), np.asarray(disps, np.float32)


def _differential(kind, count, seed):
    """Division planes (normal, offset, validity) and fractions of the Warp code against the float64 rules.

    A pair matches tightly when its values agree within the spread that float32-sized rounding gives the
    reference. Otherwise (ill-conditioned pairs, or float32 keeping another axis) the Warp values must lie in
    the envelope of 200 (then, failing that, 1500) reference evaluations under float32-sized rounding.
    """
    rng = np.random.default_rng(seed)
    quads, disps = random_pair_inputs(rng, kind, count)
    k = len(quads)
    # Division planes from the Warp functions.
    valid = wp.zeros(k, dtype=wp.int32)
    normal = wp.zeros(k, dtype=wp.vec3)
    offset = wp.zeros(k, dtype=wp.float32)
    wp.launch(_plane_kernel, k, inputs=[wp.array(quads, dtype=wp.vec3), wp.array(disps, dtype=wp.vec3),
                                        1 if kind == "vt" else 0], outputs=[valid, normal, offset])
    valid, normal, offset = valid.numpy() != 0, normal.numpy().astype(np.float64), offset.numpy().astype(np.float64)
    # Fractions from the real truncation kernel, each pair on its own four vertices.
    origin = vec3_array(quads.reshape(-1, 3))
    displacement = vec3_array(disps.reshape(-1, 3))
    fractions = wp.ones(4 * k, dtype=wp.float32)
    ids = np.arange(4 * k, dtype=np.int32).reshape(k, 4)
    if kind == "vt":
        faces = wp.array(np.ascontiguousarray(ids[:, 1:]), dtype=wp.int32)
        pairs = pairs_on_device(ids[:, 0], np.arange(k, dtype=np.int32), [], [])
        launch_pairs("vt", k, origin, displacement, faces, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts,
                     fractions)
    else:
        edges = wp.array(ids.reshape(-1, 2), dtype=wp.int32)
        pairs = pairs_on_device([], [], np.arange(0, 2 * k, 2, dtype=np.int32), np.arange(1, 2 * k, 2, dtype=np.int32))
        launch_pairs("ee", k, origin, displacement, edges, pairs.ee_first, pairs.ee_second, pairs.pair_counts,
                     fractions)
    fractions = fractions.numpy().reshape(k, 4).astype(np.float64)

    stats = {"zero": 0, "culled": 0, "invalid": 0, "valid": 0, "fallback": 0, "cut": 0, "ill-conditioned": 0,
             "tight match": 0, "rounding envelope": 0}
    failures = []
    for i in range(k):
        # The kernels search the separator in coordinates relative to the first vertex of the pair (float32
        # differences): the reference gets the same points. Everything it returns is invariant by translation.
        # The rounding keeps the size it has at the positions themselves, where the plane is applied.
        pts = [tuple(map(float, p)) for p in (quads[i] - quads[i][0]).astype(np.float32)]
        dsp = [tuple(map(float, d)) for d in disps[i]]
        scale = float(np.abs(quads[i]).max())
        (tag, ts, (pvalid, n, off)), fragile, sp_n, sp_off, sp_t = r_pair_with_spread(kind, pts, dsp, rng, scale)
        close = not fragile and valid[i] == int(pvalid)
        if close and pvalid:
            close = (np.linalg.norm(normal[i] - np.asarray(n)) <= max(2e-5, 4.0 * sp_n)
                     and abs(offset[i] - off) <= max(1e-8 + 2e-7 * scale, 4.0 * sp_off))
        close = close and bool((np.abs(fractions[i] - np.asarray(ts)) <= max(2e-5, 4.0 * sp_t)).all())
        if fragile:
            stats["ill-conditioned"] += 1
        else:
            stats[tag[0]] += 1
            if tag[0] == "valid":
                stats["fallback"] += int(not tag[1])
                stats["cut"] += sum(1 for t in ts if t < 1.0)
        if close:
            stats["tight match"] += 1
            continue
        if any(r_within_rounding(kind, pts, dsp, rng, bool(valid[i]), normal[i], offset[i], fractions[i], runs,
                                 scale) for runs in (200, 1500)):
            stats["rounding envelope"] += 1
            continue
        failures.append(f"{kind} pair {i} {tag}: plane {valid[i]} {normal[i]} {offset[i]:.9g} vs {pvalid} {n} {off}; "
                        f"fractions {fractions[i]} vs {ts}")
    assert not failures, f"{len(failures)} mismatches: " + "; ".join(failures[:4])
    # Ill-conditioned pairs (an outcome that float32-sized rounding flips) are checked against the envelope
    # only; every other pair must match tightly, but for a few where float32 picks another axis.
    assert stats["ill-conditioned"] < 0.2 * k, f"too many ill-conditioned pairs: {stats}"
    assert stats["rounding envelope"] - stats["ill-conditioned"] <= 0.005 * k, stats
    assert stats["fallback"] > 0.02 * k and stats["cut"] > 0.1 * k and stats["culled"] > 0.02 * k, stats
    return stats


def test_differential_vt():
    """Planes and fractions of the Warp code against the float64 reference on random VT pairs."""
    stats = _differential("vt", 3000, 1)
    _note(", ".join(f"{key} {value}" for key, value in stats.items()))


def test_differential_ee():
    """Planes and fractions of the Warp code against the float64 reference on random EE pairs."""
    stats = _differential("ee", 3000, 2)
    _note(", ".join(f"{key} {value}" for key, value in stats.items()))


def test_shared_vertices_min():
    """Fractions on a mesh where vertices belong to many pairs: each vertex keeps the minimum over its pairs."""
    rng = np.random.default_rng(3)
    positions, faces = triangle_soup(rng, cells=(3, 2, 3), cell=0.01, margin=2e-4)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    disp = (rng.normal(size=positions.shape) * 0.004).astype(np.float32)
    disp[rng.random(len(disp)) < 0.1] = 0.0
    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    origin = vec3_array(positions)
    wp.copy(solver.displacement, vec3_array(disp))
    solver.begin_from_displacement()
    solver.truncate(origin, pairs.vt_vertex, pairs.vt_face, pairs.ee_first, pairs.ee_second, pairs.pair_counts)
    got = solver.fractions.numpy().astype(np.float64)

    expected = np.ones(model.vertex_count)
    spoiled = np.zeros(model.vertex_count, bool)
    tolerance = np.full(model.vertex_count, 2e-5)
    vt_q, ee_q = pair_quads(model.faces, model.edges, (vt_v, vt_f), (ee_a, ee_b))
    for kind, quads in (("vt", vt_q), ("ee", ee_q)):
        for q in quads:
            pts = [tuple(map(float, positions[j])) for j in q]
            dsp = [tuple(map(float, disp[j])) for j in q]
            (_tag, ts, _plane), fragile, _sn, _so, sp_t = r_pair_with_spread(kind, pts, dsp, rng)
            if fragile:
                spoiled[q] = True
                continue
            for j, t in zip(q, ts):
                if t < expected[j]:
                    expected[j] = t
                tolerance[j] = max(tolerance[j], 4.0 * sp_t)
    ok = ~spoiled
    err = np.abs(got - expected)[ok]
    assert (err <= tolerance[ok]).all(), f"max error {err.max():.3g}"
    assert spoiled.sum() < 0.05 * len(spoiled)
    _note(f"{len(vt_v)} VT + {len(ee_a)} EE pairs on {model.vertex_count} vertices, "
          f"{int((expected < 1).sum())} truncated, max error {err.max():.2g}")


def test_fractions_stay_one():
    """No truncation for vertices without pairs, for separating, tangential and zero motion."""
    L = 0.02
    tri = np.array([(0, 0, 0), (L, 0, 0), (0, 0, L)], np.float64)
    above = np.array([0.005, 0.003, 0.005])
    rest = np.vstack((above, tri, [(0.1, 0.1, 0.1)]))  # vertex 4 has no pair
    edges_quad = np.array([(-0.01, 0.002, 0.004), (0.01, 0.002, 0.004), (0.004, 0, -0.01), (0.004, 0, 0.01)])
    cases = {
        "vertex leaves, face still": [(0, 0.01, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
        "face leaves": [(0, 0, 0), (0, -0.05, 0), (0, -0.04, 0), (0, -0.06, 0)],
        "both leave": [(0.01, 0.02, 0), (0, -0.05, 0.01), (0, -0.04, 0), (0, -0.06, 0)],
        "tangential": [(0.02, 0, -0.03), (0.01, 0, 0.01), (-0.02, 0, 0), (0, 0, 0.05)],
        "still": [(0, 0, 0)] * 4,
    }
    for name, motion in cases.items():
        disp = np.vstack((np.asarray(motion, np.float64), [(1.0, -2.0, 3.0)]))
        origin = vec3_array(rest)
        displacement = vec3_array(disp)
        fractions = wp.ones(5, dtype=wp.float32)
        pairs = pairs_on_device([0], [0], [], [])
        faces = wp.array(np.array([[1, 2, 3]], np.int32), dtype=wp.int32)
        launch_pairs("vt", 1, origin, displacement, faces, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts,
                     fractions)
        f = fractions.numpy()
        assert (f == 1.0).all(), f"VT {name}: {f}"
        # The same motions for an EE pair (edge a above edge b): a takes the vertex motion, b the face's.
        ee_disp = np.array([motion[0], motion[0], motion[1], motion[2]], np.float64)
        fractions = wp.ones(4, dtype=wp.float32)
        pairs = pairs_on_device([], [], [0], [1])
        edges = wp.array(np.array([[0, 1], [2, 3]], np.int32), dtype=wp.int32)
        launch_pairs("ee", 1, vec3_array(edges_quad), vec3_array(ee_disp), edges, pairs.ee_first, pairs.ee_second,
                     pairs.pair_counts, fractions)
        f = fractions.numpy()
        assert (f == 1.0).all(), f"EE {name}: {f}"
    # The same VT pair approaching is truncated, as a control.
    fractions = wp.ones(5, dtype=wp.float32)
    pairs = pairs_on_device([0], [0], [], [])
    disp = np.vstack(([(0, -0.01, 0)], np.zeros((4, 3))))
    launch_pairs("vt", 1, vec3_array(rest), vec3_array(disp),
                 wp.array(np.array([[1, 2, 3]], np.int32), dtype=wp.int32), pairs.vt_vertex, pairs.vt_face,
                 pairs.pair_counts, fractions)
    f = fractions.numpy()
    assert f[0] < 0.3 and (f[1:] == 1.0).all(), f
    _note(f"{len(cases)} motions x (VT, EE), control fraction {f[0]:.4f}")


def test_rules_at_thresholds():
    """``plane_truncation_t`` and ``division_plane`` exactly on their thresholds (inputs exact in float32):
    the edge of the ``eps`` band, motion inside the band, reaching the band exactly, ``gap = 2 eps``, and the
    ``max(5 %, eps / gap)`` clamp of the share, against the float64 rules."""
    E = 2.0 ** -20  # eps, exact in float32
    up = (0.0, 1.0, 0.0)
    cases = [  # (name, vertex height above the plane, displacement)
        ("band edge, approaching", E, (0.0, -E, 0.0)),
        ("band edge, sliding", E, (2.0 ** -7, 0.0, 0.0)),
        ("band edge, leaving", E, (0.0, E, 0.0)),
        ("inside the band, still", 0.5 * E, (0.0, 0.0, 0.0)),
        ("inside the band, sliding", 0.5 * E, (2.0 ** -7, 0.0, -2.0 ** -6)),
        ("inside the band, approaching by 2^-40", 0.5 * E, (0.0, -2.0 ** -40, 0.0)),
        ("inside the band, leaving by 2^-40", 0.5 * E, (0.0, 2.0 ** -40, 0.0)),
        ("wrong side, going farther", -E, (0.0, -2.0 ** -7, 0.0)),
        ("wrong side, coming back", -E, (0.0, 2.0 ** -7, 0.0)),
        ("reaches the band exactly", 3.0 * E, (2.0 ** -9, -2.0 * E, 0.0)),
        ("crosses the band", 3.0 * E, (0.0, -4.0 * E, 0.0)),
        ("crosses the band by 2^-40", 3.0 * E, (0.0, -2.0 * E - 2.0 ** -40, 0.0)),
        ("far, approaching", 2.0 ** -7, (0.0, -2.0 ** -6, 0.0)),
    ]
    v = np.array([(0.0, h, 0.0) for _, h, _ in cases], np.float32)
    dv = np.array([d for _, _, d in cases], np.float32)
    assert (v.astype(np.float64)[:, 1] == [h for _, h, _ in cases]).all() and (dv == np.array([d for *_, d in cases])).all()
    out = wp.zeros(len(cases), dtype=wp.float32)
    k = len(cases)
    wp.launch(_plane_t_kernel, k, inputs=[vec3_array(v), vec3_array(dv), vec3_array(np.tile(up, (k, 1))),
                                          vec3_array(np.zeros((k, 3))), GAMMA, E], outputs=[out])
    got = out.numpy().astype(np.float64)
    failures = []
    for (name, h, d), t in zip(cases, got):
        ref, branch = r_plane_t((0.0, h, 0.0), d, up, ZERO, GAMMA, E)
        if (branch == 3 and abs(t - ref) > 1e-6) or (branch != 3 and t != ref):
            failures.append(f"{name}: {t} vs {ref}")
    expected = {"band edge, sliding": 1.0, "inside the band, sliding": 1.0, "inside the band, approaching by 2^-40": 0.0,
                "reaches the band exactly": 1.0, "crosses the band": 0.5 * GAMMA, "wrong side, going farther": 0.0}
    for (name, _, _), t in zip(cases, got):
        if name in expected and abs(t - expected[name]) > 1e-7:
            failures.append(f"{name}: {t} vs {expected[name]}")

    # Division plane: (gap, positive-side approach, negative-side approach) -> share of the gap below the plane.
    below_2eps = float(np.nextafter(np.float32(2.0 * E), np.float32(0.0)))
    plane_cases = [(2.0 * E, 1.0, 3.0), (below_2eps, 1.0, 3.0), (4.0 * E, 1.0, 3.0), (4.0 * E, 0.0, 1.0),
                   (4.0 * E, 1.0, 0.0), (40.0 * E, 0.0, 1.0), (40.0 * E, 1.0, 0.0), (40.0 * E, 0.0, 0.0),
                   (40.0 * E, 3.0, 1.0), (1.0e-3, 2.0, 2.0)]
    gap = wp.array(np.array([c[0] for c in plane_cases], np.float32), dtype=wp.float32)
    approach = wp.array(np.array([c[1:] for c in plane_cases], np.float32), dtype=wp.vec2)
    height, ratio = wp.zeros(len(plane_cases), dtype=wp.float32), wp.zeros(len(plane_cases), dtype=wp.float32)
    wp.launch(_division_kernel, len(plane_cases), inputs=[gap, approach, E], outputs=[height, ratio])
    for (g, pa, na), h, r in zip(plane_cases, height.numpy(), ratio.numpy()):
        ref = 0.5
        if g >= 2.0 * E:
            ref = na / (pa + na) if pa + na > 0.0 else 0.5
            lo = max(0.05, E / g)
            ref = _clamp(ref, lo, 1.0 - lo)
        ref_h = r_division_plane(up, ZERO, g, pa, na, E)[1]
        if abs(r - ref) > 1e-7 or abs(h - ref_h) > 1e-7 * g:
            failures.append(f"division plane gap {g:.9g} approach ({pa}, {na}): ratio {r} vs {ref}, height {h} vs {ref_h}")
    assert [round(float(r), 6) for r in ratio.numpy()] == [0.5, 0.5, 0.75, 0.75, 0.25, 0.95, 0.05, 0.5, 0.25, 0.5], \
        ratio.numpy()

    # Whole pairs through the truncation kernels, with every intermediate value exact in float32: a vertex right
    # above a triangle corner, and two crossed axis-aligned edges, 2^-18 m apart (just above 2 eps), closing at
    # equal speeds. Near the origin eps is 1e-6; around x = 3 it is 4 * 2^-23 * 3.015625 (the eps of the
    # coordinates): the fractions differ, as the release's coordinate-scaled eps requires.
    h, w = 2.0 ** -18, 2.0 ** -6
    pair_fractions = []
    for x0, y0, z0 in ((0.5, 0.25, -0.5), (3.0, 2.75, -2.5)):
        vt = [(x0, y0 + h, z0), (x0, y0, z0), (x0 + w, y0, z0), (x0, y0, z0 + w)]
        ee = [(x0 - w, y0 + h, z0), (x0 + w, y0 + h, z0), (x0, y0, z0 - w), (x0, y0, z0 + w)]
        for kind, quad, sides in (("vt", vt, (1, -1, -1, -1)), ("ee", ee, (1, 1, -1, -1))):
            disp = [(0.0, -s * h, 0.0) for s in sides]
            assert (np.asarray(quad, np.float32) == np.asarray(quad)).all()
            fractions = wp.ones(4, dtype=wp.float32)
            if kind == "vt":
                lists = pairs_on_device([0], [0], [], [])
                launch_pairs("vt", 1, vec3_array(quad), vec3_array(disp),
                             wp.array(np.array([[1, 2, 3]], np.int32), dtype=wp.int32), lists.vt_vertex,
                             lists.vt_face, lists.pair_counts, fractions)
            else:
                lists = pairs_on_device([], [], [0], [1])
                launch_pairs("ee", 1, vec3_array(quad), vec3_array(disp),
                             wp.array(np.array([[0, 1], [2, 3]], np.int32), dtype=wp.int32), lists.ee_first,
                             lists.ee_second, lists.pair_counts, fractions)
            got = fractions.numpy().astype(np.float64)
            _tag, ref, _plane = r_pair(kind, [tuple(map(float, p)) for p in quad], disp)
            eps = max(1.0e-6, 4.0 * 2.0 ** -23 * max(1.0, max(abs(c) for p in quad for c in p)))
            by_hand = GAMMA * (0.5 * h - eps) / h  # plane in the middle, each side stops gamma of the way to eps
            if np.abs(got - ref).max() > 1e-6 or np.abs(got - by_hand).max() > 1e-6:
                failures.append(f"{kind} pair at x = {x0}: fractions {got} vs {ref} (by hand {by_hand:.7f})")
            pair_fractions.append(got[0])
    assert abs(pair_fractions[0] - pair_fractions[2]) > 0.05, "eps must grow with the coordinates"
    assert not failures, "; ".join(failures)
    _note(f"{len(cases)} truncation cases, {len(plane_cases)} division-plane cases, 4 exact pairs "
          f"(fraction {pair_fractions[0]:.5f} near 0, {pair_fractions[2]:.5f} at 3 m)")


def test_non_finite_proposals():
    """A proposal with a NaN or an infinity leaves that vertex in place; the other vertices are projected as
    if it had not moved."""
    rng = np.random.default_rng(10)
    positions, faces = stacked_sheets(rng, count=2, size=5)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    step = rng.normal(0.0, 0.003, positions.shape)
    step[model.vertex_count // 2:, 1] -= 0.006
    bad = np.array([3, 17, 30, 40])
    proposed = (positions + step).astype(np.float32)
    proposed[bad[0], 0] = np.nan
    proposed[bad[1], 1] = np.inf
    proposed[bad[2]] = -np.inf
    proposed[bad[3], 2] = np.nan
    origin = vec3_array(positions)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    solver.project(vec3_array(proposed), origin, origin, pairs, out)
    got = out.numpy()
    assert np.isfinite(got).all() and np.array_equal(got[bad], positions[bad])
    # The same projection with those vertices proposed at rest.
    calm = proposed.copy()
    calm[bad] = positions[bad]
    solver.project(vec3_array(calm), origin, origin, pairs, out)
    assert np.array_equal(out.numpy(), got)
    _note(f"{len(bad)} non-finite proposals stay in place, {int((solver.fractions.numpy() < 1).sum())} vertices cut")


def test_pair_counts_bounds():
    """``count > capacity`` reads only the list; ``count = 0`` (and a negative count) truncates nothing."""
    rng = np.random.default_rng(4)
    positions, faces = stacked_sheets(rng, count=2, size=6)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    sheet = model.vertex_count // 2
    disp = np.zeros_like(positions)
    disp[sheet:, 1] = -0.02  # the upper sheet falls on the lower one
    origin, displacement = vec3_array(positions), vec3_array(disp)
    # Head of the list: pairs between the lower sheet and the left half of the upper one. Tail: the rest.
    left_vertices = np.flatnonzero(positions[:, 0] < positions[sheet:, 0].mean())
    head_vt = np.isin(vt_v, left_vertices) & (vt_f < len(faces) // 2)
    head_ee = (ee_a < model.edge_count // 2) & (np.isin(model.edges[ee_b], left_vertices).all(1))
    order_vt = np.concatenate((np.flatnonzero(head_vt), np.flatnonzero(~head_vt)))
    order_ee = np.concatenate((np.flatnonzero(head_ee), np.flatnonzero(~head_ee)))
    vt_cap, ee_cap = int(head_vt.sum()), int(head_ee.sum())
    full = pairs_on_device(vt_v[order_vt], vt_f[order_vt], ee_a[order_ee], ee_b[order_ee])

    def run(counts, launch_vt, launch_ee):
        fractions = wp.ones(model.vertex_count, dtype=wp.float32)
        c = wp.array(np.asarray(counts, np.int32), dtype=wp.int32)
        vv, vf = full.vt_vertex[:vt_cap], full.vt_face[:vt_cap]  # views: capacity = head size
        ea, eb = full.ee_first[:ee_cap], full.ee_second[:ee_cap]
        launch_pairs("vt", launch_vt, origin, displacement, model.faces_wp, vv, vf, c, fractions)
        launch_pairs("ee", launch_ee, origin, displacement, model.edges_wp, ea, eb, c, fractions)
        return fractions.numpy()

    exact = run((vt_cap, ee_cap), vt_cap, ee_cap)
    over = run((vt_cap + 1000, ee_cap + 1000), vt_cap, ee_cap)
    # Launched past the capacity on purpose: the clamp to the array length must still hold.
    wide = run((len(vt_v), len(ee_a)), len(vt_v), len(ee_a))
    assert (exact < 1.0).any(), "the head pairs should truncate"
    assert np.array_equal(exact, over), "count > capacity changed the result"
    assert np.array_equal(exact, wide), "entries past the capacity were read"
    for counts in ((0, 0), (-5, -5)):
        f = run(counts, vt_cap, ee_cap)
        assert (f == 1.0).all(), f"count {counts}: {f.min()}"
    # Control: the whole list (capacity = everything) truncates more vertices than the head alone.
    fractions = wp.ones(model.vertex_count, dtype=wp.float32)
    launch_pairs("vt", len(vt_v), origin, displacement, model.faces_wp, full.vt_vertex, full.vt_face,
                 full.pair_counts, fractions)
    whole = fractions.numpy()
    assert (whole < 1.0).sum() > (exact < 1.0).sum()
    _note(f"capacity VT {vt_cap} / EE {ee_cap} of {len(vt_v)} / {len(ee_a)}; truncated {(exact < 1).sum()} vertices")


def test_ball_bound():
    """Ball bound: positions and per-vertex flags against the float64 reference, exact boundary cases, and no
    vertex that starts in the ball leaves it."""
    rng = np.random.default_rng(5)
    radius = GAMMA * 0.02 / 2.0
    m = 3000
    anchor = rng.uniform(-0.5, 0.5, (m, 3))
    anchor[: m // 3] = rng.uniform(-3.0, 3.0, (m // 3, 3))
    direction = rng.normal(size=(m, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    start = rng.uniform(0.0, 1.0, m) ** (1 / 3) * radius
    start[-200:] = rng.uniform(1.0, 2.0, 200) * radius  # stale anchors: starting outside the ball
    origin = anchor + direction * start[:, None]
    disp = rng.normal(size=(m, 3)) * (radius * 10 ** rng.uniform(-2.0, 0.8, m))[:, None]
    fractions = rng.uniform(0.0, 1.0, m)
    fractions[rng.random(m) < 0.5] = 1.0
    # Exact cases at a small coordinate scale: (origin offset, displacement, expected flag).
    R = radius
    exact = [((0, 0, 0), (0.5 * R, 0, 0), False), ((0, 0, 0), (R * (1 - 1e-7), 0, 0), True),
             ((0, 0, 0), (R * (1 - 1e-4), 0, 0), False), ((0, 0, 0), (2 * R, 0, 0), True),
             ((0, 0, 0), (0, 0, 0), False), ((0.9 * R, 0, 0), (0, 0.3 * R, 0), False),
             ((0.9 * R, 0, 0), (0, 0.5 * R, 0), True), ((1.5 * R, 0, 0), (R, 0, 0), True),
             ((1.5 * R, 0, 0), (-2.0 * R, 0, 0), False),  # from outside (stale anchor) into the ball: not cut
             ((1.5 * R, 0, 0), (-3.0 * R, 0, 0), True),  # through the ball: stops on its far side
             ((0.5 * R, 0, 0), (-R, 0, 0), False)]
    ex_anchor = np.full((len(exact), 3), 0.01)
    origin = np.vstack((origin, ex_anchor + np.array([e[0] for e in exact])))
    disp = np.vstack((disp, np.array([e[1] for e in exact])))
    fractions = np.concatenate((fractions, np.ones(len(exact))))
    anchor = np.vstack((anchor, ex_anchor))
    origin, disp, anchor = (a.astype(np.float32) for a in (origin, disp, anchor))
    fractions = fractions.astype(np.float32)
    n = len(origin)

    o_wp, d_wp, f_wp, a_wp = vec3_array(origin), vec3_array(disp), wp.array(fractions, dtype=wp.float32), vec3_array(anchor)
    pos_wp, app_wp = wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.vec3)
    flags = wp.zeros(n, dtype=wp.int32)
    for i in range(n):  # one launch per vertex, to read each vertex's flag
        wp.launch(dat.apply_truncation, 1, inputs=[o_wp[i:i + 1], d_wp[i:i + 1], f_wp[i:i + 1], a_wp[i:i + 1], R],
                  outputs=[pos_wp[i:i + 1], app_wp[i:i + 1], flags[i:i + 1]])
    got, applied, flag = pos_wp.numpy().astype(np.float64), app_wp.numpy(), flags.numpy().astype(bool)
    ref, _budget, ref_flag, fragile = r_apply(origin, disp, fractions, anchor, R)
    scale = np.abs(np.concatenate((origin, anchor), 1)).max(1, keepdims=True)
    assert (np.abs(got - ref) <= 4e-7 * scale + 1e-9 * np.abs(disp).max(1, keepdims=True) + 1e-12).all(), \
        f"positions: max error {np.abs(got - ref).max():.3g}"
    assert np.array_equal(applied, (pos_wp.numpy() - origin)), "applied != positions - origin"
    mismatch = (flag != ref_flag) & ~fragile
    assert not mismatch.any(), f"{mismatch.sum()} flag mismatches, e.g. vertex {np.flatnonzero(mismatch)[:5]}"
    ex = slice(n - len(exact), n)
    assert list(flag[ex]) == [e[2] for e in exact], f"exact cases: {flag[ex]}"
    inside = np.linalg.norm(origin.astype(np.float64) - anchor, axis=1) <= R
    reach = np.linalg.norm(got - anchor, axis=1)
    assert (reach[inside] <= R * (1 + 1e-6) + 4e-7 * scale[inside, 0]).all(), f"left the ball: {reach[inside].max() / R}"

    # One launch over all vertices: the flag is the OR; in place (positions = origin) gives the same result.
    refresh = wp.zeros(1, dtype=wp.int32)
    in_place = vec3_array(origin)
    wp.launch(dat.apply_truncation, n, inputs=[in_place, d_wp, f_wp, a_wp, R], outputs=[in_place, app_wp, refresh])
    assert np.array_equal(in_place.numpy(), pos_wp.numpy()) and refresh.numpy()[0] == int(flag.any())
    calm = ~flag
    count = int(calm.sum())
    assert count > 0
    refresh.zero_()
    wp.launch(dat.apply_truncation, count, inputs=[vec3_array(origin[calm]), vec3_array(disp[calm]),
                                                   wp.array(fractions[calm], dtype=wp.float32),
                                                   vec3_array(anchor[calm]), R],
              outputs=[wp.zeros(count, dtype=wp.vec3), wp.zeros(count, dtype=wp.vec3), refresh])
    assert refresh.numpy()[0] == 0
    _note(f"{n} vertices, {int(flag.sum())} flagged, {int(fragile.sum())} at float32 resolution of a threshold")


def test_room_along_a_way():
    """`dat.apply_truncation_along`: a vertex ends where its step leaves the points within the ball radius of the
    segment from its anchor to the end of its way, against a float64 bisection (starts anywhere in that room, steps
    of 10 um to 0.3 m); without a way, the ball of `dat.apply_truncation`; a step as long as the longest one is told;
    and with ``ahead``, so is a vertex that another step like its last would take out."""
    rng = np.random.default_rng(5)
    n, radius = 40000, 0.00765
    way = rng.normal(size=(n, 3)) * rng.choice([0.0, 1.0e-4, 3.0e-3, 1.0e-2, 3.0e-2], size=(n, 1))
    out = rng.normal(size=(n, 3))
    out *= radius * rng.uniform(size=(n, 1)) / np.linalg.norm(out, axis=1, keepdims=True)
    start = (rng.uniform(size=(n, 1)) * way + out).astype(np.float32).astype(np.float64)
    step = rng.normal(size=(n, 3)) * rng.choice([1.0e-5, 1.0e-3, 1.0e-2, 0.1], size=(n, 1))
    way, step = way.astype(np.float32).astype(np.float64), step.astype(np.float32).astype(np.float64)

    def outside(p):
        length = (way ** 2).sum(axis=1)
        t = np.clip((p * way).sum(axis=1) / np.where(length > 0.0, length, 1.0), 0.0, 1.0)
        return np.linalg.norm(p - t[:, None] * way, axis=1) - radius

    low, high = np.zeros(n), np.ones(n)
    for _ in range(50):
        half = 0.5 * (low + high)
        inside = outside(start + half[:, None] * step) <= 0.0
        low, high = np.where(inside, half, low), np.where(inside, high, half)
    want = start + np.where(outside(start + step) <= 0.0, 1.0, low)[:, None] * step
    x, d, w, zero = (vec3_array(a) for a in (start, step, way, np.zeros((n, 3))))
    ones = wp.ones(n, dtype=float)
    ends, applied = wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.vec3)
    refresh, held = wp.zeros(1, dtype=wp.int32), wp.zeros(1, dtype=wp.int32)
    wp.launch(dat.apply_truncation_along, n, inputs=[x, d, ones, zero, w, radius, 0.0, 0],
              outputs=[ends, applied, refresh, held])
    got = ends.numpy().astype(np.float64)
    error = np.linalg.norm(got - want, axis=1).max()
    assert error < 1.0e-6 and outside(got).max() < 1.0e-7, (error, outside(got).max())
    assert int(refresh.numpy()[0]) == 1 and int(held.numpy()[0]) == 0

    still = np.linalg.norm(way, axis=1) == 0.0
    ball, ball_applied = wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.vec3)
    wp.launch(dat.apply_truncation, n, inputs=[x, d, ones, zero, radius], outputs=[ball, ball_applied, refresh])
    gap = np.linalg.norm(ball.numpy()[still].astype(np.float64) - got[still], axis=1).max()
    assert gap < 1.0e-6, gap

    refresh.zero_()
    longest = float(np.linalg.norm(step, axis=1).max())
    for limit, told in ((2.0 * longest, 0), (longest, 1), (0.0, 0)):
        held.zero_()
        wp.launch(dat.apply_truncation_along, n, inputs=[x, d, ones, x, zero, 1.0e3, limit, 0],
                  outputs=[ends, applied, refresh, held])
        assert int(held.numpy()[0]) == told and int(refresh.numpy()[0]) == 0, (limit, told)
    for reach, ahead, asked in ((1.9, 1, 1), (1.9, 0, 0), (2.1, 1, 0)):  # another step as long would leave the ball
        refresh.zero_()
        wp.launch(dat.apply_truncation_along, n, inputs=[x, d, ones, x, zero, reach * longest, 0.0, ahead],
                  outputs=[ends, applied, refresh, held])
        assert int(refresh.numpy()[0]) == asked, (reach, ahead)
    for ahead in (0, 1):  # along a way that covers every step: whole, and no longer than the ball
        wp.launch(dat.apply_truncation_along, n, inputs=[x, d, ones, x, d, 0.25 * longest, 0.0, ahead],
                  outputs=[ends, applied, refresh, held])
        size, room = np.linalg.norm(applied.numpy(), axis=1), 0.25 * longest if ahead else longest
        assert np.abs(size - np.minimum(np.linalg.norm(step, axis=1), room)).max() < 1.0e-6, ahead
    _note(f"{n} steps end within {error:.1e} m of the bisection, {gap:.1e} m of the plain ball's without a way")


def test_continuous_check_itself():
    """The float64 continuous check used by the safety test: it sees contacts that both end states hide, and
    measures near misses exactly."""
    still = (0.0, 0.0, 0.0)

    def moved(x, *rows):
        return x + np.array(rows, np.float64)

    x0 = np.array([[0.005, 0.002, 0.005], [0, 0, 0], [0.02, 0, 0], [0, 0, 0.02]], np.float64)
    up = (0.0, 0.004, 0.0)
    cases = [  # (kind, start, end, expected smallest distance over the move)
        ("vt", x0, moved(x0, (0, -0.004, 0), still, still, still), 0.0),  # vertex through the face
        ("vt", x0, moved(x0, still, up, up, up), 0.0),  # face through the vertex
        ("vt", moved(x0, (-0.03, -0.0019, 0), still, still, still),
         moved(x0, (0.03, -0.0019, 0), still, still, still), 1e-4),  # passes over the face
        ("vt", moved(x0, (0.02, 0, 0.02), still, still, still), moved(x0, (0.02, -0.004, 0.02), still, still, still),
         0.03 / math.sqrt(2.0)),  # through the plane, beside the triangle
    ]
    e0 = np.array([[-0.01, 0.001, 0.0], [0.01, 0.001, 0.0], [0.0, 0.0, -0.01], [0.0, 0.0, 0.01]])
    down = (0.0, -0.003, 0.0)
    back, front = (0.0, -0.0009, -0.03), (0.0, -0.0009, 0.03)
    cases += [
        ("ee", e0, moved(e0, down, down, still, still), 0.0),  # crossing edges pass through each other
        ("ee", moved(e0, back, back, still, still), moved(e0, front, front, still, still), 1e-4),  # slides over
    ]
    for kind, start, end, expected in cases:
        got = ccd_min_distance(kind, start, end, np.array([[0, 1, 2, 3]]), reach=1.0)[0]
        bound = ccd_min_distance(kind, start, end, np.array([[0, 1, 2, 3]]), reach=0.0)[0]
        assert bound <= got + 1e-15, "the box separation must bound the distance from below"
        ends = min(quad_distance(kind, start[None])[0], quad_distance(kind, end[None])[0])
        assert abs(got - expected) < 1e-12 + 1e-9 * expected, (kind, got, expected)
        if expected == 0.0:
            assert ends > 5e-4, "the end states must hide the contact"
    # Undo-truncation control: the raw proposals of the safety test do create contacts.
    rng = np.random.default_rng(9)
    positions, faces = stacked_sheets(rng, count=2, size=6)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    vt_q, ee_q = pair_quads(model.faces, model.edges, (vt_v, vt_f), (ee_a, ee_b))
    end = positions.astype(np.float64).copy()
    end[model.vertex_count // 2:, 1] -= 0.008
    hits = (ccd_min_distance("vt", positions.astype(np.float64), end, vt_q) < 1e-12).sum()
    hits += (ccd_min_distance("ee", positions.astype(np.float64), end, ee_q) < 1e-12).sum()
    assert hits > 0
    _note(f"{len(cases)} hand cases exact; a sheet dropped through another: {hits} contacts found")


def _safety_run(name, positions, faces, rng, *, query_radius, listed, iterations, step, press=False, rest=None,
                ties=None, slide=False, glide=0.0):
    """Run DAT projections of random large steps and check every non-incident pair continuously.

    ``listed``: "all" lists every non-incident pair and disables the ball (huge radius); "near" lists the
    pairs within ``query_radius`` of the anchor, applies the ball and detects again whenever it asks for it.
    Steps cycle through 3 random ones and 5 that press the layers together; with ``press`` every step
    presses, with sliding, so that pairs reach the ``2 eps`` band and stay in it.
    ``rest``: rest positions of the model when ``positions`` (the start state) has degenerate triangles.
    ``ties``: int [K, 2] vertex pairs ``(a, b)`` whose proposed steps are equal (``b`` takes ``a``'s), so that
    coincident vertices stay coincident when their fractions agree.
    ``slide``: the projection is `dat.launch_slide` (``DAT(slide=True)``); the line then ends with the exact count
    of crossing (edge, triangle) pairs of the last state (`diagnostics.count_intersections`), which must be 0.
    ``glide``: the pressing steps also move each layer along itself by this many times ``step`` (each vertex by
    its own random amount, up to twice that): steps that lean only a little into the layer under them.
    """
    model = ClothModel(positions if rest is None else rest, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    vt_q, ee_q = pair_quads(model.faces, model.edges, (vt_v, vt_f), (ee_a, ee_b))
    radius = query_radius if listed == "near" else 1.0e3
    solver = dat.DAT(model, query_radius=radius, gamma=GAMMA, slide=slide)
    x = positions.astype(np.float32).copy()
    x_wp = vec3_array(x)
    anchor_wp = vec3_array(x)
    proposed_wp = wp.zeros(model.vertex_count, dtype=wp.vec3)

    def detect(xs):
        xs = xs.astype(np.float64)
        if listed == "all":
            return pairs_on_device(vt_v, vt_f, ee_a, ee_b)
        near_vt = quad_distance("vt", xs[vt_q]) < query_radius
        near_ee = quad_distance("ee", xs[ee_q]) < query_radius
        return pairs_on_device(vt_v[near_vt], vt_f[near_vt], ee_a[near_ee], ee_b[near_ee])

    pairs = detect(x)
    start_vt = quad_distance("vt", x.astype(np.float64)[vt_q]).min()
    start_ee = quad_distance("ee", x.astype(np.float64)[ee_q]).min()
    worst = min(start_vt, start_ee)
    refreshes = truncated = 0
    listed_min = np.inf
    travelled = 0.0
    for it in range(iterations):
        centre = x.mean(0)
        if not press and it % 8 < 3:  # random: noise, a squeeze toward the centre, a few large jumps, a rotation
            d = rng.normal(0.0, step, x.shape)
            d -= rng.uniform(0.2, 1.0) * (x - centre) * np.array([rng.uniform(0, 1), rng.uniform(0.5, 1.5),
                                                                  rng.uniform(0, 1)])
            big = rng.random(len(x)) < 0.05
            d[big] += rng.normal(0.0, 5.0 * step, (big.sum(), 3))
            d += np.cross(rng.normal(size=3) * rng.uniform(0, 0.5), x - centre)
        else:  # press the layers together while they slide over each other: contact down to the eps band
            d = -rng.uniform(0.8, 2.0) * (x - centre) * np.array([0.1, 1.0, 0.1])
            d += np.where(x[:, 1:2] > centre[1], 1.0, -1.0) * rng.normal(0.0, step, 3) * np.array([1.0, 0.0, 1.0])
            d += rng.normal(0.0, 0.02 * step, x.shape)
            if glide:
                d += glide * step * rng.uniform(0.0, 2.0, (len(x), 1)) * _unit(rng.normal(size=(len(x), 3))
                                                                              * np.array([1.0, 0.0, 1.0]))
        if ties is not None:
            d[ties[:, 1]] = d[ties[:, 0]]
        wp.copy(proposed_wp, vec3_array(x + d))
        solver.project(proposed_wp, x_wp, anchor_wp, pairs, x_wp)
        x_new = x_wp.numpy()
        truncated += int((solver.fractions.numpy() < 1.0).sum())
        x64, n64 = x.astype(np.float64), x_new.astype(np.float64)
        travelled += np.linalg.norm(n64 - x64, axis=1).mean()
        move_vt = ccd_min_distance("vt", x64, n64, vt_q)
        move_ee = ccd_min_distance("ee", x64, n64, ee_q)
        worst = min(worst, move_vt.min(), move_ee.min())
        assert move_vt.min() > 1e-9 and move_ee.min() > 1e-9, \
            f"{name}: contact during the move (VT {move_vt.min():.3g}, EE {move_ee.min():.3g})"
        counts = pairs.pair_counts.numpy()
        if counts[0] > 0:
            lq = pair_quads(model.faces, model.edges, (pairs.vt_vertex.numpy()[:counts[0]],
                                                       pairs.vt_face.numpy()[:counts[0]]), ([], []))[0]
            listed_min = min(listed_min, quad_distance("vt", n64[lq]).min())
        if counts[1] > 0:
            ea, eb = pairs.ee_first.numpy()[:counts[1]], pairs.ee_second.numpy()[:counts[1]]
            listed_min = min(listed_min, quad_distance("ee", n64[np.concatenate((model.edges[ea], model.edges[eb]), 1)]).min())
        if listed == "near":
            reach = np.linalg.norm(n64 - anchor_wp.numpy().astype(np.float64), axis=1)
            # Slack: float32 rounding of the end position (half an ulp per coordinate) at the coordinate scale.
            slack = solver.ball_radius * 1e-5 + 4e-7 * np.abs(n64).max()
            assert reach.max() <= solver.ball_radius + slack, f"{name}: left the ball ({reach.max():.4g})"
            if solver.refresh.numpy()[0]:
                refreshes += 1
                wp.copy(anchor_wp, x_wp)
                pairs = detect(x_new)
        x = x_new
    assert listed_min > 0.0
    line = (f"{name}/{listed}: start {min(start_vt, start_ee) * 1e3:.3f} mm, closest seen during the moves "
            f"{worst * 1e6:.2f} um, listed pairs at the ends >= {listed_min * 1e6:.2f} um, {refreshes} refreshes, "
            f"{truncated} truncated vertex-steps, mean travel {travelled * 1e3:.0f} mm")
    if slide:
        crossings = diagnostics.count_intersections(x, model)
        assert crossings == 0, f"{name}: {crossings} crossing (edge, triangle) pairs at the end"
        line += ", 0 crossings at the end"
    return line


def test_safety_random_steps():
    """Safety: random large steps from intersection-free states never create a contact (float64 continuous
    check of every non-incident pair), over many iterations from the truncated state."""
    rng = np.random.default_rng(6)
    configs = [("stacked", stacked_sheets(rng)), ("folded", accordion(rng, layers=2)),
               ("folded4", accordion(rng, layers=4, columns=5, rows=4)), ("crumpled", crumpled_sheet(rng)),
               ("soup", triangle_soup(rng))]
    lines = []
    for name, (positions, faces) in configs:
        lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="all", iterations=40,
                                 step=0.006))
        lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="near", iterations=60,
                                 step=0.006))
        if name in ("stacked", "folded4", "soup"):
            lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="near", iterations=30,
                                     step=0.003, press=True) + " (pressed)")
    _note("\n    " + "\n    ".join(lines))


def isolated_pairs(rng, kind, count, far):
    """``count`` separate VT or EE pairs (four vertices each), primitives 3 mm to 3 cm wide, at distances from
    3 eps to 1 cm, near the origin or (``far``) up to 3 m from it. Returns float32 [count, 4, 3]."""
    quads = []
    while len(quads) < count:
        centre = rng.uniform(-3.0, 3.0, 3) if far else rng.uniform(-0.05, 0.05, 3)
        size = 10 ** rng.uniform(-2.5, -1.5)
        eps = r_sep_eps([tuple(centre)])
        dist = max(10 ** rng.uniform(-5.5, -2.0), 3.0 * eps)
        prim = centre + size * rng.normal(size=(3, 3))
        if kind == "vt":
            if np.linalg.norm(np.cross(prim[1] - prim[0], prim[2] - prim[0])) < 0.1 * size * size:
                continue  # well-shaped triangles only: their separators certify whenever they are apart
            probe = centre + size * rng.normal(size=3)
            closest = np.asarray(r_triangle_closest(*map(tuple, prim), tuple(probe)))
            link = probe - closest
            quad = np.vstack((closest + link / max(np.linalg.norm(link), 1e-30) * dist, prim))
        else:
            ea, eb = prim[:2], centre + size * rng.normal(size=(2, 3))
            if min(np.linalg.norm(ea[1] - ea[0]), np.linalg.norm(eb[1] - eb[0])) < 0.3 * size:
                continue
            s, t = r_closest_edge_edge(*map(tuple, ea), *map(tuple, eb), 1e-18)
            link = (ea[0] + s * (ea[1] - ea[0])) - (eb[0] + t * (eb[1] - eb[0]))
            quad = np.vstack((ea, eb + link - link / max(np.linalg.norm(link), 1e-30) * dist))
        quad = quad.astype(np.float32)
        if quad_distance(kind, quad.astype(np.float64)[None])[0] > 2.5 * eps:
            quads.append(quad)
    return np.asarray(quads)


def test_safety_isolated_pairs():
    """Safety of each rule on its own: thousands of separate VT pairs and EE pairs (a vertex and a triangle, or two
    edges, sharing nothing with the other pairs), moved by random large steps that mostly drive them into each
    other, for 16 iterations from the truncated state, near the origin and 3 m away. In a mesh, other pairs often
    cover for a wrong rule; here the pair's own division plane is the only protection, so every step is checked
    with the float64 continuous test of that pair."""
    rng = np.random.default_rng(16)
    lines = []
    for kind in ("vt", "ee"):
        for far in (False, True):
            quads = isolated_pairs(rng, kind, 3000, far)
            k = len(quads)
            ids = np.arange(4 * k, dtype=np.int32).reshape(k, 4)
            x = quads.reshape(-1, 3).astype(np.float32)
            x_wp, out = vec3_array(x), wp.zeros(4 * k, dtype=wp.vec3)
            proposed = wp.zeros(4 * k, dtype=wp.vec3)
            displacement = wp.zeros(4 * k, dtype=wp.vec3)
            fractions = wp.ones(4 * k, dtype=wp.float32)
            refresh = wp.zeros(1, dtype=wp.int32)
            if kind == "vt":
                prims = wp.array(np.ascontiguousarray(ids[:, 1:]), dtype=wp.int32)
                pairs = pairs_on_device(ids[:, 0], np.arange(k, dtype=np.int32), [], [])
                first, second = pairs.vt_vertex, pairs.vt_face
                sides = np.array([1.0, -1.0, -1.0, -1.0])
            else:
                prims = wp.array(ids.reshape(-1, 2), dtype=wp.int32)
                pairs = pairs_on_device([], [], np.arange(0, 2 * k, 2, dtype=np.int32),
                                        np.arange(1, 2 * k, 2, dtype=np.int32))
                first, second = pairs.ee_first, pairs.ee_second
                sides = np.array([1.0, 1.0, -1.0, -1.0])
            worst, cut = np.inf, 0
            for _ in range(16):
                q = x.astype(np.float64).reshape(k, 4, 3)
                pos_c = q[:, :1].mean(1) if kind == "vt" else q[:, :2].mean(1)
                neg_c = q[:, 1:].mean(1) if kind == "vt" else q[:, 2:].mean(1)
                link = pos_c - neg_c
                link /= np.maximum(np.linalg.norm(link, axis=1, keepdims=True), 1e-30)
                mag = 10 ** rng.uniform(-4.0, -1.5, (k, 1, 1))
                d = rng.normal(size=(k, 4, 3)) * mag
                drive = rng.random(k) < 0.7  # most pairs are driven into each other, each vertex at its own speed
                d[drive] += (-sides[None, :, None] * link[:, None, :] * mag * rng.uniform(0.2, 3.0, (k, 4, 1)))[drive]
                wp.copy(proposed, vec3_array((q + d).reshape(-1, 3)))
                wp.launch(dat.init_projection, 4 * k, inputs=[proposed, x_wp], outputs=[displacement, fractions, refresh])
                launch_pairs(kind, k, x_wp, displacement, prims, first, second, pairs.pair_counts, fractions)
                wp.launch(dat.apply_truncation, 4 * k, inputs=[x_wp, displacement, fractions, x_wp, 1.0e3],
                          outputs=[out, wp.zeros(4 * k, dtype=wp.vec3), refresh])
                x_new = out.numpy()
                cut += int((fractions.numpy() < 1.0).sum())
                quad_ids = np.arange(4 * k).reshape(k, 4)
                gap = ccd_min_distance(kind, x.astype(np.float64), x_new.astype(np.float64), quad_ids)
                worst = min(worst, gap.min())
                assert gap.min() > 1e-9, (f"{kind} {'far' if far else 'near'}: {(gap <= 1e-9).sum()} pairs touched, "
                                         f"e.g. pair {np.argmin(gap)} at {gap.min():.3g} m")
                x = x_new
                wp.copy(x_wp, out)
            lines.append(f"{kind} {'3 m' if far else 'near 0'}: {k} pairs x 16 steps, {cut} vertex cuts, "
                         f"closest {worst * 1e6:.2f} um")
    _note("; ".join(lines))


def sliver_pairs(rng, kind, count):
    """``count`` separate pairs with a primitive 1 to 3 m long, 1.5 to 6 um apart, up to 3.5 m from the origin:
    what a cloth stretched 30 to 100 times makes of its 3 cm triangles. VT: a vertex over a needle (short edge
    2.7 cm) or a cap (two long edges, 1.5 mm high). EE: a short edge across a long one, or two long edges almost
    parallel. Returns float32 [count, 4, 3], every pair at least 1 um apart after rounding."""
    quads = []
    while len(quads) < count:
        base = rng.uniform(-0.5, 0.5, 3)
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        w = np.cross(u, rng.normal(size=3))
        w /= np.linalg.norm(w)
        n = np.cross(u, w)
        length = rng.uniform(1.0, 3.0)
        h = rng.uniform(1.5e-6, 6.0e-6)
        if kind == "vt":
            if rng.random() < 0.5:  # needle
                a, b, c = base + length * u, base, base + 0.027 * w + rng.uniform(-0.01, 0.01) * u
                inside = b + rng.uniform(0.001, 0.008) * (a - b) + rng.uniform(0.2, 0.8) * (c - b)
            else:                   # cap
                a, b, c = base + length * u, base, base + rng.uniform(0.2, 0.8) * length * u + 0.0015 * w
                inside = b + rng.uniform(0.1, 0.5) * (a - b) + rng.uniform(0.2, 0.4) * (c - b)
            quad = np.vstack((inside + h * n, a, b, c))
        else:
            a0, a1 = base, base + length * u
            if rng.random() < 0.5:  # a short edge across the long one
                p = a0 + rng.uniform(0.01, 0.99) * (a1 - a0) - h * n
                tilt = rng.uniform(-0.2, 0.2) * u
                b0, b1 = p - 0.015 * (w + tilt), p + 0.015 * (w + tilt)
            else:                   # two long edges, a few millimetres from parallel
                b0 = a0 - rng.uniform(1.5e-6, 6.0e-6) * n + rng.uniform(-0.002, 0.002) * w
                b1 = a1 - rng.uniform(1.5e-6, 6.0e-6) * n + rng.uniform(-0.002, 0.002) * w
            quad = np.vstack((a0, a1, b0, b1))
        quad = quad.astype(np.float32)
        if quad_distance(kind, quad.astype(np.float64)[None])[0] > 1.0e-6:
            quads.append(quad)
    return np.asarray(quads)


def test_safety_slivers():
    """Pairs with a primitive stretched into a sliver metres long, micrometres apart. The float32 search of the
    separator certifies nothing for many of them (the face normal of a sliver, and the closest points of long
    edges, lose the gap to cancellation), and a pair without a plane imposes nothing: its vertex used to go
    through the face. The float64 search must give every such pair its plane, and no pair may touch over 16
    steps that drive it together (float64 continuous test)."""
    rng = np.random.default_rng(23)
    lines = []
    for kind in ("vt", "ee"):
        quads = sliver_pairs(rng, kind, 3000)
        k = len(quads)
        _n, _s, single = run_separators(kind, quads - quads[:, :1])  # as the plane functions search: relative
        lost = int((single <= 0.0).sum())
        assert lost > 0, f"{kind}: float32 certifies every sliver pair: the test no longer reaches the float64 search"
        valid = wp.zeros(k, dtype=wp.int32)
        normal = wp.zeros(k, dtype=wp.vec3)
        offset = wp.zeros(k, dtype=wp.float32)
        still = wp.zeros((k, 4), dtype=wp.vec3)
        wp.launch(_plane_kernel, k, inputs=[wp.array(quads, dtype=wp.vec3), still, 1 if kind == "vt" else 0],
                  outputs=[valid, normal, offset])
        assert valid.numpy().all(), f"{kind}: {int((valid.numpy() == 0).sum())} sliver pairs that are apart got no plane"
        distance = quad_distance(kind, quads.astype(np.float64))
        normals = normal.numpy()
        share = np.array([certified_gap(kind, quads[i], normals[i]) for i in np.nonzero(single <= 0.0)[0]])
        share = share / distance[single <= 0.0]
        assert share.min() > 0.5, f"{kind}: a float64 plane certifies only {share.min():.2f} of the distance"

        ids = np.arange(4 * k, dtype=np.int32).reshape(k, 4)
        x = quads.reshape(-1, 3).astype(np.float32)
        x_wp, out = vec3_array(x), wp.zeros(4 * k, dtype=wp.vec3)
        proposed = wp.zeros(4 * k, dtype=wp.vec3)
        displacement = wp.zeros(4 * k, dtype=wp.vec3)
        fractions = wp.ones(4 * k, dtype=wp.float32)
        refresh = wp.zeros(1, dtype=wp.int32)
        if kind == "vt":
            prims = wp.array(np.ascontiguousarray(ids[:, 1:]), dtype=wp.int32)
            pairs = pairs_on_device(ids[:, 0], np.arange(k, dtype=np.int32), [], [])
            first, second = pairs.vt_vertex, pairs.vt_face
            sides = np.array([1.0, -1.0, -1.0, -1.0])
        else:
            prims = wp.array(ids.reshape(-1, 2), dtype=wp.int32)
            pairs = pairs_on_device([], [], np.arange(0, 2 * k, 2, dtype=np.int32),
                                    np.arange(1, 2 * k, 2, dtype=np.int32))
            first, second = pairs.ee_first, pairs.ee_second
            sides = np.array([1.0, 1.0, -1.0, -1.0])
        link = normals.astype(np.float64)  # from the negative primitive to the positive one
        worst = np.inf
        for _ in range(16):
            q = x.astype(np.float64).reshape(k, 4, 3)
            mag = 10 ** rng.uniform(-5.0, -2.5, (k, 1, 1))
            d = rng.normal(size=(k, 4, 3)) * mag * 0.3
            d += -sides[None, :, None] * link[:, None, :] * mag * rng.uniform(0.2, 3.0, (k, 4, 1))
            wp.copy(proposed, vec3_array((q + d).reshape(-1, 3)))
            wp.launch(dat.init_projection, 4 * k, inputs=[proposed, x_wp], outputs=[displacement, fractions, refresh])
            launch_pairs(kind, k, x_wp, displacement, prims, first, second, pairs.pair_counts, fractions)
            wp.launch(dat.apply_truncation, 4 * k, inputs=[x_wp, displacement, fractions, x_wp, 1.0e3],
                      outputs=[out, wp.zeros(4 * k, dtype=wp.vec3), refresh])
            x_new = out.numpy()
            gap = ccd_min_distance(kind, x.astype(np.float64), x_new.astype(np.float64), ids)
            worst = min(worst, gap.min())
            assert gap.min() > 1e-9, (f"{kind}: {(gap <= 1e-9).sum()} sliver pairs touched, e.g. pair "
                                     f"{np.argmin(gap)} at {gap.min():.3g} m")
            x = x_new
            wp.copy(x_wp, out)
        lines.append(f"{kind}: {k} pairs, {lost} without a float32 separator, float64 planes certify at least "
                     f"{share.min():.2f} of the distance, closest over 16 steps {worst * 1e6:.2f} um")
    _note("; ".join(lines))


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _exact(v):
    return tuple(Fraction(float(c)) for c in v)


def exact_point_segment_sq(p, a, b):
    """Squared distance of a point to a segment, exactly (rationals of the stored coordinates)."""
    p, a, b = _exact(p), _exact(a), _exact(b)
    d, w = _sub(b, a), _sub(p, a)
    dd = _dot(d, d)
    t = min(max(_dot(w, d) / dd, 0), 1) if dd else 0
    return _dot(_sub(w, _mul(d, t)), _sub(w, _mul(d, t)))


def exact_side_of_face(v, a, b, c):
    """Sign of the side of the triangle's plane on which the vertex lies, exactly."""
    v, a, b, c = _exact(v), _exact(a), _exact(b), _exact(c)
    h = _dot(_cross(_sub(b, a), _sub(c, a)), _sub(v, a))
    return (h > 0) - (h < 0)


def isolated_projection(kind, quads, disps):
    """One projection of isolated pairs, each on its own four vertices, by the real kernels, with the ball out
    of reach. Returns the fractions ``[k, 4]`` and the new positions ``[k, 4, 3]``."""
    quads = np.asarray(quads, np.float32)
    k = len(quads)
    ids = np.arange(4 * k, dtype=np.int32).reshape(k, 4)
    x = vec3_array(quads.reshape(-1, 3))
    proposed = vec3_array((quads + np.asarray(disps, np.float32)).reshape(-1, 3))
    displacement = wp.zeros(4 * k, dtype=wp.vec3)
    fractions = wp.ones(4 * k, dtype=wp.float32)
    refresh = wp.zeros(1, dtype=wp.int32)
    out = wp.zeros(4 * k, dtype=wp.vec3)
    wp.launch(dat.init_projection, 4 * k, inputs=[proposed, x], outputs=[displacement, fractions, refresh])
    if kind == "vt":
        pairs = pairs_on_device(ids[:, 0], np.arange(k, dtype=np.int32), [], [])
        launch_pairs("vt", k, x, displacement, wp.array(np.ascontiguousarray(ids[:, 1:]), dtype=wp.int32),
                     pairs.vt_vertex, pairs.vt_face, pairs.pair_counts, fractions)
    else:
        pairs = pairs_on_device([], [], np.arange(0, 2 * k, 2, dtype=np.int32), np.arange(1, 2 * k, 2, dtype=np.int32))
        launch_pairs("ee", k, x, displacement, wp.array(ids.reshape(-1, 2), dtype=wp.int32), pairs.ee_first,
                     pairs.ee_second, pairs.pair_counts, fractions)
    wp.launch(dat.apply_truncation, 4 * k, inputs=[x, displacement, fractions, x, 1.0e3],
              outputs=[out, wp.zeros(4 * k, dtype=wp.vec3), refresh])
    return fractions.numpy().reshape(k, 4), out.numpy().reshape(k, 4, 3)


def planes_of(kind, quads):
    """Kind (``dat.PLANE_NONE``, ``PLANE_SINGLE`` or ``PLANE_DOUBLE``) and float32-rounded normal of the division
    plane of each pair at rest."""
    k = len(quads)
    found = wp.zeros(k, dtype=wp.int32)
    normal = wp.zeros(k, dtype=wp.vec3)
    wp.launch(_plane_kernel, k, inputs=[wp.array(np.asarray(quads, np.float32), dtype=wp.vec3),
                                        wp.zeros((k, 4), dtype=wp.vec3), 1 if kind == "vt" else 0],
              outputs=[found, normal, wp.zeros(k, dtype=wp.float32)])
    return found.numpy(), normal.numpy()


def needle_pairs(rng, kind, count):
    """A point beside the inside of a segment 1 cm to 3 m long, 1e-11 to 1e-6 of that length away, near the
    origin or 1, 10 or 100 m from it. VT: the segment is a triangle with two coincident vertices. EE: the
    point is a zero-length edge. Returns the float32 quads that are apart, and their exact distances."""
    length = 10 ** rng.uniform(-2.0, np.log10(3.0), (count, 1))
    distance = 10 ** rng.uniform(-11.0, -6.0, (count, 1)) * length
    along = _unit(rng.normal(size=(count, 3)))
    side = _unit(np.cross(along, rng.normal(size=(count, 3))))
    far = rng.choice([0.0, 0.0, 1.0, 10.0, 100.0], count)[:, None]
    near = _unit(rng.normal(size=(count, 3))) * far + rng.uniform(-1e-3, 1e-3, (count, 3))
    start = near - rng.uniform(0.05, 0.95, (count, 1)) * length * along
    end = start + length * along
    point = near + side * distance
    order = (point, start, end, start) if kind == "vt" else (point, point, start, end)
    quads = np.stack(order, 1).astype(np.float32)
    first, last = (1, 2) if kind == "vt" else (2, 3)
    exact = np.array([float(exact_point_segment_sq(q[0], q[first], q[last])) ** 0.5 for q in quads])
    return quads[exact > 0.0], exact[exact > 0.0]


def test_safety_needles():
    """A point nanometres beside a long segment, where one of the two is a degenerate primitive. The float64
    search took its axis from the closest point of the segment, whose rounding tilts the axis by (rounding of
    the length) / (distance): the far end of the segment rose above the plane, the pair got none, and the point
    went through. Every pair that is apart (in exact rationals) must get a plane, and no move through the
    segment may touch it (float64 continuous check)."""
    rng = np.random.default_rng(31)
    lines = []
    for kind in ("vt", "ee"):
        quads, exact = needle_pairs(rng, kind, 1500)
        k = len(quads)
        found, _normal = planes_of(kind, quads)
        assert (found != 0).all(), (f"{kind}: {int((found == 0).sum())} of {k} pairs that are apart got no plane, "
                                    f"e.g. one {exact[found == 0].max():.3g} m apart")
        first, last = (1, 2) if kind == "vt" else (2, 3)
        q = quads.astype(np.float64)
        d = q[:, last] - q[:, first]
        t = np.clip(((q[:, 0] - q[:, first]) * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
        away = _unit(q[:, 0] - q[:, first] - t[:, None] * d)
        ids = np.arange(4 * k).reshape(k, 4)
        scale = np.maximum(1.0, np.abs(q).max((1, 2)))
        cut = moves = 0
        for _ in range(8):
            # Through the segment by twice the distance, and every vertex on its own by about the distance, so
            # that the coincident vertices part on the way.
            disp = rng.normal(size=(k, 4, 3)) * exact[:, None, None]
            disp[:, 0] -= 2.0 * exact[:, None] * away
            if kind == "ee":
                disp[:, 1] -= 2.0 * exact[:, None] * away
            fractions, moved = isolated_projection(kind, quads, disp)
            gap = ccd_min_distance(kind, q.reshape(-1, 3), moved.reshape(-1, 3).astype(np.float64), ids)
            hit = gap <= np.maximum(1e-6 * exact, 1e-15 * scale)
            assert not hit.any(), (f"{kind}: {int(hit.sum())} of {k} moves through the segment touched it, e.g. "
                                   f"pair {int(np.argmax(hit))} from {exact[np.argmax(hit)]:.3g} m")
            cut += int((fractions < 1.0).any(1).sum())
            moves += k
        lines.append(f"{kind}: {k} pairs {exact.min():.1e} to {exact.max():.1e} m apart all have a plane "
                     f"({int((found == dat.PLANE_DOUBLE).sum())} from float64), {cut} of {moves} moves through cut, 0 touched")
    _note("; ".join(lines))


@wp.kernel
def _exact_plane_kernel(points: wp.array2d[wp.vec3], is_vt: int, normal: wp.array[wp.vec3d],
                        point: wp.array[wp.vec3d]):
    """The float64 plane of each pair at rest, unrounded (zero where the pair has none)."""
    k = wp.tid()
    p0, p1, p2, p3 = points[k, 0], points[k, 1], points[k, 2], points[k, 3]
    still = wp.vec3(0.0)
    if is_vt != 0:
        kind, n, plane, exact_n, exact_plane, eps = dat.vt_division_plane_close(p0, still, p1, still, p2, still,
                                                                                p3, still)
    else:
        kind, n, plane, exact_n, exact_plane, eps = dat.ee_division_plane_close(p0, still, p1, still, p2, still,
                                                                                p3, still)
    normal[k] = exact_n
    point[k] = exact_plane


def exact_link(kind, quad):
    """Squared distance of a pair, and the vector from its first primitive to its second where they are
    closest, in rationals of the stored coordinates."""
    def on_segment(p, a, b):
        d = _sub(b, a)
        dd = _dot(d, d)
        t = min(max(_dot(_sub(p, a), d) / dd, 0), 1) if dd else 0
        return _add(a, _mul(d, t))

    if kind == "vt":
        p, a, b, c = (_exact(x) for x in quad)
        links = [_sub(on_segment(p, s, t), p) for s, t in ((a, b), (b, c), (c, a))]
        n = _cross(_sub(b, a), _sub(c, a))
        nn = _dot(n, n)
        if nn:
            foot = _sub(p, _mul(n, _dot(n, _sub(p, a)) / nn))
            if all(_dot(_cross(_sub(t, s), _sub(foot, s)), n) >= 0 for s, t in ((a, b), (b, c), (c, a))):
                links.append(_sub(foot, p))
    else:
        a0, a1, b0, b1 = (_exact(x) for x in quad)
        links = [_sub(on_segment(a0, b0, b1), a0), _sub(on_segment(a1, b0, b1), a1),
                 _sub(b0, on_segment(b0, a0, a1)), _sub(b1, on_segment(b1, a0, a1))]
        da, db, r = _sub(a1, a0), _sub(b1, b0), _sub(a0, b0)
        aa, ee, bb, cc, ff = _dot(da, da), _dot(db, db), _dot(da, db), _dot(da, r), _dot(db, r)
        den = aa * ee - bb * bb
        if den:
            s, t = (bb * ff - cc * ee) / den, (aa * ff - bb * cc) / den
            if 0 < s < 1 and 0 < t < 1:
                links.append(_sub(_add(b0, _mul(db, t)), _add(a0, _mul(da, s))))
    best = min(links, key=lambda w: _dot(w, w))
    return _dot(best, best), best


def level_pairs(rng, kind, name, count):
    """Pairs whose primitives are level with each other but for the rounding of their positions: a vertex
    beside a triangle whose vertices are on a line (the third inside or outside the other two) or nearly
    (``sliver``: off the line, away from the vertex or across), and edges side by side (``parallel``,
    ``opposite``, ``tilted`` by 1e-9 to 1e-5) or end to end on one line. Lengths 1 cm to 3 m, at the origin
    or 1 or 3 m from it, asked 1e-11.5 to 1e-8 of the length apart: float32 positions leave most of them
    about 1e-8 of it apart (1 in 100 under 1e-10). Returns the float32 quads."""
    length = 10 ** rng.uniform(-2.0, np.log10(3.0), (count, 1))
    height = 10 ** rng.uniform(-11.5, -8.0, (count, 1)) * length
    along = _unit(rng.normal(size=(count, 3)))
    side = _unit(np.cross(along, rng.normal(size=(count, 3))))
    across = np.cross(side, along)
    far = rng.choice([0.0, 0.0, 1.0, 3.0], count)[:, None]
    near = _unit(rng.normal(size=(count, 3))) * far + rng.uniform(-1e-3, 1e-3, (count, 3))
    start = near - rng.uniform(0.05, 0.95, (count, 1)) * length * along
    end = start + length * along
    inside = start + rng.uniform(0.2, 0.8, (count, 1)) * (end - start)
    if kind == "vt":
        third = {"inside": inside,
                 "outside": start + rng.choice([-1.0, 1.0], (count, 1)) * rng.uniform(1.2, 2.0, (count, 1)) * (end - start),
                 "sliver away": inside - side * length * 10 ** rng.uniform(-7.0, -3.0, (count, 1)),
                 "sliver across": inside + across * length * 10 ** rng.uniform(-7.0, -3.0, (count, 1))}[name]
        return np.stack((near + side * height, start, end, third), 1).astype(np.float32)
    other = length * rng.uniform(0.3, 1.0, (count, 1))
    b0 = near + side * height - rng.uniform(0.05, 0.95, (count, 1)) * other * along
    b1 = b0 + other * along
    if name == "opposite":
        b0, b1 = b1, b0
    elif name == "tilted":
        b1 = b0 + other * _unit(along + 10 ** rng.uniform(-9.0, -5.0, (count, 1)) * across)
    elif name == "end to end":
        b0 = end + height * along
        b1 = b0 + other * along
    return np.stack((start, end, b0, b1), 1).astype(np.float32)


def test_safety_level_primitives():
    """Edges that are parallel, and triangles that are flat, but for the rounding of their positions, a few
    nanometres from the other primitive (a third of the pairs under one). The float64 search took the normal
    to both directions from their cross product, which is then 1e-7 of their lengths and tilted by its own
    rounding: over a metre the plane missed by a nanometre, and 1 pair in 500 got none, or the one float32
    had made of its own rounding.
    Every pair that is apart (in exact rationals) must get a plane; the float64 plane must separate the two
    primitives exactly; and when either primitive is sent straight at the other, the normal of the plane must
    still separate the two where they end, exactly (heights along it are linear in time, so it then does all
    the way). Only a vertex that is away from the plane, the third of a sliver, moves at all."""
    rng = np.random.default_rng(47)
    lines = []
    for kind, names in (("vt", ("inside", "outside", "sliver away", "sliver across")),
                        ("ee", ("parallel", "opposite", "tilted", "end to end"))):
        first = [0] if kind == "vt" else [0, 1]
        second = [1, 2, 3] if kind == "vt" else [2, 3]
        total, least, went, moves = 0, np.inf, 0, 0
        for name in names:
            quads = level_pairs(rng, kind, name, 500)
            links = [exact_link(kind, quad) for quad in quads]
            apart = np.array([square > 0 for square, _ in links])
            quads = quads[apart]
            distance = np.array([float(square) ** 0.5 for square, _ in links])[apart]
            toward = _unit(np.array([[float(c) for c in link] for _, link in links])[apart])
            found, _normal = planes_of(kind, quads)
            assert (found != dat.PLANE_NONE).all(), (
                f"{kind} {name}: {int((found == dat.PLANE_NONE).sum())} of {len(quads)} pairs that are apart "
                f"have no plane, e.g. one {distance[found == dat.PLANE_NONE].max():.3g} m apart")
            # The pairs that rounding or a tilt took micrometres apart (most of those end to end) have the
            # float32 plane, which other tests cover.
            close = found == dat.PLANE_DOUBLE
            quads, distance, toward = quads[close], distance[close], toward[close]
            k = len(quads)
            normal, point = wp.zeros(k, dtype=wp.vec3d), wp.zeros(k, dtype=wp.vec3d)
            wp.launch(_exact_plane_kernel, k, inputs=[wp.array(quads, dtype=wp.vec3), 1 if kind == "vt" else 0],
                      outputs=[normal, point])
            normal = [_exact(n) for n in normal.numpy()]
            for row, (quad, n, d) in enumerate(zip(quads, normal, point.numpy())):
                heights = [_dot(n, _sub(_exact(x), _exact(d))) for x in quad]
                assert all(heights[i] > 0 for i in first) and all(heights[i] < 0 for i in second), (
                    f"{kind} {name}: the plane of pair {row}, {distance[row]:.3g} m apart, does not separate it")
            for size in (1.0e-5, 1.0e-3):
                for movers, sign in ((first, 1.0), (second, -1.0)):
                    disp = np.zeros((k, 4, 3))
                    disp[:, movers] = sign * size * toward[:, None, :]
                    _fractions, moved = isolated_projection(kind, quads, disp)
                    for row in np.nonzero((moved != quads).any(axis=(1, 2)))[0]:
                        heights = [_dot(normal[row], _exact(x)) for x in moved[row]]
                        assert min(heights[i] for i in first) > max(heights[i] for i in second), (
                            f"{kind} {name}: pair {row}, {distance[row]:.3g} m apart, sent {size} m at each "
                            f"other, ends across its plane")
                        went += 1
                    moves += k
            total += k
            least = min(least, distance.min())
        assert total > 1400, f"{kind}: only {total} of 2000 pairs are left to float64"
        lines.append(f"{kind}: {total} pairs from {least:.1e} m apart all have a float64 plane that separates "
                     f"them exactly, also after each of {moves} moves at each other ({went} moved a vertex)")
    _note("; ".join(lines))


def test_safety_slide_along_the_plane():
    """A vertex a nanometre or less above the inside of a triangle 0.3 to 3 m wide slides 8 mm per step along
    the float32 rounding of its division plane, toward where the face rises above that plane (and a quarter as
    much away from it, so that a vertex closer to the plane than the tolerance may move). Clipped against the
    rounded normal, the vertex stayed on its side of the plane and went through the face; it is now clipped
    against the float64 plane. No vertex that starts 1e-10 m or more from the face may touch it (float64
    continuous check, then the side of the face in exact rationals). The bound is a measured one: closer
    than that, the float32 rounding of the position reached can be on the other side of the face (it was
    for 2 of the 144 closer vertices), and from 1e-10 m no vertex crossed in the seeds tried."""
    rng = np.random.default_rng(7)
    k, steps, slide = 3000, 32, 0.008
    along = _unit(rng.normal(size=(k, 3)))
    across = _unit(np.cross(along, rng.normal(size=(k, 3))))
    up = np.cross(along, across)
    size = 10 ** rng.uniform(np.log10(0.3), np.log10(3.0), (k, 1))
    corner = rng.uniform(-1e-3, 1e-3, (k, 3))
    height = 10 ** rng.uniform(-10.0, -8.0, (k, 1))
    x = np.stack((corner + 0.03 * size * (along + across) + height * up, corner, corner + size * along,
                  corner + size * across), 1).astype(np.float32)
    start = np.abs(point_triangle_distance(*(x.astype(np.float64)[:, j] for j in range(4))))
    watched = start >= 1.0e-10
    assert watched.sum() > 500, f"only {int(watched.sum())} vertices start 1e-10 m or more from their face"
    ids = np.arange(4 * k).reshape(k, 4)
    crossed = np.zeros(k, bool)
    moved_steps = 0
    for _ in range(steps):
        found, rounded = planes_of("vt", x)
        q = x.astype(np.float64)
        rounded = _unit(rounded.astype(np.float64) + (found == 0)[:, None])
        face = _unit(np.cross(q[:, 2] - q[:, 1], q[:, 3] - q[:, 1]))
        face *= np.sign((face * (q[:, 0] - q[:, 1])).sum(1))[:, None]
        sink = -(face - (face * rounded).sum(1, keepdims=True) * rounded)  # in the rounded plane, toward the face
        tilt = np.linalg.norm(sink, axis=1, keepdims=True)
        sink = np.where(tilt > 0.0, sink / np.maximum(tilt, 1e-300), 0.0)
        disp = np.zeros((k, 4, 3))
        disp[:, 0] = np.where((found != 0)[:, None] & ~crossed[:, None], slide * sink + 0.25 * slide * tilt * rounded, 0.0)
        _fractions, moved = isolated_projection("vt", x, disp)
        moved_steps += int((moved[:, 0] != x[:, 0]).any(1).sum())
        gap = ccd_min_distance("vt", q.reshape(-1, 3), moved.reshape(-1, 3).astype(np.float64), ids)
        hit = ~crossed & (gap <= np.maximum(1e-6 * start, 1e-15 * np.maximum(1.0, np.abs(q).max((1, 2)))))
        for i in np.nonzero(hit)[0]:  # a contact of the continuous check is a change of side, exactly
            assert exact_side_of_face(*x[i]) != exact_side_of_face(*moved[i]), f"pair {i}: contact without a side change"
        crossed |= hit
        x = moved
    assert not (crossed & watched).any(), (f"{int((crossed & watched).sum())} of {int(watched.sum())} vertices went "
                                           f"through their face, e.g. one from {start[crossed & watched].max():.3g} m")
    _note(f"{int(watched.sum())} vertices from 1e-10 m or more ({start[watched].min():.1e} to {start[watched].max():.1e}) "
          f"x {steps} steps of 8 mm: 0 through the face; {int((crossed & ~watched).sum())} of {int((~watched).sum())} "
          f"closer ones through; {moved_steps / k:.1f} steps moved per vertex")


def test_non_finite_positions():
    """A pair with a non-finite position imposes nothing: the fractions of its four vertices stay 1. (The
    minimum and maximum of the float64 search skip a NaN, so the search certified a gap past a NaN vertex and
    the three finite vertices of the pair were stopped.)"""
    rng = np.random.default_rng(37)
    cases = controls = 0
    for kind in ("vt", "ee"):
        quads, disps = random_pair_inputs(rng, kind, 400)
        quads, disps = np.asarray(quads, np.float32), np.asarray(disps, np.float32)
        fractions, _moved = isolated_projection(kind, quads, disps)
        cut = (fractions < 1.0).any(1)
        assert cut.sum() > 50, f"{kind}: only {int(cut.sum())} control pairs are cut"
        controls += int(cut.sum())
        quads, disps = quads[cut], disps[cut]
        for bad in (np.nan, np.inf, -np.inf):
            for vertex in range(4):
                for axis in range(3):
                    broken = quads.copy()
                    broken[:, vertex, axis] = bad
                    fractions, moved = isolated_projection(kind, broken, disps)
                    assert (fractions == 1.0).all(), (f"{kind}: {int((fractions < 1.0).any(1).sum())} pairs with "
                                                      f"vertex {vertex} at {bad} still cut a vertex")
                    others = [j for j in range(4) if j != vertex]
                    assert np.isfinite(moved[:, others]).all(), f"{kind}: a finite vertex became non-finite"
                    cases += len(broken)
    _note(f"{cases} pairs with one non-finite coordinate leave all fractions at 1 ({controls} of them cut when finite)")


def degenerate_soup(rng, share, cells=(4, 3, 4), cell=0.012, margin=1.0e-4):
    """``triangle_soup`` (its rest state) and a start state where a ``share`` of the triangles are degenerate:
    needles (two coincident vertices), segments (a vertex on the line of the other two) and points. Returns
    ``(rest, faces, state, ties)``; ``ties`` are the coincident vertex pairs."""
    rest, faces = triangle_soup(rng, cells, cell, margin)
    state = rest.astype(np.float64).copy()
    ties = []
    for a, b, c in faces:
        r = rng.random()
        if r < share / 3.0:
            state[b] = state[a]
            ties.append((a, b))
        elif r < 2.0 * share / 3.0:
            state[c] = state[a] + rng.uniform(-0.5, 1.5) * (state[b] - state[a])
        elif r < share:
            state[b] = state[c] = state[a]
            ties += [(a, b), (a, c)]
    return rest, faces, state, np.asarray(ties, np.int64).reshape(-1, 2)


def test_safety_degenerate_and_far():
    """Safety (as in ``test_safety_random_steps``) from states with degenerate triangles (needles, segments,
    points, kept degenerate by moving coincident vertices together), and at the demo's coordinates (a 6 m
    sheet: up to 3 m from the origin, where float32 resolves about 0.24 um and eps is 1.4 um)."""
    rng = np.random.default_rng(12)
    lines = []
    far = np.array([2.9, -1.7, 2.9])
    for share, offset in ((0.6, np.zeros(3)), (0.9, far)):
        rest, faces, state, ties = degenerate_soup(rng, share)
        for listed, iterations, step, press in (("all", 25, 0.006, False), ("near", 25, 0.003, True)):
            line = _safety_run(f"degenerate {share:.1f}", (state + offset).astype(np.float32), faces, rng,
                               query_radius=0.02, listed=listed, iterations=iterations, step=step, press=press,
                               rest=rest, ties=ties)
            lines.append(line + (" (pressed)" if press else "") + (" at 3 m" if offset.any() else ""))
    for name, (positions, faces) in (("stacked", stacked_sheets(rng)),
                                     ("folded4", accordion(rng, layers=4, columns=5, rows=4))):
        moved = (positions.astype(np.float64) + far).astype(np.float32)
        lines.append(_safety_run(name, moved, faces, rng, query_radius=0.02, listed="near", iterations=40,
                                 step=0.006) + " at 3 m")
        lines.append(_safety_run(name, moved, faces, rng, query_radius=0.02, listed="near", iterations=25,
                                 step=0.003, press=True) + " (pressed) at 3 m")
    _note("\n    " + "\n    ".join(lines))


def test_graph_capture():
    """A captured projection replayed with new inputs equals the eager launches."""
    rng = np.random.default_rng(7)
    positions, faces = stacked_sheets(rng, count=2, size=6)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b, capacity=(len(vt_v) + 7, len(ee_a) + 5))
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    origin, anchor = vec3_array(positions), vec3_array(positions)
    proposed = wp.zeros(model.vertex_count, dtype=wp.vec3)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    solver.project(proposed, origin, anchor, pairs, out)  # load the modules before the capture
    with wp.ScopedCapture() as capture:
        solver.project(proposed, origin, anchor, pairs, out)
    for k in range(3):
        step = rng.normal(0.0, 0.004 * (k + 1), positions.shape)
        step[: len(step) // 2] *= 0.1
        wp.copy(proposed, vec3_array(positions + step))
        wp.capture_launch(capture.graph)
        replay, flag = out.numpy().copy(), solver.refresh.numpy()[0]
        eager_out = wp.zeros_like(out)
        solver.project(proposed, origin, anchor, pairs, eager_out)
        assert np.array_equal(replay, eager_out.numpy()) and flag == solver.refresh.numpy()[0]
        assert (solver.fractions.numpy() < 1.0).any()
    _note("3 replays equal the eager launches")


def test_close_list_is_not_made_in_a_capture():
    """The list of close pairs is made on the first truncation with a pair list: inside a capture it would
    be the graph's memory, unreadable until the graph runs (an illegal access that ends the CUDA context)
    and gone with the graph. That is refused; and pair lists that grow a little each time do not leave a
    list behind each."""
    rng = np.random.default_rng(17)
    positions, faces = stacked_sheets(rng, count=2, size=6)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    origin, anchor = vec3_array(positions), vec3_array(positions)
    proposed = vec3_array(positions + rng.normal(0.0, 0.004, positions.shape))
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    reference = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    reference.project(proposed, origin, anchor, pairs_on_device(vt_v, vt_f, ee_a, ee_b), out)
    expected = out.numpy().copy()
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    for extra in (0, 40):  # the first list, then a longer one
        pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b, capacity=(len(vt_v) + extra, len(ee_a) + extra))
        refused = False
        try:
            with wp.ScopedCapture():
                solver.project(proposed, origin, anchor, pairs, out)
        except RuntimeError:
            refused = True
        assert refused, f"a capture made the list of close pairs (pair lists {extra} entries longer)"
        solver.project(proposed, origin, anchor, pairs, out)  # eagerly: the lists are made
        with wp.ScopedCapture() as capture:
            solver.project(proposed, origin, anchor, pairs, out)
        out.zero_()
        wp.capture_launch(capture.graph)
        assert np.array_equal(out.numpy(), expected)
    made = len(solver._retired)
    for extra in range(41, 141):
        pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b, capacity=(len(vt_v) + extra, len(ee_a) + extra))
        solver.project(proposed, origin, anchor, pairs, out)
    assert np.array_equal(out.numpy(), expected)
    assert len(solver._retired) - made <= 2, f"{len(solver._retired) - made} lists retired by 100 longer pair lists"
    _note("refused in a capture, twice; 100 pair lists one entry longer each: "
          f"{len(solver._retired) - made} lists retired")


def test_capture_replays_other_data():
    """Graphs captured once and replayed with other data: other origin, anchor, proposal, pair lists and counts
    (full, partial, empty, over the capacity, with garbage past the count), and a step written into
    ``displacement`` directly. Each replay equals eager launches on exact-size lists of the valid entries."""
    rng = np.random.default_rng(13)
    positions, faces = stacked_sheets(rng, count=2, size=6)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    cap_vt, cap_ee = len(vt_v) + 9, len(ee_a) + 4
    pairs = pairs_on_device([], [], [], [], counts=(0, 0), capacity=(cap_vt, cap_ee))
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    origin, anchor = vec3_array(positions), vec3_array(positions)
    proposed = wp.zeros(model.vertex_count, dtype=wp.vec3)
    out, applied = wp.zeros(model.vertex_count, dtype=wp.vec3), wp.zeros(model.vertex_count, dtype=wp.vec3)

    def direct():
        solver.begin_from_displacement()
        solver.truncate(origin, pairs.vt_vertex, pairs.vt_face, pairs.ee_first, pairs.ee_second, pairs.pair_counts)
        solver.apply(origin, anchor, out, applied)

    solver.project(proposed, origin, anchor, pairs, out, applied)  # load the modules before the captures
    with wp.ScopedCapture() as by_proposal:
        solver.project(proposed, origin, anchor, pairs, out, applied)
    with wp.ScopedCapture() as by_displacement:
        direct()

    def fill(arr, values, garbage_hi):
        host = rng.integers(-3, garbage_hi + 3, arr.shape[0]).astype(np.int32)  # garbage, out-of-range included
        host[:len(values)] = values
        wp.copy(arr, wp.array(host, dtype=wp.int32))

    lines = []
    scenarios = ["full", "head", "empty", "over capacity", "negative"]
    for k, scenario in enumerate(scenarios * 2):
        # New state: both sheets shifted together (still apart), anchors a little behind, a new proposal.
        x0 = positions.astype(np.float64) + rng.normal(0.0, 0.01, 3)
        x0[:, 1] += rng.uniform(-2e-4, 2e-4, len(x0))
        a0 = x0 + rng.normal(0.0, 0.002, x0.shape)
        step = rng.normal(0.0, 0.004, x0.shape)
        step[model.vertex_count // 2:, 1] -= 0.006
        o_vt, o_ee = rng.permutation(len(vt_v)), rng.permutation(len(ee_a))
        n_vt, n_ee = {"full": (len(vt_v), len(ee_a)), "head": (len(vt_v) // 3, len(ee_a) // 2), "empty": (0, 0),
                      "over capacity": (len(vt_v), len(ee_a)), "negative": (0, 0)}[scenario]
        fill(pairs.vt_vertex, vt_v[o_vt][:n_vt], model.vertex_count)
        fill(pairs.vt_face, vt_f[o_vt][:n_vt], model.face_count)
        fill(pairs.ee_first, ee_a[o_ee][:n_ee], model.edge_count)
        fill(pairs.ee_second, ee_b[o_ee][:n_ee], model.edge_count)
        counts = {"over capacity": (cap_vt + 500, cap_ee + 500), "negative": (-1, -7)}.get(scenario, (n_vt, n_ee))
        if scenario == "over capacity":  # every entry up to the capacity is then valid
            fill(pairs.vt_vertex, np.concatenate((vt_v[o_vt], vt_v[:9])), 0)
            fill(pairs.vt_face, np.concatenate((vt_f[o_vt], vt_f[:9])), 0)
            fill(pairs.ee_first, np.concatenate((ee_a[o_ee], ee_a[:4])), 0)
            fill(pairs.ee_second, np.concatenate((ee_b[o_ee], ee_b[:4])), 0)
            n_vt, n_ee = cap_vt, cap_ee
        wp.copy(pairs.pair_counts, wp.array(np.asarray(counts, np.int32), dtype=wp.int32))
        wp.copy(origin, vec3_array(x0))
        wp.copy(anchor, vec3_array(a0))
        use_displacement = k >= len(scenarios)
        if use_displacement:
            wp.copy(solver.displacement, vec3_array(step))
            wp.capture_launch(by_displacement.graph)
        else:
            wp.copy(proposed, vec3_array(x0 + step))
            wp.capture_launch(by_proposal.graph)
        got = (out.numpy().copy(), applied.numpy().copy(), solver.fractions.numpy().copy(), solver.refresh.numpy()[0])
        # Eager reference on exact-size lists holding only the valid entries.
        exact = pairs_on_device(pairs.vt_vertex.numpy()[:n_vt], pairs.vt_face.numpy()[:n_vt],
                                pairs.ee_first.numpy()[:n_ee], pairs.ee_second.numpy()[:n_ee])
        if use_displacement:
            wp.copy(solver.displacement, vec3_array(step))
            solver.begin_from_displacement()
        else:
            solver.begin(vec3_array(x0 + step), origin)
        ref_out, ref_applied = wp.zeros_like(out), wp.zeros_like(applied)
        solver.truncate(origin, exact.vt_vertex, exact.vt_face, exact.ee_first, exact.ee_second, exact.pair_counts)
        solver.apply(origin, anchor, ref_out, ref_applied)
        ref = (ref_out.numpy(), ref_applied.numpy(), solver.fractions.numpy(), solver.refresh.numpy()[0])
        assert all(np.array_equal(g, r) for g, r in zip(got, ref)), f"replay {k} ({scenario}) differs from eager"
        # The flag of this projection only (begin resets it), by the release's rule.
        _pos, _budget, ref_flag, fragile = r_apply(origin.numpy(), solver.displacement.numpy(), got[2],
                                                   anchor.numpy(), solver.ball_radius)
        if (ref_flag & ~fragile).any() or not fragile.any():
            assert got[3] == int(ref_flag.any()), f"replay {k} ({scenario}): refresh {got[3]}"
        cut = int((got[2] < 1.0).sum())
        if scenario in ("full", "over capacity"):
            assert cut > 0, f"replay {k} ({scenario}): nothing truncated"
        if scenario in ("empty", "negative"):
            assert cut == 0
        lines.append(f"{scenario}{' (displacement)' if use_displacement else ''}: {cut} cut, refresh {got[3]}")
    _note(f"{2 * len(scenarios)} replays equal eager launches: " + "; ".join(lines))


def test_extreme_displacements():
    """Finite displacements from 1e-30 m to 3e38 m (near the float32 maximum): no NaN, fractions in [0, 1], the
    ball holds, no contact (float64 continuous check of every pair), and the refresh flag follows the release's
    rule; with the ball disabled (radius 850 m) the truncation alone keeps the sheets apart. (A fraction of a
    huge step can be a float32 subnormal; its rounding moves a vertex at most FLT_TRUE_MIN * FLT_MAX = 0.5 um
    past its stop, inside the eps band of at least 1 um.)"""
    rng = np.random.default_rng(14)
    positions, faces = stacked_sheets(rng, count=2, size=5)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    vt_q, ee_q = pair_quads(model.faces, model.edges, (vt_v, vt_f), (ee_a, ee_b))
    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
    x0 = positions.astype(np.float64)
    origin = vec3_array(positions)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    worst, flagged = np.inf, 0
    for query_radius in (0.02, 2.0e3):
        solver = dat.DAT(model, query_radius=query_radius, gamma=GAMMA)
        for magnitude in (1e-30, 1e-12, 1e-3, 1e10, 1e19, 1e20, 1e30, 1e37, 3e38):
            d = rng.normal(size=positions.shape)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            d[model.vertex_count // 2:, 1] = -np.abs(d[model.vertex_count // 2:, 1])  # the upper sheet comes down
            d = (d * magnitude).astype(np.float32)
            assert np.isfinite(d).all()
            for path in ("proposal", "displacement"):
                if path == "proposal":  # displacement = proposed - origin (zero when below float32 resolution)
                    solver.project(vec3_array(x0 + d), origin, origin, pairs, out)
                else:
                    wp.copy(solver.displacement, vec3_array(d))
                    solver.begin_from_displacement()
                    solver.truncate(origin, pairs.vt_vertex, pairs.vt_face, pairs.ee_first, pairs.ee_second,
                                    pairs.pair_counts)
                    solver.apply(origin, origin, out)
                x1 = out.numpy().astype(np.float64)
                f = solver.fractions.numpy()
                label = f"radius {query_radius:g}, |d| {magnitude:g}, from the {path}"
                assert np.isfinite(x1).all() and np.isfinite(f).all() and (f >= 0.0).all() and (f <= 1.0).all(), label
                reach = np.linalg.norm(x1 - x0, axis=1)
                bound = min(solver.ball_radius, 2.0 * magnitude)
                assert reach.max() <= bound * (1 + 1e-5) + 4e-7 * np.abs(x1).max(), f"{label}: moved {reach.max():.3g}"
                gap = min(ccd_min_distance("vt", x0, x1, vt_q).min(), ccd_min_distance("ee", x0, x1, ee_q).min())
                assert gap > 1e-9, f"{label}: contact ({gap:.3g})"
                worst = min(worst, gap)
                # The flag follows the release's rule on the displacement and fractions actually used.
                _pos, _budget, ref_flag, fragile = r_apply(positions, solver.displacement.numpy(), f, positions,
                                                           solver.ball_radius)
                flag = solver.refresh.numpy()[0]
                if (ref_flag & ~fragile).any():
                    assert flag == 1, f"{label}: refresh not raised"
                elif not fragile.any():
                    assert flag == 0, f"{label}: refresh raised"
                flagged += int(flag)
    _note(f"9 magnitudes x 2 radii x 2 paths, closest {worst * 1e6:.1f} um, refresh raised in {flagged} of 36")


def test_bad_indices_and_empty_lists():
    """Out-of-range indices in the lists are skipped; lists of capacity 0 work eagerly and in a graph; ``begin``
    with ``proposed`` aliasing ``displacement``."""
    rng = np.random.default_rng(15)
    positions, faces = stacked_sheets(rng, count=2, size=5)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA)
    origin = vec3_array(positions)
    step = rng.normal(0.0, 0.003, positions.shape)
    step[model.vertex_count // 2:, 1] -= 0.006
    proposed = vec3_array(positions + step)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)

    solver.project(proposed, origin, origin, pairs_on_device(vt_v, vt_f, ee_a, ee_b), out)
    clean, clean_f = out.numpy().copy(), solver.fractions.numpy().copy()
    assert (clean_f < 1.0).any()
    # The same valid pairs, interleaved with pairs that have one bad index each.
    n, t, e = model.vertex_count, model.face_count, model.edge_count
    bad_vt = [(-1, 0), (n, 0), (0, -1), (0, t), (2 ** 31 - 1, 0), (0, -2 ** 31)]
    bad_ee = [(-1, 1), (0, e), (e, 0), (0, -5), (2 ** 31 - 1, 0)]
    vv = np.concatenate((np.array([b[0] for b in bad_vt]), vt_v))
    vf = np.concatenate((np.array([b[1] for b in bad_vt]), vt_f))
    ea = np.concatenate((ee_a, np.array([b[0] for b in bad_ee])))
    eb = np.concatenate((ee_b, np.array([b[1] for b in bad_ee])))
    solver.project(proposed, origin, origin, pairs_on_device(vv.astype(np.int32), vf.astype(np.int32),
                                                             ea.astype(np.int32), eb.astype(np.int32)), out)
    assert np.array_equal(out.numpy(), clean) and np.array_equal(solver.fractions.numpy(), clean_f)

    # Capacity-0 lists: no truncation launch, same result as empty lists, and capturable.
    empty = SimpleNamespace(vt_vertex=wp.zeros(0, dtype=wp.int32), vt_face=wp.zeros(0, dtype=wp.int32),
                            ee_first=wp.zeros(0, dtype=wp.int32), ee_second=wp.zeros(0, dtype=wp.int32),
                            pair_counts=wp.array(np.array([5, 5], np.int32), dtype=wp.int32))
    solver.project(proposed, origin, origin, empty, out)
    free = out.numpy().copy()
    solver.project(proposed, origin, origin, pairs_on_device([], [], [], [], counts=(0, 0)), out)
    assert np.array_equal(out.numpy(), free) and (solver.fractions.numpy() == 1.0).all()
    with wp.ScopedCapture() as capture:
        solver.project(proposed, origin, origin, empty, out)
    out.zero_()
    wp.capture_launch(capture.graph)
    assert np.array_equal(out.numpy(), free)

    # begin() with proposed aliasing displacement.
    wp.copy(solver.displacement, proposed)
    solver.begin(solver.displacement, origin)
    assert np.allclose(solver.displacement.numpy(), (positions + step).astype(np.float32) - positions, atol=1e-7)
    _note(f"{len(bad_vt)} VT and {len(bad_ee)} EE bad pairs skipped; capacity-0 lists eager and captured")


def _stacked_pairs(model, nx, ny, spacing, gap, rq):
    """Exact VT and EE pairs between two aligned sheets ``gap`` apart, from one template per vertex / edge."""
    cells = (nx - 1) * (ny - 1)
    nv = nx * ny
    grid = lambda i, j: np.array([i * spacing, 0.0, j * spacing])  # noqa: E731
    tri_offsets = []
    for oi in range(-3, 3):
        for oj in range(-3, 3):
            corners = [(oi, oj), (oi + 1, oj + 1), (oi + 1, oj)], [(oi, oj), (oi, oj + 1), (oi + 1, oj + 1)]
            for kind, tri in enumerate(corners):
                q = np.array([[0.0, gap, 0.0]] + [grid(*c) for c in tri])[None]
                if quad_distance("vt", q)[0] < rq:
                    tri_offsets.append((oi, oj, kind))
    vt_v, vt_f = [], []
    j, i = np.divmod(np.arange(nv), nx)
    for oi, oj, kind in tri_offsets:
        ci, cj = i + oi, j + oj
        ok = (ci >= 0) & (ci < nx - 1) & (cj >= 0) & (cj < ny - 1)
        face = kind * cells + cj[ok] * (nx - 1) + ci[ok]
        vertex = np.flatnonzero(ok)
        for sheet in (0, 1):  # vertex of one sheet against the faces of the other
            vt_v.append(vertex + sheet * nv)
            vt_f.append(face + (1 - sheet) * 2 * cells)
    kinds = ((1, 0), (0, 1), (1, 1))  # horizontal, vertical, diagonal edges from (i, j)
    ee_offsets = []
    for k1, (u1, w1) in enumerate(kinds):
        for k2, (u2, w2) in enumerate(kinds):
            for oi in range(-3, 4):
                for oj in range(-3, 4):
                    q = np.array([grid(0, 0), grid(u1, w1), grid(oi, oj) + (0, gap, 0), grid(oi + u2, oj + w2) + (0, gap, 0)])
                    if quad_distance("ee", q[None])[0] < rq:
                        ee_offsets.append((k1, k2, oi, oj))
    keys = model.edges[:, 0].astype(np.int64) * model.vertex_count + model.edges[:, 1]
    ee_a, ee_b = [], []
    for k1, k2, oi, oj in ee_offsets:
        (u1, w1), (u2, w2) = kinds[k1], kinds[k2]
        ok = (i + u1 < nx) & (j + w1 < ny) & (i + oi >= 0) & (j + oj >= 0) & (i + oi + u2 < nx) & (j + oj + w2 < ny)
        a0 = j[ok] * nx + i[ok]
        a1 = (j[ok] + w1) * nx + i[ok] + u1
        b0 = nv + (j[ok] + oj) * nx + i[ok] + oi
        b1 = nv + (j[ok] + oj + w2) * nx + i[ok] + oi + u2
        ka = np.minimum(a0, a1).astype(np.int64) * model.vertex_count + np.maximum(a0, a1)
        kb = np.minimum(b0, b1).astype(np.int64) * model.vertex_count + np.maximum(b0, b1)
        ee_a.append(np.searchsorted(keys, ka))
        ee_b.append(np.searchsorted(keys, kb))
    vt_v, vt_f = np.concatenate(vt_v).astype(np.int32), np.concatenate(vt_f).astype(np.int32)
    ee_a, ee_b = np.concatenate(ee_a), np.concatenate(ee_b)
    return vt_v, vt_f, np.minimum(ee_a, ee_b).astype(np.int32), np.maximum(ee_a, ee_b).astype(np.int32)


def test_timing_stacked_sheets():
    """TIMING RUN (the one large test): two 401 x 201 sheets 5 mm apart (161,202 vertices, the demo's size),
    query radius 18 mm, every VT / EE pair between the sheets listed; one projection replayed from a CUDA
    graph. Then with a part of the upper sheet 1 um above the lower one: its pairs go through the float64
    pass, which a pressed fold exercises (0.05 % of the pairs of a pressed stack, measured)."""
    nx, ny, spacing, gap, rq = 401, 201, 0.015, 0.005, 0.018
    p0, f0 = grid_mesh(nx, ny, spacing)
    p1, f1 = grid_mesh(nx, ny, spacing, origin=(0.0, gap, 0.0))
    positions, faces = merge_meshes([(p0, f0), (p1, f1)])
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = _stacked_pairs(model, nx, ny, spacing, gap, rq)
    # Spot check of the template pairs against the exact distance.
    rng = np.random.default_rng(8)
    sample = rng.integers(0, len(vt_v), 2000)
    q = np.concatenate((positions[vt_v[sample], None], positions[faces[vt_f[sample]]]), 1).astype(np.float64)
    assert (quad_distance("vt", q) < rq).all()
    sample = rng.integers(0, len(ee_a), 2000)
    q = np.concatenate((positions[model.edges[ee_a[sample]]], positions[model.edges[ee_b[sample]]]), 1)
    assert (quad_distance("ee", q.astype(np.float64)) < rq).all() and (ee_a < ee_b).all()

    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
    solver = dat.DAT(model, query_radius=rq, gamma=GAMMA)
    origin, anchor = vec3_array(positions), vec3_array(positions)
    proposed = wp.zeros(model.vertex_count, dtype=wp.vec3)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    solver.project(proposed, origin, anchor, pairs, out)
    with wp.ScopedCapture() as capture:
        solver.project(proposed, origin, anchor, pairs, out)
    no_pairs = pairs_on_device([], [], [], [])
    with wp.ScopedCapture() as bare:
        solver.project(proposed, origin, anchor, no_pairs, out)

    def timed(graph, reps=50):
        wp.capture_launch(graph)
        wp.synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            wp.capture_launch(graph)
        wp.synchronize()
        return (time.perf_counter() - start) / reps * 1e3

    lines = [f"{model.vertex_count} vertices, {len(vt_v)} VT + {len(ee_a)} EE pairs"]
    top = np.arange(model.vertex_count) >= nx * ny
    for label, sigma, fall in (("random steps of 0.5 mm", 0.0005, 0.0), ("random steps of 5 mm", 0.005, 0.0),
                               ("upper sheet falling 8 mm through the lower", 0.0005, 0.008)):
        step = rng.normal(0.0, sigma, positions.shape)
        step[top, 1] -= fall
        wp.copy(proposed, vec3_array(positions + step))
        bare_ms = timed(bare.graph)
        full_ms = timed(capture.graph)
        cut = int((solver.fractions.numpy() < 1.0).sum())
        lines.append(f"{label}: projection {full_ms:.3f} ms (without pairs {bare_ms:.3f} ms), {cut} vertices cut")
    step = rng.normal(0.0, 0.0005, positions.shape)
    for share in (0.02, 0.1, 1.0):
        pressed = positions.copy()
        pressed[top & (positions[:, 0] <= share * (nx - 1) * spacing), 1] = 1.0e-6
        wp.copy(origin, vec3_array(pressed))
        wp.copy(anchor, origin)
        wp.copy(proposed, vec3_array(pressed + step))
        full_ms = timed(capture.graph)
        cut = int((solver.fractions.numpy() < 1.0).sum())
        lines.append(f"{share:.0%} of the upper sheet 1 um above the lower, random steps of 0.5 mm: projection "
                     f"{full_ms:.3f} ms, {cut} vertices cut")
    _note("\n    " + "\n    ".join(lines))


def test_close_pass_strides():
    """Every pair left to the float64 pass is decided when its list is longer than the threads of that pass:
    isolated pairs all 0.1 um apart (a vertex above its triangle, an edge above another), each moving 1 mm
    through, with ``dat.CLOSE_THREADS`` lowered so that a thread has several entries. Every moving vertex is
    cut, and the fractions equal those of one thread per entry."""
    saved = dat.CLOSE_THREADS
    checked = 0
    try:
        for size in (1, 7, 8, 9, 16, 17, 33, 129, 1000):
            i = np.arange(size)
            base = np.stack([(i % 40) * 0.01, (i // 40) * 0.01, np.zeros(size)], 1)
            for kind in ("vt", "ee"):
                if kind == "vt":
                    pos = np.stack([base + [0.001, 0.001, 1.0e-7], base, base + [0.004, 0, 0], base + [0, 0.004, 0]], 1)
                    prims = (4 * i[:, None] + np.array([1, 2, 3])).astype(np.int32)
                    first, second = (4 * i).astype(np.int32), i.astype(np.int32)
                    moving = [4 * i]
                else:
                    a0 = base + [0, 0.002, 1.0e-7]
                    pos = np.stack([a0, a0 + [0.004, 0, 0], base + [0.002, 0, 0], base + [0.002, 0.004, 0]], 1)
                    prims = np.stack([4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3], 1).reshape(-1, 2).astype(np.int32)
                    first, second = (2 * i).astype(np.int32), (2 * i + 1).astype(np.int32)
                    moving = [4 * i, 4 * i + 1]
                disp = np.zeros_like(pos)
                for m in moving:
                    disp.reshape(-1, 3)[m, 2] = -1.0e-3
                origin, displacement = vec3_array(pos.reshape(-1, 3)), vec3_array(disp.reshape(-1, 3))
                table = wp.array(prims, dtype=wp.int32)
                fa, fb = wp.array(first, dtype=wp.int32), wp.array(second, dtype=wp.int32)
                counts = wp.array([size, size], dtype=wp.int32)
                results = []
                for floor in (16, size):
                    dat.CLOSE_THREADS = floor
                    threads = dat._close_threads(size, fa, dat.close_list(size))
                    assert threads == (size if floor == size else max(min(size, 16), -(-size // dat.CLOSE_SHARE))), (
                        f"{kind}, {size} pairs: {threads} threads with a floor of {floor}")
                    fractions = wp.ones(4 * size, dtype=wp.float32)
                    launch_pairs(kind, size, origin, displacement, table, fa, fb, counts, fractions)
                    results.append(fractions.numpy())
                for m in moving:
                    assert (results[0][m] < 1.0).all(), f"{kind}, {size} pairs: {(results[0][m] >= 1.0).sum()} not cut"
                assert np.array_equal(results[0], results[1]), f"{kind}, {size} pairs: fractions differ"
                checked += size
    finally:
        dat.CLOSE_THREADS = saved
    _note(f"{checked} close pairs over 16 threads, all cut")


def test_float32_pass_strides():
    """The float32 passes of the truncation (``dat.truncate_vt``, ``dat.truncate_ee``) loop over the pairs below the
    count with `broadphase.pair_threads` threads: the fractions are those of one thread per entry, also with fewer
    threads than pairs (``PAIR_THREADS_PER_SM`` lowered to 1) and with a list three times longer than its pairs."""
    from nedo_warp import broadphase
    rng = np.random.default_rng(11)
    positions, faces = stacked_sheets(rng, count=3, size=8, gap=0.0015)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    disp = rng.normal(0.0, 0.002, positions.shape).astype(np.float32)
    origin, displacement = vec3_array(positions), vec3_array(disp)
    counts = (len(vt_v), len(ee_a))

    def one_thread_per_entry():
        fractions = wp.ones(model.vertex_count, dtype=wp.float32)
        pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
        for kernel, close_kernel, primitives, first, second, size in (
                (dat.truncate_vt, dat.truncate_vt_close, model.faces_wp, pairs.vt_vertex, pairs.vt_face, counts[0]),
                (dat.truncate_ee, dat.truncate_ee_close, model.edges_wp, pairs.ee_first, pairs.ee_second, counts[1])):
            close = dat.close_list(size)
            wp.launch(kernel, size, inputs=[origin, displacement, primitives, first, second, pairs.pair_counts,
                                            GAMMA, size], outputs=[fractions, close])
            threads = dat._close_threads(size, first, close)
            wp.launch(close_kernel, threads, inputs=[origin, displacement, primitives, first, second, GAMMA, close,
                                                     threads], outputs=[fractions])
        return fractions.numpy()

    def launched(capacity_scale):
        fractions = wp.ones(model.vertex_count, dtype=wp.float32)
        capacity = (capacity_scale * counts[0], capacity_scale * counts[1])
        pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b, counts=counts, capacity=capacity)
        launch_pairs("vt", capacity[0], origin, displacement, model.faces_wp, pairs.vt_vertex, pairs.vt_face,
                     pairs.pair_counts, fractions)
        launch_pairs("ee", capacity[1], origin, displacement, model.edges_wp, pairs.ee_first, pairs.ee_second,
                     pairs.pair_counts, fractions)
        return fractions.numpy()

    reference = one_thread_per_entry()
    assert (reference < 1.0).any(), "the steps should be truncated"
    saved = broadphase.PAIR_THREADS_PER_SM
    try:
        results = {"default": launched(1), "longer list": launched(3)}
        broadphase.PAIR_THREADS_PER_SM = 1
        few = broadphase.pair_threads(counts[1], wp.get_device())
        results["fewer threads"] = launched(1)
        results["fewer threads, longer list"] = launched(3)
    finally:
        broadphase.PAIR_THREADS_PER_SM = saved
    assert few < counts[1], f"{few} threads for {counts[1]} pairs: the loop is not tried"
    for name, fractions in results.items():
        assert np.array_equal(fractions, reference), (
            f"{name}: {(fractions != reference).sum()} fractions differ from one thread per entry")
    _note(f"{counts[0]} VT and {counts[1]} EE pairs, {(reference < 1.0).sum()} of {model.vertex_count} vertices "
          f"truncated; {few} threads at the fewest")


# ==============================================================================================================
# The slide (dat.launch_slide): a step keeps its part along the division planes
# ==============================================================================================================


def slide_pairs(origin, displacement, faces, edges, pairs, fractions, passes=None):
    """`dat.launch_slide` of a pair list (``pairs`` as `pairs_on_device` makes it) with lists made to measure."""
    dat.launch_slide(origin, displacement, faces, edges, pairs.vt_vertex, pairs.vt_face, pairs.ee_first,
                     pairs.ee_second, pairs.pair_counts, GAMMA, fractions, dat.SlideLists(pairs.vt_vertex.shape[0]),
                     dat.SlideLists(pairs.ee_first.shape[0]), dat.SlideBuffers(origin.shape[0]), passes=passes)


def isolated_step(kind, quads, disps, slide):
    """One projection of isolated pairs, each on its own four vertices, by the real kernels (the release's
    truncation, or the slide), the ball out of reach. Returns the fractions ``[k, 4]``, the steps after the slide
    ``[k, 4, 3]`` and the new positions ``[k, 4, 3]``."""
    quads = np.asarray(quads, np.float32)
    k = len(quads)
    ids = np.arange(4 * k, dtype=np.int32).reshape(k, 4)
    x = vec3_array(quads.reshape(-1, 3))
    displacement = vec3_array(np.asarray(disps, np.float32).reshape(-1, 3))
    fractions = wp.ones(4 * k, dtype=wp.float32)
    refresh = wp.zeros(1, dtype=wp.int32)
    out = wp.zeros(4 * k, dtype=wp.vec3)
    wp.launch(dat.begin_projection, 4 * k, outputs=[displacement, fractions, refresh])
    if kind == "vt":
        faces, edges = wp.array(np.ascontiguousarray(ids[:, 1:]), dtype=wp.int32), wp.zeros((1, 2), dtype=wp.int32)
        pairs = pairs_on_device(ids[:, 0], np.arange(k, dtype=np.int32), [], [])
        first, second = pairs.vt_vertex, pairs.vt_face
    else:
        faces, edges = wp.zeros((1, 3), dtype=wp.int32), wp.array(ids.reshape(-1, 2), dtype=wp.int32)
        pairs = pairs_on_device([], [], np.arange(0, 2 * k, 2, dtype=np.int32), np.arange(1, 2 * k, 2, dtype=np.int32))
        first, second = pairs.ee_first, pairs.ee_second
    if slide:
        slide_pairs(x, displacement, faces, edges, pairs, fractions)
    else:
        launch_pairs(kind, k, x, displacement, faces if kind == "vt" else edges, first, second, pairs.pair_counts,
                     fractions)
    wp.launch(dat.apply_truncation, 4 * k, inputs=[x, displacement, fractions, x, 1.0e3],
              outputs=[out, wp.zeros(4 * k, dtype=wp.vec3), refresh])
    return fractions.numpy().reshape(k, 4), displacement.numpy().reshape(k, 4, 3), out.numpy().reshape(k, 4, 3)


def test_slide_short_close_lists():
    """Lists of the pairs left to float64 that are shorter than the pair list (`dat.SlideLists`): long enough for those
    pairs, they give the steps of the full lists bit for bit; one of them too short, or both, no vertex moves,
    ``needed`` says how many entries there were, and nothing is written past the lists."""
    rng = np.random.default_rng(5)
    k, near = 400, 60
    vt, ee = np.zeros((k, 4, 3), np.float32), np.zeros((k, 4, 3), np.float32)
    vt[:, 1:] = [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 0.03]]
    vt[:, 0] = [0.01, 1.0e-3, 0.01]
    ee[:] = [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.015, 1.0e-3, -0.015], [0.015, 1.0e-3, 0.015]]
    for quads, above in ((vt, [0]), (ee, [2, 3])):
        quads += np.float32(0.1) * np.arange(k, dtype=np.float32)[:, None, None]
        quads[:near, above, 1] = np.nextafter(quads[:near, 1, 1], np.float32(np.inf))[:, None]  # no plane in float32
    x = vec3_array(np.concatenate((vt, ee)).reshape(-1, 3))
    asked = np.asarray(rng.uniform(-5.0e-3, 5.0e-3, (8 * k, 3)), np.float32)
    ids = np.arange(8 * k, dtype=np.int32).reshape(2 * k, 4)
    faces = wp.array(np.ascontiguousarray(ids[:k, 1:]), dtype=wp.int32)
    edges = wp.array(ids[k:].reshape(-1, 2), dtype=wp.int32)
    order = np.arange(k, dtype=np.int32)
    pairs = pairs_on_device(ids[:k, 0], order, 2 * order, 2 * order + 1)

    def project(*close_capacities):
        displacement, fractions = vec3_array(asked), wp.ones(8 * k, dtype=wp.float32)
        needed = wp.zeros(2, dtype=wp.int32)
        lists = [dat.SlideLists(k, close_capacity=capacity) for capacity in close_capacities]
        spare = 64  # the lists' arrays go on past their ends, to see that nothing is written there
        kept = []
        for part in lists:
            for name, mark in (("close", -7), ("normal", -7.0), ("point", -7.0)):
                array = getattr(part, name)
                size = array.shape[0]
                longer = wp.full(size + spare, mark, dtype=array.dtype)
                setattr(part, name, longer[:size])
                kept.append((longer, size, mark))
        dat.launch_slide(x, displacement, faces, edges, pairs.vt_vertex, pairs.vt_face, pairs.ee_first, pairs.ee_second,
                         pairs.pair_counts, GAMMA, fractions, *lists, dat.SlideBuffers(8 * k), needed=needed)
        assert all((longer.numpy()[size:] == mark).all() for longer, size, mark in kept), "written past a list"
        return displacement.numpy(), fractions.numpy(), needed.numpy()

    steps, fractions, needed = project(None, None)
    assert (needed == 0).all()
    moves = steps * fractions[:, None]
    counts = [int(n) for n in project(1, 1)[2]]
    assert all(near <= n < k for n in counts), f"{counts} pairs left to float64"
    for more in ((0, 0), (7, 0), (0, 7)):
        steps, fractions, needed = project(*(n + m for n, m in zip(counts, more)))
        assert (needed == 0).all() and np.array_equal(steps * fractions[:, None], moves), f"room for {more} more"
    for short in ((1, None), (None, 1), (1, 1), (counts[0] - 1, None), (None, counts[1] - 1),
                  (counts[0] - 1, counts[1] - 1)):
        steps, fractions, needed = project(*short)
        assert needed.tolist() == counts and (fractions == 0.0).all(), f"room for {short}: needed {needed}"
    _note(f"{counts[0]} VT and {counts[1]} EE pairs of {k} left to float64")


def _pair_frame(kind, q):
    """Unit normal of each pair, pointing from its second primitive to its first (float64)."""
    if kind == "vt":
        n = _unit(np.cross(q[:, 2] - q[:, 1], q[:, 3] - q[:, 1]))
        return n * np.sign((n * (q[:, 0] - q[:, 1])).sum(1))[:, None]
    n = _unit(np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 2]))
    return n * np.sign((n * (q[:, 0] - q[:, 2])).sum(1))[:, None]


def test_slide_keeps_the_part_along():
    """What the slide is for. A vertex at the separation tolerance of a large triangle, pulled along it with a step
    that leans the least bit into it: the release gives it the fraction 0 (it does not move), the slide keeps
    its whole part along the triangle and moves it most of the way out of the tolerance band. Two edges that cross at that
    distance, the same. A vertex farther out keeps its part along the triangle and goes ``gamma`` of the way
    to the band, where the release scales its whole step by that fraction. Steps that do not come too close
    are left as they are, bit for bit, and so are their fractions."""
    rng = np.random.default_rng(31)
    lines = []
    for kind in ("vt", "ee"):
        k = 2000
        if kind == "vt":
            size = 10 ** rng.uniform(-1.5, 0.0, (k, 1))
            corner = rng.uniform(-2.0, 2.0, (k, 3))
            along, across = _unit(rng.normal(size=(k, 3))), None
            across = _unit(np.cross(along, rng.normal(size=(k, 3))))
            up = np.cross(along, across)
            tri = np.stack((corner, corner + size * along, corner + size * across), 1)
            centre = corner + 0.25 * size * (along + across)
            first = centre[:, None]
        else:
            size = 10 ** rng.uniform(-1.5, 0.0, (k, 1))
            centre = rng.uniform(-2.0, 2.0, (k, 3))
            along = _unit(rng.normal(size=(k, 3)))
            across = _unit(np.cross(along, rng.normal(size=(k, 3))))
            up = np.cross(along, across)
            tri = np.stack((centre - 0.5 * size * across, centre + 0.5 * size * across), 1)
            first = np.stack((centre - 0.5 * size * along, centre + 0.5 * size * along), 1)
        eps = np.array([r_sep_eps(list(map(tuple, np.vstack((a, b))))) for a, b in zip(first, tri)])[:, None]
        for where, height in (("in the band", 0.6), ("3 eps out", 3.0)):
            lifted = first + (height * eps * up)[:, None]
            quads = np.concatenate((lifted, tri), 1).astype(np.float32)
            q = quads.astype(np.float64)
            n = _pair_frame(kind, q)
            gap = quad_distance(kind, q[None])[0]
            slide_len = 10 ** rng.uniform(-6.0, -3.0, (k, 1))
            sink = np.where(height < 1.0, 0.01, 4.0) * eps
            step = slide_len * _unit(np.cross(n, rng.normal(size=(k, 3)))) - sink * n
            disps = np.zeros((k, 4, 3))
            disps[:, 0] = step
            if kind == "ee":
                disps[:, 1] = step
            f_rel, _d, x_rel = isolated_step(kind, quads, disps, slide=False)
            f_sl, d_sl, x_sl = isolated_step(kind, quads, disps, slide=True)
            ids = np.arange(4 * k).reshape(k, 4)
            for x_new in (x_rel, x_sl):
                d = ccd_min_distance(kind, q.reshape(-1, 3), x_new.reshape(-1, 3).astype(np.float64), ids)
                assert d.min() > 0.0, f"{kind} {where}: a pair touched"
            moved = d_sl[:, 0].astype(np.float64) * f_sl[:, :1]  # the step taken (positions round it off)
            tangent = step - (step * n).sum(1, keepdims=True) * n
            kept_along = (moved * tangent).sum(1) / (tangent * tangent).sum(1)
            gap_after = quad_distance(kind, x_sl.astype(np.float64)[None])[0]
            kept_rel = f_rel[:, 0]
            if height < 1.0:
                assert (kept_rel == 0.0).mean() > 0.9, f"{kind}: the release let {(kept_rel > 0).sum()} move"
            assert np.median(kept_along) > 0.9999 and kept_along.min() > 0.999, \
                f"{kind} {where}: part along kept {kept_along.min():.5f} at the least"
            assert (gap_after >= 0.5 * np.minimum(gap, 2.0 * eps[:, 0])).all(), \
                f"{kind} {where}: the slide brought {(gap_after < 0.5 * np.minimum(gap, 2.0 * eps[:, 0])).sum()} " \
                f"pairs closer than half the band"
            lines.append(f"{kind} {where}: the release kept {np.median(kept_rel):.3f} of the step (median), the "
                         f"slide {kept_along.min():.5f} of its part along at the least, gap {np.median(gap / eps[:, 0]):.2f}"
                         f" -> {np.median(gap_after / eps[:, 0]):.2f} eps (median)")
    # Steps that do not come too close: the slide changes nothing.
    positions, faces = stacked_sheets(rng, count=2, size=6, gap=0.01)
    model = ClothModel(positions, faces)
    vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
    pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b)
    step = rng.normal(0.0, 0.001, positions.shape).astype(np.float32)
    results = []
    for slide in (False, True):
        solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA, slide=slide)
        out = wp.zeros(model.vertex_count, dtype=wp.vec3)
        solver.project(vec3_array(positions + step), vec3_array(positions), vec3_array(positions), pairs, out)
        results.append((out.numpy(), solver.fractions.numpy(), solver.displacement.numpy()))
    assert all(np.array_equal(a, b) for a, b in zip(*results)), "the slide changed steps that keep their distance"
    assert (results[0][1] == 1.0).all()
    _note("; ".join(lines) + "; steps that keep their distance: identical to the release")


def test_slide_safety_isolated_pairs():
    """Safety of the slide pair by pair: thousands of separate VT and EE pairs, near the origin and 3 m away, 24
    steps from the truncated state. Most steps drive the pair into itself and along itself, many only leaning
    into it (the steps the slide keeps), some of them 10 to 1000 times longer than the gap; the first steps
    press the pairs into the tolerance band. The pair's own plane is its only protection: every step is checked
    with the float64 continuous test of that pair. Also on Warp's CPU device, with fewer pairs."""
    rng = np.random.default_rng(37)
    lines = []
    for device, count in (("cuda", 3000), ("cpu", 400)):
        if device == "cuda" and not wp.is_cuda_available():
            continue
        with wp.ScopedDevice(device):
            for kind in ("vt", "ee"):
                for far in (False, True):
                    quads = isolated_pairs(rng, kind, count, far)
                    k = len(quads)
                    x = quads.astype(np.float32)
                    sides = np.array([1.0, -1.0, -1.0, -1.0]) if kind == "vt" else np.array([1.0, 1.0, -1.0, -1.0])
                    worst, cut, kept = np.inf, 0, []
                    ids = np.arange(4 * k).reshape(k, 4)
                    for it in range(24):
                        q = x.astype(np.float64)
                        n = _pair_frame(kind, q)
                        gap = quad_distance(kind, q[None])[0]
                        mag = 10 ** rng.uniform(-6.0, -2.0, (k, 1, 1))
                        d = rng.normal(size=(k, 4, 3)) * mag * 0.1
                        along = _unit(np.cross(n, rng.normal(size=(k, 3))))[:, None, :]
                        d += along * mag * rng.uniform(0.0, 2.0, (k, 4, 1))
                        lean = np.where(rng.random((k, 1, 1)) < 0.5, 1e-3, 1.0) * mag
                        if it < 4:
                            lean = np.maximum(lean, 3.0 * gap[:, None, None])
                        d += -sides[None, :, None] * n[:, None, :] * lean * rng.uniform(0.0, 1.0, (k, 4, 1))
                        f, _d, x_new = isolated_step(kind, x, d, slide=True)
                        g = ccd_min_distance(kind, q.reshape(-1, 3), x_new.reshape(-1, 3).astype(np.float64), ids)
                        worst = min(worst, g.min())
                        assert g.min() > 0.0, (f"{device} {kind} {'far' if far else 'near'}: {(g <= 0.0).sum()} "
                                               f"pairs touched, e.g. pair {np.argmin(g)}")
                        cut += int((f < 1.0).sum())
                        kept.append(np.linalg.norm(x_new.astype(np.float64) - q, axis=2).sum()
                                    / max(np.linalg.norm(d, axis=2).sum(), 1e-300))
                        x = x_new
                    lines.append(f"{device} {kind} {'3 m' if far else 'near 0'}: {k} pairs x 24 steps, closest "
                                 f"{worst * 1e6:.3f} um, {cut} vertex cuts, {np.mean(kept):.3f} of the length kept")
    _note("; ".join(lines))


def test_slide_safety_meshes():
    """Safety of the slide on meshes (`_safety_run` with ``slide``): stacked sheets, folds, a crumpled sheet and a
    triangle soup, every pair listed or only the near ones with the ball; and pressed toward each other
    while each layer is dragged along itself (``glide``), the case of cloth pulled over cloth (they come within
    tens of micrometres, not into the tolerance band: the pair tests cover the band). Every step is
    checked continuously on every non-incident pair, and the last state by the exact count of crossings. The
    pressed meshes also run on Warp's CPU device."""
    rng = np.random.default_rng(41)
    configs = [("stacked", stacked_sheets(rng)), ("folded", accordion(rng, layers=2)),
               ("folded4", accordion(rng, layers=4, columns=5, rows=4)), ("crumpled", crumpled_sheet(rng)),
               ("soup", triangle_soup(rng))]
    lines = []
    for name, (positions, faces) in configs:
        lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="all", iterations=30,
                                 step=0.006, slide=True))
        lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="near", iterations=40,
                                 step=0.006, slide=True))
        if name in ("stacked", "folded4", "soup"):
            for glide in (0.0, 3.0):
                lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="near",
                                         iterations=40, step=0.003, press=True, slide=True, glide=glide)
                             + f" (pressed, glide {glide:g})")
    with wp.ScopedDevice("cpu"):
        for name, (positions, faces) in configs[::2]:
            lines.append(_safety_run(name, positions, faces, rng, query_radius=0.02, listed="near", iterations=20,
                                     step=0.003, press=True, slide=True, glide=3.0) + " (pressed, glide 3, cpu)")
    _note("\n    " + "\n    ".join(lines))


def test_slide_float64_pairs():
    """The slide on the pairs that only float64 separates: a vertex a nanometre or less over a triangle 0.3 to 3 m
    wide and edges along needles 1e-11 to 1e-6 of their length apart (`needle_pairs`), driven along and into
    each other. Every step is checked with the float64 continuous test of the pair."""
    rng = np.random.default_rng(43)
    lines = []
    for kind in ("vt", "ee"):
        quads, _exact = needle_pairs(rng, kind, 3000)
        k = len(quads)
        x = quads.astype(np.float32)
        ids = np.arange(4 * k).reshape(k, 4)
        worst, cut = np.inf, 0
        for _ in range(12):
            q = x.astype(np.float64)
            first = (1, 2) if kind == "vt" else (2, 3)
            seg = _unit(q[:, first[1]] - q[:, first[0]])
            point = q[:, 0]
            closest = q[:, first[0]] + ((point - q[:, first[0]]) * seg).sum(1, keepdims=True) * seg
            toward = _unit(closest - point)
            mag = 10 ** rng.uniform(-4.0, -2.0, (k, 1))
            d = np.zeros((k, 4, 3))
            d[:, 0] = seg * mag * rng.uniform(-1.0, 1.0, (k, 1)) + toward * mag * rng.uniform(0.0, 1e-3, (k, 1))
            if kind == "ee":
                d[:, 1] = d[:, 0]
            f, _d, x_new = isolated_step(kind, x, d, slide=True)
            g = ccd_min_distance(kind, q.reshape(-1, 3), x_new.reshape(-1, 3).astype(np.float64), ids)
            worst = min(worst, g.min())
            assert g.min() > 0.0, f"{kind}: {(g <= 0.0).sum()} pairs touched"
            cut += int((f < 1.0).sum())
            x = x_new
        lines.append(f"{kind}: {k} pairs x 12 steps, closest {worst:.3g} m, {cut} vertex cuts")
    _note("; ".join(lines))


def test_slide_sandwich():
    """A vertex between two layers less than ``eps`` apart, almost on the one under it, its step leading toward
    the one above by less than its gap to it: the plane under it pushes it up, by more than that gap, and only
    float64 can place the plane above it. Neither the slide nor the release may take it through either
    layer."""
    lines = []
    for device in (["cuda"] if wp.is_cuda_available() else []) + ["cpu"]:
        with wp.ScopedDevice(device):
            rng = np.random.default_rng(53)
            k = 500
            eps = 1.0e-6
            centre = rng.uniform(-0.05, 0.05, (k, 3))
            below = rng.uniform(0.05, 0.15, k) * eps
            above = rng.uniform(0.55, 0.7, k) * eps
            step = rng.uniform(0.42, 0.48, k) * eps
            size = 0.02
            x = np.zeros((k, 7, 3))
            x[:, 0] = centre
            for j, h in ((1, -below), (4, above)):
                zero = np.zeros(k)
                x[:, j] = centre + np.stack((zero - size, h, zero - size), 1)
                x[:, j + 1] = centre + np.stack((zero + size, h, zero - size), 1)
                x[:, j + 2] = centre + np.stack((zero, h, zero + size), 1)
            x = x.astype(np.float32)
            exact = x.astype(np.float64)
            d = np.zeros((k, 7, 3))
            d[:, 0, 1] = step
            ids = np.arange(7 * k).reshape(k, 7)
            faces = np.concatenate((ids[:, 1:4], ids[:, 4:7]))
            model = ClothModel(x.reshape(-1, 3), faces)
            pairs = pairs_on_device(np.concatenate((ids[:, 0], ids[:, 0])), np.arange(2 * k, dtype=np.int32), [], [])
            got = {}
            for slide in (False, True):
                solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA, slide=slide)
                out = wp.zeros(7 * k, dtype=wp.vec3)
                origin = vec3_array(x.reshape(-1, 3))
                solver.project(vec3_array((exact + d).reshape(-1, 3)), origin, origin, pairs, out)
                got[slide] = out.numpy().reshape(k, 7, 3).astype(np.float64)
            for slide, new in got.items():
                through = (new[:, 0, 1] >= new[:, 4, 1]).sum()
                assert through == 0, f"{device} slide={slide}: {through} vertices went through the layer above"
                assert (new[:, 0, 1] > new[:, 1, 1]).all()
            moved = {slide: int((new[:, 0, 1] != exact[:, 0, 1]).sum()) for slide, new in got.items()}
            lines.append(f"{device}: {k} sandwiches, none through either layer (moved: release {moved[False]}, "
                         f"slide {moved[True]})")
    _note("; ".join(lines))


@wp.kernel
def _lower_and_raise(slots: wp.array[wp.int32], numbers: wp.array[float], low: wp.array[float],
                     high: wp.array[float]):
    i = wp.tid()
    dat.lower_to(low, slots[i], numbers[i])
    dat.raise_to(high, slots[i], numbers[i])


def test_lower_and_raise():
    """`dat.lower_to` and `dat.raise_to` against numpy, with thousands of threads at each number, on both devices:
    numbers from 0 to 1e30, denormal ones and infinity among them."""
    rng = np.random.default_rng(41)
    count, size = 400000, 97
    slots = rng.integers(0, size, count).astype(np.int32)
    numbers = (10.0 ** rng.uniform(-44.0, 30.0, count)).astype(np.float32)
    numbers[rng.random(count) < 1.0e-4] = 0.0
    numbers[rng.random(count) < 1.0e-4] = np.inf
    low, high = np.ones(size, dtype=np.float32), np.zeros(size, dtype=np.float32)
    np.minimum.at(low, slots, numbers)
    np.maximum.at(high, slots, numbers)
    for device in (["cuda"] if wp.is_cuda_available() else []) + ["cpu"]:
        a, b = wp.ones(size, dtype=float, device=device), wp.zeros(size, dtype=float, device=device)
        wp.launch(_lower_and_raise, count, device=device, inputs=[wp.array(slots, dtype=wp.int32, device=device),
                                                                 wp.array(numbers, dtype=float, device=device), a, b])
        assert np.array_equal(a.numpy(), low) and np.array_equal(b.numpy(), high), device
    _note(f"{count} numbers into {size} places: the smallest and the largest of each as numpy finds them")


def test_slide_bound():
    """`dat.slide_move` makes no step longer than the step asked for by more than `dat.SLIDE_BANDS` separation tolerances,
    whatever pushes it, and leaves a vertex that asks for no step where it is; and every plane that a step so long
    could come too close to is kept for the later passes (`dat._within_reach`). The first pass drops pairs by both."""
    with wp.ScopedDevice("cpu"):
        rng = np.random.default_rng(59)
        n = 4000
        origin = rng.uniform(-3.0, 3.0, (n, 3)).astype(np.float32)
        away = rng.normal(size=(2, n, 3))
        away /= np.linalg.norm(away, axis=2, keepdims=True)
        asked = (away[0] * 10.0 ** rng.uniform(-8.0, -2.0, (n, 1))).astype(np.float32)
        asked[::7] = 0.0
        need = 10.0 ** rng.uniform(-8.0, -2.0, n)
        displacement, changed = vec3_array(asked), wp.zeros(n, dtype=wp.int32)
        wp.launch(dat.slide_move, n,
                  inputs=[vec3_array(origin), vec3_array(asked), wp.array(need[:, None] * away[1], dtype=wp.vec3d),
                          wp.array(need.astype(np.float32), dtype=float)], outputs=[displacement, changed])
        made = np.linalg.norm(displacement.numpy().astype(float), axis=1)
        length = np.linalg.norm(asked.astype(float), axis=1)
        most = length + float(dat.SLIDE_BANDS) * np.maximum(1.0e-6, 4.8e-7 * np.abs(origin).max(1))
        assert (made <= most * (1.0 + 1.0e-6)).all(), f"a step {(made - most).max():.2e} m longer than the most"
        assert (made[length == 0.0] == 0.0).all()
        held = int((made > most * (1.0 - 1.0e-5)).sum())
        assert held > 100, held

        kept = 0
        for _ in range(3000):
            normal = rng.normal(size=3)
            normal = wp.vec3(*(normal / np.linalg.norm(normal)))
            eps, size = 1.0e-6, 10.0 ** rng.uniform(-6.0, -2.0)
            step = rng.normal(size=3)
            step = wp.vec3(*(step * size / np.linalg.norm(step)))
            room = 10.0 ** rng.uniform(-7.0, -2.0)  # from the plane, along its normal
            longest = -normal * (size + float(dat.SLIDE_BANDS) * eps)
            needs = [dat.slide_need(room - eps, wp.dot(normal, d), wp.length(d), room, GAMMA) for d in (step, longest)]
            if needs[1] > 0.0:
                kept += 1
                assert dat._within_reach(needs[0], step, normal, eps), (room, size, needs)
        assert 500 < kept < 2900, kept
    _note(f"{held} of {n} steps held at the bound; {kept} of 3000 planes in reach, all kept")


def test_slide_graph_capture():
    """A captured slide replayed with new inputs equals the eager launches, bit for bit (on each device)."""
    lines = []
    for device in (["cuda"] if wp.is_cuda_available() else []) + ["cpu"]:
        with wp.ScopedDevice(device):
            rng = np.random.default_rng(47)
            positions, faces = stacked_sheets(rng, count=2, size=6, gap=0.002)
            model = ClothModel(positions, faces)
            vt_v, vt_f, ee_a, ee_b = all_pairs(model.faces, model.edges, model.vertex_count)
            pairs = pairs_on_device(vt_v, vt_f, ee_a, ee_b, capacity=(len(vt_v) + 7, len(ee_a) + 5))
            solver = dat.DAT(model, query_radius=0.02, gamma=GAMMA, slide=True)
            origin, anchor = vec3_array(positions), vec3_array(positions)
            proposed = wp.zeros(model.vertex_count, dtype=wp.vec3)
            out = wp.zeros(model.vertex_count, dtype=wp.vec3)
            solver.project(proposed, origin, anchor, pairs, out)  # load the modules and make the lists
            with wp.ScopedCapture() as capture:
                solver.project(proposed, origin, anchor, pairs, out)
            slid = 0
            for k in range(4):
                step = rng.normal(0.0, 0.0005, positions.shape)
                step[model.vertex_count // 2:, 1] -= 0.004 * (k + 1)
                wp.copy(proposed, vec3_array(positions + step))
                wp.capture_launch(capture.graph)
                replay = (out.numpy().copy(), solver.fractions.numpy().copy(), solver.displacement.numpy().copy())
                eager_out = wp.zeros_like(out)
                solver.project(proposed, origin, anchor, pairs, eager_out)
                eager = (eager_out.numpy(), solver.fractions.numpy(), solver.displacement.numpy())
                assert all(np.array_equal(a, b) for a, b in zip(replay, eager)), f"{device}: replay {k} differs"
                asked = (positions + step).astype(np.float32) - positions  # as `dat.init_projection` takes it
                slid += int((np.abs(eager[2] - asked).max(1) > 0).sum())
            assert slid > 0
            lines.append(f"{device}: 4 replays equal the eager launches ({slid} slid vertex-steps)")
    _note("; ".join(lines))


TESTS = [
    test_separators_hand_built,
    test_differential_vt,
    test_differential_ee,
    test_shared_vertices_min,
    test_fractions_stay_one,
    test_rules_at_thresholds,
    test_non_finite_proposals,
    test_pair_counts_bounds,
    test_ball_bound,
    test_room_along_a_way,
    test_continuous_check_itself,
    test_safety_random_steps,
    test_safety_isolated_pairs,
    test_safety_slivers,
    test_safety_needles,
    test_safety_level_primitives,
    test_safety_slide_along_the_plane,
    test_non_finite_positions,
    test_safety_degenerate_and_far,
    test_graph_capture,
    test_close_pass_strides,
    test_float32_pass_strides,
    test_close_list_is_not_made_in_a_capture,
    test_capture_replays_other_data,
    test_extreme_displacements,
    test_bad_indices_and_empty_lists,
    test_timing_stacked_sheets,
    test_slide_short_close_lists,
    test_slide_keeps_the_part_along,
    test_slide_safety_isolated_pairs,
    test_slide_safety_meshes,
    test_slide_float64_pairs,
    test_slide_sandwich,
    test_slide_bound,
    test_slide_graph_capture,
    test_lower_and_raise,
]


if __name__ == "__main__":
    wp.init()
    failed = 0
    for test in [t for t in TESTS if not sys.argv[1:] or t.__name__ in sys.argv[1:]]:
        start = time.perf_counter()
        NOTES.clear()
        try:
            test()
            print(f"PASS {test.__name__} ({time.perf_counter() - start:.1f} s): {NOTES.get('last', '')}", flush=True)
        except Exception as error:  # report every test, then fail at the end
            failed += 1
            print(f"FAIL {test.__name__} ({time.perf_counter() - start:.1f} s): {type(error).__name__}: {error}",
                  flush=True)
    sys.exit(1 if failed else 0)
