# SPDX-License-Identifier: Apache-2.0
#
# NeDO time stepping in Warp.
#
# The order of operations follows the NeDO reference implementation
# (https://github.com/zhojyu/nedo, Apache-2.0, nedo/solver/solver.py and
# nedo/solver/graph.py). Changes: no PyTorch; every data-dependent decision is a
# device flag read by a conditional graph node, so that a whole frame is one
# CUDA graph; analytic colliders, which also truncate the steps; pins and
# attachment springs with targets that move during the frame; an iteration whose
# gradient is not finite leaves the history untouched.

"""One implicit Euler step of a cloth, minimised by the NeDO network under DAT truncation.

A step does::

    inertial = x + dt * v                      (no gravity: gravity is a term of the potential)
    guess    = inertial, moved down by the part of g dt^2 that the vertex really fell last step
    candidate = x, then moved toward the guess by DAT projections (up to 8, with a new detection whenever a
                vertex reached the ball around its position at the last detection; one more projection, without
                a detection, while a vertex that the last one moved is still inside a round collider)
    repeat `iterations` times:
        gradient of the potential at the candidate
        update, step scales = network(gradient, previous gradient, previous applied update, step scales)
        candidate = DAT projection of candidate + update     (pinned vertices go to their target instead)
        the history keeps the gradient and the update that was really applied
        new detection if a vertex reached its ball
    v = (candidate - x) / dt,  x = candidate

The history and the step scales carry over from one step to the next, as in the reference implementation.
The reference hops toward the guess only when it is not the inertial position, and takes one projection
otherwise; here the hops are the same in every mode (they stop as soon as one arrives).
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import dat as _dat
from . import energy as _energy
from .geometry import separation_eps
from .model import ClothModel
from .network import NedoNetwork


@dataclass
class SolverConfig:
    """Settings of the solver. The defaults are those of the NeDO release, except ``iterations`` (30 there),
    ``filter_rings`` and ``collider_truncation``."""

    dt: float = 1.0 / 300.0
    """Time step [s]. The network was trained at 1/300 s."""
    iterations: int = 5
    """Network iterations per step (the release uses 30)."""
    gravity: float = 9.81
    """Gravity along -y [m/s^2]."""
    damping_rate: float = 0.0
    """Rate of an exponential decay of the velocity [1/s]."""
    smoothing_rate: float = 0.0
    """Rate at which the velocity of a vertex goes to the mean over it and its neighbours [1/s]: it damps
    what neighbours do not do together. Not in the release; the NeDO web demo blends 4.5 % per 1/300 s step
    (a rate of 13.8) in its "low" damping."""
    sleep_speed: float = 0.0
    """Speed under which a vertex is slowed down further [m/s]; 0 for none. Not in the release; 0.05 in the
    web demo."""
    sleep_rate: float = 0.0
    """Rate of the decay of the velocity of a vertex at rest [1/s], fading out as its speed reaches
    ``sleep_speed``. The web demo scales by 0.78 per 1/300 s step (a rate of 74.5)."""
    initialization: str = "adaptive"
    """Start of the iterations: ``inertial`` (x + dt v), ``gravity`` (plus g dt^2) or ``adaptive``."""
    predictor_passes: int = 8
    """Largest number of DAT projections used to reach the start of the iterations. The release takes that
    many only toward a start that includes gravity, and one toward the inertial position; here every start
    gets them."""
    self_contact: bool = True
    """Detect cloth-cloth pairs, add their contact energy and truncate the updates."""
    query_radius: float = 0.02
    """Distance below which a vertex-triangle or edge-edge pair is a candidate [m]."""
    dat_gamma: float = 0.85
    """Relaxation of DAT: a vertex goes at most this fraction of the way to a division plane."""
    dat_slide: bool = False
    """Keep the part of a step along the division planes (``dat.launch_slide``): only the part that comes too
    close to a plane is taken off. The release scales the whole step of a vertex by one fraction, so that a
    vertex held against another layer cannot slide along it either."""
    filter_rings: int = 1
    """Pairs whose primitives are closer than this many rings on the mesh are not candidates: 1 drops only the
    pairs that share a vertex. The release uses 2, which also leaves a vertex and the faces one edge away
    unprotected; they then cross where the cloth folds sharply (measured on the web demo's scene)."""
    edge_epsilon: float = 1.0e-5
    """Squared length below which an edge is treated as a point in the contact energy [m^2]. The pair search
    measures every edge as a segment: a pair within the query radius of a short edge but not of its first
    vertex would otherwise not be listed, the ball lets it close that gap before the next detection, and with
    ``dat_slide`` the two then cross (``tests/test_broadphase.py::test_short_edge_pair_holds_under_dat``)."""
    contact_radius: float = 0.002
    """Distance below which two cloth primitives repel each other [m]."""
    contact_stiffness: float = 1000.0
    """Stiffness of the cloth-cloth penalty [N/m]."""
    cloth_friction: float = 0.6
    """Coefficient of friction between cloth and cloth."""
    friction_epsilon: float = 0.01
    """Sliding speed below which friction is smoothed [m/s]."""
    initial_scale: float = 1.0e-4
    """Step scale of the network before the first iteration [m]."""
    vt_capacity: int = 0
    """Capacity of the vertex-triangle pair list; 0 chooses it from the size of the mesh."""
    ee_capacity: int = 0
    """Capacity of the edge-edge pair list; 0 chooses it from the size of the mesh."""
    max_colliders: int = 4
    """Largest number of analytic colliders of a time step (half-spaces, spheres, cylinders)."""
    network: str = "tiles"
    """Implementation of the network on CUDA: ``tiles`` (`network.NedoNetwork`, Warp tile kernels) or ``native``
    (`native.NativeNetwork`: four kernels in CUDA snippets, a pass about twice as fast, its results differ in the
    last bits). Warp's CPU device always runs ``tiles``."""
    collider_truncation: bool = True
    """Limit every step so that no vertex passes through a collider (the release relies on the penalty alone).
    A collider is met where it is at the end of the time step: one whose surface moves more than
    ``predictor_passes * ball_radius`` in a step runs over vertices faster than any can get out of its way,
    and they then leave it on the nearer side. That reach is a vertex's with nothing in its way: cloth
    pushed into other cloth follows about a third of it without lagging more than a centimetre or two
    inside the collider (measured in ``examples/cloth_nedo.py``, ``Cloth._attach``), and every hop of it costs
    a detection."""

    face_edges: bool = False
    """Keep the edges of the cloth out of the solid of a cut sphere at the start of the iterations: the end under its
    flat face of an edge that enters the solid through the face (crosses the plane of the face inside its rim) goes
    straight away from the axis, by at most ``ball_radius`` a step, until the edge crosses the plane a contact
    radius outside the rim (`_rim_edges`).
    The truncation keeps the vertices out of the solid, not the edges between them: the rim of a face that widens
    over cloth lying on the ground, under cloth that lies on the round part, goes between the two ends of an edge,
    and the edge then runs through the sphere."""

    @property
    def ball_radius(self) -> float:
        """How far a vertex may go from its position at the last detection [m]."""
        return 0.5 * self.dat_gamma * self.query_radius


_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _targets(start: wp.array[wp.vec3], end: wp.array[wp.vec3], alpha: float, target: wp.array[wp.vec3]):
    """Targets of the pins and of the attachment springs at the end of this step."""
    i = wp.tid()
    target[i] = start[i] + alpha * (end[i] - start[i])


@wp.kernel(enable_backward=False)
def _predict(positions: wp.array[wp.vec3], velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
             free: wp.array[wp.int32], target: wp.array[wp.vec3], velocity_step: float, dt: float,
             gravity_step: float, mode: int, inertial: wp.array[wp.vec3], guess: wp.array[wp.vec3],
             candidate: wp.array[wp.vec3]):
    """Inertial position, start of the iterations, and the candidate reset to the current positions."""
    i = wp.tid()
    x = positions[i]
    candidate[i] = x
    if free[i] == 0:
        inertial[i] = target[i]
        guess[i] = target[i]
        return
    v = velocity[i]
    inert = x + velocity_step * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        guess[i] = inert
    elif mode == 2:
        guess[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        fall = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        guess[i] = wp.vec3(inert[0], inert[1] - fall, inert[2])


@wp.kernel(enable_backward=False)
def _toward_guess(candidate: wp.array[wp.vec3], guess: wp.array[wp.vec3], incomplete: wp.array[wp.int32],
                  displacement: wp.array[wp.vec3], fractions: wp.array[float]):
    i = wp.tid()
    step = guess[i] - candidate[i]
    if incomplete[0] != 0 or not wp.isfinite(step):  # see `_toward_update`
        step = wp.vec3(0.0)
    displacement[i] = step
    fractions[i] = 1.0


@wp.kernel(enable_backward=False)
def _toward_update(candidate: wp.array[wp.vec3], update: wp.array[wp.vec3], free: wp.array[wp.int32],
                   target: wp.array[wp.vec3], incomplete: wp.array[wp.int32], displacement: wp.array[wp.vec3],
                   fractions: wp.array[float]):
    """The proposed step: the update of the network, or the way to its target for a pinned vertex.

    Nothing moves while the pair lists are incomplete (a list overflowed in the last detection): a step is
    only safe against the pairs that were listed. A vertex with a non-finite proposal stays where it is;
    so does every free vertex in an iteration whose gradient is not finite at one of them, since the
    network scales its input by the size of the whole gradient (finite positions give a finite gradient).
    """
    i = wp.tid()
    step = update[i]
    if free[i] == 0:
        step = target[i] - candidate[i]
    if incomplete[0] != 0 or not wp.isfinite(step):
        step = wp.vec3(0.0)
    displacement[i] = step
    fractions[i] = 1.0


@wp.kernel(enable_backward=False)
def _apply_free(candidate: wp.array[wp.vec3], displacement: wp.array[wp.vec3], applied: wp.array[wp.vec3]):
    """Without self contact nothing truncates the step."""
    i = wp.tid()
    candidate[i] = candidate[i] + displacement[i]
    applied[i] = displacement[i]


@wp.func
def _clip(x: wp.vec3, step: wp.vec3, collider: _energy.Collider, gamma: float):
    """``step`` with its part toward the collider limited to the fraction ``gamma`` of the gap at ``x``.

    The bound is the plane through the nearest surface point: exact for a half-space, on the safe side for a
    sphere or a cylinder (for any convex body). A vertex already at or under the surface keeps its motion
    along and away from the surface.
    """
    distance, normal, motion = _energy.collider_surface(collider, x)
    scale = wp.max(1.0, wp.max(wp.abs(x)))
    room = gamma * wp.max(distance - separation_eps(scale), 0.0)
    inward = -wp.dot(normal, step)
    if inward > room:
        step = step + (inward - room) * normal
    return step


@wp.func
def _round(collider: _energy.Collider):
    kind = collider.kind
    return (kind == _energy.COLLIDER_SPHERE or kind == _energy.COLLIDER_CYLINDER
            or kind == _energy.COLLIDER_CUT_SPHERE)


@wp.func
def _sweep(x: wp.vec3, step: wp.vec3, colliders: wp.array[_energy.Collider], gamma: float):
    """``step`` clipped by every collider in turn: round bodies first, half-spaces last."""
    for c in range(colliders.shape[0]):
        if _round(colliders[c]):
            step = _clip(x, step, colliders[c], gamma)
    for c in range(colliders.shape[0]):
        if colliders[c].kind == _energy.COLLIDER_HALF_SPACE:
            step = _clip(x, step, colliders[c], gamma)
    return step


@wp.func
def _solid(collider: _energy.Collider):
    return collider.kind == _energy.COLLIDER_HALF_SPACE or _round(collider)


@wp.func
def _refused(x: wp.vec3, step: wp.vec3, collider: _energy.Collider, gamma: float, eps: float, rounding: float):
    """Whether ``step`` goes further toward ``collider`` than the room it leaves at ``x``; with that room and
    the part of the step toward it. ``rounding`` is what a clip that was just applied may leave."""
    distance, normal, motion = _energy.collider_surface(collider, x)
    room = gamma * wp.max(distance - eps, 0.0)
    slack = rounding
    if distance > 0.0:  # ... but never as far as the surface
        slack = wp.min(rounding, 0.5 * (distance - room))
    inward = -wp.dot(normal, step)
    return inward > room + slack, room, inward


@wp.func
def _accepted(x: wp.vec3, step: wp.vec3, colliders: wp.array[_energy.Collider], gamma: float, eps: float):
    """Whether every collider leaves room for ``step``."""
    rounding = 1.0e-6 * wp.length(step)
    for c in range(colliders.shape[0]):
        if _solid(colliders[c]):
            refused, room, inward = _refused(x, step, colliders[c], gamma, eps, rounding)
            if refused:
                return False
    return True


@wp.kernel(enable_backward=False)
def _clip_to_colliders(candidate: wp.array[wp.vec3], colliders: wp.array[_energy.Collider], gamma: float,
                       displacement: wp.array[wp.vec3]):
    """Truncation against the analytic colliders: no step takes a vertex through a collider's surface.

    The release stops cloth on bodies with the penalty alone, which a fast vertex or a large time step
    overshoots. This is the DAT rule applied to the pair (vertex, collider), on the normal part of the step
    only so that sliding along the surface stays free. Round bodies first, half-spaces last.

    The colliders are gone through twice. A clip leaves, of the part it took off, what float32 rounds it
    to: for a vertex on the surface, whose step toward it is far larger than its slide along it, that was
    enough for the last pass to take the slide away as well. The second round takes the remainder off.

    What one collider takes off the step can point back into another (a half-space under a round body, two
    round bodies, two half-spaces at an acute angle), and going through them again does not settle it: a
    vertex on a ball, with the ground a few millimetres under it, lost its whole step. And what two take
    off in turn can be more than either had to (two half-spaces at an obtuse angle: 1 to 3 % of the steps
    cut near the crease ended farther from the step asked for than no step). In both cases the nearest
    step that every collider accepts lies on one collider or on two (each stands for the plane through
    its nearest surface point): each of those is tried, cleaned by one more round, and the nearest to the
    step asked for is kept, if it is nearer to it than no step at all (with three colliders a candidate
    that passed could be centimetres long for a step of millimetres).

    Last, a step that some collider still refuses is shortened as a whole until every collider accepts it
    (a step of zero always does): three colliders at once, or two whose planes are parallel. No step is
    made in place of one that ends farther from the step asked for than no step. (On three colliders,
    up to 2 % of steps of 0.1 to 10 m lose more than half of what the three planes would let them keep.)

    A step that the two rounds make acceptable, and no farther from the step asked for than no step, is
    kept as it is. It need not be the nearest allowed one: at such a crease, between a few percent and a
    third of the steps that are cut (by where the vertices lie and how long the steps are) end farther
    from the step asked for than the nearest one by more than 1 % of their length (by up to 13 %; by up
    to three quarters with three colliders or more). The search costs a vertex next to such a crease as
    much again as the two rounds; cloth on a ball on the ground hardly meets it.
    """
    i = wp.tid()
    x = candidate[i]
    asked = displacement[i]
    step = _sweep(x, _sweep(x, asked, colliders, gamma), colliders, gamma)
    eps = separation_eps(wp.max(1.0, wp.max(wp.abs(x))))
    least = wp.length_sq(asked)  # of the step of zero, which every collider accepts
    if not _accepted(x, step, colliders, gamma, eps) or wp.length_sq(step - asked) > 1.0001 * least:
        best = step
        for a in range(colliders.shape[0]):
            if _solid(colliders[a]):
                on_one = _sweep(x, _clip(x, asked, colliders[a], gamma), colliders, gamma)
                if _accepted(x, on_one, colliders, gamma, eps):
                    off = wp.length_sq(on_one - asked)
                    if off < least:
                        least = off
                        best = on_one
                for b in range(a + 1, colliders.shape[0]):
                    if _solid(colliders[b]):
                        distance_a, normal_a, motion_a = _energy.collider_surface(colliders[a], x)
                        distance_b, normal_b, motion_b = _energy.collider_surface(colliders[b], x)
                        cosine = wp.dot(normal_a, normal_b)
                        sine2 = 1.0 - cosine * cosine
                        if sine2 > 1.0e-6:
                            # asked + p normal_a + q normal_b, on both planes. In float64 and with the
                            # lengths the float32 normals really have: they are unit to 1e-7 only, and
                            # that error over sine2 put the step a tenth of a micrometre off its planes.
                            na = wp.vec3d(normal_a)
                            nb = wp.vec3d(normal_b)
                            wanted = wp.vec3d(asked)
                            ab = wp.dot(na, nb)
                            aa = wp.dot(na, na)
                            bb = wp.dot(nb, nb)
                            short_a = -wp.float64(gamma * wp.max(distance_a - eps, 0.0)) - wp.dot(na, wanted)
                            short_b = -wp.float64(gamma * wp.max(distance_b - eps, 0.0)) - wp.dot(nb, wanted)
                            det = aa * bb - ab * ab
                            p = (short_a * bb - ab * short_b) / det
                            q = (short_b * aa - ab * short_a) / det
                            on_two = _sweep(x, wp.vec3(wanted + p * na + q * nb), colliders, gamma)
                            if _accepted(x, on_two, colliders, gamma, eps):
                                off = wp.length_sq(on_two - asked)
                                if off < least:
                                    least = off
                                    best = on_two
        step = best
    rounding = 1.0e-6 * wp.length(step)  # of a clip that was just applied
    share = float(1.0)
    for c in range(colliders.shape[0]):
        if _solid(colliders[c]):
            refused, room, inward = _refused(x, step, colliders[c], gamma, eps, rounding)
            if refused:
                share = wp.min(share, room / inward)
    step = share * step
    if wp.length_sq(step - asked) > 1.0001 * wp.length_sq(asked):
        step = wp.vec3(0.0)  # farther from the step asked for than no step (rounding apart)
    displacement[i] = step


@wp.kernel(enable_backward=False)
def _slid_back(candidate: wp.array[wp.vec3], colliders: wp.array[_energy.Collider], gamma: float,
               asked: wp.array[wp.vec3], changed: wp.array[wp.int32], displacement: wp.array[wp.vec3]):
    """A step that DAT's slide moved (``changed``), taken back toward the step asked for until every collider
    accepts it again, with `_clip`'s room. The slide keeps the part of a step along a division plane, and on a
    plane that leans over cloth lying on the ground or on the sphere that part leads into it. The asked step
    passed `_clip_to_colliders`; a step between the two is no farther from it than the slid one, as the slide
    needs (`dat.launch_slide`)."""
    i = wp.tid()
    if changed[i] == 0:
        return
    x = candidate[i]
    a = asked[i]
    d = displacement[i]
    eps = separation_eps(wp.max(1.0, wp.max(wp.abs(x))))
    share = float(1.0)
    for c in range(colliders.shape[0]):
        if _solid(colliders[c]):
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            room = gamma * wp.max(distance - eps, 0.0)
            inward_asked = -wp.dot(normal, a)
            inward = -wp.dot(normal, d)
            if inward > room and inward > inward_asked:
                share = wp.min(share, wp.max(room - inward_asked, 0.0) / (inward - inward_asked))
    if share < 1.0:
        displacement[i] = a + share * (d - a)


@wp.kernel(enable_backward=False)
def _keep_outside(colliders: wp.array[_energy.Collider], points: wp.array[wp.vec3]):
    """Move the points that lie inside a collider to its surface (round bodies first, half-spaces last: under a
    round body close to a half-space, a point can end on the half-space and inside the body). These points
    only steer the motion: `_clip_to_colliders` and DAT bound the step that is really made."""
    i = wp.tid()
    x = points[i]
    for c in range(colliders.shape[0]):
        if _round(colliders[c]):
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            if distance < 0.0:
                x = x - distance * normal
    for c in range(colliders.shape[0]):
        if colliders[c].kind == _energy.COLLIDER_HALF_SPACE:
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            if distance < 0.0:
                x = x - distance * normal
    points[i] = x


@wp.func
def _round_gap_before(collider: _energy.Collider, x: wp.vec3):
    """Signed distance of ``x`` to the round surface of a sphere, a cylinder or a cut sphere (its whole sphere) where
    it was at the start of the step: its point moved back by ``linear`` and its radius by ``growth``."""
    offset = x - (collider.point - collider.linear)
    if collider.kind == _energy.COLLIDER_CYLINDER:
        offset = offset - wp.dot(offset, collider.normal) * collider.normal
    return wp.length(offset) - (collider.radius - collider.growth)


@wp.kernel(enable_backward=False)
def _keep_clear(colliders: wp.array[_energy.Collider], positions: wp.array[wp.vec3], points: wp.array[wp.vec3],
                cloth_radius: float):
    """`_keep_outside` for the start of the iterations, with one more rule for the round surfaces that move: a
    point is kept as far out of the surface, where the step ends, as the vertex (``positions``) and the point were
    from it where the step began, up to the room of one layer of cloth on the body (the body's contact radius and
    the cloth's, ``cloth_radius``). The cloth that lies on a body goes with it, the gap of its contact and all.

    Out of the body alone was not enough for cloth lying on other cloth: the body's move takes both layers onto
    its new surface, the outer one gets there and the inner one, which the truncation keeps behind it, stays in
    the body by the gap between them. With the gap kept, the outer layer leaves the inner one room, and
    `_hop_again` lets the inner one follow it. Only the round surface: the flat face of a cut sphere and the
    half-spaces push the point out to their surface, as before."""
    i = wp.tid()
    x = points[i]
    start = positions[i]
    for c in range(colliders.shape[0]):
        collider = colliders[c]
        if _round(collider):
            distance, normal, motion = _energy.collider_surface(collider, x)
            want = float(0.0)
            round_part = True
            if collider.kind == _energy.COLLIDER_CUT_SPHERE:  # the nearest point on the plane: the face or its rim
                level = wp.dot(x - distance * normal - collider.point, collider.normal)
                round_part = level < wp.min(collider.cut, collider.radius) - 1.0e-6 * wp.max(collider.radius, 1.0)
            if round_part:
                gap = wp.min(_round_gap_before(collider, start), _round_gap_before(collider, x))
                want = wp.clamp(gap, 0.0, collider.contact_radius + cloth_radius)
            if distance < want:
                x = x + (want - distance) * normal
    for c in range(colliders.shape[0]):
        if colliders[c].kind == _energy.COLLIDER_HALF_SPACE:
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            if distance < 0.0:
                x = x - distance * normal
    points[i] = x


@wp.func
def _face_offset(collider: _energy.Collider, x: wp.vec3):
    """Height of ``x`` along the outward normal of a cut sphere's face over its plane, and its offset from the axis
    across that normal."""
    offset = x - collider.point
    level = wp.dot(offset, collider.normal) - collider.cut
    return level, offset - wp.dot(offset, collider.normal) * collider.normal


@wp.kernel(enable_backward=False)
def _rim_edges(colliders: wp.array[_energy.Collider], edges: wp.array2d[wp.int32], points: wp.array[wp.vec3],
               ball: float, push: wp.array[float]):
    """For each edge that crosses the plane of a cut sphere's face inside its rim (one end under the face, the other
    above its plane and outside the sphere: the edge runs through the solid), how far its end under the face must
    go straight away from the axis for the edge to cross the plane a contact radius outside the rim; the most over
    the edges of each vertex, never past that circle (`_rim_apply`), and never more than ``ball`` in a step: one
    hop of the contact step goes no farther, and a longer push is sure to ask for a new search and another hop of
    the whole cloth."""
    e = wp.tid()
    for c in range(colliders.shape[0]):
        collider = colliders[c]
        if collider.kind != _energy.COLLIDER_CUT_SPHERE or collider.cut >= collider.radius:
            continue
        rim = wp.sqrt(wp.max(collider.radius * collider.radius - collider.cut * collider.cut, 0.0))
        low = edges[e, 0]
        high = edges[e, 1]
        level_low, across_low = _face_offset(collider, points[low])
        level_high, across_high = _face_offset(collider, points[high])
        if level_low <= 0.0:
            low = edges[e, 1]
            high = edges[e, 0]
            level_low, across_low = _face_offset(collider, points[low])
            level_high, across_high = _face_offset(collider, points[high])
        if level_low <= 0.0 or level_high >= 0.0:
            continue  # both on one side of the plane, or one on it
        if wp.length(points[high] - collider.point) <= collider.radius:
            continue  # the end above the plane is on the face (within rounding): the edge lies along it
        s = level_low / (level_low - level_high)  # of the way from the end under the face to the plane
        across = across_low + s * (across_high - across_low)
        reach = rim + collider.contact_radius
        spread = wp.length(across_low)
        if wp.length_sq(across) >= rim * rim or spread == 0.0 or spread >= reach:
            continue
        out = across_low / spread
        # the crossing goes along `out` by (1 - s) times the move of the end under the face: onto the circle `reach`;
        # with the other end outside the sphere, farther from the axis than the rim, that is no farther than the
        # end's own way to that circle
        along = wp.dot(across, out)
        moved = -along + wp.sqrt(wp.max(along * along - wp.length_sq(across) + reach * reach, 0.0))
        wp.atomic_max(push, low, wp.min(wp.min(moved / wp.max(1.0 - s, 1.0e-6), reach - spread), ball))


@wp.kernel(enable_backward=False)
def _rim_apply(colliders: wp.array[_energy.Collider], push: wp.array[float], points: wp.array[wp.vec3]):
    """Move each point by its `_rim_edges` push, straight away from the axis of the cut sphere."""
    i = wp.tid()
    distance = push[i]
    if distance <= 0.0:
        return
    push[i] = 0.0
    for c in range(colliders.shape[0]):
        collider = colliders[c]
        if collider.kind == _energy.COLLIDER_CUT_SPHERE and collider.cut < collider.radius:
            level, across = _face_offset(collider, points[i])
            if wp.length_sq(across) > 0.0:
                points[i] = points[i] + distance * wp.normalize(across)
            return


@wp.kernel(enable_backward=False)
def _hop_again(candidate: wp.array[wp.vec3], applied: wp.array[wp.vec3], colliders: wp.array[_energy.Collider],
               again: wp.array[wp.int32]):
    """Ask for another hop toward the start of the iterations when a vertex that the last hop moved is still inside a
    round body. Only a vertex that reached its ball asks otherwise; one held back by other cloth, behind a layer that
    the body pushed out, gets another share of its way at each hop (the truncation lets it go part of the way to the
    plane between them, placed anew at each projection). The hop needs no detection of its own: while every vertex
    is inside its ball, the lists of the last detection hold every pair that can meet (a vertex that reaches its
    ball asks for a detection, as always)."""
    i = wp.tid()
    x = candidate[i]
    eps = separation_eps(wp.max(1.0, wp.max(wp.abs(x))))
    if wp.length(applied[i]) <= eps:
        return
    for c in range(colliders.shape[0]):
        if _round(colliders[c]):
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            if distance < -eps:
                wp.atomic_max(again, 0, 1)
                return


@wp.kernel(enable_backward=False)
def _next_hop(refresh: wp.array[wp.int32], again: wp.array[wp.int32], active: wp.array[wp.int32]):
    """Another hop when a vertex reached its ball (``refresh``: a detection comes first) or `_hop_again` asked."""
    active[0] = wp.max(refresh[0], again[0])
    again[0] = 0


@wp.kernel(enable_backward=False)
def _set_flag(target: wp.array[wp.int32], value: int):
    target[0] = value


@wp.kernel(enable_backward=False)
def _detected(incomplete: wp.array[wp.int32], refresh: wp.array[wp.int32], detections: wp.array[wp.int32],
              starved: wp.array[wp.int32]):
    refresh[0] = 0
    detections[0] = detections[0] + 1
    if incomplete[0] != 0:
        starved[0] = 1


@wp.kernel(enable_backward=False)
def _remember(incomplete: wp.array[wp.int32], rms: wp.array[float], gradient: wp.array[wp.vec3],
              applied: wp.array[wp.vec3], new_log_scale: wp.array[float], last_gradient: wp.array[wp.vec3],
              last_update: wp.array[wp.vec3], log_scale: wp.array[float]):
    """What the network sees of this iteration at the next one: its gradient, the update really applied and
    the step scales. An iteration that could not move (pair lists incomplete) is not one: remembering it
    would shrink the step scales on a cloth that only waits. Nor is one whose gradient is not finite (``rms``
    is its root mean square): its step scales are at their floor and its gradient would poison the next
    iterations, which froze a cloth for good after one frame with an infinite collider. ``rms`` is taken
    over the free vertices: the gradient of a held vertex that is not finite is remembered as zero."""
    i = wp.tid()
    if incomplete[0] != 0 or not wp.isfinite(rms[0]):
        return
    g = gradient[i]
    if not wp.isfinite(g):
        g = wp.vec3(0.0)
    last_gradient[i] = g
    last_update[i] = applied[i]
    if i < log_scale.shape[0]:
        log_scale[i] = new_log_scale[i]


@wp.kernel(enable_backward=False)
def _finish(positions: wp.array[wp.vec3], candidate: wp.array[wp.vec3], velocity: wp.array[wp.vec3],
            previous_velocity: wp.array[wp.vec3], inverse_dt: float):
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) * inverse_dt
    positions[i] = candidate[i]


@wp.kernel(enable_backward=False)
def _calm(raw: wp.array[wp.vec3], offsets: wp.array[wp.int32], adjacency: wp.array[wp.int32],
          free: wp.array[wp.int32], blend: float, sleep_speed: float, sleep_factor: float,
          velocity: wp.array[wp.vec3]):
    """The velocity filters of the NeDO web demo (its ``damp_velocity``): a blend toward the mean over the
    vertex and its neighbours, then a factor that goes from ``sleep_factor`` at rest to 1 at ``sleep_speed``."""
    i = wp.tid()
    v = raw[i]
    if free[i] != 0:
        if blend > 0.0:
            total = v
            for k in range(offsets[i], offsets[i + 1]):
                total += raw[adjacency[k]]
            v += blend * (total / float(offsets[i + 1] - offsets[i] + 1) - v)
        if sleep_speed > 0.0:
            still = 1.0 - wp.smoothstep(0.0, sleep_speed, wp.length(v))
            v *= 1.0 + (sleep_factor - 1.0) * still * still
    velocity[i] = v


class NedoSolver:
    """NeDO solver for one cloth model on one CUDA device.

    State (device arrays, public): ``positions``, ``velocity`` (``wp.vec3`` [N]).

    Constraints (device arrays, public, written by the caller between steps):
        ``free``: int32 [N], 0 pins a vertex to its target.
        ``attach_stiffness``: float32 [N], stiffness of a spring to the target [N/m], 0 for none.
        ``target_start``, ``target_end``: ``wp.vec3`` [N], targets at the start and at the end of the frame;
        step ``s`` of ``n`` uses the point ``(s + 1) / n`` of the way.
        ``colliders``: list of ``wp.array(dtype=Collider)``, one array per step of a frame.

    Everything a step does is recorded when ``step`` is called inside a graph capture; no value is read
    back on the host.
    """

    def __init__(self, model: ClothModel, weights: dict, config: SolverConfig | None = None, *,
                 max_steps: int = 1):
        self.model = model
        self.config = c = config or SolverConfig()
        self.device = d = model.device
        self.vertex_count = n = model.vertex_count
        if c.network not in ("tiles", "native"):
            raise ValueError(f"network={c.network!r}: choose tiles or native")
        if c.network == "native" and d.is_cuda:
            from .native import NativeNetwork
            self.network = NativeNetwork(weights, model.edges, n, device=d)
        else:
            self.network = NedoNetwork(weights, model.edges, n, device=d)

        def vectors():
            return wp.zeros(n, dtype=wp.vec3, device=d)

        self.positions = wp.clone(model.rest_wp)
        self.velocity, self.previous_velocity = vectors(), vectors()
        self.candidate, self.inertial, self.guess = vectors(), vectors(), vectors()
        self.gradient, self.last_gradient, self.last_update, self.update = vectors(), vectors(), vectors(), vectors()
        self.displacement, self.anchor, self.target, self.scratch = vectors(), vectors(), vectors(), vectors()
        self.target_start, self.target_end = wp.clone(model.rest_wp), wp.clone(model.rest_wp)
        self.fractions = wp.ones(n, dtype=float, device=d)
        self._push = wp.zeros(n, dtype=float, device=d)
        self.free = wp.ones(n, dtype=wp.int32, device=d)
        self.attach_stiffness = wp.zeros(n, dtype=float, device=d)
        self.log_scale = wp.full(3, math.log(c.initial_scale), dtype=float, device=d)
        self.new_log_scale = wp.zeros(3, dtype=float, device=d)
        self.refresh = wp.ones(1, dtype=wp.int32, device=d)
        """Set when a new detection is needed: at the start, after `invalidate`, and by DAT."""
        self.active = wp.zeros(1, dtype=wp.int32, device=d)
        self.again = wp.zeros(1, dtype=wp.int32, device=d)
        self.detections = wp.zeros(1, dtype=wp.int32, device=d)
        """Number of detections since the solver was created (a diagnostic)."""
        self.colliders = [wp.zeros(c.max_colliders, dtype=_energy.Collider, device=d) for _ in range(max_steps)]

        self.energy = _energy.Energy(model, gravity=c.gravity, friction_epsilon=c.friction_epsilon,
                                     cloth_radius=c.contact_radius, cloth_stiffness=c.contact_stiffness,
                                     cloth_friction=c.cloth_friction, edge_epsilon=c.edge_epsilon)
        self.broadphase = None
        if c.self_contact:
            from .broadphase import Broadphase
            self.broadphase = Broadphase(model, c.query_radius, rings=c.filter_rings,
                                         vt_capacity=c.vt_capacity or None, ee_capacity=c.ee_capacity or None)
        self.incomplete = self.broadphase.incomplete if self.broadphase else wp.zeros(1, dtype=wp.int32, device=d)
        """1 while the pair lists in use miss pairs (a capacity overflowed in the last detection): nothing moves."""
        self._allocate_close_lists()
        self._slide = _dat.SlideBuffers(n, d) if c.dat_slide and self.broadphase else None
        self.starved = wp.zeros(1, dtype=wp.int32, device=d)
        """Set when a detection was incomplete; `grow_pairs` makes room and clears it."""
        self._graphs = {}
        self._warned_fast_collider = False

    # ---------------------------------------------------------------- host-side helpers

    def reset(self, positions=None, velocity=None):
        """Restart from the given positions (default: the rest shape) with a cleared history."""
        n, d = self.vertex_count, self.device
        source = self.model.rest_wp if positions is None else wp.array(positions, dtype=wp.vec3, device=d)
        wp.copy(self.positions, source)
        if velocity is None:
            self.velocity.zero_()
        else:
            wp.copy(self.velocity, wp.array(velocity, dtype=wp.vec3, device=d))
        wp.copy(self.previous_velocity, self.velocity)
        wp.copy(self.candidate, self.positions)
        self.last_gradient.zero_()
        self.last_update.zero_()
        self.log_scale.fill_(math.log(self.config.initial_scale))
        self.incomplete.zero_()  # the detection of the next step decides again
        self.starved.zero_()
        self.invalidate()

    def _allocate_close_lists(self):
        """Lists of the pairs that DAT leaves to its float64 pass, one for each pair list."""
        b = self.broadphase
        self._close_vt = _dat.close_list(b.vt_capacity, self.device) if b else None
        self._close_ee = _dat.close_list(b.ee_capacity, self.device) if b else None
        if b and self.config.dat_slide:
            self._slide_vt = _dat.SlideLists(b.vt_capacity, self.device)
            self._slide_ee = _dat.SlideLists(b.ee_capacity, self.device)

    def invalidate(self):
        """Ask for a detection at the next step. Call it after changing ``positions`` from outside."""
        self.refresh.fill_(1)

    def grow_pairs(self, limit: int = 1 << 26) -> bool:
        """Make room for what the last incomplete detection could not hold, and ask for a new detection.

        Every capacity that overflowed grows to at least twice its size and 1.5 times what was needed, up to
        ``limit`` entries. The frames are captured again at the next `simulate`. It waits for the device.
        Returns False when nothing can grow any more. The cloth then stays still until it is reset, or until
        the host moves a free vertex and the pairs of the new detection fit: nothing moves, so no other
        detection runs, and a held vertex that the host moves does not start one.
        """
        from .broadphase import Broadphase
        self.starved.zero_()
        b, c = self.broadphase, self.config
        if b is None:
            return False
        counts, overflow = b.pair_counts.numpy(), b.overflow.numpy()
        oversized, entries = b.oversized_counts.numpy(), int(b.entry_total.numpy()[0])

        def grown(capacity, needed):
            if needed <= capacity:
                return capacity
            return min(int(limit), max(2 * capacity, int(1.5 * needed)))

        sizes = dict(vt_capacity=grown(b.vt_capacity, int(counts[0])),
                     ee_capacity=grown(b.ee_capacity, int(counts[1])),
                     entry_capacity=grown(b.entry_capacity, entries if overflow[0] or overflow[1] else 0),
                     oversized_capacity=grown(b.oversized_capacity, int(oversized.max())))
        if all(sizes[name] == getattr(b, name) for name in sizes):
            return False
        self.broadphase = Broadphase(self.model, c.query_radius, rings=c.filter_rings, **sizes)
        self.incomplete = self.broadphase.incomplete
        self._allocate_close_lists()
        self._graphs = {}
        self.invalidate()
        return True

    def step_index(self, step) -> int:
        """``step`` as the index of one of the time steps of a frame; ``ValueError`` if it is none."""
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise ValueError(f"step {step!r}: the index of a time step of the frame")
        if not 0 <= step < len(self.colliders):
            raise ValueError(f"step {step}: the solver was created for {len(self.colliders)} steps per frame")
        return int(step)

    def set_colliders(self, colliders, step: int = 0, stacklevel: int = 2):
        """Write the colliders of step ``step``: a list of ``energy.Collider`` structs (at most ``max_colliders``).

        Raises ``ValueError`` for a step the solver has no colliders for, a list that is too long, and a
        collider that is no collider (a normal or an axis within a thousandth of unit length is made unit,
        in the caller's struct, once the whole list is taken: the kernels take it for a unit vector, and
        0.999 cost a vertex on a plane a third of its slides and bent a cylinder's surface by millimetres
        ten metres along it): a field that is not finite in float32 (one such frame leaves nothing to
        simulate from), an unknown kind, a direction that is not a unit vector,
        a negative radius, contact radius, stiffness (a body that pulls cloth in) or friction. A collider
        that is finite but absurd (a radius of 1e30 m) is the caller's business. A list that is refused
        changes nothing. Warns, once, about a collider whose surface advances farther in the step than the
        cloth can get out of its way (see ``SolverConfig.collider_truncation``; a rotation is not looked at);
        ``stacklevel`` is that of ``warnings.warn``, for a caller that forwards its own caller's colliders.
        """
        colliders = list(colliders)  # gone through twice
        step = self.step_index(step)
        if len(colliders) > self.config.max_colliders:
            raise ValueError(f"{len(colliders)} colliders for step {step}: the solver was created for at most "
                             f"{self.config.max_colliders}")
        for index, collider in enumerate(colliders):
            if collider.kind == 0:
                continue
            where = f"collider {index} of step {step}"
            fields = [*collider.point, *collider.normal, *collider.linear, *collider.angular, collider.radius,
                      collider.growth, collider.contact_radius, collider.stiffness, collider.friction,
                      collider.cut, collider.face_friction]
            with np.errstate(over="ignore"):
                if not np.isfinite(np.array([float(x) for x in fields], dtype=np.float32)).all():
                    raise ValueError(f"{where} has a field that is not finite in float32")
            if collider.kind not in (1, 2, 3, 4):
                raise ValueError(f"{where} is of the unknown kind {collider.kind}")
            if collider.kind == 4 and not float(collider.cut) > -float(collider.radius):
                raise ValueError(f"{where}: its plane leaves nothing of the sphere (cut <= -radius)")
            direction = [float(x) for x in collider.normal]
            length = math.sqrt(sum(x * x for x in direction))
            if collider.kind != 2 and abs(length - 1.0) > 1.0e-3:
                raise ValueError(f"{where}: its normal (or axis) is not a unit vector")
            if float(collider.contact_radius) < 0.0 or (collider.kind != 1 and float(collider.radius) < 0.0):
                raise ValueError(f"{where} has a negative radius or contact radius")
            if (float(collider.stiffness) < 0.0 or float(collider.friction) < 0.0
                    or float(collider.face_friction) < 0.0):
                raise ValueError(f"{where} has a negative stiffness or friction")
        reach = self.config.predictor_passes * self.config.ball_radius
        watch = self.broadphase is not None and self.config.collider_truncation and not self._warned_fast_collider
        for collider in colliders if watch else ():
            if collider.kind == 0:
                continue
            direction = [float(x) for x in collider.normal]
            # How far the surface comes toward the cloth: a half-space along its normal, a cylinder across
            # its axis, and a round body less if it shrinks.
            linear = [float(x) for x in collider.linear]
            along = sum(a * b for a, b in zip(linear, direction))
            if collider.kind == 1:
                advance = max(along, 0.0)
            else:
                if collider.kind == 3:
                    linear = [a - along * b for a, b in zip(linear, direction)]
                advance = max(math.sqrt(sum(x * x for x in linear)) + float(collider.growth), 0.0)
            if advance > reach * (1.0 + 1.0e-6):
                self._warned_fast_collider = True
                warnings.warn(f"the surface of a collider advances {advance:.3f} m in one time step, more than "
                              f"the {reach:.3f} m the cloth can move out of its way: it can pass through the "
                              f"cloth", RuntimeWarning, stacklevel=stacklevel)
                break
        for collider in colliders:  # the list is taken: directions that are off unit length are made unit
            if collider.kind in (1, 3, 4):
                direction = [float(x) for x in collider.normal]
                length = math.sqrt(sum(x * x for x in direction))
                if abs(length - 1.0) > 1.0e-6:
                    collider.normal = wp.vec3(*(x / length for x in direction))
        wp.copy(self.colliders[step],
                _energy.collider_array(colliders, capacity=self.config.max_colliders, device=self.device))

    # ---------------------------------------------------------------- one step

    def _detect(self):
        self.broadphase.detect(self.candidate)
        wp.copy(self.anchor, self.candidate)
        wp.launch(_detected, dim=1, inputs=[self.incomplete, self.refresh, self.detections, self.starved],
                  device=self.device)

    def _project(self, applied):
        """Truncate ``displacement``, move the candidate and write the step really made into ``applied``."""
        c, d, n, b = self.config, self.device, self.vertex_count, self.broadphase
        m = self.model
        if b is None:
            wp.launch(_apply_free, dim=n, inputs=[self.candidate, self.displacement, applied], device=d)
            return
        if self._slide is not None:
            _dat.launch_slide(self.candidate, self.displacement, m.faces_wp, m.edges_wp, b.vt_vertex, b.vt_face,
                              b.ee_first, b.ee_second, b.pair_counts, c.dat_gamma, self.fractions, self._slide_vt,
                              self._slide_ee, self._slide,
                              before_cut=self._slid_back if c.collider_truncation else None, device=d)
        else:
            _dat.launch_truncate_vt(b.vt_capacity, self.candidate, self.displacement, m.faces_wp, b.vt_vertex,
                                    b.vt_face, b.pair_counts, c.dat_gamma, self.fractions, self._close_vt, d)
            _dat.launch_truncate_ee(b.ee_capacity, self.candidate, self.displacement, m.edges_wp, b.ee_first,
                                    b.ee_second, b.pair_counts, c.dat_gamma, self.fractions, self._close_ee, d)
        wp.launch(_dat.apply_truncation, dim=n,
                  inputs=[self.candidate, self.displacement, self.fractions, self.anchor, c.ball_radius,
                          self.candidate, applied, self.refresh], device=d)

    def _slid_back(self, asked, changed):
        wp.launch(_slid_back, dim=self.vertex_count,
                  inputs=[self.candidate, self._step_colliders, self.config.dat_gamma, asked, changed,
                          self.displacement], device=self.device)

    def _clip_displacement(self):
        if self.config.collider_truncation:
            wp.launch(_clip_to_colliders, dim=self.vertex_count,
                      inputs=[self.candidate, self._step_colliders, self.config.dat_gamma, self.displacement],
                      device=self.device)

    def _predictor_pass(self):
        wp.launch(_toward_guess, dim=self.vertex_count,
                  inputs=[self.candidate, self.guess, self.incomplete, self.displacement, self.fractions],
                  device=self.device)
        self._clip_displacement()
        self._project(self.scratch)  # not the history: the network must only see its own updates
        if self.config.collider_truncation and self.broadphase is not None:
            wp.launch(_hop_again, dim=self.vertex_count,
                      inputs=[self.candidate, self.scratch, self._step_colliders, self.again], device=self.device)

    def step(self, index: int = 0, count: int = 1):
        """Advance by one time step: step ``index`` of the ``count`` steps of a frame."""
        c, d, n = self.config, self.device, self.vertex_count
        dt = c.dt
        contact = self.broadphase is not None
        colliders = self._step_colliders = self.colliders[min(index, len(self.colliders) - 1)]
        wp.launch(_targets, dim=n, inputs=[self.target_start, self.target_end, (index + 1) / count, self.target],
                  device=d)
        if c.collider_truncation:  # a vertex cannot be sent into a solid
            wp.launch(_keep_outside, dim=n, inputs=[colliders, self.target], device=d)
        wp.launch(_predict, dim=n,
                  inputs=[self.positions, self.velocity, self.previous_velocity, self.free, self.target,
                          dt * math.exp(-c.damping_rate * dt), dt, c.gravity * dt * dt,
                          _INIT_MODES[c.initialization], self.inertial, self.guess, self.candidate], device=d)
        if c.collider_truncation:  # the iterations start outside the colliders, even one that moved over the cloth
            wp.launch(_keep_clear, dim=n, inputs=[colliders, self.positions, self.guess, c.contact_radius], device=d)
            if c.face_edges:
                wp.launch(_rim_edges, dim=self.model.edge_count,
                          inputs=[colliders, self.model.edges_wp, self.guess, c.ball_radius, self._push], device=d)
                wp.launch(_rim_apply, dim=n, inputs=[colliders, self._push, self.guess], device=d)
        if contact:
            wp.capture_if(self.refresh, on_true=self._detect)
            # The way to the start of the iterations, in hops that each stay inside the ball of the last
            # detection. A hop that did not reach the ball arrived: the next hops are skipped, unless a vertex that
            # it moved is still inside a round body (`_hop_again`: another hop, with no detection of its own).
            wp.launch(_set_flag, dim=1, inputs=[self.active, 1], device=d)
            for _ in range(c.predictor_passes):
                wp.capture_if(self.active, on_true=self._predictor_pass)
                wp.launch(_next_hop, dim=1, inputs=[self.refresh, self.again, self.active], device=d)
                wp.capture_if(self.refresh, on_true=self._detect)
        else:
            self._predictor_pass()

        for _ in range(c.iterations):
            self.energy.gradient(self.candidate, self.inertial, self.positions, dt, self.gradient,
                                 pairs=self.broadphase, colliders=colliders,
                                 attach_stiffness=self.attach_stiffness, attach_target=self.target)
            self.network.forward(self.gradient, self.last_gradient, self.last_update, self.free, self.log_scale,
                                 self.new_log_scale, self.update)
            wp.launch(_toward_update, dim=n,
                      inputs=[self.candidate, self.update, self.free, self.target, self.incomplete,
                              self.displacement, self.fractions], device=d)
            self._clip_displacement()
            self._project(self.scratch)
            wp.launch(_remember, dim=n,
                      inputs=[self.incomplete, self.network.rms, self.gradient, self.scratch, self.new_log_scale,
                              self.last_gradient, self.last_update, self.log_scale], device=d)
            if contact:
                wp.capture_if(self.refresh, on_true=self._detect)

        wp.launch(_finish, dim=n,
                  inputs=[self.positions, self.candidate, self.velocity, self.previous_velocity, 1.0 / dt],
                  device=d)
        if c.smoothing_rate > 0.0 or c.sleep_speed > 0.0:
            wp.copy(self.scratch, self.velocity)
            wp.launch(_calm, dim=n,
                      inputs=[self.scratch, self.model.adjacency_offsets_wp, self.model.adjacency_wp, self.free,
                              1.0 - math.exp(-c.smoothing_rate * dt), c.sleep_speed, math.exp(-c.sleep_rate * dt),
                              self.velocity], device=d)

    # ---------------------------------------------------------------- frames

    def simulate(self, steps: int = 1):
        """Advance by ``steps`` time steps from one CUDA graph (captured on the first call for this count)."""
        if steps > len(self.colliders):
            raise ValueError(f"the solver was created for at most {len(self.colliders)} steps per frame")
        graph = self._graphs.get(steps)
        if graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                for s in range(steps):
                    self.step(s, steps)
            graph = self._graphs[steps] = capture.graph
        wp.capture_launch(graph)

    def statistics(self) -> dict:
        """Diagnostics read back from the device (it waits for the device)."""
        out = {
            "gradient_rms": float(self.network.rms.numpy()[0]),
            "log_scale": self.log_scale.numpy().tolist(),
            "detections": int(self.detections.numpy()[0]),
        }
        if self.broadphase is not None:
            counts = self.broadphase.pair_counts.numpy()
            out["vt_pairs"], out["ee_pairs"] = int(counts[0]), int(counts[1])
            out["vt_capacity"], out["ee_capacity"] = self.broadphase.vt_capacity, self.broadphase.ee_capacity
            out["incomplete"] = int(self.broadphase.incomplete.numpy()[0])
        return out
