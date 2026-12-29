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
    guess    = inertial, moved down by the part of g dt^2 that the vertex really fell last step (not
                for a vertex slower than `SolverConfig.sleep_speed`)
    detection of the pairs that can meet while every vertex goes from x to its guess and stays within one ball
                of that way (its room), unless the rooms of the last detection hold these ways too and no vertex
                reached the edge of its own
    candidate = x, then moved toward the guess by DAT projections (up to 8, none longer than one ball; another
                follows while one was as long as that, or a vertex that it moved is still inside a round collider)
    repeat `iterations` times:
        gradient of the potential at the candidate
        update, step scales = network(gradient, previous gradient, previous applied update, step scales)
        candidate = DAT projection of candidate + update     (pinned vertices go to their target instead)
        the history keeps the gradient and the update that was really applied
        new detection, around the candidate, if a vertex reached the edge of its room and this step made none
                (with `SolverConfig.search_again`, whether it made one or not; with `SolverConfig.search_few` too, new
                rooms for the vertices about to leave theirs, and the pairs that can meet there)
    v = (candidate - x) / dt,  x = candidate

The history and the step scales carry over from one step to the next. The hops stop as soon as one arrives. A step
makes one search at most: a vertex at the edge of its room after it waits there until the next step, whose
detection gives it another (with `SolverConfig.search_again` none waits).
"""

import gc
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ..dat.broadphase import Broadphase, pair_threads
from ..dat.geometry import separation_eps, triangle_offset
from ..dat.nearby import Nearby
from ..dat.truncation import DAT, way_offset
from . import energy as _energy
from . import room as _room
from .clumps import Clumps
from .model import ClothModel
from .network import NedoNetwork
from .pieces import Pieces, labels


@dataclass
class SolverConfig:
    """Settings of the solver. The defaults are those of the NeDO release, except ``iterations`` (30 there)."""

    dt: float = 1.0 / 300.0
    """Time step [s]. The network was trained at 1/300 s."""
    iterations: int = 5
    """Network iterations per step."""
    gravity: float = 9.81
    """Gravity along -y [m/s^2]."""
    damping_rate: float = 0.0
    """Rate of an exponential decay of the velocity [1/s]."""
    smoothing_rate: float = 0.0
    """Rate at which the velocity of a vertex goes to the mean over it and its neighbours [1/s]: it damps
    what neighbours do not do together."""
    sleep_speed: float = 0.0
    """Speed under which a vertex is slowed down further [m/s]; 0 for none."""
    sleep_rate: float = 0.0
    """Rate of the decay of the velocity of a vertex at rest [1/s], fading out as its speed reaches
    ``sleep_speed``."""
    initialization: str = "adaptive"
    """Start of the iterations: ``gravity`` (g dt^2 below the inertial position x + dt v) or ``adaptive`` (below it by
    what the vertex fell in the last step). A few iterations take back only a part of that, and where cloth hardly moves
    the rest can keep a ripple going: with ``adaptive`` a vertex slower than ``sleep_speed`` starts from the inertial
    position, and one from twice that speed on has the whole of its fall."""
    predictor_passes: int = 8
    """Largest number of DAT projections used to reach the start of the iterations."""
    query_radius: float = 0.02
    """Distance below which a vertex-triangle or edge-edge pair is a candidate [m]."""
    dat_gamma: float = 0.85
    """Relaxation of DAT: a vertex goes at most this fraction of the way to a division plane."""
    edge_epsilon: float = 1.0e-5
    """Squared length below which an edge is treated as a point in the contact energy [m^2]. The pair search
    measures every edge as a segment: a pair within the query radius of a short edge but not of its first
    vertex would otherwise not be listed, the ball lets it close that gap before the next detection, and the two
    then cross (``tests/warp/dat/test_broadphase.py``, ``test_short_edge_pair_holds_under_dat``)."""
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
    pair_layers: float = 10.0
    """With a capacity 0: the lists hold the pairs of this many extra layers of cloth lying on the whole mesh
    (`broadphase.Broadphase`). Lists that overflow are grown (`grow_pairs`): the frame that overflowed stands still
    from there, and `driver.ClothDriver.frame` runs it again. The larger lists cost no time where the pairs are fewer
    (their launches go over the pairs found). A sheet of 200 x 200 cells gets lists of 3 M VT and 8.5 M EE pairs, about
    500 MiB."""
    max_colliders: int = 4
    """Largest number of analytic colliders of a time step (half-spaces, spheres, cut spheres)."""

    face_edges: bool = False
    """Keep the edges of the cloth out of the solid of a cut sphere at the start of the iterations: the end under its
    flat face of an edge that enters the solid through the face (crosses the plane of the face inside its rim) goes
    straight away from the axis, by at most ``ball_radius`` a step, until the edge crosses the plane a contact
    radius outside the rim (`_rim_edges`).
    The truncation keeps the vertices out of the solid, not the edges between them: the rim of a face that widens
    over cloth lying on the ground, under cloth that lies on the round part, goes between the two ends of an edge,
    and the edge then runs through the sphere."""

    search_again: bool = False
    """Search for pairs after every iteration in which a vertex reached the edge of its room. Off,
    a time step makes one search and such a vertex waits for the next step. A waiting vertex leaves stretch in the
    cloth, which the next steps take up; cloth that is cut where it is stretched (`tear.Tearing`) is cut there first.
    A tight knot in which the sphere grows loses fewer edges with this on, and its frames take longer."""

    search_few: bool = False
    """With ``search_again``: give the vertices that are about to leave their room in the iterations another one, along
    the way they are going, and search for the pairs that can meet there for those vertices only (`nearby.Nearby`), or
    for the whole cloth when they are many (`nearby.MOST`, `nearby.COUPLES`). The pairs are added to the lists. Off,
    the whole cloth is searched.
    A frame that cuts a tight knot is shorter with this, and the knot tears about as much."""

    stack: bool = False
    """Carry the cloth in front of a round body with its surface, as a solid carries what lies on it: a vertex that
    `_keep_clear` moved out of the body's way at the start of the iterations takes with it the cloth farther out that
    lies against it, layer after layer, each keeping the gap it had from the one under it up to the room of one layer,
    and none carried farther out than it began the step by more than that room (`NedoSolver._stack`). Without it,
    cloth pressed into the body stays there: the layers in front of it start where they are, and the truncation lets
    the inner one follow them only by a share of their gap at each hop."""

    held_out: bool = False
    """Read the force that the contact step holds by a size of its own. The network divides every gradient by one root
    mean square over the whole cloth. Cloth wound tight is locked: the truncation lets next to nothing of its steps
    through, and the force left there is the contacts' to hold. In the one size it hides the rest: a vertex of a loose
    fold reads its own weight as nothing, and the fold goes on swinging. With this
    each vertex's gradient is split by the share of its last step that was let through: that share is read by the size
    of what acts, the rest by the size of the whole, as without it (`_acting_force`, `_read_force`). Read by the size
    of what acts, the whole gradient would ask steps of the locked cloth many times as long, and those grind its
    closest edges through each other."""

    stack_passes: int = 64
    """Most passes of the stack over the pair lists in one time step; each pass carries it at least one pair farther
    out, and what is left is carried at the next step. A bound on what a step spends on it, not a property of the
    cloth: the passes end by themselves (`NedoSolver._stack`), but only after as many as the longest chain of pairs.
    A knot of several turns has longer ones."""

    @property
    def ball_radius(self) -> float:
        """How far a vertex may go from its position at the last detection [m]."""
        return 0.5 * self.dat_gamma * self.query_radius


SUM_PART = 256  # vertices to a block of `_acting_force`


@wp.kernel(enable_backward=False)
def _targets(start: wp.array[wp.vec3], end: wp.array[wp.vec3], alpha: float, target: wp.array[wp.vec3]):
    """Targets of the pins and of the attachment springs at the end of this step."""
    i = wp.tid()
    target[i] = start[i] + alpha * (end[i] - start[i])


@wp.kernel(enable_backward=False)
def _predict(positions: wp.array[wp.vec3], velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
             free: wp.array[wp.int32], target: wp.array[wp.vec3], velocity_step: float, dt: float,
             gravity_step: float, adaptive: bool, sleep_speed: float, inertial: wp.array[wp.vec3],
             guess: wp.array[wp.vec3], candidate: wp.array[wp.vec3]):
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
    fall = gravity_step
    if adaptive:
        fall = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        if sleep_speed > 0.0:
            fall *= wp.smoothstep(sleep_speed, 2.0 * sleep_speed, wp.length(v))
    guess[i] = wp.vec3(inert[0], inert[1] - fall, inert[2])


@wp.kernel(enable_backward=False)
def _toward_guess(candidate: wp.array[wp.vec3], guess: wp.array[wp.vec3], incomplete: wp.array[wp.int32],
                  longest: float, displacement: wp.array[wp.vec3], fractions: wp.array[float]):
    """The proposed step of a hop: the way to the start of the iterations, no longer than ``longest``."""
    i = wp.tid()
    step = guess[i] - candidate[i]
    if incomplete[0] != 0 or not wp.isfinite(step):  # see `_toward_update`
        step = wp.vec3(0.0)
    length = wp.length(step)
    if length > longest:
        step = step * (longest / length)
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


@wp.func
def _clip(x: wp.vec3, step: wp.vec3, collider: _energy.Collider, gamma: float):
    """``step`` with its part toward the collider limited to the fraction ``gamma`` of the gap at ``x``.

    The bound is the plane through the nearest surface point: exact for a half-space, on the safe side for a
    sphere (for any convex body). A vertex already at or under the surface keeps its motion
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
    return collider.kind == _energy.COLLIDER_SPHERE or collider.kind == _energy.COLLIDER_CUT_SPHERE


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

    The penalty alone would not stop a fast vertex or a large time step. This is the DAT rule applied to the pair
    (vertex, collider), on the normal part of the step only, so that sliding along the surface stays free. Round
    bodies first, half-spaces last.

    The colliders are gone through twice. A clip leaves, of the part it took off, what float32 rounds it
    to: for a vertex on the surface, whose step toward it is far larger than its slide along it, that would be
    enough for the last pass to take the slide away as well. The second round takes the remainder off.

    What one collider takes off the step can point back into another (a half-space under a round body, two
    round bodies, two half-spaces at an acute angle), and going through them again does not settle it. And what two
    take off in turn can be more than either had to (two half-spaces at an obtuse angle). In both cases the nearest
    step that every collider accepts lies on one collider or on two (each stands for the plane through
    its nearest surface point): each of those is tried, cleaned by one more round, and the nearest to the
    step asked for is kept, if it is nearer to it than no step at all (with three colliders a candidate
    that passed could be centimetres long for a step of millimetres).

    Last, a step that some collider still refuses is shortened as a whole until every collider accepts it
    (a step of zero always does): three colliders at once, or two whose planes are parallel. No step is
    made in place of one that ends farther from the step asked for than no step.

    A step that the two rounds make acceptable, and no farther from the step asked for than no step, is
    kept as it is. It need not be the nearest allowed one: near such a crease it can be some percent of its
    length farther from the step asked for.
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
    needs (`DAT.truncate`)."""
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
    """Signed distance of ``x`` to the round surface of a sphere or a cut sphere (its whole sphere) where
    it was at the start of the step: its point moved back by ``linear`` and its radius by ``growth``."""
    offset = x - (collider.point - collider.linear)
    return wp.length(offset) - (collider.radius - collider.growth)


@wp.func
def _round_part(collider: _energy.Collider, x: wp.vec3, distance: float, normal: wp.vec3):
    """Whether the nearest point of a round body to ``x`` is on its round surface (not on the flat face of a cut
    sphere or its rim); ``distance`` and ``normal`` are `energy.collider_surface`'s at ``x``."""
    if collider.kind == _energy.COLLIDER_CUT_SPHERE:
        level = wp.dot(x - distance * normal - collider.point, collider.normal)
        return level < wp.min(collider.cut, collider.radius) - 1.0e-6 * wp.max(collider.radius, 1.0)
    return True


@wp.kernel(enable_backward=False)
def _keep_clear(colliders: wp.array[_energy.Collider], positions: wp.array[wp.vec3], points: wp.array[wp.vec3],
                cloth_radius: float, lifted: wp.array[wp.int32], stacks: wp.array[wp.int32]):
    """`_keep_outside` for the start of the iterations, with one more rule for the round surfaces that move: a
    point is kept as far out of the surface, where the step ends, as the vertex (``positions``) and the point were
    from it where the step began, up to the room of one layer of cloth on the body (the body's contact radius and
    the cloth's, ``cloth_radius``). The cloth that lies on a body goes with it, the gap of its contact and all.

    Out of the body alone was not enough for cloth lying on other cloth: the body's move takes both layers onto
    its new surface, the outer one gets there and the inner one, which the truncation keeps behind it, stays in
    the body by the gap between them. With the gap kept, the outer layer leaves the inner one room, and
    `_hop_again` lets the inner one follow it. Only the round surface: the flat face of a cut sphere and the
    half-spaces push the point out to their surface. ``lifted`` gets one more than the slot of the round
    body whose round surface moved the point (0 for none), and ``stacks`` a 1 at that place and at 0: with
    ``SolverConfig.stack`` the cloth farther out follows it (`NedoSolver._stack`). A move of no more than rounding,
    which cloth that lies on a still body gets, starts no stack."""
    i = wp.tid()
    x = points[i]
    start = positions[i]
    lifted[i] = 0
    for c in range(colliders.shape[0]):
        collider = colliders[c]
        if _round(collider):
            distance, normal, motion = _energy.collider_surface(collider, x)
            want = float(0.0)
            round_part = _round_part(collider, x, distance, normal)
            if round_part:
                gap = wp.min(_round_gap_before(collider, start), _round_gap_before(collider, x))
                want = wp.clamp(gap, 0.0, collider.contact_radius + cloth_radius)
            if distance < want:
                x = x + (want - distance) * normal
                if round_part and want - distance > 1.0e-6 * wp.max(collider.radius, 1.0):
                    lifted[i] = c + 1
                    stacks[0] = 1
                    stacks[c + 1] = 1
    for c in range(colliders.shape[0]):
        if colliders[c].kind == _energy.COLLIDER_HALF_SPACE:
            distance, normal, motion = _energy.collider_surface(colliders[c], x)
            if distance < 0.0:
                x = x - distance * normal
    points[i] = x


@wp.kernel(enable_backward=False)
def _stack_start(colliders: wp.array[_energy.Collider], slot: int, positions: wp.array[wp.vec3],
                 points: wp.array[wp.vec3], lifted: wp.array[wp.int32], clear: wp.array[float],
                 gap: wp.array[float], on: wp.array[wp.int32], more: wp.array[wp.int32]):
    """The stack in front of the round body ``slot``: each vertex's gap from it where the step began (``gap``) and
    the clearance of its start of the iterations from it where the step ends (``clear``); the vertices that
    `_keep_clear` moved out of the body's way start it (``on``). A vertex whose nearest point is on the flat face of a
    cut sphere or its rim is no part of it."""
    i = wp.tid()
    on[i] = 0
    clear[i] = -1.0e30
    collider = colliders[slot]
    if not _round(collider):
        return
    x = points[i]
    distance, normal, motion = _energy.collider_surface(collider, x)
    if not _round_part(collider, x, distance, normal):
        return
    gap[i] = _round_gap_before(collider, positions[i])
    clear[i] = distance
    if lifted[i] == slot + 1:
        on[i] = 1
        more[0] = 1


@wp.func
def _behind(a: int, b: int, clear: wp.array[float], gap: wp.array[float], on: wp.array[wp.int32], room: float,
            moved: wp.array[wp.int32]):
    """Vertex ``b``, farther from the body than ``a`` where the step began, keeps behind ``a`` the gap it had from
    it, up to ``room``, when ``a`` is moved out of the body's way, but goes no farther out than its own gap where the
    step began (the surface, for a vertex that began inside the body) and ``room``. Inside the body the gaps are
    depths, not layers: without that bound the cloth that a growth left deep in the body is laid out again in front
    of it as deep, and all the cloth that lies against it is carried as far, at every step."""
    if on[a] != 0 and clear[b] > -1.0e29 and gap[b] > gap[a]:
        need = wp.min(clear[a] + wp.min(gap[b] - gap[a], room), wp.max(gap[b], 0.0) + room)
        if need > clear[b] + 1.0e-7:
            wp.atomic_max(clear, b, need)
            on[b] = 1
            moved[0] = 1


@wp.kernel(enable_backward=False)
def _stack_pairs(positions: wp.array[wp.vec3], faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32],
                 vt_face: wp.array[wp.int32], pair_counts: wp.array[wp.int32], reach: float, threads: int,
                 pairs: wp.array[wp.int32]):
    """The listed vertex-triangle pairs closer than ``reach``, into ``pairs``: their number first, then their places
    in the list. Thread ``t`` of ``threads`` takes the pairs ``t``, ``t + threads``, ... below the count
    (`broadphase.pair_threads`)."""
    pair = int(wp.tid())
    count = wp.min(pair_counts[0], vt_vertex.shape[0])
    while pair < count:
        v = vt_vertex[pair]
        f = vt_face[pair]
        if v >= 0 and v < positions.shape[0] and f >= 0 and f < faces.shape[0]:
            x = positions[v]
            offset, bary = triangle_offset(positions[faces[f, 0]] - x, positions[faces[f, 1]] - x,
                                           positions[faces[f, 2]] - x, wp.vec3(0.0))
            if wp.length_sq(offset) < reach * reach:
                place = 1 + wp.atomic_add(pairs, 0, 1)
                if place < pairs.shape[0]:  # always: the list is as long as the pair list
                    pairs[place] = pair
        pair += threads


@wp.kernel(enable_backward=False)
def _stack_pass(faces: wp.array2d[wp.int32], vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32],
                pairs: wp.array[wp.int32], clear: wp.array[float], gap: wp.array[float],
                on: wp.array[wp.int32], room: float, threads: int, moved: wp.array[wp.int32]):
    """One pass of the stack over the pairs of `_stack_pairs`: the vertex and each corner of the triangle keep their
    order from the body (`_behind`), one way or the other. Thread ``t`` of ``threads`` takes the entries ``t``, ``t +
    threads``, ... below the count."""
    entry = int(wp.tid())
    count = wp.min(pairs[0], pairs.shape[0] - 1)
    while entry < count:
        pair = pairs[1 + entry]
        v = vt_vertex[pair]
        f = vt_face[pair]
        for k in range(3):
            t = faces[f, k]
            _behind(v, t, clear, gap, on, room, moved)
            _behind(t, v, clear, gap, on, room, moved)
        entry += threads


@wp.kernel(enable_backward=False)
def _stack_next(moved: wp.array[wp.int32], more: wp.array[wp.int32], passes: wp.array[wp.int32], limit: int):
    """After a pass of the stack: another one if it moved a start (``moved``, cleared for it), but no more than
    ``limit`` in a step. ``passes`` counts the passes of this body's stack in this time step, of all stacks, the
    stacks cut short at ``limit`` and the most passes of one stack."""
    passes[0] = passes[0] + 1
    passes[1] = passes[1] + 1
    passes[3] = wp.max(passes[3], passes[0])
    more[0] = moved[0]
    moved[0] = 0
    if more[0] != 0 and passes[0] >= limit:
        more[0] = 0
        passes[2] = passes[2] + 1


@wp.kernel(enable_backward=False)
def _stack_apply(colliders: wp.array[_energy.Collider], slot: int, clear: wp.array[float],
                 on: wp.array[wp.int32], points: wp.array[wp.vec3]):
    """Move the start of the iterations of each vertex of the stack out to its clearance (the half-spaces last)."""
    i = wp.tid()
    if on[i] == 0:
        return
    x = points[i]
    distance, normal, motion = _energy.collider_surface(colliders[slot], x)
    if clear[i] > distance:
        x = x + (clear[i] - distance) * normal
    for c in range(colliders.shape[0]):
        if colliders[c].kind == _energy.COLLIDER_HALF_SPACE:
            d, n, m = _energy.collider_surface(colliders[c], x)
            if d < 0.0:
                x = x - d * n
    points[i] = x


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
        rim = _energy.face_rim(collider)
        low = edges[e, 0]
        high = edges[e, 1]
        level_low, across_low = _energy.face_offset(collider, points[low])
        level_high, across_high = _energy.face_offset(collider, points[high])
        if level_low <= 0.0:
            low = edges[e, 1]
            high = edges[e, 0]
            level_low, across_low = _energy.face_offset(collider, points[low])
            level_high, across_high = _energy.face_offset(collider, points[high])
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
            level, across = _energy.face_offset(collider, points[i])
            if wp.length_sq(across) > 0.0:
                points[i] = points[i] + distance * wp.normalize(across)
            return


@wp.kernel(enable_backward=False)
def _hop_again(candidate: wp.array[wp.vec3], applied: wp.array[wp.vec3], colliders: wp.array[_energy.Collider],
               again: wp.array[wp.int32]):
    """Ask for another hop toward the start of the iterations when a vertex that the last hop moved is still inside a
    round body. Otherwise only a vertex whose step was as long as a hop may be asks for one; one held back by other
    cloth, behind a layer that the body pushed out, gets another share of its way at each hop (the truncation lets it
    go part of the way to the plane between them, placed anew at each projection). No hop needs a detection of its
    own: every vertex is kept within one ball of its way, and the lists hold every pair that can meet there."""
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
def _next_hop(held: wp.array[wp.int32], again: wp.array[wp.int32], active: wp.array[wp.int32]):
    """Another hop when a step of the last one was as long as a hop may be (``held``) or `_hop_again` asked."""
    active[0] = wp.max(held[0], again[0])
    again[0] = 0


@wp.kernel(enable_backward=False)
def _plan(candidate: wp.array[wp.vec3], guess: wp.array[wp.vec3], anchor: wp.array[wp.vec3], way: wp.array[wp.vec3],
          ball_radius: float, longest: float, refresh: wp.array[wp.int32], planned: wp.array[wp.vec3],
          ask: wp.array[wp.int32]):
    """The way of each vertex to the start of the iterations (no longer than ``longest``), and whether the time step
    needs a search: a vertex reached the edge of its room in the last one (``refresh``), or the start of the
    iterations lies outside the room around the way of the last search."""
    i = wp.tid()
    step = guess[i] - candidate[i]
    if not wp.isfinite(step):
        step = wp.vec3(0.0)
    length = wp.length(step)
    if length > longest:
        step = step * (longest / length)
    planned[i] = step
    end = candidate[i] + step - anchor[i]
    if refresh[0] != 0 or not wp.length(way_offset(end, way[i])) < ball_radius * (1.0 - 1.0e-6):
        wp.atomic_max(ask, 0, 1)


@wp.kernel(enable_backward=False)
def _may_search(refresh: wp.array[wp.int32], searched: wp.array[wp.int32], again: int, ask: wp.array[wp.int32]):
    """Whether an iteration searches: a vertex reached the edge of its room, and the time step made no search yet or
    may make another (``again``)."""
    ask[0] = wp.where(refresh[0] != 0 and (again != 0 or searched[0] == 0), 1, 0)


@wp.kernel(enable_backward=False)
def _look_ahead(candidate: wp.array[wp.vec3], displacement: wp.array[wp.vec3], fractions: wp.array[float],
                anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], ball_radius: float, left: float, longest: float,
                planned: wp.array[wp.vec3], asks: wp.array[wp.int32]):
    """The way that a search made in the iterations looks along: the step that the contacts left each vertex in this
    iteration (before its room cut it), ``left`` times over (the iterations that are still to come), no longer than
    ``longest``. A vertex asks for a new room when it is at the edge of the one it has, or would leave it with one
    more such step."""
    i = wp.tid()
    step = displacement[i] * fractions[i]
    ahead = left * step
    length = wp.length(ahead)
    if length > longest:
        ahead = ahead * (longest / length)
    planned[i] = ahead
    x = candidate[i]
    room = ball_radius - separation_eps(wp.max(1.0, wp.max(wp.abs(x))))
    offset = x - anchor[i]
    asks[i] = 0
    if (wp.length(way_offset(offset, way[i])) >= room
            or wp.length(way_offset(offset + step, way[i])) >= room):
        asks[i] = 1


@wp.kernel(enable_backward=False)
def _set_flag(target: wp.array[wp.int32], value: int):
    target[0] = value


@wp.kernel(enable_backward=False)
def _stale(refresh: wp.array[wp.int32], stale: wp.array[wp.int32]):
    """Whether the lists say nothing about where the cloth is now (`NedoSolver.invalidate`)."""
    stale[0] = wp.where(refresh[0] > 1, 1, 0)


@wp.kernel(enable_backward=False)
def _detected(refresh: wp.array[wp.int32], detections: wp.array[wp.int32]):
    refresh[0] = 0
    detections[0] = detections[0] + 1


@wp.kernel(enable_backward=False)
def _starve(incomplete: wp.array[wp.int32], pair_counts: wp.array[wp.int32], entry_total: wp.array[wp.int32],
            oversized_counts: wp.array[wp.int32], needs: wp.array[wp.int32]):
    """Note that the cloth goes on with incomplete lists (it stands still with them), and what they should have held:
    the most over the searches since `NedoSolver.grow_pairs` looked."""
    if incomplete[0] != 0:
        needs[0] = 1
        needs[1] = wp.max(needs[1], pair_counts[0])
        needs[2] = wp.max(needs[2], pair_counts[1])
        needs[3] = wp.max(needs[3], entry_total[0])
        needs[4] = wp.max(needs[4], wp.max(oversized_counts[0], oversized_counts[1]))


@wp.func
def _share_made(asked: wp.vec3, made: wp.vec3) -> float:
    """The share of the step asked of a vertex which was made, along that step; 1 where none was asked."""
    length_sq = wp.length_sq(asked)
    if length_sq > 0.0:
        return wp.clamp(wp.dot(made, asked) / length_sq, 0.0, 1.0)
    return 1.0


@wp.kernel(enable_backward=False)
def _acting_force(gradient: wp.array[wp.vec3], asked: wp.array[wp.vec3], made: wp.array[wp.vec3],
                  free: wp.array[wp.int32], share: wp.array[float], sums: wp.array[wp.float64]):
    """The share of each vertex's gradient that moves it: of the step that the last iteration asked of it, the share
    that was made. Adds up over the free vertices the squares of the whole gradients and of those shares of them.
    Launched over the parts, a thread per vertex of the part (block of ``SUM_PART``)."""
    p, lane = wp.tid()
    i = p * SUM_PART + lane
    whole, acting = wp.float64(0.0), wp.float64(0.0)
    if i < gradient.shape[0]:
        share[i] = _share_made(asked[i], made[i])
        if free[i] != 0:
            whole = wp.length_sq(wp.vec3d(gradient[i]))
            acting = wp.float64(share[i]) * wp.float64(share[i]) * whole
    whole_sum = wp.tile_sum(wp.tile(whole))
    acting_sum = wp.tile_sum(wp.tile(acting))
    if lane == 0:
        wp.atomic_add(sums, 0, whole_sum[0])
        wp.atomic_add(sums, 1, acting_sum[0])


@wp.kernel(enable_backward=False)
def _read_force(gradient: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3], share: wp.array[float],
                sums: wp.array[wp.float64], read: wp.array[wp.vec3], last_read: wp.array[wp.vec3]):
    """The gradients as the network reads them, which divides by the size of the whole: the acting share is read by its
    own size instead. Where nothing acts, all of it by the size of the whole."""
    i = wp.tid()
    times = float(1.0)
    if sums[1] > wp.float64(0.0):
        times += share[i] * (float(wp.sqrt(sums[0] / sums[1])) - 1.0)
    read[i] = times * gradient[i]
    last_read[i] = times * last_gradient[i]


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
    """The velocity filters: a blend toward the mean over the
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


@wp.kernel(enable_backward=False)
def _take_rows(source: wp.array[wp.int32], first: int, array: wp.array(dtype=Any)):
    """Row ``first + k`` of ``array`` takes the value of row ``source[k]`` (a row below ``first``)."""
    k = wp.tid()
    array[first + k] = array[source[k]]


for _type in (wp.vec3, wp.int32):  # made with the module, not at the first cut
    wp.overload(_take_rows, {"array": wp.array(dtype=_type)})


def _most_neighbours(mesh) -> int:
    """The largest number of neighbours of a vertex of the mesh (``mesh.edges``, ``mesh.rest``), itself counted."""
    edges = np.asarray(mesh.edges, dtype=np.int64)
    return int(np.bincount(edges.ravel(), minlength=len(mesh.rest)).max(initial=0)) + 1


HALF_SPACE, SPHERE, CUT_SPHERE = (int(kind) for kind in (
    _energy.COLLIDER_HALF_SPACE, _energy.COLLIDER_SPHERE, _energy.COLLIDER_CUT_SPHERE))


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
        # With room for cuts (`room.ClothModelWithRoom`), the network's neighbour table has `room.SLOTS` slots more
        # than the mesh needs (a cut gives the vertex at the tip of a slit the copy of the next one as a neighbour).
        room = getattr(model, "room", 0)
        mesh = dict(mesh_count=len(model.rest), slots=_most_neighbours(model) + _room.SLOTS) if room else {}
        self.network = NedoNetwork(weights, model.edges, n, device=d, **mesh)

        self.pieces = None
        """The pieces of the cloth (`pieces.Pieces`), for a mesh that is in several or has room for cuts."""
        if room or labels(model.edges, len(model.rest))[1] > 1:
            self.pieces = Pieces(model)

        self.clumps = Clumps(model)

        def vectors():
            return wp.zeros(n, dtype=wp.vec3, device=d)

        self.positions = wp.clone(model.rest_wp)
        self.velocity, self.previous_velocity = vectors(), vectors()
        self.candidate, self.inertial, self.guess = vectors(), vectors(), vectors()
        self.gradient, self.last_gradient, self.last_update, self.update = vectors(), vectors(), vectors(), vectors()
        self.read, self.last_read = (vectors(), vectors()) if c.held_out else (self.gradient, self.last_gradient)
        if c.held_out:
            self._share = wp.zeros(n, dtype=float, device=d)
            self._sums = wp.zeros(2, dtype=wp.float64, device=d)
        self.asked = ("update",) if c.held_out else ()
        """The arrays beside `PER_VERTEX` that a step goes on from: with ``held_out``, what the last iteration asked."""
        self.anchor, self.target, self.scratch = vectors(), vectors(), vectors()
        self.dat = DAT(model.faces_wp, model.edges_wp, n, c.dat_gamma, d)
        self.displacement, self.fractions = self.dat.displacement, self.dat.fractions
        self.target_start, self.target_end = wp.clone(model.rest_wp), wp.clone(model.rest_wp)
        self._push = wp.zeros(n, dtype=float, device=d)
        self.free = wp.ones(n, dtype=wp.int32, device=d)
        self.attach_stiffness = wp.zeros(n, dtype=float, device=d)
        self.log_scale = wp.full(3, math.log(c.initial_scale), dtype=float, device=d)
        self.new_log_scale = wp.zeros(3, dtype=float, device=d)
        self.refresh = wp.full(1, 2, dtype=wp.int32, device=d)
        """Set when a new detection is needed: at the start, after `invalidate`, and by DAT."""
        self.active = wp.zeros(1, dtype=wp.int32, device=d)
        self.again = wp.zeros(1, dtype=wp.int32, device=d)
        self.detections = wp.zeros(1, dtype=wp.int32, device=d)
        """Number of detections of the whole cloth since the solver was created (a diagnostic; `nearby.Nearby.searches`
        counts those for a few vertices)."""
        self.stack_passes = wp.zeros(4, dtype=wp.int32, device=d)
        """Passes of the stack (``SolverConfig.stack``) since the solver was created: [those of the last stack
        that ran, all of them, the stacks cut short at ``SolverConfig.stack_passes``, the most of one stack]
        (a diagnostic)."""
        self.way = vectors()
        """The way from the anchor of each vertex along which its last detection searched (zero after a plain one):
        the vertex stays within ``ball_radius`` of it until the next."""
        self._planned = vectors()
        self._ask, self._searched, self._short = (wp.zeros(1, dtype=wp.int32, device=d) for _ in range(3))
        self._starved_few = wp.zeros(1, dtype=wp.int32, device=d)  # `Nearby.search` writes it: `_shorten` decides
        self._ahead = False  # whether the projection being recorded asks for rooms a step before they are left
        self._packed = False  # whether the projection being recorded has clumps to move
        self._first = True  # whether it is the first hop or iteration of a time step
        self._hop = 0.0  # the longest step of the projection being recorded, if it is a hop
        self._lifted = wp.zeros(n, dtype=wp.int32, device=d)
        self._stacks = wp.zeros(c.max_colliders + 1, dtype=wp.int32, device=d)
        self._stack_on = wp.zeros(n, dtype=wp.int32, device=d)
        self._stack_more = wp.zeros(1, dtype=wp.int32, device=d)
        self._stack_moved = wp.zeros(1, dtype=wp.int32, device=d)
        self._stack_clear, self._stack_gap = wp.zeros(n, dtype=float, device=d), wp.zeros(n, dtype=float, device=d)
        self.colliders = [wp.zeros(c.max_colliders, dtype=_energy.Collider, device=d) for _ in range(max_steps)]

        self.energy = _energy.Energy(model, gravity=c.gravity, friction_epsilon=c.friction_epsilon,
                                     cloth_radius=c.contact_radius, cloth_stiffness=c.contact_stiffness,
                                     cloth_friction=c.cloth_friction, edge_epsilon=c.edge_epsilon)
        self.left = [0, 0]
        """The most VT pairs and EE pairs left to float64 at once by a projection that a list was too short for: the
        lists made from then on have room for them (`make_pairs`)."""
        # Cloth that can tear has more long triangles at once, and the frame in which a list grows is a long one.
        self.make_pairs(pair_layers=c.pair_layers, vt_capacity=c.vt_capacity or None,
                        ee_capacity=c.ee_capacity or None, oversized_capacity=8192 if c.search_again else 4096)
        self.needs = wp.zeros(7, dtype=wp.int32, device=d)
        """What lists that were too short for the cloth should have held, the most since `grow_pairs` looked: [1 when a
        search left the lists incomplete, VT pairs, EE pairs, grid entries, long triangles or edges, VT pairs and EE
        pairs left to float64]."""
        self._graphs = {}
        self._warned_fast_collider = False

    # ---------------------------------------------------------------- host-side helpers

    def reset(self, positions=None, velocity=None):
        """Restart from the given positions (default: the rest shape) with a cleared history."""
        d = self.device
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
        self.update.zero_()
        self.log_scale.fill_(math.log(self.config.initial_scale))
        self.incomplete.zero_()  # the detection of the next step decides again
        self.needs.zero_()
        self.invalidate()

    CAPACITIES = ("vt_capacity", "ee_capacity", "entry_capacity", "oversized_capacity")
    """The sizes of the pair search that `grow_pairs` raises, in the order of `needs`."""

    def make_pairs(self, **sizes):
        """The pair search and its lists, of the ``sizes`` of `broadphase.Broadphase`, and DAT's lists for them. The old
        ones go first: together they would be the most memory the cloth ever takes."""
        c = self.config
        self.broadphase = self.nearby = self.incomplete = None
        self.dat.vt = self.dat.ee = None
        self.broadphase = Broadphase(self.model, c.query_radius, **sizes)
        self.nearby = Nearby(self.broadphase) if c.search_again and c.search_few else None
        self.incomplete = self.broadphase.incomplete
        """1 while the pair lists in use miss pairs (a capacity overflowed in the last detection): nothing moves."""
        self.dat.resize(self.broadphase.vt_capacity, self.broadphase.ee_capacity, self.left)

    def invalidate(self):
        """Ask for a detection at the next step. Call it after changing ``positions`` from outside."""
        self.refresh.fill_(2)

    PER_VERTEX = ("positions", "velocity", "previous_velocity", "candidate", "last_gradient", "last_update",
                  "target_start", "target_end", "free")
    """The per-vertex state that a vertex's copy takes from it (`recut`)."""

    def can_recut(self) -> bool:
        """Whether `recut` can write a cut into this solver: its model keeps room for cuts."""
        return getattr(self.model, "room", 0) > 0

    def recut(self, topology, origin, positions=None) -> bool:
        """Go on with the mesh of ``topology`` (`room.Topology`), in which vertex ``i`` is vertex ``origin[i]`` of the
        mesh as it was or a copy of it (int [N']; the vertices of the mesh as it was first, in their order): the
        model and the network take it in their rows (`room.ClothModelWithRoom.recut`), each new vertex takes the
        state of the vertex it is a copy of (`PER_VERTEX`), rows that leave the mesh are parked, ``positions``
        (float [N', 3]), when given, are where the mesh's vertices are, and the next step searches for pairs anew.
        Every array, list and captured graph stays where it is. Returns False, changing nothing, when the rows or the
        network's table cannot hold the mesh (`can_recut` must hold). It waits for the device."""
        m, d = self.model, self.device
        before, after = len(m.rest), len(topology.rest)
        if not m.fits(topology) or not self.network.recut(
                topology.edges, after, adjacency_offsets=topology.adjacency_offsets, adjacency=topology.adjacency,
                moved=topology.moved):
            return False
        m.recut(topology)
        self.pieces.update()
        if after > before:
            source = wp.array(np.asarray(origin, dtype=np.int32)[before:], dtype=wp.int32, device=d)
            for name in self.PER_VERTEX + self.asked:
                array = getattr(self, name)
                wp.launch(_take_rows, dim=after - before, inputs=[source, before, array], device=d)
        elif after < before:  # parked: at their place, with no speed, no history, pinned
            for name in self.PER_VERTEX + self.asked:
                array = getattr(self, name)
                if name in ("positions", "candidate", "target_start", "target_end"):
                    wp.copy(array, m.rest_wp, dest_offset=after, src_offset=after, count=before - after)
                else:
                    array[after:before].zero_()
        if positions is not None:
            x = wp.array(np.asarray(positions, dtype=np.float32), dtype=wp.vec3, device=d)
            wp.copy(self.positions, x)
            wp.copy(self.candidate, x)
        self.invalidate()
        wp.synchronize_device(d)
        return True

    def grow_pairs(self, limit: int = 1 << 26) -> bool:
        """Make room for what the lists could not hold (`needs`), and ask for a new detection.

        Every capacity that overflowed grows to at least twice its size and 1.5 times what was needed, up to
        ``limit`` entries. The frames are captured again at the next `simulate`. It waits for the device.
        Returns False when nothing can grow any more. The cloth then stays still until it is reset, or until
        the host moves a free vertex and the pairs of the new detection fit: nothing moves, so no other
        detection runs, and a held vertex that the host moves does not start one.
        """
        needs = self.needs.numpy().copy()  # on the CPU numpy() is the array itself
        self.needs.zero_()
        b = self.broadphase

        def grown(capacity, needed):
            if needed <= capacity:
                return capacity
            return min(int(limit), max(2 * capacity, int(1.5 * needed)))

        sizes = {name: grown(getattr(b, name), int(need)) for name, need in zip(self.CAPACITIES, needs[1:5])}
        longer = any(sizes[name] != getattr(b, name) for name in sizes)
        if not longer and not needs[5] and not needs[6]:
            return False
        self._graphs = {}
        self.left = [max(most, int(need)) for most, need in zip(self.left, needs[5:7])]
        if longer:
            del b
            self.make_pairs(**sizes)
        else:
            self.dat.vt = self.dat.ee = None  # the old lists go first
            self.dat.resize(b.vt_capacity, b.ee_capacity, self.left)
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
        collider that is no collider: a field that is not finite in float32 (one such frame leaves nothing to
        simulate from), an unknown kind, a normal that is not a unit vector (one within a thousandth of unit length
        is made unit, in the caller's struct, once the whole list is taken), a negative radius, contact radius,
        stiffness (a body that pulls cloth in) or friction. A collider that is finite but absurd (a radius of 1e30 m)
        is the caller's business. A list that is refused changes nothing.

        A collider is met where it is at the end of the time step: one whose surface advances more than
        ``predictor_passes * ball_radius`` in a step runs over vertices faster than any can get out of its way, and
        they then leave it on the nearer side. That is warned about, once (a rotation is not looked at);
        ``stacklevel`` is that of ``warnings.warn``, for a caller that forwards its own caller's colliders. Cloth
        pushed into other cloth follows a slower body only.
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
            if collider.kind not in (HALF_SPACE, SPHERE, CUT_SPHERE):
                raise ValueError(f"{where} is of the unknown kind {collider.kind}")
            if collider.kind == CUT_SPHERE and not float(collider.cut) > -float(collider.radius):
                raise ValueError(f"{where}: its plane leaves nothing of the sphere (cut <= -radius)")
            direction = [float(x) for x in collider.normal]
            length = math.sqrt(sum(x * x for x in direction))
            if collider.kind != SPHERE and abs(length - 1.0) > 1.0e-3:
                raise ValueError(f"{where}: its normal is not a unit vector")
            if float(collider.contact_radius) < 0.0 or (collider.kind != HALF_SPACE and float(collider.radius) < 0.0):
                raise ValueError(f"{where} has a negative radius or contact radius")
            if (float(collider.stiffness) < 0.0 or float(collider.friction) < 0.0
                    or float(collider.face_friction) < 0.0):
                raise ValueError(f"{where} has a negative stiffness or friction")
        reach = self.config.predictor_passes * self.config.ball_radius
        for collider in colliders if not self._warned_fast_collider else ():
            if collider.kind == 0:
                continue
            # How far the surface comes toward the cloth: a half-space along its normal, a round body less if it
            # shrinks.
            if collider.kind == HALF_SPACE:
                advance = max(float(wp.dot(collider.linear, collider.normal)), 0.0)
            else:
                advance = max(float(wp.length(collider.linear)) + float(collider.growth), 0.0)
            if advance > reach * (1.0 + 1.0e-6):
                self._warned_fast_collider = True
                warnings.warn(f"the surface of a collider advances {advance:.3f} m in one time step, more than "
                              f"the {reach:.3f} m the cloth can move out of its way: it can pass through the "
                              f"cloth", RuntimeWarning, stacklevel=stacklevel)
                break
        for collider in colliders:  # the list is taken: directions that are off unit length are made unit
            if collider.kind in (HALF_SPACE, CUT_SPHERE):
                direction = [float(x) for x in collider.normal]
                length = math.sqrt(sum(x * x for x in direction))
                if abs(length - 1.0) > 1.0e-6:
                    collider.normal = wp.vec3(*(x / length for x in direction))
        wp.copy(self.colliders[step],
                _energy.collider_array(colliders, capacity=self.config.max_colliders, device=self.device))

    # ---------------------------------------------------------------- one step

    def _detect(self, way=None):
        """List the pairs that can meet while every vertex stays within ``ball_radius`` of where it is, or of its way
        ``way`` from there."""
        if way is None:
            self.way.zero_()
        else:
            wp.copy(self.way, way)
        self.broadphase.detect(self.candidate, way)
        wp.copy(self.anchor, self.candidate)
        wp.launch(_detected, dim=1, inputs=[self.refresh, self.detections], device=self.device)
        wp.launch(_set_flag, dim=1, inputs=[self._searched, 1], device=self.device)

    def _detect_ways(self):
        self._detect(self._planned)

    def _detect_along(self):
        """The search at the start of a step, along the planned ways, and a note when the lists cannot hold its pairs:
        nothing moves then, and `driver.ClothDriver.frame` runs the frame again with longer ones. No plain search takes
        its place: the hops would end one ball radius from where the step began, and a body that advances farther in a
        step would leave cloth inside."""
        self._detect_ways()
        self._note_short()

    def _shorten(self):
        """A plain search in the iterations when the lists cannot hold the pairs of the last one (long ways in a tight
        knot have several times as many), and a note when they are too short for that too."""
        wp.capture_if(self.incomplete, on_true=self._detect_short)

    def _detect_short(self):
        self._detect()
        self._note_short()

    def _note_short(self):
        b = self.broadphase
        wp.launch(_starve, dim=1, inputs=[self.incomplete, b.pair_counts, b.entry_total, b.oversized_counts,
                                          self.needs], device=self.device)

    def _detect_here(self):
        self._detect()
        self._note_short()

    def _search_few(self, left):
        """New rooms in the iterations, ``left`` of which are still to come, for the vertices that ask for one
        (`_look_ahead`), and the pairs that can meet there: a search for those vertices, or for the whole cloth when
        they are many."""
        c, near = self.config, self.nearby
        wp.launch(_look_ahead, dim=self.vertex_count,
                  inputs=[self.candidate, self.displacement, self.fractions, self.anchor, self.way, c.ball_radius,
                          float(left), c.predictor_passes * c.ball_radius, self._planned, near.asks],
                  device=self.device)
        near.search(self.candidate, self._planned, self.anchor, self.way, self._starved_few, self.refresh)
        wp.capture_if(near.much, on_true=self._detect_ways)
        self._shorten()

    def _project(self, applied):
        """Truncate ``displacement``, move the candidate and write the step really made into ``applied``."""
        c = self.config
        if self._packed:  # the first projection of a kind says whether the next ones have clumps to move
            if self._first:
                self.clumps.going.zero_()
            wp.capture_if(self.clumps.any if self._first else self.clumps.going, on_true=self._move_clumps)
            self._first = False
        self.dat.truncate(self.candidate, self.broadphase, before_cut=self._slid_back, needed=self.needs[5:7])
        self.dat.apply(self.candidate, self.anchor, self.way, c.ball_radius, self.candidate, applied, self.refresh,
                       self._short, longest=self._hop, ahead=self._ahead)
        if self._packed:
            self.clumps.whole(self, applied, self._hop)

    def _move_clumps(self):
        self.clumps.move(self, self._hop)

    def _slid_back(self, asked, changed):
        wp.launch(_slid_back, dim=self.vertex_count,
                  inputs=[self.candidate, self._step_colliders, self.config.dat_gamma, asked, changed,
                          self.displacement], device=self.device)

    def _read_held(self):
        """With `held_out`: the gradients as the network is to read them (`_read_force`), from the last step asked,
        ``update``, and what was made of it, ``last_update``."""
        n, d = self.vertex_count, self.device
        self._sums.zero_()
        wp.launch_tiled(_acting_force, dim=[-(-n // SUM_PART)],
                        inputs=[self.gradient, self.update, self.last_update, self.free],
                        outputs=[self._share, self._sums], block_dim=SUM_PART, device=d)
        wp.launch(_read_force, dim=n, inputs=[self.gradient, self.last_gradient, self._share, self._sums],
                  outputs=[self.read, self.last_read], device=d)

    def _clip_displacement(self):
        wp.launch(_clip_to_colliders, dim=self.vertex_count,
                  inputs=[self.candidate, self._step_colliders, self.config.dat_gamma, self.displacement],
                  device=self.device)

    def _stack(self, colliders):
        """The cloth in front of a round body starts its iterations out of the body's way as a whole: a vertex that
        `_keep_clear` moved out takes with it the cloth farther out that is closer to it than the query radius
        (`_stack_pairs`), layer after layer, each keeping the gap it had from the one under it where the step began, up
        to the room of one layer (the cloth's contact radius), and none farther from the body than its own gap then
        (the surface, for cloth that began inside the body) and that room. Only the starts move: the hops toward them
        and the iterations are truncated as in any step. The gap grows strictly along a chain, so the passes end; at
        most ``stack_passes`` of them are made in a step. Nothing runs for a body that moved no start."""
        # one element each: without a graph, capture_if copies the whole condition into one
        wp.capture_if(self._stacks[:1], on_true=self._stack_bodies, colliders=colliders)

    def _stack_bodies(self, colliders):
        b, c, d = self.broadphase, self.config, self.device
        wp.launch(_set_flag, dim=1, inputs=[self._ask, 0], device=d)
        wp.launch(_stale, dim=1, inputs=[self.refresh, self._ask], device=d)
        wp.capture_if(self._ask, on_true=self._detect_here)
        # The searches of the iterations leave pairs of rooms along the ways in the lists, up to eight balls apart:
        # through them the stack would lift cloth that lies against nothing it carries.
        threads = pair_threads(b.vt_capacity, d)
        near = self.dat.vt.near  # free between two projections: DAT empties its lists as it starts
        wp.launch(_set_flag, dim=1, inputs=[near, 0], device=d)
        wp.launch(_stack_pairs, dim=threads,
                  inputs=[self.candidate, self.model.faces_wp, b.vt_vertex, b.vt_face, b.pair_counts, c.query_radius,
                          threads, near], device=d)
        for slot in range(c.max_colliders):
            wp.capture_if(self._stacks[slot + 1:slot + 2], on_true=self._stack_body, colliders=colliders, slot=slot)

    def _stack_body(self, colliders, slot):
        d, n = self.device, self.vertex_count
        wp.launch(_set_flag, dim=1, inputs=[self._stack_more, 0], device=d)
        wp.launch(_set_flag, dim=1, inputs=[self._stack_moved, 0], device=d)
        wp.launch(_set_flag, dim=1, inputs=[self.stack_passes, 0], device=d)
        wp.launch(_stack_start, dim=n, inputs=[colliders, slot, self.positions, self.guess, self._lifted,
                                               self._stack_clear, self._stack_gap, self._stack_on,
                                               self._stack_more], device=d)
        wp.capture_while(self._stack_more, self._stack_once)
        wp.launch(_stack_apply, dim=n, inputs=[colliders, slot, self._stack_clear, self._stack_on, self.guess],
                  device=d)

    def _stack_once(self):
        b, d = self.broadphase, self.device
        threads = pair_threads(b.vt_capacity, d)
        wp.launch(_stack_pass, dim=threads,
                  inputs=[self.model.faces_wp, b.vt_vertex, b.vt_face, self.dat.vt.near, self._stack_clear,
                          self._stack_gap, self._stack_on, self.config.contact_radius, threads, self._stack_moved],
                  device=d)
        wp.launch(_stack_next, dim=1, inputs=[self._stack_moved, self._stack_more, self.stack_passes,
                                              self.config.stack_passes], device=d)

    def _predictor_pass(self):
        wp.launch(_toward_guess, dim=self.vertex_count,
                  inputs=[self.candidate, self.guess, self.incomplete, self._hop, self.displacement,
                          self.fractions],
                  device=self.device)
        self._clip_displacement()
        self._project(self.scratch)  # not the history: the network must only see its own updates
        wp.launch(_hop_again, dim=self.vertex_count,
                  inputs=[self.candidate, self.scratch, self._step_colliders, self.again], device=self.device)

    def _fall(self, look):
        self.pieces.fall(self, self._step_colliders, look)

    def _settle_packed(self):
        self._settle(True)

    def _settle_loose(self):
        self._settle(False)

    def _settle(self, packed):
        """The candidate's way to the start of the iterations, and the iterations. ``packed``: with clumps to move."""
        c, d, n = self.config, self.device, self.vertex_count
        dt, colliders = c.dt, self._step_colliders
        self._packed = packed
        # The way to the start of the iterations, in hops of one ball radius at most. A hop in which no vertex went that
        # far arrived: the next are skipped, unless a vertex that it moved is still inside a round body (`_hop_again`).
        wp.launch(_set_flag, dim=1, inputs=[self.active, 1], device=d)
        wp.launch(_set_flag, dim=1, inputs=[self._short, 0], device=d)
        self._hop = c.ball_radius
        self._first = True
        for _ in range(c.predictor_passes):
            wp.capture_if(self.active, on_true=self._predictor_pass)
            wp.launch(_next_hop, dim=1, inputs=[self._short, self.again, self.active], device=d)
            wp.launch(_set_flag, dim=1, inputs=[self._short, 0], device=d)
        self._hop = 0.0
        self._first = True

        for iteration in range(c.iterations):
            self.energy.gradient(self.candidate, self.inertial, self.positions, dt, self.gradient,
                                 pairs=self.broadphase, colliders=colliders,
                                 attach_stiffness=self.attach_stiffness, attach_target=self.target)
            if c.held_out:  # `update` still is what the last iteration asked for, `last_update` what it made of it
                self._read_held()
            self.network.forward(self.read, self.last_read, self.last_update, self.free, self.log_scale,
                                 self.new_log_scale, self.update, sized_by=self.gradient if c.held_out else None)
            if self.pieces is not None:  # the pairs, the longest list, are looked at in the first and last iterations
                wp.capture_if(self.pieces.several, on_true=self._fall, look=iteration in (0, c.iterations - 1))
            wp.launch(_toward_update, dim=n,
                      inputs=[self.candidate, self.update, self.free, self.target, self.incomplete,
                              self.displacement, self.fractions], device=d)
            self._clip_displacement()
            self._ahead = self.nearby is not None
            self._project(self.scratch)
            self._ahead = False
            wp.launch(_remember, dim=n,
                      inputs=[self.incomplete, self.network.rms, self.gradient, self.scratch, self.new_log_scale,
                              self.last_gradient, self.last_update, self.log_scale], device=d)
            if self.nearby is not None:
                if iteration < c.iterations - 1:  # after the last, the next step's own search serves
                    wp.capture_if(self.refresh, on_true=self._search_few, left=c.iterations - 1 - iteration)
            else:
                wp.launch(_may_search, dim=1, inputs=[self.refresh, self._searched, int(c.search_again), self._ask],
                          device=d)
                wp.capture_if(self._ask, on_true=self._detect_here)
        self._packed = False

    def step(self, index: int = 0, count: int = 1):
        """Advance by one time step: step ``index`` of the ``count`` steps of a frame."""
        c, d, n = self.config, self.device, self.vertex_count
        dt = c.dt
        colliders = self._step_colliders = self.colliders[min(index, len(self.colliders) - 1)]
        wp.launch(_targets, dim=n, inputs=[self.target_start, self.target_end, (index + 1) / count, self.target],
                  device=d)
        wp.launch(_keep_outside, dim=n, inputs=[colliders, self.target], device=d)  # no vertex is sent into a solid
        wp.launch(_predict, dim=n,
                  inputs=[self.positions, self.velocity, self.previous_velocity, self.free, self.target,
                          dt * math.exp(-c.damping_rate * dt), dt, c.gravity * dt * dt,
                          c.initialization == "adaptive", c.sleep_speed, self.inertial, self.guess,
                          self.candidate], device=d)
        # The iterations start outside the colliders, even one that moved over the cloth.
        if c.stack:
            self._stacks.zero_()
        wp.launch(_keep_clear, dim=n, inputs=[colliders, self.positions, self.guess, c.contact_radius,
                                              self._lifted, self._stacks], device=d)
        if c.face_edges:
            wp.launch(_rim_edges, dim=self.model.edge_count,
                      inputs=[colliders, self.model.edges_wp, self.guess, c.ball_radius, self._push], device=d)
            wp.launch(_rim_apply, dim=n, inputs=[colliders, self._push, self.guess], device=d)
        wp.launch(_set_flag, dim=1, inputs=[self._searched, 0], device=d)
        if c.stack:  # the stack reads the pairs around x, and moves the guess
            if self.nearby is None:  # else the stack makes that search itself, when it runs (`_stack_bodies`)
                wp.capture_if(self.refresh, on_true=self._detect_here)
            self._stack(colliders)
        wp.launch(_set_flag, dim=1, inputs=[self._ask, 0], device=d)
        wp.launch(_plan, dim=n, inputs=[self.candidate, self.guess, self.anchor, self.way, c.ball_radius,
                                        c.predictor_passes * c.ball_radius, self.refresh, self._planned, self._ask],
                  device=d)
        wp.capture_if(self._ask, on_true=self._detect_along)
        # Recorded twice, so that cloth without a clump has one flag to test in a time step, not one a projection.
        self.clumps.find(self)
        wp.capture_if(self.clumps.any, on_true=self._settle_packed, on_false=self._settle_loose)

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

    def simulate(self, steps: int = 1, capture: bool = True):
        """Advance by ``steps`` time steps from one CUDA graph (captured on the first call for this count). Without
        ``capture``, when there is no graph for this count yet, the steps are launched one by one instead (each
        conditional part of a step then reads its flag back on the host)."""
        if steps > len(self.colliders):
            raise ValueError(f"the solver was created for at most {len(self.colliders)} steps per frame")
        graph = self._graphs.get(steps)
        if graph is None and not capture:
            for s in range(steps):
                self.step(s, steps)
            return
        if graph is None:
            graph = self.record(steps)
        wp.capture_launch(graph)

    def record(self, steps: int = 1):
        """The CUDA graph of a frame of ``steps`` time steps, captured when there is none yet. Nothing runs: the state
        stays as it is."""
        graph = self._graphs.get(steps)
        if graph is None:
            # Python's cycle collector waits while the steps are captured: what it frees there can end the capture
            # (Warp frees pinned host memory with cudaFreeHost, which a capturing stream does not allow, and no error
            # is shown until the next launch fails).
            collecting = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    for s in range(steps):
                        self.step(s, steps)
            finally:
                if collecting:
                    gc.enable()
            graph = self._graphs[steps] = capture.graph
        return graph
