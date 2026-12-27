# SPDX-License-Identifier: Apache-2.0
#
# Gradient and terms of the incremental potential of one cloth time step.
#
# Adapted from NeDO (https://github.com/zhojyu/nedo, Apache-2.0), files
# nedo/energy/kernels.py, nedo/energy/contact.py, nedo/energy/physical.py and
# nedo/energy/stitch.py; the triangle closest point comes through
# geometry.triangle_offset. Changes: analytic colliders (half-space, sphere,
# infinite cylinder) evaluated at the iterate
# instead of contact planes frozen for the step, one contact radius, stiffness
# and friction per collider, a body's penalty continued inside the body with
# the load it has at the surface, per-vertex attachment springs, pair lists read up
# to a device count (a fixed number of threads, each taking every n-th pair below
# it: broadphase.pair_threads), no bounding-sphere pre-cull of
# the pairs, VT and EE separations (and the choice of the closest triangle
# feature) formed from difference vectors instead of absolute closest points
# (same rules, less float32 rounding at large coordinates), energy terms summed
# on the device in float64 (membrane, inertia, gravity and attachment values
# also evaluated in float64), mat22 rest matrices, no PyTorch.

"""Incremental potential of the NeDO cloth solver.

The potential of one implicit-Euler step is

    G(x) = sum_i m_i |x_i - inertial_i|^2 / (2 dt^2) + g m_i y_i      inertia, gravity
         + sum_faces A Psi(F) + sum_hinges 0.5 w theta^2              membrane, bending
         + body contact + body friction                               analytic colliders
         + cloth contact + cloth friction                             VT and EE pairs
         + sum_i 0.5 k_i |x_i - target_i|^2                           attachment springs

A gradient evaluation is four launches on one stream: ``vertex_gradient`` writes the gradient, then
``elasticity_gradient``, ``contact_vt_gradient`` and ``contact_ee_gradient`` add to it with atomics.

Contact law (both bodies and cloth): ``E = k p^3 / (3 r)`` with ``p = max(r - d, 0)``; the load is
``k p^2 / r``. Inside a body (``d < 0``) the load stays at its value on the surface, ``k r``: see
`body_potential`. Friction is the smoothed Coulomb law of the release: the load, the normal and the
barycentric weights are taken at the iterate and held constant in the friction gradient, which is the
semi-implicit (lagged) friction gradient of the release, not the gradient of a potential.

The bounding-sphere pre-cull of the release (``build_primitive_spheres``) is dropped. Measured on an RTX 5090
(CUDA graph replay, two stacked 401 x 201 sheets, h = 0.015 m, every pair within 0.02 m: 2.7 M VT + 7.2 M EE
pairs): VT + EE gradient 0.12-0.14 ms without it against 0.14-0.16 ms with it at a 5 mm gap (no active pair),
0.145 ms against 0.172 ms at a 1.5 mm gap (every vertex in contact). The sphere test reads one more random
vec4 per primitive before the positions that the box cull reads anyway.
"""

import numpy as np
import warp as wp

from .broadphase import pair_threads
from .geometry import separation_eps, triangle_offset

wp.set_module_options({"enable_backward": False})

TERM_BINS = 1024
"""Default number of columns of the energy partials (spreads the float64 atomics)."""

TERM_NAMES = (
    "inertia",
    "gravity",
    "membrane",
    "bending",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
    "attachment",
)
"""Order of the terms in the float64 array written by the energy kernels."""

_INERTIA = wp.constant(0)
_GRAVITY = wp.constant(1)
_MEMBRANE = wp.constant(2)
_BENDING = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)
_ATTACHMENT = wp.constant(8)

COLLIDER_NONE = wp.constant(0)
COLLIDER_HALF_SPACE = wp.constant(1)
COLLIDER_SPHERE = wp.constant(2)
COLLIDER_CYLINDER = wp.constant(3)
COLLIDER_CUT_SPHERE = wp.constant(4)

DET_FLOOR = wp.constant(1.0e-20)
"""Below this value of ``det = J^2`` the membrane density continues linearly in ``det``."""


@wp.struct
class Collider:
    """An analytic collider, its motion over the step and its contact law."""

    kind: int
    """0 none, 1 half-space, 2 sphere, 3 infinite cylinder, 4 cut sphere (the part of a sphere on one side of a
    plane)."""
    point: wp.vec3
    """Half-space: a point of the plane. Sphere, cut sphere: centre at the end of the step. Cylinder: a point of
    the axis."""
    normal: wp.vec3
    """Half-space: unit normal pointing out of the solid. Cylinder: unit direction of the axis. Cut sphere: unit
    normal of its flat face, pointing out of the solid. Unused for a sphere."""
    radius: float
    """Radius of the sphere, cut sphere or cylinder at the end of the step."""
    cut: float
    """Cut sphere: distance from ``point`` along ``normal`` of the plane of its flat face (above ``-radius``; from
    ``radius`` on, the plane misses the sphere)."""
    face_friction: float
    """Cut sphere: Coulomb coefficient of its flat face, rim included (``friction`` is that of its round part)."""
    linear: wp.vec3
    """Translation of the body over the step."""
    angular: wp.vec3
    """Rotation vector of the body over the step, about ``point``."""
    growth: float
    """Change of the radius over the step."""
    contact_radius: float
    """r_b: the penalty acts when the signed distance is below it."""
    stiffness: float
    """k_b."""
    friction: float
    """Coulomb coefficient mu."""


# ---------------------------------------------------------------------------------------------------------------------
# Laws shared by the body and the cloth contacts (energy/contact.py of the release)


@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    """Cubic penalty ``k p^3 / (3 r)`` with ``p = max(r - d, 0)`` and its load ``k p^2 / r`` (= -dE/dd)."""
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


@wp.func
def body_potential(distance: float, radius: float, stiffness: float):
    """`contact_potential` outside a body; inside it (``distance < 0``) the load stays at its value on the
    surface, ``k r``, and the energy grows linearly. Value and load are continuous at the surface; the load's
    slope is not (``-2 k`` outside, 0 inside). The friction inside a body, ``mu`` times the load, stays at
    ``mu k r`` with it.

    The release's cubic law gives a vertex 9 cm inside a body a load of 4000 N at the default stiffness. No
    step of the cloth takes a vertex there, only a body that moves over it, and the vertex leaves by the
    predictor's hops, not by that load. But the network has one scale for the whole cloth (the RMS of the
    gradient, and three step scales), and a handful of such loads set it: 20 where 0.01 to 0.5 is usual,
    and half of the deepest vertices then get updates that point into the body. The law that replaced it
    went on along the load's tangent, ``k r (1 - 2 d / r)`` (182 N at 9 cm). Measured in the cloth
    application at 201 x 201 vertices: with the cubic law, folds that a sphere had run over stayed hooked
    into each other inside it for good in 2 runs of 7, with the tangent law in 1 of 6; restarted from one
    such state, 16 vertices up to 88 mm inside, they all came out in 8 runs of 10 with the tangent law (in
    7 to 48 frames) and in none of 6 with the cubic one. The scale decides the first frames: once the step
    scales have fallen, what holds such folds is the truncation of the cloth against itself (fractions near
    0 between layers pressed together), and the load has little say. A constant load inside (the folds came
    out in 2 runs of 3) and an RMS clipped at ten times itself (the folds stay: the cloth at rest then sets
    the step scales) did no better there. Cloth pinched under a body at the ground was 55 mm deep in it
    against 40 on average, over six runs each (28 to 85 and 31 to 60 mm): too few to tell the cubic and the
    tangent law apart there.

    The constant load is better where the sphere is rolled at its speed limit into the heap of the fallen
    cloth (from two saved heaps, 60 runs per law in two interleaved batches; under either law every roll
    runs up to the sphere's room, 89 mm, into the heap). With the tangent law 35 runs ended with edges at 2
    to 9 times their length, 29 of them with cloth left inside the sphere; with this law 11 (at most 4.6
    times), and 11 with cloth inside. It takes both halves: the tangent load with its friction held at
    ``mu k r`` left 28 runs of 60 stretched, this load with the friction of the tangent law 47 (48 with
    cloth inside). The RMS is not the route: the tangent law with the RMS that this law gives (0.7 instead
    of 2.3, median in the roll) left 33 of 60 stretched, this law with the RMS of the tangent law (1.9
    instead of 0.4) 8. The cost: cloth that a moving sphere runs over goes deeper into it (at most 18.5 mm
    against 10.9, median of 36 runs, the sphere driven 1.4 m through the cloth draped on it); it is out the
    frame after the sphere stops. Cloth caught in a sphere that stands still stays caught under either law
    (60 frames at rest from saved states: 26 runs of 32 with this law, 22 of 24 with the tangent law).
    Taking the sphere away freed 21 runs of 24; switching off the cloth's contact with itself freed all 24,
    the cloth then passing through itself.
    """
    if distance >= 0.0:
        return contact_potential(distance, radius, stiffness)
    top = stiffness * radius
    return top * radius / 3.0 - top * distance, top


@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    """Smoothed Coulomb work ``load * psi(|u_T|)`` and its gradient by the relative displacement.

    ``psi(s) = s^2 / eps - s^3 / (3 eps^2)`` below ``eps`` and ``s - eps / 3`` above.
    """
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient


# ---------------------------------------------------------------------------------------------------------------------
# Analytic colliders


@wp.func
def _cut_sphere_surface(collider: Collider, x: wp.vec3):
    """Signed distance and unit normal of a cut sphere: the round part, the flat face or the rim between them,
    whichever holds the nearest point of the solid (inside it, whichever surface is nearer)."""
    face = collider.normal
    radius = collider.radius
    cut = wp.min(collider.cut, radius)
    offset = x - collider.point
    length = wp.length(offset)
    height = wp.dot(offset, face)
    across = offset - height * face
    spread = wp.length(across)
    round_normal = -face
    if length > 0.0:
        round_normal = offset / length
    round_distance = length - radius
    face_distance = height - cut
    rim = wp.sqrt(wp.max(radius * radius - cut * cut, 0.0))
    if round_distance <= 0.0 and face_distance <= 0.0:  # inside: the nearer surface
        if face_distance > round_distance:
            return face_distance, face
        return round_distance, round_normal
    if face_distance >= 0.0 and spread <= rim:  # over the face
        return face_distance, face
    if height * radius <= cut * length:  # the nearest point of the whole sphere is on the round part
        return round_distance, round_normal
    out = wp.vec3(0.0)
    if spread > 0.0:
        out = across / spread
    # Nearest to the rim. Within float32 rounding of the rim (1e-8 m at 0.5 m) the direction of `corner` is
    # noise; it is kept between the normals of the two surfaces that meet there (the round part's, at angle
    # `edge` from the plane of the face, and the face's), where any plane through the rim leaves the solid on
    # one side: the clip of the solver (solver._clip) bounds a step by that plane.
    along = spread - rim
    up = height - cut
    distance = wp.sqrt(along * along + up * up)
    edge_along = rim / radius
    edge_up = cut / radius
    if along * edge_up > up * edge_along:  # beyond the round part's normal
        along = edge_along
        up = edge_up
    if along < 0.0:  # beyond the face's normal
        along = 0.0
        up = 1.0
    scale = wp.sqrt(along * along + up * up)
    normal = face
    if scale > 0.0:
        normal = (along * out + up * face) / scale
    return distance, normal


@wp.func
def collider_surface(collider: Collider, x: wp.vec3):
    """Signed distance of ``x`` to the collider, unit normal, and motion over the step of the surface point.

    The surface point is ``p = x - d n``; its motion is ``linear + angular x (p - point) + growth n``, and on a
    cut sphere ``linear + angular x (p - point) + growth (p - point) / radius`` (the body scaled about its
    centre: ``growth n`` on the round part).
    At the exact centre of a sphere the normal is ``(0, 1, 0)``; on the axis of a cylinder it is a direction
    across the axis.
    """
    normal = collider.normal
    distance = wp.dot(x - collider.point, normal)
    if collider.kind == COLLIDER_CUT_SPHERE:
        distance, normal = _cut_sphere_surface(collider, x)
        surface = x - distance * normal
        relative = surface - collider.point
        motion = (collider.linear + wp.cross(collider.angular, relative)
                  + (collider.growth / wp.max(collider.radius, 1.0e-12)) * relative)
        return distance, normal, motion
    if collider.kind == COLLIDER_SPHERE:
        offset = x - collider.point
        length = wp.length(offset)
        normal = wp.vec3(0.0, 1.0, 0.0)
        if length > 0.0:
            normal = offset / length
        distance = length - collider.radius
    elif collider.kind == COLLIDER_CYLINDER:
        axis = collider.normal
        offset = x - collider.point
        across = offset - wp.dot(offset, axis) * axis
        length = wp.length(across)
        if length > 1.0e-6 * wp.max(1.0, wp.length(offset)):
            normal = across / length
        else:  # on the axis, where what is left of ``across`` is rounding
            normal = wp.cross(axis, wp.vec3(1.0, 0.0, 0.0))
            if wp.length_sq(normal) < 0.25:
                normal = wp.cross(axis, wp.vec3(0.0, 1.0, 0.0))
            normal = wp.normalize(normal)
        distance = length - collider.radius
    surface = x - distance * normal
    motion = collider.linear + wp.cross(collider.angular, surface - collider.point) + collider.growth * normal
    return distance, normal, motion


@wp.func
def body_contact_terms(
    x_i: wp.vec3, current_i: wp.vec3,
    colliders: wp.array(dtype=Collider), collider_count: int, epsilon: float,
):
    """Contact energy, friction work, contact gradient and friction gradient of one vertex, all colliders."""
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for c in range(wp.min(collider_count, colliders.shape[0])):
        collider = colliders[c]
        if collider.kind != COLLIDER_NONE and collider.contact_radius > 0.0:
            distance, normal, motion = collider_surface(collider, x_i)
            value, load = body_potential(distance, collider.contact_radius, collider.stiffness)
            if load > 0.0:
                energy += value
                contact_gradient -= load * normal
                relative = (x_i - current_i) - motion
                friction = collider.friction
                if collider.kind == COLLIDER_CUT_SPHERE:  # the nearest point on the plane: the face or its rim
                    level = wp.dot(x_i - distance * normal - collider.point, collider.normal)
                    if level >= wp.min(collider.cut, collider.radius) - 1.0e-6 * wp.max(collider.radius, 1.0):
                        friction = collider.face_friction
                f_value, f_gradient = friction_work(relative, normal, friction * load, epsilon)
                work += f_value
                slip_gradient += f_gradient
    return energy, work, contact_gradient, slip_gradient


# ---------------------------------------------------------------------------------------------------------------------
# Elasticity


@wp.func
def membrane(a: wp.vec3, b: wp.vec3, dm: wp.mat22, area: float, mu: float, bulk: float, slope: float,
             compute_value: bool, compute_gradient: bool):
    """Stable neo-Hookean membrane of one triangle, ``A [mu/2 (|F|^2 - 2J) + bulk/2 (J - 1)^2]``.

    ``a, b`` are the edges ``x_j - x_i`` and ``x_k - x_i``; ``F = [a, b] @ dm``. ``J = |f0 x f1|`` is floored
    at 1e-10 and the density continues linearly in ``det = J^2`` below 1e-20 (C^1).

    Returns the energy and the gradients by ``x_j`` and ``x_k`` (the gradient by ``x_i`` is minus their sum).
    """
    f0 = a * dm[0, 0] + b * dm[1, 0]
    f1 = a * dm[0, 1] + b * dm[1, 1]
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    ratio = wp.sqrt(wp.max(determinant, DET_FLOOR))
    value = float(0.0)
    g1 = wp.vec3(0.0)
    g2 = wp.vec3(0.0)
    if compute_value:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < DET_FLOOR:
            density += slope * (determinant - DET_FLOOR)
        value = area * density
    if compute_gradient:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < DET_FLOOR:
            derivative = slope
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1 = p0 * dm[0, 0] + p1 * dm[0, 1]
        g2 = p0 * dm[1, 0] + p1 * dm[1, 1]
    return value, g1, g2


@wp.func
def strap(a: wp.vec3, b: wp.vec3, dm: wp.mat22, sewn: wp.vec3):
    """A webbing sewn along the direction ``(sewn[0], sewn[1])`` of a triangle's rest frame, ``sewn[2]`` its stiffness
    times the area: the energy ``sewn[2] (s^2 - 1)^2 / 4`` at the stretch ``s > 1`` along it, none when shorter.

    Returns the energy and the gradients by ``x_j`` and ``x_k``, as `membrane`.
    """
    u = dm[0, 0] * sewn[0] + dm[0, 1] * sewn[1]
    v = dm[1, 0] * sewn[0] + dm[1, 1] * sewn[1]
    along = a * u + b * v
    longer = wp.max(wp.dot(along, along) - 1.0, 0.0)
    pull = (sewn[2] * longer) * along
    return 0.25 * sewn[2] * longer * longer, pull * u, pull * v


@wp.func
def membrane_energy64(a: wp.vec3, b: wp.vec3, dm: wp.mat22, area: float, mu: float, bulk: float, slope: float):
    """The energy of ``membrane``, evaluated in float64 from the same float32 inputs (for the diagnostics).

    In float32, ``|F|^2 - 2J`` (= (s1 - s2)^2 in singular values) cancels at small strain: the membrane term is
    then 30 % off at a strain of 1e-4 and 0.5 % off at 1e-3.
    """
    one = wp.float64(1.0)
    half = wp.float64(0.5)
    floor = wp.float64(1.0e-20)
    d = wp.mat22d(dm)
    a64 = wp.vec3d(a)
    b64 = wp.vec3d(b)
    f0 = a64 * d[0, 0] + b64 * d[1, 0]
    f1 = a64 * d[0, 1] + b64 * d[1, 1]
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    ratio = wp.sqrt(wp.max(determinant, floor))
    density = (half * wp.float64(mu) * (wp.dot(f0, f0) + wp.dot(f1, f1) - wp.float64(2.0) * ratio)
               + half * wp.float64(bulk) * (ratio - one) * (ratio - one))
    if determinant < floor:
        density += wp.float64(slope) * (determinant - floor)
    return wp.float64(area) * density


@wp.func
def _normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    """Gradient by an unnormalised vector of a function of its direction."""
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,
            compute_value: bool, compute_gradient: bool):
    """Hinge energy ``0.5 w theta^2`` with a flat rest angle; ``x0, x1`` opposite vertices, ``x2 x3`` the edge.

    ``theta = atan2(t . (n1 x n2), n1 . n2)``. Hinges with a normal or the edge shorter than 1e-6 are skipped.
    Returns the energy and the gradients by the four vertices.
    """
    a = x2 - x0
    b = x3 - x0
    c = x3 - x1
    d = x2 - x1
    first = wp.cross(a, b)
    second = wp.cross(c, d)
    edge = x3 - x2
    al = wp.length(first)
    bl = wp.length(second)
    el = wp.length(edge)
    value = float(0.0)
    gi = wp.vec3(0.0)
    gj = wp.vec3(0.0)
    gk = wp.vec3(0.0)
    gl = wp.vec3(0.0)
    if al >= 1.0e-6 and bl >= 1.0e-6 and el >= 1.0e-6:
        n1 = first / al
        n2 = second / bl
        tangent = edge / el
        cross = wp.cross(n1, n2)
        cosine = wp.dot(n1, n2)
        sine = wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        if compute_value:
            value = 0.5 * weight * angle * angle
        if compute_gradient:
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc = -sine * scale
            ds = cosine * scale
            g1 = _normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = _normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = _normal_derivative(tangent, el, ds * cross)
            ga = wp.cross(b, g1)
            gb = wp.cross(g1, a)
            gc = wp.cross(d, g2)
            gd = wp.cross(g2, c)
            gi = -ga - gb
            gj = -gc - gd
            gk = ga + gd - ge
            gl = gb + gc + ge
    return value, gi, gj, gk, gl


# ---------------------------------------------------------------------------------------------------------------------
# Cloth self-contact


@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    """Box and face-plane culls (conservative: never drop a pair closer than ``radius``), then closest point.

    Returns ``(kept, point - closest, barycentric coordinates of the closest point)``.
    """
    lower = wp.min(a, wp.min(b, c))
    upper = wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab = b - a
    ac = c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis = wp.dot(ab, axis)
    c_axis = wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if (axis_squared > 1.0e-6 * edge_squared * edge_squared
            and separation_axis * separation_axis > cutoff * cutoff * axis_squared):
        return False, wp.vec3(0.0), wp.vec3(0.0)
    separation, bary = triangle_offset(a, b, c, point)
    return True, separation, bary


@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    """Box and cross-axis culls (conservative), then the closest points of the segments ``ab`` and ``cd``.

    Returns ``(kept, separation (a + s ab) - (c + t cd), (s, t))``.
    """
    lower1 = wp.min(a, b)
    upper1 = wp.max(a, b)
    lower2 = wp.min(c, d)
    upper2 = wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab = b - a
    cd = d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis = wp.dot(c - a, axis)
    d_axis = wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                         wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if (axis_squared > 1.0e-8 * wp.length_sq(ab) * wp.length_sq(cd)
            and separation_axis * separation_axis > cutoff * cutoff * axis_squared):
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s = parameters[0]
    t = parameters[1]
    # ``(a + s ab) - (c + t cd)`` regrouped so that no absolute position is rounded (see _vt_cull_and_closest).
    separation = (a - c) + (s * ab - t * cd)
    return True, separation, wp.vec2(s, t)


@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
    radius: float, stiffness: float, friction: float, epsilon: float,
):
    """Contact energy, friction work, contact force and friction gradient of one pair, before the weights.

    Inactive when the distance is not below ``radius``. A zero distance has no direction: no load.
    A non-finite distance is inactive and returned as the energy, so that the diagnostics show it.
    """
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _vt_pair(pair: int, x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
             vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32), radius: float):
    """Vertex ids, closest-point weights ``(1, -bary)`` and separation of VT pair ``pair``."""
    face = vt_face[pair]
    ids = wp.vec4i(vt_vertex[pair], faces[face, 0], faces[face, 1], faces[face, 2])
    kept, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
    return kept, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])


@wp.func
def _ee_pair(pair: int, x: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32),
             ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32),
             radius: float, edge_epsilon: float):
    """Vertex ids, closest-point weights ``(1 - s, s, t - 1, -t)`` and separation of EE pair ``pair``."""
    first = ee_first[pair]
    second = ee_second[pair]
    ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
    kept, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return kept, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array(dtype=wp.vec3),
):
    active, _value, _work, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.func
def _pair_count(pair_counts: wp.array(dtype=wp.int32), slot: int, capacity: int):
    """Number of valid entries of a pair list: ``min(count, capacity)``."""
    return wp.min(pair_counts[slot], capacity)


# ---------------------------------------------------------------------------------------------------------------------
# Gradient kernels


@wp.kernel
def vertex_gradient(
    x: wp.array(dtype=wp.vec3), inertial: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float), dt: float, gravity: float,
    colliders: wp.array(dtype=Collider), collider_count: int, epsilon: float,
    attach_stiffness: wp.array(dtype=float), attach_target: wp.array(dtype=wp.vec3),
    gradient: wp.array(dtype=wp.vec3),
):
    """Writes the per-vertex terms: inertia, gravity, collider contact and friction, attachment spring.

    One thread per vertex. ``gravity`` is the magnitude g (gravity acts along -y). ``epsilon`` is the friction
    smoothing length ``friction_epsilon * dt`` [m]. Colliders past ``collider_count`` are ignored.
    ``attach_stiffness`` may be empty (no attachments); otherwise it has one value per vertex, 0 for none.
    """
    i = wp.tid()
    x_i = x[i]
    m = mass[i]
    total = m * (x_i - inertial[i]) / (dt * dt)
    total[1] += gravity * m
    if collider_count > 0:
        _energy, _work, contact_gradient, slip_gradient = body_contact_terms(
            x_i, current[i], colliders, collider_count, epsilon)
        total += contact_gradient + slip_gradient
    if i < attach_stiffness.shape[0]:
        k = attach_stiffness[i]
        if k != 0.0:
            total += k * (x_i - attach_target[i])
    gradient[i] = total


@wp.kernel
def elasticity_gradient(
    x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), dm_inverse: wp.array(dtype=wp.mat22),
    area: wp.array(dtype=float), sewn: wp.array(dtype=wp.vec3), hinges: wp.array2d(dtype=wp.int32),
    bending_weight: wp.array(dtype=float), mu: float, bulk: float, slope: float,
    gradient: wp.array(dtype=wp.vec3),
):
    """Adds the membrane and bending gradients. Launch over ``max(face count, hinge count)``."""
    index = wp.tid()
    if index < faces.shape[0]:
        i = faces[index, 0]
        j = faces[index, 1]
        k = faces[index, 2]
        x_i = x[i]
        _value, g1, g2 = membrane(x[j] - x_i, x[k] - x_i, dm_inverse[index], area[index], mu, bulk, slope,
                                  False, True)
        if index < sewn.shape[0] and sewn[index][2] > 0.0:
            _value, s1, s2 = strap(x[j] - x_i, x[k] - x_i, dm_inverse[index], sewn[index])
            g1 += s1
            g2 += s2
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
    if index < hinges.shape[0]:
        h0 = hinges[index, 0]
        h1 = hinges[index, 1]
        h2 = hinges[index, 2]
        h3 = hinges[index, 3]
        _value, gi, gj, gk, gl = bending(x[h0], x[h1], x[h2], x[h3], bending_weight[index], False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


@wp.kernel
def contact_vt_gradient(
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
    vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32),
    radius: float, stiffness: float, friction: float, epsilon: float, threads: int,
    gradient: wp.array(dtype=wp.vec3),
):
    """Adds the vertex-triangle contact and friction gradients. Thread ``t`` of ``threads`` takes the pairs ``t,
    t + threads, ...`` below the count (`pair_threads`)."""
    count = _pair_count(pair_counts, 0, vt_vertex.shape[0])
    pair = wp.tid()
    while pair < count:
        kept, separation, ids, weights = _vt_pair(pair, x, faces, vt_vertex, vt_face, radius)
        if kept:
            _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
                                      gradient)
        pair += threads


@wp.kernel
def contact_ee_gradient(
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32),
    ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32),
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float, threads: int,
    gradient: wp.array(dtype=wp.vec3),
):
    """Adds the edge-edge contact and friction gradients, as `contact_vt_gradient`."""
    count = _pair_count(pair_counts, 1, ee_first.shape[0])
    pair = wp.tid()
    while pair < count:
        kept, separation, ids, weights = _ee_pair(pair, x, edges, ee_first, ee_second, radius, edge_epsilon)
        if kept:
            _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
                                      gradient)
        pair += threads


# ---------------------------------------------------------------------------------------------------------------------
# Energy kernels (diagnostics). Each adds its terms into ``partials`` float64 [len(TERM_NAMES), bins], thread ``t``
# into column ``t % bins`` so that the atomics do not all hit one address; ``reduce_terms`` sums the columns.


@wp.func
def _add_term(partials: wp.array2d(dtype=wp.float64), term: int, thread: int, value: wp.float64):
    wp.atomic_add(partials, term, thread % partials.shape[1], value)


@wp.kernel
def vertex_energy(
    x: wp.array(dtype=wp.vec3), inertial: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float), dt: float, gravity: float,
    colliders: wp.array(dtype=Collider), collider_count: int, epsilon: float,
    attach_stiffness: wp.array(dtype=float), attach_target: wp.array(dtype=wp.vec3),
    partials: wp.array2d(dtype=wp.float64),
):
    """Adds inertia, gravity, body contact, body friction and attachment energies. One thread per vertex."""
    i = wp.tid()
    x_i = x[i]
    m = wp.float64(mass[i])
    # Differences of float32 positions are exact in float64.
    dx = wp.float64(x_i[0]) - wp.float64(inertial[i][0])
    dy = wp.float64(x_i[1]) - wp.float64(inertial[i][1])
    dz = wp.float64(x_i[2]) - wp.float64(inertial[i][2])
    step = wp.float64(dt)
    _add_term(partials, _INERTIA, i, m * (dx * dx + dy * dy + dz * dz) / (wp.float64(2.0) * step * step))
    _add_term(partials, _GRAVITY, i, wp.float64(gravity) * m * wp.float64(x_i[1]))
    if collider_count > 0:
        energy, work, _contact_gradient, _slip_gradient = body_contact_terms(
            x_i, current[i], colliders, collider_count, epsilon)
        _add_term(partials, _BODY_CONTACT, i, wp.float64(energy))
        _add_term(partials, _BODY_FRICTION, i, wp.float64(work))
    if i < attach_stiffness.shape[0]:
        k = attach_stiffness[i]
        if k != 0.0:
            ax = wp.float64(x_i[0]) - wp.float64(attach_target[i][0])
            ay = wp.float64(x_i[1]) - wp.float64(attach_target[i][1])
            az = wp.float64(x_i[2]) - wp.float64(attach_target[i][2])
            _add_term(partials, _ATTACHMENT, i, wp.float64(0.5) * wp.float64(k) * (ax * ax + ay * ay + az * az))


@wp.kernel
def elasticity_energy(
    x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), dm_inverse: wp.array(dtype=wp.mat22),
    area: wp.array(dtype=float), sewn: wp.array(dtype=wp.vec3), hinges: wp.array2d(dtype=wp.int32),
    bending_weight: wp.array(dtype=float), mu: float, bulk: float, slope: float,
    partials: wp.array2d(dtype=wp.float64),
):
    """Adds membrane and bending energies. Launch over ``max(face count, hinge count)``."""
    index = wp.tid()
    if index < faces.shape[0]:
        x_i = x[faces[index, 0]]
        _add_term(partials, _MEMBRANE, index,
                  membrane_energy64(x[faces[index, 1]] - x_i, x[faces[index, 2]] - x_i, dm_inverse[index],
                                    area[index], mu, bulk, slope))
        if index < sewn.shape[0] and sewn[index][2] > 0.0:
            value, _g1, _g2 = strap(x[faces[index, 1]] - x_i, x[faces[index, 2]] - x_i, dm_inverse[index], sewn[index])
            _add_term(partials, _MEMBRANE, index, wp.float64(value))
    if index < hinges.shape[0]:
        value, _gi, _gj, _gk, _gl = bending(x[hinges[index, 0]], x[hinges[index, 1]], x[hinges[index, 2]],
                                            x[hinges[index, 3]], bending_weight[index], True, False)
        _add_term(partials, _BENDING, index, wp.float64(value))


@wp.func
def _add_contact_energy(
    pair: int, kept: bool, separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
    radius: float, stiffness: float, friction: float, epsilon: float,
    partials: wp.array2d(dtype=wp.float64),
):
    if kept:
        active, value, work, _force, _slip = _cloth_contact_terms(
            separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
        if active or not wp.isfinite(value):
            _add_term(partials, _CLOTH_CONTACT, pair, wp.float64(value))
        if active:
            _add_term(partials, _CLOTH_FRICTION, pair, wp.float64(work))


@wp.kernel
def contact_vt_energy(
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
    vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32),
    radius: float, stiffness: float, friction: float, epsilon: float, threads: int,
    partials: wp.array2d(dtype=wp.float64),
):
    """Adds the VT contact and friction energies (threads as `contact_vt_gradient`)."""
    count = _pair_count(pair_counts, 0, vt_vertex.shape[0])
    pair = wp.tid()
    while pair < count:
        kept, separation, ids, weights = _vt_pair(pair, x, faces, vt_vertex, vt_face, radius)
        _add_contact_energy(pair, kept, separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
                            partials)
        pair += threads


@wp.kernel
def contact_ee_energy(
    x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=wp.int32),
    ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32), pair_counts: wp.array(dtype=wp.int32),
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float, threads: int,
    partials: wp.array2d(dtype=wp.float64),
):
    """Adds the EE contact and friction energies (threads as `contact_vt_gradient`)."""
    count = _pair_count(pair_counts, 1, ee_first.shape[0])
    pair = wp.tid()
    while pair < count:
        kept, separation, ids, weights = _ee_pair(pair, x, edges, ee_first, ee_second, radius, edge_epsilon)
        _add_contact_energy(pair, kept, separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
                            partials)
        pair += threads


@wp.kernel
def reduce_terms(partials: wp.array2d(dtype=wp.float64), terms: wp.array(dtype=wp.float64)):
    """``terms[t] = sum of partials[t, :]``. One thread per term."""
    term = wp.tid()
    total = wp.float64(0.0)
    for column in range(partials.shape[1]):
        total += partials[term, column]
    terms[term] = total


# ---------------------------------------------------------------------------------------------------------------------
# Host helpers


def half_space(point, normal, *, contact_radius=0.002, stiffness=1000.0, friction=0.6,
               linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0)) -> Collider:
    """A half-space collider. ``normal`` is normalised here and points out of the solid."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    collider = Collider()
    collider.kind = 1
    collider.point = wp.vec3(*map(float, point))
    collider.normal = wp.vec3(*map(float, n))
    collider.radius = 0.0
    collider.linear = wp.vec3(*map(float, linear))
    collider.angular = wp.vec3(*map(float, angular))
    collider.growth = 0.0
    collider.contact_radius = float(contact_radius)
    collider.stiffness = float(stiffness)
    collider.friction = float(friction)
    return collider


def sphere(centre, radius, *, contact_radius=0.002, stiffness=1000.0, friction=0.6,
           linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0), growth=0.0) -> Collider:
    """A sphere collider: ``centre`` and ``radius`` at the end of the step, motion over the step."""
    collider = Collider()
    collider.kind = 2
    collider.point = wp.vec3(*map(float, centre))
    collider.normal = wp.vec3(0.0, 1.0, 0.0)
    collider.radius = float(radius)
    collider.linear = wp.vec3(*map(float, linear))
    collider.angular = wp.vec3(*map(float, angular))
    collider.growth = float(growth)
    collider.contact_radius = float(contact_radius)
    collider.stiffness = float(stiffness)
    collider.friction = float(friction)
    return collider


def cut_sphere(centre, radius, face_normal, cut, *, contact_radius=0.002, stiffness=1000.0, friction=0.6,
               face_friction=None, linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0), growth=0.0) -> Collider:
    """A sphere cut flat by a plane: the part of the ball ``|x - centre| <= radius`` with
    ``(x - centre) . face_normal <= cut``. ``face_normal`` (normalised here) points out of the solid through the
    flat face; ``face_friction`` (default: ``friction``) is the friction of the face and its rim."""
    n = np.asarray(face_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    collider = sphere(centre, radius, contact_radius=contact_radius, stiffness=stiffness, friction=friction,
                      linear=linear, angular=angular, growth=growth)
    collider.kind = 4
    collider.normal = wp.vec3(*map(float, n))
    collider.cut = float(cut)
    collider.face_friction = float(friction if face_friction is None else face_friction)
    return collider


def cylinder(point, axis, radius, *, contact_radius=0.002, stiffness=1000.0, friction=0.6,
             linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0), growth=0.0) -> Collider:
    """An infinite cylinder: a ``point`` of its axis, the direction ``axis`` and the ``radius`` at the end of the
    step, motion over the step."""
    direction = np.asarray(axis, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if not length > 0.0:
        raise ValueError("the axis of a cylinder cannot be zero")
    collider = Collider()
    collider.kind = 3
    collider.point = wp.vec3(*map(float, point))
    collider.normal = wp.vec3(*map(float, direction / length))
    collider.radius = float(radius)
    collider.linear = wp.vec3(*map(float, linear))
    collider.angular = wp.vec3(*map(float, angular))
    collider.growth = float(growth)
    collider.contact_radius = float(contact_radius)
    collider.stiffness = float(stiffness)
    collider.friction = float(friction)
    return collider


def collider_array(colliders, capacity=None, device=None):
    """A device array of colliders padded with ``kind = 0`` up to ``capacity``.

    To change colliders between CUDA graph replays, keep one array and ``wp.copy`` a new one into it.
    """
    colliders = list(colliders)
    capacity = len(colliders) if capacity is None else capacity
    if len(colliders) > capacity:
        raise ValueError("more colliders than the capacity")
    while len(colliders) < capacity:
        empty = Collider()
        empty.kind = 0
        colliders.append(empty)
    return wp.array(colliders, dtype=Collider, device=device)


class Energy:
    """Launches the gradient and energy kernels for one cloth model.

    It owns the material coefficients, the contact parameters, empty placeholder arrays and the float64 term
    buffers (``term_values`` [9], ``term_partials`` [9, TERM_BINS]), all set up at construction; the launch methods
    allocate nothing and can be captured in a CUDA graph. Scalars (dt, the contact law) are baked into a captured
    graph: capture again after changing them.

    Args:
        model: a ``ClothModel``.
        gravity: magnitude g [m/s^2]; gravity acts along -y.
        friction_epsilon: friction smoothing speed [m/s]; the smoothing length is ``friction_epsilon * dt``.
        cloth_radius, cloth_stiffness, cloth_friction: self-contact law (r_c [m], k_c [N/m], mu_c).
        edge_epsilon: squared edge length [m^2] below which an edge is treated as a point (edge-edge closest points).
    """

    def __init__(self, model, *, gravity=9.81, friction_epsilon=0.01, cloth_radius=0.002, cloth_stiffness=1000.0,
                 cloth_friction=0.6, edge_epsilon=1.0e-5):
        self.model = model
        self.device = model.device
        material = model.material
        self.mu = float(material.tri_ke)
        self.bulk = float(material.bulk)
        self.slope = float(material.slope)
        self.gravity = float(gravity)
        self.friction_epsilon = float(friction_epsilon)
        self.cloth_radius = float(cloth_radius)
        self.cloth_stiffness = float(cloth_stiffness)
        self.cloth_friction = float(cloth_friction)
        self.edge_epsilon = float(edge_epsilon)
        self.elastic_dim = max(model.face_count, model.hinge_count)
        d = self.device
        self._no_colliders = wp.empty(0, dtype=Collider, device=d)
        self._no_floats = wp.empty(0, dtype=float, device=d)
        self._no_vectors = wp.empty(0, dtype=wp.vec3, device=d)
        self.term_values = wp.zeros(len(TERM_NAMES), dtype=wp.float64, device=d)
        self.term_partials = wp.zeros((len(TERM_NAMES), TERM_BINS), dtype=wp.float64, device=d)

    def _vertex_inputs(self, x, inertial, current, dt, colliders, collider_count, attach_stiffness, attach_target):
        if colliders is None:
            colliders, collider_count = self._no_colliders, 0
        elif collider_count is None:
            collider_count = colliders.shape[0]
        if attach_stiffness is None:
            attach_stiffness, attach_target = self._no_floats, self._no_vectors
        elif attach_target is None:
            raise ValueError("attach_stiffness needs attach_target")
        return [x, inertial, current, self.model.mass_wp, float(dt), self.gravity, colliders, int(collider_count),
                self.friction_epsilon * float(dt), attach_stiffness, attach_target]

    def _elastic_inputs(self, x):
        m = self.model
        return [x, m.faces_wp, m.dm_inverse_wp, m.area_wp, m.strap_wp, m.hinges_wp, m.bending_weight_wp,
                self.mu, self.bulk, self.slope]

    def _contact_launches(self, x, current, dt, pairs, vt_kernel, ee_kernel, out):
        if pairs is None or self.cloth_stiffness == 0.0:
            return
        m = self.model
        epsilon = self.friction_epsilon * float(dt)
        law = [self.cloth_radius, self.cloth_stiffness, self.cloth_friction, epsilon]
        if pairs.vt_vertex.shape[0] > 0:
            threads = pair_threads(pairs.vt_vertex.shape[0], self.device)
            wp.launch(vt_kernel, dim=threads, device=self.device,
                      inputs=[x, current, m.faces_wp, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts, *law, threads,
                              out])
        if pairs.ee_first.shape[0] > 0:
            threads = pair_threads(pairs.ee_first.shape[0], self.device)
            wp.launch(ee_kernel, dim=threads, device=self.device,
                      inputs=[x, current, m.edges_wp, pairs.ee_first, pairs.ee_second, pairs.pair_counts, *law,
                              self.edge_epsilon, threads, out])

    def gradient(self, x, inertial, current, dt, out, *, pairs=None, colliders=None, collider_count=None,
                 attach_stiffness=None, attach_target=None):
        """Writes the gradient of the incremental potential at ``x`` into ``out`` (vec3 [N]).

        Args:
            x, inertial, current: vec3 [N] iterate, ``x^t + dt v^t``, and ``x^t``.
            dt: time step [s].
            out: vec3 [N], overwritten (may not alias the inputs).
            pairs: an object with ``vt_vertex, vt_face, ee_first, ee_second, pair_counts`` (a ``Broadphase``),
                or None for no cloth contact.
            colliders: ``wp.array(dtype=Collider)`` or None; ``collider_count`` defaults to its length.
            attach_stiffness: float [N] (0 = no spring) and ``attach_target`` vec3 [N], or None.
        """
        wp.launch(vertex_gradient, dim=self.model.vertex_count, device=self.device,
                  inputs=[*self._vertex_inputs(x, inertial, current, dt, colliders, collider_count,
                                               attach_stiffness, attach_target), out])
        if self.elastic_dim > 0:
            wp.launch(elasticity_gradient, dim=self.elastic_dim, device=self.device,
                      inputs=[*self._elastic_inputs(x), out])
        self._contact_launches(x, current, dt, pairs, contact_vt_gradient, contact_ee_gradient, out)
        return out

    def terms(self, x, inertial, current, dt, *, pairs=None, colliders=None, collider_count=None,
              attach_stiffness=None, attach_target=None, out=None):
        """Sums each term of the potential at ``x`` into ``out`` (float64 [9], order ``TERM_NAMES``).

        ``out`` defaults to ``self.term_values`` and is overwritten. Same arguments as ``gradient``. Capturable.
        """
        out = self.term_values if out is None else out
        partials = self.term_partials
        partials.zero_()
        wp.launch(vertex_energy, dim=self.model.vertex_count, device=self.device,
                  inputs=[*self._vertex_inputs(x, inertial, current, dt, colliders, collider_count,
                                               attach_stiffness, attach_target), partials])
        if self.elastic_dim > 0:
            wp.launch(elasticity_energy, dim=self.elastic_dim, device=self.device,
                      inputs=[*self._elastic_inputs(x), partials])
        self._contact_launches(x, current, dt, pairs, contact_vt_energy, contact_ee_energy, partials)
        wp.launch(reduce_terms, dim=len(TERM_NAMES), device=self.device, inputs=[partials, out])
        return out

    def terms_dict(self, *args, **kwargs):
        """``terms`` read back to the host as ``{name: float}`` plus ``"total"`` (synchronises the device)."""
        values = self.terms(*args, **kwargs).numpy()
        result = {name: float(v) for name, v in zip(TERM_NAMES, values)}
        result["total"] = float(values.sum())
        return result
