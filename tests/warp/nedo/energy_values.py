# SPDX-License-Identifier: Apache-2.0
#
# The energy terms are adapted from NeDO (https://github.com/zhojyu/nedo, Apache-2.0): see
# shaderbang/warp/nedo/energy.py.

"""The values of the potential whose gradient `energy.Energy` launches, term by term, summed in float64."""

import warp as wp

from shaderbang.warp.nedo.energy import (Collider, Energy, _cloth_contact_terms, _ee_pair, _pair_count, _vt_pair,
                                         bending, body_contact_terms, strap)

wp.set_module_options({"enable_backward": False})

TERM_BINS = 1024
"""Columns of the partial sums (they spread the float64 atomics)."""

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
"""Order of the terms in the float64 array written by the kernels."""

_INERTIA = wp.constant(0)
_GRAVITY = wp.constant(1)
_MEMBRANE = wp.constant(2)
_BENDING = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)
_ATTACHMENT = wp.constant(8)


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


class EnergyValues(Energy):
    """`Energy`, with the values of its terms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.term_values = wp.zeros(len(TERM_NAMES), dtype=wp.float64, device=self.device)
        self.term_partials = wp.zeros((len(TERM_NAMES), TERM_BINS), dtype=wp.float64, device=self.device)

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
