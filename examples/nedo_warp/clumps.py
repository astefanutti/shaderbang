# SPDX-License-Identifier: Apache-2.0
"""The motion of a clump of cloth as a whole.

The truncation (dat.py) keeps each vertex on its side of a plane between it and the cloth that it could meet, and lets
it go only a share of its way to that plane. The planes stand still. In a knot, where a vertex has cloth within a
fraction of a millimetre on both sides, it goes no farther than that in a projection, even when all of the knot goes
the same way and nothing in it would meet: the knot stays where it is, whatever pulls it and however fast it was,
and a sphere that is sent into it goes into the cloth.

Vertices that make the same step cannot cross each other, however long it is. So the vertices closer to each other than
the contact radius are grouped into clumps at the start of a time step (`Clumps.find`), and each projection then begins
with a step of every clump as a whole (`Clumps.move`); its vertices have the rest of their own steps to go. On the way
to the start of the iterations it is the mean of their ways. In an iteration it is Newton's step over the clump's
translation: the sum of the gradients of its vertices, over the sum of what resists: their inertia, the bodies that
they press on (`_resist`) and the triangles that join the clump to the cloth around it (`_stretch`). What the vertices
of a clump do to each other sums to zero. A clump goes at most the share of its step that the cloth outside of it, the
bodies and the room of the pair search leave to every one of its vertices.

While no clump would go farther in a step than cloth at the solver's ``sleep_speed`` does, none is moved.
"""

import numpy as np
import warp as wp

from . import energy as _energy
from .broadphase import pair_threads
from .dat import way_offset, _leaves_way, separation_eps
from .pieces import _root

wp.set_module_options({"enable_backward": False})


LEAST = wp.constant(100)
"""The fewest vertices of a clump that is moved as a whole. This is a choice: a smaller one is a crease, or a scrap on
cloth, and most of its vertices are on its outside, where their own steps serve."""


@wp.func
def _unite(under: wp.array[wp.int32], i: int, j: int):
    if under[i] == under[j]:
        return
    a = _root(under, i)
    b = _root(under, j)
    while a != b:
        high = wp.max(a, b)
        low = wp.min(a, b)
        was = wp.atomic_cas(under, high, high, low)
        if was == high:
            return
        a = _root(under, was)
        b = _root(under, low)


@wp.kernel
def _gather(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
            vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
            ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32], radius: float, edge_epsilon: float,
            threads: int, under: wp.array[wp.int32], packed: wp.array[wp.int32]):
    """Joins the vertices of every pair closer than ``radius``. ``packed``: there is such a pair."""
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 0, vt_vertex.shape[0]):
        kept, separation, ids, weights = _energy._vt_pair(pair, x, faces, vt_vertex, vt_face, radius)
        if kept and wp.length_sq(separation) < radius * radius:
            for k in range(1, 4):
                _unite(under, ids[0], ids[k])
            packed[0] = 1
        pair += threads
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 1, ee_first.shape[0]):
        kept, separation, ids, weights = _energy._ee_pair(pair, x, edges, ee_first, ee_second, radius, edge_epsilon)
        if kept and wp.length_sq(separation) < radius * radius:
            for k in range(1, 4):
                _unite(under, ids[0], ids[k])
            packed[0] = 1
        pair += threads


@wp.kernel
def _label(under: wp.array[wp.int32], free: wp.array[wp.int32], clump: wp.array[wp.int32], size: wp.array[wp.int32]):
    i = wp.tid()
    clump[i] = -1
    if free[i] != 0:
        clump[i] = _root(under, i)
        wp.atomic_add(size, clump[i], 1)


@wp.kernel
def _keep(size: wp.array[wp.int32], clump: wp.array[wp.int32], under: wp.array[wp.int32],
          any_clump: wp.array[wp.int32]):
    """Drop the clumps of less than `LEAST` vertices, and part the vertices again for the next search of clumps."""
    i = wp.tid()
    under[i] = i
    c = clump[i]
    if c >= 0:
        if size[c] < LEAST:
            clump[i] = -1
        else:
            any_clump[0] = 1


BLOCK = 256
"""Threads of a block, Warp's own number: the sums over the clumps are launched over whole blocks (`_book`)."""

GRAIN = wp.constant(2.0 ** -20)
"""The steps of a clump are whole numbers of this [m], what float32 resolves 8 to 16 m from the origin: nearer than
that, adding one to a position rounds nothing, and every gap in the clump stays what it is to the last bit."""

APART = wp.constant(-2)
"""In place of the clump of a face or an edge whose corners are not all in one, or all in none."""


@wp.kernel
def _common(corners: wp.array2d[wp.int32], clump: wp.array[wp.int32], common: wp.array[wp.int32]):
    """The clump of a face or an edge."""
    f = wp.tid()
    c = clump[corners[f, 0]]
    for k in range(1, corners.shape[1]):
        if clump[corners[f, k]] != c:
            c = APART
    common[f] = c


@wp.func
def _book(i: int, c: int, g: wp.vec3, h: wp.mat33, pull: wp.array[wp.vec3d], stiffness: wp.array[wp.mat33d]):
    """Adds ``g`` and the symmetric ``h`` of thread ``i`` to the sums of clump ``c`` (-1: none). A clump can have a
    third of the cloth, and that many threads at one address wait for each other: a block of threads adds up what it
    has for the highest of its clumps first. Every thread of the block has to come here."""
    most = wp.tile_max(wp.tile(c))[0]
    if most < 0:
        return
    if c >= 0 and c != most:
        wp.atomic_add(pull, c, wp.vec3d(g))
        wp.atomic_add(stiffness, c, wp.mat33d(h))
    if c != most:
        g = wp.vec3(0.0)
        h = wp.mat33(0.0)
    gx = wp.tile_sum(wp.tile(wp.float64(g[0])))[0]
    gy = wp.tile_sum(wp.tile(wp.float64(g[1])))[0]
    gz = wp.tile_sum(wp.tile(wp.float64(g[2])))[0]
    xx = wp.float64(wp.tile_sum(wp.tile(h[0, 0]))[0])
    yy = wp.float64(wp.tile_sum(wp.tile(h[1, 1]))[0])
    zz = wp.float64(wp.tile_sum(wp.tile(h[2, 2]))[0])
    xy = wp.float64(wp.tile_sum(wp.tile(h[0, 1]))[0])
    xz = wp.float64(wp.tile_sum(wp.tile(h[0, 2]))[0])
    yz = wp.float64(wp.tile_sum(wp.tile(h[1, 2]))[0])
    if i % wp.block_dim() == 0:
        wp.atomic_add(pull, most, wp.vec3d(gx, gy, gz))
        wp.atomic_add(stiffness, most, wp.mat33d(xx, xy, xz, xy, yy, yz, xz, yz, zz))


def _blocks(count: int) -> int:
    """The threads of the blocks that hold ``count`` of them."""
    return -(-count // BLOCK) * BLOCK


@wp.kernel
def _drift(displacement: wp.array[wp.vec3], mass: wp.array[float], clump: wp.array[wp.int32],
           pull: wp.array[wp.vec3d], stiffness: wp.array[wp.mat33d]):
    """The sums that make `_solve` the mean of the steps asked of each clump's vertices, by mass."""
    i = wp.tid()
    c = int(-1)
    g = wp.vec3(0.0)
    m = float(0.0)
    if i < clump.shape[0]:
        c = clump[i]
        m = mass[i]
        g = -m * displacement[i]
    _book(i, c, g, wp.diag(wp.vec3(m, m, m)), pull, stiffness)


@wp.func
def _held_back(x: wp.vec3, current: wp.vec3, k: float, colliders: wp.array[_energy.Collider], epsilon: float):
    """The stiffness of a vertex: ``k`` of its inertia and spring, and that of the contact and friction of bodies: the
    steepest slope of `energy.body_potential`, and the friction of `energy.friction_work` over the way slid, so that a
    step does not overshoot."""
    h = wp.diag(wp.vec3(k, k, k))
    for b in range(colliders.shape[0]):
        body = colliders[b]
        if body.kind != _energy.COLLIDER_NONE and body.contact_radius > 0.0:
            distance, normal, motion = _energy.collider_surface(body, x)
            if distance < body.contact_radius:
                h += 2.0 * body.stiffness * wp.outer(normal, normal)
                value, load = _energy.body_potential(distance, body.contact_radius, body.stiffness)
                slid = x - current - motion
                way = wp.length(slid - wp.dot(slid, normal) * normal)
                grip = wp.max(body.friction, body.face_friction) * load
                if way < epsilon:
                    grip *= (2.0 - way / epsilon) / epsilon
                else:
                    grip /= way
                h += grip * (wp.diag(wp.vec3(1.0, 1.0, 1.0)) - wp.outer(normal, normal))
    return h


@wp.kernel
def _resist(x: wp.array[wp.vec3], current: wp.array[wp.vec3], gradient: wp.array[wp.vec3], mass: wp.array[float],
            dt: float, colliders: wp.array[_energy.Collider], epsilon: float, attach_stiffness: wp.array[float],
            clump: wp.array[wp.int32], pull: wp.array[wp.vec3d], stiffness: wp.array[wp.mat33d]):
    """The sums over the vertices of each clump: the gradient, and what resists (`_held_back`)."""
    i = wp.tid()
    c = int(-1)
    g = wp.vec3(0.0)
    h = wp.mat33(0.0)
    if i < clump.shape[0]:
        c = clump[i]
        if c >= 0:
            g = gradient[i]
            h = _held_back(x[i], current[i], mass[i] / (dt * dt) + attach_stiffness[i], colliders, epsilon)
    _book(i, c, g, h, pull, stiffness)


@wp.func
def _stretched(f: int, x: wp.array[wp.vec3], ids: wp.vec3i, cs: wp.vec3i, c: int, dm_inverse: wp.array[wp.mat22],
               area: wp.array[float], sewn: wp.array[wp.vec3], mu: float, bulk: float):
    """The second derivative of `energy.membrane` and `energy.strap` of triangle ``f`` by the translation of clump
    ``c``, without its negative parts."""
    d = dm_inverse[f]
    a = x[ids[1]] - x[ids[0]]
    b = x[ids[2]] - x[ids[0]]
    f0 = a * d[0, 0] + b * d[1, 0]
    f1 = a * d[0, 1] + b * d[1, 1]
    normal = wp.cross(f0, f1)
    ratio = wp.max(wp.length(normal), 1.0e-10)
    normal = normal / ratio
    slopes = wp.matrix_from_rows(wp.vec2(-d[0, 0] - d[1, 0], -d[0, 1] - d[1, 1]), wp.vec2(d[0, 0], d[0, 1]),
                                 wp.vec2(d[1, 0], d[1, 1]))
    q = wp.vec2(0.0)
    for j in range(3):
        if cs[j] == c:
            q += slopes[j]
    # a translation w adds w x across to f0 x f1
    across = q[0] * f1 - q[1] * f0
    inplane = wp.cross(across, normal)
    turn = wp.max(bulk * (ratio - 1.0) - mu, 0.0) / ratio
    even = mu * wp.length_sq(q) + turn * wp.length_sq(across)
    h = (bulk - turn) * wp.outer(inplane, inplane) - turn * wp.outer(across, across) + wp.diag(wp.vec3(even, even, even))
    h = area[f] * h
    if f < sewn.shape[0]:
        s = sewn[f]
        along = f0 * s[0] + f1 * s[1]
        longer = wp.length_sq(along) - 1.0
        if longer > 0.0:
            part = q[0] * s[0] + q[1] * s[1]
            h += s[2] * part * part * (2.0 * wp.outer(along, along) + wp.diag(wp.vec3(longer, longer, longer)))
    return h


@wp.kernel
def _stretch(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm_inverse: wp.array[wp.mat22],
             area: wp.array[float], sewn: wp.array[wp.vec3], mu: float, bulk: float, clump: wp.array[wp.int32],
             of_face: wp.array[wp.int32], pull: wp.array[wp.vec3d], stiffness: wp.array[wp.mat33d]):
    """What the triangles with corners in and out of a clump add to that (`_stretched`)."""
    f = wp.tid()
    most = int(-1)
    h = wp.mat33(0.0)
    if f < faces.shape[0] and of_face[f] == APART:
        ids = wp.vec3i(faces[f, 0], faces[f, 1], faces[f, 2])
        cs = wp.vec3i(clump[ids[0]], clump[ids[1]], clump[ids[2]])
        most = wp.max(cs)
        h = _stretched(f, x, ids, cs, most, dm_inverse, area, sewn, mu, bulk)
        for k in range(3):  # one that joins two clumps or three
            c = cs[k]
            if c >= 0 and c != most and not (k > 0 and cs[0] == c) and not (k > 1 and cs[1] == c):
                wp.atomic_add(stiffness, c,
                              wp.mat33d(_stretched(f, x, ids, cs, c, dm_inverse, area, sewn, mu, bulk)))
    _book(f, most, wp.vec3(0.0), h, pull, stiffness)


@wp.kernel
def _solve(size: wp.array[wp.int32], pull: wp.array[wp.vec3d], stiffness: wp.array[wp.mat33d], longest: float,
           least: float, step: wp.array[wp.vec3], share: wp.array[float], going: wp.array[wp.int32]):
    c = wp.tid()
    step[c] = wp.vec3(0.0)
    share[c] = 1.0
    if size[c] < LEAST:
        return
    s = -wp.vec3(wp.inverse(stiffness[c]) * pull[c])
    pull[c] = wp.vec3d()  # for the next sums
    stiffness[c] = wp.mat33d()
    if wp.isfinite(s):
        step[c] = s * wp.min(1.0, longest / wp.max(wp.length(s), 1.0e-30))
        if wp.length(s) > least:
            wp.atomic_max(going, 0, 1)


@wp.func
def _cut_pair(separation: wp.vec3, ids: wp.vec4i, first: int, gamma: float, x: wp.array[wp.vec3],
              clump: wp.array[wp.int32], step: wp.array[wp.vec3], share: wp.array[float]):
    """Each side of a pair goes at most ``gamma`` of the half of the gap toward the other one."""
    distance = wp.length(separation)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    room = 0.5 * gamma * wp.max(distance - 4.0 * separation_eps(wp.max(1.0, wp.max(wp.abs(x[ids[0]])))), 0.0)
    for k in range(4):
        c = clump[ids[k]]
        if c >= 0:
            toward = -wp.dot(wp.where(k < first, normal, -normal), step[c])
            if distance == 0.0:
                toward = wp.length(step[c])
            if toward > room:
                wp.atomic_min(share, c, room / toward)


@wp.kernel
def _pass(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
          vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
          ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32], reach: float, gamma: float,
          edge_epsilon: float, threads: int, of_face: wp.array[wp.int32], of_edge: wp.array[wp.int32],
          clump: wp.array[wp.int32], step: wp.array[wp.vec3], share: wp.array[float]):
    """The share of its motion that the cloth outside leaves each clump, over the pairs that are not of one clump."""
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 0, vt_vertex.shape[0]):
        if clump[vt_vertex[pair]] != of_face[vt_face[pair]]:
            kept, separation, ids, weights = _energy._vt_pair(pair, x, faces, vt_vertex, vt_face, reach)
            if kept:
                _cut_pair(separation, ids, 1, gamma, x, clump, step, share)
        pair += threads
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 1, ee_first.shape[0]):
        c = of_edge[ee_first[pair]]
        if c == APART or c != of_edge[ee_second[pair]]:
            kept, separation, ids, weights = _energy._ee_pair(pair, x, edges, ee_first, ee_second, reach, edge_epsilon)
            if kept:
                _cut_pair(separation, ids, 2, gamma, x, clump, step, share)
        pair += threads


@wp.kernel
def _room(x: wp.array[wp.vec3], anchor: wp.array[wp.vec3], way: wp.array[wp.vec3], ball: float, gamma: float,
          colliders: wp.array[_energy.Collider], clump: wp.array[wp.int32], step: wp.array[wp.vec3],
          share: wp.array[float], refresh: wp.array[wp.int32]):
    """The share that the bodies leave, and the room of the last search of pairs around each vertex."""
    i = wp.tid()
    c = clump[i]
    if c < 0:
        return
    s = step[c]
    eps = separation_eps(wp.max(1.0, wp.max(wp.abs(x[i]))))
    for b in range(colliders.shape[0]):
        body = colliders[b]
        if body.kind != _energy.COLLIDER_NONE:
            distance, normal, motion = _energy.collider_surface(body, x[i])
            room = gamma * wp.max(distance - 4.0 * eps, 0.0)
            toward = -wp.dot(normal, s)
            if toward > room:
                wp.atomic_min(share, c, room / toward)
    o = x[i] - anchor[i]
    inside = ball - eps
    if wp.length(way_offset(o + s, way[i])) > inside:
        part = float(0.0)
        if wp.length(way_offset(o, way[i])) < inside:
            part = _leaves_way(o, s, way[i], inside)
        wp.atomic_min(share, c, part)
        wp.atomic_max(refresh, 0, 1)


@wp.kernel
def _go(incomplete: wp.array[wp.int32], clump: wp.array[wp.int32], step: wp.array[wp.vec3], share: wp.array[float],
        going: wp.array[wp.int32], x: wp.array[wp.vec3], displacement: wp.array[wp.vec3], made: wp.array[wp.vec3]):
    """Move the clumps, and leave their vertices the rest of their own steps."""
    i = wp.tid()
    made[i] = wp.vec3(0.0)
    c = clump[i]
    if c < 0 or incomplete[0] != 0 or going[0] == 0:
        return
    s = share[c] * step[c]
    s = GRAIN * wp.vec3(wp.trunc(s[0] / GRAIN), wp.trunc(s[1] / GRAIN), wp.trunc(s[2] / GRAIN))
    x[i] += s
    made[i] = s
    displacement[i] -= s


@wp.kernel
def _whole(going: wp.array[wp.int32], made: wp.array[wp.vec3], longest: float, applied: wp.array[wp.vec3],
           displacement: wp.array[wp.vec3], fractions: wp.array[float], held: wp.array[wp.int32]):
    if going[0] == 0:
        return
    i = wp.tid()
    applied[i] += made[i]
    displacement[i] = displacement[i] * fractions[i] + made[i]
    fractions[i] = 1.0
    if longest > 0.0 and wp.length(applied[i]) >= 0.999 * longest:
        wp.atomic_max(held, 0, 1)


class Clumps:
    """The clumps of a solver's cloth."""

    module = _solve.module

    def __init__(self, model):
        self.model, self.device = model, model.device
        n, d = model.vertex_count, self.device
        self.clump = wp.full(n, -1, dtype=wp.int32, device=d)
        """The clump of each vertex, by its lowest vertex; -1 for none. Out of date while `any` is 0."""
        self.of_face = wp.zeros(model.face_count, dtype=wp.int32, device=d)
        self.of_edge = wp.zeros(model.edge_count, dtype=wp.int32, device=d)
        """The clump that all corners of a face or an edge are in, or `APART`."""
        self.any, self._packed = (wp.zeros(1, dtype=wp.int32, device=d) for _ in range(2))
        """1 when there is a clump, and when two vertices are close enough to be in one."""
        self.going = wp.zeros(1, dtype=wp.int32, device=d)
        """1 when one has farther to go than cloth that is put to rest does."""
        self._under = wp.array(np.arange(n), dtype=wp.int32, device=d)
        self._size = wp.zeros(n, dtype=wp.int32, device=d)
        self._pull = wp.zeros(n, dtype=wp.vec3d, device=d)
        self._stiffness = wp.zeros(n, dtype=wp.mat33d, device=d)
        self.step, self._made = wp.zeros(n, dtype=wp.vec3, device=d), wp.zeros(n, dtype=wp.vec3, device=d)
        self.share = wp.zeros(n, dtype=float, device=d)

    def find(self, solver):
        """Group the vertices of ``solver.candidate`` by the pairs of the last search. A held one is in no clump."""
        s, e, m, d, p = solver, solver.energy, self.model, self.device, solver.broadphase
        self.any.zero_()
        self._packed.zero_()
        threads = pair_threads(max(p.vt_vertex.shape[0], p.ee_first.shape[0]), d)
        wp.launch(_gather, dim=threads, device=d,
                  inputs=[s.candidate, m.faces_wp, m.edges_wp, p.vt_vertex, p.vt_face, p.ee_first, p.ee_second,
                          p.pair_counts, e.cloth_radius, e.edge_epsilon, threads, self._under, self._packed])
        wp.capture_if(self._packed, on_true=self._group, free=s.free)

    def _group(self, free):
        n, d = self.model.vertex_count, self.device
        self._size.zero_()
        wp.launch(_label, dim=n, inputs=[self._under, free, self.clump, self._size], device=d)
        wp.launch(_keep, dim=n, inputs=[self._size, self.clump, self._under, self.any], device=d)
        for corners, common in ((self.model.faces_wp, self.of_face), (self.model.edges_wp, self.of_edge)):
            wp.launch(_common, dim=len(common), inputs=[corners, self.clump, common], device=d)

    def move(self, solver, hop):
        """Move every clump as a whole: in a hop (of ``hop`` at most) by the mean of the ways of its vertices, in an
        iteration (0) by Newton's step from ``solver.gradient``. `going` says whether one had anywhere to go."""
        s, e, m, d, c, p = solver, solver.energy, self.model, self.device, solver.config, solver.broadphase
        n = m.vertex_count
        least = c.sleep_speed * c.dt / (1 if hop else c.iterations)
        sums = [self.clump, self._pull, self._stiffness]
        if hop:
            wp.launch(_drift, dim=_blocks(n), inputs=[s.displacement, m.mass_wp, *sums], device=d)
        else:
            wp.launch(_resist, dim=_blocks(n), device=d,
                      inputs=[s.candidate, s.positions, s.gradient, m.mass_wp, c.dt, s._step_colliders,
                              c.friction_epsilon * c.dt, s.attach_stiffness, *sums])
            wp.launch(_stretch, dim=_blocks(m.face_count), device=d,
                      inputs=[s.candidate, m.faces_wp, m.dm_inverse_wp, m.area_wp, m.strap_wp, e.mu, e.bulk, self.clump,
                              self.of_face, *sums[1:]])
        wp.launch(_solve, dim=n, device=d,
                  inputs=[self._size, self._pull, self._stiffness, c.ball_radius, least, self.step, self.share,
                          self.going])
        threads = pair_threads(max(p.vt_vertex.shape[0], p.ee_first.shape[0]), d)
        how = [self.clump, self.step, self.share]
        wp.launch(_pass, dim=threads, device=d,
                  inputs=[s.candidate, m.faces_wp, m.edges_wp, p.vt_vertex, p.vt_face, p.ee_first, p.ee_second,
                          p.pair_counts, 2.0 * c.ball_radius / c.dat_gamma, c.dat_gamma, e.edge_epsilon, threads,
                          self.of_face, self.of_edge, *how])
        wp.launch(_room, dim=n, device=d,
                  inputs=[s.candidate, s.anchor, s.way, c.ball_radius, c.dat_gamma, s._step_colliders, *how, s.refresh])
        wp.launch(_go, dim=n, device=d,
                  inputs=[s.incomplete, *how, self.going, s.candidate, s.displacement, self._made])

    def whole(self, solver, applied, hop):
        """Add the clumps' step to ``applied``, what the vertices then did of their own, and to the solver's displacement:
        what the search ahead and the network's history see is the sum."""
        wp.launch(_whole, dim=self.model.vertex_count, device=self.device,
                  inputs=[self.going, self._made, hop, applied, solver.displacement, solver.fractions, solver._short])
