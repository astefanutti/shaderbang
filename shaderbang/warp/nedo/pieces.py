# SPDX-License-Identifier: Apache-2.0
"""The fall of the pieces of a torn cloth.

The network sees every vertex's gradient divided by the root mean square over the cloth, and moves the vertices by step
scales that are means over the cloth. Forces inside a piece sum to zero, so what moves a piece as a whole is its
weight, its inertia and its contacts. For a scrap beside cloth that is still stretched these are some ten thousandth
of the root mean square: the network cannot see them, its steps are the size the other cloth needs, and what a step
adds to the scrap's motion the next time step takes for its speed. A scrap that the ground had pushed up kept
climbing.

A piece that touches nothing needs no network for that: over the three coordinates of its translation the potential is
inertia and gravity, and its minimum is known. So while the cloth is in several pieces, every iteration puts the
centre of mass of every piece that would touch nothing where inertia and gravity take it: at that of its inertial
positions, moved down by ``g dt^2``. The network gives the shape. (The last iteration alone is not enough: beside cloth
that springs back from many times its length the network carries a scrap farther than one iteration, which goes no
farther than the ball of the pair search, can bring back.) A piece that touches a body or another
piece, that a spring pulls or that has a held vertex is the network's alone: what it rests on or hangs from decides
where it is, and that depends on its shape.
"""

import numpy as np
import warp as wp

from ..dat.broadphase import pair_threads
from . import energy as _energy

wp.set_module_options({"enable_backward": False})

ROWS = 8
"""Vertices per thread of the sums over the pieces: one group of atomic operations for each run of one piece."""
MASS, SUMS = 3, 4
"""Columns of a piece's sums (float64): its way to where it falls, times mass (3), and its mass."""


def labels(edges, vertex_count: int):
    """The piece of each vertex, int32 [N], and the number of pieces; the pieces are numbered in the order of their
    lowest vertices. ``edges`` [E, 2] join the vertices."""
    root = np.arange(vertex_count)
    a, b = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    while len(a):  # each round, every root with an edge to a lower one goes under one of those
        root[np.maximum(a, b)] = np.minimum(a, b)
        while True:
            up = root[root]
            if np.array_equal(up, root):
                break
            root = up
        a, b = root[a], root[b]
        apart = a != b
        a, b = a[apart], b[apart]
    lowest = root == np.arange(vertex_count)
    return (np.cumsum(lowest) - 1)[root].astype(np.int32), int(lowest.sum())


@wp.func
def _root(under: wp.array[wp.int32], i: int):
    at = i
    while under[at] != at:
        at = under[at]
    return at


@wp.kernel
def _alone(vertex_count: int, under: wp.array[wp.int32]):
    i = wp.tid()
    under[i] = wp.where(i < vertex_count, i, -1)


@wp.func
def _unite(under: wp.array[wp.int32], i: int, j: int):
    """Joins the trees of ``i`` and ``j``: the higher root goes under the lower one."""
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
        a = _root(under, was)  # another thread was first: on from where it put that root
        b = _root(under, low)


@wp.kernel
def _join(edges: wp.array2d[wp.int32], under: wp.array[wp.int32]):
    """Joins the trees of the two ends of each edge."""
    e = wp.tid()
    _unite(under, edges[e, 0], edges[e, 1])


@wp.kernel
def _lowest(under: wp.array[wp.int32], first: wp.array[wp.int32]):
    i = wp.tid()
    first[i] = wp.where(under[i] == i, 1, 0)


@wp.kernel
def _name(under: wp.array[wp.int32], number: wp.array[wp.int32], piece: wp.array[wp.int32],
          several: wp.array[wp.int32]):
    """``number``: the pieces whose lowest vertex is at most this one."""
    i = wp.tid()
    piece[i] = -1
    if under[i] >= 0:
        piece[i] = number[_root(under, i)] - 1
    if i == 0:
        several[0] = wp.where(number[number.shape[0] - 1] > 1, 1, 0)


@wp.func
def _add(sums: wp.array2d[wp.float64], piece: int, way: wp.vec4d):
    if piece >= 0:
        for k in range(4):
            wp.atomic_add(sums, piece, k, way[k])


@wp.func
def _tied(x: wp.vec3, colliders: wp.array[_energy.Collider]):
    """Whether a vertex is in the contact of a body."""
    for c in range(colliders.shape[0]):
        body = colliders[c]
        if body.kind != _energy.COLLIDER_NONE and body.contact_radius > 0.0:
            distance, normal, motion = _energy.collider_surface(body, x)
            if distance < body.contact_radius:
                return True
    return False


@wp.kernel
def _propose(candidate: wp.array[wp.vec3], update: wp.array[wp.vec3], proposed: wp.array[wp.vec3]):
    i = wp.tid()
    proposed[i] = candidate[i] + update[i]


@wp.kernel
def _hold(candidate: wp.array[wp.vec3], update: wp.array[wp.vec3], free: wp.array[wp.int32],
          piece: wp.array[wp.int32], colliders: wp.array[_energy.Collider], attach_stiffness: wp.array[float],
          tied: wp.array[wp.int32]):
    """Marks the pieces with a vertex that is in the contact of a body, held or pulled."""
    i = wp.tid()
    p = piece[i]
    if p < 0 or tied[p] != 0:
        return
    if free[i] == 0 or attach_stiffness[i] != 0.0 or _tied(candidate[i] + update[i], colliders):
        tied[p] = 1


@wp.kernel
def _sum(candidate: wp.array[wp.vec3], update: wp.array[wp.vec3], inertial: wp.array[wp.vec3], fall: float,
         mass: wp.array[float], piece: wp.array[wp.int32], tied: wp.array[wp.int32], met: wp.array[wp.int32],
         sums: wp.array2d[wp.float64]):
    """The sums over the vertices of the pieces that touch nothing: thread ``t`` takes ``ROWS`` vertices from
    ``ROWS t``."""
    first = wp.tid() * ROWS
    p = int(-1)
    way = wp.vec4d()
    for i in range(first, wp.min(first + ROWS, candidate.shape[0])):
        q = piece[i]
        if q < 0 or tied[q] != 0 or met[q] != 0:
            continue
        if q != p:
            _add(sums, p, way)
            p = q
            way = wp.vec4d()
        d = inertial[i] - (candidate[i] + update[i])
        way += wp.vec4d(wp.vec4(d[0], d[1] - fall, d[2], 1.0) * mass[i])
    _add(sums, p, way)


@wp.kernel
def _tie(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
         vt_vertex: wp.array[wp.int32], vt_face: wp.array[wp.int32], ee_first: wp.array[wp.int32],
         ee_second: wp.array[wp.int32], pair_counts: wp.array[wp.int32], radius: float, edge_epsilon: float,
         threads: int, piece: wp.array[wp.int32], met: wp.array[wp.int32]):
    """Marks the pieces that touch each other. Thread ``t`` of ``threads`` takes the pairs ``t, t + threads, ...`` of
    each list."""
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 0, vt_vertex.shape[0]):
        one = int(piece[vt_vertex[pair]])
        other = int(piece[faces[vt_face[pair], 0]])
        if one != other and wp.min(one, other) >= 0:
            kept, separation, ids, weights = _energy._vt_pair(pair, x, faces, vt_vertex, vt_face, radius)
            if kept and wp.length(separation) < radius:
                met[one] = 1
                met[other] = 1
        pair += threads
    pair = wp.tid()
    while pair < _energy._pair_count(pair_counts, 1, ee_first.shape[0]):
        one = int(piece[edges[ee_first[pair], 0]])
        other = int(piece[edges[ee_second[pair], 0]])
        if one != other and wp.min(one, other) >= 0:
            kept, separation, ids, weights = _energy._ee_pair(pair, x, edges, ee_first, ee_second, radius, edge_epsilon)
            if kept and wp.length(separation) < radius:
                met[one] = 1
                met[other] = 1
        pair += threads


@wp.kernel
def _translate(piece: wp.array[wp.int32], sums: wp.array2d[wp.float64], tied: wp.array[wp.int32],
               met: wp.array[wp.int32], update: wp.array[wp.vec3]):
    i = wp.tid()
    p = piece[i]
    if p >= 0 and met[p] == 0 and tied[p] == 0:
        update[i] += wp.vec3(wp.vec3d(sums[p, 0], sums[p, 1], sums[p, 2]) / sums[p, MASS])


class Pieces:
    """The pieces of a solver's mesh, and the fall of those that touch nothing.

    Args:
        model: the `ClothModel`; its rows past the mesh's own (`room.ClothModelWithRoom`) are in no piece.
    """

    module = _sum.module
    """The kernels' Warp module, to load before the first cut."""

    def __init__(self, model):
        self.model, self.device = model, model.device
        self.piece = wp.zeros(model.vertex_count, dtype=wp.int32, device=self.device)
        """The piece of each row, -1 for a spare one."""
        self.several = wp.zeros(1, dtype=wp.int32, device=self.device)
        """1 while the mesh is in more than one piece."""
        self._under, self._first, self._number = (wp.zeros_like(self.piece) for _ in range(3))
        count = labels(model.edges, len(model.rest))[1]  # and no cut makes more pieces than a third of the rows:
        self.sums = wp.zeros((max(count, model.vertex_count // 3), SUMS), dtype=wp.float64, device=self.device)
        self.met = wp.zeros(self.sums.shape[0], dtype=wp.int32, device=self.device)
        """1 for a piece that touches another one."""
        self.tied = wp.zeros_like(self.met)
        """1 for a piece with a vertex that is in the contact of a body, held or pulled."""
        self.update()

    @property
    def count(self) -> int:
        """The number of pieces (it waits for the device)."""
        return int(self._number.numpy()[-1])

    def update(self):
        """Find the pieces of the model's mesh, on the device (no wait): the same as `labels`."""
        m, d, n = self.model, self.device, self.piece.shape[0]
        wp.launch(_alone, dim=n, inputs=[len(m.rest), self._under], device=d)
        wp.launch(_join, dim=len(m.edges), inputs=[m.edges_wp, self._under], device=d)
        wp.launch(_lowest, dim=n, inputs=[self._under, self._first], device=d)
        wp.utils.array_scan(self._first, self._number, inclusive=True)
        wp.launch(_name, dim=n, inputs=[self._under, self._number, self.piece, self.several], device=d)

    def fall(self, solver, colliders, look: bool = True):
        """Correct ``solver.update`` so that it takes each piece that then touches nothing to where it falls. ``look``:
        look at the pairs for the pieces that touch each other; without it they are those of the last look."""
        s, e, m, d, c = solver, solver.energy, self.model, self.device, solver.config
        pairs = s.broadphase
        if look and pairs is not None and e.cloth_stiffness > 0.0:
            self.met.zero_()
            x = s.scratch
            wp.launch(_propose, dim=m.vertex_count, inputs=[s.candidate, s.update, x], device=d)
            threads = pair_threads(max(pairs.vt_vertex.shape[0], pairs.ee_first.shape[0]), d)
            wp.launch(_tie, dim=threads, device=d,
                      inputs=[x, m.faces_wp, m.edges_wp, pairs.vt_vertex, pairs.vt_face, pairs.ee_first,
                              pairs.ee_second, pairs.pair_counts, e.cloth_radius, e.edge_epsilon, threads, self.piece,
                              self.met])
        self.tied.zero_()
        wp.launch(_hold, dim=m.vertex_count, device=d,
                  inputs=[s.candidate, s.update, s.free, self.piece, colliders, s.attach_stiffness, self.tied])
        self.sums.zero_()
        wp.launch(_sum, dim=(m.vertex_count + ROWS - 1) // ROWS, device=d,
                  inputs=[s.candidate, s.update, s.inertial, c.gravity * c.dt * c.dt, m.mass_wp, self.piece, self.tied,
                          self.met, self.sums])
        wp.launch(_translate, dim=m.vertex_count, device=d,
                  inputs=[self.piece, self.sums, self.tied, self.met, s.update])
