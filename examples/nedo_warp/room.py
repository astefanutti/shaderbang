# SPDX-License-Identifier: Apache-2.0
"""A cloth model whose device arrays keep room for the vertices and edges that cuts add (`tear.Tearing`), so that a
cut is written into them where they are: the solver, its pair lists and its captured graphs go on.

A cut never changes the triangles' count, order or rest shape: it renames some corners to copies of their vertex
(at the same rest position), turns each opened edge into two border edges and takes away the hinge across it. So
the triangles' rest frames and areas stay, the vertices and edges grow by what the cut adds, and the hinges shrink.

The rows past the mesh's own are spare. A spare vertex has no mass, no triangle and no edge, and sits at a point of
its own far from the scene (`parked`), where no pair search finds anything near it; the solver holds it there (it
is pinned at its place: its inverse mass is 0). A spare edge joins a vertex to itself at such a point (one of the
last rows, kept for that), and a spare hinge row has no stiffness. The network leaves the spare rows out of its
mean over the cloth (it reads the mesh's vertex count from the device).
"""

import numpy as np
import warp as wp

from .model import ClothModel, mesh_topology
from .tear import Fans

PARK = 5000.0
"""Where the spare rows wait [m]: past anything the scene reaches, within the pair search's coordinate limit
(1e4 m), each row 1 m from the next."""


SHARE = 16
"""Spare edges that wait at the same point. The pair search meets the edges of one point in one cell, all with all, and
drops them (they share their vertex): a few cost less than a row of the vertices each would."""


SLOTS = 6
"""Neighbours a vertex may gain from cuts while the solver goes on (the network's table keeps that many slots more
than the mesh it is made for needs); past them the solver is made anew."""


def parked(rows) -> np.ndarray:
    """The waiting places of the rows ``rows`` [K]: float32 [K, 3], 1 m apart."""
    rows = np.asarray(rows, dtype=np.int64)
    return np.stack((PARK + (rows % 256), np.full(len(rows), PARK), PARK + rows // 256), axis=1).astype(np.float32)


KEY = np.int64(1) << 32
"""An edge (a, b), a < b, is the key a KEY + b: keys sort as `mesh_topology` sorts its edges."""


class _Sorted:
    """What `Topology.cut` finds a mesh's rows by, kept from cut to cut: the keys of the edges and of the hinges'
    edges, in the order of their rows, and the triangles round each vertex (`tear.Fans` of the mesh the first cut
    found, with ``root``, the vertex of that mesh each vertex is a copy of)."""

    def __init__(self, faces, edges, hinges, vertex_count):
        self.edge_key = _keys(edges[:, 0], edges[:, 1])
        self.hinge_key = _keys(hinges[:, 2], hinges[:, 3])
        self.fans = Fans(faces, vertex_count)
        self.root = np.arange(vertex_count, dtype=np.int64)


def _keys(a, b):
    return np.asarray(a, dtype=np.int64) * KEY + b


def _sides(faces, rows, t):
    """Edge key, side index and opposite corner of the three sides of the faces ``rows`` of ``faces``."""
    f = faces[rows].astype(np.int64)
    a, b, o = f, f[:, (1, 2, 0)], f[:, (2, 0, 1)]
    side = np.arange(3, dtype=np.int64)[None, :] * t + rows[:, None]
    return _keys(np.minimum(a, b), np.maximum(a, b)).ravel(), side.ravel(), o.ravel()


def _found(keys, wanted):
    """Where the sorted ``keys`` hold ``wanted``: ``(row, held)``."""
    row = np.searchsorted(keys, wanted)
    held = row < len(keys)
    held[held] = keys[row[held]] == wanted[held]
    return row, held


class _Splice:
    """Rows taken out of arrays of ``count`` rows and new ones put in: ``out`` the rows to leave out (sorted), ``at``
    the row before which each new row goes (sorted; rows of the array as it was). The stretches of rows between them
    are copied whole."""

    def __init__(self, count, out, at):
        self.pieces, start, new, k = [], 0, 0, 0  # (from the new rows?, first, past the last)
        out, at = out.tolist() + [count], at.tolist()
        for row in out:
            while k < len(at) and at[k] <= row:
                if at[k] > start:
                    self._add(new, k)
                    new = k
                    self.pieces.append((False, start, at[k]))
                    start = at[k]
                k += 1
            if row > start:
                self._add(new, k)
                new = k
                self.pieces.append((False, start, row))
            start = row + 1
        self._add(new, len(at))

    @property
    def first(self):
        """The rows before the first change."""
        kept = self.pieces and not self.pieces[0][0] and self.pieces[0][1] == 0
        return self.pieces[0][2] if kept else 0

    def _add(self, first, last):
        if last > first:
            self.pieces.append((True, first, last))

    def __call__(self, array, rows):
        """``array`` with ``rows`` for its new rows."""
        rows = np.asarray(rows, dtype=array.dtype)
        return np.concatenate([array[:0]] + [(rows if new else array)[a:b] for new, a, b in self.pieces])


def _ranges(lo, hi):
    """The indices of the ranges [lo, hi)."""
    length = hi - lo
    return np.repeat(lo - (np.cumsum(length) - length), length) + np.arange(length.sum())


class Topology:
    """The host arrays of a mesh that a cut changes: ``rest`` [N, 3], ``faces`` [T, 3] and what `ClothModel` makes of
    them (edges, hinges, adjacency, areas and masses at the vertices, rest lengths, bending weights): the same
    values in the same order. ``moved``: the vertices whose neighbours changed, or None (any of them).
    ``same``: how many first rows of an array are those of the mesh before the cut (0 for one that it does not name)."""

    def __init__(self, model: ClothModel, rest, faces):
        self.rest = np.ascontiguousarray(rest, dtype=np.float32).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
        n = len(self.rest)
        self.edges, self.hinges, self.adjacency_offsets, self.adjacency = mesh_topology(self.faces, n)
        # the triangles' areas are the model's: a cut keeps every triangle's rest shape
        vertex_area = np.zeros(n)
        for c in range(3):
            np.add.at(vertex_area, self.faces[:, c], model.face_area / 3.0)
        self.vertex_area = vertex_area.astype(np.float32)
        self.mass = (vertex_area * model.material.density).astype(np.float32)
        rest64 = self.rest.astype(np.float64)
        self.rest_edge_length = np.linalg.norm(
            rest64[self.edges[:, 1]] - rest64[self.edges[:, 0]], axis=1).astype(np.float32)
        hinge_length = np.linalg.norm(rest64[self.hinges[:, 3]] - rest64[self.hinges[:, 2]], axis=1)
        self.bending_weight = (model.material.edge_ke * hinge_length).astype(np.float32)
        self.moved = None
        self.sorted = None
        self.same = {}

    @classmethod
    def cut(cls, model, faces, origin):
        """The topology after a cut of the mesh of ``model`` (a `ClothModelWithRoom`): ``faces`` its triangles,
        ``origin`` [N'] the vertex each vertex is or is a copy of, the vertices of the mesh first, in their order.
        Only what the renamed corners change is made again; the arrays are those of `Topology(model, rest, faces)`.
        """
        old = model.sorted()
        f0, f1 = model.faces, np.ascontiguousarray(faces, dtype=np.int32)
        t, n0, n1 = len(f0), len(model.rest), len(origin)
        copied = np.asarray(origin[n0:], dtype=np.int64)
        self = cls.__new__(cls)
        self.faces = f1
        self.rest = np.concatenate((model.rest, model.rest[copied]))
        new = _Sorted.__new__(_Sorted)
        new.fans, new.root = old.fans, np.concatenate((old.root, old.root[copied]))

        # the edges whose sides change, and their sides in the new mesh: all of them are round their first vertex
        a, b, c = (f1 != f0).T
        changed = np.nonzero(a | b | c)[0]
        k0, k1 = _sides(f0, changed, t)[0], _sides(f1, changed, t)[0]
        keys = np.unique(np.concatenate((k0, k1)))
        ends = np.unique(keys // KEY)
        near = np.unique(new.fans.corners_of(f1, ends, new.root[ends])[1])
        side_key, side, opposite = _sides(f1, near, t)
        mine = _found(keys, side_key)[1]
        side_key, side, opposite = side_key[mine], side[mine], opposite[mine]
        order = np.lexsort((side, side_key))
        opposite = opposite[order]
        present, first, count = np.unique(side_key[order], return_index=True, return_counts=True)
        if (count > 2).any():
            raise ValueError("cloth edges must belong to at most two triangles")

        # edges and their rest lengths
        row, was = _found(old.edge_key, keys)
        now = _found(present, keys)[1]
        lost, won = keys[was & ~now], keys[now & ~was]
        splice = _Splice(len(old.edge_key), row[was & ~now], row[now & ~was])
        a, b = won // KEY, won % KEY
        length = np.linalg.norm(self.rest[b].astype(np.float64) - self.rest[a], axis=1)
        new.edge_key = splice(old.edge_key, won)
        self.edges = splice(model.edges, np.stack((a, b), axis=1))
        self.same = {"rest": n0, "faces": int(changed[0]) if len(changed) else t, "edges": splice.first}
        self.rest_edge_length = splice(model.rest_edge_length, length)

        # hinges: the edges of two sides, the opposite corners in the sides' order
        two = count == 2
        first, hinge = first[two], present[two]
        a, b = hinge // KEY, hinge % KEY
        row, was = _found(old.hinge_key, keys)
        splice = _Splice(len(old.hinge_key), row[was], np.searchsorted(old.hinge_key, hinge))
        length = np.linalg.norm(self.rest[b].astype(np.float64) - self.rest[a], axis=1)
        new.hinge_key = splice(old.hinge_key, hinge)
        self.hinges = splice(model.hinges, np.stack((opposite[first], opposite[first + 1], a, b), axis=1))
        self.bending_weight = splice(model.bending_weight, model.material.edge_ke * length)
        self.same["hinges"] = splice.first

        # adjacency: the directed edges of the edges gone out, of the new ones in, each in the row of its first vertex
        def directed(k):
            a, b = k // KEY, k % KEY
            return np.sort(np.concatenate((_keys(a, b), _keys(b, a))))
        lost, won = directed(lost), directed(won)
        self.moved = np.unique(np.concatenate((lost // KEY, won // KEY, np.arange(n0, n1, dtype=np.int64))))
        offsets = np.concatenate((model.adjacency_offsets.astype(np.int64),
                                  np.full(n1 - n0, model.adjacency_offsets[-1], dtype=np.int64)))
        lo, hi = offsets[self.moved], offsets[self.moved + 1]
        held = _keys(np.repeat(self.moved, hi - lo), model.adjacency[_ranges(lo, hi)])
        shift = lo - (np.cumsum(hi - lo) - (hi - lo))  # from a place among ``held`` to one in the adjacency

        def place(k):
            return np.searchsorted(held, k) + shift[np.searchsorted(self.moved, k // KEY)]
        splice = _Splice(len(model.adjacency), place(lost), place(won))
        self.adjacency = splice(model.adjacency, won % KEY)
        self.same["adjacency"] = splice.first
        change = np.zeros(n1 + 1, dtype=np.int64)
        np.add.at(change, won // KEY + 1, 1)
        np.add.at(change, lost // KEY + 1, -1)
        self.adjacency_offsets = (offsets + np.cumsum(change)).astype(np.int32)

        # the areas at the vertices whose corners changed, added again in the order of their corners
        other = f0[changed] != f1[changed]
        touched = np.unique(np.concatenate((f0[changed][other], f1[changed][other]))).astype(np.int64)
        owner, face, corner = new.fans.corners_of(f1, touched, new.root[touched])
        order = np.lexsort((face, corner, owner))
        area = np.zeros(len(touched))
        np.add.at(area, owner[order], model.face_area[face[order]] / 3.0)
        self.vertex_area = np.concatenate((model.vertex_area, np.zeros(n1 - n0, dtype=np.float32)))
        self.mass = np.concatenate((model.mass, np.zeros(n1 - n0, dtype=np.float32)))
        self.vertex_area[touched] = area.astype(np.float32)
        self.mass[touched] = (area * model.material.density).astype(np.float32)
        self.sorted = new
        return self


class ClothModelWithRoom(ClothModel):
    """A `ClothModel` whose device arrays have rows for ``room`` more vertices and ``room`` more edges than the mesh
    (and ``hinge_rows`` hinges, the mesh's at least), for `recut`.

    ``vertex_count``, ``edge_count`` and ``hinge_count`` are the rows of the device arrays (what the kernels run
    over); ``mesh_vertex_count``, ``mesh_edge_count`` and ``mesh_hinge_count`` are the mesh's. The host arrays are
    the mesh's. Rows: the mesh's vertices, then ``room`` spare vertices, then the rows where the spare edges wait,
    `SHARE` of them at each.
    """

    def __init__(self, rest, faces, material=None, device=None, *, room: int, hinge_rows: int = 0):
        super().__init__(rest, faces, material, device)
        corner = self.rest.astype(np.float64)[self.faces]
        cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        self.face_area = 0.5 * np.linalg.norm(cross, axis=1)
        """float64 [T]: the rest areas as `ClothModel` computes them before it rounds them."""
        self.room = int(room)
        if self.room < 1:
            raise ValueError("room: at least one row")
        n, e = len(self.rest), len(self.edges)
        self._vertex_limit = n + self.room
        self._edge_limit = e + self.room
        self._waiting = -(-self.room // SHARE)
        self.vertex_count = n + self.room + self._waiting
        self.edge_count = e + self.room
        self.hinge_count = max(len(self.hinges), int(hinge_rows))
        d = self.device
        self.rest_wp = wp.zeros(self.vertex_count, dtype=wp.vec3, device=d)
        self.edges_wp = wp.zeros((self.edge_count, 2), dtype=wp.int32, device=d)
        self.hinges_wp = wp.zeros((self.hinge_count, 4), dtype=wp.int32, device=d)
        self.mass_wp = wp.zeros(self.vertex_count, dtype=wp.float32, device=d)
        self.bending_weight_wp = wp.zeros(self.hinge_count, dtype=wp.float32, device=d)
        self.adjacency_offsets_wp = wp.zeros(self.vertex_count + 1, dtype=wp.int32, device=d)
        self.adjacency_wp = wp.zeros(2 * self.edge_count, dtype=wp.int32, device=d)
        self._write(self)

    @property
    def mesh_vertex_count(self) -> int:
        return len(self.rest)

    @property
    def mesh_edge_count(self) -> int:
        return len(self.edges)

    @property
    def mesh_hinge_count(self) -> int:
        return len(self.hinges)

    def fits(self, topology: Topology) -> bool:
        """Whether the rows hold the mesh of ``topology``."""
        return (len(topology.rest) <= self._vertex_limit and len(topology.edges) <= self._edge_limit
                and len(topology.hinges) <= self.hinge_count and len(topology.faces) == self.face_count)

    def recut(self, topology: Topology):
        """Go on with the mesh of ``topology`` (`fits` must hold): the host arrays become its, and the device arrays
        take it in their rows, the spare rows parked again."""
        for name in ("rest", "faces", "edges", "hinges", "adjacency_offsets", "adjacency", "vertex_area", "mass",
                     "rest_edge_length", "bending_weight"):
            setattr(self, name, getattr(topology, name))
        self._sorted = topology.sorted
        self._write(topology)

    def sorted(self) -> _Sorted:
        """The sorted tables `Topology.cut` changes (made from the mesh's arrays when a full topology came last)."""
        if getattr(self, "_sorted", None) is None:
            self._sorted = _Sorted(self.faces, self.edges, self.hinges, len(self.rest))
        return self._sorted

    def _write(self, t):
        """The device arrays for the mesh of ``t`` (the model itself at the start), but the first rows that it says are
        the same."""
        n, e, h = len(t.rest), len(t.edges), len(t.hinges)
        rows, same = self.vertex_count, getattr(t, "same", {})

        def put(array, name, values, spare):
            """Rows of ``array`` from the first that changed: ``values``, then ``spare`` in the rows left."""
            first = same.get(name, 0)
            out = np.empty((len(array) - first,) + values.shape[1:], dtype=values.dtype)
            out[:len(values) - first] = values[first:]
            out[len(values) - first:] = spare
            if len(out):
                array[first:].assign(out)

        put(self.rest_wp, "rest", t.rest, parked(np.arange(n, rows)))
        put(self.faces_wp, "faces", t.faces, 0)
        # a spare edge: one of the last rows, joined to itself
        waiting = self._vertex_limit + np.arange(self.edge_count - e) % self._waiting
        put(self.edges_wp, "edges", t.edges, waiting[:, None])
        # a spare hinge: one of the mesh, so that its angle is a number, with no stiffness
        put(self.hinges_wp, "hinges", t.hinges, t.hinges[0] if h else 0)
        put(self.bending_weight_wp, "hinges", t.bending_weight, 0.0)
        put(self.mass_wp, "mass", t.mass, 0.0)
        put(self.adjacency_offsets_wp, "adjacency_offsets", t.adjacency_offsets, t.adjacency_offsets[-1])
        put(self.adjacency_wp, "adjacency", t.adjacency, 0)
