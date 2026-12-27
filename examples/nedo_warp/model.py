# SPDX-License-Identifier: Apache-2.0
#
# Rest geometry, topology and material of a triangle-mesh cloth.
#
# Adapted from NeDO (https://github.com/zhojyu/nedo, Apache-2.0), files
# nedo/model.py and nedo/collision/topology.py. Changes: numpy instead of
# PyTorch, vectorised topology, a 1-ring adjacency table instead of sparse
# filter keys, Warp device arrays.

"""Cloth model for the NeDO solver.

Units are SI. The membrane stiffness is per unit width (N/m), the density is
areal (kg/m^2) and the bending stiffness is ``edge_ke`` times the rest length
of the hinge edge (the energy of a hinge is ``0.5 * edge_ke * length *
angle^2``). A cloth can differ from place to place: `Material` takes factors of its stiffness and of its weight for
each triangle.
"""

from dataclasses import dataclass, field

import numpy as np
import warp as wp


@dataclass(frozen=True)
class Material:
    """Material of the cloth. The defaults are those of the NeDO release.

    The two factors make the cloth differ from place to place: a number above 0 for each triangle (float [T]), or
    None (1 everywhere). A cut keeps the triangles' count and order, so they go with a torn mesh as they are.
    """

    density: float = 0.2
    """Areal density [kg/m^2]."""
    tri_ke: float = 10.0
    """Membrane shear modulus mu [N/m]."""
    tri_ka: float = 20.0
    """Membrane first Lame parameter lambda [N/m]."""
    edge_ke: float = 1.0e-3
    """Bending stiffness per unit length of the hinge edge [N]."""
    stiffness_factor: np.ndarray | None = field(default=None, compare=False)
    """Of the membrane, both ``tri_ke`` and ``tri_ka``."""
    weight_factor: np.ndarray | None = field(default=None, compare=False)
    """Of ``density``."""
    strap: np.ndarray | None = field(default=None, compare=False)
    """float [T, 3]: a webbing sewn onto the cloth. For each triangle a vector of the rest shape: its direction is the
    webbing's length, its size the webbing's stiffness ``k`` per unit width [N/m] (0: none there). It pulls along its
    length alone, ``k (s^2 - 1) s`` per unit width at the stretch ``s``, and only when longer than at rest: next to
    nothing in cloth that hangs, the more the farther it is drawn (`energy.strap`)."""

    @property
    def bulk(self) -> float:
        """Coefficient of ``(J - 1)^2 / 2`` in the membrane energy density."""
        return self.tri_ka + self.tri_ke

    @property
    def slope(self) -> float:
        """Derivative of the energy density by ``det`` at ``J = 1e-10``.

        The membrane energy continues linearly in ``det = J^2`` below ``1e-20``.
        """
        return (self.bulk * (1.0e-10 - 1.0) - self.tri_ke) / 2.0e-10


def grid_mesh(num_x: int, num_y: int, spacing: float, *, origin=(0.0, 0.0, 0.0), axis_u=(1.0, 0.0, 0.0),
              axis_v=(0.0, 0.0, 1.0)):
    """A regular grid of ``num_x`` by ``num_y`` vertices, each cell split by the same diagonal.

    Vertex ``(i, j)`` has index ``j * num_x + i`` and position ``origin + spacing * (i * axis_u + j * axis_v)``.
    Each cell is split along the diagonal from ``(i, j)`` to ``(i + 1, j + 1)``.

    Returns:
        ``(positions float32 [N, 3], triangles int32 [T, 3])``.
    """
    i, j = np.meshgrid(np.arange(num_x), np.arange(num_y), indexing="xy")
    u = np.asarray(axis_u, dtype=np.float64)
    v = np.asarray(axis_v, dtype=np.float64)
    positions = (np.asarray(origin, dtype=np.float64)
                 + spacing * (i[..., None] * u + j[..., None] * v)).reshape(-1, 3)
    cell_i, cell_j = np.meshgrid(np.arange(num_x - 1), np.arange(num_y - 1), indexing="xy")
    a = (cell_j * num_x + cell_i).ravel()
    b, c, d = a + 1, a + num_x, a + num_x + 1
    triangles = np.concatenate((np.stack((a, d, b), axis=1), np.stack((a, c, d), axis=1)))
    return positions.astype(np.float32), triangles.astype(np.int32)


def mesh_topology(faces: np.ndarray, vertex_count: int):
    """Edges, hinges and the 1-ring adjacency of a triangle mesh.

    Returns:
        ``edges`` int32 [E, 2], sorted rows with ``a < b``; ``hinges`` int32 [H, 4] as
        ``(opposite0, opposite1, edge0, edge1)``; ``adjacency_offsets`` int32 [N + 1] and
        ``adjacency`` int32 [2E], the sorted neighbours of each vertex (the vertex itself excluded).
    """
    faces = np.asarray(faces, dtype=np.int64)
    corners = np.concatenate((faces[:, (0, 1, 2)], faces[:, (1, 2, 0)], faces[:, (2, 0, 1)]))
    first = np.minimum(corners[:, 0], corners[:, 1])
    second = np.maximum(corners[:, 0], corners[:, 1])
    keys = first * vertex_count + second
    order = np.argsort(keys, kind="stable")
    keys, opposite = keys[order], corners[order, 2]
    unique, start, counts = np.unique(keys, return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("cloth edges must belong to at most two triangles")
    edges = np.stack((unique // vertex_count, unique % vertex_count), axis=1)
    inner = start[counts == 2]
    hinges = np.stack((opposite[inner], opposite[inner + 1],
                       keys[inner] // vertex_count, keys[inner] % vertex_count), axis=1)

    source = np.concatenate((edges[:, 0], edges[:, 1]))
    target = np.concatenate((edges[:, 1], edges[:, 0]))
    order = np.lexsort((target, source))
    offsets = np.zeros(vertex_count + 1, dtype=np.int64)
    np.cumsum(np.bincount(source, minlength=vertex_count), out=offsets[1:])
    return (edges.astype(np.int32), hinges.astype(np.int32),
            offsets.astype(np.int32), target[order].astype(np.int32))


def lumped(per_face: np.ndarray, faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """float64 [N]: a third of the value of each triangle at each of its corners."""
    total = np.zeros(vertex_count)
    for c in range(3):
        np.add.at(total, faces[:, c], per_face / 3.0)
    return total


class ClothModel:
    """Rest state of a cloth: host arrays (numpy) and their device copies (Warp).

    Host arrays keep their plain name; device arrays have the same name with the suffix ``_wp``.

    Attributes:
        rest: float32 [N, 3] rest positions.
        faces: int32 [T, 3].
        edges: int32 [E, 2], each row sorted, rows unique and sorted.
        hinges: int32 [H, 4] as ``(opposite0, opposite1, edge0, edge1)``.
        dm_inverse: float32 [T, 2, 2], inverse of the rest edge matrix in a 2-D frame of the triangle.
        area: float32 [T] rest areas. On the device (``area_wp``, which the membrane alone reads) each is times its
            triangle's ``stiffness_factor``.
        face_area, face_weight: float64 [T], the rest areas before they are rounded, and those times the triangles'
            ``weight_factor`` (the same array without one).
        vertex_area: float32 [N], a third of the area of each incident triangle.
        mass: float32 [N] lumped masses, a third of the mass of each incident triangle.
        bending_weight: float32 [H], ``edge_ke`` times the rest length of the hinge edge.
        rest_edge_length: float32 [E].
        adjacency_offsets, adjacency: 1-ring of each vertex in CSR form, sorted, without the vertex itself.
    """

    def __init__(self, rest, faces, material: Material | None = None, device=None):
        self.material = material or Material()
        self.device = wp.get_device(device)
        self.rest = np.ascontiguousarray(rest, dtype=np.float32).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
        self.vertex_count = len(self.rest)
        self.face_count = len(self.faces)

        rest64 = self.rest.astype(np.float64)
        corner = rest64[self.faces]
        first, second = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
        cross = np.cross(first, second)
        doubled = np.linalg.norm(cross, axis=1)
        area = 0.5 * doubled
        if (area <= 1.0e-12).any():
            raise ValueError("rest triangles must have positive area")
        basis0 = first / np.linalg.norm(first, axis=1, keepdims=True)
        basis1 = np.cross(cross / doubled[:, None], basis0)
        basis1 /= np.linalg.norm(basis1, axis=1, keepdims=True)
        dm = np.empty((self.face_count, 2, 2))
        dm[:, 0, 0] = (basis0 * first).sum(1)
        dm[:, 0, 1] = (basis0 * second).sum(1)
        dm[:, 1, 0] = (basis1 * first).sum(1)
        dm[:, 1, 1] = (basis1 * second).sum(1)
        self.dm_inverse = np.linalg.inv(dm).astype(np.float32)
        self.area = area.astype(np.float32)
        for name in ("stiffness_factor", "weight_factor"):
            factor = getattr(self.material, name)
            if factor is not None and (np.shape(factor) != (self.face_count,) or not (np.asarray(factor) > 0.0).all()):
                raise ValueError(f"{name}: a number above 0 for each of the {self.face_count} triangles")
        stiffness, weight = self.material.stiffness_factor, self.material.weight_factor
        self.face_area = area
        self.face_weight = area if weight is None else area * weight

        vertex_area = lumped(area, self.faces, self.vertex_count)
        self.vertex_area = vertex_area.astype(np.float32)
        self.mass = (self.weighed(vertex_area, self.faces) * self.material.density).astype(np.float32)

        self.edges, self.hinges, self.adjacency_offsets, self.adjacency = mesh_topology(
            self.faces, self.vertex_count)
        self.edge_count = len(self.edges)
        self.hinge_count = len(self.hinges)
        self.rest_edge_length = np.linalg.norm(
            rest64[self.edges[:, 1]] - rest64[self.edges[:, 0]], axis=1).astype(np.float32)
        hinge_length = np.linalg.norm(rest64[self.hinges[:, 3]] - rest64[self.hinges[:, 2]], axis=1)
        self.bending_weight = (self.material.edge_ke * hinge_length).astype(np.float32)

        d = self.device
        self.rest_wp = wp.array(self.rest, dtype=wp.vec3, device=d)
        self.faces_wp = wp.array(self.faces, dtype=wp.int32, device=d)
        self.edges_wp = wp.array(self.edges, dtype=wp.int32, device=d)
        self.hinges_wp = wp.array(self.hinges, dtype=wp.int32, device=d)
        self.dm_inverse_wp = wp.array(self.dm_inverse, dtype=wp.mat22, device=d)
        self.area_wp = wp.array(self.area if stiffness is None else (area * stiffness).astype(np.float32),
                                dtype=wp.float32, device=d)
        self.strap_wp = wp.array(self._strap(basis0, basis1, area), dtype=wp.vec3, device=d)
        self.mass_wp = wp.array(self.mass, dtype=wp.float32, device=d)
        self.bending_weight_wp = wp.array(self.bending_weight, dtype=wp.float32, device=d)
        self.adjacency_offsets_wp = wp.array(self.adjacency_offsets, dtype=wp.int32, device=d)
        self.adjacency_wp = wp.array(self.adjacency, dtype=wp.int32, device=d)

    def _strap(self, basis0, basis1, area):
        """float32 [T, 3], or [0, 3] without a strap: its unit direction in each triangle's rest frame, and its
        stiffness times the triangle's area."""
        if self.material.strap is None:
            return np.zeros((0, 3), dtype=np.float32)
        strap = np.asarray(self.material.strap, dtype=np.float64)
        if strap.shape != (self.face_count, 3) or not np.isfinite(strap).all():
            raise ValueError(f"strap: a vector for each of the {self.face_count} triangles")
        along = np.stack(((strap * basis0).sum(1), (strap * basis1).sum(1)), axis=1)
        size = np.linalg.norm(along, axis=1)
        return np.concatenate((along / np.maximum(size, 1.0e-30)[:, None], (size * area)[:, None]),
                              axis=1).astype(np.float32)

    def weighed(self, vertex_area: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """`face_weight` lumped at the vertices of ``faces`` (these triangles, perhaps cut): ``vertex_area``, the area
        lumped there, when no triangle has a weight of its own."""
        return vertex_area if self.face_weight is self.face_area else lumped(self.face_weight, faces, len(vertex_area))

    def edge_ratios(self, positions: np.ndarray) -> np.ndarray:
        """Current length of each edge divided by its rest length."""
        p = np.asarray(positions, dtype=np.float64)
        return np.linalg.norm(p[self.edges[:, 1]] - p[self.edges[:, 0]], axis=1) / self.rest_edge_length


def merge_meshes(meshes):
    """Concatenate ``(positions, triangles)`` meshes into one mesh, offsetting the indices."""
    positions, triangles, offset = [], [], 0
    for p, t in meshes:
        positions.append(np.asarray(p, dtype=np.float32))
        triangles.append(np.asarray(t, dtype=np.int32) + offset)
        offset += len(p)
    return np.concatenate(positions), np.concatenate(triangles)
