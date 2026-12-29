# SPDX-License-Identifier: Apache-2.0
"""What the tests of the Warp packages share."""

import sys
import time

import numpy as np
import warp as wp

from shaderbang.warp.dat.truncation import DAT


@wp.kernel(enable_backward=False)
def _ask(asked: wp.array[wp.vec3], origin: wp.array[wp.vec3], relative: int, displacement: wp.array[wp.vec3],
         fractions: wp.array[float]):
    i = wp.tid()
    step = asked[i]
    if relative == 0:
        step -= origin[i]
    displacement[i] = wp.where(wp.isfinite(step), step, wp.vec3(0.0))
    fractions[i] = 1.0


class Projection(DAT):
    """`DAT` for the steps of a ``model`` that a test asks for. Each vertex is kept in the ball around its anchor, and
    ``refresh`` says whether the last projection took one to its edge. The lists have room for every pair."""

    def __init__(self, model, query_radius: float, gamma: float = 0.85):
        super().__init__(model.faces_wp, model.edges_wp, model.vertex_count, gamma, model.device)
        self.ball_radius = 0.5 * gamma * query_radius
        self.refresh, self.held = (wp.zeros(1, dtype=wp.int32, device=self.device) for _ in range(2))
        self.still = wp.zeros(model.vertex_count, dtype=wp.vec3, device=self.device)
        self.applied = wp.zeros(model.vertex_count, dtype=wp.vec3, device=self.device)

    def ask(self, asked, origin, relative=False):
        """Start a projection from ``origin`` toward the positions ``asked`` (or by the steps ``asked``, ``relative``);
        a vertex that asks for what is not finite stays."""
        self.refresh.zero_()
        wp.launch(_ask, self.displacement.shape[0], inputs=[asked, origin, int(relative)],
                  outputs=[self.displacement, self.fractions], device=self.device)

    def limit(self, origin, pairs):
        """`DAT.truncate`, with lists long enough for ``pairs``."""
        sizes = pairs.vt_vertex.shape[0], pairs.ee_first.shape[0]
        if self.vt is None or self.vt.capacity < sizes[0] or self.ee.capacity < sizes[1]:
            self.resize(*sizes)
        self.truncate(origin, pairs)

    def project(self, asked, origin, anchor, pairs, positions, relative=False):
        self.ask(asked, origin, relative)
        self.limit(origin, pairs)
        self.apply(origin, anchor, self.still, self.ball_radius, positions, self.applied, self.refresh, self.held)


def main(namespace: dict):
    """Run the tests of a module (its ``globals()``), or those named on the command line, one line each, and exit with 1
    when one failed. A test returns a line about what it found, or nothing."""
    wp.config.log_level = wp.LOG_WARNING
    failed = 0
    for name, test in list(namespace.items()):
        if not name.startswith("test_") or sys.argv[1:] and name not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        try:
            found = test()
            print(f"PASS {name} ({time.perf_counter() - start:.1f} s): {'' if found is None else found}", flush=True)
        except Exception as error:  # noqa: BLE001 - every test is run
            failed += 1
            print(f"FAIL {name} ({time.perf_counter() - start:.1f} s): {type(error).__name__}: {error}", flush=True)
    sys.exit(failed > 0)


def pair_summary(broadphase) -> dict:
    """The counters of the last search of a `Broadphase`."""
    counts = broadphase.pair_counts.numpy()
    return {
        "vt": int(counts[0]), "ee": int(counts[1]),
        "entries": int(broadphase.entry_total.numpy()[0]),
        "oversized": tuple(int(x) for x in broadphase.oversized_counts.numpy()),
        "overflow": tuple(int(x) for x in broadphase.overflow.numpy()),
        "incomplete": bool(broadphase.incomplete.numpy()[0]),
    }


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


def merge_meshes(meshes):
    """Concatenate ``(positions, triangles)`` meshes into one mesh, offsetting the indices."""
    positions, triangles, offset = [], [], 0
    for p, t in meshes:
        positions.append(np.asarray(p, dtype=np.float32))
        triangles.append(np.asarray(t, dtype=np.int32) + offset)
        offset += len(p)
    return np.concatenate(positions), np.concatenate(triangles)


def edge_ratios(model, positions: np.ndarray) -> np.ndarray:
    """Current length of each edge divided by its rest length."""
    p = np.asarray(positions, dtype=np.float64)
    return np.linalg.norm(p[model.edges[:, 1]] - p[model.edges[:, 0]], axis=1) / model.rest_edge_length
