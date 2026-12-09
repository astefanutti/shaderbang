# SPDX-License-Identifier: Apache-2.0
"""Test scenes for the NeDO solver, independent of the interactive demo.

Each scene gives a mesh, a material, solver settings, the colliders of a time step and, if any, the pinned
vertices with their targets. ``sheets`` reproduces the cloth scene of the NeDO release and of its web demo
(stacked square sheets falling on a sphere that then turns).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from . import energy as _energy
from .model import Material, grid_mesh, merge_meshes
from .solver import SolverConfig


@dataclass
class Scene:
    positions: np.ndarray
    triangles: np.ndarray
    material: Material
    config: SolverConfig
    eye: tuple = (1.6, 1.0, 2.4)
    look_at: tuple = (0.0, 0.3, 0.0)
    ground: float | None = 0.0
    pinned: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def colliders(self, start: float, end: float) -> list:
        """Colliders for the step from time ``start`` to time ``end``."""
        out = []
        if self.ground is not None:
            out.append(_energy.half_space((0.0, self.ground, 0.0), (0.0, 1.0, 0.0), friction=self.config.cloth_friction))
        return out

    def spheres(self, time: float) -> list:
        """``(centre, radius)`` of the spheres to draw at ``time``."""
        return []

    def targets(self, time: float) -> np.ndarray:
        """Targets of the pinned vertices at ``time``: float [P, 3]."""
        return self.positions[self.pinned]


def _smootherstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


@dataclass
class SheetsOnSphere(Scene):
    """Square sheets stacked above a sphere that rests on the ground and turns once about the vertical."""

    radius: float = 0.2
    turn_start: float = 1.0
    turn_seconds: float = 2.0
    friction: float = 0.6

    def angle(self, time: float) -> float:
        return 2.0 * math.pi * _smootherstep((time - self.turn_start) / self.turn_seconds)

    def colliders(self, start, end):
        out = super().colliders(start, end)
        out.append(_energy.sphere((0.0, self.radius, 0.0), self.radius, friction=self.friction,
                                  angular=(0.0, self.angle(end) - self.angle(start), 0.0)))
        return out

    def spheres(self, time):
        return [((0.0, self.radius, 0.0), self.radius)]


def sheets(layers: int = 3, resolution: int = 31, side: float = 1.1, gap: float = 0.008, twist_degrees: float = 0.0,
           height: float = 0.1, radius: float = 0.2, dt: float = 1.0 / 300.0, iterations: int = 5) -> SheetsOnSphere:
    """The cloth scene of the NeDO web demo (3 sheets of 31 x 31) or of the release (5 of 51 x 51, 18 degrees)."""
    spacing = side / (resolution - 1)
    meshes = []
    for layer in range(layers):
        positions, triangles = grid_mesh(resolution, resolution, spacing, origin=(-0.5 * side, 0.0, -0.5 * side))
        a = math.radians(layer * twist_degrees)
        c, s = math.cos(a), math.sin(a)
        rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        positions = positions @ rotation.T + np.array([0.0, 2.0 * radius + height + layer * gap, 0.0])
        meshes.append((positions.astype(np.float32), triangles))
    positions, triangles = merge_meshes(meshes)
    material = Material(density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
    config = SolverConfig(dt=dt, iterations=iterations, cloth_friction=0.6)
    return SheetsOnSphere(positions, triangles, material, config, eye=(0.95, 0.8, 1.25), look_at=(0.0, 0.2, 0.0),
                          radius=radius)


@dataclass
class Hanging(Scene):
    """A sheet held by two corners. The corners can be driven along a path to drag the sheet."""

    sway: float = 0.0
    period: float = 2.0

    def targets(self, time):
        target = self.positions[self.pinned].copy()
        target[:, 0] += self.sway * math.sin(2.0 * math.pi * time / self.period)
        return target


def hanging(resolution: int = 41, side: float = 1.0, sway: float = 0.0, dt: float = 1.0 / 300.0,
            iterations: int = 5, self_contact: bool = True) -> Hanging:
    spacing = side / (resolution - 1)
    positions, triangles = grid_mesh(resolution, resolution, spacing, origin=(-0.5 * side, 1.5, -0.5 * side))
    pinned = np.array([0, resolution - 1])
    config = SolverConfig(dt=dt, iterations=iterations, self_contact=self_contact)
    return Hanging(positions, triangles, Material(), config, eye=(1.4, 1.4, 2.4), look_at=(0.0, 1.0, 0.0),
                   ground=0.0, pinned=pinned, sway=sway)


@dataclass
class Drape(Scene):
    """One large sheet falling on a sphere above the ground: the layout of the interactive demo."""

    centre: tuple = (0.0, 1.5, 0.0)
    radius: float = 0.5
    sphere_friction: float = 0.4
    ground_friction: float = 0.65

    def colliders(self, start, end):
        return [_energy.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), friction=self.ground_friction),
                _energy.sphere(self.centre, self.radius, friction=self.sphere_friction)]

    def spheres(self, time):
        return [(self.centre, self.radius)]


def drape(resolution: int = 401, spacing: float = 0.015, height: float = 2.2, dt: float = 1.0 / 300.0,
          iterations: int = 5, material: Material | None = None, **config) -> Drape:
    side = spacing * (resolution - 1)
    positions, triangles = grid_mesh(resolution, resolution, spacing, origin=(-0.5 * side, height, -0.5 * side))
    material = material or Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
    return Drape(positions, triangles, material, SolverConfig(dt=dt, iterations=iterations, **config),
                 eye=(0.62 * side + 1.5, 2.6, 0.9 * side + 1.5), look_at=(0.0, 0.9, 0.0))


SCENES = {"sheets": sheets, "hanging": hanging, "drape": drape}
