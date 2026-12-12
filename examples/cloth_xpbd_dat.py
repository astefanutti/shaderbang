#!/usr/bin/env -S uv run --script

# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "shaderbang",
#     "pyopengl",
#     "warp-lang",
# ]
#
# [tool.uv.sources]
# shaderbang = { git = "https://github.com/astefanutti/shaderbang.git", branch = "main" }
# ///

"""
Cloth Simulation, without self-crossing
=======================================

GPU-accelerated cloth simulation using NVIDIA Warp with XPBD physics,
adapted to run with Shaderbang: the cloth of examples/cloth.py, whose
cloth never passes through itself, and whose sphere is cut flat at the
ground, so that it presses the cloth there instead of pushing it into
the ground.

Inspired by Matthias Mueller's Ten Minute Physics:
https://matthias-research.github.io/pages/tenMinutePhysics/
https://github.com/matthias-research/pages/blob/master/tenMinutePhysics/16-GPUCloth.py

What differs from examples/cloth.py
-----------------------------------
- Every sub-step ends with the contact step of the NeDO port
  (examples/nedo_warp: Divide and Truncate over the vertex-triangle and
  edge-edge pairs a few millimetres apart): the prediction, the sphere,
  the ground, the particle contacts, the XPBD constraints and a held
  vertex only propose where each vertex should go, and the contact step
  cuts each move short so that no vertex crosses a triangle and no edge
  crosses an edge. Nothing moves a vertex after it, and the velocity is
  the move really made. Two additions to nedo_warp's step: the pairs it
  decides in float64 are checked again on the positions as written in
  float32, and a vertex that rounding would take across (or nearer, in
  the band nedo_warp keeps between them) stays where it was; and a vertex
  that a pair stopped slides along it in the next projection, with the
  particle contacts' friction (nedo_warp cuts a vertex's whole move by
  one fraction, so it could not move at all). The particle contacts
  stay, as a cushion between layers.
- The sphere is cut flat 2 mm above the ground (sphereCut) instead of
  going into it. Its flat face keeps the cloth under it a thickness
  below the face, 1 mm above the ground: one layer settles on the
  ground there, one thickness below cloth lying free, and layers stacked
  under the face share the room left between the ground and the face,
  spaced by the particle contacts. The sphere grips a pressed vertex (a
  chosen strength, sphereSqueeze) and takes it along with its move and
  turn; the ground's friction does not act on it. From above the
  ground, the cut sphere looks like examples/cloth.py's sphere sinking
  into the ground; the cloth differs: it is pressed under the flat face
  instead of going down into a bowl.
  Pressing the sphere on the cloth lying on the ground and turning it
  winds the cloth into spiral folds round it. The folds start at the rim
  of the flat face, where the pressed cloth lies one thickness lower than
  the rest: a sheet lying at one height everywhere has nothing to buckle
  from (its constraints act in its plane) and turns with the sphere like
  a plate. The cloth under the flat face turns with the sphere for about
  a quarter turn, then slips: while the sphere turns four times it turns
  less than once (in examples/cloth.py the cloth next to the sphere
  turns nearly twice, and its folds keep winding tighter). Edges under
  the flat face stretch up to about five times their length while it
  turns and come back when the sphere is lifted. At --resolution 400
  they stretch more than ten times, and some stay stretched after
  the lift; so can some at 200 cells when the sphere is resized while
  it presses. On cloth draped over the sphere (as it starts) the sphere
  pressed down through it turns mostly under the cloth, as in
  examples/cloth.py.
- No bending constraints, unless --bending is given. examples/cloth.py
  has a dihedral family: at its stiffness they act as rigid hinges
  within each iteration, and the drape is what the two iterations leave
  unconverged, a stiff tent at 200 cells and a close drape at 400.
  Without them the 200-cell cloth hangs closer, though still wider than
  at 400 cells. The cost: the softer cloth heaps round a sphere pressed
  down through it, which makes that turn slower and leaves some of the
  cloth inside the sphere (below). With --bending, the cloth is the
  stiff tent again, winds a little more and stretches less in the
  press-and-turn, and stays out of the sphere pressed down through it.
- --resolution N sets the cells along a side of the 6 m cloth: 200 by
  default (examples/cloth.py has 400; so does this file with
  --resolution 400, at two to seven times the frame time, the lift and
  the draped start most). At 200, a frame takes about 12 ms at rest and
  20 to 30 ms in the press-and-turn, under the 1/30 s it simulates; a
  fast pull or turn, or the lift, can take longer. As in
  examples/cloth.py every frame simulates 1/30 s however long it took:
  the cloth moves slower than real time when frames take longer, and
  faster when the display shows them sooner.
- A vertex inside the sphere goes out by the nearest face. Cloth that
  cannot get out of the sphere's way (pinned between it and the ground,
  or heaped) stays inside it until it can: the contact step wins over
  the sphere. Pressed down through the draped cloth, the sphere holds a
  few hundred vertices inside it at 200 cells (a few thousand at 400),
  up to a few centimetres deep, until it is lifted (none with --bending).
- The sphere's move, turn and growth of a frame are spread over its
  sub-steps, and every sub-step of a frame is simulated.
- A grabbed vertex goes toward the pointer over the sub-steps of the
  frame through the contact step: it lags where cloth is in its way.

Keyboard Controls
-----------------
    P               Pause / resume the simulation
    Space / Right   Advance one simulation step (works while paused)
    S               Cycle step granularity:
                      Frame step -> Sub-step -> Contact step -> Frame step
                    (each step, also a partial one, ends with the contact
                    step)
    R               Reset the cloth to its initial state
    C               Toggle the particle contacts (the cushion between
                    layers; the cloth never crosses itself either way)
    W               Toggle wireframe rendering
    F               Toggle back-face culling (shows front/back in different colors)
    Ctrl+A          Select all anchors
    Delete / Bksp   Remove selected anchors

Mouse Controls
--------------
    Left drag on cloth      Grab and drag a cloth particle
    Left drag elsewhere     Orbit the camera
    Right drag              Track (pan) the camera
    Scroll wheel            Dolly (zoom) the camera
    Ctrl + release          Lock the dragged particle as a persistent anchor
    Click (no drag)         Toggle anchor selection

Touchscreen Controls
--------------------
    1 finger on cloth       Grab and drag a cloth particle
    1 finger elsewhere      Orbit the camera (trackball)
    2-3 fingers             Track, dolly, and rotate the camera
    4 fingers               Translate the sphere
    5+ fingers              Rotate and resize the sphere

Trackpad Controls
-----------------
    2 fingers               Orbit, dolly, and rotate the camera
    3 fingers               Track, dolly, and rotate the camera
    4 fingers               Translate the sphere
    5+ fingers              Rotate and resize the sphere
"""


import argparse
import ctypes
import glob
import os
import math
import stat
import sys
import time

import numpy as np
import warp as wp

from dataclasses import dataclass, field
from enum import auto, Flag
from typing import Callable, Generic, Optional, Self, TypeVar

from contextlib import ExitStack
from pathlib import Path
from threading import Thread

from libevdev import Device, EV_ABS, EV_KEY, EV_REL, INPUT_PROP_DIRECT, INPUT_PROP_POINTER

import shaderbang.input
from shaderbang.inotify import INotify, IN_CREATE, IN_ATTRIB
from shaderbang.input import Input, TouchSlot
from shaderbang.gesture import homothety_and_rotation
from shaderbang import options, run

from OpenGL import setPlatform
setPlatform("egl")

from OpenGL.GL import *
from OpenGL.GLU import *

# The contact step of the NeDO port (examples/nedo_warp)
from nedo_warp import dat
from nedo_warp.broadphase import Broadphase
from nedo_warp.geometry import separation_eps
from nedo_warp.model import ClothModel


parser = argparse.ArgumentParser(description="Run cloth simulation")
parser.add_argument("-D", "--device", metavar="DEVICE", type=Path,
                    help="the DRM device")
parser.add_argument("-C", "--connector", metavar="CONNECTOR", type=int,
                    help="the DRM connector")
parser.add_argument("--mode", metavar="MODE", type=str,
                    help="the name of the video mode, e.g., 1920x1080")
parser.add_argument("--refresh", metavar="FREQ", type=int,
                    help="the vertical refresh rate in Hz")
parser.add_argument("--async-page-flip", action=argparse.BooleanOptionalAction,
                    help="use async page flipping")
parser.add_argument("--atomic-drm-mode", action=argparse.BooleanOptionalAction,
                    help="use atomic mode setting")
parser.add_argument("--triple-buffer", action=argparse.BooleanOptionalAction,
                    help="use triple buffering (render the next frame while the page flip is pending)")
parser.add_argument("-n", "--frames", metavar="N", type=int,
                    help="run for N frames and exit")
parser.add_argument("--resolution", metavar="N", type=int, default=200,
                    help="cells along a side of the cloth, 6 m / N each; an odd N gets one more "
                         "(default: 200; 400 is examples/cloth.py's, at two to seven times the frame time)")
parser.add_argument("--bending", action="store_true",
                    help="add the bending constraints of examples/cloth.py: a stiffer cloth, a tent at 200 cells")
if __name__ == "__main__":
    args = parser.parse_args()
    if args.resolution < 2:
        parser.error("--resolution must be at least 2")

gravity = wp.vec3(0.0, -9.80665, 0.0)

thickness = 0.001
maxVelocity = 1e2

numIterations = 2
numSubsteps = 60
timeStep = 1.0 / 30.0
# The dihedral bending constraints of examples/cloth.py (--bending). Off: that family (ke 1e5) is far stiffer than
# cloth and acts as a rigid hinge within each iteration; its drape comes from the two iterations not converging,
# which reach twice as far in metres at 200 cells as at 400 (a stiff tent at 200). The skip-one constraints stay.
bending = __name__ == "__main__" and args.bending
epsilon = sys.float_info.epsilon

# The particle contacts (the cushion between layers) act within 2 x particleRadius, 0.3 grid spacings:
# 4.5 mm at 400 cells as in examples/cloth.py (Cloth.__init__ sets it from the spacing).
particleRadiusPerSpacing = 0.3
particleFriction = 0.2

# The sphere is cut flat at this height: its solid is the part of it at or above sphereCut, above cloth lying free
# on the ground (at `thickness`), so that its round face does not catch that cloth. Its flat face keeps the cloth
# under it a thickness below the face (sphere_shell), and the ground holds that cloth at y = 0, one thickness below
# cloth lying free (integrate).
sphereCut = 2.0 * thickness
sphereFriction = 0.4
# How hard the sphere squeezes the cloth pressed under its flat face [1/s^2]: the sphere's grip of a pressed
# vertex removes up to sphereFriction x sphereSqueeze dt^2 x (how far the uncut sphere would reach below the flat
# face there) of its slip in a sub-step. A chosen value: at 60 sub-steps, a twentieth of the full depth.
sphereSqueeze = 1800.0 * 1800.0 / 20.0
groundFriction = 0.65

# The contact step (examples/nedo_warp): pairs are searched within the query radius (set in Cloth._attach), and a
# vertex goes at most gamma x radius / 2 from where it was at the last search. Each sub-step reaches its proposal
# in at most contactHops projections, with a search between two whenever a vertex reached that distance.
contactGamma = 0.85
contactHops = 3

# The camera's near clipping plane [m] (Camera.init), where a pointer's ray starts (ray_from_screen): nothing
# nearer the eye is drawn, nor picked. The depth buffer's 24 bits resolve about distance^2 / (nearPlane x 2^24):
# 0.015 mm at 5 m, ten times finer than with examples/cloth.py's 0.01 (examples/cloth_nedo.py's value and reason).
# Layers that the contact step holds closer than that (where more than two layers are stacked in the 1 mm under the
# sphere's flat face) still show through each other.
nearPlane = 0.1

wp.init()
wp.set_device("cuda")


class State(Flag):
    RUN = auto()
    STEP = auto()
    FRAME_STEP = auto()
    SMALL_STEP = auto()
    CONTACT_STEP = auto()
    SOLVER_STEP = auto()
    SELF_COLLISION = auto()
    CULL_FACE = auto()
    WIREFRAME = auto()


STEPS = State.FRAME_STEP | State.SMALL_STEP | State.CONTACT_STEP | State.SOLVER_STEP

state = State.RUN | State.FRAME_STEP | State.SELF_COLLISION | State.WIREFRAME


class AnchorFlag(Flag):
    ACTIVE = auto()
    SELECTED = auto()
    LOCKED = auto()

@dataclass
class Particle:
    id: int
    screen: wp.vec2
    mass: float
    depth: float
    flags = AnchorFlag.ACTIVE
    origin: wp.vec2 = field(init=False)
    time: float = field(init=False)

    def drag(self) -> Self:
        self.origin = wp.vec2(self.screen)
        self.time = time.time()
        return self

    def click(self) -> bool:
        return wp.length(self.screen - self.origin) < 1.0 and time.time() - self.time < 0.5

    def drop(self):
        self.flags &= ~(AnchorFlag.ACTIVE | AnchorFlag.LOCKED)

@wp.struct
class MeshQueryRay:
    hit: bool
    face: wp.int32
    dist: wp.float32


@wp.struct
class Ball:
    """The sphere over one frame, as the sub-steps see it: it moves, grows and turns by an equal share of the
    frame's change in each of the `steps` sub-steps (the sub-step index is a device counter)."""
    center: wp.vec3   # at the start of the frame
    dc: wp.vec3       # move over the frame
    radius: float     # at the start of the frame
    dr: float         # growth over the frame
    dq: wp.quat       # turn over one sub-step
    steps: wp.int32   # sub-steps the frame's change is spread over


@wp.func
def ball_center(ball: Ball, k: wp.int32):
    return ball.center + ball.dc * (float(k) / float(ball.steps))


@wp.func
def ball_radius(ball: Ball, k: wp.int32):
    return ball.radius + ball.dr * (float(k) / float(ball.steps))


@wp.func
def pressed_depth(p: wp.vec3, center: wp.vec3, radius: float):
    """How far the uncut sphere (grown by `thickness`) would reach below its flat face at the vertical through p,
    when the sphere presses p down: p is inside the uncut sphere and either under the flat face or inside the
    solid nearer to the flat face than to the round face. Else -1."""
    r = radius + thickness
    off = p - center
    l2 = wp.dot(off, off)
    if l2 >= r * r:
        return -1.0
    if p[1] >= sphereCut and p[1] - sphereCut >= r - wp.sqrt(l2):
        return -1.0
    across = off[0] * off[0] + off[2] * off[2]
    depth = sphereCut - (center[1] - wp.sqrt(wp.max(r * r - across, 0.0)))
    if depth <= 0.0:
        return -1.0
    return depth


class Cloth(Input):

    def __init__(self, y_offset, num_x, num_y, spacing):
        super().__init__("cloth")

        self.spacing = spacing
        self.particleRadius = particleRadiusPerSpacing * spacing
        self.anchors: list[Particle] = []
        self._quad = None

        if num_x % 2 == 1:
            num_x = num_x + 1
        if num_y % 2 == 1:
            num_y = num_y + 1

        self.numParticles = (num_x + 1) * (num_y + 1)
        pos = np.zeros((self.numParticles, 3))
        inv_mass = np.zeros(self.numParticles)

        for xi in range(num_x + 1):
            for yi in range(num_y + 1):
                i = xi * (num_y + 1) + yi
                pos[i, 0] = (-num_x * 0.5 + xi) * spacing
                pos[i, 1] = y_offset
                pos[i, 2] = (-num_y * 0.5 + yi) * spacing
                inv_mass[i] = 1.0

        # distance constraints
        one_x = lambda xi, yi: (xi * (num_y + 1) + yi, (xi + 1) * (num_y + 1) + yi)
        one_y = lambda xi, yi: (xi * (num_y + 1) + yi, xi * (num_y + 1) + yi + 1)
        two_x = lambda xi, yi: (xi * (num_y + 1) + yi, (xi + 2) * (num_y + 1) + yi)
        two_y = lambda xi, yi: (xi * (num_y + 1) + yi, xi * (num_y + 1) + yi + 2)
        cross = lambda xi, yi: [(xi * (num_y + 1) + yi, (xi + 1) * (num_y + 1) + yi + 1),
                                ((xi + 1) * (num_y + 1) + yi, xi * (num_y + 1) + yi + 1)]

        self.distConstraints = DistConstraints(
            Constraint(
                (range(num_x + 1), range(0, num_y, 2), one_y),
                (range(num_x + 1), range(1, num_y, 2), one_y),
                (range(0, num_x, 2), range(num_y + 1), one_x),
                (range(1, num_x, 2), range(num_y + 1), one_x),
                parallel=False,
                ke=1.0e9,
                kd=10.0,
            ),
            Constraint(
                (range(0, num_x, 2), range(0, num_y, 2), cross),
                (range(0, num_x, 2), range(1, num_y, 2), cross),
                (range(1, num_x, 2), range(0, num_y, 2), cross),
                (range(1, num_x, 2), range(1, num_y, 2), cross),
                parallel=False,
                ke=1.0e7,
                kd=10.0,
            ),
            Constraint(
                (range(num_x + 1), range(0, num_y - 1, 3), two_y),
                (range(num_x + 1), range(1, num_y - 1, 3), two_y),
                (range(num_x + 1), range(2, num_y - 1, 3), two_y),
                (range(0, num_x - 1, 3), range(num_y + 1), two_x),
                (range(1, num_x - 1, 3), range(num_y + 1), two_x),
                (range(2, num_x - 1, 3), range(num_y + 1), two_x),
                parallel=True,
                relaxation=0.6,
                ke=1.0e7,
                kd=10.0,
            ),
        )

        self.constraints = Constraints.Chain(self.distConstraints)
        self.bendConstraints = None
        if bending:  # examples/cloth.py's dihedral family
            square = lambda xi, yi: (xi * (num_y + 1) + yi + 1, (xi + 1) * (num_y + 1) + yi,
                                     xi * (num_y + 1) + yi, (xi + 1) * (num_y + 1) + yi + 1)
            diam_x = lambda xi, yi: (xi * (num_y + 1) + yi, (xi + 2) * (num_y + 1) + yi + 1,
                                     (xi + 1) * (num_y + 1) + yi, (xi + 1) * (num_y + 1) + yi + 1)
            diam_y = lambda xi, yi: (xi * (num_y + 1) + yi, (xi + 1) * (num_y + 1) + yi + 2,
                                     (xi + 1) * (num_y + 1) + yi + 1, xi * (num_y + 1) + yi + 1)

            self.bendConstraints = BendConstraints(
                Constraint(
                    (range(num_x), range(num_y), square),
                    (range(num_x), range(num_y - 1), diam_y),
                    (range(num_x - 1), range(num_y), diam_x),
                    parallel=True,
                    relaxation=0.6,
                    ke=1.0e5,
                    kd=10.0,
                ),
            )
            self.constraints = Constraints.Chain(self.distConstraints, self.bendConstraints)

        # triangles
        self.numTris = 2 * num_x * num_y
        self.triDist = wp.zeros(self.numTris, dtype=float)
        self.hostTriIds = np.zeros((self.numTris, 3), dtype=np.int32)

        i = 0
        for xi in range(num_x):
            for yi in range(num_y):
                id0 = xi * (num_y + 1) + yi
                id1 = (xi + 1) * (num_y + 1) + yi
                id2 = (xi + 1) * (num_y + 1) + yi + 1
                id3 = xi * (num_y + 1) + yi + 1
                self.hostTriIds[i, 0] = id0
                self.hostTriIds[i, 1] = id1
                self.hostTriIds[i, 2] = id2
                i += 1
                self.hostTriIds[i, 0] = id0
                self.hostTriIds[i, 1] = id2
                self.hostTriIds[i, 2] = id3
                i += 1

        # self.pos: the cloth, as the contact step leaves it at the end of every sub-step (it is drawn).
        # self.prevPos: self.pos at the start of the sub-step. self.proposal: where everything but the contact
        # step would move the vertices in the sub-step (the constraints work on it).
        self.prevPos = wp.array(pos, dtype=wp.vec3)
        self.restPos = wp.clone(self.prevPos)
        self.proposal = wp.clone(self.prevPos)
        self.invMass = wp.array(inv_mass, dtype=float)
        self.vel = wp.zeros_like(self.restPos)
        self.deltas = wp.zeros_like(self.restPos)
        self.target = wp.clone(self.prevPos)  # where each held vertex goes by the end of the frame

        self.hostInvMass = wp.array(inv_mass, dtype=float, device="cpu", copy=False, pinned=True)
        self.hostPos = wp.array(pos, dtype=wp.vec3, device="cpu", copy=False, pinned=True)
        self.hostTarget = wp.array(pos, dtype=wp.vec3, device="cpu", pinned=True)
        self.hostTriDist = wp.zeros(self.numTris, dtype=float, device="cpu", pinned=True)

        # The sphere of the frame, and the index of the sub-step in the frame
        self.balls = wp.zeros(1, dtype=Ball)
        self.stepIndex = wp.zeros(1, dtype=wp.int32)

        # The contact step (made by _attach)
        self.model = None
        self.broadphase = None
        self.retired = []  # replaced arrays, kept alive

        self.pos = None
        self.pos_gl_buffer = GLuint()
        self.normals = None
        self.normals_gl_buffer = GLuint()
        self.triIds = None
        self.triIds_gl_buffer = GLuint()
        self.gl_buffers = []

        self.grid = wp.HashGrid(128, 128, 128)
        self.mesh = None

        print(str(self.numParticles) + " particles created")
        print(str(self.numTris) + " triangles created")
        print(str(self.distConstraints.count) + " distance constraints created")

    @staticmethod
    @wp.kernel
    def rest_distances(
            pos: wp.array(dtype=wp.vec3),
            const_ids: wp.array2d(dtype=wp.int32),
            rest_lengths: wp.array(dtype=float)):
        tid = wp.tid()
        p0 = pos[const_ids[tid, 0]]
        p1 = pos[const_ids[tid, 1]]
        rest_lengths[tid] = wp.length(p1 - p0)

    @staticmethod
    @wp.kernel
    def add_normals(
            pos: wp.array(dtype=wp.vec3),
            tri_ids: wp.array2d(dtype=wp.int32),
            normals: wp.array(dtype=wp.vec3)):
        tid = wp.tid()
        id0 = tri_ids[tid, 0]
        id1 = tri_ids[tid, 1]
        id2 = tri_ids[tid, 2]
        normal = wp.cross(pos[id1] - pos[id0], pos[id2] - pos[id0])
        wp.atomic_add(normals, id0, normal)
        wp.atomic_add(normals, id1, normal)
        wp.atomic_add(normals, id2, normal)

    @staticmethod
    @wp.kernel
    def normalize_normals(normals: wp.array(dtype=wp.vec3)):
        tid = wp.tid()
        normals[tid] = wp.normalize(normals[tid])

    @staticmethod
    @wp.func
    def swept_sphere_ccd(pos: wp.vec3,
                         vel: wp.vec3,
                         center: wp.vec3,
                         radius: float,
                         dc: wp.vec3,
                         dr: float,
                         dt: float):
        s = center - pos
        vc = dc / dt
        vr = dr / dt
        v = vc - vel

        c = wp.dot(s, s) - radius * radius
        if c < 0.0:
            # The particle is inside the sphere
            return False, wp.vec3()
        a = wp.dot(v, v) - vr * vr
        if wp.abs(a) < epsilon:
            # The particle is not moving relative to the sphere
            return False, wp.vec3()
        b = wp.dot(v, s) - radius * vr
        if b > 0.0:
            # The particle is not moving towards the sphere
            return False, wp.vec3()
        d = b * b - a * c
        if d < 0.0:
            # The particle segment does not intersect the sphere
            return False, wp.vec3()
        t = (-b - wp.sqrt(d)) / a
        if t >= dt:
            # The particle segment does not intersect the sphere
            return False, wp.vec3()

        p = pos + t * vel
        o = center + t * vc
        r = p - o
        lc = wp.length(dc)
        if lc < epsilon:
            n = wp.normalize(r)
            if dr >= 0.0:
                return True, o + (radius + dr) * n
            return True, p

        nz = dc / lc
        z = wp.dot(r, nz)
        if z <= 0.0:
            n = wp.normalize(r)
            if dr >= 0.0:
                return True, o + (radius + dr) * n
            return True, p

        nx = wp.cross(r, nz)
        nx = wp.normalize(nx)
        ny = wp.cross(nz, nx)

        dl = (dt - t) * lc / dt
        radius += dr
        z *= (radius + dl) / radius
        if z <= dl:
            y = radius
        else:
            dz = z - dl
            y = wp.sqrt(wp.max(0.0, radius * radius - dz * dz))
        return True, o + y * ny + z * nz

    @staticmethod
    @wp.kernel
    def integrate(
            dt: float,
            inv_mass: wp.array(dtype=float),
            pos: wp.array(dtype=wp.vec3),
            prev_pos: wp.array(dtype=wp.vec3),
            proposal: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3),
            target: wp.array(dtype=wp.vec3),
            balls: wp.array(dtype=Ball),
            step_index: wp.array(dtype=wp.int32)):
        # Reads pos, writes prev_pos (the sub-step's start) and the proposal: pos itself is only ever moved by the
        # contact step.
        tid = wp.tid()

        x = pos[tid]
        prev_pos[tid] = x
        ball = balls[0]
        k = step_index[0]

        if inv_mass[tid] == 0.0:
            # A held vertex goes toward its target, the way left shared out over the sub-steps left
            left = wp.max(ball.steps - k, 1)
            proposal[tid] = x + (target[tid] - x) / float(left)
            return

        center = ball_center(ball, k)
        radius = ball_radius(ball, k)
        dc = ball_center(ball, k + 1) - center
        dr = ball_radius(ball, k + 1) - radius
        dq = ball.dq

        # The sphere's move over the sub-step carries the vertices it sweeps (the snow plough), but not where its
        # solid is cut away: no vertex in the room under its flat face is swept
        p = x
        if x[1] >= sphereCut:
            hit, c = Cloth.swept_sphere_ccd(x, vel[tid], center, radius, dc, dr, dt)
            if hit:
                r = c - center - dc
                n = wp.normalize(r)
                c += thickness * n
                p = c

        vp = vel[tid] + gravity * dt
        q = p + vp * dt
        center += dc
        radius += dr

        hit, c = Cloth.swept_sphere_ccd(p, vp, center, radius, wp.vec3(), 0.0, dt)
        on_sphere = False
        floor = thickness
        if pressed_depth(q, center, radius) >= 0.0:
            # Under the sphere's flat face: sphere_shell keeps it below the face and grips it, and the ground holds
            # it at the ground itself (y = 0, the shell's ground), so that it settles a thickness below cloth lying
            # free
            on_sphere = True
            floor = 0.0

        elif hit and c[1] >= sphereCut:
            on_sphere = True
            r = c - center
            n = wp.normalize(r)
            c += thickness * n
            r += thickness * n
            lambda_n = wp.dot(n, q - c)
            delta_n = n * lambda_n
            vs = (wp.quat_rotate(dq, r) - r) / dt
            # v = vp - vs
            v = (c - p) / dt - vs
            vt = v - wp.dot(n, v) * n
            mu = sphereFriction
            lambda_f = wp.max(mu * lambda_n, -wp.length(vt) * dt)
            delta_f = wp.normalize(vt) * lambda_f
            q += (delta_f - delta_n) * 1.0

        if q[1] < floor:
            # The ground holds every vertex up; its friction acts on those the sphere does not touch (in
            # examples/cloth.py a vertex the sphere hits ignores the ground)
            n = Ground.NORMAL
            lambda_n = q[1] - floor
            delta_n = n * lambda_n
            vt = vp - wp.dot(n, vp) * n
            mu = groundFriction
            if on_sphere:
                mu = 0.0
            lambda_f = wp.max(mu * lambda_n, -wp.length(vt) * dt)
            delta_f = wp.normalize(vt) * lambda_f
            q += (delta_f - delta_n) * 1.0

        proposal[tid] = q

    @staticmethod
    @wp.kernel
    def particle_particle_contacts(
            dt: float,
            grid: wp.uint64,
            particle_radius: float,
            inv_mass: wp.array(dtype=float),
            pos: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3),
            deltas: wp.array(dtype=wp.vec3),
    ):
        tid, _ = wp.tid()

        # order threads by cell
        i = wp.hash_grid_point_id(grid, tid)
        p = pos[i]
        v = vel[i]
        w1 = inv_mass[i]

        if w1 == 0.0:
            return

        particleRadius = particle_radius
        cohesion = particleRadius / 1000.0
        query = wp.hash_grid_query(grid, p, 2.0 * particleRadius + cohesion)
        index = wp.int32(0)
        delta = wp.vec3(0.0)

        while wp.hash_grid_query_next(query, index):
            if inv_mass[index] == 0.0 or index == i:
                continue

            n = p - pos[index]
            d = wp.length(n)
            c = d - 2.0 * particleRadius
            w2 = inv_mass[index]
            w = w1 + w2

            if c > cohesion or w == 0.0 or d < epsilon:
                continue

            n = n / d
            lambda_n = c
            delta_n = n * lambda_n
            vr = v - vel[index]
            vn = wp.dot(n, vr)
            vt = vr - n * vn

            mu = particleFriction
            lambda_f = wp.max(mu * lambda_n, -wp.length(vt) * dt)
            delta_f = wp.normalize(vt) * lambda_f
            delta += (delta_f - delta_n) / w

        wp.atomic_add(deltas, i, delta * w1)

    @staticmethod
    @wp.kernel
    # copied from https://github.com/newton-physics/newton/blob/main/newton/_src/solvers/xpbd/kernels.py
    def distance_constraints(
            dt: float,
            ke: float,
            kd: float,
            relaxation: float,
            offset: wp.int32,
            pos: wp.array(dtype=wp.vec3),
            prev_pos: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            indices: wp.array2d(dtype=int),
            rest_lengths: wp.array(dtype=float),
            lambdas: wp.array(dtype=float),
            deltas: wp.array(dtype=wp.vec3),
    ):
        tid = offset + wp.tid()

        i = indices[tid, 0]
        j = indices[tid, 1]

        rest = rest_lengths[tid]

        xi = pos[i]
        xj = pos[j]

        pi = prev_pos[i]
        pj = prev_pos[j]

        xij = xi - xj
        vij = pi - pj

        l = wp.length(xij)
        if l < epsilon:
            return

        n = xij / l

        c = l - rest
        grad_c_xi = n
        grad_c_xj = -1.0 * n

        wi = inv_mass[i]
        wj = inv_mass[j]

        denom = wi + wj
        if denom == 0.0:
            return

        alpha = 1.0 / (ke * dt * dt)
        gamma = kd / (ke * dt)

        grad_c_dot_v = wp.dot(grad_c_xi, vij)
        dlambda = -1.0 * (c + alpha * lambdas[tid] + gamma * grad_c_dot_v) / ((1.0 + gamma) * denom + alpha)

        dxi = wi * dlambda * grad_c_xi
        dxj = wj * dlambda * grad_c_xj

        lambdas[tid] = lambdas[tid] + dlambda

        wp.atomic_add(deltas, i, dxi * relaxation)
        wp.atomic_add(deltas, j, dxj * relaxation)

    @staticmethod
    @wp.kernel
    # copied from https://github.com/newton-physics/newton/blob/main/newton/_src/solvers/xpbd/kernels.py
    def bending_constraints(
            dt: float,
            ke: float,
            kd: float,
            relaxation: float,
            offset: wp.int32,
            pos: wp.array(dtype=wp.vec3),
            prev_pos: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            indices: wp.array2d(dtype=int),
            rest_angles: wp.array(dtype=float),
            lambdas: wp.array(dtype=float),
            deltas: wp.array(dtype=wp.vec3),
    ):
        tid = offset + wp.tid()

        # The edge lies between the particles indexed by 'k' and 'l',
        # and the two connected triangles with counter-clockwise winding: (i, k, l), (j, l, k).
        i = indices[tid, 0]
        j = indices[tid, 1]
        k = indices[tid, 2]
        l = indices[tid, 3]

        rest_angle = rest_angles[tid]

        x1 = pos[i]
        x2 = pos[j]
        x3 = pos[k]
        x4 = pos[l]

        p1 = prev_pos[i]
        p2 = prev_pos[j]
        p3 = prev_pos[k]
        p4 = prev_pos[l]

        w1 = inv_mass[i]
        w2 = inv_mass[j]
        w3 = inv_mass[k]
        w4 = inv_mass[l]

        n1 = wp.cross(x3 - x1, x4 - x1)  # normal to face 1
        n2 = wp.cross(x4 - x2, x3 - x2)  # normal to face 2

        n1_length = wp.length(n1)
        n2_length = wp.length(n2)

        if n1_length < epsilon or n2_length < epsilon:
            return

        n1 /= n1_length
        n2 /= n2_length

        cos_theta = wp.dot(n1, n2)

        e = x4 - x3
        e_hat = wp.normalize(e)
        e_length = wp.length(e)

        derivative_flip = wp.sign(wp.dot(wp.cross(n1, n2), e))
        derivative_flip *= -1.0
        angle = wp.acos(cos_theta)

        grad_x1 = n1 * e_length * derivative_flip
        grad_x2 = n2 * e_length * derivative_flip
        grad_x3 = (n1 * wp.dot(x1 - x4, e_hat) + n2 * wp.dot(x2 - x4, e_hat)) * derivative_flip
        grad_x4 = (n1 * wp.dot(x3 - x1, e_hat) + n2 * wp.dot(x3 - x2, e_hat)) * derivative_flip
        c = angle - rest_angle
        denominator = (
                w1 * wp.length_sq(grad_x1)
                + w2 * wp.length_sq(grad_x2)
                + w3 * wp.length_sq(grad_x3)
                + w4 * wp.length_sq(grad_x4)
        )

        if denominator <= epsilon:
            return

        alpha = 1.0 / (ke * dt * dt)
        gamma = kd / (ke * dt)

        grad_dot_v = wp.dot(grad_x1, p1) + wp.dot(grad_x2, p2) + wp.dot(grad_x3, p3) + wp.dot(grad_x4, p4)
        dlambda = -1.0 * (c + alpha * lambdas[tid] + gamma * grad_dot_v) / ((1.0 + gamma) * denominator + alpha)

        delta0 = w1 * dlambda * grad_x1
        delta1 = w2 * dlambda * grad_x2
        delta2 = w3 * dlambda * grad_x3
        delta3 = w4 * dlambda * grad_x4

        lambdas[tid] = lambdas[tid] + dlambda

        wp.atomic_add(deltas, i, delta0 * relaxation)
        wp.atomic_add(deltas, j, delta1 * relaxation)
        wp.atomic_add(deltas, k, delta2 * relaxation)
        wp.atomic_add(deltas, l, delta3 * relaxation)

    @staticmethod
    @wp.kernel
    def add_deltas(
            pos: wp.array(dtype=wp.vec3),
            deltas: wp.array(dtype=wp.vec3)):
        tid = wp.tid()
        pos[tid] += deltas[tid]

    @staticmethod
    @wp.kernel
    def sphere_shell(
            inv_mass: wp.array(dtype=float),
            pos: wp.array(dtype=wp.vec3),
            proposal: wp.array(dtype=wp.vec3),
            balls: wp.array(dtype=Ball),
            step_index: wp.array(dtype=wp.int32),
            squeeze: float):
        # The sphere's last word on the proposal, after the constraints (in examples/cloth.py, update_velocity
        # moved the positions after the velocity): a vertex inside its solid goes out by the nearest face, and a
        # vertex pressed between the flat face and the ground is gripped.
        tid = wp.tid()
        if inv_mass[tid] == 0.0:
            return

        ball = balls[0]
        k = step_index[0]
        start = ball_center(ball, k)
        center = ball_center(ball, k + 1)
        radius = ball_radius(ball, k + 1)
        x = pos[tid]  # where the vertex is: the slip is its move from there (in the Solver step, too)
        q = proposal[tid]

        depth = pressed_depth(q, center, radius)
        if depth < 0.0:
            # A vertex inside the solid, nearer to its round face than to its flat face, goes out to the nearest
            # point of the round face (examples/cloth.py put a vertex that entered the sphere over the sub-step
            # back where it entered, and left one already inside where it was)
            off = q - center
            r = radius + thickness
            l = wp.length(off)
            if q[1] >= sphereCut and l < r and l > 0.0:
                q = center + off * (r / l)
        else:
            # Under the flat face, or inside the solid nearer to the flat face: the vertex goes below the face
            # grown by the thickness (as the round face, above), down to one thickness above the ground: one layer
            # settles on the ground (integrate), a thickness below cloth lying free, and that step at the rim of
            # the face is where a sheet lying flat starts to fold; layers stacked under the face keep the room
            # between the ground and the face that the particle contacts give them (pressed all to the ground, they
            # lay micrometres apart, where the contact step stops nearly every move, and edges stayed stretched)
            q[1] = wp.min(q[1], sphereCut - thickness)
            # The sphere grips the pressed vertex with its friction times its pressing correction (`squeeze`
            # times how far the uncut sphere would reach below the flat face here), and takes it along with the
            # motion of its flat face over the sub-step (move and turn) within that grip. The ground's friction
            # does not act on it (with it, measured: the ground's 0.65 beats the sphere's 0.4 and the pressed
            # cloth does not turn at all)
            arm = wp.vec3(q[0], sphereCut, q[2]) - start
            us = center - start + wp.quat_rotate(ball.dq, arm) - arm
            slip = (q - x) - us
            vt = wp.vec3(slip[0], 0.0, slip[2])
            load = depth * squeeze
            lambda_f = wp.max(-sphereFriction * load, -wp.length(vt))
            q += wp.normalize(vt) * lambda_f
        # and the ground the last word: no vertex is sent under it
        q[1] = wp.max(q[1], 0.0)
        proposal[tid] = q

    @staticmethod
    @wp.kernel
    def update_velocity(
            dt: float,
            inv_mass: wp.array(dtype=float),
            pos: wp.array(dtype=wp.vec3),
            prev_pos: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3),
            step_index: wp.array(dtype=wp.int32)):
        # The velocity of the move the contact step let the vertex make. A held vertex has none (it is not thrown
        # when it is let go, as in examples/cloth.py).
        tid = wp.tid()

        v = (pos[tid] - prev_pos[tid]) / dt
        mag = wp.length(v)
        if mag > maxVelocity:
            v *= maxVelocity / mag
        if inv_mass[tid] == 0.0:
            v = wp.vec3(0.0)
        vel[tid] = v

        if tid == 0:
            step_index[0] = step_index[0] + 1

    @staticmethod
    @wp.kernel
    def toward_proposal(
            proposal: wp.array(dtype=wp.vec3),
            pos: wp.array(dtype=wp.vec3),
            incomplete: wp.array(dtype=wp.int32),
            slide: wp.array(dtype=wp.vec3),
            close_vt: wp.array(dtype=wp.int32),
            close_ee: wp.array(dtype=wp.int32),
            displacement: wp.array(dtype=wp.vec3),
            fractions: wp.array(dtype=float),
            counters: wp.array(dtype=wp.int32)):
        # The step a projection cuts short: the way left to the proposal. Nothing moves while the pair lists are
        # incomplete (the last search overflowed them): a step is only safe against the pairs that are listed.
        tid = wp.tid()
        x = pos[tid]
        step = proposal[tid] - x
        if incomplete[0] != 0 or not wp.isfinite(step):
            step = wp.vec3(0.0)
        # The contact step cuts a vertex's whole step by one fraction: a vertex that the last projection stopped
        # at the band of a pair (its step went toward the pair) could not even slide along it. Its step toward
        # that pair is replaced by a move of one band away from it, and the rest of its step slides along the pair
        # with the particle contacts' friction (less mu times the push; without it, heaps do not settle)
        n = slide[tid]
        if wp.length(n) >= 0.5 and wp.length_sq(step) > 0.0:
            n = wp.normalize(n)
            lift = separation_eps(wp.max(1.0, wp.max(wp.abs(x))))
            a = wp.dot(step, n)
            if a < lift:
                along = step - a * n
                lambda_f = wp.max(-particleFriction * (lift - a), -wp.length(along))
                step = along + wp.normalize(along) * lambda_f + lift * n
                # and not into the ground (the proposal is above it)
                step[1] = wp.max(step[1], wp.min(-x[1], 0.0))
        slide[tid] = wp.vec3(0.0)
        displacement[tid] = step
        fractions[tid] = 1.0
        if tid == 0:
            counters[0] = counters[0] + 1
            # the lists of the pairs left to float64, which the truncation fills and the guard reads
            close_vt[0] = 0
            close_ee[0] = 0

    @staticmethod
    @wp.func
    def guard_vertex(kind: int, i: int, side: float, n: wp.vec3d, plane: wp.vec3d, rough: wp.vec3, eps: float,
                     origin: wp.array(dtype=wp.vec3), moved: wp.array(dtype=wp.vec3),
                     displacement: wp.array(dtype=wp.vec3), fractions: wp.array(dtype=float),
                     revert: wp.array(dtype=wp.int32), slide: wp.array(dtype=wp.vec3)):
        if kind == dat.PLANE_DOUBLE:
            nn = wp.float64(side) * n
            s0 = wp.dot(nn, dat._double(origin[i]) - plane)
            s1 = wp.dot(nn, dat._double(moved[i]) - plane)
            band = s0 < wp.float64(eps)
            # Its position as written (rounded to float32) is on its side of the plane, and in the band it did
            # not come nearer: else it stays where it was, on its side of every plane of the projection
            back = s1 <= wp.float64(0.0) or (band and s1 < s0)
            if back:
                revert[i] = 1
                fractions[i] = 0.0
            # in the band, the next projection slides it along the pair, a band away (toward_proposal)
            if band and (back or wp.dot(side * rough, displacement[i]) < 0.0):
                wp.atomic_add(slide, i, side * rough)
        elif moved[i][0] != origin[i][0] or moved[i][1] != origin[i][1] or moved[i][2] != origin[i][2]:
            # touching to the rounding of float64: no plane, nothing of the pair moves
            revert[i] = 1
            fractions[i] = 0.0

    @staticmethod
    @wp.func
    def close_pair(entry: int, close_vt: wp.array(dtype=wp.int32), close_ee: wp.array(dtype=wp.int32),
                   faces: wp.array2d(dtype=wp.int32), edges: wp.array2d(dtype=wp.int32),
                   vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                   ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32),
                   origin: wp.array(dtype=wp.vec3), displacement: wp.array(dtype=wp.vec3)):
        # Entry `entry` of the lists of the pairs left to float64, the vertex-triangle pairs first: its vertices
        # (the vertex then the triangle's, or edge a's then edge b's), how many of them are on the side the normal
        # points to, and its float64 plane (as dat.truncate_vt_close and truncate_ee_close)
        nvt = wp.min(close_vt[0], close_vt.shape[0] - 1)
        if entry < nvt:
            pair = close_vt[1 + entry]
            f = vt_face[pair]
            ids = wp.vec4i(vt_vertex[pair], faces[f, 0], faces[f, 1], faces[f, 2])
            kind, rough, point, n, plane, eps = dat.vt_division_plane_close(
                origin[ids[0]], displacement[ids[0]], origin[ids[1]], displacement[ids[1]],
                origin[ids[2]], displacement[ids[2]], origin[ids[3]], displacement[ids[3]])
            return ids, 1, kind, rough, n, plane, eps
        pair = close_ee[1 + entry - nvt]
        ea = ee_first[pair]
        eb = ee_second[pair]
        ids = wp.vec4i(edges[ea, 0], edges[ea, 1], edges[eb, 0], edges[eb, 1])
        kind, rough, point, n, plane, eps = dat.ee_division_plane_close(
            origin[ids[0]], displacement[ids[0]], origin[ids[1]], displacement[ids[1]],
            origin[ids[2]], displacement[ids[2]], origin[ids[3]], displacement[ids[3]])
        return ids, 2, kind, rough, n, plane, eps

    @staticmethod
    @wp.func
    def spread(tid: int, threads: int):
        # The first entry of thread `tid` of a launch of `threads` threads in blocks of 256, one block a
        # multiprocessor: entry e is in block e mod blocks. Numbered in order, the few close pairs of a projection
        # all went to the first block, on one multiprocessor, and waited for its float64 units.
        blocks = threads // 256
        return (tid % 256) * blocks + tid // 256

    @staticmethod
    @wp.kernel
    def truncate_close(origin: wp.array(dtype=wp.vec3), displacement: wp.array(dtype=wp.vec3),
                       faces: wp.array2d(dtype=wp.int32), edges: wp.array2d(dtype=wp.int32),
                       vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                       ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32), gamma: float,
                       close_vt: wp.array(dtype=wp.int32), close_ee: wp.array(dtype=wp.int32), threads: int,
                       fractions: wp.array(dtype=float)):
        # dat.truncate_vt_close and truncate_ee_close in one launch: a float64 plane takes one thread a long
        # time, and the two kernels one after the other waited for both
        entry = Cloth.spread(int(wp.tid()), threads)
        count = wp.min(close_vt[0], close_vt.shape[0] - 1) + wp.min(close_ee[0], close_ee.shape[0] - 1)
        while entry < count:
            ids, first, kind, rough, n, plane, eps = Cloth.close_pair(entry, close_vt, close_ee, faces, edges,
                                                                     vt_vertex, vt_face, ee_first, ee_second,
                                                                     origin, displacement)
            if kind == dat.PLANE_DOUBLE:
                for k in range(4):
                    side = wp.float64(-1.0)
                    if k < first:
                        side = wp.float64(1.0)
                    dat.clip_vertex_exact(ids[k], origin[ids[k]], displacement[ids[k]], side * n, plane, gamma, eps,
                                          fractions)
            entry += threads

    @staticmethod
    @wp.kernel
    def guard(origin: wp.array(dtype=wp.vec3), moved: wp.array(dtype=wp.vec3),
              displacement: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
              edges: wp.array2d(dtype=wp.int32), vt_vertex: wp.array(dtype=wp.int32),
              vt_face: wp.array(dtype=wp.int32), ee_first: wp.array(dtype=wp.int32),
              ee_second: wp.array(dtype=wp.int32), close_vt: wp.array(dtype=wp.int32),
              close_ee: wp.array(dtype=wp.int32), threads: int, fractions: wp.array(dtype=float),
              revert: wp.array(dtype=wp.int32), slide: wp.array(dtype=wp.vec3)):
        # The positions are written in float32, rounded to nearest: a pair a few nanometres apart can round
        # across its plane. The pairs that the truncation decided in float64 (its lists of close pairs) are
        # checked again with their float64 plane, on the positions as written.
        entry = Cloth.spread(int(wp.tid()), threads)
        count = wp.min(close_vt[0], close_vt.shape[0] - 1) + wp.min(close_ee[0], close_ee.shape[0] - 1)
        while entry < count:
            ids, first, kind, rough, n, plane, eps = Cloth.close_pair(entry, close_vt, close_ee, faces, edges,
                                                                     vt_vertex, vt_face, ee_first, ee_second,
                                                                     origin, displacement)
            for k in range(4):
                side = float(-1.0)
                if k < first:
                    side = 1.0
                Cloth.guard_vertex(kind, ids[k], side, n, plane, rough, eps, origin, moved, displacement, fractions,
                                   revert, slide)
            entry += threads

    @staticmethod
    @wp.func
    def listed_pair(entry: int, nvt: int, faces: wp.array2d(dtype=wp.int32), edges: wp.array2d(dtype=wp.int32),
                    vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                    ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32)):
        # Entry `entry` of the pair lists, the nvt vertex-triangle pairs first: its index in its list, its vertices
        # (the vertex then the triangle's, or edge a's then edge b's) and how many are on the first side
        if entry < nvt:
            f = vt_face[entry]
            return entry, wp.vec4i(vt_vertex[entry], faces[f, 0], faces[f, 1], faces[f, 2]), 1
        pair = entry - nvt
        ea = ee_first[pair]
        eb = ee_second[pair]
        return pair, wp.vec4i(edges[ea, 0], edges[ea, 1], edges[eb, 0], edges[eb, 1]), 2

    @staticmethod
    @wp.kernel
    def truncate(origin: wp.array(dtype=wp.vec3), displacement: wp.array(dtype=wp.vec3),
                 faces: wp.array2d(dtype=wp.int32), edges: wp.array2d(dtype=wp.int32),
                 vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                 ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32),
                 pair_counts: wp.array(dtype=wp.int32), gamma: float, threads: int, fractions: wp.array(dtype=float),
                 close_vt: wp.array(dtype=wp.int32), close_ee: wp.array(dtype=wp.int32),
                 marked: wp.array(dtype=wp.vec3)):
        # dat.truncate_vt and dat.truncate_ee (the float32 pass) for both lists in one launch, thread t taking the
        # entries t, t + threads, ... up to the number listed: the same arithmetic, but compiled in this module,
        # which contracts it differently, so the fractions agree with dat's to rounding (as dat.py says of its own
        # layouts), not bit for bit. It also adds up, for each vertex, the planes at whose band it goes toward its
        # pair: commit keeps them for the slide of the vertices that were cut.
        nvt = wp.min(pair_counts[0], vt_vertex.shape[0])
        count = nvt + wp.min(pair_counts[1], ee_first.shape[0])
        entry = int(wp.tid())
        while entry < count:
            pair, ids, first = Cloth.listed_pair(entry, nvt, faces, edges, vt_vertex, vt_face, ee_first, ee_second)
            entry += threads
            p0 = origin[ids[0]]
            p1 = origin[ids[1]]
            p2 = origin[ids[2]]
            p3 = origin[ids[3]]
            d0 = displacement[ids[0]]
            d1 = displacement[ids[1]]
            d2 = displacement[ids[2]]
            d3 = displacement[ids[3]]
            if (wp.length_sq(d0) == 0.0 and wp.length_sq(d1) == 0.0 and wp.length_sq(d2) == 0.0
                    and wp.length_sq(d3) == 0.0):
                continue
            # the swept-box pre-cull: boxes that hold each side during its whole move
            lo_a = p0
            hi_a = p0
            move_a = wp.length_sq(d0)
            lo_b = wp.min(p2, p3)
            hi_b = wp.max(p2, p3)
            move_b = wp.max(wp.length_sq(d2), wp.length_sq(d3))
            if first == 1:
                lo_b = wp.min(p1, lo_b)
                hi_b = wp.max(p1, hi_b)
                move_b = wp.max(wp.length_sq(d1), move_b)
            else:
                lo_a = wp.min(p0, p1)
                hi_a = wp.max(p0, p1)
                move_a = wp.max(move_a, wp.length_sq(d1))
            alo, ahi = dat.expand_box(lo_a, hi_a, wp.sqrt(move_a))
            blo, bhi = dat.expand_box(lo_b, hi_b, wp.sqrt(move_b))
            if dat.boxes_separated(alo, ahi, blo, bhi):
                continue
            kind = int(0)
            n = wp.vec3(0.0)
            plane = wp.vec3(0.0)
            eps = float(0.0)
            if first == 1:
                kind, n, plane, eps = dat.vt_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
            else:
                kind, n, plane, eps = dat.ee_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
            if kind == dat.PLANE_SINGLE:
                for k in range(4):
                    sn = n
                    if k >= first:
                        sn = -n
                    i = ids[k]
                    x = origin[i]
                    d = displacement[i]
                    dat.clip_vertex(i, x, d, sn, plane, gamma, eps, fractions)
                    if wp.dot(sn, x - plane) < 2.0 * eps and wp.dot(sn, d) < 0.0:
                        wp.atomic_add(marked, i, sn)
            elif kind == dat.PLANE_CLOSE:
                if first == 1:
                    slot = 1 + wp.atomic_add(close_vt, 0, 1)
                    if slot < close_vt.shape[0]:
                        close_vt[slot] = pair
                else:
                    slot = 1 + wp.atomic_add(close_ee, 0, 1)
                    if slot < close_ee.shape[0]:
                        close_ee[slot] = pair

    @staticmethod
    @wp.kernel
    def commit(moved: wp.array(dtype=wp.vec3), revert: wp.array(dtype=wp.int32), fractions: wp.array(dtype=float),
               marked: wp.array(dtype=wp.vec3), slide: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3)):
        # The projection's positions, but where the guard sent a vertex back to where it was; and a vertex that was
        # cut keeps the float32 planes at whose band it went toward its pair (the close pairs' are in guard): the
        # next projection slides it along them (toward_proposal)
        tid = wp.tid()
        if revert[tid] != 0:
            revert[tid] = 0
        else:
            pos[tid] = moved[tid]
        if fractions[tid] < 1.0:
            slide[tid] = slide[tid] + marked[tid]
        marked[tid] = wp.vec3(0.0)

    @staticmethod
    @wp.kernel
    def searched(
            refresh: wp.array(dtype=wp.int32),
            counters: wp.array(dtype=wp.int32)):
        refresh[0] = 0
        counters[1] = counters[1] + 1

    @staticmethod
    @wp.kernel
    def cast_ray(origin: wp.vec3,
                 direction: wp.vec3,
                 mesh: wp.uint64,
                 rays: wp.array(dtype=MeshQueryRay)):
        tid = wp.tid()
        query = wp.mesh_query_ray(mesh, origin, direction, 1.0e6)
        rays[tid] = MeshQueryRay(query.result, query.face, dist=query.t)

    def drag_anchor(self, screen_x, screen_y) -> Optional[Particle]:
        origin, direction = ray_from_screen(screen_x, screen_y)

        # Find the closest locked anchor hit by the ray
        near_anchor: Optional[Particle] = None
        min_anchor_dist = None
        host_pos = self.hostPos.numpy()
        for anchor in filter(lambda a: a.flags & AnchorFlag.LOCKED, self.anchors):
            dist = ray_to_sphere(origin, direction, wp.vec3f(host_pos[anchor.id]), 0.08)
            if dist and (not min_anchor_dist or dist[0] < min_anchor_dist):
                min_anchor_dist = dist[0]
                near_anchor = anchor

        # Find the closest triangle hit by the ray
        rays = wp.empty((1,), dtype=MeshQueryRay)
        wp.launch(kernel=Cloth.cast_ray,
                  dim=1,
                  inputs=[origin, direction, self.mesh.id],
                  outputs=[rays])
        rays = rays.numpy()
        hit, tri_id, min_tri_dist = rays[0]
        if not hit and not min_anchor_dist:
            return None

        # Check if with the sphere is hit by the ray before any hit anchor or triangle
        dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius)
        if dist and (not near_anchor or dist[0] < min_anchor_dist) and (not hit or dist[0] < min_tri_dist):
            return None

        # Check if the hit locked anchor is closer than the hit triangle
        if near_anchor and (not hit or min_anchor_dist <= min_tri_dist):
            near_anchor.flags |= AnchorFlag.ACTIVE
            near_anchor.depth = min_anchor_dist
            near_anchor.screen = wp.vec2(screen_x, screen_y)
            return near_anchor.drag()

        # Otherwise return a new anchor for the triangle
        particle_id = self.hostTriIds[tri_id, 0].item()
        inv_mass = self.hostInvMass.numpy()
        anchor = Particle(id=particle_id,
                          screen=wp.vec2(screen_x, screen_y),
                          mass=inv_mass[particle_id].item(),
                          depth=min_tri_dist)

        self.anchors.append(anchor)
        return anchor.drag()

    def update_anchors(self):
        # The held vertices' targets for the end of the frame: the sub-steps take each held vertex toward its
        # target through the contact step (it lags where cloth is in its way), instead of placing it there.
        inv_mass = self.hostInvMass.numpy()
        pos = self.hostPos.numpy()
        target = self.hostTarget.numpy()

        for particle in self.anchors:
            if not particle.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED):
                inv_mass[particle.id] = particle.mass
                continue

            if not particle.flags & AnchorFlag.ACTIVE:
                # A locked vertex stays where it is, pushed out of the sphere's round face
                target[particle.id] = pos[particle.id]
                center = sphere.center + sphere.dc
                r = wp.vec3f(pos[particle.id]) - center
                d = wp.length(r) - (sphere.radius + sphere.dr) - thickness - self.particleRadius
                if d < 0 and pos[particle.id][1] >= sphereCut and wp.length(r) > 0.0:
                    p = wp.vec3f(pos[particle.id]) - d * wp.normalize(r)
                    p[1] = max(p[1], 0.0)
                    target[particle.id] = p
                continue

            inv_mass[particle.id] = 0.0
            screen_x, screen_y = particle.screen
            origin, direction = ray_from_screen(screen_x, screen_y)

            # Check intersection with the sphere
            dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius + thickness)
            if dist:
                mid = (dist[0] + dist[1]) / 2.0
                if mid < particle.depth < dist[1]:
                    particle.depth = dist[1]
                elif dist[0] < particle.depth < mid:
                    particle.depth = dist[0]

            # Check intersection with the ground
            d = wp.dot(Ground.NORMAL, direction)
            if wp.abs(d) > 1e-3:
                depth = -wp.dot(Ground.NORMAL, origin) / d
                if camera.pos[1] >= 0.0 and 0.5 < depth < particle.depth:
                    particle.depth = depth
                elif (camera.pos[1] < 0.0
                      and wp.abs(pos[particle.id][1]) <= 2.0 * thickness
                      and depth > particle.depth):
                    particle.depth = depth

            target[particle.id] = origin + direction * particle.depth

        self.anchors[:] = [anchor for anchor in self.anchors if anchor.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)]

    def upload_ball(self, steps):
        # The sphere's change of the frame, spread over `steps` sub-steps: its turn as `steps` equal turns
        q = np.array([sphere.dq[0], sphere.dq[1], sphere.dq[2], sphere.dq[3]], dtype=np.float64)
        if q[3] < 0.0:
            q = -q
        s = float(np.linalg.norm(q[:3]))
        angle = 2.0 * math.atan2(s, q[3])
        axis = wp.vec3(*(q[:3] / s)) if s > 0.0 else wp.vec3(0.0, 1.0, 0.0)
        ball = Ball()
        ball.center = sphere.center
        ball.dc = sphere.dc
        ball.radius = sphere.radius
        ball.dr = sphere.dr
        ball.dq = wp.quat_from_axis_angle(axis, angle / steps)
        ball.steps = steps
        wp.copy(self.balls, wp.array([ball], dtype=Ball, device="cpu"))

    def simulate(self, steps=numSubsteps, iterations=numIterations, integrate=True, self_collision=True, solve_constraints=True):
        dt = timeStep / numSubsteps

        if self.hostIncomplete.numpy()[0]:
            # A pair list of the last frame overflowed: the cloth did not move since
            self.grow_pairs()

        wp.copy(self.invMass, self.hostInvMass)
        wp.copy(self.target, self.hostTarget)
        self.upload_ball(steps)
        self.stepIndex.zero_()
        self.counters.zero_()

        # One sub-step is one graph, captured once (for each kind of step) and launched for every sub-step
        key = (iterations, integrate, self_collision, solve_constraints)
        graph = self.graphs.get(key)
        if graph is None:
            with wp.ScopedCapture() as capture:
                self.step(dt, iterations, integrate, self_collision, solve_constraints)
            graph = self.graphs[key] = capture.graph
        for step in range(steps):
            wp.capture_launch(graph)

        wp.copy(self.hostPos, self.pos)
        wp.copy(self.hostIncomplete, self.broadphase.incomplete)
        wp.copy(self.hostCounters, self.counters)

    def step(self, dt: float, iterations=numIterations, integrate=True, self_collision=True, solve_constraints=True):
        # Everything but the contact step writes the proposal; the contact step moves the cloth toward it.
        if integrate:
            wp.launch(kernel=Cloth.integrate,
                      dim=self.numParticles,
                      inputs=[
                          dt,
                          self.invMass,
                          self.pos,
                          self.prevPos,
                          self.proposal,
                          self.vel,
                          self.target,
                          self.balls,
                          self.stepIndex,
                      ])
        else:
            wp.copy(self.proposal, self.pos)

        if self_collision:
            self.grid.build(self.proposal, 2.0 * self.particleRadius)
            self.deltas.zero_()
            wp.launch(kernel=Cloth.particle_particle_contacts,
                      dim=self.numParticles,
                      inputs=[
                          dt,
                          self.grid.id,
                          self.particleRadius,
                          self.invMass,
                          self.proposal,
                          self.vel,
                      ],
                      outputs=[
                          self.deltas,
                      ])
            wp.launch(kernel=Cloth.add_deltas,
                      dim=self.numParticles,
                      inputs=[self.proposal, self.deltas])

        if solve_constraints:
            self.distConstraints.lambdas.zero_()
            if self.bendConstraints is not None:
                self.bendConstraints.lambdas.zero_()
            for iteration in range(iterations):
                for offset, count, kernel, indices, rests, lambdas, ke, kd, parallel, relaxation in self.constraints:
                    if parallel:
                        self.deltas.zero_()
                        wp.launch(kernel=kernel,
                                  dim=count,
                                  inputs=[
                                      dt,
                                      ke,
                                      kd,
                                      relaxation,
                                      offset,
                                      self.proposal,
                                      self.prevPos,
                                      self.invMass,
                                      indices,
                                      rests,
                                      lambdas,
                                      self.deltas,
                                  ])
                        wp.launch(kernel=Cloth.add_deltas,
                                  dim=self.numParticles,
                                  inputs=[self.proposal, self.deltas])
                    else:
                        wp.launch(kernel=kernel,
                                  dim=count,
                                  inputs=[
                                      dt,
                                      ke,
                                      kd,
                                      relaxation,
                                      offset,
                                      self.proposal,
                                      self.prevPos,
                                      self.invMass,
                                      indices,
                                      rests,
                                      lambdas,
                                      self.proposal,
                                  ])

        wp.launch(kernel=Cloth.sphere_shell,
                  dim=self.numParticles,
                  inputs=[self.invMass, self.pos, self.proposal, self.balls, self.stepIndex,
                          min(sphereSqueeze * dt * dt, 1.0)])

        self.contact_step()

        wp.launch(kernel=Cloth.update_velocity,
                  dim=self.numParticles,
                  inputs=[dt, self.invMass, self.pos, self.prevPos, self.vel, self.stepIndex])

    def contact_step(self):
        # The last move of the sub-step: up to contactHops projections of the way left to the proposal, each kept
        # in the balls of the last pair search; a new search whenever a vertex reached its ball, and the next
        # projection only then (the last one did not arrive). The search the last projection asks for is made at
        # the start of the next contact step.
        wp.capture_if(self.refresh, on_true=self.search_pairs)
        self.project()
        for hop in range(1, contactHops):
            wp.capture_if(self.refresh, on_true=self.search_and_project)

    def search_and_project(self):
        self.search_pairs()
        self.project()

    def search_pairs(self):
        self.broadphase.detect(self.pos)
        wp.copy(self.anchor, self.pos)
        wp.launch(kernel=Cloth.searched, dim=1, inputs=[self.refresh, self.counters])

    def project(self):
        # nedo_warp.dat's truncation (as dat.launch_truncate_vt and launch_truncate_ee, but both lists in each
        # launch, the planes of the next projection's slide marked by the float32 pass, and the lists of the pairs
        # decided in float64 kept for the guard and emptied by the next toward_proposal), then the guard against
        # float32 rounding
        b = self.broadphase
        faces, edges = self.model.faces_wp, self.model.edges_wp
        # Launches of a fixed number of threads, each taking the entries t, t + threads, ... up to the number
        # listed: for the float32 pass as many threads as the GPU runs at once; for the float64 pass and the
        # guard, one block of 256 threads a multiprocessor
        threads = 256 * self.blocks
        wp.launch(kernel=Cloth.toward_proposal,
                  dim=self.numParticles,
                  inputs=[self.proposal, self.pos, b.incomplete, self.slide, self.closeVT, self.closeEE,
                          self.displacement, self.fractions, self.counters])
        wp.launch(Cloth.truncate, 8 * threads,
                  inputs=[self.pos, self.displacement, faces, edges, b.vt_vertex, b.vt_face, b.ee_first, b.ee_second,
                          b.pair_counts, contactGamma, 8 * threads],
                  outputs=[self.fractions, self.closeVT, self.closeEE, self.marked])
        wp.launch(Cloth.truncate_close, threads,
                  inputs=[self.pos, self.displacement, faces, edges, b.vt_vertex, b.vt_face, b.ee_first, b.ee_second,
                          contactGamma, self.closeVT, self.closeEE, threads],
                  outputs=[self.fractions])
        wp.launch(kernel=dat.apply_truncation,
                  dim=self.numParticles,
                  inputs=[self.pos, self.displacement, self.fractions, self.anchor, self.ballRadius, self.moved,
                          self.applied, self.refresh])
        wp.launch(Cloth.guard, threads,
                  inputs=[self.pos, self.moved, self.displacement, faces, edges, b.vt_vertex, b.vt_face, b.ee_first,
                          b.ee_second, self.closeVT, self.closeEE, threads, self.fractions, self.revert, self.slide])
        wp.launch(Cloth.commit, self.numParticles,
                  inputs=[self.moved, self.revert, self.fractions, self.marked, self.slide, self.pos])

    def grow_pairs(self, limit=1 << 26):
        # Room for what the last search could not hold (as nedo_warp.solver.NedoSolver.grow_pairs)
        b = self.broadphase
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
        self.hostIncomplete.numpy()[0] = 0
        if all(sizes[name] == getattr(b, name) for name in sizes):
            if not self.full:
                print("the pair lists cannot grow any more: the cloth stays still until it is reset")
            self.full = True
            return False
        print("pair lists grown to", sizes)
        self.retired.append((b, self.closeVT, self.closeEE))
        self.broadphase = Broadphase(self.model, self.queryRadius, rings=1, **self.searchGrid, **sizes)
        self.closeVT = dat.close_list(self.broadphase.vt_capacity)
        self.closeEE = dat.close_list(self.broadphase.ee_capacity)
        self.graphs = {}
        self.refresh.fill_(1)
        return True

    def update_mesh(self):
        self.mesh.refit()
        self.normals.zero_()
        wp.launch(kernel=Cloth.add_normals,
                  dim=self.numTris,
                  inputs=[self.pos, self.triIds, self.normals])
        wp.launch(kernel=Cloth.normalize_normals,
                  dim=self.numParticles,
                  inputs=[self.normals])

    def init(self, **kwargs):
        self._quad = gluNewQuadric()

        host_pos = self.hostPos.numpy()
        glGenBuffers(1, ctypes.pointer(self.pos_gl_buffer))
        glBindBuffer(GL_ARRAY_BUFFER, self.pos_gl_buffer)
        glBufferData(GL_ARRAY_BUFFER, host_pos.nbytes, host_pos, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        buffer = wp.RegisteredGLBuffer(int(self.pos_gl_buffer.value),
                                       flags=wp.RegisteredGLBuffer.NONE,
                                       fallback_to_copy=False)
        self.gl_buffers.append(buffer)
        self.pos = buffer.map(dtype=wp.vec3, shape=(self.numParticles,))

        normals = wp.zeros(self.numParticles, dtype=wp.vec3).numpy()
        glGenBuffers(1, ctypes.pointer(self.normals_gl_buffer))
        glBindBuffer(GL_ARRAY_BUFFER, self.normals_gl_buffer)
        glBufferData(GL_ARRAY_BUFFER, normals.nbytes, normals, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        buffer = wp.RegisteredGLBuffer(int(self.normals_gl_buffer.value),
                                       flags=wp.RegisteredGLBuffer.WRITE_DISCARD,
                                       fallback_to_copy=False)
        self.gl_buffers.append(buffer)
        self.normals = buffer.map(dtype=wp.vec3, shape=(self.numParticles,))

        tri_ids = self.hostTriIds
        glGenBuffers(1, ctypes.pointer(self.triIds_gl_buffer))
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.triIds_gl_buffer)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, tri_ids.nbytes, tri_ids, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        buffer = wp.RegisteredGLBuffer(int(self.triIds_gl_buffer.value),
                                       flags=wp.RegisteredGLBuffer.READ_ONLY,
                                       fallback_to_copy=False)
        self.gl_buffers.append(buffer)
        self.triIds = buffer.map(dtype=wp.int32, shape=(self.numTris, 3))

        self._attach()

    def init_headless(self):
        # The GL-free counterpart of init(), with the same simulation: plain device arrays instead of GL buffers
        self.pos = wp.array(self.hostPos.numpy(), dtype=wp.vec3)
        self.normals = wp.zeros(self.numParticles, dtype=wp.vec3)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)
        self._attach()

    def _attach(self):
        self.mesh = wp.Mesh(self.pos, self.triIds.flatten(), self.vel, bvh_constructor="lbvh")

        wp.launch(kernel=Cloth.rest_distances,
                  dim=(self.distConstraints.count,),
                  inputs=[self.pos, self.distConstraints.indices, self.distConstraints.rests])

        # The contact step: pairs within the query radius (below 0.7 spacings a flat sheet lists none with
        # itself); `rings=1` drops only the pairs that share a vertex
        self.model = ClothModel(self.restPos.numpy(), self.hostTriIds)
        self.queryRadius = min(0.02, 0.6 * self.spacing)
        self.ballRadius = 0.5 * contactGamma * self.queryRadius
        # The search's grid: cells one and a half rest diagonals wide (nedo_warp's default is one), and a primitive
        # that spans up to 10 cells along an axis goes in each of them (nedo_warp's default is 3: cloth stretched
        # in folds then made a list of hundreds that every query scans). The pairs found are the same.
        rest = self.model.rest
        diagonal = float(np.linalg.norm(rest[self.model.edges[:, 1]] - rest[self.model.edges[:, 0]], axis=1).max())
        self.searchGrid = dict(cell_size=1.5 * max(diagonal, 2.0 * self.queryRadius), max_span=10)
        self.broadphase = Broadphase(self.model, self.queryRadius, rings=1, **self.searchGrid)
        self.closeVT = dat.close_list(self.broadphase.vt_capacity)
        self.closeEE = dat.close_list(self.broadphase.ee_capacity)
        self.blocks = wp.get_device().sm_count
        self.anchor = wp.clone(self.pos)  # the positions at the last pair search
        self.displacement = wp.zeros_like(self.restPos)
        self.applied = wp.zeros_like(self.restPos)
        self.moved = wp.zeros_like(self.restPos)  # a projection's positions, before its guard
        self.revert = wp.zeros(self.numParticles, dtype=wp.int32)
        self.slide = wp.zeros_like(self.restPos)  # the planes each vertex slides along in the next projection
        self.marked = wp.zeros_like(self.restPos)  # the planes of the slide that a projection found, before its commit
        self.fractions = wp.ones(self.numParticles, dtype=float)
        self.refresh = wp.ones(1, dtype=wp.int32)  # a pair search is due
        self.counters = wp.zeros(2, dtype=wp.int32)  # projections and pair searches of the frame
        self.hostCounters = wp.zeros(2, dtype=wp.int32, device="cpu", pinned=True)
        self.hostIncomplete = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self.full = False  # the pair lists cannot grow any more
        self.graphs = {}
        # The hash grid's memory, before any capture
        self.grid.build(self.pos, 2.0 * self.particleRadius)
        print(f"contact step: query radius {1e3 * self.queryRadius:.1f} mm, ball {1e3 * self.ballRadius:.2f} mm, "
              f"pair capacity {self.broadphase.vt_capacity} vertex-triangle, {self.broadphase.ee_capacity} edge-edge")
        # One contact step of the cloth where it is (it moves nothing), so that its kernels are compiled and
        # loaded here, before the display mode is set, and not in the first frame
        wp.copy(self.proposal, self.pos)
        self.contact_step()

    def pre_render(self, **kwargs):
        self.update_anchors()

        if state & (State.RUN | State.STEP):
            self.simulate(steps=numSubsteps if State.FRAME_STEP in state else 1,
                          integrate=State.SOLVER_STEP not in state,
                          self_collision=State.SELF_COLLISION in state and State.SOLVER_STEP not in state,
                          solve_constraints=State.CONTACT_STEP not in state)

        self.update_mesh()

    def render(self, **kwargs):
        # Make sure all the CUDA operations have completed before calling OpenGL
        wp.synchronize_stream()

        glColor3f(1.0, 0.0, 0.0)
        glNormal3f(0.0, 0.0, -1.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if State.WIREFRAME in state else GL_FILL)
        glLineWidth(1.0)

        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)

        glBindBuffer(GL_ARRAY_BUFFER, self.pos_gl_buffer)
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        glBindBuffer(GL_ARRAY_BUFFER, self.normals_gl_buffer)
        glNormalPointer(GL_FLOAT, 0, ctypes.c_void_p(0))
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.triIds_gl_buffer)
        if State.CULL_FACE in state:
            glCullFace(GL_FRONT)
            glColor3f(1.0, 0.0, 0.0)
            glDrawElements(GL_TRIANGLES, 3 * self.numTris, GL_UNSIGNED_INT, None)
            glCullFace(GL_BACK)
            glColor3f(1.0, 1.0, 0.0)
            glDrawElements(GL_TRIANGLES, 3 * self.numTris, GL_UNSIGNED_INT, None)
        else:
            glDisable(GL_CULL_FACE)
            glColor3f(1.0, 0.0, 0.0)
            glDrawElements(GL_TRIANGLES, 3 * self.numTris, GL_UNSIGNED_INT, None)
            glEnable(GL_CULL_FACE)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)

        # kinematic particles / anchors
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        host_pos = self.hostPos.numpy()
        for anchor in filter(lambda a: a.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED), self.anchors):
            if anchor.flags & AnchorFlag.SELECTED:
                glColor3f(0 / 255, 145 / 255, 255 / 255)
            else:
                glColor3f(1.0, 1.0, 1.0)
            glPushMatrix()
            pos = host_pos[anchor.id]
            glTranslatef(pos[0], pos[1], pos[2])
            gluSphere(self._quad, 0.02, 40, 40)
            glPopMatrix()

    def reset(self):
        # The flat rest sheet does not cross itself: the contact step starts again from it, with a new pair search
        self.vel.zero_()
        wp.copy(self.pos, self.restPos)
        wp.copy(self.prevPos, self.restPos)
        wp.copy(self.proposal, self.restPos)
        wp.copy(self.hostPos, self.restPos)
        self.refresh.fill_(1)
        self.slide.zero_()
        self.marked.zero_()
        self.full = False
        for anchor in self.anchors:
            anchor.flags &= ~(AnchorFlag.ACTIVE | AnchorFlag.LOCKED)
        # self.update_anchors()


class Ground(Input):

    NORMAL = wp.vec3(0.0, 1.0, 0.0)

    def __init__(self):
        super().__init__("ground")
        num_tiles = 30
        tile_size = 0.5
        vertices = np.zeros(3 * 4 * num_tiles * num_tiles, dtype=float)
        colors = np.zeros(3 * 4 * num_tiles * num_tiles, dtype=float)
        square = [[0, 0], [0, 1], [1, 1], [1, 0]]
        r = num_tiles / 2.0 * tile_size
        for xi in range(num_tiles):
            for zi in range(num_tiles):
                x = (-num_tiles / 2.0 + xi) * tile_size
                z = (-num_tiles / 2.0 + zi) * tile_size
                p = xi * num_tiles + zi
                for i in range(4):
                    q = 4 * p + i
                    px = x + square[i][0] * tile_size
                    pz = z + square[i][1] * tile_size
                    vertices[3 * q] = px
                    vertices[3 * q + 2] = pz
                    col = 0.4
                    if (xi + zi) % 2 == 1:
                        col = 0.8
                    pr = math.sqrt(px * px + pz * pz)
                    d = max(0.0, 1.0 - pr / r)
                    col = col * d
                    for j in range(3):
                        colors[3 * q + j] = col
        self.colors = colors
        self.vertices = vertices

    def render(self, frame, time):
        glColor3f(1.0, 1.0, 1.0)
        glNormal3f(0.0, 1.0, 0.0)
        glVertexPointer(3, GL_FLOAT, 0, self.vertices)
        glColorPointer(3, GL_FLOAT, 0, self.colors)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glDrawArrays(GL_QUADS, 0, math.floor(len(self.vertices) / 3))
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)


class Sphere(Input):

    def __init__(self, center: wp.vec3, radius: float):
        super().__init__("sphere")
        # TODO: use a wp.transformation
        self.center = center
        self.quat = quat_from_unit_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 1.0, 0.0))
        self.radius = radius
        self.dc = wp.vec3()
        self.dq = wp.quat_identity()
        self.dr = 0.0
        self._quad = None

    def init(self, **kwargs):
        self._quad = gluNewQuadric()

    def translate(self, dc: wp.vec3):
        # The centre stays at or above the ground, the moves still pending included
        c = self.center + self.dc + dc
        if c[1] < 0.0:
            c[1] = 0.0
            dc = c - self.center - self.dc
        self.dc += dc

    def rotate(self, dq: wp.quat):
        self.dq = dq * self.dq

    def resize(self, dr: float):
        # The gestures keep the radius in [0.25, 1.25] from the radius of the last frame: so does this, the
        # growth still pending included
        self.dr = min(max(self.radius + self.dr + dr, 0.25), 1.25) - self.radius

    def render(self, **kwargs):
        if (not state & (State.RUN | State.STEP)
                and (wp.length(self.dc) > 0.0 or self.dr != 0.0)):
            self.draw(self.center, self.radius, self.quat, fill=False)
        self.draw(self.center + self.dc, self.radius + self.dr, self.dq * self.quat)

    def draw(self, pos: wp.vec3, rad: float, quat: wp.quat, fill=True, line=True):
        # Where the sphere reaches below sphereCut it is cut flat: the part under that plane is clipped off (the
        # plane is given in world coordinates, under the camera's view) and the flat face is drawn as a disc
        cut = pos[1] - rad < sphereCut
        if cut:
            glClipPlane(GL_CLIP_PLANE0, (0.0, 1.0, 0.0, -sphereCut))
            glEnable(GL_CLIP_PLANE0)
        rot = wp.quat_to_matrix(quat)
        glPushMatrix()
        glMultMatrixf(wp.mat44(
            rot[0, 0], rot[1, 0], rot[2, 0], 0.0,
            rot[0, 1], rot[1, 1], rot[2, 1], 0.0,
            rot[0, 2], rot[1, 2], rot[2, 2], 0.0,
            pos[0],    pos[1],    pos[2],    1.0,
        ))
        if fill:
            glColor3f(0.8, 0.8, 0.8)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            gluSphere(self._quad, rad, 40, 40)
        if line:
            glColor3f(0.75, 0.75, 0.75)
            glLineWidth(2.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            gluSphere(self._quad, rad, 40, 40)
        glPopMatrix()
        if cut:
            glDisable(GL_CLIP_PLANE0)
            flat = math.sqrt(max(rad * rad - (sphereCut - pos[1]) ** 2, 0.0))
            glPushMatrix()
            glTranslatef(pos[0], sphereCut, pos[2])
            glRotatef(90.0, 1.0, 0.0, 0.0)  # the disc's normal, +z, turned to face the ground
            if fill:
                glColor3f(0.8, 0.8, 0.8)
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                gluDisk(self._quad, 0.0, flat, 40, 1)
            if line:
                glColor3f(0.75, 0.75, 0.75)
                glLineWidth(2.0)
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                gluDisk(self._quad, 0.0, flat, 40, 1)
            glPopMatrix()

    def post_render(self, **kwargs):
        if state & (State.RUN | State.STEP):
            # One simulation step has run,
            # so changes have been integrated and can be reset
            self.center += self.dc
            self.quat = self.dq * self.quat
            self.radius += self.dr
            self.dc = wp.vec3()
            self.dq = wp.quat_identity()
            self.dr = 0.0


class Camera(Input):

    UP = wp.vec3(0.0, 1.0, 0.0)
    RIGHT = wp.vec3(1.0, 0.0, 0.0)
    EPS = 0.000001
    MIN_DISTANCE = 2.0
    MAX_DISTANCE = 100.0

    def __init__(self):
        super().__init__("camera")
        self.pos = wp.vec3(0.0, 1.0, 5.0)
        self.forward = wp.vec3(0.0, 0.0, -1.0)
        self.up = wp.vec3(0.0, 1.0, 0.0)
        self.right = wp.cross(self.forward, self.up)
        self.target = wp.vec3(0.0, 1.0, 0.0)
        self.quat = quat_from_unit_vectors(self.up, Camera.UP)

    def init(self, width, height):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(40.0, float(width) / float(height), nearPlane, 1000.0)

    def pre_render(self, **kwargs):
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            self.pos[0], self.pos[1], self.pos[2],
            self.pos[0] + self.forward[0], self.pos[1] + self.forward[1], self.pos[2] + self.forward[2],
            self.up[0], self.up[1], self.up[2])

    def orbit(self, dx, dy, gain=0.001):
        self.rotate(-wp.TAU * dx, -wp.TAU * dy, gain)

    def rotate(self, dth, dph, gain=1.0):
        vec = self.pos - self.target
        vec = wp.quat_rotate(self.quat, vec)

        radius = wp.length(vec)
        theta = wp.atan2(vec[0], vec[2])
        theta += dth * gain

        phi = wp.acos(wp.clamp(vec[1] / radius, - 1.0, 1.0))
        phi += dph * gain
        phi = wp.max(Camera.EPS, wp.min(wp.pi - Camera.EPS, phi))

        sin_phi_radius = wp.sin(phi) * radius
        vec = wp.vec3(sin_phi_radius * wp.sin(theta), wp.cos(phi) * radius, sin_phi_radius * wp.cos(theta))
        vec = wp.quat_rotate_inv(self.quat, vec)

        self.pos = self.target + vec
        self.forward = self.target - self.pos
        self.forward = wp.normalize(self.forward)
        self.right = wp.cross(self.forward, Camera.UP)
        self.right = wp.normalize(self.right)
        self.up = wp.cross(self.right, self.forward)
        self.up = wp.normalize(self.up)

    def dolly(self, delta, gain=0.1):
        dist = wp.length(self.target - self.pos)
        delta *= gain * dist / Camera.MIN_DISTANCE
        delta = dist - wp.clamp(dist - delta, Camera.MIN_DISTANCE, Camera.MAX_DISTANCE)
        self.pos += delta * self.forward

    def dolly_scale(self, scale):
        dist = wp.length(self.target - self.pos) / scale
        dist = wp.clamp(dist, Camera.MIN_DISTANCE, Camera.MAX_DISTANCE)
        self.pos = self.target - dist * self.forward

    def track(self, dx, dy, gain=0.001):
        gain *= wp.length(self.target - self.pos) / Camera.MIN_DISTANCE
        track_x = gain * dx * self.right
        track_y = gain * dy * self.up
        self.pos -= track_x
        self.pos += track_y
        self.target -= track_x
        self.target += track_y


class Mouse(shaderbang.input.Mouse):

    def __init__(self):
        super().__init__("mouse")
        self.particle: Optional[Particle] = None

    def pre_render(self, **kwargs):
        if self.deltaW != 0:
            camera.dolly(self.deltaW, gain=0.1)
        if self.click and not self.particle:
            if self.button == EV_KEY.BTN_LEFT:
                self.particle = cloth.drag_anchor(self.mouseX, self.mouseY)
        elif self.drag:
            if self.particle:
                self.particle.screen = wp.vec2(self.mouseX, self.mouseY)
            elif self.button == EV_KEY.BTN_LEFT:
                camera.orbit(self.deltaX, self.deltaY, 0.5 / self.resolution[1])
            elif self.button == EV_KEY.BTN_RIGHT:
                camera.track(self.deltaX, self.deltaY, gain=0.001)
        elif self.particle:
            self.particle.flags &= ~AnchorFlag.ACTIVE
            if keyboard.down(any, EV_KEY.KEY_LEFTCTRL, EV_KEY.KEY_RIGHTCTRL):
                self.particle.flags |= AnchorFlag.LOCKED
            if self.particle.click():
                self.particle.flags ^= AnchorFlag.SELECTED
            self.particle = None


class ParticleSlot(TouchSlot):

    def __init__(self):
        super().__init__()
        self.particle: Optional[Particle] = None


class Touchscreen(shaderbang.input.MultiTouch[ParticleSlot]):

    def __init__(self):
        super().__init__("touchscreen", ParticleSlot)

    def holroyd_trackball(self, screen_x, screen_y) -> wp.vec3:
        """
        https://www.khronos.org/opengl/wiki/Object_Mouse_Trackball
        :param screen_x: image plan abscissa
        :param screen_y: image plan ordinate
        :return: the Holroyd's trackball 3D projection
        """
        width, height = self.resolution
        vec = wp.vec3(screen_x / width * 2 - 1.0, - screen_y / height * 2 + 1.0, 0.0)
        len2 = wp.length_sq(vec)
        vec[2] = 0.5 / wp.sqrt(len2) if len2 > 0.5 else wp.sqrt(1.0 - len2)
        return vec

    def pre_render(self, **kwargs):
        slots: list[ParticleSlot] = []
        for slot in self.slots:
            if slot.touch:
                if slot.particle:
                    slot.particle.drop()
                slot.particle = cloth.drag_anchor(slot.touchX, slot.touchY)
            elif slot.drag:
                if slot.particle:
                    slot.particle.screen = wp.vec2(slot.touchX, slot.touchY)
                else:
                    slots.append(slot)
            elif slot.particle:
                slot.particle.flags &= ~AnchorFlag.ACTIVE
                if keyboard.down(any, EV_KEY.KEY_LEFTCTRL, EV_KEY.KEY_RIGHTCTRL):
                    slot.particle.flags |= AnchorFlag.LOCKED
                if slot.particle.click():
                    slot.particle.flags ^= AnchorFlag.SELECTED
                slot.particle = None

        n = len(slots)
        if n == 1:
            slot = slots[0]

            u = quat_from_unit_vectors(Camera.UP, camera.up)
            v = quat_from_unit_vectors(Camera.RIGHT, camera.right)
            quat = wp.mul(u, v)

            vec1 = self.holroyd_trackball(slot.prevX, slot.prevY)
            vec2 = self.holroyd_trackball(slot.touchX, slot.touchY)

            vec1 = wp.quat_rotate(quat, vec1)
            vec2 = wp.quat_rotate(quat, vec2)

            theta = wp.atan2(wp.dot(wp.cross(vec2, vec1), camera.UP), wp.dot(vec2, vec1))
            camera.rotate(wp.PI * theta, - wp.TAU * slots[0].deltaY * 0.5 / self.resolution[1])

        elif n > 1:
            cx = cy = dx = dy = 0.0
            for slot in slots:
                cx += slot.touchX
                dx += slot.deltaX
                cy += slot.touchY
                dy += slot.deltaY
            cx /= n
            cy /= n
            dx /= n
            dy /= n

            for slot in slots:
                slot.prevX += dx
                slot.prevY += dy

            scale, theta, tx, ty = homothety_and_rotation(slots, center=(cx, cy))

            if n < 4:
                camera.track(dx, dy)
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            elif n == 4:
                dcx = 0.002 * dx * camera.right
                dcy = -0.002 * dy * camera.up
                dcz = 1.5 * (1.0 - scale) * camera.forward
                sphere.translate(dcx + dcy + dcz)
            else:
                qr = wp.quat_from_axis_angle(camera.forward, wp.PI * theta)
                qx = wp.quat_from_axis_angle(camera.up, wp.TAU * dx / self.resolution[1])
                qy = wp.quat_from_axis_angle(camera.right, wp.TAU * dy / self.resolution[1])
                sphere.rotate(qx * qy * qr)
                dr = wp.clamp(sphere.radius * scale, 0.25, 1.25) - sphere.radius
                sphere.resize(dr)


class Trackpad(shaderbang.input.MultiTouch[TouchSlot]):

    def __init__(self):
        super().__init__("trackpad")

    def pre_render(self, **kwargs):
        slots = [slot for slot in self.slots if slot.drag]
        n = len(slots)
        if n > 1:
            cx = cy = dx = dy = 0.0
            for slot in slots:
                cx += slot.touchX
                dx += slot.deltaX
                cy += slot.touchY
                dy += slot.deltaY
            cx /= n
            cy /= n
            dx /= n
            dy /= n

            for slot in slots:
                slot.prevX += dx
                slot.prevY += dy

            scale, theta, tx, ty = homothety_and_rotation(slots, center=(cx, cy))

            if n == 2:
                camera.orbit(dx, dy, 0.5 / self.resolution[1])
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            elif n == 3:
                camera.track(dx, dy)
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            elif n == 4:
                dcx = 0.002 * dx * camera.right
                dcy = -0.002 * dy * camera.up
                dcz = 1.5 * (1.0 - scale) * camera.forward
                sphere.translate(dcx + dcy + dcz)
            else:
                qr = wp.quat_from_axis_angle(camera.forward, wp.PI * theta)
                qx = wp.quat_from_axis_angle(camera.up, wp.TAU * dx / self.resolution[1])
                qy = wp.quat_from_axis_angle(camera.right, wp.TAU * dy / self.resolution[1])
                sphere.rotate(qx * qy * qr)
                dr = wp.clamp(sphere.radius * scale, 0.25, 1.25) - sphere.radius
                sphere.resize(dr)


class Keyboard(shaderbang.input.Keyboard):

    def __init__(self):
        super().__init__("keyboard")

    def pre_render(self, **kwargs):
        global state
        if self.pressed(EV_KEY.KEY_C):
            state ^= State.SELF_COLLISION
        if self.pressed(EV_KEY.KEY_P):
            state ^= State.RUN
        if self.pressed(EV_KEY.KEY_R):
            wp.synchronize_stream()
            cloth.reset()
        if self.pressed(EV_KEY.KEY_S):
            match state & STEPS:
                case State.FRAME_STEP:
                    step = State.SMALL_STEP
                case State.SMALL_STEP:
                    step = State.CONTACT_STEP
                case State.CONTACT_STEP | State.SOLVER_STEP:
                    step = State.FRAME_STEP
            state &= ~STEPS
            state |= step
        if self.pressed(EV_KEY.KEY_F):
            state ^= State.CULL_FACE
        if self.pressed(EV_KEY.KEY_W):
            state ^= State.WIREFRAME
        if self.down(any, EV_KEY.KEY_RIGHT, EV_KEY.KEY_SPACE):
            state |= State.STEP
        if self.down(any, EV_KEY.KEY_LEFTCTRL, EV_KEY.KEY_RIGHTCTRL) and self.pressed(EV_KEY.KEY_A):
            for anchor in cloth.anchors:
                anchor.flags |= AnchorFlag.SELECTED
        if self.pressed(any, EV_KEY.KEY_DELETE, EV_KEY.KEY_BACKSPACE):
            for anchor in filter(lambda a: AnchorFlag.SELECTED in a.flags, cloth.anchors):
                anchor.flags &= ~(AnchorFlag.LOCKED | AnchorFlag.SELECTED)

    def post_render(self, **kwargs):
        global state
        if state & (State.RUN | State.STEP) and state & (State.CONTACT_STEP | State.SOLVER_STEP):
            state ^= State.CONTACT_STEP | State.SOLVER_STEP
        state &= ~State.STEP


class Scene(Input):

    def __init__(self):
        super().__init__("scene")

    def init(self, width, height):
        glViewport(0, 0, width, height)

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_CULL_FACE)
        glShadeModel(GL_SMOOTH)
        glLightModelf(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)
        glLightModelf(GL_LIGHT_MODEL_LOCAL_VIEWER, GL_TRUE)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.2, 0.2, 0.2, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_POSITION, [10.0, 10.0, 10.0, 0.0])

        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 50.0)

        glEnable(GL_NORMALIZE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)

    def render(self, frame, time):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)


DistIndex = Callable[[int, int], tuple[int, int] | list[tuple[int, int]]]
BendIndex = Callable[[int, int], tuple[int, int, int, int] | list[tuple[int, int, int, int]]]

T = TypeVar('T', DistIndex, BendIndex)

class Constraint(Generic[T]):

    def __init__(self, *ranges: tuple[range, range, T], ke: float, kd: float, parallel: bool, relaxation = 1.0):
        self.ranges = ranges
        self.ke = ke
        self.kd = kd
        self.parallel = parallel
        self.relaxation = relaxation

        sizes = []
        for xi, yi, index in ranges:
            size = 1
            idx = index(0, 0)
            if isinstance(idx, list):
                size = len(idx)
            sizes.append(len(xi) * len(yi) * size)
        self.sizes = sizes
        self.count = sum(sizes)


class Constraints(Generic[T]):

    class Chain:

        def __init__(self, *constraints):
            self.constraints = constraints

        def __iter__(self):
            for constraints in self.constraints:
                for constraint in constraints:
                    yield constraint

    def __init__(self, *constraints: Constraint[T], dim: int, kernel: Callable):
        self.constraints = constraints
        self.dim = dim
        self.kernel = kernel

        count = 0
        for constraint in constraints:
            count += constraint.count
        self.count = count

        indices = np.zeros((self.count, self.dim), dtype=wp.int32)
        i = 0
        for constraint in constraints:
            for rx, ry, index in constraint.ranges:
                for xi in rx:
                    for yi in ry:
                        idx = index(xi, yi)
                        if isinstance(idx, list):
                            for e in idx:
                                indices[i] = e
                                i += 1
                        else:
                            indices[i] = idx
                            i += 1

        self.indices = wp.array2d(indices, dtype=wp.int32)
        self.rests = wp.zeros((self.count,), dtype=float)
        self.lambdas = wp.zeros((self.count,), dtype=float)

    def __iter__(self):
        i = 0
        for c in self.constraints:
            if c.parallel:
                yield i, c.count, self.kernel, self.indices, self.rests, self.lambdas, c.ke, c.kd, True, c.relaxation
                i += c.count
            else:
                for size in c.sizes:
                    yield i, size, self.kernel, self.indices, self.rests, self.lambdas, c.ke, c.kd, False, c.relaxation
                    i += size


class BendConstraints(Constraints[BendIndex]):

    def __init__(self, *constraints: Constraint[BendIndex]):
        super().__init__(*constraints, dim=4, kernel=Cloth.bending_constraints)


class DistConstraints(Constraints[DistIndex]):

    def __init__(self, *constraints: Constraint[DistIndex]):
        super().__init__(*constraints, dim=2, kernel=Cloth.distance_constraints)


def ray_from_screen(screen_x, screen_y) -> tuple[wp.vec3f, wp.vec3f]:
    viewport = glGetIntegerv(GL_VIEWPORT)
    model_matrix = glGetDoublev(GL_MODELVIEW_MATRIX)
    proj_matrix = glGetDoublev(GL_PROJECTION_MATRIX)

    screen_y = viewport[3] - screen_y - 1
    p0 = gluUnProject(screen_x, screen_y, 0.0, model_matrix, proj_matrix, viewport)
    p1 = gluUnProject(screen_x, screen_y, 1.0, model_matrix, proj_matrix, viewport)
    origin = wp.vec3(p0[0], p0[1], p0[2])
    direction = wp.vec3(p1[0], p1[1], p1[2]) - origin
    direction = wp.normalize(direction)
    return origin, direction


def ray_to_sphere(origin: wp.vec3, direction: wp.vec3, center: wp.vec3, radius: float) -> Optional[tuple[float, float]]:
    m = origin - center
    b = wp.dot(m, direction)
    c = wp.dot(m, m) - radius * radius
    d = b * b - c
    if d < 0.0:
        return None
    d = wp.sqrt(d)
    return -b - d, -b + d


def quat_from_unit_vectors(from_vec: wp.vec3, to_vec: wp.vec3) -> wp.quat:
    rot = wp.dot(from_vec, to_vec) + 1.0
    if rot < epsilon:
        rot = 0.0
        if abs(from_vec[0]) > abs(from_vec[2]):
            quat = wp.quat(-from_vec[1], from_vec[0], 0.0, rot)
        else:
            quat = wp.quat(0.0, -from_vec[2], from_vec[1], rot)
    else:
        vec = wp.cross(from_vec, to_vec)
        # quat = wp.quaternion(wp.cross(from_vec, to_vec), rot)
        quat = wp.quat(vec[0], vec[1], vec[2], rot)
    return wp.normalize(quat)


def input_from_device(dev: Device):
    if dev.has(EV_REL) and dev.has(EV_KEY.BTN_LEFT):
        # Mouse
        shaderbang.input.ButtonMouse(dev.name, dev, mouse)
    elif dev.has(EV_KEY) and dev.has(EV_KEY.KEY_A):
        # Keyboard
        shaderbang.input.AsciiKeyboard(dev.name, dev, keyboard)
    elif dev.has(EV_ABS.ABS_MT_SLOT) and dev.has(EV_KEY.BTN_TOUCH) and dev.has_property(INPUT_PROP_DIRECT):
        # Touchscreen
        # Only consider direct input devices, like touchscreens and drawing tablets, see:
        # https://www.kernel.org/doc/Documentation/input/event-codes.txt
        shaderbang.input.Touchscreen(dev.name, dev, touchscreen)
    elif dev.has(EV_ABS.ABS_MT_SLOT) and dev.has(EV_KEY.BTN_TOUCH) and dev.has_property(INPUT_PROP_POINTER):
        # Trackpad
        # https://www.kernel.org/doc/Documentation/input/multi-touch-protocol.txt
        shaderbang.input.Trackpad(dev.name, dev, trackpad, mouse)
    else:
        dev.fd.close()


def hot_plug_devices(devices: ExitStack, inotify: INotify):
    with devices:
        while True:
            for ev in inotify.read():
                p = os.path.join("/dev/input", ev.name)
                if (str.startswith(ev.name, "event")
                        and os.path.exists(p)
                        and os.access(p, os.R_OK)
                        and stat.S_ISCHR(os.stat(p)[stat.ST_MODE])):
                    input_from_device(Device(devices.enter_context(open(p, "rb"))))


if __name__ == "__main__":
    scene = Scene()
    camera = Camera()
    ground = Ground()
    sphere = Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    cloth = Cloth(y_offset=2.2, num_x=args.resolution, num_y=args.resolution, spacing=6.0 / args.resolution)

    keyboard = Keyboard()
    mouse = Mouse()
    touchscreen = Touchscreen()
    trackpad = Trackpad()

    devices = ExitStack()
    with devices:
        for path in list(filter(lambda p: os.path.exists(p) and stat.S_ISCHR(os.stat(p)[stat.ST_MODE]),
                                glob.glob("{}/event*".format("/dev/input")))):
            input_from_device(Device(devices.enter_context(open(path, "rb"))))
        devices = devices.pop_all()

    inotify = INotify()
    inotify.add_watch("/dev/input", IN_CREATE | IN_ATTRIB)
    Thread(target=hot_plug_devices, args=[devices, inotify], daemon=True).start()

    ret = run(options(args))
    if ret != 0:
        devices.close()
        exit(ret)

    # The inotify stays open: the hot-plug thread reads it until the process exits
    devices.close()
