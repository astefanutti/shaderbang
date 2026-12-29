#!/usr/bin/env -S uv run --script

# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "shaderbang",
#     "libevdev",
#     "numpy",
#     "pyopengl<4",
#     "warp-lang==1.17.*",
# ]
#
# [tool.uv.sources]
# shaderbang = { git = "https://github.com/astefanutti/shaderbang.git", branch = "main" }
# ///

"""
Cloth Simulation with NeDO
==========================

A square cloth falls on a sphere and on the ground. The mouse and fingers grab it, pull it and lock it in place, and
multi-finger gestures move, turn and resize the sphere. Pressed down onto the ground, the sphere flattens there and
grips the cloth under it: turning it winds that cloth into spiral folds.

The cloth is simulated on the GPU with NVIDIA Warp by NeDO, a neural optimiser of the implicit Euler time step. Its
steps are truncated (Divide and Truncate), so that cloth does not pass through cloth, the sphere or the ground, and
layers slide on each other. The solver is the package shaderbang.warp.nedo, and its contact step shaderbang.warp.dat.
The scene is drawn with OpenGL, straight to the display by Shaderbang, without a windowing system.

Every part of the scene is an Input whose init, pre_render, render and post_render Shaderbang calls (the cloth runs a
frame of the solver in pre_render), and the input devices are read with evdev and hot-plugged.

Running it
----------
    uv run examples/cloth_nedo.py

It needs an NVIDIA GPU of compute capability 8.0 or newer (GeForce RTX 30 series). The first run compiles the solver's
kernels before it takes the display, which takes about half a minute. Outside a clone of the repository, it also
downloads the network's weights once, into ~/.cache/shaderbang.

Known limits: cloth of 300 cells a side does not come to rest, and a large sphere that turns at the ground overstretches
the cloth around its face.

Credits
-------
NeDO (Neural Deformable Optimizer): https://zhoujingyu.com/nedo/, ported from its reference implementation
https://github.com/zhojyu/nedo (Apache-2.0, see shaderbang/warp/nedo/LICENSE-APACHE-2.0). The network's weights are
converted from its release; its maintainers ask that they be used for research only, not commercially
(see weights/README.md). Parts of the two packages are adapted from Newton, https://github.com/newton-physics/newton
(Apache-2.0).

The scene and its interaction are adapted from Matthias Mueller's Ten Minute Physics:
https://matthias-research.github.io/pages/tenMinutePhysics/
https://github.com/matthias-research/pages/blob/master/tenMinutePhysics/16-GPUCloth.py

Keyboard Controls
-----------------
    P               Pause / resume the simulation
    Space / Right   Advance one simulation step (works while paused)
    S               Toggle what a step is: a frame <-> one time step (while running, a slow motion)
    R               Reset the cloth to its initial state
    W               Toggle wireframe rendering
    L               The next light: sun -> top -> none -> sun
    N               Lock the cloth where it is at its four corners
    X               Toggle showing the anchors dimly through what hides them
    Ctrl+A          Select all anchors
    Delete / Bksp   Remove selected anchors
    Ctrl+C          Quit

Mouse Controls
--------------
    Left drag on cloth      Grab the cloth under the pointer and pull it
    Left drag on an anchor  Move a locked anchor, also a hidden one (it stays locked)
    Left drag elsewhere     Orbit the camera
    Right drag              Track (pan) the camera
    Scroll wheel            Dolly (zoom) the camera
    Ctrl + release          Lock the grabbed cloth where it is, as a persistent anchor
    Click (no drag)         Toggle anchor selection

Touchscreen Controls
--------------------
    1 finger on cloth       Grab the cloth under the finger and pull it
    1 finger on an anchor   Move a locked anchor, also a hidden one (it stays locked)
    1 finger elsewhere      Orbit the camera (trackball)
    2-3 fingers             Track, dolly, and rotate the camera
    4 fingers               Translate the sphere
    5+ fingers              Rotate and resize the sphere
    Ctrl + lift             Lock the grabbed cloth where it is, as a persistent anchor
    Tap (no drag)           Toggle anchor selection

Trackpad Controls
-----------------
    2 fingers               Orbit, dolly, and rotate the camera
    3 fingers               Track, dolly, and rotate the camera
    4 fingers               Translate the sphere
    5+ fingers              Rotate and resize the sphere

Environment Variables
---------------------
    NEDO_PACE          the scene's pace by the clock, a multiple of real time (default: 2); 0, every drawn frame is a
                       thirtieth of a second of the cloth, however long it stays on the display
    NEDO_SPHERE_THICK  1: the flat face of the sphere rests on all the layers of cloth under it; 0: it stays 2 mm above
                       the ground
    NEDO_TEAR          1: the cloth tears where it is stretched too far, and R makes it whole; 0: it does not
    NEDO_TEAR_STRETCH  the stretch at which it tears, from 2 to 12: the lower, the weaker the cloth (default: 6)
    NEDO_PULL_HELD     how far a pull that the cloth holds the other way takes hold of the cloth around the fingertip,
                       in fingertip radii (default: 3 with NEDO_TEAR=1, so that two fingers can tear the cloth; else 1)
    NEDO_HEM           1 (default): a webbing strap is sewn onto the cloth's border, as onto a tarpaulin's, so that a
                       sheet locked at its corners holds there; 0: none
    NEDO_SPHERE_MASS   the sphere's mass in kg at a radius of 0.5 m (default: 2): the sphere keeps the motion that the
                       hand gave it when let go, and the cloth slows it; 0: it stops with the hand
"""


import argparse
import ctypes
import gc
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
from typing import Optional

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

from shaderbang.warp.nedo import pieces, tear
from shaderbang.warp.nedo.driver import ClothDriver
from shaderbang.warp.nedo.model import Material, sewn_border
from shaderbang.warp.nedo.pace import Pace
from shaderbang.warp.nedo.sphere import SphereBody, SphereConfig


# Settings

# The cloth's damping, by the presets of the NeDO web demo, as rates so that they do not depend on the time step: air
# drag [1/s], blend of a vertex's velocity toward its neighbours' [1/s], and a further decay [1/s] of the speeds under a
# sleep speed [m/s]. The optimiser stops a little off the minimum of each time step: without damping, settled cloth
# keeps moving.
dampingPresets = {
    "off": (0.0, 0.0, 0.0, 0.0),
    "minimal": (0.4, -300.0 * math.log(1.0 - 0.025), 0.045, -300.0 * math.log(0.84)),
    "low": (0.9, -300.0 * math.log(1.0 - 0.045), 0.05, -300.0 * math.log(0.78)),
    "medium": (1.8, -300.0 * math.log(1.0 - 0.08), 0.055, -300.0 * math.log(0.72)),
    "high": (3.2, -300.0 * math.log(1.0 - 0.12), 0.06, -300.0 * math.log(0.65)),
}
LIGHTS = ("sun", "top", "none")  # in the order in which the key L goes through them (Look)

parser = argparse.ArgumentParser(description="Run cloth simulation",
                                 epilog=__doc__ and __doc__[__doc__.index("Environment Variables"):].rstrip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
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
                    help="cells along a side of the 6 m cloth (default: %(default)s)")
parser.add_argument("--steps", metavar="N", type=int, default=5,
                    help="time steps per frame, a thirtieth of a second of the cloth (default: %(default)s)")
parser.add_argument("--iterations", metavar="N", type=int, default=10,
                    help="network iterations per time step; with fewer, frames are shorter, and cloth hangs lower, "
                         "trails the pointer more and does not come to rest (default: %(default)s)")
parser.add_argument("--density", metavar="D", type=float, default=0.2,
                    help="mass of the cloth per area in kg/m^2 (default: %(default)s)")
parser.add_argument("--stretch", metavar="MU", type=float, default=200.0,
                    help="membrane shear modulus of the cloth in N/m; the first Lame parameter is twice it "
                         "(default: %(default)s)")
parser.add_argument("--bend", metavar="K", type=float, default=0.02,
                    help="bending stiffness of the cloth per length of hinge in N (default: %(default)s)")
parser.add_argument("--damping", choices=dampingPresets, default="low",
                    help="damping of the cloth, a preset of the NeDO web demo (default: %(default)s)")
parser.add_argument("--weights", metavar="FILE", type=Path,
                    help="weight file (NEDW) of the network (default: that of the NeDO release)")
parser.add_argument("--light", choices=LIGHTS, default="sun",
                    help="the light at the start: sun or top, a light in the room that casts shadows on everything, or "
                         "none, a light that follows the camera (default: %(default)s)")
# Before Warp starts: --help and argument errors need no GPU. Imported, the module has the defaults.
args = parser.parse_args(None if __name__ == "__main__" else [])
for name in ("resolution", "steps", "iterations", "density", "stretch"):
    if not 0.0 < getattr(args, name) < math.inf:
        parser.error(f"--{name} must be above 0")
if not 0.0 <= args.bend < math.inf:
    parser.error("--bend must be 0 or more")


def choice(name, default, *choices):
    """The value of an environment variable, or its default where it is not set or empty."""
    value = (os.environ.get(name) or default).lower()
    if value not in choices:
        raise ValueError(f"{name}={value}: choose one of {', '.join(choices)}")
    return value


def number(name, default, least, most=sys.float_info.max):
    value = float(os.environ.get(name) or default)
    if not least <= value <= most:
        raise ValueError(f"{name}={value}: a number of {least} or more" + (f", {most} at most" if most < 1e9 else ""))
    return value


# The scene's pace by the clock (shaderbang/warp/nedo/pace.py). 0: every drawn frame runs --steps time steps, however
# long it stays on the display. Otherwise a frame runs the time steps that have become due since the last one, --steps
# at most, and what counts per frame (the sphere's limits, the cuts) counts by their share.
nedoPace = number("NEDO_PACE", 2.0, 0.0)
# The flat face rests on the cloth under it, one contact radius for each layer (SphereConfig.thick), and an edge of the
# cloth that enters the sphere through the face is pushed out round its rim (SolverConfig.face_edges).
sphereThick = choice("NEDO_SPHERE_THICK", "1", "0", "1") == "1"
# Tearing: once every --steps time steps, every edge whose stretch across it passes tearStretch is cut
# (shaderbang/warp/nedo/tear.py). tearStretch is fitted so that ordinary play cuts nothing; it is not the strength of a
# real cloth.
nedoTear = choice("NEDO_TEAR", "1", "0", "1") == "1"
tearStretch = number("NEDO_TEAR_STRETCH", 6.0, 2.0, 12.0)
# Rows that the solver keeps for more vertices and edges than the whole cloth has: a cut is written into them, and the
# solver goes on. Past that room it is made anew, with twice the room.
tearRoom = 512
# A pull that the cloth holds the other way (another pointer pulls away from it, or the sphere presses the cloth to the
# ground behind it) also pulls the cloth around its patch, out to that many times fingerRadius (Cloth._held_pulls).
# Through its patch alone, whose pull is bounded, two fingers could not tear the sheet between them, and a patch held
# harder would tear out at its rim.
nedoPullHeld = number("NEDO_PULL_HELD", 3.0 if nedoTear else 1.0, 1.0)
# A webbing sewn onto the border: the triangles within hemWidth of it also pull along the border (Cloth._hem).
nedoHem = choice("NEDO_HEM", "1", "0", "1") == "1"
hemWidth = 0.06    # [m]
hemWebbing = 0.8   # what the webbing weighs [kg/m^2]: 48 g a metre, about a polyester strap of that width
# The sphere's mass [kg] at its start radius of 0.5 m; it follows the cube of the radius. 0: it has none, and goes where
# the hand sends it and stops with it. With one, the sphere that no hand holds keeps the motion and the spin that its
# last held frames gave it (shaderbang/warp/nedo/sphere.py).
nedoSphereMass = number("NEDO_SPHERE_MASS", 2.0, 0.0, math.inf)

gravity = 9.80665  # [m/s^2], along -y
frameTime = 1.0 / 30.0  # [s]
epsilon = sys.float_info.epsilon

# A pointer's target stays `thickness` outside the sphere, and seen from below the ground a pointer drags cloth within
# 2 x thickness of the ground along it (Cloth._pointer_target) [m].
thickness = 0.001

# A touch or a click grabs every cloth particle within fingerRadius of the picked point, on the same sheet, and the
# pointer pulls them through springs (Cloth.update_anchors): a fingertip patch. At most maxGrabs pointers pull at once,
# with maxGrabMembers particles over all of their patches.
fingerRadius = 0.08
maxGrabs = 8
maxGrabMembers = 4096
# Stiffness of a pull per area of its patch [N/m^3], and farthest the pointer leads the cloth [m]: together with the
# patch's area, about 0.02 m^2, they bound the force of a pull to about 250 N. More would stretch the cloth at the rim
# of the patch further; less would leave it farther behind the pointer.
pullStiffness = 6.0e4
pullReach = 0.22

# The camera's near clipping plane [m], where a pointer's ray starts (ray_from_screen). With a plane ten times nearer,
# the depth buffer does not tell two layers of cloth in contact apart at a few metres.
nearPlane = 0.1

sphereLargest = 1.25  # the radius that a pinch can give the sphere [m]

light = args.light  # the light in use, from the next frame drawn on (key L)

wp.init()
wp.set_device("cuda")
wp.set_module_options({"enable_backward": False})


# The cloth


class State(Flag):
    RUN = auto()        # the simulation runs (P)
    STEP = auto()       # one step, also while paused (Space / Right)
    TIME_STEP = auto()  # a step is one time step of the solver, not a frame (S)
    WIREFRAME = auto()  # the cloth is drawn as lines (W)
    THROUGH = auto()    # the anchors show dimly through what hides them (X)


state = State.RUN


class AnchorFlag(Flag):
    ACTIVE = auto()
    SELECTED = auto()
    LOCKED = auto()


@dataclass
class Particle:
    id: int
    screen: wp.vec2
    depth: float
    flags = AnchorFlag.ACTIVE
    origin: wp.vec2 = field(init=False)
    time: float = field(init=False)
    # The rest of its fingertip patch: (particle id, world offset from this particle when it was grabbed, or when the
    # drag of a locked anchor started). The pointer pulls each toward its place around it: one vertex alone would pull
    # the cloth through the few edges around it.
    group: list = field(default_factory=list)
    # False from a press on a locked anchor until the pointer moves or the anchor is unlocked (Delete): its patch stays
    # held meanwhile, and the pull then starts from there (Cloth.update_anchors).
    pulling: bool = True
    # The world offset of the pointer's ray that takes it through the primary particle where the drag of a
    # locked anchor started (None for a grab: its ray as it is).
    shift: Optional[wp.vec3] = None

    def drag(self) -> "Particle":
        self.origin = wp.vec2(self.screen)
        self.time = time.time()
        return self

    def still(self) -> bool:
        """The pointer is where it pressed, within the pixel of a click."""
        return wp.length(self.screen - self.origin) < 1.0

    def click(self) -> bool:
        return self.still() and time.time() - self.time < 0.5

    def drop(self):
        self.flags &= ~(AnchorFlag.ACTIVE | AnchorFlag.LOCKED)


class Cloth(Input):
    """A square cloth on a grid of ``num_x`` by ``num_y`` cells of side ``spacing``, two triangles a cell, flat at
    height ``y_offset`` at the start, advanced by the NeDO solver, grabbed and pulled by the pointers. The solver works
    on the device; the host keeps pinned copies of the positions and of the inverse masses (``hostPos``,
    ``hostInvMass``), which the pointers read and edit between frames.

    - A grab holds nothing. The pointer pulls its fingertip patch through springs, one per vertex toward that vertex's
      place around the pointer, and leads it by a limited distance: the patch is cloth like the rest, stops at other
      cloth, at the sphere and at the ground, and trails the pointer when the cloth resists.
    - Only a locked anchor holds vertices: its patch, where it was when it was locked, also while a pointer presses it
      without moving. A drag of it pulls the patch from where it is. A lock does not hold off the sphere: one that moves
      over a locked patch pushes it out of its way, and the patch is then held as the sphere left it.
    - The sphere and the ground are colliders of the solver: a penalty with friction inside the contact radius, and a
      truncation that no step of the cloth passes.
    - The cloth gets out of the way of a moving sphere in a few bounded hops per time step. So the sphere's speed is
      limited; within that it goes where it is sent, and pushes the cloth aside (shaderbang/warp/nedo/sphere.py).
    """

    def __init__(self, y_offset, num_x, num_y, spacing):
        super().__init__("cloth")

        self.spacing = spacing
        self.anchors: list[Particle] = []
        self.activeGrabs = []  # (pointer, ids, offsets) of each pull of the frame, see update_anchors
        self.heldWeights = {}  # the springs' factors of the pulls held the other way, by ids[0] (_held_pulls)

        ids = np.arange((num_x + 1) * (num_y + 1), dtype=np.int32).reshape(num_x + 1, num_y + 1)
        x, z = np.meshgrid((np.arange(num_x + 1) - 0.5 * num_x) * spacing,
                           (np.arange(num_y + 1) - 0.5 * num_y) * spacing, indexing="ij")
        pos = np.stack((x, np.full_like(x, y_offset), z), axis=-1).reshape(-1, 3)
        id0, id1, id2, id3 = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
        self.hostTriIds = np.stack((id0, id1, id2, id0, id2, id3), axis=-1).reshape(-1, 3)
        self.numParticles, self.numTris = len(pos), len(self.hostTriIds)
        # The place in the grid of each vertex, or of the one that it is a copy of (a tear doubles vertices)
        self.row, self.col = np.divmod(np.arange(self.numParticles), num_y + 1)

        self.restPos = wp.array(pos, dtype=wp.vec3)
        self.hostInvMass = wp.ones(self.numParticles, dtype=float, device="cpu", pinned=True)
        self.hostPos = wp.array(pos, dtype=wp.vec3, device="cpu", pinned=True)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)  # (numTris, 3)

        # Made by prepare():
        self.driver = None   # the solver
        self.pos = None      # its positions
        self.border = None   # with NEDO_HEM: half the rest sheet's side and the band's width
        self.pace = None     # with NEDO_PACE: the time steps of each frame
        self.tearing = None  # with NEDO_TEAR: the cuts

        self.meshChanges = 0  # how many times the mesh changed (a tear, or a reset of a torn cloth)
        self._ending = None   # with NEDO_PACE, the last picture's end on the device's clock (post_render)
        self._stalled = False

        print(f"{self.numParticles} vertices, {self.numTris} triangles")

    def _hem(self):
        """The webbing of `Material` sewn onto the border (NEDO_HEM): the rows of cells within hemWidth of it, one at
        least.

        Its stiffness is worked out from what it has to hold. Cloth bursts round a sphere of radius r where its tension,
        about mu times its stretch, passes mu tearStretch along the ring in which the cone of cloth leaves the sphere:
        a pull of 2 pi r mu tearStretch at most. The corners share it, unevenly; one of them takes up to half when the
        sphere comes at the sheet toward it. The two webbings that meet there carry it at a stretch halfway from their
        rest length to the one that tears: the cloth sewn to them, which follows their stretch, then holds too."""
        rest = self.restPos.numpy()
        width = max(1, round(hemWidth / self.spacing)) * self.spacing
        self.border = float(rest[:, 0].max()), width  # for the drawing: the same triangles
        return sewn_border(rest, self.hostTriIds, width, load=math.pi * sphereLargest * args.stretch * tearStretch,
                           stretch=0.5 * (1.0 + tearStretch), weight=hemWebbing / args.density)

    def prepare(self):
        """Make the solver, compile its kernels and capture the graph of a frame: before run() takes the display, which
        would otherwise show nothing meanwhile."""
        # Pairs are searched within the query radius. Below 0.7 spacings a flat sheet lists no pair with
        # itself; the contact radius must stay inside what one truncated step leaves of that radius.
        gamma = 0.85
        query_radius = min(0.02, 0.6 * self.spacing)
        self.contactRadius = min(0.002, (1.0 - gamma) * query_radius)
        self.driver = ClothDriver(
            self.restPos.numpy(), self.hostTriIds, steps=args.steps, iterations=args.iterations, frame_dt=frameTime,
            material=Material(density=args.density, tri_ke=args.stretch, tri_ka=2.0 * args.stretch, edge_ke=args.bend,
                              **(self._hem() if nedoHem else {})),
            weights=args.weights, gravity=gravity,
            pull_stiffness=pullStiffness, pull_reach=pullReach, pull_wake=True, max_grabs=maxGrabs,
            max_members=maxGrabMembers, dat_gamma=gamma, query_radius=query_radius,
            contact_radius=self.contactRadius, cloth_friction=0.4, face_edges=sphereThick,
            stack=True, held_out=True, room=tearRoom if nedoTear else 0,
            search_again=nedoTear,  # cloth that can tear is not left stretched by vertices that wait
            # The search for the few runs between the iterations of a step: with one iteration it never runs, and
            # its bound of one ball a step would hold the cloth back alone.
            search_few=args.iterations > 1,
            **dict(zip(("damping_rate", "smoothing_rate", "sleep_speed", "sleep_rate"),
                       dampingPresets[args.damping])))
        # The solver's arrays are the cloth's: picking and drawing read them (with room for the cuts, it has more rows).
        self.pos = self.driver.positions[:self.numParticles]
        kernels = [Cloth.cast_ray.module]
        if nedoPace > 0.0:
            loop = "free" if args.async_page_flip else "ahead" if args.triple_buffer else "wait"
            self.pace = Pace(nedoPace, self.driver.config.dt, self.driver.steps, loop=loop)
        if nedoTear:
            self.tearing = tear.Tearing(self.restPos.numpy(), self.hostTriIds, tearStretch, every=self.driver.steps)
            kernels += [tear.stretch_across.module, pieces.Pieces.module]
        self.driver.load_kernels(*kernels)
        sphere.attach(self.driver)
        self.driver.record(every=self.pace is not None)

    def pre_render(self, **kwargs):
        if self.pace is not None:
            if self._ending is not None:
                clock, device, query = self._ending
                glGetQueryObjecti64v(query, GL_QUERY_RESULT, drawn := np.zeros(1, dtype=np.int64))
                self.pace.end(clock + 1.0e-9 * int(drawn[0] - device[0]))
            self.pace.begin()
        self.update_anchors()
        if self.pace is not None and State.RUN in state and State.TIME_STEP not in state:
            self.simulate(steps=self.pace.steps(), running=True)
            return
        if self.pace is not None:
            self.pace.skip()
        if state & (State.RUN | State.STEP):
            self.simulate(steps=1 if State.TIME_STEP in state else None)

    def render(self, **kwargs):
        host_pos = self.hostPos.numpy()
        look.draw_cloth(self, [(host_pos[anchor.id], AnchorFlag.SELECTED in anchor.flags) for anchor in self.anchors
                               if anchor.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)], State.THROUGH in state)

    def post_render(self, **kwargs):
        if self.pace is None:
            return
        # When the picture will be drawn, for the next frame to read by the device's clock, set here beside the pace's.
        # Not waited for: the touch screen's events wait for the end of this callback, and the display's loop, which
        # waits for the picture next, leaves them that time to come in.
        query = self._ending[2] if self._ending is not None else int(glGenQueries(1)[0])
        glQueryCounter(query, GL_TIMESTAMP)
        glGetInteger64v(GL_TIMESTAMP, device := np.zeros(1, dtype=np.int64))  # PyOpenGL's own array is one of doubles
        self._ending = self.pace.clock(), device, query

    def reset(self):
        for anchor in self.anchors:
            anchor.flags &= ~(AnchorFlag.ACTIVE | AnchorFlag.LOCKED)
        if self.tearing is not None and self.tearing.torn:  # the whole cloth again
            self.tearing.reset()
            self._remesh(np.arange(len(self.tearing.rest)), self.tearing.rest)
        wp.copy(self.hostPos, self.restPos)
        wp.synchronize_device(self.pos.device)  # hostPos is read on the host by the next frame
        self.driver.reset()

    def drag_anchor(self, screen_x, screen_y) -> Optional[Particle]:
        origin, direction = ray_from_screen(screen_x, screen_y)
        host_pos = self.hostPos.numpy()

        # The closest locked anchor that the ray meets in front of its start, and that no pointer drags already: two
        # pointers would share its one target. Neither cloth nor the sphere before it keeps the press from it: a drag
        # can leave an anchor under a heap of cloth, and the key X shows it there.
        near_anchor: Optional[Particle] = None
        min_anchor_dist = None
        for anchor in self.anchors:
            if anchor.flags & AnchorFlag.LOCKED and not anchor.flags & AnchorFlag.ACTIVE:
                dist = ray_to_sphere(origin, direction, wp.vec3f(host_pos[anchor.id]), fingerRadius)
                if dist and dist[0] + dist[1] > 0.0 and (min_anchor_dist is None or dist[0] < min_anchor_dist):
                    min_anchor_dist = dist[0]
                    near_anchor = anchor
        if near_anchor:
            near_anchor.flags |= AnchorFlag.ACTIVE
            near_anchor.screen = wp.vec2(screen_x, screen_y)
            near_anchor.pulling = False  # held where it is until the pointer moves (update_anchors)
            return near_anchor.drag()

        # The pressed particle and its depth: the first unclaimed vertex of the closest triangle that the ray hits, or
        # else the frontmost unclaimed particle within fingerRadius of the ray (smallest depth, the distance to the ray
        # as a mild tiebreak). A finger has area: a press on the visible edge of the fabric can miss every triangle by a
        # few millimetres.
        face, depth = wp.empty(1, dtype=wp.int32), wp.empty(1, dtype=float)
        wp.launch(kernel=Cloth.cast_ray, dim=1, inputs=[self.driver.ray_mesh(), origin, direction],
                  outputs=[face, depth])
        tri_id = int(face.numpy()[0])
        claimed = self._claimed(self.anchors)
        free = [int(k) for k in self.hostTriIds[tri_id] if int(k) not in claimed] if tri_id >= 0 else []
        if free:
            particle_id, grab_depth = free[0], float(depth.numpy()[0])
        else:
            rel = host_pos - np.array(origin, dtype=np.float64)
            t = rel @ np.array(direction, dtype=np.float64)
            perp2 = np.einsum('ij,ij->i', rel, rel) - t * t
            near = (t > 0.0) & (perp2 < fingerRadius * fingerRadius)
            near[list(claimed)] = False
            idx = np.nonzero(near)[0]
            if not len(idx):
                return None
            particle_id = int(idx[np.argmin(t[idx] + 2.0 * np.sqrt(np.maximum(perp2[idx], 0.0)))])
            grab_depth = float(t[particle_id])

        # No grab if the sphere is hit by the ray before any fabric
        dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius)
        if dist and 0.0 < dist[0] < grab_depth:
            return None

        anchor = Particle(id=particle_id, screen=wp.vec2(screen_x, screen_y), depth=grab_depth)
        anchor.group = self._fingertip_patch(particle_id, host_pos, claimed)
        self.anchors.append(anchor)
        return anchor.drag()

    @staticmethod
    def _claimed(anchors):
        """The vertices of the anchors' patches: a vertex follows one pointer, or stays with one lock."""
        return {vertex for anchor in anchors for vertex in (anchor.id, *(mid for mid, _ in anchor.group))}

    def _fingertip_patch(self, particle_id, host_pos, claimed):
        """The other particles of a fingertip's patch around ``particle_id``, but the ``claimed`` ones: those within
        fingerRadius of it, and no farther in the grid either, which keeps to its sheet (a ball also holds the layers
        folded behind it). Returns a list of (particle id, world offset from ``particle_id``)."""
        offset = host_pos - host_pos[particle_id]
        near = np.einsum('ij,ij->i', offset, offset) < fingerRadius * fingerRadius
        ring = int(np.ceil(fingerRadius / self.spacing))
        near &= (np.abs(self.row - self.row[particle_id]) <= ring) & (np.abs(self.col - self.col[particle_id]) <= ring)
        near = self._joined(particle_id, near)  # the side of a cut that the finger is on
        near[[particle_id, *claimed]] = False
        return [(int(mid), wp.vec3f(*offset[mid])) for mid in np.nonzero(near)[0]]

    def lock_corners(self):
        """Lock the cloth where it is at its four corners (key N): at each, the vertex one cell inside both borders
        with its fingertip patch, as an anchor that a pointer has grabbed there and locked: it is moved, selected
        and removed as one. A corner whose vertex a pointer or a lock has already is left as it is."""
        host_pos = self.hostPos.numpy()
        # an anchor released in this frame (R, Delete) is dropped by update_anchors, after the keys
        claimed = self._claimed(a for a in self.anchors if a.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED))
        for row in (1, self.row.max() - 1):
            for col in (1, self.col.max() - 1):
                # of a torn corner's copies of that vertex, the first
                vertex = int(np.argmax((self.row == row) & (self.col == col)))
                if vertex in claimed:
                    continue
                anchor = Particle(id=vertex, screen=wp.vec2(0.0, 0.0), depth=0.0)  # a pointer that moves it sets both
                anchor.flags = AnchorFlag.LOCKED
                anchor.group = self._fingertip_patch(vertex, host_pos, claimed)
                claimed |= self._claimed([anchor])
                self.anchors.append(anchor)

    def update_anchors(self):
        """The pulls of the pointers for this frame (activeGrabs) and the vertices the locked anchors hold
        (hostInvMass); anchors that are neither active nor locked any more are dropped."""
        inv_mass = self.hostInvMass.numpy()
        pos = self.hostPos.numpy()
        self.activeGrabs = []

        for particle in self.anchors:
            # A locked anchor that a pointer presses stays held, so that a click does not move it, until the
            # pointer moves (or it is unlocked: Delete); its pull then starts from where it is.
            if (particle.flags & AnchorFlag.ACTIVE and not particle.pulling
                    and not (particle.flags & AnchorFlag.LOCKED and particle.still())):
                self._pull_from_here(particle, pos)
            ids = np.array([particle.id] + [mid for mid, _ in particle.group], dtype=np.int32)
            # A grab holds nothing: the pointer pulls its fingertip patch through springs (ClothDriver.frame).
            # Only a locked anchor holds vertices: its whole patch, where it is.
            pulled = particle.flags & AnchorFlag.ACTIVE and particle.pulling
            held = particle.flags & AnchorFlag.LOCKED and not pulled
            inv_mass[ids] = 0.0 if held else 1.0
            if pulled:
                offsets = np.array([(0.0, 0.0, 0.0)] + [tuple(off) for _, off in particle.group], dtype=np.float32)
                pointer = np.array(self._pointer_target(particle, pos), dtype=np.float64)
                self.activeGrabs.append((pointer, ids, offsets))
        self.heldWeights = {}
        if nedoPullHeld > 1.0 and self.activeGrabs:
            self.activeGrabs = self._held_pulls(pos)

        self.anchors[:] = [anchor for anchor in self.anchors if anchor.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)]

    def _held_pulls(self, pos):
        """The pulls of this frame (activeGrabs), those that the cloth holds the other way taking more of it: every
        vertex within nedoPullHeld times fingerRadius of the pressed one in the cloth's rest layout, joined to it,
        that no other pointer or lock has, each pulled by the pointer's lead from where it is (its offset is where
        it is now: its springs keep no shape), with a stiffness falling from the patch's own at fingerRadius to
        none at the outer radius (heldWeights): no step in the pull where it ends. Held the other way: by another
        pointer that pulls away from this one, or the sphere that presses the cloth to the ground (cloth inside
        its ball, under its face), on the side the pull leaves. A lock does not count as holding a pull: its patch,
        which is held still, would tear out at its rim."""
        x = pos.astype(np.float64)
        heres = [(x[ids] - offsets).mean(axis=0) for _, ids, offsets in self.activeGrabs]
        leads = [goal - here for (goal, _, _), here in zip(self.activeGrabs, heres)]
        claimed = np.zeros(self.numParticles, dtype=bool)
        for _, ids, _ in self.activeGrabs:
            claimed[ids] = True
        claimed[list(self._claimed(a for a in self.anchors if a.flags & AnchorFlag.LOCKED
                                   and not (a.flags & AnchorFlag.ACTIVE and a.pulling)))] = True
        holds = []
        center = np.array(sphere.center, dtype=np.float64)
        radius = float(sphere.radius)
        if center[1] < radius + self.contactRadius:
            under = x[x[:, 1] < float(sphere.face) + self.contactRadius] - center
            if (np.einsum('ij,ij->i', under, under) < radius * radius).any():
                holds.append(center)
        inner, outer = fingerRadius / self.spacing, nedoPullHeld * fingerRadius / self.spacing  # [cells]
        grabs = []
        for k, (goal, ids, offsets) in enumerate(self.activeGrabs):
            here, lead = heres[k], leads[k]
            held = any(lead @ (here - there) > 0.0 for there in holds) or any(
                j != k and lead @ (here - heres[j]) > 0.0 and leads[j] @ (heres[j] - here) > 0.0
                for j in range(len(heres)))
            if held:
                p = int(ids[0])
                dist = np.hypot(self.row - self.row[p], self.col - self.col[p])
                ring = (dist < outer) & ~claimed
                among = ring.copy()
                among[ids] = True
                more = np.nonzero(ring & self._joined(p, among))[0]
                claimed[more] = True
                fall = np.clip((outer - dist[more]) / max(outer - inner, 1.0e-6), 0.0, 1.0)
                self.heldWeights[p] = np.concatenate((np.ones(len(ids)), fall))
                ids = np.concatenate((ids, more.astype(ids.dtype)))
                offsets = np.concatenate((offsets, (x[more] - here).astype(offsets.dtype)))
            grabs.append((goal, ids, offsets))
        return grabs

    def _pull_from_here(self, particle, pos):
        """Start the pull of a pressed anchor that was locked from where its patch is now: the ray of the
        press point, with this frame's camera, is shifted to go through the primary particle, whose depth along
        it becomes the anchor's, so that the target leaves the particle by what the pointer moves from there;
        the patch's members are pulled toward the shape they have now."""
        origin, direction = ray_from_screen(*particle.origin)
        center = pos[particle.id]
        here = wp.vec3(*center)
        particle.depth = wp.dot(here - origin, direction)
        particle.shift = here - (origin + direction * particle.depth)
        particle.group = [(mid, wp.vec3f(*(pos[mid] - center))) for mid, _ in particle.group]
        particle.pulling = True

    def _pointer_target(self, particle, pos):
        """Where the pointer sends a grabbed particle: the point of its screen ray (shifted for a dragged locked
        anchor) at the particle's depth, after the depth rules (near side of the sphere, ground)."""
        origin, direction = ray_from_screen(*particle.screen)
        if particle.shift is not None:
            origin = origin + particle.shift

        # Keep the target on the camera side of the sphere: a depth inside the sphere goes to its near side,
        # even when the far side is nearer. Cloth hanging beside the sphere is grabbed at about the depth of
        # its centre; sent to the far side, its patch would orbit behind the sphere while the sheet wraps the
        # front. A grab behind the sphere (beyond its far side) is left alone.
        dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius + thickness)
        if dist and dist[0] < particle.depth < dist[1]:
            particle.depth = dist[0]

        # Check intersection with the ground
        if wp.abs(direction[1]) > 1e-3:
            depth = -origin[1] / direction[1]
            if camera.pos[1] >= 0.0 and 0.5 < depth < particle.depth:
                particle.depth = depth
            elif (camera.pos[1] < 0.0
                  and wp.abs(pos[particle.id][1]) <= 2.0 * thickness
                  and depth > particle.depth):
                particle.depth = depth

        return origin + direction * particle.depth

    def simulate(self, steps=None, running=False):
        """One frame, or ``steps`` time steps of it: one by hand in the time-step mode (S), or, with ``running``, those
        that the clock has made due (NEDO_PACE)."""
        driver = self.driver
        count = driver.steps if steps is None else max(min(int(steps), driver.steps), 1)
        sphere.start_frame(count, by_hand=count < driver.steps and not running)
        if running:
            began, usual, grown = self.pace.clock(), driver.recorded(count), driver.grown
        driver.frame(self.hostPos, self.hostInvMass, self.activeGrabs, steps=count,
                     weights=self.heldWeights if self.activeGrabs else None)
        sphere.end_frame()
        if driver.stalled and not self._stalled:
            print("cloth: more cloth pairs than the solver can list; the cloth stands still until it is reset")
        self._stalled = driver.stalled
        # Where the frame ends: cloth that the sphere or the ground holds inside is not cut.
        searched = (self.tearing is not None
                    and self.tearing.ran(count, self.pos, driver.solver.colliders[count - 1]))
        # hostPos is pinned: the copy back is asynchronous and host readers do not wait for it.
        wp.synchronize_stream()
        if running:
            self.pace.ran(count, self.pace.clock() - began, usual and driver.grown == grown)
            began = self.pace.clock()
        if self.tearing is not None:
            if searched:
                torn = self.tearing.cut(self.tearing.found()[0], self.hostPos.numpy())
                if torn is not None:
                    self._remesh(*torn)
            if running:
                self.pace.look(self.tearing.until_search, self.pace.clock() - began if searched else None)

    def _remesh(self, origin, positions):
        """Go on with the mesh of `tearing`: vertex i of it is vertex origin[i] of the last one or a copy of it, at
        ``positions``. A copy is free (a locked anchor holds the vertex it is a copy of); each pointer keeps the
        part of its patch that is still joined to the vertex it pressed, and the rest of the patch is free. An
        anchor on a copy that a reset takes away is dropped, and its patch is free."""
        count = len(origin)
        inverse_mass = self.hostInvMass.numpy()[origin]
        inverse_mass[self.numParticles:] = 1.0
        self.hostPos = wp.array(positions, dtype=wp.vec3, device="cpu", pinned=True)
        self.hostInvMass = wp.array(inverse_mass, dtype=float, device="cpu", pinned=True)
        self.hostTriIds = np.ascontiguousarray(self.tearing.faces, dtype=np.int32)
        self.numParticles, self.numTris = count, len(self.hostTriIds)
        self.row, self.col = np.divmod(self.tearing.root, self.col.max() + 1)
        self.restPos = wp.array(self.tearing.rest, dtype=wp.vec3)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)
        self.driver.remesh(self.hostTriIds, origin, positions=positions)
        self.pos = self.driver.positions[:count]
        self.meshChanges += 1
        free = self.hostInvMass.numpy()  # a vertex that leaves a locked patch is free, as a copy is
        for anchor in self.anchors:
            group = [(mid, off) for mid, off in anchor.group if mid < count]
            joined = np.zeros(count, dtype=bool)
            if anchor.id < count:
                members = np.zeros(count, dtype=bool)
                members[[anchor.id] + [mid for mid, _ in group]] = True
                joined = self._joined(anchor.id, members)
            else:  # a copy that a reset took away
                anchor.drop()
            free[[mid for mid, _ in group if not joined[mid]]] = 1.0
            anchor.group = [(mid, off) for mid, off in group if joined[mid]]
        # Only vertices of this mesh: update_anchors indexes the host arrays with the anchors' vertices.
        self.anchors[:] = [anchor for anchor in self.anchors if anchor.id < count]

    def _joined(self, vertex, among):
        """The vertices of the mask ``among`` that edges of a torn mesh between vertices of ``among`` join to
        ``vertex``; all of them on the whole cloth."""
        if self.tearing is None or not self.tearing.torn:
            return among
        return self.driver.model.joined(vertex, among)

    @staticmethod
    @wp.kernel
    def cast_ray(mesh: wp.uint64,
                 origin: wp.vec3,
                 direction: wp.vec3,
                 face: wp.array(dtype=wp.int32),
                 depth: wp.array(dtype=float)):
        query = wp.mesh_query_ray(mesh, origin, direction, 1.0e6)
        face[0] = query.face if query.result else -1
        depth[0] = query.t


# The scene


class Scene(Input):

    def __init__(self):
        super().__init__("scene")

    def init(self, width, height):
        glViewport(0, 0, width, height)

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)

        # The fixed-function light, for the anchors alone: the rest is drawn by shaders
        glEnable(GL_COLOR_MATERIAL)
        glLightModelf(GL_LIGHT_MODEL_LOCAL_VIEWER, GL_TRUE)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.2, 0.2, 0.2, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_POSITION, [10.0, 10.0, 10.0, 0.0])
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 50.0)

        global look
        look = Look()

    def render(self, frame, time):
        if frame == 30:
            # What the start made lives until the exit: set aside, it no longer makes Python's full garbage collections
            # hold a frame up.
            gc.freeze()
        look.draw_background()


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


class Ground(Input):

    def __init__(self):
        super().__init__("ground")

    def render(self, frame, time):
        look.draw_ground(cloth, sphere, State.WIREFRAME in state)


class Sphere(SphereBody, Input):

    def __init__(self, center: wp.vec3, radius: float):
        Input.__init__(self, "sphere")
        SphereBody.__init__(self, center, radius, SphereConfig(thick=sphereThick, mass=nedoSphereMass))
        self.quat = quat_from_unit_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 1.0, 0.0))

    def gesture(self, fingers: int, dx: float, dy: float, scale: float, theta: float, height: float):
        """The hand on the sphere in this frame (see `hand`), on a screen of that ``height``: 4 fingers move it, 5 or
        more turn and resize it."""
        self.held = fingers
        if fingers == 4:
            self.translate(0.002 * dx * camera.right - 0.002 * dy * camera.up + 1.5 * (1.0 - scale) * camera.forward)
        else:
            qr = wp.quat_from_axis_angle(camera.forward, wp.PI * theta)
            qx = wp.quat_from_axis_angle(camera.up, wp.TAU * dx / height)
            qy = wp.quat_from_axis_angle(camera.right, wp.TAU * dy / height)
            self.rotate(qx * qy * qr)
            # Of the radius the sphere is asked to have: while paused, the pinches of several frames add up.
            asked = self.radius + self.dr
            self.resize(wp.clamp(asked * scale, 0.25, sphereLargest) - asked)

    def render(self, **kwargs):
        look.draw_sphere(self, not state & (State.RUN | State.STEP), self.next_face)

    def post_render(self, **kwargs):
        if state & (State.RUN | State.STEP):
            self.commit()
        elif self.held:  # paused: a hand that moves the sphere places it
            self.placed = True


# The input devices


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


def hand(slots) -> tuple[float, float, float, float]:
    """The gesture of several fingers in this frame: the mean of their moves, and the scale and the rotation about their
    centre that the rest of their moves makes."""
    n = len(slots)
    cx, cy = sum(slot.touchX for slot in slots) / n, sum(slot.touchY for slot in slots) / n
    dx, dy = sum(slot.deltaX for slot in slots) / n, sum(slot.deltaY for slot in slots) / n
    for slot in slots:
        slot.prevX += dx
        slot.prevY += dy
    scale, theta, _, _ = homothety_and_rotation(slots, center=(cx, cy))
    return dx, dy, scale, theta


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
            dx, dy, scale, theta = hand(slots)
            if n < 4:
                camera.track(dx, dy)
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            else:
                sphere.gesture(n, dx, dy, scale, theta, self.resolution[1])


class Trackpad(shaderbang.input.MultiTouch[TouchSlot]):

    def __init__(self):
        super().__init__("trackpad")

    def pre_render(self, **kwargs):
        slots = [slot for slot in self.slots if slot.drag]
        n = len(slots)
        if n > 1:
            dx, dy, scale, theta = hand(slots)
            if n == 2:
                camera.orbit(dx, dy, 0.5 / self.resolution[1])
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            elif n == 3:
                camera.track(dx, dy)
                camera.dolly_scale(scale)
                camera.rotate(wp.sign(camera.pos[1]) * theta, 0.0)
            else:
                sphere.gesture(n, dx, dy, scale, theta, self.resolution[1])


class Keyboard(shaderbang.input.Keyboard):

    def __init__(self):
        super().__init__("keyboard")

    def pre_render(self, **kwargs):
        global state, light
        if self.pressed(EV_KEY.KEY_P):
            state ^= State.RUN
        if self.pressed(EV_KEY.KEY_R):
            wp.synchronize_stream()
            cloth.reset()
        if self.pressed(EV_KEY.KEY_S):
            state ^= State.TIME_STEP
        if self.pressed(EV_KEY.KEY_W):
            state ^= State.WIREFRAME
        if self.pressed(EV_KEY.KEY_L):
            light = LIGHTS[(LIGHTS.index(light) + 1) % len(LIGHTS)]
        if self.pressed(EV_KEY.KEY_X):
            state ^= State.THROUGH
        if self.down(any, EV_KEY.KEY_RIGHT, EV_KEY.KEY_SPACE):
            state |= State.STEP
        if self.down(any, EV_KEY.KEY_LEFTCTRL, EV_KEY.KEY_RIGHTCTRL) and self.pressed(EV_KEY.KEY_A):
            for anchor in cloth.anchors:
                anchor.flags |= AnchorFlag.SELECTED
        if self.pressed(any, EV_KEY.KEY_DELETE, EV_KEY.KEY_BACKSPACE):
            for anchor in filter(lambda a: AnchorFlag.SELECTED in a.flags, cloth.anchors):
                anchor.flags &= ~(AnchorFlag.LOCKED | AnchorFlag.SELECTED)
        if self.pressed(EV_KEY.KEY_N):
            wp.synchronize_stream()  # hostPos: where the corners are
            cloth.lock_corners()

    def post_render(self, **kwargs):
        global state
        state &= ~State.STEP


# Geometry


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
        quat = wp.quat(vec[0], vec[1], vec[2], rot)
    return wp.normalize(quat)


# The drawing

def srgb_to_linear(*srgb):
    return tuple(c ** 2.2 for c in srgb)


def unit(*v):
    length = math.sqrt(sum(c * c for c in v))
    return tuple(c / length for c in v)


def glsl_vec3(v):
    return "vec3({:.7f}, {:.7f}, {:.7f})".format(*v)


def gl_program(vertex: str, fragment: str, defines=()):
    """The program of two GLSL 1.20 sources, with the names ``defines`` defined in both (their #ifdef parts)."""
    program = glCreateProgram()
    defined = "".join(f"#define {name}\n" for name in defines)
    for kind, source in ((GL_VERTEX_SHADER, vertex), (GL_FRAGMENT_SHADER, fragment)):
        shader = glCreateShader(kind)
        glShaderSource(shader, source.replace("#version 120\n", "#version 120\n" + defined, 1))
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            raise RuntimeError(f"shader compile failed: {glGetShaderInfoLog(shader)}")
        glAttachShader(program, shader)
        glDeleteShader(shader)  # deleted with the program
    glLinkProgram(program)
    if not glGetProgramiv(program, GL_LINK_STATUS):
        raise RuntimeError(f"shader link failed: {glGetProgramInfoLog(program)}")
    return program


# The mesh that the cloth is drawn as


@wp.kernel
def half_edges(faces: wp.array2d(dtype=wp.int32), count: int, keys: wp.array(dtype=wp.int64),
               sides: wp.array(dtype=wp.int32)):
    # Side k of a face, from its corner k to the next: the key of its edge, the same from both faces
    side = wp.tid()
    a, b = faces[side // 3, side % 3], faces[side // 3, (side + 1) % 3]
    keys[side] = wp.int64(wp.min(a, b)) * wp.int64(count) + wp.int64(wp.max(a, b))
    sides[side] = side


@wp.kernel
def first_sides(keys: wp.array(dtype=wp.int64), first: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    first[slot] = 1 if slot == 0 or keys[slot] != keys[slot - 1] else 0


@wp.kernel
def list_edges(faces: wp.array2d(dtype=wp.int32), slots: int, keys: wp.array(dtype=wp.int64),
               sides: wp.array(dtype=wp.int32), number: wp.array(dtype=wp.int32), edges: wp.array(dtype=wp.vec4i),
               edge_of: wp.array(dtype=wp.int32)):
    # An edge: its two ends and the corners across it in its two faces, or -1 twice where it does not have two faces
    # (a border, or the lip of a tear)
    slot = wp.tid()
    side, edge = sides[slot], number[slot] - 1
    edge_of[side] = edge
    if slot > 0 and keys[slot] == keys[slot - 1]:
        return
    faces_here = int(1)
    while slot + faces_here < slots and keys[slot + faces_here] == keys[slot]:
        faces_here += 1
    across = wp.vec2i(-1, -1)
    if faces_here == 2:
        other = sides[slot + 1]
        across = wp.vec2i(faces[side // 3, (side + 2) % 3], faces[other // 3, (other + 2) % 3])
    edges[edge] = wp.vec4i(faces[side // 3, side % 3], faces[side // 3, (side + 1) % 3], across[0], across[1])


@wp.kernel
def list_neighbours(edges: wp.array(dtype=wp.vec4i), vertex: wp.array(dtype=wp.int32),
                    neighbour: wp.array(dtype=wp.int32)):
    # Both ends of an edge, each with the other (as -1 - other where the edge is a border)
    slot = wp.tid()
    edge = edges[slot // 2]
    other = edge[1 - slot % 2]
    vertex[slot] = edge[slot % 2]
    neighbour[slot] = other if edge[2] >= 0 else -1 - other


@wp.kernel
def list_starts(vertex: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    if slot == 0 or vertex[slot] != vertex[slot - 1]:
        start[vertex[slot]] = slot


@wp.kernel
def keep_corners(rest: wp.array(dtype=wp.vec3), low: wp.vec3, high: wp.vec3, start: wp.array(dtype=wp.int32)):
    # A corner of the whole sheet gets no neighbours: `split_vertices` leaves it where it is
    tid = wp.tid()
    x, z = rest[tid][0], rest[tid][2]
    if (x == low[0] or x == high[0]) and (z == low[2] or z == high[2]):
        start[tid] = -1


@wp.kernel
def split_faces(faces: wp.array2d(dtype=wp.int32), count: int, edge_of: wp.array(dtype=wp.int32),
                fine: wp.array2d(dtype=wp.int32)):
    tid = wp.tid()
    face, part = tid // 4, tid % 4
    ab, bc, ca = count + edge_of[3 * face], count + edge_of[3 * face + 1], count + edge_of[3 * face + 2]
    corners = wp.vec3i(ab, bc, ca)
    if part == 0:
        corners = wp.vec3i(faces[face, 0], ab, ca)
    elif part == 1:
        corners = wp.vec3i(ab, faces[face, 1], bc)
    elif part == 2:
        corners = wp.vec3i(ca, bc, faces[face, 2])
    for k in range(3):
        fine[tid, k] = corners[k]


@wp.kernel
def rest_places(rest: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    place[tid] = wp.vec2(rest[tid][0], rest[tid][2])


@wp.kernel
def split_places(count: int, edges: wp.array(dtype=wp.vec4i), place: wp.array(dtype=wp.vec2),
                 fine: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    if tid < count:
        fine[tid] = place[tid]
    else:
        edge = edges[tid - count]
        fine[tid] = 0.5 * (place[edge[0]] + place[edge[1]])


@wp.kernel
def split_vertices(count: int, edges: wp.array(dtype=wp.vec4i), start: wp.array(dtype=wp.int32),
                   vertex: wp.array(dtype=wp.int32), neighbour: wp.array(dtype=wp.int32), slots: int,
                   x: wp.array(dtype=wp.vec3), over: wp.array(dtype=float), fine_x: wp.array(dtype=wp.vec3),
                   fine_over: wp.array(dtype=float)):
    # Loop's rules, with his weights: an edge's new vertex; a vertex of the mesh, moved toward its neighbours; along a
    # border, the same from the border alone. The height over the sphere, `over`, goes along in proportion.
    tid = wp.tid()
    if tid >= count:
        edge = edges[tid - count]
        middle = 0.5 * (x[edge[0]] + x[edge[1]])
        if edge[2] >= 0:
            middle = 0.75 * middle + 0.125 * (x[edge[2]] + x[edge[3]])
        fine_x[tid] = middle
        fine_over[tid] = 0.5 * (over[edge[0]] + over[edge[1]])
        return
    fine_over[tid] = over[tid]
    around, along = wp.vec3(), wp.vec3()
    number, borders = int(0), int(0)
    slot = start[tid]
    while slot >= 0 and slot < slots and vertex[slot] == tid:
        other = neighbour[slot]
        if other < 0:
            along += x[-1 - other]
            borders += 1
        else:
            around += x[other]
        number += 1
        slot += 1
    if borders == 2:
        fine_x[tid] = 0.75 * x[tid] + 0.125 * along
    elif borders == 0 and number > 2:
        weight = 3.0 / 16.0 if number == 3 else 3.0 / (8.0 * float(number))
        fine_x[tid] = (1.0 - float(number) * weight) * x[tid] + weight * around
    else:
        fine_x[tid] = x[tid]  # where borders meet, the sheet's corners, and a vertex without a face


@wp.kernel
def over_sphere(x: wp.array(dtype=wp.vec3), center: wp.vec3, radius: float, over: wp.array(dtype=float)):
    tid = wp.tid()
    over[tid] = wp.length(x[tid] - center) - radius


@wp.kernel
def push_vertices_out(center: wp.vec3, radius: float, most: float, over: wp.array(dtype=float),
                      x: wp.array(dtype=wp.vec3)):
    # Rounded, cloth wound tight on the sphere sinks into it: it is kept as far over the sphere as the simulation has
    # it, or `most`. Down to `most` inside, by rounding, counts as on the surface; deeper cloth stays inside.
    tid = wp.tid()
    out = x[tid] - center
    distance = wp.length(out)
    least = radius + wp.clamp(over[tid], 0.0, most)
    if over[tid] > -most and distance < least and distance > 0.0:
        x[tid] = center + out * (least / distance)


@wp.func
def segment_distance(a: wp.vec3, b: wp.vec3):
    """How far the segment from ``a`` to ``b`` passes from the origin."""
    along = b - a
    return wp.length(a + along * wp.clamp(-wp.dot(a, along) / wp.max(wp.dot(along, along), 1.0e-20), 0.0, 1.0))


@wp.kernel
def triangle_scales(center: wp.vec3, radius: float, most: float, over: wp.array(dtype=float),
                    x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), scale: wp.array(dtype=float)):
    # The flat middle of a triangle whose corners are on the sphere lies in it, the deeper the larger the triangle: how
    # much each vertex is to go out from the centre for its triangles to touch the sphere from outside.
    tid = wp.tid()
    i, j, k = faces[tid, 0], faces[tid, 1], faces[tid, 2]
    a, b, c = x[i] - center, x[j] - center, x[k] - center
    if wp.min(over[i], wp.min(over[j], over[k])) <= -most:
        return  # cloth that is in the sphere
    side = wp.max(wp.length_sq(b - a), wp.max(wp.length_sq(c - b), wp.length_sq(a - c)))
    if wp.min(wp.length_sq(a), wp.min(wp.length_sq(b), wp.length_sq(c))) > radius * radius + side:
        return  # too far off
    n = wp.cross(b - a, c - a)
    u, v, w = wp.dot(wp.cross(a, b), n), wp.dot(wp.cross(b, c), n), wp.dot(wp.cross(c, a), n)
    if (u > 0.0 and v > 0.0 and w > 0.0) or (u < 0.0 and v < 0.0 and w < 0.0):
        nearest = wp.abs(wp.dot(a, wp.normalize(n)))
    else:
        nearest = wp.min(segment_distance(a, b), wp.min(segment_distance(b, c), segment_distance(c, a)))
    if nearest > 0.0 and nearest < radius:
        for corner in range(3):
            wp.atomic_max(scale, faces[tid, corner], radius / nearest)


@wp.kernel
def push_triangles_out(center: wp.vec3, scale: wp.array(dtype=float), x: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    if scale[tid] > 1.0:
        x[tid] = center + (x[tid] - center) * scale[tid]


@wp.kernel
def add_normals(x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), normals: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    a, b, c = faces[tid, 0], faces[tid, 1], faces[tid, 2]
    normal = wp.cross(x[b] - x[a], x[c] - x[a])  # not normalized: the shader does it for each pixel
    wp.atomic_add(normals, a, normal)
    wp.atomic_add(normals, b, normal)
    wp.atomic_add(normals, c, normal)


@wp.kernel
def unit_normals(normals: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    normals[tid] = wp.normalize(normals[tid])


def keep_over_sphere(x, faces, over, center, radius: float, most: float):
    """Move the drawn cloth ``x``, which is ``over`` the sphere by that much where the simulation has it, out of it."""
    wp.launch(push_vertices_out, dim=len(x), inputs=[center, radius, most, over, x])
    scale = wp.ones(len(x), dtype=float)
    wp.launch(triangle_scales, dim=len(faces), inputs=[center, radius, most, over, x, faces, scale])
    wp.launch(push_triangles_out, dim=len(x), inputs=[center, scale, x])


class Subdivision:
    """Each triangle of a mesh cut into four (Loop's subdivision): what depends on the mesh's faces alone."""

    def __init__(self, faces, count: int, rest, low, high):
        sides = 3 * len(faces)
        keys, order = wp.empty(2 * sides, dtype=wp.int64), wp.empty(2 * sides, dtype=wp.int32)
        wp.launch(half_edges, dim=sides, inputs=[faces, count, keys, order])
        wp.utils.radix_sort_pairs(keys, order, sides, end_bit=(count * count).bit_length())
        number, edge_of = wp.empty(sides, dtype=wp.int32), wp.empty(sides, dtype=wp.int32)
        wp.launch(first_sides, dim=sides, inputs=[keys, number])
        wp.utils.array_scan(number, number, inclusive=True)
        self.edges = wp.empty(int(number[-1:].numpy()[0]), dtype=wp.vec4i)
        wp.launch(list_edges, dim=sides, inputs=[faces, sides, keys, order, number, self.edges, edge_of])
        self.slots = 2 * len(self.edges)
        self.vertex = wp.empty(2 * self.slots, dtype=wp.int32)
        self.neighbour = wp.empty(2 * self.slots, dtype=wp.int32)
        wp.launch(list_neighbours, dim=self.slots, inputs=[self.edges, self.vertex, self.neighbour])
        wp.utils.radix_sort_pairs(self.vertex, self.neighbour, self.slots, end_bit=count.bit_length())
        self.start = wp.full(count, -1, dtype=wp.int32)
        wp.launch(list_starts, dim=self.slots, inputs=[self.vertex, self.start])
        wp.launch(keep_corners, dim=len(rest), inputs=[rest, low, high, self.start])
        self.source = count
        self.faces = wp.empty((4 * len(faces), 3), dtype=wp.int32)
        wp.launch(split_faces, dim=len(self.faces), inputs=[faces, count, edge_of, self.faces])
        self.count = count + len(self.edges)
        self.x = wp.zeros(self.count, dtype=wp.vec3)
        self.over = wp.zeros(self.count, dtype=float)

    def places(self, place):
        fine = wp.zeros(self.count, dtype=wp.vec2)
        wp.launch(split_places, dim=self.count, inputs=[self.source, self.edges, place, fine])
        return fine

    def move(self, x, over):
        wp.launch(split_vertices, dim=self.count,
                  inputs=[self.source, self.edges, self.start, self.vertex, self.neighbour, self.slots, x, over,
                          self.x, self.over])


class DrawnCloth:
    """The cloth in OpenGL's buffers: the simulation's mesh as it is (``splits`` = 0, for the wireframe), or cut finer
    and rounded that many times over (Loop's subdivision, a smooth surface in the limit).

    A tight fold that runs across the simulation's mesh goes over it in steps of a triangle, which show in its outline,
    its light and its shadow however the triangles are shaded; after two splits they do not. The simulation knows
    nothing of the finer mesh. It lies a little inside the folds, so it is kept over the sphere, and the sheet's corners
    stay where they are.
    """

    def __init__(self, splits: int):
        self.vertices, self.triangles, self.places = (int(b) for b in glGenBuffers(3))
        self.rows = 0  # the rows of the vertices' storage: the positions, then as many normals
        self.mesh = None  # the mesh that the splits are of: the cloth's count of changes, and its vertices
        self.splits = [None] * splits
        self.updates = 0  # how many times what is drawn has changed
        self.source = None  # what it was made from: the sphere, and the cloth's positions on the host
        self.sheet = None  # the lowest and the highest place in the rest sheet, whose corners stay
        self.views = {}  # CUDA's view of each buffer, and its rows

    def _take_mesh(self, cloth):
        faces, count = cloth.triIds, cloth.numParticles
        if self.sheet is None:
            rest = cloth.restPos.numpy()
            self.sheet = wp.vec3(*rest.min(axis=0)), wp.vec3(*rest.max(axis=0))
        for k in range(len(self.splits)):
            self.splits[k] = Subdivision(faces, count, cloth.restPos, *self.sheet)
            faces, count = self.splits[k].faces, self.splits[k].count
        self.over = wp.zeros(cloth.numParticles, dtype=float)
        self.normals = wp.empty(count, dtype=wp.vec3)
        self.faces, self.numTris = faces, len(faces)
        if self.rows < count:
            self.rows = count + count // 16  # room for the vertices of later cuts
        self._copy(self.triangles, faces.flatten(), len(faces) * 3)
        if cloth.border is not None:
            place = wp.empty(cloth.numParticles, dtype=wp.vec2)
            wp.launch(rest_places, dim=len(place), inputs=[cloth.restPos, place])
            for split in self.splits:
                place = split.places(place)
            self._copy(self.places, place, self.rows)

    def _copy(self, buffer, values, rows, *more):
        """Copy ``values`` into the GL ``buffer`` of that many ``rows`` of them, and ``more`` as many rows on."""
        view, held = self.views.get(buffer, (None, 0))
        if held != rows:
            self.views.pop(buffer, None)
            view = None  # CUDA lets go of the buffer before its storage changes
            glBindBuffer(GL_ARRAY_BUFFER, buffer)
            glBufferData(GL_ARRAY_BUFFER, wp.types.type_size_in_bytes(values.dtype) * rows * (1 + len(more)), None,
                         GL_DYNAMIC_DRAW)
            glBindBuffer(GL_ARRAY_BUFFER, 0)
            view = wp.RegisteredGLBuffer(buffer, flags=wp.RegisteredGLBuffer.WRITE_DISCARD, fallback_to_copy=False)
            self.views[buffer] = view, rows
        mapped = view.map(dtype=values.dtype, shape=(rows * (1 + len(more)),))
        for k, part in enumerate((values, *more)):
            wp.copy(mapped, part, dest_offset=k * rows)
        view.unmap()  # OpenGL draws from it after the copy, and after all that CUDA was given before it

    def update(self, cloth, center, radius: float, most: float):
        """Take the cloth where it is, the finer mesh over the sphere that is drawn, by ``most`` at most. A cloth that
        has not moved is not taken again."""
        mesh = cloth.meshChanges, cloth.numParticles
        host, sphere = cloth.hostPos.numpy(), (*center, radius)
        if self.mesh != mesh:
            self._take_mesh(cloth)
            self.mesh = mesh
        elif self.source[0] == sphere and np.array_equal(self.source[1], host):
            return
        self.source = sphere, host.copy()
        self.updates += 1
        x, over = cloth.pos, self.over
        if self.splits:
            wp.launch(over_sphere, dim=len(over), inputs=[x, center, radius, over])
            for split in self.splits:
                split.move(x, over)
                x, over = split.x, split.over
            keep_over_sphere(x, self.faces, over, center, radius, most)
        self.normals.zero_()
        wp.launch(add_normals, dim=self.numTris, inputs=[x, self.faces, self.normals])
        if not self.splits:  # the neighbours of the simulation's mesh can face apart: each counts as much in between
            wp.launch(unit_normals, dim=len(self.normals), inputs=[self.normals])
        self._copy(self.vertices, x, self.rows, self.normals)

    def forget_views(self):
        """Let go of CUDA's views of the buffers without asking CUDA, once the render loop has ended: CUDA gives a
        buffer back only in the thread that has the OpenGL context, which has ended with the loop. Dropped in the main
        thread at the exit, each view would print CUDA's refusal. The driver takes back what they held."""
        for view, _ in self.views.values():
            view.resource = None  # what RegisteredGLBuffer.__del__ would hand to CUDA
        self.views.clear()


class Look:
    """The drawing of the scene, with GLSL 1.20 programs. Light is added up in linear light and written with gamma
    1/2.2.

    - The cloth is two-sided: orange on the side its winding normal points to, blue on the other, lit per pixel with
      smooth normals by ambient light, a key light with a white highlight, and a fill light that follows the camera. It
      is drawn as a finer mesh than the simulation's (DrawnCloth); its wireframe is the simulation's own mesh.
    - The sphere is a grey ball with its lines painted on it a shade darker, to show it turn.
    - The ground is an unlit checker, averaged where a pixel covers much of a cell, that fades into the background with
      the distance.
    - The background is a gradient by the height of the view ray.
    - The anchors are white balls, red when selected, under OpenGL's fixed-function light (Scene.init).

    Under the lights "sun" and "top" the key light stands in the room, 41 degrees above the ground or straight above.
    The cloth's shadow comes from a shadow map, the cloth's depth drawn from the light, that every pixel is compared
    with; the sphere's is computed exactly. Under the light "none" the key light follows the camera, and the only shadow
    is on the ground, straight down: the cloth and a disc for the sphere, drawn flattened onto it. The wireframe and its
    sphere are always lit that way, but the ground keeps the light's shadows.
    """

    CLOTH_FRONT = srgb_to_linear(0.95, 0.58, 0.28)
    CLOTH_BACK = srgb_to_linear(0.30, 0.55, 0.92)
    SPHERE = srgb_to_linear(0.60, 0.60, 0.60)
    SPHERE_LINES = srgb_to_linear(0.50, 0.50, 0.50)
    GROUND_LIGHT = srgb_to_linear(0.84, 0.84, 0.82)
    GROUND_DARK = srgb_to_linear(0.68, 0.68, 0.66)
    SKY_TOP = srgb_to_linear(0.76, 0.80, 0.85)
    SKY_HORIZON = srgb_to_linear(0.93, 0.93, 0.94)
    SKY_BELOW = srgb_to_linear(0.74, 0.74, 0.75)
    AMBIENT, KEY, FILL, SHADOW = 0.16, 0.85, 0.30, 0.55
    # The lights in eye space (x right, y up, the camera looking down -z): the key from the upper left, about 50 degrees
    # off the view axis, the fill from the right.
    KEY_DIRECTION = unit(-0.45, 0.65, 0.60)
    FILL_DIRECTION = unit(0.60, -0.25, 0.70)
    # Where the key light stands in the room: the sun, where the light "none" is in the first view.
    KEY_IN_ROOM = {"top": (0.0, 1.0, 0.0), "sun": KEY_DIRECTION}
    MAP_SIZE = 2048   # texels along a side of the shadow map
    MAP_TAPS = 3      # its samples along a side of the square that softens the shadows' edge, a texel apart
    MAP_LIFT = 0.001  # the cloth is compared from that far off its surface [m]: half the distance of two layers
    GROUND_HALF = 500.0  # half the side of the ground quad [m]: far beyond where it has faded out
    CHECKER = 0.5        # side of a checker cell [m]
    FADE = 24.0          # distance at which the ground fades out [m], or three times the camera's to its target

    COMMON = """#version 120
const vec3 SKY_TOP = {sky_top};
const vec3 SKY_HORIZON = {sky_horizon};
const vec3 SKY_BELOW = {sky_below};
vec3 background(vec3 d) {{
    if (d.y >= 0.0)
        return mix(SKY_HORIZON, SKY_TOP, min(d.y * 1.5, 1.0));
    return mix(SKY_HORIZON, SKY_BELOW, min(-d.y * 3.0, 1.0));
}}
vec3 encode(vec3 c) {{
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}}
"""
    # The part of the key light that reaches a point (sun and top).
    LIT = """
#ifdef SHADOWS
uniform sampler2DShadow shadowMap;
uniform mat4 toMap;   // to the map's texture coordinates and depth
uniform vec3 light;   // toward the light
uniform vec4 ball;    // the sphere's centre and radius (0: it casts none)
uniform vec2 texel;   // the side of a texel, in the map (its side is 1) and in metres
float lit(vec3 p) {
    vec3 m = (toMap * vec4(p, 1.0)).xyz;
    float open = 0.0;
    for (int i = 0; i < TAPS; i++)
        for (int j = 0; j < TAPS; j++)
            open += shadow2D(shadowMap, m + vec3(texel.x * (vec2(i, j) - 0.5 * float(TAPS - 1)), 0.0)).r;
    open /= float(TAPS * TAPS);
    // The sphere: how far the ray to the light passes from its centre, its edge as soft as the map's
    vec3 c = ball.xyz - p;
    float ahead = dot(c, light);
    float past = length(c - ahead * light) - ball.w;
    return ahead > 0.0 ? open * clamp(past / (float(TAPS + 1) * texel.y) + 0.5, 0.0, 1.0) : open;
}
#endif
"""
    MAP_VERTEX = """#version 120
uniform mat4 toMap;
void main() {
    gl_Position = vec4(2.0 * (toMap * gl_Vertex).xyz - 1.0, 1.0);
}
"""
    MAP_FRAGMENT = """#version 120
void main() {}
"""
    SKY_VERTEX = """#version 120
uniform vec3 rayX;
uniform vec3 rayY;
uniform vec3 rayZ;
varying vec3 ray;
void main() {
    ray = rayZ + gl_Vertex.x * rayX + gl_Vertex.y * rayY;
    gl_Position = vec4(gl_Vertex.xy, 0.0, 1.0);
}
"""
    SKY_FRAGMENT = """
varying vec3 ray;
void main() {
    gl_FragColor = vec4(encode(background(normalize(ray))), 1.0);
}
"""
    # The ground quad, and the cloth and the sphere's disc flattened onto the ground (their shadow).
    GROUND_VERTEX = """#version 120
varying vec3 world;
void main() {
    world = vec3(gl_Vertex.x, 0.0, gl_Vertex.z);
    gl_Position = gl_ModelViewProjectionMatrix * vec4(world, 1.0);
}
"""
    GROUND_FRAGMENT = """
const vec3 GROUND_LIGHT = {ground_light};
const vec3 GROUND_DARK = {ground_dark};
const float CHECKER = {checker:.4f};
uniform vec3 eye;
uniform float fade;
uniform float pixelAngle;
uniform float shade;
varying vec3 world;
void main() {{
    vec3 ray = world - eye;
    float dist = length(ray);
    vec3 d = ray / max(dist, 1.0e-30);
    float cells = floor(world.x / CHECKER) + floor(world.z / CHECKER);
    float parity = cells - 2.0 * floor(0.5 * cells);
    vec3 albedo = mix(GROUND_LIGHT, GROUND_DARK, parity);
    // The two colours averaged where one pixel covers about a cell (no moire far away).
    float footprint = dist * pixelAngle / max(abs(d.y), 0.02);
    albedo = mix(albedo, 0.5 * (GROUND_LIGHT + GROUND_DARK), clamp(footprint / CHECKER - 0.25, 0.0, 1.0));
    float f = dist / fade;
#ifdef SHADOWS
    albedo *= mix(shade, 1.0, lit(world));
#else
    albedo *= shade;
#endif
    gl_FragColor = vec4(encode(mix(background(d), albedo, exp(-f * f))), 1.0);
}}
"""
    SURFACE_VERTEX = """#version 120
varying vec3 eyePosition;
varying vec3 eyeNormal;
varying vec3 objectPosition;
#ifdef BORDER
varying vec2 rest;
#endif
void main() {
#ifdef BORDER
    rest = gl_MultiTexCoord0.xy;
#endif
    eyePosition = (gl_ModelViewMatrix * gl_Vertex).xyz;
    gl_ClipVertex = vec4(eyePosition, 1.0);  // for the cut of the flat sphere (_draw_ball)
    eyeNormal = gl_NormalMatrix * gl_Normal;
    objectPosition = gl_Vertex.xyz;
    gl_Position = ftransform();
}
"""
    SURFACE_FRAGMENT = """
const vec3 KEY_DIRECTION = {key_direction};
const vec3 FILL_DIRECTION = {fill_direction};
uniform vec3 frontAlbedo;
uniform vec3 backAlbedo;
uniform float specular;
uniform float shininess;
uniform float sphereLines;
uniform vec3 linesAlbedo;
varying vec3 eyePosition;
varying vec3 eyeNormal;
varying vec3 objectPosition;
#ifdef SHADOWS
uniform vec2 lift;  // how far off the surface it is compared with the map: along the light, and at a slant to it [m]
#endif
#ifdef BORDER
uniform vec2 border;  // half the side of the rest sheet, the band's width [m]
varying vec2 rest;    // the place in the rest sheet, from its middle [m]
float covered(float past, float pixel) {{  // the share of a pixel inside an edge that is `past` away
    return clamp(past / pixel + 0.5, 0.0, 1.0);
}}
// The colour of the cloth with the band sewn into its border: a charcoal webbing strap with a light stripe near
// either edge, and metal eyelets along its middle, the same on both sides.
vec3 bordered(vec3 cloth) {{
    vec2 edge = border.x - abs(rest);
    vec2 pixel = max(sqrt(dFdx(rest) * dFdx(rest) + dFdy(rest) * dFdy(rest)), 1.0e-6);  // [m of cloth]
    bool sides = edge.x < edge.y;
    float inward = sides ? edge.x : edge.y, across = sides ? pixel.x : pixel.y;
    float along = sides ? rest.y : rest.x, step = sides ? pixel.y : pixel.x;
    float width = max(border.y, min(4.0 * across, 2.0 * border.y));  // 4 pixels at least, twice the band at most
    // The weave: ribs across the strap, a herringbone 8 mm long; averaged where it is too small
    float rib = abs(fract((along + abs(inward - 0.5 * width)) / 0.008) - 0.5) * 2.0;
    float weave = mix(rib, 0.5, clamp(max(step, across) / 0.004 - 0.25, 0.0, 1.0));
    vec3 strap = vec3(0.022, 0.024, 0.030) * (0.5 + weave);
    float stripe = covered(max(0.04 * width, 0.5 * across) - abs(abs(inward - 0.5 * width) - 0.32 * width), across);
    strap = mix(strap, vec3(0.75, 0.72, 0.62), stripe * clamp(width / across / 6.0 - 0.6, 0.0, 1.0));
    // The eyelets, a ring round a painted black hole: one in each corner, the others evenly between, about half a
    // metre apart. They fade out where the band covers few pixels.
    vec2 corner = vec2(border.x - 0.5 * border.y);
    float gaps = floor(2.0 * corner.x / 0.5 + 0.5);
    vec2 eyelet = (floor(clamp(0.5 * rest / corner + 0.5, 0.0, 1.0) * gaps + 0.5) / gaps - 0.5) * 2.0 * corner;
    if (sides)
        eyelet.x = rest.x < 0.0 ? -corner.x : corner.x;
    else
        eyelet.y = rest.y < 0.0 ? -corner.y : corner.y;
    vec2 off = rest - eyelet;
    float r = length(off), ring = min(0.4 * border.y, 0.024);
    vec2 away = off / max(r, 1.0e-6);
    float blur = max(length(vec2(dot(dFdx(rest), away), dot(dFdy(rest), away))), 1.0e-6);
    float shown = clamp(0.25 * border.y / max(across, step) - 1.0, 0.0, 1.0);
    strap = mix(strap, vec3(0.62, 0.60, 0.55), shown * covered(ring - r, blur));
    strap = mix(strap, vec3(0.0), shown * covered(0.55 * ring - r, blur));
    return mix(cloth, strap, covered(width - inward, across));
}}
#endif
void main() {{
    vec3 d = normalize(eyePosition);
    // The face's normal, on the side seen.
    vec3 face = cross(dFdx(eyePosition), dFdy(eyePosition));
    float faceLength = length(face);
    vec3 n = faceLength > 0.0 ? face / faceLength : -d;
    if (dot(n, d) > 0.0)
        n = -n;
#ifdef SHADOWS
    // The side seen is compared from a little off it, so that it casts no shadow on itself: the farther, the more it
    // slants to the light (the map's samples then lie at other depths than the pixel).
    float slant = dot(n, light);
    float open = lit(eyePosition + (lift.x + lift.y * sqrt(max(1.0 - slant * slant, 0.0))) * n);
#endif
    // The smooth normal, on the side seen
    if (dot(eyeNormal, eyeNormal) > 0.0)
        n = gl_FrontFacing ? normalize(eyeNormal) : -normalize(eyeNormal);
    vec3 albedo = gl_FrontFacing ? frontAlbedo : backAlbedo;
#ifdef BORDER
    albedo = bordered(albedo);
#endif
    if (sphereLines > 0.0) {{
        // The lines gluSphere draws (sphereLines slices around z and as many stacks), 2 pixels wide, painted on the
        // ball: drawn over it, they would show through the cloth lying on it.
        vec3 p = normalize(objectPosition);
        float a = atan(p.y, p.x) / 6.28318531;
        float width = min(fwidth(a), fwidth(fract(a + 1.0)));  // either jumps at a seam, not both
        float meridian = abs(fract(a * sphereLines + 0.5) - 0.5) / max(width * sphereLines, 1.0e-6);
        float b = acos(clamp(p.z, -1.0, 1.0)) / 3.14159265 * sphereLines;
        float parallel = abs(fract(b + 0.5) - 0.5) / max(fwidth(b), 1.0e-6);
        albedo = mix(linesAlbedo, albedo, smoothstep(0.5, 1.5, min(meridian, parallel)));
    }}
#ifndef SHADOWS
    vec3 light = KEY_DIRECTION;
    float open = 1.0;
#endif
    float diffuse = {ambient:.4f} + {key:.4f} * open * max(dot(n, light), 0.0)
                  + {fill:.4f} * max(dot(n, FILL_DIRECTION), 0.0);
    float highlight = open * specular * pow(max(dot(n, normalize(light - d)), 0.0), shininess);
    gl_FragColor = vec4(encode(albedo * diffuse + vec3(highlight)), 1.0);
}}
"""

    def __init__(self):
        common = self.COMMON.format(sky_top=glsl_vec3(self.SKY_TOP), sky_horizon=glsl_vec3(self.SKY_HORIZON),
                                    sky_below=glsl_vec3(self.SKY_BELOW))
        ground_fragment = common + self.LIT + self.GROUND_FRAGMENT.format(
            ground_light=glsl_vec3(self.GROUND_LIGHT), ground_dark=glsl_vec3(self.GROUND_DARK), checker=self.CHECKER)
        surface_fragment = common + self.LIT + self.SURFACE_FRAGMENT.format(
            key_direction=glsl_vec3(self.KEY_DIRECTION), fill_direction=glsl_vec3(self.FILL_DIRECTION),
            ambient=self.AMBIENT, key=self.KEY, fill=self.FILL)
        # The programs of every light are made at the start, and the shadow map too, so that the key L does not hold a
        # frame up. The ground's and the surfaces' (the cloth's and the sphere's) are kept by the names defined in them.
        self.map = gl_program(self.MAP_VERTEX, self.MAP_FRAGMENT)
        self.sky = gl_program(self.SKY_VERTEX, common + self.SKY_FRAGMENT)
        self.shadowed = ("SHADOWS", f"TAPS {self.MAP_TAPS}")
        lights = (), self.shadowed
        self.grounds = {names: gl_program(self.GROUND_VERTEX, ground_fragment, names) for names in lights}
        self.surfaces = {names: gl_program(self.SURFACE_VERTEX, surface_fragment, names)
                         for shadows in lights for names in (shadows, ("BORDER",) + shadows)}
        self.uniforms = {}  # their locations (_at)
        self._make_shadow_map()
        self.lightName = None  # the light of the frame (_take_light)
        self.filled, self.wires = DrawnCloth(2), DrawnCloth(0)
        self.wireframe = False  # whether the cloth of the frame is drawn as its wires, ...
        self.drawn = self.filled  # ... and which of the two it is then (draw_ground)
        self.mapped = None  # what the shadow map holds, under the light in use: the mesh, and its count of updates
        self.quad = gluNewQuadric()  # the sphere's and the anchors' balls

    def _at(self, program, name):
        """The location of a uniform of the program."""
        if (program, name) not in self.uniforms:
            self.uniforms[program, name] = glGetUniformLocation(program, name)
        return self.uniforms[program, name]

    def _make_shadow_map(self):
        self.shadowMap = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.shadowMap)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, self.MAP_SIZE, self.MAP_SIZE, 0, GL_DEPTH_COMPONENT,
                     GL_UNSIGNED_INT, None)
        for name, value in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
                            (GL_TEXTURE_COMPARE_MODE, GL_COMPARE_R_TO_TEXTURE), (GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL)):
            glTexParameteri(GL_TEXTURE_2D, name, value)
        glBindTexture(GL_TEXTURE_2D, 0)
        found = glGetIntegerv(GL_FRAMEBUFFER_BINDING)
        self.mapFramebuffer = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.mapFramebuffer)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.shadowMap, 0)
        glDrawBuffer(GL_NONE)
        glReadBuffer(GL_NONE)
        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        glBindFramebuffer(GL_FRAMEBUFFER, found)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"no framebuffer for the shadow map: {status:#x}")

    def _take_light(self):
        """Take the light in use for the frame."""
        if self.lightName == light:
            return
        self.lightName = light
        self.mapped = None
        self.toLight = self.KEY_IN_ROOM.get(light)  # None: it follows the camera
        if self.toLight is not None:
            z = np.array(self.toLight)
            x = np.cross((0.0, 0.0, 1.0), z)
            x /= np.linalg.norm(x)
            self.lightAxes = np.array((x, np.cross(z, x), z), dtype=np.float32)  # rows: across the map, up it, to it
            self.mapSide = 0.0  # the side of the square that the map covers [m]; it is chosen anew under each light

    def draw_background(self):
        """Take the light and the camera of this frame (the modelview matrix holds its view), clear the frame and draw
        the background."""
        self._take_light()
        view = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float64).reshape(4, 4).T
        projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).reshape(4, 4).T
        self.world = np.linalg.inv(view)  # columns: right, up, backward, eye
        self.eye = self.world[:3, 3]
        self.pixelAngle = 2.0 / (projection[1, 1] * glGetIntegerv(GL_VIEWPORT)[3])
        self.fade = max(self.FADE, 3.0 * float(wp.length(camera.target - camera.pos)))

        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(self.sky)
        glUniform3f(self._at(self.sky, "rayX"), *(self.world[:3, 0] / projection[0, 0]))
        glUniform3f(self._at(self.sky, "rayY"), *(self.world[:3, 1] / projection[1, 1]))
        glUniform3f(self._at(self.sky, "rayZ"), *(-self.world[:3, 2]))
        glDisable(GL_DEPTH_TEST)  # nor written: the background stays behind everything
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glBegin(GL_QUADS)
        for x, y in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            glVertex2f(x, y)
        glEnd()
        glEnable(GL_DEPTH_TEST)
        glUseProgram(0)

    def _draw_shadow_map(self, cloth):
        """Draw the cloth's depth from the light into the shadow map, and leave the map bound for the frame. The map
        covers the square of whole metres that holds the cloth; it keeps its size while the cloth fills it to within
        two metres, and moves by whole texels, so that the shadows' edges do not crawl over cloth that lies still.
        A map that holds what is drawn already stays."""
        holds = self.drawn, self.drawn.updates
        if self.mapped == holds:
            glBindTexture(GL_TEXTURE_2D, self.shadowMap)
            return
        self.mapped = holds
        across = self.lightAxes @ cloth.hostPos.numpy().T
        low, high = across.min(axis=1).astype(float), across.max(axis=1).astype(float)
        margin = 1.0 + 4.0 * self.MAP_TAPS / self.MAP_SIZE  # empty texels round the cloth: what is outside is lit
        extent = float(max(high[:2] - low[:2])) * margin
        if not math.isfinite(extent):
            extent, low, high = 1.0, np.zeros(3), np.ones(3)
        if not extent <= self.mapSide <= extent + 2.0:
            self.mapSide = math.ceil(extent)
        texel = self.mapSide / self.MAP_SIZE
        corner = np.floor((0.5 * (low[:2] + high[:2]) - 0.5 * self.mapSide) / texel) * texel
        depth = high[2] - low[2] + 0.02
        self.toMap = np.eye(4)
        self.toMap[:2, :3] = self.lightAxes[:2] / self.mapSide
        self.toMap[:2, 3] = -corner / self.mapSide
        self.toMap[2, :3] = -self.lightAxes[2] / depth
        self.toMap[2, 3] = (high[2] + 0.01) / depth

        found, viewport = glGetIntegerv(GL_FRAMEBUFFER_BINDING), glGetIntegerv(GL_VIEWPORT)
        glBindTexture(GL_TEXTURE_2D, 0)
        glBindFramebuffer(GL_FRAMEBUFFER, self.mapFramebuffer)
        glViewport(0, 0, self.MAP_SIZE, self.MAP_SIZE)
        glClear(GL_DEPTH_BUFFER_BIT)
        glDisable(GL_CULL_FACE)
        glDisable(GL_POLYGON_OFFSET_FILL)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glUseProgram(self.map)
        glUniformMatrix4fv(self._at(self.map, "toMap"), 1, GL_TRUE, self.toMap.astype(np.float32))
        self._draw_triangles()
        glEnable(GL_CULL_FACE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glBindFramebuffer(GL_FRAMEBUFFER, found)
        glViewport(*(int(v) for v in viewport))
        glBindTexture(GL_TEXTURE_2D, self.shadowMap)

    def _light_program(self, program, space, ball=True):
        """Give the ``program`` in use what `lit` reads, for points in the coordinates that ``space`` takes to the
        world (without ``ball``, the sphere casts no shadow)."""
        turn = space[:3, :3].T
        center = turn @ (self.ball[:3] - space[:3, 3])
        glUniformMatrix4fv(self._at(program, "toMap"), 1, GL_TRUE, (self.toMap @ space).astype(np.float32))
        glUniform3f(self._at(program, "light"), *(turn @ self.lightAxes[2]))
        glUniform4f(self._at(program, "ball"), *center, self.ball[3] if ball else 0.0)
        glUniform2f(self._at(program, "texel"), 1.0 / self.MAP_SIZE, self.mapSide / self.MAP_SIZE)

    def _draw_triangles(self, normals=False, places=False):
        """The triangles of the cloth of the frame, with the ``normals`` and the ``places`` in the rest sheet if they
        are asked for."""
        drawn = self.drawn
        glEnableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, drawn.vertices)
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
        if normals:
            glEnableClientState(GL_NORMAL_ARRAY)
            glNormalPointer(GL_FLOAT, 0, ctypes.c_void_p(12 * drawn.rows))
        if places:
            glEnableClientState(GL_TEXTURE_COORD_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, drawn.places)
            glTexCoordPointer(2, GL_FLOAT, 0, ctypes.c_void_p(0))
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, drawn.triangles)
        glDrawElements(GL_TRIANGLES, 3 * drawn.numTris, GL_UNSIGNED_INT, None)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)
        glDisableClientState(GL_TEXTURE_COORD_ARRAY)

    def draw_ground(self, cloth, sphere, wireframe: bool):
        """Take the cloth of the frame, drawn as its ``wireframe`` or filled after this, and draw the ground with the
        shadows of the cloth and of the sphere: from the shadow map of the frame, or straight down (light none)."""
        center, radius = sphere.center + sphere.dc, sphere.radius + sphere.dr
        self.wireframe = wireframe
        self.drawn = self.wires if wireframe else self.filled
        self.drawn.update(cloth, center, radius, self.MAP_LIFT)
        shadowed = self.toLight is not None
        ground = self.grounds[self.shadowed if shadowed else ()]
        if shadowed:
            self._draw_shadow_map(cloth)
            self.ball = np.array((*center, radius), dtype=np.float64)
        glUseProgram(ground)
        if shadowed:
            self._light_program(ground, np.eye(4))
        glUniform3f(self._at(ground, "eye"), *self.eye)
        glUniform1f(self._at(ground, "fade"), self.fade)
        glUniform1f(self._at(ground, "pixelAngle"), self.pixelAngle)
        glUniform1f(self._at(ground, "shade"), self.SHADOW if shadowed else 1.0)
        glDisable(GL_CULL_FACE)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        if self.eye[1] < 0.0:
            glDepthRange(0.0, 0.0)  # seen from below, the ground hides everything (the cloth on it too)
        half = self.GROUND_HALF
        glBegin(GL_QUADS)
        for x, z in ((-half, -half), (-half, half), (half, half), (half, -half)):
            glVertex3f(x, 0.0, z)
        glEnd()
        glDepthRange(0.0, 1.0)
        if not shadowed and self.eye[1] > 0.0:
            # The shadow straight down: the ground's own colour, darkened, over the ground's pixels. Without the depth
            # test (nor depth writes), it does not fight with the ground, and layers of cloth darken once.
            glUniform1f(self._at(ground, "shade"), self.SHADOW)
            glDisable(GL_DEPTH_TEST)
            self._draw_triangles()
            glBegin(GL_TRIANGLE_FAN)
            glVertex3f(center[0], 0.0, center[2])
            for k in range(65):
                angle = wp.TAU * k / 64
                glVertex3f(center[0] + radius * math.cos(angle), 0.0, center[2] + radius * math.sin(angle))
            glEnd()
            glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glUseProgram(0)

    def _use_surface(self, front, back, specular, shininess, sphere_lines=0, border=None, cloth=False):
        """Draw with the cloth/sphere program until glUseProgram(0): albedos (linear) of the two sides, the count
        of slices of a gluSphere drawn, to paint its lines on it (0: none), and the ``border`` of a cloth with a
        band sewn into it (half the side of its rest sheet and the band's width; None: none). ``cloth``: it is the
        cloth, which is in the shadow map, and which the sphere shades."""
        shadowed = self.toLight is not None and not self.wireframe
        program = self.surfaces[(("BORDER",) if border is not None else ()) + (self.shadowed if shadowed else ())]
        glUseProgram(program)
        if border is not None:
            glUniform2f(self._at(program, "border"), *border)
        if shadowed:
            self._light_program(program, self.world, ball=cloth)
            # The samples of a pixel reach half of (MAP_TAPS + 1) texels from it along the map's sides.
            reach = math.sqrt(0.5) * (self.MAP_TAPS + 1) * self.mapSide / self.MAP_SIZE
            glUniform2f(self._at(program, "lift"), *((self.MAP_LIFT, reach) if cloth else (0.0, 0.0)))
        glUniform3f(self._at(program, "frontAlbedo"), *front)
        glUniform3f(self._at(program, "backAlbedo"), *back)
        glUniform1f(self._at(program, "specular"), specular)
        glUniform1f(self._at(program, "shininess"), shininess)
        glUniform1f(self._at(program, "sphereLines"), float(sphere_lines))
        glUniform3f(self._at(program, "linesAlbedo"), *self.SPHERE_LINES)

    def draw_sphere(self, sphere, paused: bool, cut: float):
        """The sphere where the next step takes it (its centre moved by dc, its radius grown by dr, turned by dq); while
        ``paused``, with a move or a growth pending, also the outline of where it is. Cut flat at the height ``cut``
        where it reaches below it."""
        if paused and (wp.length(sphere.dc) > 0.0 or sphere.dr != 0.0):
            self._draw_ball(sphere.center, sphere.radius, sphere.quat, cut, fill=False)
        self._draw_ball(sphere.center + sphere.dc, sphere.radius + sphere.dr, sphere.dq * sphere.quat, cut)

    def _draw_ball(self, pos: wp.vec3, rad: float, quat: wp.quat, cut: float, fill=True):
        flat = pos[1] - rad < cut
        colour = self.SPHERE if fill else self.SPHERE_LINES
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL if fill else GL_LINE)
        glLineWidth(2.0)
        if flat:
            # The part under the cut is clipped off (the modelview holds the camera's view here: the plane is in the
            # world's coordinates).
            glClipPlane(GL_CLIP_PLANE0, (0.0, 1.0, 0.0, -cut))
            glEnable(GL_CLIP_PLANE0)
        rot = wp.quat_to_matrix(quat)
        glPushMatrix()
        glMultMatrixf(wp.mat44(
            rot[0, 0], rot[1, 0], rot[2, 0], 0.0,
            rot[0, 1], rot[1, 1], rot[2, 1], 0.0,
            rot[0, 2], rot[1, 2], rot[2, 2], 0.0,
            pos[0],    pos[1],    pos[2],    1.0,
        ))
        self._use_surface(colour, colour, 0.35, 60.0, sphere_lines=40 if fill else 0)
        gluSphere(self.quad, rad, 40, 40)
        glPopMatrix()
        if flat:  # its face, a disc
            glDisable(GL_CLIP_PLANE0)
            glPushMatrix()
            glTranslatef(pos[0], cut, pos[2])
            glRotatef(90.0, 1.0, 0.0, 0.0)  # the disc's normal, +z, turned to face the ground
            self._use_surface(colour, colour, 0.35, 60.0)
            gluDisk(self.quad, 0.0, math.sqrt(max(rad * rad - (cut - pos[1]) ** 2, 0.0)), 40, 1)
            glPopMatrix()
        glUseProgram(0)

    def draw_cloth(self, cloth, anchors, through: bool):
        """The cloth, filled or as its wireframe (as draw_ground was told), and its ``anchors``: (position, selected)
        pairs, drawn as balls. ``through``: what cloth or the sphere hides of them is drawn too, dim."""
        # Both sides are drawn, without the polygon offset: pushed back by its slope, a layer would show the one 2 mm
        # under it, and the sphere's lines, along its folds.
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wireframe else GL_FILL)
        glLineWidth(1.0)
        glDisable(GL_POLYGON_OFFSET_FILL)
        glDisable(GL_CULL_FACE)
        self._use_surface(self.CLOTH_FRONT, self.CLOTH_BACK, 0.22, 40.0, border=cloth.border, cloth=True)
        self._draw_triangles(normals=True, places=cloth.border is not None)
        glUseProgram(0)
        glEnable(GL_CULL_FACE)
        glEnable(GL_POLYGON_OFFSET_FILL)

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        # The anchors as they are seen and, with ``through``, once more, what cloth or the sphere hides of them (the
        # ground hides what is under it).
        for hidden in (False, True) if through else (False,):
            if hidden:
                glDepthFunc(GL_GREATER)
                glDepthMask(GL_FALSE)
                glEnable(GL_BLEND)
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                glClipPlane(GL_CLIP_PLANE0, (0.0, 1.0, 0.0, 0.0))
                glEnable(GL_CLIP_PLANE0)
            for pos, selected in anchors:
                glColor4f(*((0.9, 0.1, 0.1) if selected else (1.0, 1.0, 1.0)), 0.4 if hidden else 1.0)
                glPushMatrix()
                glTranslatef(pos[0], pos[1], pos[2])
                gluSphere(self.quad, 0.02, 40, 40)
                glPopMatrix()
            if hidden:
                glDisable(GL_CLIP_PLANE0)
                glDisable(GL_BLEND)
                glDepthMask(GL_TRUE)
                glDepthFunc(GL_LESS)


look: Optional[Look] = None  # made with the OpenGL context (Scene.init)


# Input device hot-plugging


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


# Main

if __name__ == "__main__":
    scene = Scene()
    camera = Camera()
    ground = Ground()
    sphere = Sphere(center=wp.vec3(0.0, 1.5, 0.0), radius=0.5)
    cloth = Cloth(y_offset=2.2, num_x=args.resolution, num_y=args.resolution, spacing=6.0 / args.resolution)
    cloth.prepare()  # before the input devices are grabbed and the display is taken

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
    if look is not None:
        look.filled.forget_views()
        look.wires.forget_views()
    if ret != 0:
        devices.close()
        exit(ret)

    # The inotify stays open: the hot-plug thread reads it until the process exits
    devices.close()
