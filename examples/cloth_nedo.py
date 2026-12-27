#!/usr/bin/env -S uv run --script

# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "shaderbang",
#     "libevdev",
#     "numpy",
#     "pyopengl",
#     "warp-lang>=1.17",
# ]
#
# [tool.uv.sources]
# shaderbang = { git = "https://github.com/astefanutti/shaderbang.git", branch = "main" }
# ///

"""
Cloth Simulation
================

A square cloth falls on a sphere and on the ground; the mouse and fingers grab it and pull it and lock it in
place, and multi-finger gestures move, turn and resize the sphere. The cloth is simulated on the GPU with NVIDIA
Warp by NeDO, a neural optimiser of the implicit Euler time step whose steps are truncated so that cloth never
passes through cloth, the sphere or the ground (a step held back by other cloth keeps the part of it that runs
along that cloth, so that layers slide on each other; its Warp port is the package nedo_warp, next to this file),
and drawn with OpenGL straight to the display by Shaderbang, without a windowing system.

Pressed down onto the ground, the sphere flattens there: its flat face presses the cloth under it onto the ground
and grips it, so that moving the sphere drags that cloth and turning it twists that cloth into spiral folds (under a
sphere of 0.5 m, the cloth under the face turns with it for about half of its first turn and 0.6 to 0.7 of a turn in
two, the face slipping on it more and more). It presses flat the cloth that lies on the ground alone, wrinkles too,
so that it comes down onto the fallen sheet at every size, but not every time when it is large: at 1.25 m, pressed
at 6 cm a frame, it gets there in one or two seconds in about three presses of four and stops part way in the
others, on a fold that its press made of the wrinkles, and the wrinkles that its rim squeezes stretch a few edges up
to 3.3 times their length for a moment; pressed at a centimetre a frame it gets there every time, in five seconds.
Grown while it is down from 0.5 m, it stops growing at about 0.75 m, on the ring of cloth that its rim pushes into a
fold. It does not press cloth that lies on other cloth, in a heap or a fold: it stops on that cloth and goes over
it, so that a drag along the ground can end after a few tens of centimetres, on the fold that it pushes ahead of it
(a slow drag does: a sphere of 0.5 m stops after about 0.4 m). A large sphere down at the ground grips a large face:
turning it tears at the cloth around the face, and at 1.25 m two turns leave thousands of edges more than twice
their length, 550 to 1350 of them still 5 s after the lift.

It is also an example of an application on Shaderbang: every part of the scene is an Input whose init,
pre_render, render and post_render Shaderbang calls (the cloth runs a frame of the solver in pre_render), and
the input devices are read with evdev and hot-plugged.

NeDO (Neural Deformable Optimizer): https://zhoujingyu.com/nedo/, reference implementation
https://github.com/zhojyu/nedo (Apache-2.0, see nedo_warp/LICENSE-APACHE-2.0).

The scene and its interaction are adapted from Matthias Mueller's Ten Minute Physics:
https://matthias-research.github.io/pages/tenMinutePhysics/
https://github.com/matthias-research/pages/blob/master/tenMinutePhysics/16-GPUCloth.py

Keyboard Controls
-----------------
    P               Pause / resume the simulation
    Space / Right   Advance one simulation step (works while paused)
    S               Toggle what a step is: a frame <-> one time step (one of the NEDO_STEPS of a frame;
                      while running, a slow motion)
    R               Reset the cloth to its initial state
    W               Toggle wireframe rendering
    Ctrl+A          Select all anchors
    Delete / Bksp   Remove selected anchors
    Ctrl+C          Quit

Mouse Controls
--------------
    Left drag on cloth      Grab the cloth under the pointer and pull it
    Left drag on an anchor  Move a locked anchor (it stays locked)
    Left drag elsewhere     Orbit the camera
    Right drag              Track (pan) the camera
    Scroll wheel            Dolly (zoom) the camera
    Ctrl + release          Lock the grabbed cloth where it is, as a persistent anchor
    Click (no drag)         Toggle anchor selection

Touchscreen Controls
--------------------
    1 finger on cloth       Grab the cloth under the finger and pull it
    1 finger on an anchor   Move a locked anchor (it stays locked)
    1 finger elsewhere      Orbit the camera (trackball)
    2-3 fingers             Track, dolly, and rotate the camera
    4 fingers               Translate the sphere (down onto the ground: it flattens and grips the cloth)
    5+ fingers              Rotate and resize the sphere
    Ctrl + lift             Lock the grabbed cloth where it is, as a persistent anchor
    Tap (no drag)           Toggle anchor selection

Trackpad Controls
-----------------
    2 fingers               Orbit, dolly, and rotate the camera
    3 fingers               Track, dolly, and rotate the camera
    4 fingers               Translate the sphere
    5+ fingers              Rotate and resize the sphere

Settings
--------
--help lists the display options and the environment variables below; --resolution N sets the cells along a side
of the 6 m cloth (default: 200). The first run compiles the solver's Warp kernels, a minute or more before the
first frame; later runs load them from Warp's kernel cache.
The solver reads these environment variables:

    NEDO_STEPS        time steps per frame (default: 5, of 1/150 s at 30 frames a second)
    NEDO_START        where each time step starts the network's iterations (default: adaptive): adaptive, the
                      NeDO release's start, the inertial position moved down by what the vertex fell in the last
                      step; gravity, the NeDO web demo's, the inertial position moved down by g dt^2
    NEDO_PULL_WAKE    1 (default): a pull wakes the network's step scales when its pointer first moves; 0: it does
                      not, and cloth at rest on the ground stays there under a grab
    NEDO_ITERATIONS   network iterations per time step (default: 5)
    NEDO_DENSITY      mass of the cloth per area [kg/m^2] (default: 0.2)
    NEDO_STRETCH      membrane shear modulus mu [N/m] (default: 200); the first Lame parameter is twice it
    NEDO_BEND         bending stiffness per length of hinge [N] (default: 0.003)
    NEDO_PULL         stiffness per area of a pointer's pull on its patch [N/m^3] (default: 6.0e4)
    NEDO_PULL_REACH   farthest a pointer leads the cloth it pulls [m] (default: 0.22)
    NEDO_DAMPING      off, minimal, low, medium or high: the cloth presets of the NeDO web demo (default: low)
    NEDO_SPHERE_FLAT  1 (default): the sphere goes down to the ground and flattens there, its face gripping
                      the cloth under it; 0: it stops 2 cm above the ground, as before
    NEDO_SPHERE_ROOM  what the sphere does at cloth that did not get out of its way (default: slide):
                      slide, it goes along it or over it; 1, it stands still; 0, it goes through it
    NEDO_WEIGHTS      weight file (NEDW) of the network (default: the converted release checkpoint in
                      nedo_warp/weights)
    NEDO_NETWORK      tiles or native: the network's kernels on CUDA (default: tiles). native runs a pass about
                      twice as fast (nedo_warp/native.py); its results differ in the last bits
    NEDO_SLIDE        1 (default): a vertex held against another layer keeps the part of its step along it, and
                      only the part toward it is cut (nedo_warp/dat.py, launch_slide); 0: its whole step is
                      scaled down, as the release does, which can leave cloth stretched in a heap and cloth
                      inside the sphere for seconds. The slide costs 0.2 to 0.5 ms a frame at rest, 2 to 4 ms
                      while a sphere of 0.5 m turns at the ground and 3 to 17 ms while one of 1.25 m does (one
                      frame in ten then takes about 65 ms, against 30 to 37), and about 100 MB of GPU memory

When cloth has lain still on the ground for a second or more, the network's vertical step scale, one for the whole
cloth, has sunk to its floor, and a fingertip's patch cannot raise it: left alone, the cloth would stay there under
a grab (0 of 108 grabs lift it with NEDO_PULL_WAKE=0). Two settings free it, the first one by default (measured
headless at 200 cells on an RTX 5090, 3 to 6 runs of each; grabs after 1, 10 and 30 s of rest; frame times without
the drawing):

    NEDO_PULL_WAKE=1 (the default)
        A rule of the pointers: a pull lifts the network's step scales back to their initial size when its
        pointer first goes farther than an edge of the cloth (3 cm) from where it pressed, or when its patch
        trails it by more than NEDO_PULL_REACH. Rested cloth lifts (108 of 108 grabs, ending 1.3 to 2.5 cm
        under the pointer; with the camera level, the patch first trails the pointer by 4 to 5 cm, then catches
        up in 2 to 4 frames, rising up to 4.7 cm in one). It costs nothing in the frame time (8.2 to 8.6 ms at
        rest, against 8.2 to 8.5 without it), and nothing at rest until the first pull: after one, the scales
        stay raised and the cloth that was lifted keeps settling, slowly and one way, for 15 s or more. A press,
        a tap or a finger that trembles within an edge wakes nothing; a pointer that stops after its first move,
        on cloth that falls asleep again under it, can be lifted late and with a jerk (by the reach); and the
        first move wakes the whole cloth, far parts included, as cloth that has just landed is.
    NEDO_START=gravity NEDO_STEPS=10
        The NeDO web demo's configuration: its start and its time step, 1/300 s, which is also the network's
        training time step. Rested cloth lifts (108 of 108 grabs; they end 2 to 4 cm under the pointer),
        with NEDO_PULL_WAKE=0 too. Frames take twice as long (16 to 18 ms at rest, against 8.2 to 8.5): on a
        60 Hz display a frame then takes two refreshes, and the cloth, which advances 1/30 s a frame, moves at
        half the pace it has with the defaults. The sphere's speed limit doubles with the steps (5.3 m/s
        against 2.7; moving at it, frames take 31 to 34 ms, and one in five takes longer than 1/30 s). Cloth at
        rest trembles (lying flat, a mean speed of 1.2 to 1.3 mm/s against 0.03 to 0.05), cloth dropped flat
        lands in wrinkles (3 to 4.5 cm high a second after the drop and up to 3.8 cm after 30 s, against at
        most 1.5 and 1.1 cm), and the sphere pressed down onto them presses them flat and grips them, but a
        drag along the ground then ends after 0.15 to 0.3 m of 0.5, on the folds that it pushes up (15 of 15
        presses and 9 of 9 drags, at 5 or 10 steps).
        With NEDO_NETWORK=native, frames take 9.7 to 10.5 ms at rest and 24 to 25 ms while the sphere moves at
        its limit, and the wrinkles last longer (3 to 4.3 cm high after 30 s in every run).
        NEDO_START=gravity alone, at 5 steps, frees the cloth too, but its pulls end 5 to 7 cm under the
        pointer, cloth at rest moves three times as much as at 10 steps (a mean speed of 4 to 5 mm/s lying
        flat), and it lands in wrinkles too (2 to 3.3 cm high a second after the drop).
"""


import argparse
import ctypes
import glob
import itertools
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

# The NeDO solver, the package nedo_warp next to this file.
from nedo_warp import energy as colliders
from nedo_warp.driver import ClothDriver
from nedo_warp.model import Material


# Settings

parser = argparse.ArgumentParser(description="Run cloth simulation",
                                 epilog=__doc__ and __doc__[__doc__.index("The solver reads"):].rstrip(),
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
                    help="cells along a side of the 6 m cloth (default: 200)")
if __name__ == "__main__":
    args = parser.parse_args()  # before Warp starts: --help and argument errors need no GPU
    if args.resolution < 1:
        parser.error("--resolution must be at least 1")

gravity = 9.80665  # [m/s^2], along -y
frameTime = 1.0 / 30.0  # [s]
epsilon = sys.float_info.epsilon

# The sphere keeps sphereFloorGap between it and the ground, room for cloth caught under it (sphere_floor, with
# NEDO_SPHERE_FLAT=0; see sphereFlat). A pointer's target stays `thickness` outside the sphere, and seen from
# below the ground a pointer drags cloth within 2 x thickness of the ground along it (Cloth._pointer_target) [m].
thickness = 0.001
sphereFloorGap = 0.02

# A touch or a click grabs every cloth particle within fingerRadius of the picked point, on the same sheet (see
# Particle.group / drag_anchor), and the pointer pulls them through springs (update_anchors): a fingertip patch.
# At most maxGrabs pointers pull at once, with maxGrabMembers particles over all of their patches.
fingerRadius = 0.08
maxGrabs = 8
maxGrabMembers = 4096

# The camera's near clipping plane [m] (Camera.init), where a pointer's ray starts (ray_from_screen): nothing
# nearer the eye is drawn, nor picked. The depth buffer's 24 bits resolve about distance^2 / (nearPlane x 2^24),
# 0.015 mm at 5 m. With a plane ten times nearer, the far one of two layers of cloth in contact shows through
# the near one in specks along creases, and the ground through cloth that lies on it.
nearPlane = 0.1

# The NeDO solver (examples/nedo_warp). It costs one network pass per vertex and iteration, hence the cloth's
# 200 cells (--resolution).
nedoSteps = int(os.environ.get("NEDO_STEPS", "5"))            # time steps per frame: 1/150 s at 30 frames per second
nedoIterations = int(os.environ.get("NEDO_ITERATIONS", "5"))  # network iterations per time step
nedoDensity = float(os.environ.get("NEDO_DENSITY", "0.2"))    # cloth mass per area [kg/m^2]
nedoStretch = float(os.environ.get("NEDO_STRETCH", "200.0"))  # membrane shear modulus mu [N/m]; the first Lame parameter is twice it
nedoBend = float(os.environ.get("NEDO_BEND", "0.003"))        # bending stiffness per length of hinge [N]
nedoPull = float(os.environ.get("NEDO_PULL", "6.0e4"))        # stiffness per area of a pointer's pull on its patch [N/m^3]
nedoPullReach = float(os.environ.get("NEDO_PULL_REACH", "0.22"))  # farthest the pointer leads the cloth [m]
# The two bound the force of a pull: stiffness x patch area (about 0.02 m^2) x reach, about 265 N. The rim of
# the patch stretches by about that force over (nedoStretch x the rim's length, 100 N): edges at 1.6 to 2.4
# times their length in ordinary drags, 3 to 4 times for a moment under a flick, and 4 to 4.5 times for as
# long as a pull is held against a locked anchor or against another pointer, back to the drape's 1.5 on
# release (measured). A reach of 0.083 (100 N) halves the stretch under a flick and triples the lag of a lift;
# 100 times the stiffness with a reach of 1 m leaves edges stretched 40 to 60 times.
nedoWeights = os.environ.get("NEDO_WEIGHTS") or None          # NEDW weight file (default: the converted release checkpoint)
nedoNetwork = (os.environ.get("NEDO_NETWORK") or "tiles").lower()  # the network's kernels on CUDA: tiles or native
if nedoNetwork not in ("tiles", "native"):
    raise ValueError(f"NEDO_NETWORK={nedoNetwork}: choose tiles or native")
# Damping. The optimiser stops after a few iterations, so each step ends a little off its minimum, a
# different way every step: without damping the settled cloth keeps moving (about 1 mm a frame over
# most of it). The NeDO release has none for cloth; its web demo does, and these are its presets for cloth,
# as rates so that they do not depend on the time step: air drag [1/s], blend of a vertex's velocity
# toward its neighbours' [1/s], and a further decay [1/s] of the speeds under a sleep speed [m/s].
nedoDampingPresets = {
    "off": (0.0, 0.0, 0.0, 0.0),
    "minimal": (0.4, -300.0 * math.log(1.0 - 0.025), 0.045, -300.0 * math.log(0.84)),
    "low": (0.9, -300.0 * math.log(1.0 - 0.045), 0.05, -300.0 * math.log(0.78)),
    "medium": (1.8, -300.0 * math.log(1.0 - 0.08), 0.055, -300.0 * math.log(0.72)),
    "high": (3.2, -300.0 * math.log(1.0 - 0.12), 0.06, -300.0 * math.log(0.65)),
}
nedoDamping = os.environ.get("NEDO_DAMPING", "low").lower()
if nedoDamping not in nedoDampingPresets:
    raise ValueError(f"NEDO_DAMPING={nedoDamping}: choose one of {', '.join(nedoDampingPresets)}")
# What the sphere does at cloth that did not get out of its way (Cloth._sphere_room, _sphere_slide):
#   slide  the part of its move that runs at that cloth is taken off: it goes along or over it;
#   1      its whole move is held back: it stands still for as long as it is sent at cloth that stays;
#   0      it goes where it is sent, through that cloth (a heap it is driven into: frames of 0.1 to 1 s).
nedoSphereRoom = (os.environ.get("NEDO_SPHERE_ROOM") or "slide").lower()
if nedoSphereRoom not in ("0", "1", "slide"):
    raise ValueError(f"NEDO_SPHERE_ROOM={nedoSphereRoom}: choose one of 0, 1, slide")
# The sphere at the ground (NEDO_SPHERE_FLAT): 1, it goes down into the ground, its centre down to a frame's move
# above sphereLow (sphere_floor: 93 mm at 200 cells and 5 steps, a face of 0.49 m radius on the sphere of 0.5 m; 183
# mm and 0.47 m at 10 steps), and is cut flat sphereCut above it: its face presses the cloth under it onto the ground
# and carries it along; 0, it stays sphereFloorGap above the ground. The face is at the height of the contact radius
# of the colliders (cloth that lies on the ground rests 1.94 mm above it), so that its rim goes over that cloth and
# does not push it ahead: a layer under it is pressed by 0.5 N a vertex on each side. That layer goes with the side
# that has more friction, the ground's 0.65 or the face's sphereFaceFriction, whatever the press; with 2.0 the face
# carries it with 0.67 N a vertex: pressed on the cloth lying flat, the cloth under the face follows 83 % of a quick
# move and 67 % of the first quarter of a turn, and the sheet winds up for half a turn in the first turn and 0.6 to
# 0.7 of a turn in two, the face slipping on it more and more (0.3 to 0.5 with NEDO_SLIDE=0; pressed to 0.25 m after
# a drag, 5 runs each); with 3.0 it winds no further and the sphere stops at half its move (measured). Its
# round part has the friction of the sphere (0.4) as before, so that a drape slides off it.
# The flat sphere's moves are fitted to the cloth (Cloth._sphere_room, _sphere_slide) as the round sphere's are, but at
# the ground (sphere_pressing: its lowest point within one frame's move of sphereLow), where two rules of a ball
# squashed on the ground hold (sphere_lead). It never comes at the cloth lower than sphereLow: under its face that cloth
# is at most sphereCut (the contact radius) inside it, where the face presses it back into the gap. And it never runs
# ahead of the cloth within a frame's move of sphereLow that lies on other cloth (a ray straight down from each vertex
# there meets that cloth, Cloth._cloth_under): held between the face and that cloth, it does not get out of its way, and
# a fold 2 to 40 mm high that the sphere ran into stayed inside it for seconds (measured). Such cloth is crumpled on
# itself and gets out slowly: run ahead of, under a sphere of 0.5 or 1.25 m pressed onto the drape, 219 to 418 vertices
# went 27 to 55 mm inside it, 1 to 41 were still there a second later and the last left after 2 to 3.7 s, edges
# stretched to 6 to 38 times their length (3 runs each; with NEDO_SLIDE=0, 119 to 571 of them went 48 to 53 mm inside
# and 37 to 150 were still there 5 s later, and neither a stiffer
# contact, no friction inside it, a push along the normal of the round part nor a woken network freed them, measured).
# Run ahead of where its lower layer lies lower than sphereLow, cloth stayed 2 to 7 mm inside for 1.4 to 3.3 s in 6 of
# 12 presses of a sphere of 1.25 m onto the fallen sheet (the 4 vertices looked at: folds pinched at the rim of the
# face; measured with NEDO_SLIDE=0). The sphere goes over such cloth instead. Cloth with only the ground under it, the
# wrinkles of a sheet lying there, it runs ahead of as of higher cloth, and its face presses them flat. When it ran
# ahead of none of the cloth within a frame's move of sphereLow, a sphere of 1.25 m pressed onto the fallen sheet
# stopped 1.0 to 1.1 m up on its wrinkles (13 to 27 mm high; 10 of 10 runs), 0.9 m up when pressed at a centimetre a
# frame (6 of 6); now, pressed at 6 cm a frame, it comes down in 28 to 65 frames in 6 of 8 runs (the others stopped 0.27
# and 0.68 m up), at a centimetre a frame in 144 frames in 3 of 3 (measured), and pressed at 12 cm a frame, at a slant
# (the camera pitched by 0.5) or after it was dragged through the sheet, it stopped lower than before but often part way
# (0.09 to 0.37, 0.89 to 1.08 and 0.09 to 0.83 m, 3 runs each; measured with NEDO_SLIDE=0): on folds that the press
# itself makes of the wrinkles. Pressed at 6 cm a frame, it stretches a few edges under the face, where its rim squeezes
# the wrinkles into the ground, to 1.7 to 3.3 times their length while it comes down (1.04 to 1.08 when it ran ahead of
# none of that cloth), and leaves edges up to 1.5 times their length there while it is down, 2.1 times when it stopped
# part way on a fold (1.02 pressed at a centimetre a frame; 1.01 to 1.09 once it is lifted, measured). Grown while it is
# down, its face widens until the ring of cloth that its rim pushes out folds onto itself and holds it: spread for 5 s
# from 0.5 m toward 1.25 m, it reached 0.72 to 0.78 m (0.65 to 0.67 m when it ran ahead of none of the cloth near the
# ground; 3 runs each, measured). Its floor keeps the cloth that holds it below its centre, where going over it lifts
# the sphere (with the centre down at sphereCut, that cloth was above the centre: run ahead of, it stayed inside the
# sphere for 3.6 to 3.9 s in a heap; not run ahead of, it held the sphere at the ground after the turns; measured with
# NEDO_SLIDE=0). Not running ahead of folds ends a drag at the ground: the round part pushes the sheet ahead of its rim,
# which rises into a fold lying on itself, and the sphere rides up onto it (dragged at 2 cm a frame, a sphere of 0.5 m
# stopped after 0.41 to 0.44 m of 0.5, about 1 cm up, in 5 of 5 runs, 0.30 to 0.34 m with all the cloth near the ground
# in its way; at 6 cm a frame it went the whole way in 5 of 5, measured). Down at the ground, a sphere of 1.25 m grips a
# face 2.5 m across: two turns of it tear at the ring of cloth at its rim, 5900 to 7100 edges longer than twice their
# length while it turns (the longest 13 to 59 times), 550 to 1350 of them still 5 s after the lift, when the cloth there
# still moves at 0.8 to 1.4 m/s; a sphere of 0.5 m leaves 4 to 34 such edges while it turns and none after (measured, 8
# runs each; with NEDO_SLIDE=0 and all the cloth near the ground holding it, the sphere of 1.25 m left 5800 to 6800 and
# 1700 to 3400 edges, the longest 8 to 51 times). Moved through a heap of cloth near the ground (its centre asked at
# 0.52 m), it stretched no edge of the heap more than 2.5 times its length in 9 of 10 runs (9 edges in the tenth) and
# none 8 s after the lift in 10 of 10, while the cloth it ran into went up to 52 mm inside it, for at most 0.8 s
# (measured; with NEDO_SLIDE=0, 2 to 192 such edges while it moved in 20 of 20 runs, and still 8 s after the lift in 3
# of 20, up to 4.7 times their length: a strip pinched on itself, held where it touches itself by the truncation of the
# steps).
# Higher cloth, and all the cloth away from the ground, gets out of its way: there the sphere moves as the round one
# (with the second rule for all the cloth below its centre, a sphere pressed onto a heap moved 1 to 11 cm of 50,
# and one under the fallen drape could not be moved, measured).
nedoSphereFlat = os.environ.get("NEDO_SPHERE_FLAT") or "1"
if nedoSphereFlat not in ("0", "1"):
    raise ValueError(f"NEDO_SPHERE_FLAT={nedoSphereFlat}: choose 0 or 1")
sphereFlat = nedoSphereFlat == "1"
sphereCut = 0.002
sphereLow = 2.0 * sphereCut
sphereFaceFriction = 2.0
# Left alone, cloth that has lain still on the ground for a second or more does not rise under a grab. The
# network moves the whole cloth with one step scale per axis, set from its mean over all the vertices. From the
# NeDO release's start of each time step's iterations ("adaptive": the inertial position moved down by what the
# vertex fell in the last step, nothing for cloth that lies still), every step starts at the cloth's own minimum,
# the gradient repeats, and the network takes its vertical scale down to its floor (e^-20 m) within 1 to 3 s of
# the landing; the pull of a fingertip's patch, some 20 of the 40,401 vertices, does not raise it again. Two
# switches free it (what each costs is in the docstring, under Settings):
#   NEDO_START=gravity  each step starts from the inertial position moved down by g dt^2, the NeDO web demo's
#                       only start (the release's "gravity"): every step has a fall to undo, and the scale stays
#                       up. The web demo runs it at 1/300 s, NEDO_STEPS=10.
#   NEDO_PULL_WAKE=1    the default: a pull lifts the scales that are below the solver's initial one up to it when
#                       its pointer first goes farther than an edge of the cloth from where it pressed, or when its
#                       patch trails it by more than the reach (ClothDriver's pull_wake).
nedoStart = (os.environ.get("NEDO_START") or "adaptive").lower()
if nedoStart not in ("adaptive", "gravity"):
    raise ValueError(f"NEDO_START={nedoStart}: choose adaptive or gravity")
nedoPullWake = os.environ.get("NEDO_PULL_WAKE") or "1"
if nedoPullWake not in ("0", "1"):
    raise ValueError(f"NEDO_PULL_WAKE={nedoPullWake}: choose 0 or 1")
nedoSlide = os.environ.get("NEDO_SLIDE") or "1"
if nedoSlide not in ("0", "1"):
    raise ValueError(f"NEDO_SLIDE={nedoSlide}: choose 0 or 1")

# Farthest the sphere moves, and most its radius changes, in one frame [m]; faster gestures rubber-band. The cloth
# sets them when it is attached (Cloth._attach, from prepare, init or init_headless; with several cloths, the last one
# attached) to what its time steps move cloth out of the way. Until then they are 0: the sphere turns, but neither
# moves (but for a lift off the ground) nor grows. The cloth applies them again to each frame, and holds the
# sphere back from cloth that did not get away (Cloth.simulate).
sphereMoveLimit = 0.0
sphereGrowLimit = 0.0

wp.init()
wp.set_device("cuda")


# The cloth


class State(Flag):
    RUN = auto()        # the simulation runs (P)
    STEP = auto()       # one step, also while paused (Space / Right)
    TIME_STEP = auto()  # a step is one time step of the solver, not a frame (S)
    WIREFRAME = auto()  # the cloth is drawn as lines (W)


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
    # Fingertip grab group: (particle id, world offset from the primary particle at
    # grab time, or when the drag of a locked anchor starts). Each is pulled toward
    # its place around the pointer and none is held (only a locked anchor holds its
    # patch). A grab of a fingertip-sized patch both feels natural and distributes
    # the pull: one vertex would pull the cloth through the few edges around it.
    group: list = field(default_factory=list)
    # False from a press on a locked anchor until the pointer moves (see still) or the anchor is unlocked
    # (Delete): its patch stays held where it is meanwhile, and the pull then starts from there and goes on
    # until the release, even if the pointer comes back (Cloth.update_anchors).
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
    height ``y_offset`` at the start, advanced by the NeDO solver (examples/nedo_warp), grabbed and pulled by the
    pointers. The solver works on the device; the host keeps pinned copies of the positions and of the inverse
    masses (``hostPos``, ``hostInvMass``), which the pointers read and edit between frames.

    - A grab holds nothing. The pointer pulls its fingertip patch through springs, one per vertex toward that
      vertex's place around the pointer, and the pull is bounded: the pointer leads the patch by a limited
      distance. The patch is cloth like the rest: it stops at other cloth, at the sphere and at the ground, and
      trails the pointer when the cloth resists. Only a locked anchor holds vertices: its patch, where it was
      when it was locked, also while a pointer presses it without moving (a click leaves it there); a drag of
      it pulls the patch from where it is. The sphere and the ground are not held off by a lock: a sphere that
      is moved over a locked patch pushes it out of its way and out of shape (by tens of centimetres, one
      vertex by up to a metre), and the patch is then held as the sphere left it.
    - The sphere and the ground are colliders of the solver: a penalty with friction inside the contact radius,
      and a truncation that no step of the cloth passes. A sphere that moves is another matter: the cloth gets
      out of its way in a few bounded hops per time step, so the sphere's own speed is limited (see `_attach`),
      and its surface runs no more than one frame's move ahead of cloth that does not give way
      (`_sphere_room`). Free cloth lags a few centimetres inside the sphere while it is pushed and comes out
      when the sphere stops. Cloth pushed into other cloth gets away more slowly: the sphere slows down, with
      cloth in it by up to that frame's move (89 mm at 200 cells). Cloth that does not get away at all (a heap
      in front of the sphere, at any height) takes off the sphere's move the part that runs at it
      (`_sphere_slide`): the sphere goes along that cloth or over it, turned aside or lifted, and stays where
      that took it (it has no weight). Cloth caught between the sphere and the ground stays in the sphere by
      what it is thicker than the room left there (up to 9 cm seen).
    """

    def __init__(self, y_offset, num_x, num_y, spacing):
        super().__init__("cloth")

        self.spacing = spacing
        self.anchors: list[Particle] = []
        self.activeGrabs = []  # (pointer, ids, offsets) of each pull of the frame, see update_anchors
        self._quad = None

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

        # triangles
        self.numTris = 2 * num_x * num_y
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

        self.numCols = num_y + 1  # grid stride: vertex i is in row i // numCols, column i % numCols
        self.restPos = wp.array(pos, dtype=wp.vec3)
        self.hostInvMass = wp.array(inv_mass, dtype=float, device="cpu", copy=False, pinned=True)
        self.hostPos = wp.array(pos, dtype=wp.vec3, device="cpu", copy=False, pinned=True)

        self.pos = None  # the solver's positions (see _attach)
        self.normals = wp.zeros(self.numParticles, dtype=wp.vec3)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)  # (numTris, 3)
        self.pos_gl_buffer = GLuint()
        self.normals_gl_buffer = GLuint()
        self.triIds_gl_buffer = GLuint()
        self._pos_gl = None  # CUDA's view of the GL buffers, made by init() (none without OpenGL)
        self._normals_gl = None
        # Click-time picking scratch (brute-force ray cast).
        self._pickDist = wp.zeros(1, dtype=float)
        self._pickFace = wp.zeros(1, dtype=wp.int32)

        self.driver = None  # the solver, made by prepare(), init() or init_headless() (see _attach)
        self._stalled = False
        self._mesh = None  # the cloth's triangles for the rays of _cloth_under, made at their first use

        print(f"{self.numParticles} vertices, {self.numTris} triangles")

    def _attach(self):
        """Make the NeDO solver of the cloth; its positions become the cloth's, and the sphere's limits its."""
        # Pairs are searched within the query radius. Below 0.7 spacings a flat sheet lists no pair with
        # itself; the contact radius must stay inside what one truncated step leaves of that radius.
        gamma = 0.85
        query_radius = min(0.02, 0.6 * self.spacing)
        self.contactRadius = min(0.002, (1.0 - gamma) * query_radius)
        self.driver = ClothDriver(
            self.restPos.numpy(), self.hostTriIds, steps=nedoSteps, iterations=nedoIterations, frame_dt=frameTime,
            material=Material(density=nedoDensity, tri_ke=nedoStretch, tri_ka=2.0 * nedoStretch, edge_ke=nedoBend),
            weights=nedoWeights, pull_stiffness=nedoPull, pull_reach=nedoPullReach, max_grabs=maxGrabs,
            max_members=maxGrabMembers, pull_wake=nedoPullWake == "1",
            gravity=gravity, initialization=nedoStart, dat_gamma=gamma,
            query_radius=query_radius, contact_radius=self.contactRadius, cloth_friction=0.4, network=nedoNetwork,
            dat_slide=nedoSlide == "1",
            **dict(zip(("damping_rate", "smoothing_rate", "sleep_speed", "sleep_rate"),
                       nedoDampingPresets[nedoDamping])))
        # How fast the sphere may move and grow. A time step moves cloth out of its way in at most
        # `predictor_passes` hops of one ball radius, each with a search for pairs. One hop goes to the growth;
        # of the others, cloth pushed into other cloth covers about a third without lagging more than a
        # centimetre or two inside the sphere (measured at 200 cells: with all of them, 8 to 34 cm inside and
        # frames of up to 190 ms; with a third, 12 to 15 mm and 40 ms). A third it is, 2.7 m/s at 30 frames a
        # second, and never more than 0.5 m a frame (for NEDO_STEPS far above the default); faster gestures
        # rubber-band. Cloth that gets away more slowly still, in front of a large sphere or in a heap, is
        # handled frame by frame by `_sphere_room` and `_sphere_slide` (NEDO_SPHERE_ROOM).
        global sphereMoveLimit, sphereGrowLimit
        config = self.driver.config
        sphereGrowLimit = nedoSteps * config.ball_radius
        sphereMoveLimit = min(0.5, (config.predictor_passes - 1) * sphereGrowLimit / 3.0)
        # The solver's arrays are the cloth's: picking, normals and drawing read them.
        self.pos = self.driver.positions
        self._mesh = None

    def init(self, **kwargs):
        self._quad = gluNewQuadric()

        # The simulation keeps its state in plain device arrays (as in init_headless), copied into these GL
        # buffers once a frame by a brief map -> copy -> unmap (_upload_gl): CUDA never holds a GL buffer
        # mapped across the frame, while GL draws from it.
        host_pos = self.hostPos.numpy()
        glGenBuffers(1, ctypes.pointer(self.pos_gl_buffer))
        glBindBuffer(GL_ARRAY_BUFFER, self.pos_gl_buffer)
        glBufferData(GL_ARRAY_BUFFER, host_pos.nbytes, host_pos, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        self._pos_gl = wp.RegisteredGLBuffer(int(self.pos_gl_buffer.value),
                                             flags=wp.RegisteredGLBuffer.WRITE_DISCARD,
                                             fallback_to_copy=False)

        normals = np.zeros((self.numParticles, 3), dtype=np.float32)
        glGenBuffers(1, ctypes.pointer(self.normals_gl_buffer))
        glBindBuffer(GL_ARRAY_BUFFER, self.normals_gl_buffer)
        glBufferData(GL_ARRAY_BUFFER, normals.nbytes, normals, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        self._normals_gl = wp.RegisteredGLBuffer(int(self.normals_gl_buffer.value),
                                                 flags=wp.RegisteredGLBuffer.WRITE_DISCARD,
                                                 fallback_to_copy=False)

        # The index buffer never changes: plain static GL upload, no interop.
        tri_ids = self.hostTriIds
        glGenBuffers(1, ctypes.pointer(self.triIds_gl_buffer))
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.triIds_gl_buffer)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, tri_ids.nbytes, tri_ids, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

        if self.driver is None:  # not made by prepare()
            self._attach()

    def prepare(self):
        """Make the solver and compile its kernels, before run() takes the display: on an empty kernel cache that
        takes a minute or more, and inside the first frame it held the screen on a buffer that was never drawn."""
        if self.driver is None:
            self._attach()
        self.driver.load_kernels(Cloth.add_normals.module)

    def init_headless(self):
        """The GL-free counterpart of init(), with the same simulation: to test and benchmark it without a
        display."""
        if self.driver is None:  # not made by prepare()
            self._attach()

    def pre_render(self, **kwargs):
        self.update_anchors()
        if state & (State.RUN | State.STEP):
            self.simulate(steps=1 if State.TIME_STEP in state else None)
        self.update_mesh()
        if self._pos_gl is not None:
            # The ground, drawn before the cloth, draws the cloth's shadow from these buffers.
            self._upload_gl()

    def render(self, **kwargs):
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
        # Its two sides in two colours, both drawn (no culling). Without the polygon offset of the fills: a layer
        # pushed back by its slope came through the layer 2 mm over it (the other side's colour in specks along
        # folds) and the sphere's lines through the cloth.
        clip_look().use_surface(ClipLook.CLOTH_FRONT, ClipLook.CLOTH_BACK, 0.22, 40.0)
        offset = glIsEnabled(GL_POLYGON_OFFSET_FILL)
        glDisable(GL_POLYGON_OFFSET_FILL)
        glDisable(GL_CULL_FACE)
        glDrawElements(GL_TRIANGLES, 3 * self.numTris, GL_UNSIGNED_INT, None)
        glEnable(GL_CULL_FACE)
        if offset:
            glEnable(GL_POLYGON_OFFSET_FILL)
        glUseProgram(0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)

        # The anchors: white balls, red when selected, under the fixed-function light (Scene.init)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        host_pos = self.hostPos.numpy()
        for anchor in filter(lambda a: a.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED), self.anchors):
            if anchor.flags & AnchorFlag.SELECTED:
                glColor3f(0.9, 0.1, 0.1)
            else:
                glColor3f(1.0, 1.0, 1.0)
            glPushMatrix()
            pos = host_pos[anchor.id]
            glTranslatef(pos[0], pos[1], pos[2])
            gluSphere(self._quad, 0.02, 40, 40)
            glPopMatrix()

    def reset(self):
        wp.copy(self.hostPos, self.restPos)
        wp.synchronize_device(self.pos.device)  # hostPos is read on the host by the next frame
        for anchor in self.anchors:
            anchor.flags &= ~(AnchorFlag.ACTIVE | AnchorFlag.LOCKED)
        self.driver.reset()

    def drag_anchor(self, screen_x, screen_y) -> Optional[Particle]:
        origin, direction = ray_from_screen(screen_x, screen_y)

        # Find the closest locked anchor hit by the ray
        near_anchor: Optional[Particle] = None
        min_anchor_dist = None
        host_pos = self.hostPos.numpy()
        # ... that no pointer is dragging already: two pointers on one anchor would share its one target,
        # and the first to lift would lock it again under the other. ray_to_sphere meets the whole line, also
        # behind the ray's start: an anchor counts only if it is in front of it, where it is drawn (the middle
        # of the two distances is the anchor's own).
        for anchor in filter(lambda a: a.flags & AnchorFlag.LOCKED and not a.flags & AnchorFlag.ACTIVE,
                             self.anchors):
            dist = ray_to_sphere(origin, direction, wp.vec3f(host_pos[anchor.id]), 0.08)
            if dist and dist[0] + dist[1] > 0.0 and (not min_anchor_dist or dist[0] < min_anchor_dist):
                min_anchor_dist = dist[0]
                near_anchor = anchor

        # Find the closest triangle hit by the ray (brute force, click-time only)
        self._pickDist.fill_(1.0e6)
        self._pickFace.fill_(-1)
        wp.launch(kernel=Cloth.cast_ray,
                  dim=self.numTris,
                  inputs=[origin, direction, self.pos, self.triIds],
                  outputs=[self._pickDist])
        wp.launch(kernel=Cloth.cast_ray_face,
                  dim=self.numTris,
                  inputs=[origin, direction, self.pos, self.triIds, self._pickDist],
                  outputs=[self._pickFace])
        tri_id = int(self._pickFace.numpy()[0])
        min_tri_dist = float(self._pickDist.numpy()[0])
        hit = tri_id >= 0

        # Ids already claimed by another anchor (primary or patch member) are off
        # limits: a vertex follows one pointer, or stays with one lock.
        claimed = {a.id for a in self.anchors}
        for a in self.anchors:
            claimed.update(mid for mid, _ in a.group)

        # The pressed particle and its depth: the first unclaimed vertex of the face hit, or else the frontmost
        # unclaimed particle within fingerRadius of the ray (smallest depth, the distance to the ray as a mild
        # tiebreak). A finger has area: a press on the visible edge of the fabric (the rim of a heap on the
        # floor, what one grabs to flatten it) can miss every triangle by a few millimetres. Layers hidden
        # behind lie farther along the ray, so the frontmost is the visible one.
        particle_id = -1
        grab_depth = 0.0
        if hit:
            for k in range(3):
                cand = self.hostTriIds[tri_id, k].item()
                if cand not in claimed:
                    particle_id = cand
                    grab_depth = min_tri_dist
                    break
        if particle_id < 0:
            o = np.array([origin[0], origin[1], origin[2]])
            dn = np.array([direction[0], direction[1], direction[2]])
            rel = host_pos - o
            t = rel @ dn
            perp2 = np.einsum('ij,ij->i', rel, rel) - t * t
            cand = (t > 0.0) & (perp2 < fingerRadius * fingerRadius)
            if claimed:
                cand[np.fromiter(claimed, dtype=np.int64)] = False
            idx = np.nonzero(cand)[0]
            if len(idx):
                score = t[idx] + 2.0 * np.sqrt(np.maximum(perp2[idx], 0.0))
                j = int(idx[np.argmin(score)])
                particle_id = j
                grab_depth = float(t[j])
        if particle_id < 0 and not min_anchor_dist:
            return None

        # Check if the sphere is hit by the ray before any hit anchor or fabric: by its near side, the one that
        # is drawn, in front of the ray's start
        dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius)
        if dist and dist[0] > 0.0 and (not near_anchor or dist[0] < min_anchor_dist) \
                and (particle_id < 0 or dist[0] < grab_depth):
            return None

        # Check if the hit locked anchor is closer than the hit fabric
        if near_anchor and (particle_id < 0 or min_anchor_dist <= grab_depth):
            near_anchor.flags |= AnchorFlag.ACTIVE
            near_anchor.screen = wp.vec2(screen_x, screen_y)
            near_anchor.pulling = False  # held where it is until the pointer moves (update_anchors)
            return near_anchor.drag()
        if particle_id < 0:
            return None

        anchor = Particle(id=particle_id,
                          screen=wp.vec2(screen_x, screen_y),
                          depth=grab_depth)

        # Fingertip grab: the pointer pulls every particle within fingerRadius of
        # the picked one, each toward its place around the pointer (world offsets
        # from the primary at grab time; see update_anchors), skipping claimed ids.
        anchor.group = self._fingertip_patch(particle_id, host_pos, claimed)

        self.anchors.append(anchor)
        return anchor.drag()

    def _fingertip_patch(self, particle_id, host_pos, claimed):
        """Membership of a fingertip grab centered on particle_id: every particle
        within fingerRadius, restricted to the SAME SHEET. A Euclidean ball also
        captures occluded layers folded behind the visible one (grabbing through
        the fabric); the grid ring distance <= fingerRadius/spacing filter is
        topological (same layer) by construction. Returns the group list of
        (member id, world offset from the primary)."""
        center = host_pos[particle_id]
        d2 = np.einsum('ij,ij->i', host_pos - center, host_pos - center)
        near = d2 < fingerRadius * fingerRadius
        ring = int(np.ceil(fingerRadius / self.spacing))
        rows = np.arange(self.numParticles) // self.numCols
        cols = np.arange(self.numParticles) % self.numCols
        pr, pc = particle_id // self.numCols, particle_id % self.numCols
        near &= (np.abs(rows - pr) <= ring) & (np.abs(cols - pc) <= ring)
        group = []
        for mid in np.nonzero(near)[0]:
            mid = int(mid)
            if mid == particle_id or mid in claimed:
                continue
            off = host_pos[mid] - center
            group.append((mid, wp.vec3f(off[0], off[1], off[2])))
        return group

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
            # A grab holds nothing: the pointer pulls its fingertip patch through springs (see
            # ClothDriver.frame). Only a locked anchor holds vertices: its whole patch, where it is (one
            # held vertex would carry the cloth's weight through the few edges around it).
            pulled = particle.flags & AnchorFlag.ACTIVE and particle.pulling
            held = particle.flags & AnchorFlag.LOCKED and not pulled
            inv_mass[ids] = 0.0 if held else 1.0
            if not pulled:
                continue
            target = self._pointer_target(particle, pos)
            offsets = np.zeros((len(ids), 3), dtype=np.float32)
            for k, (_, off) in enumerate(particle.group):
                offsets[k + 1] = (off[0], off[1], off[2])
            pointer = np.array([target[0], target[1], target[2]], dtype=np.float64)
            self.activeGrabs.append((pointer, ids, offsets))

        self.anchors[:] = [anchor for anchor in self.anchors if anchor.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)]

    def _pull_from_here(self, particle, pos):
        """Start the pull of a pressed anchor that was locked from where its patch is now: the ray of the
        press point, with this frame's camera, is shifted to go through the primary particle, whose depth along
        it becomes the anchor's, so that the target leaves the particle by what the pointer moves from there;
        the patch's members are pulled toward the shape they have now."""
        origin, direction = ray_from_screen(*particle.origin)
        center = pos[particle.id]
        here = wp.vec3(center[0], center[1], center[2])
        particle.depth = wp.dot(here - origin, direction)
        particle.shift = here - (origin + direction * particle.depth)
        particle.group = [(mid, wp.vec3f(*(pos[mid] - center))) for mid, _ in particle.group]
        particle.pulling = True

    def _pointer_target(self, particle, pos):
        """Where the pointer sends a grabbed particle: the point of its screen ray (shifted for a dragged locked
        anchor) at the particle's depth, after the depth rules (near side of the sphere, ground)."""
        screen_x, screen_y = particle.screen
        origin, direction = ray_from_screen(screen_x, screen_y)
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
        d = wp.dot(Ground.NORMAL, direction)
        if wp.abs(d) > 1e-3:
            depth = -wp.dot(Ground.NORMAL, origin) / d
            if camera.pos[1] >= 0.0 and 0.5 < depth < particle.depth:
                particle.depth = depth
            elif (camera.pos[1] < 0.0
                  and wp.abs(pos[particle.id][1]) <= 2.0 * thickness
                  and depth > particle.depth):
                particle.depth = depth

        return origin + direction * particle.depth

    def simulate(self, steps=None):
        """One frame, or ``steps`` time steps when fewer than a frame's are asked for (the time-step mode, S)."""
        driver = self.driver
        count = driver.steps if steps is None else max(min(int(steps), driver.steps), 1)
        # What the sphere does in this frame is spread over the `count` time steps.
        # Its move and its growth are always cut by one factor: Sphere.translate and Sphere.resize kept
        # the two together clear of the ground, and any common fraction of them stays clear when the
        # sphere is clear before the frame (every pose the app commits is; `_sphere_slide`, which
        # changes the move alone, keeps what it makes of it clear of the ground for this growth).
        # First, no farther than the cloth can follow in these steps (the limits are for a whole frame;
        # the time-step mode runs fewer steps). In the time-step mode the rest of an edit waits for the
        # next steps, its turn with it (while paused, the edits of several frames add up); in a running
        # frame the rest is dropped: the sphere rubber-bands.
        share = count / driver.steps
        keep = 1.0
        moved = wp.length(sphere.dc)
        if moved > sphereMoveLimit * share:
            keep = min(keep, sphereMoveLimit * share / moved)
        if abs(sphere.dr) > sphereGrowLimit * share:
            keep = min(keep, sphereGrowLimit * share / abs(sphere.dr))
        if keep < 1.0:
            if count < driver.steps:
                sphere.rest_dc = sphere.dc * (1.0 - keep)
                sphere.rest_dr = sphere.dr * (1.0 - keep)
                turn = quat_fraction(sphere.dq, keep)
                sphere.rest_dq = sphere.dq * wp.quat_inverse(turn)
                sphere.dq = turn
            sphere.dc = sphere.dc * keep
            sphere.dr = sphere.dr * keep
        # Then, no further at cloth in its way than that cloth leaves room for. The part of the move
        # that runs at cloth with no room is taken off and dropped (`_sphere_slide`). What it makes of
        # the move is held to the speed limit again (backing off from a growth, or from the ground,
        # can add to it): in the time-step mode the growth that this takes off waits, the move does not.
        # At the ground the flat sphere's rules need the height of the cloth under the cloth near it (sphere_lead).
        under = None
        if nedoSphereRoom != "0" and sphere_pressing() and (wp.length(sphere.dc) > 0.0 or sphere.dr != 0.0):
            under = self._cloth_under()
        if nedoSphereRoom == "slide" and self._sphere_slide(share, under) != 0:
            moved = wp.length(sphere.dc)
            if moved > sphereMoveLimit * share:
                within = sphereMoveLimit * share / moved
                if count < driver.steps:
                    sphere.rest_dr = sphere.rest_dr + sphere.dr * (1.0 - within)
                sphere.dr = sphere.dr * within
                sphere.dc = sphere.dc * within
        # What is left is cut as a whole (`_sphere_room`), and in the time-step mode that rest waits as well.
        # The turn is not cut: a turn runs at no cloth.
        keep = self._sphere_room(share, under)
        if keep < 1.0:
            if count < driver.steps:
                sphere.rest_dc = sphere.rest_dc + sphere.dc * (1.0 - keep)
                sphere.rest_dr = sphere.rest_dr + sphere.dr * (1.0 - keep)
            sphere.dc = sphere.dc * keep
            sphere.dr = sphere.dr * keep
        self._write_colliders(count)
        driver.frame(self.hostPos, self.hostInvMass, self.activeGrabs, steps=count)
        if driver.stalled and not self._stalled:
            print("cloth: more cloth pairs than the solver can list; the cloth stands still until it is reset")
        self._stalled = driver.stalled
        # hostPos is pinned: the copy back is asynchronous and host readers do not wait for it.
        wp.synchronize_stream()

    def _cloth_under(self):
        """Height of the highest cloth straight under each vertex [m], 0 where there is only the ground: a ray
        cast down from each vertex near the ground (lower than a frame's move above sphereLow) against the
        cloth's triangles but its own, from the positions of the last frame (sphere_lead). It waits for the
        device."""
        if self._mesh is None:
            self._meshIndices = wp.array(self.hostTriIds.ravel(), dtype=wp.int32)
            self._mesh = wp.Mesh(points=self.pos, indices=self._meshIndices)
            self._underDevice = wp.zeros(self.numParticles, dtype=float)
            self._under = wp.zeros(self.numParticles, dtype=float, device="cpu", pinned=True)
        self._mesh.refit()
        wp.launch(kernel=Cloth.cloth_under, dim=self.numParticles,
                  inputs=[self._mesh.id, self.pos, self.triIds, sphereLow + sphereMoveLimit],
                  outputs=[self._underDevice])
        wp.copy(self._under, self._underDevice)
        wp.synchronize_stream()
        return self._under.numpy()

    def _sphere_room(self, share, under=None):
        """The part of the sphere's move and growth that the cloth in front of it leaves room for.

        The surface may come at a vertex by the gap between them and ``sphereMoveLimit`` more (times ``share``,
        the part of a frame that is simulated): what the time steps move cloth out of the way. A vertex
        that is still inside the sphere did not get away, and leaves that much less: the surface never
        runs more than one frame's move ahead of cloth that does not give way. The sphere is free to move
        away from it. Returns the largest fraction of the frame's move and growth, taken together, that
        every vertex leaves room for.
        """
        dc = np.array([sphere.dc[0], sphere.dc[1], sphere.dc[2]], dtype=np.float32)
        dr = float(sphere.dr)
        if nedoSphereRoom == "0" or (not dc.any() and dr == 0.0):
            return 1.0
        offset = self.hostPos.numpy() - np.array([sphere.center[0], sphere.center[1], sphere.center[2]],
                                                 dtype=np.float32)
        distance = np.sqrt(np.einsum("ij,ij->i", offset, offset))
        approach = offset @ dc / np.maximum(distance, 1.0e-9) + dr  # of the surface, toward each vertex
        pressing = sphere_pressing()
        if pressing:
            approach[offset[:, 1] < sphereLow - float(sphere.center[1])] = 0.0
        ahead = approach > 0.0  # false for a vertex that is nowhere
        if not ahead.any():
            return 1.0
        gap = distance[ahead] - float(sphere.radius)
        lead = sphere_lead(offset, ahead, pressing, under)
        room = np.maximum(gap, 0.0) + share * np.clip(lead + gap, 0.0, lead)
        return min(1.0, float((room / approach[ahead]).min()))

    # `_sphere_slide`: most vertices (and the ground) whose room the move is fitted to, and how far inside
    # that room it is kept [m] (so that rounding does not leave a vertex with no room a move at it).
    slidePlanes = 8
    slideSlack = 1.0e-5

    def _sphere_slide(self, share, under=None):
        """The move nearest to the one asked for that runs at no vertex by more than its room (the room of
        `_sphere_room`) and keeps the sphere above the ground (NEDO_SPHERE_ROOM=slide, the default).

        Where the common factor of `_sphere_room` stops the sphere at cloth that does not give way, this
        takes off the move only the part that runs at that cloth: the sphere goes along it or over it
        (turned aside or lifted, and it stays where that took it), and one that grows into it backs off.
        The vertex that the move overruns the most is added, one at a time, to the few the move is
        fitted to. The move is left as it was asked for (but for the ground, which is never passed),
        and `_sphere_room` then holds the sphere as it does without this, when no move is allowed or
        the nearest one is more than twice as long as the move and the growth asked for together: a
        sphere that grows between cloth on two sides more than 120 degrees apart would run off
        sideways, far for a little growth. What this makes of the move is cut by `_sphere_room` all the
        same, which is what keeps it on the safe side when more than ``slidePlanes`` vertices decide
        it. Returns the number of vertices (and the ground) the move was fitted to, -1 when it was
        left as asked.
        """
        dc = np.array([sphere.dc[0], sphere.dc[1], sphere.dc[2]], dtype=np.float64)
        dr = float(sphere.dr)
        if not dc.any() and dr == 0.0:
            return 0
        center = np.array([sphere.center[0], sphere.center[1], sphere.center[2]], dtype=np.float64)
        offset = self.hostPos.numpy().astype(np.float64) - center
        distance = np.sqrt(np.einsum("ij,ij->i", offset, offset))
        # Farther vertices have room for any move this ends with (at most twice `reach` long) and
        # the growth.
        reach = np.linalg.norm(dc) + abs(dr)
        near = (distance > 1.0e-9) & (distance - float(sphere.radius) < 3.0 * reach + 1.0e-4)
        pressing = sphere_pressing()
        if pressing:
            near &= offset[:, 1] >= sphereLow - center[1]
        normal = offset[near] / distance[near, None]
        gap = distance[near] - float(sphere.radius)
        lead = sphere_lead(offset, near, pressing, under)
        room = np.maximum(gap, 0.0) + share * np.clip(lead + gap, 0.0, lead)
        # Along each normal the move may be this long; the last one is the ground's.
        floor_y = sphere_floor(float(sphere.radius) + dr)
        normal = np.vstack((normal, [0.0, -1.0, 0.0]))
        most = np.append(room - dr - self.slideSlack, center[1] - floor_y)
        fitted = []
        move = dc
        while len(fitted) < self.slidePlanes:
            over = normal @ move - most
            worst = int(np.argmax(over))
            if over[worst] <= 0.5 * self.slideSlack or worst in fitted:
                break
            fitted.append(worst)
            move = nearest_within(dc, normal[fitted], most[fitted])
            if move is None or np.linalg.norm(move) > 2.0 * (reach + self.slideSlack):
                if dc[1] < floor_y - center[1]:  # a growth whose lift an earlier small step dropped
                    sphere.dc = wp.vec3(float(dc[0]), float(floor_y - center[1]), float(dc[2]))
                return -1
        if not fitted and dc[1] >= floor_y - center[1]:
            return 0
        # The ground exactly (the search stops within half the slack of it, or at ``slidePlanes``).
        sphere.dc = wp.vec3(float(move[0]), float(max(move[1], floor_y - center[1])), float(move[2]))
        return len(fitted)

    def _write_colliders(self, count):
        """The ground and the sphere at the end of each of the ``count`` time steps, with their motion."""
        center = np.array([sphere.center[0], sphere.center[1], sphere.center[2]], dtype=np.float64)
        dc = np.array([sphere.dc[0], sphere.dc[1], sphere.dc[2]], dtype=np.float64)
        dr = float(sphere.dr)
        # rotation vector of the frame's rotation
        w = max(-1.0, min(1.0, float(sphere.dq[3])))
        sn = math.sqrt(max(0.0, 1.0 - w * w))
        turn = np.zeros(3)
        if sn > 1.0e-6:
            turn = np.array([sphere.dq[0], sphere.dq[1], sphere.dq[2]], dtype=np.float64) * (2.0 * math.acos(w) / sn)
        for k in range(count):
            a = (k + 1) / count
            end = center + a * dc
            radius = float(sphere.radius) + a * dr
            key = (tuple(end), radius, tuple(dc / count), dr / count, tuple(turn / count))
            motion = dict(contact_radius=self.contactRadius, friction=0.4, linear=dc / count,
                          angular=turn / count, growth=dr / count)
            if sphereFlat:
                body = colliders.cut_sphere(end, radius, (0.0, -1.0, 0.0), end[1] - sphereCut,
                                            face_friction=sphereFaceFriction, **motion)
            else:
                body = colliders.sphere(end, radius, **motion)
            self.driver.set_colliders(k, [
                colliders.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=self.contactRadius,
                                     friction=0.65),
                body,
            ], key=(count, sphereFlat, sphereCut, sphereFaceFriction) + key)

    def update_mesh(self):
        self.normals.zero_()
        wp.launch(kernel=Cloth.add_normals,
                  dim=self.numTris,
                  inputs=[self.pos, self.triIds, self.normals])
        wp.launch(kernel=Cloth.normalize_normals,
                  dim=self.numParticles,
                  inputs=[self.normals])

    def _upload_gl(self):
        # Upload the sim results to the GL buffers: brief map -> device copy ->
        # unmap (unmap orders the copy against subsequent GL reads).
        dst = self._pos_gl.map(dtype=wp.vec3, shape=(self.numParticles,))
        wp.copy(dst, self.pos)
        self._pos_gl.unmap()
        dst = self._normals_gl.map(dtype=wp.vec3, shape=(self.numParticles,))
        wp.copy(dst, self.normals)
        self._normals_gl.unmap()
        # Make sure all the CUDA operations have completed before calling OpenGL
        wp.synchronize_stream()

    # Kernels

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
    @wp.kernel
    def cloth_under(mesh: wp.uint64,
                    pos: wp.array(dtype=wp.vec3),
                    tri_ids: wp.array2d(dtype=wp.int32),
                    top: float,
                    under: wp.array(dtype=float)):
        # The height of the first cloth a ray straight down from a vertex lower than `top` meets, not counting the
        # triangles of the vertex itself (it starts on them, at most six of them: eight tries); 0 for the ground.
        i = wp.tid()
        p = pos[i]
        height = float(0.0)
        if p[1] < top:
            down = wp.vec3(0.0, -1.0, 0.0)
            gone = float(0.0)
            for k in range(8):
                query = wp.mesh_query_ray(mesh, p + gone * down, down, p[1] - gone)
                if not query.result:
                    break
                face = query.face
                if tri_ids[face, 0] != i and tri_ids[face, 1] != i and tri_ids[face, 2] != i:
                    height = p[1] - gone - query.t
                    break
                gone = gone + query.t + 1.0e-6
        under[i] = height

    @staticmethod
    @wp.kernel
    def cast_ray(origin: wp.vec3,
                 direction: wp.vec3,
                 pos: wp.array(dtype=wp.vec3),
                 tri_ids: wp.array2d(dtype=wp.int32),
                 min_dist: wp.array(dtype=float)):
        # Picking, pass 1: brute-force Moller-Trumbore over all triangles,
        # atomic_min of the nearest hit distance. Runs once per CLICK (not per
        # frame), so a spatial structure is unnecessary.
        f = wp.tid()
        a = pos[tri_ids[f, 0]]
        e1 = pos[tri_ids[f, 1]] - a
        e2 = pos[tri_ids[f, 2]] - a
        h = wp.cross(direction, e2)
        det = wp.dot(e1, h)
        if wp.abs(det) < 1.0e-12:
            return
        inv = 1.0 / det
        s = origin - a
        u = wp.dot(s, h) * inv
        if u < 0.0 or u > 1.0:
            return
        q = wp.cross(s, e1)
        v = wp.dot(direction, q) * inv
        if v < 0.0 or u + v > 1.0:
            return
        t = wp.dot(e2, q) * inv
        if t > 1.0e-6:
            wp.atomic_min(min_dist, 0, t)

    @staticmethod
    @wp.kernel
    def cast_ray_face(origin: wp.vec3,
                      direction: wp.vec3,
                      pos: wp.array(dtype=wp.vec3),
                      tri_ids: wp.array2d(dtype=wp.int32),
                      min_dist: wp.array(dtype=float),
                      face_out: wp.array(dtype=wp.int32)):
        # Picking, pass 2: re-test and claim the face matching the winning
        # distance (ties race benignly -- any coincident face is a valid pick).
        f = wp.tid()
        d = min_dist[0]
        if d >= 1.0e6:
            return
        a = pos[tri_ids[f, 0]]
        e1 = pos[tri_ids[f, 1]] - a
        e2 = pos[tri_ids[f, 2]] - a
        h = wp.cross(direction, e2)
        det = wp.dot(e1, h)
        if wp.abs(det) < 1.0e-12:
            return
        inv = 1.0 / det
        s = origin - a
        u = wp.dot(s, h) * inv
        if u < 0.0 or u > 1.0:
            return
        q = wp.cross(s, e1)
        v = wp.dot(direction, q) * inv
        if v < 0.0 or u + v > 1.0:
            return
        t = wp.dot(e2, q) * inv
        if wp.abs(t - d) < 1.0e-6:
            face_out[0] = f


def sphere_floor(radius):
    """Lowest height of the centre of a sphere of this radius: one frame's move above sphereLow (sphereFlat: the cloth
    near the ground that it does not run into, sphere_lead, then always lies below its centre), or sphereFloorGap
    between it and the ground."""
    return sphereLow + sphereMoveLimit if sphereFlat else radius + sphereFloorGap


def sphere_pressing():
    """Whether the flat sphere is at the ground (see sphereFlat): its lowest point, as a whole sphere, is within
    one frame's move of the cloth that lies on the ground."""
    return sphereFlat and float(sphere.center[1]) - float(sphere.radius) < sphereLow + sphereMoveLimit


def sphere_lead(offset, which, pressing, under=None):
    """How far the surface of the sphere may run ahead of the vertices ``which`` (at ``offset`` [n, 3] from its
    centre) that do not get out of its way: what the time steps of a frame move cloth out of it, sphereMoveLimit.
    At the ground (``pressing``), not at all for those within a frame's move of sphereLow that lie on other cloth
    (``under``: the height of the cloth under each vertex [N], 0 for the ground, from Cloth._cloth_under; None for
    none but the ground). See sphereFlat."""
    if not pressing or under is None:
        return sphereMoveLimit
    held = (offset[which, 1] < sphereLow + sphereMoveLimit - float(sphere.center[1])) & (under[which] > 0.0)
    return sphereMoveLimit * ~held


def nearest_within(wanted, normals, most):
    """The vector nearest to ``wanted`` whose part along each of the unit ``normals`` [k >= 1, 3] is at most
    ``most`` [k], or None when there is none. It is the nearest point to ``wanted`` on up to three of the
    planes ``normals . x = most``: every such set is tried (k is small), and the nearest that fits is kept.
    Exact for answers of the size of ``wanted`` and ``most``; one that lies hundreds of times farther
    (between planes that all but face each other) can be missed, and None returned."""
    wanted = np.asarray(wanted, dtype=np.float64)
    slack = 1.0e-12 * (1.0 + np.abs(most).max() + np.linalg.norm(wanted))
    best = None
    least = math.inf
    for size in range(min(len(normals), 3) + 1):
        for chosen in itertools.combinations(range(len(normals)), size):
            trial = wanted
            if size:
                planes = normals[list(chosen)]
                gram = planes @ planes.T
                if abs(np.linalg.det(gram)) < 1.0e-12:  # two of them (nearly) the same direction
                    continue
                trial = wanted - np.linalg.solve(gram, planes @ wanted - most[list(chosen)]) @ planes
            if (normals @ trial <= most + slack).all():
                off = float(np.sum((trial - wanted) ** 2))
                if off < least:
                    best, least = trial, off
    return best


# The look


def _srgb_to_linear(*srgb):
    """A colour from sRGB components in [0, 1] to linear light, with gamma 2.2 as tools/cloth_snapshot.py."""
    return tuple(float(c) ** 2.2 for c in srgb)


def _unit(*v):
    length = math.sqrt(sum(c * c for c in v))
    return tuple(c / length for c in v)


def _glsl_vec3(v):
    return "vec3({:.7f}, {:.7f}, {:.7f})".format(*v)


def _gl_program(vertex: str, fragment: str):
    program = glCreateProgram()
    for kind, source in ((GL_VERTEX_SHADER, vertex), (GL_FRAGMENT_SHADER, fragment)):
        shader = glCreateShader(kind)
        glShaderSource(shader, source)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            raise RuntimeError(f"shader compile failed: {glGetShaderInfoLog(shader)}")
        glAttachShader(program, shader)
        glDeleteShader(shader)  # deleted with the program
    glLinkProgram(program)
    if not glGetProgramiv(program, GL_LINK_STATUS):
        raise RuntimeError(f"shader link failed: {glGetProgramInfoLog(program)}")
    return program


class ClipLook:
    """The look of the clips of tools/nedo_scene_clip.py, drawn with OpenGL.

    Those clips are ray cast by tools/cloth_snapshot.py; here the same scene is rasterised by three GLSL 1.20
    programs with its colours, lights and tone:

    - the cloth is two-sided: its front (the side its winding normal points to) orange, its back blue, lit per
      pixel by ambient light, a key and a fill light that both follow the camera (whatever side is seen is lit)
      and a white highlight of the key; smooth normals, but the face's where they turn from it by more than
      about 75 degrees (across sharp folds);
    - the sphere is a grey ball under the same lights, with its lines painted on it a shade darker (to show it
      turn; lines drawn over it would come through the cloth lying on it);
    - the ground y = 0 is an unlit checker of 0.5 m cells, averaged where a pixel covers more than a quarter of
      a cell, darkened to 0.55 where cloth or the sphere is straight above it (the cloth, and a disc for the
      sphere, are drawn flattened onto it), and fading into the background with the distance d as
      exp(-(d / fade)^2), fade = max(24 m, 3 x the camera's distance to its target) (the clip takes 4 x the
      size of the cloth's bounding box where this takes 4 x the cloth's 6 m side);
    - the background is a gradient by the height of the view ray: light grey at the horizon, grey-blue above,
      grey below;
    - light is added up in linear light and written with gamma 1/2.2.

    What the clip has and this has not: 2 x 2 rays per pixel (the display's framebuffer is not multisampled,
    so edges are not smoothed). The cloth starts filled (W shows its wireframe, in its two colours); the
    anchors are white balls (red when selected) under OpenGL's fixed-function light (Scene.init).
    """

    CLOTH_FRONT = _srgb_to_linear(0.95, 0.58, 0.28)
    CLOTH_BACK = _srgb_to_linear(0.30, 0.55, 0.92)
    SPHERE = _srgb_to_linear(0.60, 0.60, 0.60)
    SPHERE_LINES = _srgb_to_linear(0.50, 0.50, 0.50)
    GROUND_LIGHT = _srgb_to_linear(0.84, 0.84, 0.82)
    GROUND_DARK = _srgb_to_linear(0.68, 0.68, 0.66)
    SKY_TOP = _srgb_to_linear(0.76, 0.80, 0.85)
    SKY_HORIZON = _srgb_to_linear(0.93, 0.93, 0.94)
    SKY_BELOW = _srgb_to_linear(0.74, 0.74, 0.75)
    AMBIENT, KEY, FILL, SHADOW = 0.16, 0.85, 0.30, 0.55
    # The lights in eye space (x right, y up, the camera looking down -z), as tools/cloth_snapshot.py places
    # them: the key from the upper left about 50 degrees off the view axis, the fill from the right.
    KEY_DIRECTION = _unit(-0.45, 0.65, 0.60)   # -0.60 forward + 0.65 up - 0.45 right
    FILL_DIRECTION = _unit(0.60, -0.25, 0.70)  # -0.70 forward + 0.60 right - 0.25 up
    GROUND_Y = 0.0
    GROUND_HALF = 500.0  # half side of the ground quad [m]: far beyond where it has faded out
    CHECKER = 0.5        # side of a checker cell [m]
    EXTENT = 6.0         # side of the cloth [m], for the fog

    _COMMON = """#version 120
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
    _SKY_VERTEX = """#version 120
uniform vec3 rayX;
uniform vec3 rayY;
uniform vec3 rayZ;
varying vec3 ray;
void main() {
    ray = rayZ + gl_Vertex.x * rayX + gl_Vertex.y * rayY;
    gl_Position = vec4(gl_Vertex.xy, 0.0, 1.0);
}
"""
    _SKY_FRAGMENT = """
varying vec3 ray;
void main() {
    gl_FragColor = vec4(encode(background(normalize(ray))), 1.0);
}
"""
    # The ground quad, and the cloth and the sphere's disc flattened onto the ground (their shadow).
    _GROUND_VERTEX = """#version 120
uniform float groundY;
varying vec3 world;
void main() {
    world = vec3(gl_Vertex.x, groundY, gl_Vertex.z);
    gl_Position = gl_ModelViewProjectionMatrix * vec4(world, 1.0);
}
"""
    _GROUND_FRAGMENT = """
const vec3 GROUND_LIGHT = {ground_light};
const vec3 GROUND_DARK = {ground_dark};
uniform vec3 eye;
uniform float checker;
uniform float fade;
uniform float pixelAngle;
uniform float shade;
varying vec3 world;
void main() {{
    vec3 ray = world - eye;
    float dist = length(ray);
    vec3 d = ray / max(dist, 1.0e-30);
    float cells = floor(world.x / checker) + floor(world.z / checker);
    float parity = cells - 2.0 * floor(0.5 * cells);
    vec3 albedo = mix(GROUND_LIGHT, GROUND_DARK, parity);
    // The two colours averaged where one pixel covers about a cell (no moire far away).
    float footprint = dist * pixelAngle / max(abs(d.y), 0.02);
    albedo = mix(albedo, 0.5 * (GROUND_LIGHT + GROUND_DARK), clamp(footprint / checker - 0.25, 0.0, 1.0));
    float f = dist / fade;
    gl_FragColor = vec4(encode(mix(background(d), shade * albedo, exp(-f * f))), 1.0);
}}
"""
    _SURFACE_VERTEX = """#version 120
varying vec3 eyePosition;
varying vec3 eyeNormal;
varying vec3 objectPosition;
void main() {
    eyePosition = (gl_ModelViewMatrix * gl_Vertex).xyz;
    gl_ClipVertex = vec4(eyePosition, 1.0);  // for the cut of the flat sphere (Sphere.draw)
    eyeNormal = gl_NormalMatrix * gl_Normal;
    objectPosition = gl_Vertex.xyz;
    gl_Position = ftransform();
}
"""
    _SURFACE_FRAGMENT = """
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
void main() {{
    vec3 d = normalize(eyePosition);
    // The face's normal, on the side seen.
    vec3 face = cross(dFdx(eyePosition), dFdy(eyePosition));
    float faceLength = length(face);
    vec3 n = faceLength > 0.0 ? face / faceLength : -d;
    if (dot(n, d) > 0.0)
        n = -n;
    // The smooth normal on the side seen, where it stays near the face's.
    float smoothLength = length(eyeNormal);
    if (smoothLength > 1.0e-6) {{
        vec3 s = eyeNormal / smoothLength;
        if (!gl_FrontFacing)
            s = -s;
        if (dot(s, n) > 0.25)
            n = s;
    }}
    vec3 albedo = gl_FrontFacing ? frontAlbedo : backAlbedo;
    if (sphereLines > 0.0) {{
        // The lines gluSphere draws (sphereLines slices around z and as many stacks), 2 pixels wide, painted
        // on the ball rather than drawn over it: lines drawn over it came through the cloth lying on it.
        vec3 p = normalize(objectPosition);
        float a = atan(p.y, p.x) / 6.28318531;
        float width = min(fwidth(a), fwidth(fract(a + 1.0)));  // either jumps at a seam, not both
        float meridian = abs(fract(a * sphereLines + 0.5) - 0.5) / max(width * sphereLines, 1.0e-6);
        float b = acos(clamp(p.z, -1.0, 1.0)) / 3.14159265 * sphereLines;
        float parallel = abs(fract(b + 0.5) - 0.5) / max(fwidth(b), 1.0e-6);
        albedo = mix(linesAlbedo, albedo, smoothstep(0.5, 1.5, min(meridian, parallel)));
    }}
    float diffuse = {ambient:.4f} + {key:.4f} * max(dot(n, KEY_DIRECTION), 0.0)
                  + {fill:.4f} * max(dot(n, FILL_DIRECTION), 0.0);
    float highlight = specular * pow(max(dot(n, normalize(KEY_DIRECTION - d)), 0.0), shininess);
    gl_FragColor = vec4(encode(albedo * diffuse + vec3(highlight)), 1.0);
}}
"""

    def __init__(self):
        common = self._COMMON.format(sky_top=_glsl_vec3(self.SKY_TOP), sky_horizon=_glsl_vec3(self.SKY_HORIZON),
                                     sky_below=_glsl_vec3(self.SKY_BELOW))
        self.sky = _gl_program(self._SKY_VERTEX, common + self._SKY_FRAGMENT)
        self.ground = _gl_program(self._GROUND_VERTEX, common + self._GROUND_FRAGMENT.format(
            ground_light=_glsl_vec3(self.GROUND_LIGHT), ground_dark=_glsl_vec3(self.GROUND_DARK)))
        self.surface = _gl_program(self._SURFACE_VERTEX, common + self._SURFACE_FRAGMENT.format(
            key_direction=_glsl_vec3(self.KEY_DIRECTION), fill_direction=_glsl_vec3(self.FILL_DIRECTION),
            ambient=self.AMBIENT, key=self.KEY, fill=self.FILL))
        self.uniforms = {}
        for program, names in ((self.sky, ("rayX", "rayY", "rayZ")),
                               (self.ground, ("groundY", "eye", "checker", "fade", "pixelAngle", "shade")),
                               (self.surface, ("frontAlbedo", "backAlbedo", "specular", "shininess",
                                               "sphereLines", "linesAlbedo"))):
            for name in names:
                self.uniforms[program, name] = glGetUniformLocation(program, name)
        self.eye = np.zeros(3)
        self.fade = 4.0 * self.EXTENT
        self.pixelAngle = 1.0e-3

    def begin_frame(self, target_distance: float):
        """Take the camera of this frame (the modelview matrix holds its view) and draw the background."""
        view = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float64).reshape(4, 4).T
        projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).reshape(4, 4).T
        height = max(int(glGetIntegerv(GL_VIEWPORT)[3]), 1)
        world = np.linalg.inv(view)  # columns: right, up, backward, eye
        self.eye = world[:3, 3]
        self.pixelAngle = 2.0 / (projection[1, 1] * height)
        self.fade = max(4.0 * self.EXTENT, 3.0 * target_distance, 1.0e-3)

        u = self.uniforms
        glUseProgram(self.sky)
        glUniform3f(u[self.sky, "rayX"], *(world[:3, 0] / projection[0, 0]))
        glUniform3f(u[self.sky, "rayY"], *(world[:3, 1] / projection[1, 1]))
        glUniform3f(u[self.sky, "rayZ"], *(-world[:3, 2]))
        depth, cull = glIsEnabled(GL_DEPTH_TEST), glIsEnabled(GL_CULL_FACE)
        glDisable(GL_DEPTH_TEST)  # nor written: the background stays behind everything
        glDisable(GL_CULL_FACE)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glBegin(GL_QUADS)
        for x, y in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            glVertex2f(x, y)
        glEnd()
        if depth:
            glEnable(GL_DEPTH_TEST)
        if cull:
            glEnable(GL_CULL_FACE)
        glUseProgram(0)

    def draw_ground(self, cloth, sphere):
        """The ground and, on it, the shadow of the cloth (its GL buffers must hold this frame's mesh) and of the
        sphere, cast straight down."""
        u = self.uniforms
        glUseProgram(self.ground)
        glUniform1f(u[self.ground, "groundY"], self.GROUND_Y)
        glUniform3f(u[self.ground, "eye"], *self.eye)
        glUniform1f(u[self.ground, "checker"], self.CHECKER)
        glUniform1f(u[self.ground, "fade"], self.fade)
        glUniform1f(u[self.ground, "pixelAngle"], self.pixelAngle)
        glUniform1f(u[self.ground, "shade"], 1.0)
        cull = glIsEnabled(GL_CULL_FACE)
        glDisable(GL_CULL_FACE)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        half = self.GROUND_HALF
        below = self.eye[1] < self.GROUND_Y
        if below:
            # Seen from below, the ground hides everything (the cloth on it too): at the nearest depth.
            depth_range = glGetFloatv(GL_DEPTH_RANGE)
            glDepthRange(0.0, 0.0)
        glBegin(GL_QUADS)
        for x, z in ((-half, -half), (-half, half), (half, half), (half, -half)):
            glVertex3f(x, self.GROUND_Y, z)
        glEnd()
        if below:
            glDepthRange(float(depth_range[0]), float(depth_range[1]))
        # The shadow, seen from above only (from below, nothing is under the ground): the ground's own colour,
        # darkened, over the ground's pixels. Without the depth test (nor depth writes), which only the ground
        # has written so far: no fight with the coplanar ground, and layers of cloth darken once.
        if self.eye[1] > self.GROUND_Y:
            glUniform1f(u[self.ground, "shade"], self.SHADOW)
            depth = glIsEnabled(GL_DEPTH_TEST)
            glDisable(GL_DEPTH_TEST)
            glEnableClientState(GL_VERTEX_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, cloth.pos_gl_buffer)
            glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
            glBindBuffer(GL_ARRAY_BUFFER, 0)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cloth.triIds_gl_buffer)
            glDrawElements(GL_TRIANGLES, 3 * cloth.numTris, GL_UNSIGNED_INT, None)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
            glDisableClientState(GL_VERTEX_ARRAY)
            center = sphere.center + sphere.dc
            radius = sphere.radius + sphere.dr
            glBegin(GL_TRIANGLE_FAN)
            glVertex3f(center[0], self.GROUND_Y, center[2])
            for k in range(65):
                angle = wp.TAU * k / 64
                glVertex3f(center[0] + radius * math.cos(angle), self.GROUND_Y,
                           center[2] + radius * math.sin(angle))
            glEnd()
            if depth:
                glEnable(GL_DEPTH_TEST)
        if cull:
            glEnable(GL_CULL_FACE)
        glUseProgram(0)

    def use_surface(self, front, back, specular, shininess, sphere_lines=0):
        """Draw with the cloth/sphere program until glUseProgram(0): albedos (linear) of the two sides, and
        the count of slices of a gluSphere drawn, to paint its lines on it (0: none)."""
        u = self.uniforms
        glUseProgram(self.surface)
        glUniform3f(u[self.surface, "frontAlbedo"], *front)
        glUniform3f(u[self.surface, "backAlbedo"], *back)
        glUniform1f(u[self.surface, "specular"], specular)
        glUniform1f(u[self.surface, "shininess"], shininess)
        glUniform1f(u[self.surface, "sphereLines"], float(sphere_lines))
        glUniform3f(u[self.surface, "linesAlbedo"], *self.SPHERE_LINES)


_clipLook: Optional[ClipLook] = None


def clip_look() -> ClipLook:
    """The GL programs of the look, made at the first use (with the context current)."""
    global _clipLook
    if _clipLook is None:
        _clipLook = ClipLook()
    return _clipLook


# The scene


class Scene(Input):

    def __init__(self):
        super().__init__("scene")

    def init(self, width, height):
        glViewport(0, 0, width, height)

        # Fixed-function state. Its light is the anchors' (Cloth.render): the cloth, the sphere, the ground and the
        # background are drawn by the programs of ClipLook.
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_CULL_FACE)
        glLightModelf(GL_LIGHT_MODEL_LOCAL_VIEWER, GL_TRUE)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.2, 0.2, 0.2, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_POSITION, [10.0, 10.0, 10.0, 0.0])

        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 50.0)

        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)

    def render(self, frame, time):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        clip_look().begin_frame(float(wp.length(camera.target - camera.pos)))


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

    NORMAL = wp.vec3(0.0, 1.0, 0.0)

    def __init__(self):
        super().__init__("ground")

    def render(self, frame, time):
        clip_look().draw_ground(cloth, sphere)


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
        # What a step of the simulation left of an edit, to be taken by the next ones (Cloth.simulate).
        self.rest_dc = wp.vec3()
        self.rest_dq = wp.quat_identity()
        self.rest_dr = 0.0
        self._quad = None

    def init(self, **kwargs):
        self._quad = gluNewQuadric()

    def translate(self, dc: wp.vec3):
        self.dc += dc
        # At most sphereMoveLimit a frame (Cloth._attach); faster gestures rubber-band, and Cloth.simulate
        # applies the limit again to the frame. Never lower than sphere_floor (sphereFloorGap above the ground, or
        # the flat sphere's floor). That test is on the whole move of the frame (while paused, the
        # moves of several frames add up), before the limit, so that the part of a move that goes into the ground
        # does not use the limit up, and again after it: the limit scales down a lift that `resize` gave a sphere
        # growing at the ground, and the move can then be longer than the limit by that lift.
        floor_y = sphere_floor(self.radius + self.dr)
        if self.center[1] + self.dc[1] < floor_y:
            self.dc = wp.vec3(self.dc[0], floor_y - self.center[1], self.dc[2])
        l = wp.length(self.dc)
        if l > sphereMoveLimit:
            self.dc = self.dc * (sphereMoveLimit / l)
        if self.center[1] + self.dc[1] < floor_y:
            self.dc = wp.vec3(self.dc[0], floor_y - self.center[1], self.dc[2])

    def rotate(self, dq: wp.quat):
        self.dq = dq * self.dq

    def resize(self, dr: float):
        self.dr = max(-sphereGrowLimit, min(sphereGrowLimit, self.dr + dr))
        # A sphere that grows near the ground is lifted with it (the gap of translate); a flat one widens its face.
        floor_y = sphere_floor(self.radius + self.dr)
        if self.center[1] + self.dc[1] < floor_y:
            lift = wp.vec3(0.0, floor_y - self.center[1] - self.dc[1], 0.0)
            self.dc += lift

    def render(self, **kwargs):
        if (not state & (State.RUN | State.STEP)
                and (wp.length(self.dc) > 0.0 or self.dr != 0.0)):
            self.draw(self.center, self.radius, self.quat, fill=False)
        self.draw(self.center + self.dc, self.radius + self.dr, self.dq * self.quat)

    def draw(self, pos: wp.vec3, rad: float, quat: wp.quat, fill=True):
        # The flat sphere (sphereFlat) is cut where it reaches below sphereCut, as its collider is: the part under
        # that plane is clipped off (the plane is given in world coordinates: the modelview holds the camera's
        # view here; the programs of ClipLook write gl_ClipVertex) and its face is drawn as a disc, as
        # examples/cloth_xpbd_dat.py draws its ball.
        cut = sphereFlat and pos[1] - rad < sphereCut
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
        # The clip's grey ball, with its lines painted on it a shade darker (to show it turn); the outline of a
        # pending edit (lines only) is drawn in that shade.
        if fill:
            clip_look().use_surface(ClipLook.SPHERE, ClipLook.SPHERE, 0.35, 60.0, sphere_lines=40)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            gluSphere(self._quad, rad, 40, 40)
        else:
            clip_look().use_surface(ClipLook.SPHERE_LINES, ClipLook.SPHERE_LINES, 0.35, 60.0)
            glLineWidth(2.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            gluSphere(self._quad, rad, 40, 40)
        glUseProgram(0)
        glPopMatrix()
        if cut:
            glDisable(GL_CLIP_PLANE0)
            face = math.sqrt(max(rad * rad - (sphereCut - pos[1]) ** 2, 0.0))
            colour = ClipLook.SPHERE if fill else ClipLook.SPHERE_LINES
            glPushMatrix()
            glTranslatef(pos[0], sphereCut, pos[2])
            glRotatef(90.0, 1.0, 0.0, 0.0)  # the disc's normal, +z, turned to face the ground
            clip_look().use_surface(colour, colour, 0.35, 60.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL if fill else GL_LINE)
            gluDisk(self._quad, 0.0, face, 40, 1)
            glUseProgram(0)
            glPopMatrix()

    def post_render(self, **kwargs):
        if state & (State.RUN | State.STEP):
            # One simulation step has run,
            # so changes have been integrated and can be reset
            self.center += self.dc
            self.quat = self.dq * self.quat
            self.radius += self.dr
            self.dc = self.rest_dc
            self.dq = self.rest_dq
            self.dr = self.rest_dr
            self.rest_dc = wp.vec3()
            self.rest_dq = wp.quat_identity()
            self.rest_dr = 0.0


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
                # Of the radius the sphere is asked to have: while paused, the pinches of several frames add up.
                asked = sphere.radius + sphere.dr
                sphere.resize(wp.clamp(asked * scale, 0.25, 1.25) - asked)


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
                # Of the radius the sphere is asked to have: while paused, the pinches of several frames add up.
                asked = sphere.radius + sphere.dr
                sphere.resize(wp.clamp(asked * scale, 0.25, 1.25) - asked)


class Keyboard(shaderbang.input.Keyboard):

    def __init__(self):
        super().__init__("keyboard")

    def pre_render(self, **kwargs):
        global state
        if self.pressed(EV_KEY.KEY_P):
            state ^= State.RUN
        if self.pressed(EV_KEY.KEY_R):
            wp.synchronize_stream()
            cloth.reset()
        if self.pressed(EV_KEY.KEY_S):
            state ^= State.TIME_STEP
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


def quat_fraction(q: wp.quat, f: float) -> wp.quat:
    # q^f: the fraction f of the rotation encoded by (normalized) q, i.e. slerp from
    # identity. Used to take the part of a frame's sphere rotation that the time-step
    # mode runs, with the same part of its move.
    w = max(-1.0, min(1.0, q[3]))
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1.0e-6:
        return wp.quat_identity()
    phi = math.acos(w) * f          # the fraction's half-angle
    sn = math.sin(phi) / s
    return wp.quat(q[0] * sn, q[1] * sn, q[2] * sn, math.cos(phi))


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
    cells = args.resolution
    cloth = Cloth(y_offset=2.2, num_x=cells, num_y=cells, spacing=6.0 / cells)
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
    if ret != 0:
        devices.close()
        exit(ret)

    # The inotify stays open: the hot-plug thread reads it until the process exits
    devices.close()
