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
and drawn with OpenGL straight to the display by Shaderbang, without a windowing system (the drawing is
cloth_look.py, next to this file: examples/cloth_xpbd_dat.py draws the same way).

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

The numbers of the paragraph above were measured at 5 network iterations a time step (NEDO_ITERATIONS=5). At 10,
the default (headless at 200 cells, 3 runs of each): pressed onto the fallen sheet, a sphere of 0.5 m turns the
cloth under its face for 0.88 to 0.93 of its first turn (6 runs); dragged there by 0.9 m at 12 mm a frame, it stops
after 0.27 to 0.32 m; spread there by 1.5 % a frame, it stops growing at 0.59 to 0.67 m, and by 12 % a frame, at
0.72 to 0.74 m.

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
    L               The next light: sun -> top -> none -> sun (see CLOTH_SHADOWS below)
    Ctrl+A          Select all anchors
    Delete / Bksp   Remove selected anchors
    N               Lock the cloth where it is at its four corners (anchors, as Ctrl + release makes them)
    X               Show the anchors through what hides them, dimly: off <-> on (off at the start)
    Ctrl+C          Quit

Mouse Controls
--------------
    Left drag on cloth      Grab the cloth under the pointer and pull it
    Left drag on an anchor  Move a locked anchor (it stays locked), also one that cloth or the sphere hides (X shows it)
    Left drag elsewhere     Orbit the camera
    Right drag              Track (pan) the camera
    Scroll wheel            Dolly (zoom) the camera
    Ctrl + release          Lock the grabbed cloth where it is, as a persistent anchor
    Click (no drag)         Toggle anchor selection

Touchscreen Controls
--------------------
    1 finger on cloth       Grab the cloth under the finger and pull it
    1 finger on an anchor   Move a locked anchor (it stays locked), also one that cloth or the sphere hides (X shows it)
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
of the 6 m cloth (default: 200). The first run compiles the solver's Warp kernels before the first frame (15 s
with the network's native kernels: 2 runs with empty kernel caches on an RTX 5090);
later runs load them from Warp's kernel cache.
The solver reads these environment variables:

    NEDO_STEPS        time steps per frame (default: 5, of 1/150 s at 30 frames a second)
    NEDO_PACE         the scene's pace by the clock, as a multiple of real time (default: 0, off: every drawn frame runs
                      NEDO_STEPS time steps, 1/30 s of the cloth, however long it stays on the display, so that the
                      pace follows the display: twice real time on a 60 Hz one, less when a frame takes two refreshes
                      or more). 1: real time; 2: that pace. A drawn frame then runs the time steps that have
                      become due since the last one, as many as fit before the display's refresh, one at least and
                      NEDO_STEPS at most. This bounds the pace both ways: on a 60 Hz display 0.4 to 2 with the default
                      steps, never under 2 with NEDO_STEPS=1; with --async-page-flip, whose pictures wait for no
                      refresh, one step a picture can be more than real time. What does not fit is dropped,
                      never made up later: the scene slows down and the picture keeps its rate. The first four to
                      six frames run one time step each, to find the display's refresh (up to 33 without
                      --triple-buffer where even one takes near half a refresh or more). At 1 on a 60 Hz display
                      frames of two and of three time steps take turns, and the cloth moves half as far again in one
                      picture as in the next; on a display set to 50 Hz (--refresh 50) every frame runs three.
                      The same move of the hand then gives the cloth half the time: the sphere's highest speed is per
                      time of the cloth, and cloth is wound less far by the same turn. Space, Right and the time-step
                      mode (S) are as without NEDO_PACE.
                      While the sphere grows in cloth wound 2.5 turns (200 cells drawn off screen at 3840 x 2400 on an
                      RTX 5090, on a 60 Hz display that is played, not a real one, 3 to 5 runs of each): without it, 28
                      to 30 pictures a second at 0.94 to 1.00 of real time, and 39 to 40 at 1.29 to 1.35 with
                      --triple-buffer, which lets a long frame borrow from a short one and shows each picture up to a
                      refresh later; at 1, 59 to 60 at 0.90 to 0.93, and 60 at 1.00 with --triple-buffer; at 2 with
                      --triple-buffer, 55 to 58 at 1.18 to 1.27 (a little under the pace without it, and the picture
                      keeps its rate). A frame that ends with a look for cuts (NEDO_TEAR) keeps time for it, as long as
                      the last one took: at 2 with --triple-buffer, 54 to 57 pictures a second in the growth that tears
                      cloth wound 2 and 2.5 turns (4 and 8 runs); it tore in all of them, as without NEDO_PACE (4 and 4
                      runs)
    NEDO_START        where each time step starts the network's iterations (default: adaptive): adaptive, the
                      NeDO release's start, the inertial position moved down by what the vertex fell in the last
                      step (by less under twice the sleep speed of NEDO_DAMPING, and not at all under it, or slow
                      ripples go on); gravity, the NeDO web demo's, the inertial position moved down by g dt^2
    NEDO_PULL_WAKE    1 (default): a pull wakes the network's step scales when its pointer first moves; 0: it does
                      not, and cloth at rest on the ground stays there under a grab
    NEDO_ITERATIONS   network iterations per time step (default: 10). With fewer, each step ends further from
                      its minimum: at 5, cloth hanging from the raised sphere never comes to rest (it keeps
                      moving at about 0.1 m/s) and hangs 15 to 24 cm lower, and cloth that a finger drags along
                      the ground falls 0.2 to 1.6 m behind it in 11 drags of 12 (at 10 it stays within 0.15 m
                      in 20 drags of 30, and falls 0.4 to 1.5 m behind in the others). At 10 a frame takes
                      8.6 ms while the cloth lies still and 11 ms in a finger drag (200 cells, headless on an
                      RTX 5090, 2 runs of each). At 300 cells hanging cloth does not rest at 10 either, and at
                      200 it does not at 7
    NEDO_DENSITY      mass of the cloth per area [kg/m^2] (default: 0.2)
    NEDO_STRETCH      membrane shear modulus mu [N/m] (default: 200); the first Lame parameter is twice it
    NEDO_BEND         bending stiffness per length of hinge [N] (default: 0.003)
    NEDO_HEM          1: a webbing is sewn onto the cloth's border, as onto a tarpaulin's; 0 (default): none. It is
                      NEDO_HEM_WIDTH wide (default: 0.06 m; whole rows of cells, one at least, so wider on a grid
                      coarser than that), weighs 0.8 kg/m^2 on top of the cloth (48 g a metre of border) and pulls
                      along the border alone, only when longer than at rest, the more the farther it is drawn: next to
                      nothing in a sheet that hangs. Its stiffness is no setting: it follows from NEDO_STRETCH,
                      NEDO_TEAR_STRETCH and the width, so that a corner holds half of the pull at which the cloth
                      bursts round the largest sphere (Cloth._hem).
                      With NEDO_TEAR=1, a sheet locked at its four corners then holds at them while the sphere,
                      pushed into it, makes a hole. It must be sent far, in several swipes. Headless at 200 cells, up
                      into the middle of a level sheet: it broke through after 11.7 to 13 m with a radius of 0.5 m, 14
                      to 14.2 m with 0.8 m and 15.7 to 15.8 m with 1.25 m; level into a sheet held by two raised
                      corners and two on the ground, after 9.9 to 10.3 m (5 runs). No edge was cut near a corner.
                      The hole of a large sphere is large, near 1900 edges at 1.25 m, and frames are slow while it
                      opens.
                      A sheet locked at four corners comes to rest within 15 s after the hands are off
                      The band is drawn as a dark webbing strap with a light stripe near either edge and metal
                      eyelets, one at each corner and the others about every half metre between, on both sides of
                      the cloth and in the wireframe. The eyelets are drawn only: the cloth has no hole there
    CLOTH_SHADOWS     the light at the start (default: sun); the key L goes on to the next: sun, top, none, sun.
                      top and sun: the light stands in the room, straight above or 41 degrees above the ground, and
                      the cloth and the sphere throw their shadows on the ground, on the cloth and on the sphere
                      (cloth_look.py). 0 (none): the light follows the camera, and the cloth and the sphere throw a
                      shadow on the ground alone, straight down; what the light does not reach is darker with top
                      and sun than with 0
    NEDO_PULL         stiffness per area of a pointer's pull on its patch [N/m^3] (default: 6.0e4)
    NEDO_PULL_REACH   farthest a pointer leads the cloth it pulls [m] (default: 0.22)
    NEDO_PULL_HELD    3 (the default with NEDO_TEAR=1): a pull that the cloth holds the other way (another pointer
                      pulling away from it, or the sphere pressing the cloth to the ground, behind it) also pulls
                      the cloth around its patch, out to that many times the fingertip's radius in the cloth's
                      rest layout, the less the farther; 1 (the default otherwise): the patch alone. A pull away
                      from a locked patch stays its patch's own.
                      With tearing, two fingers pulled apart tear the sheet between them: at a border from the edge
                      between them inward, in the middle across the pull between their patches (headless, pulled
                      3 cm a frame each: 30 cm apart at the far border, the tear starts when they are 1.5 m apart, 6
                      runs; 60 cm apart in the middle, at 3.4 m, 7 runs; both patches kept in all)
    NEDO_DAMPING      off, minimal, low, medium or high: the cloth presets of the NeDO web demo (default: low)
    NEDO_SPHERE_FLAT  1 (default): the sphere goes down to the ground and flattens there, its face gripping
                      the cloth under it; 0: it stops 2 cm above the ground
    NEDO_SPHERE_ROOM  what the sphere does at cloth that did not get out of its way (default: slide):
                      slide, it goes along it or over it; 1, it stands still; 0, it goes through it, and
                      NEDO_SPHERE_THICK and NEDO_TEAR are on unless they are given: the sphere goes where the
                      hand sends it, at the ground too; its round surface carries the cloth in front of it out
                      of its way, layer after layer (SolverConfig.stack in nedo_warp/solver.py), and cloth
                      stretched round it tears (NEDO_TEAR). Headless at 200 cells, grown to 1.25 m from saved states,
                      knots of 3.5 turns tore in 40 of 40 growths (75 to 499 edges), and knots of 3 turns lost more than
                      10 edges in 13 of 42. By the clock a 60 Hz display runs
                      the scene at up to twice real time (NEDO_PACE), and the same hand winds the cloth tighter: with
                      --triple-buffer a hand that turned the sphere 2.5 turns in 4 s tore the cloth in 12 of 12 runs
                      (313 to 578 edges)
    NEDO_SPHERE_THICK 1 (the default with NEDO_SPHERE_ROOM=0): the flat face rests on the cloth under it,
                      one contact radius for each layer of the thickest pile there, and an edge that runs into
                      the sphere through the face is pushed out round its rim, by at most one ball radius of the
                      solver (nedo_warp/solver.py) a time step: some stay through;
                      0 (the default otherwise): the face stays 2 mm above the ground
    NEDO_WEIGHTS      weight file (NEDW) of the network (default: the converted release checkpoint in
                      nedo_warp/weights)
    NEDO_NETWORK      native or tiles: the network's kernels on CUDA (default: native on a GPU of compute
                      capability 8.0 or newer, tiles on an older one). native runs a pass 2.8 times as fast
                      (nedo_warp/native.py); its results differ in the last bits. A frame takes 16.0 and 16.4 ms with
                      tiles while the cloth lies still, 8.6 with native (headless on an RTX 5090, 2 runs of each)
    NEDO_SLIDE        1 (default): a vertex held against another layer keeps the part of its step along it, and
                      only the part toward it is cut (nedo_warp/dat.py, launch_slide); 0: its whole step is
                      scaled down, as the release does, which can leave cloth stretched in a heap and cloth
                      inside the sphere for seconds. The slide costs most where much cloth is pressed together,
                      and GPU memory (its lists take about four times that of the pairs themselves)
    NEDO_TEAR         1 (the default with NEDO_SPHERE_ROOM=0): the cloth tears. Once every NEDO_STEPS time steps, every
                      edge whose stretch across it passes NEDO_TEAR_STRETCH is cut (the stretch of its two triangles in
                      the direction that pulls them apart, the smaller of the two), unless its middle lies deeper than
                      the contact radius (2 mm) in the sphere or the ground, or under the sphere's flat face, and the
                      cloth goes on as the mesh that the cuts leave (nedo_warp/tear.py; R gives the whole cloth back). 0
                      (the default otherwise): it does not tear. Headless at 200 cells, the sphere grown to 1.25 m in
                      cloth wound round it, the hand turning by drawn frames: no edge was cut at 2 turns and at 2.5 (3
                      runs each); grown 128 times from four states of tighter knots (up to 3.5 turns), saved just before
                      the growth, it cut 37 to 445, half of those 190 or fewer. By the clock the same hand winds the
                      cloth tighter (NEDO_SPHERE_ROOM): with --triple-buffer a hand that turned the sphere twice in
                      about 3 s tore the cloth in 4 of 4 runs (102 to 361 edges), and 2.5 times in 4 s in 38 of 38 (54
                      to 434 in 37 of them, half of all 146 or fewer).
                      A tear can run away: in one run a knot stayed stretched to many times its length after the
                      hands were off, the heap crept 5 m along the ground, cloth went through cloth, and it tore on to
                      1964 edges. R gives the whole cloth back.
                      A vertex whose lips cannot start apart is held: no edge is cut at a triangle of it until it is
                      doubled, and it is tried again when the cloth round it moves. With NEDO_PULL_HELD=1 two fingers
                      cannot tear the sheet: their pull is a bounded spring, and the patches slip first
    NEDO_TEAR_STRETCH the stretch across an edge at which the edge is cut (default: 6; from 2 to 12). A property of
                      the cloth: the lower, the weaker. 6 is no measured strength of a fabric: it was fitted so that
                      ordinary play cuts nothing. Headless at 200 cells, a sphere of 0.5 m pushed up into a
                      sheet with NEDO_HEM=1, locked at its corners, broke through after 11.7 to 13 m at 6, 9.7 to
                      9.8 m at 4, 8.5 m at 3 and 6.8 m at 2 (2 runs or more each), the corners holding in all; one of
                      1.25 m cuts thousands of edges at 4 and less, at 2 some of them beside the corners.
                      The sphere grown to 1.25 m in cloth wound two turns by a hand that turned by drawn
                      frames (by the clock: NEDO_TEAR) tore it in none of 8 runs at 6, 1 of 7 at 4 (310 edges), 1 of
                      7 at 3 (one edge) and both runs at 2 (236 and 1934 edges), where ordinary play also loses
                      single edges; two fingers pulling apart in the middle tore it sooner (after 17 frames of pull
                      at 3, 46 at 6) and further (188 edges against 48 to 64)
    NEDO_TEAR_ROOM    with NEDO_TEAR=1, rows kept for that many more vertices and edges than the cloth has
                      (default: 512; 0, none): a cut is written into the running solver, which keeps its pair
                      lists and its captured graph, instead of making it anew (past that room it is made anew,
                      with twice the room from then on, also after R: two slow frames)
    NEDO_STATS        1: every 2 s, a line on what the frames since the last line took: pictures a second, time steps
                      a frame, what a time step takes and what a frame takes beside its time steps (the drawing, the
                      wait for the display), the scene's pace (its time over the clock's), and the sphere: how far it
                      moved, how much of the hand's move cloth in its way took off, and the most that waited for a
                      later frame (the sphere behind the hand). To compare a run with NEDO_PACE and one without
    NEDO_SPHERE_MASS  the sphere's mass [kg] at 0.5 m, as the cube of its radius (default: 0, none). With one, the
                      sphere that no hand holds keeps the motion and the spin that its last held frames gave it; the
                      cloth it touches slows it by the momentum it gives that cloth (the cloth's own budget over
                      the frame), never drives it, and the air slows it at 0.9/s whatever the mass (a throw at the
                      speed limit, 2.68 m/s at 200 cells, goes 3.0 m at most in free air: the hand's choice, not
                      the air's); it has no weight. A hand that stands still before it lets go gives it no motion:
                      it ends where the hand sent it, as without a mass. 4 or more fingers that land take it again.
                      With 2, headless at 200 cells on an RTX 5090 (2 runs of each): a throw at the limit into the
                      cloth hanging at rest goes on 0.6 m in about half a second, a spin of 7.85 rad/s turns a
                      quarter of a turn more, a sphere of 0.25 m (0.25 kg) goes 0.1 m; thrown down and along at
                      the cloth on the ground the sphere comes down onto it and goes on 0.4 to 0.55 m along it;
                      let go while pressing that cloth, it stops within 1 or 2 frames (the face holds the cloth
                      with the hand's press). Frames while it flies cost about what they cost while the hand moves
                      it

When cloth has lain still on the ground for a second or more, the network's vertical step scale, one for the whole
cloth, has sunk to its floor, and a fingertip's patch cannot raise it: left alone, the cloth would stay there under
a grab (0 of 108 grabs lift it with NEDO_PULL_WAKE=0). Two settings free it, the first one by default (measured
headless at 200 cells on an RTX 5090 with NEDO_ITERATIONS=5 NEDO_NETWORK=tiles unless said, 3 to 6 runs of each;
grabs after 1, 10 and 30 s of rest; frame times without the drawing):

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
        first move wakes the whole cloth, far parts included, as cloth that has just landed is. At the default
        10 iterations and native kernels, rested cloth lifts too (24 of 24 grabs after 1 and 10 s of rest, ending
        1.5 to 3.0 cm under the pointer; 3 runs of tools/test_cloth_rested_lift.py).
    NEDO_START=gravity NEDO_STEPS=10
        The NeDO web demo's configuration: its start and its time step, 1/300 s, which is also the network's
        training time step. Rested cloth lifts (108 of 108 grabs; they end 2 to 4 cm under the pointer),
        with NEDO_PULL_WAKE=0 too. Frames take twice as long (16 to 18 ms at rest, against 8.2 to 8.5): on a
        60 Hz display a frame then takes two refreshes, and the cloth, which advances 1/30 s a frame, moves at
        half the pace it has at 5 steps; with NEDO_PACE=1 each frame runs 5 of the 10 steps, in one refresh. The
        sphere's speed limit doubles with the steps (5.3 m/s against 2.7; moving at it, frames take 31 to 34 ms,
        and one in five takes longer than 1/30 s). Cloth at rest trembles (lying flat, a mean speed of 1.2 to 1.3
        mm/s against 0.03 to 0.05), cloth dropped flat lands in wrinkles (3 to 4.5 cm high a second after the drop
        and up to 3.8 cm after 30 s, against at most 1.5 and 1.1 cm), and the sphere pressed down onto them
        presses them flat and grips them, but a drag along the ground then ends after 0.15 to 0.3 m of 0.5, on the
        folds that it pushes up (15 of 15 presses and 9 of 9 drags, at 5 or 10 steps).
        With NEDO_NETWORK=native frames are shorter, and the wrinkles last longer (3 to 4.3 cm high after 30 s in
        every run).
        NEDO_START=gravity alone, at 5 steps, frees the cloth too, but its pulls end 5 to 7 cm under the
        pointer, cloth at rest moves three times as much as at 10 steps (a mean speed of 4 to 5 mm/s lying
        flat), and it lands in wrinkles too (2 to 3.3 cm high a second after the drop).
"""


import argparse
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
from nedo_warp import AIR_DRAG
from nedo_warp import energy as colliders
from nedo_warp import pieces, tear
from nedo_warp.driver import ClothDriver
from nedo_warp.model import Material
from nedo_warp.pace import Pace

# The drawing, the same as examples/cloth_xpbd_dat.py's: cloth_look.py, next to this file.
import cloth_look
from cloth_look import (draw_background, draw_cloth, draw_ground, draw_sphere, forget_views, init_gl, next_light,
                        settle_collector)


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
nedoIterations = int(os.environ.get("NEDO_ITERATIONS", "10"))  # network iterations per time step
# The scene's pace by the clock (nedo_warp/pace.py). 0: every drawn frame runs nedoSteps time steps, however long it
# stays on the display. Otherwise a frame runs the time steps that have become due since the last one, nedoSteps at
# most, and what counts per frame of nedoSteps time steps (the sphere's limits, the cuts) counts by their share.
nedoPace = float(os.environ.get("NEDO_PACE") or "0")
if not 0.0 <= nedoPace < math.inf:
    raise ValueError(f"NEDO_PACE={nedoPace}: scene time over clock time, 0 or more (0: a fixed time every frame)")
nedoStats = os.environ.get("NEDO_STATS", "0") == "1"          # a line every 2 s on what the frames took (Stats)
nedoDensity = float(os.environ.get("NEDO_DENSITY", "0.2"))    # cloth mass per area [kg/m^2]
nedoStretch = float(os.environ.get("NEDO_STRETCH", "200.0"))  # membrane shear modulus mu [N/m]; the first Lame parameter is twice it
nedoBend = float(os.environ.get("NEDO_BEND", "0.003"))        # bending stiffness per length of hinge [N]
# A webbing sewn onto the border (NEDO_HEM): the triangles within nedoHemWidth of it also pull along the border
# (Cloth._hem, nedo_warp/energy.py: strap), as strongly as the four corners need for the sphere to go through the sheet.
nedoHem = os.environ.get("NEDO_HEM") or "0"
if nedoHem not in ("0", "1"):
    raise ValueError(f"NEDO_HEM={nedoHem}: choose 0 or 1")
nedoHemWidth = float(os.environ.get("NEDO_HEM_WIDTH") or "0.06")  # [m]
hemWebbing = 0.8  # what the webbing weighs [kg/m^2]: 48 g a metre at 6 cm, about a polyester strap of that width
if not 0.0 < nedoHemWidth < math.inf:
    raise ValueError(f"NEDO_HEM_WIDTH={nedoHemWidth}: a number above 0")
nedoPull = float(os.environ.get("NEDO_PULL", "6.0e4"))        # stiffness per area of a pointer's pull on its patch [N/m^3]
nedoPullReach = float(os.environ.get("NEDO_PULL_REACH", "0.22"))  # farthest the pointer leads the cloth [m]
# The two bound the force of a pull: stiffness x patch area (about 0.02 m^2) x reach, about 250 N. The rim of
# the patch stretches by about that force over (nedoStretch x the rim's length, 100 N): edges at 1.6 to 2.4
# times their length in ordinary drags, 3 to 4 times for a moment under a flick, and 4 to 4.5 times for as
# long as a pull is held against a locked anchor or against another pointer, back to the drape's 1.5 on
# release (measured at 5 iterations a time step; with NEDO_PULL_HELD=1: a pull held the other way takes more
# cloth otherwise, see nedoPullHeld). A reach of 0.083 (100 N) halves the stretch under a flick and
# triples the lag of a lift; 100 times the stiffness with a reach of 1 m leaves edges stretched 40 to 60 times.
nedoWeights = os.environ.get("NEDO_WEIGHTS") or None          # NEDW weight file (default: the converted release checkpoint)
nedoNetwork = (os.environ.get("NEDO_NETWORK") or "native").lower()  # the network's kernels on CUDA: native or tiles
if nedoNetwork not in ("tiles", "native"):
    raise ValueError(f"NEDO_NETWORK={nedoNetwork}: choose tiles or native")
# Damping. The optimiser stops after a few iterations, so each step ends a little off its minimum, a
# different way every step: without damping the settled cloth keeps moving (about 1 mm a frame over
# most of it, at 5 iterations a time step). The NeDO release has none for cloth; its web demo does, and these are its
# presets for cloth, as rates so that they do not depend on the time step: air drag [1/s], blend of a vertex's
# velocity toward its neighbours' [1/s], and a further decay [1/s] of the speeds under a sleep speed [m/s].
nedoDampingPresets = {
    "off": (0.0, 0.0, 0.0, 0.0),
    "minimal": (0.4, -300.0 * math.log(1.0 - 0.025), 0.045, -300.0 * math.log(0.84)),
    "low": (AIR_DRAG, -300.0 * math.log(1.0 - 0.045), 0.05, -300.0 * math.log(0.78)),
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
# Every number measured in this comment was measured at 5 network iterations a time step (NEDO_ITERATIONS=5).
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
# round part has the friction of the sphere (0.4), so that a drape slides off it.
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
# wrinkles of a sheet lying there, it runs ahead of as of higher cloth, and its face presses them flat. Running
# ahead of none of the cloth within a frame's move of sphereLow, a sphere of 1.25 m pressed onto the fallen sheet
# stops 1.0 to 1.1 m up on its wrinkles (13 to 27 mm high; 10 of 10 runs), 0.9 m up when pressed at a centimetre a
# frame (6 of 6); with this rule, pressed at 6 cm a frame, it comes down in 28 to 65 frames in 6 of 8 runs (the others stopped 0.27
# and 0.68 m up), at a centimetre a frame in 144 frames in 3 of 3 (measured), and pressed level at 12 cm a frame
# it comes down too (3 of 3; measured); pressed at 12 cm a frame at a slant (the camera pitched by 0.5), it stops
# 0.28 to 0.34 m up (3 of 3; measured): on folds that the press
# itself makes of the wrinkles. Pressed at 6 cm a frame, it stretches a few edges under the face, where its rim squeezes
# the wrinkles into the ground, to 1.7 to 3.3 times their length while it comes down (1.04 to 1.08 running ahead of
# none of that cloth), and leaves edges up to 1.5 times their length there while it is down, 2.1 times when it stopped
# part way on a fold (1.02 pressed at a centimetre a frame; 1.01 to 1.09 once it is lifted, measured). Grown while it is
# down, its face widens until the ring of cloth that its rim pushes out folds onto itself and holds it: spread for 5 s
# from 0.5 m toward 1.25 m, it reached 0.72 to 0.78 m (0.65 to 0.67 m running ahead of none of the cloth near the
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
# The flat face rests on the cloth under it (Cloth._face_height: one contact radius for each layer of the thickest
# pile under it), and the end under the face of an edge of the cloth that enters the solid through the face is pushed
# out round the rim, by at most one ball radius (SolverConfig.ball_radius) a time step (SolverConfig.face_edges). Some
# edges stay through. Without the first, layers under the face are pressed into the 2 mm of one; without the second,
# the rim of a face that widens goes between the two ends of an edge, and the edge runs through the sphere.
nedoSphereThick = os.environ.get("NEDO_SPHERE_THICK") or ("1" if nedoSphereRoom == "0" else "0")
if nedoSphereThick not in ("0", "1"):
    raise ValueError(f"NEDO_SPHERE_THICK={nedoSphereThick}: choose 0 or 1")
sphereThick = sphereFlat and nedoSphereThick == "1"
# With NEDO_SPHERE_ROOM=0 the sphere's surface carries the cloth in front of it, layer after layer, out of its way
# (SolverConfig.stack).
sphereStack = nedoSphereRoom == "0"
sphereLow = 2.0 * sphereCut
sphereFaceFriction = 2.0
# Left alone, cloth that has lain still on the ground for a second or more does not rise under a grab. The
# network moves the whole cloth with one step scale per axis, set from its mean over all the vertices. From the
# NeDO release's start of each time step's iterations ("adaptive": the inertial position moved down by what the
# vertex fell in the last step, nothing for cloth that lies still), every step starts at the cloth's own minimum,
# the gradient repeats, and the network takes its vertical scale down to its floor (2.4e-7 m) within 1 to 3 s of
# the landing (at 5 iterations a time step); the pull of a fingertip's patch, some 20 of the 40,401 vertices, does
# not raise it again. Two switches free it (what each costs is in the docstring, under Settings):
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
# Tearing (NEDO_TEAR; on by default with NEDO_SPHERE_ROOM=0): once every nedoSteps time steps, every edge whose
# stretch across it passes tearStretch is cut (nedo_warp/tear.py: the stretch of its two triangles in the direction
# that pulls them apart, the smaller of the two), and the cloth goes on as the mesh that the cuts leave (Cloth._tear).
# tearStretch is a number fitted to runs (NEDO_TEAR_STRETCH sets another), not the strength of a real cloth (this
# membrane carries about mu times its stretch, far past where a fabric fails). Cloth held more than the contact radius
# inside the sphere or the ground, or under the sphere's flat face, is not tested (tear.held_inside). Two fingers
# pulling the sheet apart through their fingertips' patches alone (NEDO_PULL_HELD=1) stop short of it; the cloth wound
# round the sphere in two and a half turns passed it in none of 3 runs as the sphere grew (headless at 200 cells).
nedoTear = os.environ.get("NEDO_TEAR") or ("1" if nedoSphereRoom == "0" else "0")
if nedoTear not in ("0", "1"):
    raise ValueError(f"NEDO_TEAR={nedoTear}: choose 0 or 1")
tearStretch = float(os.environ.get("NEDO_TEAR_STRETCH") or "6.0")
if not 2.0 <= tearStretch <= 12.0:
    raise ValueError(f"NEDO_TEAR_STRETCH={tearStretch}: a number from 2 to 12")
# Room for the cuts (NEDO_TEAR_ROOM): the solver's arrays keep rows for that many more vertices and edges than the
# whole cloth, and a cut is written into them in place (nedo_warp/room.py): the solver, its pair lists and its
# captured graphs go on, and the frame that cuts costs the host's cut and the rows it writes. Past that room the
# solver is made anew from the mesh, with twice the room. The rows are there from the start, so that the first cut costs
# no more than the others; most kernels run over them too: a frame at rest took 8.8 ms with NEDO_TEAR=1 and 8.6
# without (medians of 300 frames, 1 run each, 200 cells).
nedoTearRoom = os.environ.get("NEDO_TEAR_ROOM") or "512"
if not nedoTearRoom.isdigit():
    raise ValueError(f"NEDO_TEAR_ROOM={nedoTearRoom}: give a count of rows (0: none)")
# A pull that the cloth holds the other way (another pointer pulling away from it, or the sphere pressing the cloth
# to the ground, behind it) also pulls the cloth around its patch, out to NEDO_PULL_HELD times
# fingerRadius from the pressed vertex, each vertex the less the farther it is (Cloth._held_pulls). Through a
# fingertip's patch alone the pull's bound (about 250 N, 188 N at a border) stops short of what the cloth needs to
# tear between two fingers, and a patch held harder tears out at its rim first: the rim is where a held patch's
# force enters the cloth. Headless at 200 cells, two fingers pulling apart (3 runs each) tore the sheet between them
# when each pulled with 337 to 349 N at a border and 916 to 918 N in the middle. In the middle, patches that did not
# slip (stiffer, longer or unbounded pulls) cut round their rims at 544 to 552 N (6 runs), and a ring of the patch's
# own stiffness out to 2 x fingerRadius tore out of the sheet when each finger pulled 2.7 m instead of 1.8 (90 frames
# of 3 cm a frame instead of 60; 3 runs of 3); the stiffness falling to the ring's edge kept both patches in on that
# pull in 5 runs of 8. A locked patch holds its vertices still: it is such a rim, and a finger pulled 3 m away from
# one (100 frames of 3 cm) with the ring tore the sheet round the lock's patch in 3 runs of 3, taking it out in 2.
# So a lock does not count as holding a pull (the pull stays its patch's own, as without tearing).
nedoPullHeld = float(os.environ.get("NEDO_PULL_HELD") or ("3" if nedoTear == "1" else "1"))
if not 1.0 <= nedoPullHeld < math.inf:
    raise ValueError(f"NEDO_PULL_HELD={nedoPullHeld}: choose a number of 1 or more")

# Farthest the sphere moves, and most its radius changes, in one frame [m]; the rest of a faster gesture waits for the
# next frames. The cloth sets them when it is attached (Cloth._attach, from prepare, init or init_headless; with
# several cloths, the last one attached) to what its time steps move cloth out of the way. Until then they are 0:
# the sphere turns, but neither moves (but for a lift off the ground) nor grows. The cloth applies them to each
# frame, and holds the sphere back from cloth that did not get away (Cloth.simulate).
sphereMoveLimit = 0.0
sphereGrowLimit = 0.0
sphereLargest = 1.25  # the radius that a pinch can give it [m]

# The sphere's mass (NEDO_SPHERE_MASS) [kg], at its start radius of 0.5 m: it follows the cube of the radius (a solid
# of one density), and its moment of inertia is 2/5 of it times the radius squared. 0, the default: it has none, and
# goes where the hand sends it and stops with it. With a mass, the sphere that no hand holds keeps the motion and the
# spin that its last held frames made (Sphere.post_render), and still has no weight: the cloth slows it by the
# momentum it gives the cloth (Cloth._weigh) and never drives it (slowed). The air slows its move and its spin at
# sphereAir [1/s], the cloth's own air drag at NEDO_DAMPING=low, whatever the mass and the preset: a real ball's drag
# would stop a light sphere in a few metres and a heavy one far outside the scene, this rate stops every throw after
# its speed over the rate (the hand's choice, not the air's). Slower than sphereSleep, the speed under which that
# preset puts the cloth to sleep, it stops (its surface, for the spin).
nedoSphereMass = float(os.environ.get("NEDO_SPHERE_MASS") or "0")
if not nedoSphereMass >= 0.0:
    raise ValueError(f"NEDO_SPHERE_MASS={nedoSphereMass}: a mass [kg], 0 or more")
sphereAir = AIR_DRAG
sphereSleep = nedoDampingPresets["low"][2]
groundFriction = 0.65

wp.init()
wp.set_device("cuda")
# The native kernels of the network need compute capability 8.0 or newer (nedo_warp/native.py): an older GPU runs
# the tile kernels, unless NEDO_NETWORK asks for native.
if not os.environ.get("NEDO_NETWORK") and wp.get_device().arch < 80:
    nedoNetwork = "tiles"


# The cloth


class Stats:
    """NEDO_STATS=1: what the frames took, a line every ``every`` seconds of the clock."""

    def __init__(self, step: float, every: float = 2.0, clock=time.perf_counter):
        self.step, self.every, self.clock = step, every, clock
        self.since = None
        self._clear()

    def _clear(self):
        self.frames = self.steps = 0
        self.stepped = self.moved = self.off = self.waited = 0.0

    def begin(self):
        """A frame starts."""
        now = self.clock()
        if self.since is None:
            self.since = now
        elif now - self.since >= self.every and self.frames:
            seconds, frames, steps = now - self.since, self.frames, max(self.steps, 1)
            print(f"stats: {frames / seconds:.1f} pictures/s, {self.steps / frames:.2f} time steps a frame, "
                  f"{1.0e3 * self.stepped / steps:.2f} ms a time step, "
                  f"{1.0e3 * (seconds - self.stepped) / frames:.1f} ms a frame beside them, "
                  f"pace {self.steps * self.step / seconds:.2f}; sphere moved {self.moved:.2f} m, "
                  f"{self.off:.2f} m taken off, {1.0e3 * self.waited:.0f} mm behind at most", flush=True)
            self.since = now
            self._clear()
        self.frames += 1

    def ran(self, steps: int, moved: float, off: float, waits: float):
        """The frame's time steps: how many, how far the sphere moves in them, what the rules of the cloth in its
        way took off its move, and what of it waits for the next frames."""
        self.steps += steps
        self.moved += moved
        self.off += off
        self.waited = max(self.waited, waits)

    def took(self, seconds: float):
        """What the frame's time steps took, with what the example does around them (Cloth.simulate)."""
        self.stepped += seconds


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
      (`_sphere_room`). Moved sideways, it keeps the cloth that it pushes out of it within a few millimetres
      (5 mm at 200 cells; up to 11 mm at 300 while it grows), a layer pushed into another too: each time step
      starts from the gap that the cloth had from it, and a vertex still inside it gets more hops
      (nedo_warp/solver.py). Cloth folded onto itself in front of it, as when it comes down onto the cloth
      hanging under it, gets away more slowly: the sphere slows down, with cloth in it by up to that frame's
      move (89 mm at 200 cells).
      Cloth that does not get away at all (a heap in front of the sphere, at any height) takes off the
      sphere's move the part that runs at it (`_sphere_slide`): the sphere goes along that cloth or over it,
      turned aside or lifted, and stays where that took it (it has no weight). Cloth caught between the sphere
      and the ground stays in the sphere by what it is thicker than the room left there (up to 9 cm seen). The
      numbers of this item were measured at 5 network iterations a time step.
    """

    def __init__(self, y_offset, num_x, num_y, spacing):
        super().__init__("cloth")

        self.spacing = spacing
        self.anchors: list[Particle] = []
        self.activeGrabs = []  # (pointer, ids, offsets) of each pull of the frame, see update_anchors
        self.heldWeights = {}  # the springs' factors of the pulls held the other way, by ids[0] (_held_pulls)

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

        self.numCols = num_y + 1  # grid stride: vertex i is in row root[i] // numCols, column root[i] % numCols
        self.root = np.arange(self.numParticles)  # the vertex of the whole cloth each vertex is (or is a copy of)
        self.restPos = wp.array(pos, dtype=wp.vec3)
        self.hostInvMass = wp.array(inv_mass, dtype=float, device="cpu", copy=False, pinned=True)
        self.hostPos = wp.array(pos, dtype=wp.vec3, device="cpu", copy=False, pinned=True)

        self.pos = None  # the solver's positions (see _attach)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)  # (numTris, 3)
        self.border = None  # with a band in the border: half the rest sheet's side and the band's width (_hem)
        # Click-time picking scratch (brute-force ray cast).
        self._pickDist = wp.zeros(1, dtype=float)
        self._pickFace = wp.zeros(1, dtype=wp.int32)

        self.driver = None  # the solver, made by prepare(), init() or init_headless() (see _attach)
        self.pace = None  # with NEDO_PACE, the time steps of each frame (see _attach)
        self._ending = None  # with NEDO_PACE, the last picture's end on the device's clock (see post_render)
        self.stats = None  # with NEDO_STATS=1, what the frames took (see _attach)
        self._drawn = False  # whether there is a GL context (init), or none (init_headless)
        self._untested = 0  # the time steps since the last look for edges to cut (_tear_due)
        self.tearing = None  # with NEDO_TEAR=1, the cuts (see _tear)
        self.meshChanges = 0  # how many times the mesh changed (a tear, or a reset of a torn cloth)
        self.lastOrigin = None  # at the last change: the vertex of the mesh before it that each vertex comes from
        self._stalled = False
        self._mesh = None  # the cloth's triangles for the rays of _cloth_under and _face_height, made at first use

        print(f"{self.numParticles} vertices, {self.numTris} triangles")

    def _hem(self):
        """The webbing of `Material` sewn onto the border (NEDO_HEM): the rows of cells within NEDO_HEM_WIDTH of it, one
        at least, each pulling along its side of the sheet.

        Its stiffness is worked out from what it has to hold. Cloth bursts round a sphere of radius r where its tension,
        about mu times its stretch, passes mu tearStretch along the ring in which the cone of cloth leaves the sphere:
        a pull of 2 pi r mu tearStretch at most. The corners share it, unevenly; one of them takes up to half when the
        sphere comes at the sheet toward it. The two webbings that meet there carry it at a stretch halfway from their
        rest length to the one that tears: the cloth sewn to them, which follows their stretch, then holds too."""
        rest = self.restPos.numpy()
        width = max(1, round(nedoHemWidth / self.spacing)) * self.spacing
        middle, half = rest[self.hostTriIds].mean(axis=1), rest.max(axis=0)
        band = np.min(half - np.abs(middle), axis=1, where=[True, False, True], initial=math.inf) < width
        if band.all():
            raise ValueError(f"NEDO_HEM_WIDTH={nedoHemWidth}: the border would be the whole sheet; choose a narrower "
                             "one, or more cells (--resolution)")
        self.border = float(half[0]), width  # for the drawing: the same triangles
        longest = 0.5 * (1.0 + tearStretch)
        load = math.pi * sphereLargest * nedoStretch * tearStretch  # on one corner [N]
        stiffness = load / (2.0 * width * (longest * longest - 1.0) * longest)  # [N/m]
        toward = half - np.abs(middle)
        along = np.where((toward[:, 0] < toward[:, 2])[:, None], [0.0, 0.0, stiffness], [stiffness, 0.0, 0.0])
        return dict(strap=np.where(band[:, None], along, 0.0),
                    weight_factor=np.where(band, 1.0 + hemWebbing / nedoDensity, 1.0))

    def _attach(self):
        """Make the NeDO solver of the cloth; its positions become the cloth's, and the sphere's limits its."""
        # Pairs are searched within the query radius. Below 0.7 spacings a flat sheet lists no pair with
        # itself; the contact radius must stay inside what one truncated step leaves of that radius.
        gamma = 0.85
        query_radius = min(0.02, 0.6 * self.spacing)
        self.contactRadius = min(0.002, (1.0 - gamma) * query_radius)
        self.driver = ClothDriver(
            self.restPos.numpy(), self.hostTriIds, steps=nedoSteps, iterations=nedoIterations, frame_dt=frameTime,
            material=Material(density=nedoDensity, tri_ke=nedoStretch, tri_ka=2.0 * nedoStretch, edge_ke=nedoBend,
                              **(self._hem() if nedoHem == "1" else {})),
            weights=nedoWeights, pull_stiffness=nedoPull, pull_reach=nedoPullReach, max_grabs=maxGrabs,
            max_members=maxGrabMembers, pull_wake=nedoPullWake == "1",
            gravity=gravity, initialization=nedoStart, dat_gamma=gamma,
            query_radius=query_radius, contact_radius=self.contactRadius, cloth_friction=0.4, network=nedoNetwork,
            dat_slide=nedoSlide == "1", face_edges=sphereThick,
            stack=sphereStack, held_out=sphereStack, room=int(nedoTearRoom) if nedoTear == "1" else 0,
            search_again=nedoTear == "1",  # cloth that can tear is not left stretched by vertices that wait
            # The search for the few runs between the iterations of a step: with one iteration it never runs, and
            # its bound of one ball a step would hold the cloth back alone.
            search_few=nedoIterations > 1,
            **dict(zip(("damping_rate", "smoothing_rate", "sleep_speed", "sleep_rate"),
                       nedoDampingPresets[nedoDamping])))
        # How fast the sphere may move and grow. A time step moves cloth out of its way in at most
        # `predictor_passes` hops of one ball radius. One hop goes to the growth;
        # of the others, cloth pushed into other cloth covers about a third without lagging more than a
        # centimetre or two inside the sphere (measured at 200 cells and 5 iterations a time step: with all of them,
        # 8 to 34 cm inside; with a third, 12 to 15 mm). A third it is, 2.7 m/s
        # at 30 frames a second, and never more than 0.5 m a frame (for NEDO_STEPS far above the default); the
        # rest of a faster gesture waits for the next frames. Cloth that gets away more slowly still, in front of
        # a large sphere or in a heap, is handled frame by frame by `_sphere_room` and `_sphere_slide`
        # (NEDO_SPHERE_ROOM).
        global sphereMoveLimit, sphereGrowLimit
        config = self.driver.config
        sphereGrowLimit = nedoSteps * config.ball_radius
        sphereMoveLimit = min(0.5, (config.predictor_passes - 1) * sphereGrowLimit / 3.0)
        if nedoPace > 0.0:
            self.pace = Pace(nedoPace, config.dt, self.driver.steps)
        if nedoStats:
            self.stats = Stats(config.dt)
        # The solver's arrays are the cloth's: picking and drawing read them (the mesh's rows: with room for the cuts,
        # the solver has more).
        self.pos = self.driver.positions[:self.numParticles]
        self._mesh = None
        if nedoTear == "1":
            self.tearing = tear.Tearing(self.restPos.numpy(), self.hostTriIds, tearStretch)

    def init(self, **kwargs):
        self._drawn = True
        if self.driver is None:  # not made by prepare()
            self._attach()

    def prepare(self):
        """Make the solver, compile its kernels and capture the graph of a frame, before run() takes the display. On an
        empty kernel cache the compilation takes seconds with the network's native kernels and minutes with its tile
        kernels (see Settings in the docstring), and inside the first frame it held the screen on a buffer that was
        never drawn; the capture made the first running frame a long one."""
        if self.driver is None:
            self._attach()
        self.driver.load_kernels(Cloth.cast_ray.module,
                                 *([tear.stretch_across.module, pieces.Pieces.module] if self.tearing else []),
                                 *([Cloth.weigh_cloth.module] if nedoSphereMass > 0.0 else []))
        cloth_look.load_kernels()
        self.driver.record(every=self.pace is not None)

    def init_headless(self):
        """The GL-free counterpart of init(), with the same simulation: to test and benchmark it without a
        display."""
        if self.driver is None:  # not made by prepare()
            self._attach()

    def pre_render(self, **kwargs):
        if self.stats is not None:
            self.stats.begin()
        if self.pace is not None:
            if self._ending is not None:
                clock, device, query = self._ending
                glGetQueryObjecti64v(query, GL_QUERY_RESULT, drawn := np.zeros(1, dtype=np.int64))
                self.pace.end(clock + 1.0e-9 * int(drawn[0] - device[0]))
            self.pace.begin()
        self.update_anchors()
        began = self.stats.clock() if self.stats is not None else 0.0
        if self.pace is not None and State.RUN in state and State.TIME_STEP not in state:
            self.simulate(steps=self.pace.steps(), running=True)
        else:
            if self.pace is not None:
                self.pace.skip()
            if state & (State.RUN | State.STEP):
                self.simulate(steps=1 if State.TIME_STEP in state else None)
        if self.stats is not None:
            self.stats.took(self.stats.clock() - began)

    def render(self, **kwargs):
        host_pos = self.hostPos.numpy()
        draw_cloth(self, State.WIREFRAME in state,
                   [(host_pos[anchor.id], AnchorFlag.SELECTED in anchor.flags) for anchor in self.anchors
                    if anchor.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)], State.THROUGH in state)

    def post_render(self, **kwargs):
        if self.pace is None:
            return
        if not self._drawn:
            self.pace.end()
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
            self._remesh(self.tearing.faces, np.arange(len(self.tearing.rest)), self.tearing.rest)
        wp.copy(self.hostPos, self.restPos)
        wp.synchronize_device(self.pos.device)  # hostPos is read on the host by the next frame
        self.driver.reset()
        self.driver.capture = True

    def drag_anchor(self, screen_x, screen_y) -> Optional[Particle]:
        origin, direction = ray_from_screen(screen_x, screen_y)

        # Find the closest locked anchor hit by the ray
        near_anchor: Optional[Particle] = None
        min_anchor_dist = None
        host_pos = self.hostPos.numpy()
        # ... that no pointer is dragging already: two pointers on one anchor would share its one target,
        # and the first to lift would lock it again under the other. ray_to_sphere meets the whole line, also
        # behind the ray's start: an anchor counts only if it is in front of it, where it is drawn (the middle
        # of the two distances is the anchor's own). Cloth before it does not keep the press from it: the key X shows it
        # through what hides it (cloth_look.draw_cloth), and one that a drag left under a heap of cloth, or behind
        # the patch that it holds, crumpled, stays within reach. Nor does the sphere before it.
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
        if particle_id < 0 and near_anchor is None:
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

        # Check if the sphere is hit by the ray before any fabric: by its near side, the one that is drawn, in
        # front of the ray's start. It has no say over a locked anchor near the ray.
        dist = ray_to_sphere(origin, direction, sphere.center, sphere.radius)
        if not near_anchor and dist and dist[0] > 0.0 and (particle_id < 0 or dist[0] < grab_depth):
            return None

        # A locked anchor within a finger's radius of the ray is the one pressed, also where the ray meets cloth
        # or the sphere before its ball: the cloth that lies in front of it seen at a slant, or what hides it.
        if near_anchor:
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
        rows = self.root // self.numCols
        cols = self.root % self.numCols
        pr, pc = rows[particle_id], cols[particle_id]
        near &= (np.abs(rows - pr) <= ring) & (np.abs(cols - pc) <= ring)
        if self.tearing is not None and self.tearing.torn:
            near &= self._joined(particle_id, near)  # the side of a cut that the finger is on
        group = []
        for mid in np.nonzero(near)[0]:
            mid = int(mid)
            if mid == particle_id or mid in claimed:
                continue
            off = host_pos[mid] - center
            group.append((mid, wp.vec3f(off[0], off[1], off[2])))
        return group

    def lock_corners(self):
        """Lock the cloth where it is at its four corners (key N): at each, the vertex one cell inside both borders
        with its fingertip patch, as an anchor that a pointer has grabbed there and locked: it is moved, selected
        and removed as one. A corner whose vertex a pointer or a lock has already is left as it is."""
        host_pos = self.hostPos.numpy()
        # an anchor released in this frame (R, Delete) is dropped by update_anchors, after the keys
        kept = [a for a in self.anchors if a.flags & (AnchorFlag.ACTIVE | AnchorFlag.LOCKED)]
        claimed = {a.id for a in kept}
        for a in kept:
            claimed.update(mid for mid, _ in a.group)
        last = int(self.root.max())  # the whole cloth's last vertex
        for row in (1, last // self.numCols - 1):
            for col in (1, last % self.numCols - 1):
                # of a torn corner's copies of that vertex, the first
                vertex = int(np.argmax(self.root == row * self.numCols + col))
                if vertex in claimed:
                    continue
                anchor = Particle(id=vertex, screen=wp.vec2(0.0, 0.0), depth=0.0)  # a pointer that moves it sets both
                anchor.flags = AnchorFlag.LOCKED
                anchor.group = self._fingertip_patch(vertex, host_pos, claimed)
                claimed.add(vertex)
                claimed.update(mid for mid, _ in anchor.group)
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
        its ball, under its face), on the side the pull leaves. A locked patch's vertices are no ring's, but it
        holds no pull (nedoPullHeld)."""
        x = pos.astype(np.float64)
        heres = [(x[ids] - offsets).mean(axis=0) for _, ids, offsets in self.activeGrabs]
        leads = [np.asarray(goal, dtype=np.float64) - here for (goal, _, _), here in zip(self.activeGrabs, heres)]
        claimed = np.zeros(self.numParticles, dtype=bool)
        for _, ids, _ in self.activeGrabs:
            claimed[ids] = True
        for anchor in self.anchors:
            if anchor.flags & AnchorFlag.LOCKED and not (anchor.flags & AnchorFlag.ACTIVE and anchor.pulling):
                claimed[[anchor.id] + [mid for mid, _ in anchor.group]] = True
        holds = []
        center = np.array([sphere.center[0], sphere.center[1], sphere.center[2]], dtype=np.float64)
        radius = float(sphere.radius)
        if center[1] < radius + self.contactRadius:
            under = x[x[:, 1] < float(sphere.face) + self.contactRadius] - center
            if (np.einsum('ij,ij->i', under, under) < radius * radius).any():
                holds.append(center)
        rows = cols = None
        inner, cells = fingerRadius / self.spacing, nedoPullHeld * fingerRadius / self.spacing
        grabs = []
        for k, (goal, ids, offsets) in enumerate(self.activeGrabs):
            here, lead = heres[k], leads[k]
            held = any(lead @ (here - there) > 0.0 for there in holds) or any(
                j != k and lead @ (here - heres[j]) > 0.0 and leads[j] @ (heres[j] - here) > 0.0
                for j in range(len(heres)))
            if held:
                p = int(ids[0])
                if rows is None:
                    rows, cols = self.root // self.numCols, self.root % self.numCols
                dist = np.hypot(rows - rows[p], cols - cols[p])
                ring = (dist < cells) & ~claimed
                if self.tearing is not None and self.tearing.torn:
                    among = ring.copy()
                    among[ids] = True
                    ring &= self._joined(p, among)
                more = np.nonzero(ring)[0]
                claimed[more] = True
                fall = np.clip((cells - dist[more]) / max(cells - inner, 1.0e-6), 0.0, 1.0)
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

    def simulate(self, steps=None, running=False):
        """One frame, or ``steps`` time steps when fewer than a frame's are asked for: in the time-step mode (S), or,
        with ``running``, in a frame that runs by the clock (NEDO_PACE), where the sphere has the rules of a whole
        frame."""
        driver = self.driver
        count = driver.steps if steps is None else max(min(int(steps), driver.steps), 1)
        by_hand = count < driver.steps and not running  # the time-step mode
        # What the sphere does in this frame is spread over the `count` time steps.
        # Its move and its growth are always cut by one factor: Sphere.translate and Sphere.resize kept
        # the two together clear of the ground, and any common fraction of them stays clear when the
        # sphere is clear before the frame (every pose the app commits is; `_sphere_slide`, which
        # changes the move alone, keeps what it makes of it clear of the ground for this growth).
        # First, no farther than the cloth can follow in these steps (the limits are for a whole frame; the
        # time-step mode and NEDO_PACE run fewer steps). The rest of the move and of the growth waits for the next
        # frames or steps (while paused, the edits of several frames add up): a faster gesture gets where it
        # asked, later. In the time-step mode the turn waits with them; a running frame makes the whole turn.
        share = count / driver.steps
        sphere.coast(share)  # with a mass, a sphere that no hand holds moves on (NEDO_SPHERE_MASS)
        asked = wp.length(sphere.dc)  # for Stats
        keep = 1.0
        moved = wp.length(sphere.dc)
        if moved > sphereMoveLimit * share:
            keep = min(keep, sphereMoveLimit * share / moved)
        if abs(sphere.dr) > sphereGrowLimit * share:
            keep = min(keep, sphereGrowLimit * share / abs(sphere.dr))
        if keep < 1.0:
            sphere.rest_dc = sphere.dc * (1.0 - keep)
            sphere.rest_dr = sphere.dr * (1.0 - keep)
            if by_hand:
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
                if by_hand:
                    sphere.rest_dr = sphere.rest_dr + sphere.dr * (1.0 - within)
                sphere.dr = sphere.dr * within
                sphere.dc = sphere.dc * within
        # What is left is cut as a whole (`_sphere_room`), and in the time-step mode that rest waits as well.
        # The turn is not cut: a turn runs at no cloth.
        keep = self._sphere_room(share, under)
        if keep < 1.0:
            if by_hand:
                sphere.rest_dc = sphere.rest_dc + sphere.dc * (1.0 - keep)
                sphere.rest_dr = sphere.rest_dr + sphere.dr * (1.0 - keep)
            sphere.dc = sphere.dc * keep
            sphere.dr = sphere.dr * keep
        sphere.next_face = self._face_height() if sphereThick else sphereCut
        if self.stats is not None:
            moved, waits = wp.length(sphere.dc), wp.length(sphere.rest_dc)
            self.stats.ran(count, moved, max(asked - moved - waits, 0.0), waits)
        self._write_colliders(count)
        if nedoSphereMass > 0.0 and sphere.flying:  # the cloth's momentum before and after: what the sphere gave it
            self._weigh(0)
        if running:
            began, usual, grown = self.pace.clock(), driver.recorded(count), driver.grown
        driver.frame(self.hostPos, self.hostInvMass, self.activeGrabs, steps=count,
                     weights=self.heldWeights if self.activeGrabs else None)
        if nedoSphereMass > 0.0 and sphere.flying:
            self._weigh(1)
        if driver.stalled and not self._stalled:
            print("cloth: more cloth pairs than the solver can list; the cloth stands still until it is reset")
        self._stalled = driver.stalled
        tear_due = self.tearing is not None and self._tear_due(count)
        if tear_due:
            # where the frame ends: cloth that the sphere or the ground holds inside is not tested
            self.tearing.launch(self.pos, driver.solver.colliders[count - 1])
        # hostPos is pinned: the copy back is asynchronous and host readers do not wait for it.
        wp.synchronize_stream()
        if running:
            self.pace.ran(count, self.pace.clock() - began, usual and driver.grown == grown)
            began = self.pace.clock()
        if tear_due:
            self._tear()
        if running and self.tearing is not None:
            self.pace.look(driver.steps - self._untested, self.pace.clock() - began if tear_due else None)

    def _tear_due(self, count):
        """Whether a frame of ``count`` time steps ends with a look for edges to cut: once every nedoSteps time
        steps, so that how fast the cloth tears, and what the cuts cost, do not depend on how many time steps a frame
        has."""
        self._untested += count
        if self._untested < self.driver.steps:
            return False
        self._untested -= self.driver.steps
        return True

    def _tear(self):
        """Cut the edges that the frame stretched past tearStretch across them (nedo_warp/tear.py), and go on with
        the mesh that this leaves when a vertex was doubled. A cut written in place keeps the captured graph, and a
        solver made anew with room keeps the next one. Without room (NEDO_TEAR_ROOM=0) every cut makes the solver
        anew, and the frames after it run without a graph until one passes without another cut (a graph captured in
        a frame that cuts would serve that frame alone)."""
        edges, _ = self.tearing.found()
        torn = self.tearing.cut(edges, self.hostPos.numpy()) if len(edges) or self.tearing.held else None
        if torn is None:
            # the cuts wait for others to meet them, or for their lips to start apart
            self.driver.capture = True
            return
        origin, positions = torn
        self.driver.capture = self._remesh(self.tearing.faces, origin, positions) or self.driver.room > 0

    def _remesh(self, faces, origin, positions):
        """Go on with another mesh: vertex i of the new one is vertex origin[i] of the old one or a copy of it, at
        ``positions``. A copy is free (a locked anchor holds the vertex it is a copy of); each pointer keeps the
        part of its patch that is still joined to the vertex it pressed, and the rest of the patch is free. An
        anchor on a copy that a reset takes away is dropped, and its patch is free. Returns True when the solver
        took the new mesh in place (ClothDriver.remesh), False when it was made anew."""
        count = len(origin)
        inverse_mass = self.hostInvMass.numpy()[origin]
        inverse_mass[self.numParticles:] = 1.0
        self.hostPos = wp.array(positions, dtype=wp.vec3, device="cpu", pinned=True)
        self.hostInvMass = wp.array(inverse_mass, dtype=float, device="cpu", pinned=True)
        self.hostTriIds = np.ascontiguousarray(faces, dtype=np.int32)
        self.numParticles, self.numTris = count, len(faces)
        self.root = self.tearing.root.copy() if self.tearing is not None else np.arange(count)
        self.restPos = wp.array(self.tearing.rest, dtype=wp.vec3)
        self.triIds = wp.array(self.hostTriIds, dtype=wp.int32)
        self._mesh = None
        in_place = self.driver.remesh(self.hostTriIds, origin, positions=positions)
        self.pos = self.driver.positions[:count]
        self.meshChanges += 1
        self.lastOrigin = origin
        free = self.hostInvMass.numpy()  # a vertex that leaves a locked patch is free, as a copy is
        for anchor in self.anchors:
            if anchor.id >= count:  # a copy that a reset took away
                free[[mid for mid, _ in anchor.group if mid < count]] = 1.0
                anchor.drop()
                anchor.group = []
                continue
            members = [anchor.id] + [mid for mid, _ in anchor.group if mid < count]
            joined = self._joined(anchor.id, np.isin(np.arange(count), members))
            free[[mid for mid in members if not joined[mid]]] = 1.0
            anchor.group = [(mid, off) for mid, off in anchor.group if mid < count and joined[mid]]
        # Only vertices of this mesh: update_anchors indexes the host arrays with the anchors' vertices.
        self.anchors[:] = [anchor for anchor in self.anchors if anchor.id < count]
        return in_place

    def _joined(self, vertex, among):
        """The vertices of the mask ``among`` that edges of the mesh between vertices of ``among`` join to
        ``vertex``."""
        model = self.driver.model
        offsets, adjacency = model.adjacency_offsets, model.adjacency
        joined = np.zeros(self.numParticles, dtype=bool)
        joined[vertex] = True
        front = [vertex]
        while front:
            nxt = []
            for v in front:
                for w in adjacency[offsets[v]:offsets[v + 1]]:
                    if among[w] and not joined[w]:
                        joined[w] = True
                        nxt.append(w)
            front = nxt
        return joined

    def _face_height(self):
        """Height of the flat face at the end of this frame: the thickness of the cloth it presses, one contact
        radius (sphereCut) for each layer of the thickest pile of layers under it (rays straight down from the
        vertices over its disc, lower than its contact reaches, through the cloth's triangles but their own,
        from the positions of the last frame), one at least. It waits for the device."""
        center = sphere.center + sphere.dc
        radius = float(sphere.radius) + float(sphere.dr)
        reach = float(sphere.face) + self.contactRadius
        if float(center[1]) - radius >= reach:
            return sphereCut
        if self._mesh is None:
            self._meshIndices = wp.array(self.hostTriIds.ravel(), dtype=wp.int32)
            self._mesh = wp.Mesh(points=self.pos, indices=self._meshIndices)
        if getattr(self, "_padDevice", None) is None:
            self._padDevice = wp.zeros(1, dtype=wp.int32)
            self._pad = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self._mesh.refit()
        self._padDevice.zero_()
        wp.launch(kernel=Cloth.face_layers, dim=self.numParticles,
                  inputs=[self._mesh.id, self.pos, self.triIds, center, radius, float(sphere.face), reach],
                  outputs=[self._padDevice])
        wp.copy(self._pad, self._padDevice)
        wp.synchronize_stream()
        return sphereCut * max(1, int(self._pad.numpy()[0]))

    def _cloth_under(self):
        """Height of the highest cloth straight under each vertex [m], 0 where there is only the ground: a ray
        cast down from each vertex near the ground (lower than a frame's move above sphereLow) against the
        cloth's triangles but its own, from the positions of the last frame (sphere_lead). It waits for the
        device."""
        if self._mesh is None:
            self._meshIndices = wp.array(self.hostTriIds.ravel(), dtype=wp.int32)
            self._mesh = wp.Mesh(points=self.pos, indices=self._meshIndices)
        # Made apart from the ray mesh, which _face_height can make first (NEDO_SPHERE_THICK), also once a tear or a
        # reset has changed the number of vertices (_remesh).
        if getattr(self, "_under", None) is None or self._under.shape[0] != self.numParticles:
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
                face = float(sphere.face) + a * (float(sphere.next_face) - float(sphere.face))
                key = key + (face,)
                body = colliders.cut_sphere(end, radius, (0.0, -1.0, 0.0), end[1] - face,
                                            face_friction=sphereFaceFriction, **motion)
            else:
                body = colliders.sphere(end, radius, **motion)
            self.driver.set_colliders(k, [
                colliders.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=self.contactRadius,
                                     friction=groundFriction),
                body,
            ], key=(count, sphereFlat, sphereCut, sphereFaceFriction) + key)

    def _weigh(self, row):
        """With a mass of the sphere (NEDO_SPHERE_MASS), while it flies free (Sphere.coast: no hand on it, and moving
        or turning): the cloth's momentum budget (`weigh_cloth`) at the start (``row`` 0) or at the end (1) of the
        frame, both about the sphere's centre at the end of the frame, and from the solver's arrays as they are then (a
        tear between frames makes new ones). At the end, the sphere is told where to read what it gave the cloth
        (`_given`), once the frame's work on the device is done."""
        driver = self.driver
        solver = driver.solver
        config = driver.config
        if getattr(self, "_sums", None) is None:
            self._sums = wp.zeros(20, dtype=wp.vec3)
            self._hostSums = wp.zeros(20, dtype=wp.vec3, device="cpu", pinned=True)
            ground = colliders.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=self.contactRadius,
                                          friction=groundFriction)
            self._ground = colliders.collider_array([ground])
        if row == 0:
            self._sums.zero_()
        center = sphere.center + sphere.dc
        reach = float(sphere.radius) + float(sphere.dr) + self.contactRadius
        face = float(sphere.next_face) - self.contactRadius if sphereFlat else -math.inf
        count = solver.vertex_count
        wp.launch(kernel=Cloth.weigh_cloth, dim=-(-count // 256) * 256, block_dim=256,
                  inputs=[driver.positions, driver.velocity, driver.model.mass_wp, solver.free,
                          solver.attach_stiffness, solver.target_end, self._ground,
                          driver.model.adjacency_offsets_wp, driver.model.adjacency_wp,
                          1.0 - math.exp(-config.smoothing_rate * config.dt), config.sleep_speed,
                          math.exp(-config.sleep_rate * config.dt),
                          config.friction_epsilon * config.dt, config.dt, center, reach, face, count, row],
                  outputs=[self._sums])
        if row == 1:
            wp.copy(self._hostSums, self._sums)  # pinned: read once the frame's work is done (`_given`)
            sphere.felt = self._given

    def _given(self):
        """The impulse [N s] and the angular impulse about its centre [N m s] that the sphere gave the cloth over the
        frame that ran (`_weigh`): the change of the cloth's momentum less what gravity, the solver's air drag
        (damping_rate) and velocity filters, the ground (by the energy's own law) and the pointers' springs gave it,
        each taken as the mean of its values at the start and the end of the frame. None when no vertex touches the
        sphere at the end of the frame: the budget of cloth that the sphere does not touch is not the sphere's."""
        wp.synchronize_stream()  # the copy of the sums (done already where the frame's end waits for the device)
        start, end = self._hostSums.numpy().astype(np.float64).reshape(2, 10, 3)
        if end[7][1] == 0.0:
            return None
        config = self.driver.config
        dt = sphere.dt
        mean = 0.5 * (start + end)
        weight = np.array([0.0, -gravity, 0.0])
        air = 1.0 - math.exp(-config.damping_rate * dt)
        steps = dt / config.dt
        given = end[0] - start[0] - (weight * mean[7][0] + mean[3] + mean[5]) * dt + air * mean[0] - steps * mean[8]
        turned = (end[1] - start[1] - (np.cross(mean[2], weight) + mean[4] + mean[6]) * dt + air * mean[1]
                  - steps * mean[9])
        return wp.vec3(*given), wp.vec3(*turned)

    # Kernels

    @staticmethod
    @wp.kernel(module="unique")  # its own module: compiled only with a mass
    def weigh_cloth(x: wp.array(dtype=wp.vec3),
                    v: wp.array(dtype=wp.vec3),
                    mass: wp.array(dtype=float),
                    free: wp.array(dtype=wp.int32),
                    stiffness: wp.array(dtype=float),
                    target: wp.array(dtype=wp.vec3),
                    ground: wp.array(dtype=colliders.Collider),
                    offsets: wp.array(dtype=wp.int32),
                    adjacency: wp.array(dtype=wp.int32),
                    blend: float,
                    sleep_speed: float,
                    sleep_factor: float,
                    slip: float,
                    step: float,
                    center: wp.vec3,
                    reach: float,
                    face: float,
                    count: int,
                    row: int,
                    sums: wp.array(dtype=wp.vec3)):
        # Over the free vertices, into the row `row` of ten sums: the momentum (0), the angular momentum about `center`
        # (1), the first moment of the mass about it (2), the force (3) and the torque about it (4) of the ground by the
        # energy's own law (the vertex's slip over a step taken at its velocity), the same of the pointers' springs
        # (5, 6), the mass and the vertices that touch the sphere (7: within `reach` of its centre and over its flat
        # face), and the change of the momentum (8) and of the angular momentum (9) that the solver's velocity filters
        # make in a step (nedo_warp/solver.py, _calm) at these velocities. Summed in each block first (`_weigh`
        # launches whole blocks: every thread takes part, those past `count` with nothing).
        i = wp.tid()
        momentum = wp.vec3()
        turning = wp.vec3()
        moment = wp.vec3()
        ground_force = wp.vec3()
        ground_torque = wp.vec3()
        spring_force = wp.vec3()
        spring_torque = wp.vec3()
        weighed = wp.vec3()
        filtered = wp.vec3()
        filtered_turning = wp.vec3()
        if i < count:
            if free[i] != 0:
                m = mass[i]
                p = x[i]
                r = p - center
                u = v[i]
                momentum = m * u
                turning = wp.cross(r, momentum)
                moment = m * r
                _energy, _work, load, rub = colliders.body_contact_terms(p, p - step * u, ground, 1, slip)
                ground_force = -(load + rub)
                ground_torque = wp.cross(r, ground_force)
                spring_force = stiffness[i] * (target[i] - p)
                spring_torque = wp.cross(r, spring_force)
                touch = float(0.0)
                if wp.length(r) < reach and p[1] > face:
                    touch = 1.0
                weighed = wp.vec3(m, touch, 0.0)
                w = u
                if blend > 0.0:
                    total = u
                    for j in range(offsets[i], offsets[i + 1]):
                        total += v[adjacency[j]]
                    w += blend * (total / float(offsets[i + 1] - offsets[i] + 1) - u)
                if sleep_speed > 0.0:
                    still = 1.0 - wp.smoothstep(0.0, sleep_speed, wp.length(w))
                    w *= 1.0 + (sleep_factor - 1.0) * still * still
                filtered = m * (w - u)
                filtered_turning = wp.cross(r, filtered)
        base = row * 10
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(momentum, preserve_type=True)), offset=base)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(turning, preserve_type=True)), offset=base + 1)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(moment, preserve_type=True)), offset=base + 2)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(ground_force, preserve_type=True)), offset=base + 3)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(ground_torque, preserve_type=True)), offset=base + 4)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(spring_force, preserve_type=True)), offset=base + 5)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(spring_torque, preserve_type=True)), offset=base + 6)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(weighed, preserve_type=True)), offset=base + 7)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(filtered, preserve_type=True)), offset=base + 8)
        wp.tile_atomic_add(sums, wp.tile_sum(wp.tile(filtered_turning, preserve_type=True)), offset=base + 9)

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
    def face_layers(mesh: wp.uint64,
                    pos: wp.array(dtype=wp.vec3),
                    tri_ids: wp.array2d(dtype=wp.int32),
                    center: wp.vec3,
                    radius: float,
                    face: float,
                    reach: float,
                    layers: wp.array(dtype=wp.int32)):
        # The most layers of cloth, counted from the ground, at a vertex over the disc of the flat face (at the
        # height `face` of the sphere at `center`) and lower than `reach`: 1 for the vertex itself, and one for
        # each triangle but its own that a ray straight down from it meets before the ground.
        i = wp.tid()
        p = pos[i]
        if p[1] >= reach:
            return
        rim2 = radius * radius - (center[1] - face) * (center[1] - face)
        dx = p[0] - center[0]
        dz = p[2] - center[2]
        if dx * dx + dz * dz >= rim2:
            return
        down = wp.vec3(0.0, -1.0, 0.0)
        gone = float(0.0)
        count = int(1)
        for k in range(64):
            if gone >= p[1]:
                break
            query = wp.mesh_query_ray(mesh, p + gone * down, down, p[1] - gone)
            if not query.result:
                break
            hit = query.face
            if tri_ids[hit, 0] != i and tri_ids[hit, 1] != i and tri_ids[hit, 2] != i:
                count += 1
            gone = gone + query.t + 1.0e-6
        wp.atomic_max(layers, 0, count)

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


# The scene


class Scene(Input):

    def __init__(self):
        super().__init__("scene")

    def init(self, width, height):
        init_gl(width, height)

    def render(self, frame, time):
        settle_collector(frame)
        draw_background(float(wp.length(camera.target - camera.pos)))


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
        draw_ground(cloth, sphere, State.WIREFRAME in state)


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
        # Height of the flat face (sphereFlat) at the end of the last frame, and at the end of the next one.
        self.face = sphereCut
        self.next_face = sphereCut
        # What a step of the simulation left of an edit, to be taken by the next ones (Cloth.simulate).
        self.rest_dc = wp.vec3()
        self.rest_dq = wp.quat_identity()
        self.rest_dr = 0.0
        # With a mass (NEDO_SPHERE_MASS): its velocity [m/s] and its spin [rad/s, the rotation vector's rate], the
        # fingers that hold it since the last step, at the step before and at the one before that (hold), the motion
        # of the last steps that they held it with as many fingers, whether the hand moved it while paused (placed),
        # the simulated time of the last step, the move it was sent since (translate, before the floor: the hand's
        # moves or its flight, not what waited from earlier steps), whether it flies free in this step (coast), and
        # the cloth's push on it over that step (Cloth._weigh: None when there is none to feel).
        self.velocity = wp.vec3()
        self.spin = wp.vec3()
        self.held = 0
        self.fingers = 0
        self.earlier = 0
        self.made = []
        self.placed = False
        self.dt = frameTime
        self.sent = wp.vec3()
        self.flying = False
        self.felt = None

    @staticmethod
    def mass(radius: float):
        """The mass [kg] and the moment of inertia [kg m^2] of the sphere at this radius (NEDO_SPHERE_MASS)."""
        mass = nedoSphereMass * (radius / 0.5) ** 3
        return mass, 0.4 * mass * radius * radius

    def hold(self, fingers: int):
        """The hand holds the sphere with this many fingers in this frame (4 move it, 5 or more turn and resize it):
        it goes where they send it, and a sphere with a mass takes the motion they give it (post_render)."""
        self.held = fingers

    def coast(self, share: float):
        """The motion of a step of ``share`` of a frame, before the cloth's limits and rules cut it (NEDO_SPHERE_MASS):
        with no hand on it since the last step, its velocity and its spin carry it, and what was left of a gesture's
        turn is dropped (its growth goes on: the radius has no inertia), and of its move too if it flies: a hand that
        stood still gave it no motion, and what waited of its move gets it where the hand sent it, as without a mass.
        Moves and turns that the hand made while paused are kept (`_move_on`)."""
        if nedoSphereMass == 0.0:
            return
        self.dt = share * frameTime
        self.flying = not self.held and not self.placed and (wp.length(self.velocity) > 0.0 or
                                                             wp.length(self.spin) > 0.0)
        if not self.held and not self.placed:
            self.sent = wp.vec3()
            if self.flying:
                self.dc = wp.vec3()
            if self.flying or self.dr != 0.0:  # a still sphere is not moved (a growth that goes on, by the floor)
                self.translate(self.velocity * self.dt)  # never into the floor (sphere_floor): it glides along it
            self.dq = quat_from_rotation(self.spin * self.dt)

    def translate(self, dc: wp.vec3):
        # Added to what the frames before left of the moves asked for (Cloth.simulate takes at most
        # sphereMoveLimit a frame), never lower than sphere_floor (sphereFloorGap above the ground, or the flat
        # sphere's floor). Before a cloth is attached (a limit of 0), nothing but the lift off the ground.
        if nedoSphereMass > 0.0:
            self.sent += dc
        self.dc += dc
        floor_y = sphere_floor(self.radius + self.dr)
        if self.center[1] + self.dc[1] < floor_y:
            self.dc = wp.vec3(self.dc[0], floor_y - self.center[1], self.dc[2])
        if sphereMoveLimit == 0.0:
            self.dc = wp.vec3(0.0, max(floor_y - self.center[1], 0.0), 0.0)

    def rotate(self, dq: wp.quat):
        self.dq = dq * self.dq

    def resize(self, dr: float):
        # Added to what the frames before left of the growth asked for (Cloth.simulate takes at most
        # sphereGrowLimit a frame); none before a cloth is attached.
        self.dr = self.dr + dr if sphereGrowLimit > 0.0 else 0.0
        # A sphere that grows near the ground is lifted with it (the gap of translate); a flat one widens its face.
        floor_y = sphere_floor(self.radius + self.dr)
        if self.center[1] + self.dc[1] < floor_y:
            lift = wp.vec3(0.0, floor_y - self.center[1] - self.dc[1], 0.0)
            self.dc += lift

    def render(self, **kwargs):
        # The flat sphere (sphereFlat) is cut at its face, as its collider is (sphereCut, or the cloth under it with
        # NEDO_SPHERE_THICK).
        draw_sphere(self, not state & (State.RUN | State.STEP), self.next_face if sphereFlat else None)

    def post_render(self, **kwargs):
        if state & (State.RUN | State.STEP):
            if nedoSphereMass > 0.0:
                self._move_on(self.dc, self.dq, float(self.radius + self.dr))
            # One simulation step has run,
            # so changes have been integrated and can be reset
            self.center += self.dc
            self.quat = self.dq * self.quat
            self.radius += self.dr
            self.face = self.next_face
            self.dc = self.rest_dc
            self.dq = self.rest_dq
            self.dr = self.rest_dr
            self.rest_dc = wp.vec3()
            self.rest_dq = wp.quat_identity()
            self.rest_dr = 0.0
        elif nedoSphereMass > 0.0 and self.held:  # paused: a hand that moves the sphere places it (_move_on)
            self.placed = True

    def _move_on(self, made: wp.vec3, turned: wp.quat, radius: float):
        """The velocity and the spin for the next step, from the motion ``made`` and ``turned`` of the step that ran
        (``radius``: the radius it ends with).

        Its velocity is the move made, of the move it was sent in this step (`translate`, before the floor: the hand's,
        not what waited from earlier steps, so that a hand that stops while the sphere still catches up gives it no
        motion): the limits, the room rules and the floor take off their part against it, and what they add, aside or up
        (the floor's lift of a sphere that grows at the ground too), is not kept (`slowed`). Held, the sphere has the
        mean motion of its last three steps held with as many fingers (touch events come in bursts; a finger that lands
        or lifts gives the sphere the move of the others, which is not kept, nor the next step's after a lift: a hand
        lets go over 1 to 3 frames), and none when the hand has just landed on it. Free, it has what the step made of
        its motion, less what the cloth took (Cloth._weigh) and the air. Moves and turns that the hand made while paused
        gather into one step, and are a placement: the sphere goes there, as without a mass, and has no motion until
        what the limits left of them has run."""
        velocity = slowed(self.sent, made - self.sent) / self.dt
        spin = rotation_vector(turned) / self.dt
        if self.placed:
            self.made = []
            self.velocity = self.spin = wp.vec3()
            self.placed = wp.length(self.rest_dc) > 0.0 or wp.length(rotation_vector(self.rest_dq)) > 0.0
        elif self.held:
            if self.held == self.fingers and self.earlier <= self.held:
                self.made = self.made[-2:] + [(velocity, spin, self.dt)]
            elif self.held > self.fingers:  # a finger landed: the hand's motion starts again
                self.made = []
            # each by its share of their time (1 each, but for frames of other numbers of time steps: NEDO_PACE)
            count = sum(dt / self.dt for _, _, dt in self.made) or 1.0
            self.velocity = sum((v * (dt / self.dt) for v, _, dt in self.made), wp.vec3()) / count
            self.spin = sum((w * (dt / self.dt) for _, w, dt in self.made), wp.vec3()) / count
        else:
            self.made = []
            mass, inertia = self.mass(radius)
            given = self.felt() if self.felt is not None else None
            if given is not None:  # the cloth's push on it is the other way
                push, twist = given
                velocity = slowed(velocity, -push / mass)
                spin = slowed(spin, -twist / inertia)
            air = math.exp(-sphereAir * self.dt)
            velocity, spin = velocity * air, spin * air
            # Slower than the cloth's sleep speed, its centre or its surface stops, as the cloth falls asleep.
            self.velocity = velocity if wp.length(velocity) >= sphereSleep else wp.vec3()
            self.spin = spin if wp.length(spin) * radius >= sphereSleep else wp.vec3()
        self.earlier = self.fingers
        self.fingers = self.held
        self.held = 0
        self.sent = wp.vec3()
        self.felt = None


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
                sphere.hold(n)
                dcx = 0.002 * dx * camera.right
                dcy = -0.002 * dy * camera.up
                dcz = 1.5 * (1.0 - scale) * camera.forward
                sphere.translate(dcx + dcy + dcz)
            else:
                sphere.hold(n)
                qr = wp.quat_from_axis_angle(camera.forward, wp.PI * theta)
                qx = wp.quat_from_axis_angle(camera.up, wp.TAU * dx / self.resolution[1])
                qy = wp.quat_from_axis_angle(camera.right, wp.TAU * dy / self.resolution[1])
                sphere.rotate(qx * qy * qr)
                # Of the radius the sphere is asked to have: while paused, the pinches of several frames add up.
                asked = sphere.radius + sphere.dr
                sphere.resize(wp.clamp(asked * scale, 0.25, sphereLargest) - asked)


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
                sphere.hold(n)
                dcx = 0.002 * dx * camera.right
                dcy = -0.002 * dy * camera.up
                dcz = 1.5 * (1.0 - scale) * camera.forward
                sphere.translate(dcx + dcy + dcz)
            else:
                sphere.hold(n)
                qr = wp.quat_from_axis_angle(camera.forward, wp.PI * theta)
                qx = wp.quat_from_axis_angle(camera.up, wp.TAU * dx / self.resolution[1])
                qy = wp.quat_from_axis_angle(camera.right, wp.TAU * dy / self.resolution[1])
                sphere.rotate(qx * qy * qr)
                # Of the radius the sphere is asked to have: while paused, the pinches of several frames add up.
                asked = sphere.radius + sphere.dr
                sphere.resize(wp.clamp(asked * scale, 0.25, sphereLargest) - asked)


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
        if self.pressed(EV_KEY.KEY_L):
            next_light()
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


def rotation_vector(q: wp.quat) -> wp.vec3:
    """The rotation of the (normalized) ``q`` as its axis times its angle, the shorter way round [rad]."""
    sign = 1.0 if q[3] >= 0.0 else -1.0
    w = min(1.0, sign * float(q[3]))
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1.0e-9:
        return wp.vec3()
    return wp.vec3(float(q[0]), float(q[1]), float(q[2])) * (sign * 2.0 * math.acos(w) / s)


def quat_from_rotation(r: wp.vec3) -> wp.quat:
    """The rotation of the rotation vector ``r`` (its axis times its angle) [rad]."""
    angle = float(wp.length(r))
    if angle < 1.0e-12:
        return wp.quat_identity()
    return wp.quat_from_axis_angle(r / angle, angle)


def slowed(motion: wp.vec3, change: wp.vec3) -> wp.vec3:
    """A velocity or a spin ``motion`` after a ``change`` that the cloth gives it, of which each part along the axes of
    the scene is only taken toward zero, and never past it: the cloth and its rules slow the sphere and turn it aside
    from what holds it (cloth pressed on the ground stops its fall into it, not its slide along it), but never drive
    it (the cloth's weight on it would otherwise carry a sphere that has none down to the ground, and the lift of
    `_sphere_slide` up)."""
    out = []
    for k in range(3):
        m, c = float(motion[k]), float(change[k])
        out.append(max(m + min(c, 0.0), 0.0) if m > 0.0 else (min(m + max(c, 0.0), 0.0) if m < 0.0 else 0.0))
    return wp.vec3(*out)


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
    if cloth.pace is not None:
        cloth.pace.loop = "free" if args.async_page_flip else ("ahead" if args.triple_buffer else "wait")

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
    forget_views()  # the render loop has ended, and its thread had the GL context
    if ret != 0:
        devices.close()
        exit(ret)

    # The inotify stays open: the hot-plug thread reads it until the process exits
    devices.close()
