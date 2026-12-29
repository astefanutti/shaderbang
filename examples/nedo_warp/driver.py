# SPDX-License-Identifier: Apache-2.0
"""Frame-level driving of the NeDO solver for an interactive application.

The application keeps positions and inverse masses in host arrays that it may edit between frames (a
vertex with inverse mass 0 is held), names the patches of cloth its pointers pull, with where each pointer
is, and moves the colliders. :class:`ClothDriver` turns that into the device state the solver reads, runs the
frame from one CUDA graph and hands the positions back.

A new position written for a held vertex is where the frame takes it, through the same truncation as any
other motion: it stops short of cloth in its way, and the application then writes the position again. A new
position written for a free vertex is taken as it is: it must leave the cloth clear of itself and of the
colliders. A position that is not finite is ignored. To place the whole cloth anew, held vertices included,
call :meth:`ClothDriver.reset` with the positions.
"""

import os
import sys
from typing import Any

import numpy as np
import warp as wp

from . import broadphase, clumps, dat, energy, nearby, network, solver
from .model import ClothModel, Material
from .room import ClothModelWithRoom, Topology
from .solver import NedoSolver, SolverConfig
from .weights import load_nedw

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "nedo_2026-12-05.nedw")


@wp.kernel(enable_backward=False)
def _adopt(host: wp.array[wp.vec3], inverse_mass: wp.array[float], last: wp.array[wp.vec3],
           positions: wp.array[wp.vec3], free: wp.array[wp.int32], target_start: wp.array[wp.vec3],
           target_end: wp.array[wp.vec3], refresh: wp.array[wp.int32]):
    """Take the host's positions and pins.

    A free vertex is where the host has it; a position that is not the one the last frame ended on asks for a
    new detection: the pairs and the balls of the last detection say nothing about a vertex moved from
    outside. A held vertex that the host moved stays where the last frame left it, and the host's position is
    where the frame takes it. A position that is not finite is not taken.
    """
    i = wp.tid()
    p = host[i]
    q = last[i]
    if not wp.isfinite(p):
        p = q
    held = inverse_mass[i] == 0.0
    free[i] = wp.where(held, 0, 1)
    target_end[i] = p  # a held vertex that nobody moves stays where it is
    if held and wp.isfinite(q):
        p = q
    elif p[0] != q[0] or p[1] != q[1] or p[2] != q[2]:
        wp.atomic_max(refresh, 0, 2)
    positions[i] = p
    target_start[i] = p


@wp.kernel(enable_backward=False)
def _pull(count: wp.array[wp.int32], ids: wp.array[wp.int32], owner: wp.array[wp.int32],
          offset: wp.array[wp.vec3], stiffness: wp.array[float], start: wp.array[wp.vec3],
          end: wp.array[wp.vec3], free: wp.array[wp.int32], target_start: wp.array[wp.vec3],
          target_end: wp.array[wp.vec3], attach_stiffness: wp.array[float]):
    """Springs of the pulled vertices: each one toward its place around the pointer, over the frame. A held
    vertex is not pulled: it keeps the target the host gave it."""
    k = wp.tid()
    if k < count[0]:
        i = ids[k]
        if free[i] == 0:
            return
        g = owner[k]
        target_start[i] = start[g] + offset[k]
        target_end[i] = end[g] + offset[k]
        attach_stiffness[i] = stiffness[k]


@wp.kernel(enable_backward=False)
def _gather(origin: wp.array[wp.int32], source: wp.array(dtype=Any), target: wp.array(dtype=Any)):
    """Row ``i`` of ``target`` takes row ``origin[i]`` of ``source``."""
    i = wp.tid()
    target[i] = source[origin[i]]


for _type in (wp.vec3, float, wp.int32):  # made with the module, not at the first cut
    wp.overload(_gather, {"source": wp.array(dtype=_type), "target": wp.array(dtype=_type)})


@wp.kernel(enable_backward=False)
def _raise_scales(log_scale: wp.array[float], least: float):
    """The logarithms of the step scales that are below ``least`` up to it."""
    k = wp.tid()
    log_scale[k] = wp.max(log_scale[k], least)


class ClothDriver:
    """A cloth, its NeDO solver and the per-frame exchange with the application.

    Args:
        rest: rest positions, float [N, 3].
        triangles: int [T, 3].
        steps: time steps per frame; the time step is ``frame_dt / steps``.
        iterations: network iterations per time step.
        frame_dt: duration of a frame [s].
        material: a :class:`~nedo_warp.model.Material`.
        weights: path of a NEDW weight file (default: the converted release checkpoint).
        pull_stiffness: stiffness per area of the springs between a pointer and the cloth it pulls [N/m^3].
            A vertex of the patch gets this times its area.
        pull_reach: farthest a pointer leads the patch it pulls [m]. With the stiffness, this bounds the force
            of a pull: ``pull_stiffness * patch area * pull_reach``. Keep that force within a few times
            ``material.tri_ke`` times the length of the patch's rim: beyond, the cloth around the patch is
            stretched tens of times its length and takes seconds to recover.
        max_grabs, max_members: largest number of pointers, and of patch vertices over all of them.
        pull_wake: lift the step scales that are below the solver's initial one up to it when a pull's pointer
            first goes farther than an edge of the cloth from where it pressed, and when its patch is farther
            from the pointer than ``pull_reach`` (see ``_pull_patches``). Off by default: the driver then does
            nothing to the scales.
        room: with more than 0, the model keeps rows for that many more vertices and edges than the mesh
            (`room.ClothModelWithRoom`), so that `remesh` writes a cut into the running solver; when a cut needs
            more, the solver is made anew with twice the room (``room`` is then that). The device arrays
            then have more rows than the mesh has vertices: the mesh's come first. Ignored (no room) with
            ``filter_rings`` above 2: its table is made from the mesh's own rows.
        config: other fields of :class:`~nedo_warp.solver.SolverConfig`.

    ``positions`` and ``velocity`` are the solver's device arrays.
    """

    def __init__(self, rest, triangles, *, steps: int = 5, iterations: int = 5, frame_dt: float = 1.0 / 30.0,
                 material: Material | None = None, weights: str | None = None, pull_stiffness: float = 6.0e4,
                 pull_reach: float = 0.22, max_grabs: int = 16, max_members: int = 4096, pull_wake: bool = False,
                 room: int = 0, device=None, **config):
        self.steps = int(steps)
        self.config = SolverConfig(dt=frame_dt / self.steps, iterations=int(iterations), **config)
        # rings past 2 make a table of the mesh's rows (`NedoSolver.can_recut`)
        self.room = 0 if self.config.filter_rings > 2 else int(room)
        self.model = self._model(np.asarray(rest, dtype=np.float32), np.asarray(triangles, dtype=np.int32),
                                 material, device)
        self._tensors, _ = load_nedw(weights or DEFAULT_WEIGHTS)
        self.solver = s = NedoSolver(self.model, self._tensors, self.config, max_steps=self.steps)
        d, n = s.device, s.vertex_count
        self.positions, self.velocity = s.positions, s.velocity
        self.inverse_mass = wp.ones(n, dtype=float, device=d)
        if n > len(self.model.rest):
            self.inverse_mass[len(self.model.rest):].zero_()  # spare rows (room) are pinned
        self.pull_stiffness, self.pull_reach = float(pull_stiffness), float(pull_reach)
        self._host = wp.clone(s.positions)
        self._last = wp.clone(s.positions)
        self.max_grabs, self.max_members = int(max_grabs), int(max_members)
        self._start = wp.zeros(self.max_grabs, dtype=wp.vec3, device=d)
        self._end = wp.zeros(self.max_grabs, dtype=wp.vec3, device=d)
        self._member_count = wp.zeros(1, dtype=wp.int32, device=d)
        self._member_ids = wp.zeros(self.max_members, dtype=wp.int32, device=d)
        self._member_owner = wp.zeros(self.max_members, dtype=wp.int32, device=d)
        self._member_offset = wp.zeros(self.max_members, dtype=wp.vec3, device=d)
        self._member_stiffness = wp.zeros(self.max_members, dtype=float, device=d)
        self._pulling = False
        self._led = {}
        self.pull_wake = bool(pull_wake)
        self._still = {}  # with pull_wake: where each pointer pressed, until it first goes farther than an edge
        self._edge = float(np.median(self.model.rest_edge_length))
        self._collider_keys = [None] * self.steps
        self.dropped_members = 0
        self.grown = 0
        """Number of times the pair lists had to grow."""
        self.stalled = False
        """The pair lists are at their limit and still too short: the cloth stands still (reset it). As of the
        start of the last frame."""
        self.capture = True
        """Whether a frame captures a CUDA graph to run from when there is none for its number of steps yet. A caller
        that changes the mesh in most frames for a while (`remesh`) can clear it: such a frame runs its steps
        without a graph instead of paying a capture that the next change throws away."""

    def _model(self, rest, faces, material, device, hinge_rows=0):
        if self.room > 0:
            return ClothModelWithRoom(rest, faces, material, device=device, room=self.room, hinge_rows=hinge_rows)
        return ClothModel(rest, faces, material, device=device)

    def load_kernels(self, *modules):
        """Compile the kernels of a frame, and those of the Warp ``modules``, or load them from Warp's kernel cache.
        Call it before a display is taken: kernels otherwise compile at their first launch, inside the first
        frame, and on an empty cache that takes a minute or more."""
        found = {id(m): m for m in modules}
        net = self.solver.network
        sources = (sys.modules[__name__], solver, network, energy, dat, broadphase, nearby, clumps)
        for source in sources:
            if source is network and not isinstance(net, network.NedoNetwork):
                continue  # the native network launches none of network.py's kernels
            for value in vars(source).values():
                if isinstance(value, wp.Kernel):
                    found[id(value.module)] = value.module
        for kernel in net.kernels:  # one module each
            found[id(kernel.module)] = kernel.module
        wp.force_load(device=self.solver.device, modules=list(found.values()))

    def record(self, every: bool = False):
        """Capture the CUDA graph of a whole frame, so that the first `frame` does not pay for it. With ``every``, also
        those of the frames of fewer time steps. Each runs once, since a graph is built on the device at its first
        launch, which takes several frames' time; the cloth then starts again from its rest shape."""
        if self.capture and self.solver.device.is_cuda:
            for steps in range(1 if every else self.steps, self.steps + 1):
                self.solver.simulate(steps)
            self.reset()

    def recorded(self, steps: int) -> bool:
        """Whether a frame of ``steps`` time steps has its CUDA graph."""
        return steps in self.solver._graphs

    def set_colliders(self, step: int, colliders, key=None):
        """Colliders of time step ``step`` of the next frames. With a ``key``, an unchanged key skips the upload."""
        step = self.solver.step_index(step)
        if key is not None and self._collider_keys[step] == key:
            return
        self.solver.set_colliders(colliders, step, stacklevel=3)
        self._collider_keys[step] = key  # after the solver took them: it can refuse a list

    def reset(self, positions=None):
        """Restart from ``positions`` (default: the rest shape) at rest, with a cleared optimiser history.

        The next frame reads the host array again: write the same positions into it.
        """
        self.solver.reset(positions)
        wp.copy(self._last, self.solver.positions)
        self._led = {}
        self._still = {}
        self.stalled = False

    def remesh(self, faces, origin, positions=None) -> bool:
        """Go on with another mesh of the cloth: vertex ``i`` of the new mesh is vertex ``origin[i]`` of the old one,
        or a copy of it (int [N']; the rest shape follows ``origin``), and ``faces`` (int [T', 3]) are its triangles.

        With room for it (``room``; the vertices of the old mesh first, in their order, then the copies; the same
        triangles, some corners renamed), the cut is written into the running solver (`NedoSolver.recut`): its
        arrays, pair lists and captured graphs stay, and the next step searches for pairs anew. Otherwise the model
        and the solver are made anew, with the state of each vertex taken from its origin: positions, velocities,
        the optimiser's history, the pins and targets; the step scales, the colliders and the capacities of the
        pair lists are kept; the frames are then captured again at the next one (without `capture`, they run
        without a graph). Either way the pair lists first grow when the last frame ran out of room for its pairs
        (as the next `frame` would grow them: a new solver does not know it stood still). ``positions`` (float
        [N', 3]), when given, are where the vertices of the new mesh start instead. The host's arrays of positions
        and inverse masses must follow ``origin`` (and ``positions``) too. It waits for the device. Returns True
        when the cut was written into the running solver, False when the solver was made anew.
        """
        old, origin = self.solver, np.asarray(origin, dtype=np.int64)
        faces = np.asarray(faces, dtype=np.int32)
        before, after = len(self.model.rest), len(origin)
        d = old.device
        if old.broadphase is not None and old.needs.numpy().any() and old.grow_pairs():
            self.grown += 1
        kept = min(before, after)
        if (old.can_recut() and len(faces) == self.model.face_count
                and np.array_equal(origin[:kept], np.arange(kept))):
            topology = (Topology.cut(self.model, faces, origin) if after >= before
                        else Topology(self.model, self.model.rest[origin], faces))
            if old.recut(topology, origin, positions):
                if after > before:
                    source = wp.array(origin[before:].astype(np.int32), dtype=wp.int32, device=d)
                    for array in (self.inverse_mass, self._host, self._last):
                        wp.launch(_gather, dim=after - before, inputs=[source, array, array[before:after]], device=d)
                elif after < before:  # rows that leave the mesh: pinned at their places
                    self.inverse_mass[after:before].zero_()
                    for array in (self._host, self._last):
                        wp.copy(array, self.model.rest_wp, dest_offset=after, src_offset=after, count=before - after)
                if positions is not None:
                    x = wp.array(np.asarray(positions, dtype=np.float32), dtype=wp.vec3, device=d)
                    wp.copy(self._host, x)
                    wp.copy(self._last, x)
                wp.synchronize_device(d)
                return True
            if after > before and not self.model.fits(topology):
                self.room *= 2  # the rows ran out: twice as many, so that cloth cut on and on runs out ever more rarely
        self.model = self._model(self.model.rest[origin], faces, self.model.material, self.model.device,
                                 hinge_rows=self.model.hinge_count)
        s = NedoSolver(self.model, self._tensors, self.config, max_steps=self.steps)
        # the tile network's kernels are made with it, a module each: loaded now, not inside the next capture
        wp.force_load(device=d, modules=list({id(k.module): k.module for k in s.network.kernels}.values()))
        source = wp.array(origin.astype(np.int32), dtype=wp.int32, device=d)

        def carried(array, into=None):
            """The rows of ``array`` in the order of ``origin``, on the device (into ``into``, or a new array of the
            new solver's rows)."""
            if into is None:
                into = wp.zeros(s.vertex_count, dtype=array.dtype, device=d)
            wp.launch(_gather, dim=after, inputs=[source, array, into], device=d)
            return into

        for name in ("positions", "velocity", "previous_velocity", "candidate", "last_gradient", "last_update",
                     "target_start", "target_end", "free", *s.asked):
            carried(getattr(old, name), getattr(s, name))
        wp.copy(s.log_scale, old.log_scale)
        wp.copy(s.detections, old.detections)
        for mine, theirs in zip(s.colliders, old.colliders):
            wp.copy(mine, theirs)
        s._warned_fast_collider = old._warned_fast_collider
        if old.broadphase is not None:
            b, c = old.broadphase, s.broadphase
            sizes = {name: max(getattr(b, name), getattr(c, name))
                     for name in ("vt_capacity", "ee_capacity", "entry_capacity", "oversized_capacity")}
            s.left = list(old.left)
            longer = any(sizes[name] != getattr(c, name) for name in sizes)
            if longer:
                s.broadphase = broadphase.Broadphase(self.model, self.config.query_radius,
                                                     rings=self.config.filter_rings, **sizes)
                s.nearby = nearby.Nearby(s.broadphase) if s.nearby is not None else None
                s.incomplete = s.broadphase.incomplete
            if longer or any(s.left):
                s._allocate_close_lists()
        self.solver = s
        self.positions, self.velocity = s.positions, s.velocity
        self.inverse_mass = carried(self.inverse_mass)
        self._host = carried(self._host, wp.clone(s.positions))  # spare rows (room): at their places
        self._last = carried(self._last, wp.clone(s.positions))
        if positions is not None:
            x = wp.array(np.asarray(positions, dtype=np.float32), dtype=wp.vec3, device=d)
            for array in (s.positions, s.candidate, self._host, self._last):
                wp.copy(array, x)
        self._pulling = False  # the new solver's springs start at zero
        return False

    _KEPT = ("positions", "velocity", "previous_velocity", "last_gradient", "last_update", "log_scale")

    def _keep(self, s):
        """A copy of what a frame of the solver ``s`` changes and goes on from (the state and the optimiser's
        history), to run the frame again from."""
        kept = getattr(self, "_kept", None)
        if kept is None or kept[0] is not s:
            kept = self._kept = (s, {name: wp.empty_like(getattr(s, name)) for name in self._KEPT + s.asked})
        for name, array in kept[1].items():
            wp.copy(array, getattr(s, name))
        return kept[1]

    def _pull_patches(self, grabs, positions, weights=None):
        """Springs from each pointer to its patch. Nothing is held: a pull is a force, and it is bounded. A grab
        named in ``weights`` (by ``ids[0]``) has its springs' stiffness scaled member by member."""
        s, d = self.solver, self.solver.device
        if self._pulling:
            s.attach_stiffness.zero_()
            self._pulling = False
        led, still = {}, {}
        if not grabs:
            self._led, self._still = led, still
            return
        start = np.zeros((self.max_grabs, 3), dtype=np.float32)
        end = np.zeros((self.max_grabs, 3), dtype=np.float32)
        ids = np.zeros(self.max_members, dtype=np.int32)
        owner = np.zeros(self.max_members, dtype=np.int32)
        offset = np.zeros((self.max_members, 3), dtype=np.float32)
        stiffness = np.zeros(self.max_members, dtype=np.float32)
        taken = set()
        members = 0
        woken = False
        for g, (goal, group, offsets) in enumerate(grabs):
            group = np.asarray(group, dtype=np.int32)
            offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
            where = np.asarray(positions[group], dtype=np.float64)
            known = np.isfinite(where).all(axis=1)  # a host position that is not finite is not adopted either
            if not (np.isfinite(np.asarray(goal, dtype=np.float64)).all() and np.isfinite(offsets).all()
                    and known.any()):
                continue  # a pointer that is nowhere pulls nothing
            # Where the patch is: the pointer position its vertices are, on average, in place around.
            here = (where[known] - offsets[known]).mean(axis=0)
            lead = np.asarray(goal, dtype=np.float64) - here
            length = float(np.linalg.norm(lead))
            if length > self.pull_reach:
                lead *= self.pull_reach / length
            key = int(group[0])
            end[g] = here + lead
            if self.pull_wake:
                pointer = np.asarray(goal, dtype=np.float64)
                if key not in self._led:
                    still[key] = pointer  # a press
                elif key in self._still and np.linalg.norm(pointer - self._still[key]) <= self._edge:
                    still[key] = self._still[key]  # its pointer is still within an edge of where it pressed
                elif key in self._still:
                    woken = True  # its pointer's first move beyond that
                woken |= length > self.pull_reach
            start[g] = self._led.get(key, end[g])
            led[key] = end[g].copy()
            fresh = np.array([int(v) not in taken for v in group], dtype=bool)  # a vertex follows one pointer
            k = min(int(fresh.sum()), self.max_members - members)
            self.dropped_members += int(fresh.sum()) - k
            chosen = group[fresh][:k]
            taken.update(int(v) for v in chosen)
            ids[members:members + k] = chosen
            owner[members:members + k] = g
            offset[members:members + k] = offsets[fresh][:k]
            scale = 1.0 if not weights or key not in weights else np.asarray(weights[key], dtype=np.float64)[fresh][:k]
            stiffness[members:members + k] = self.pull_stiffness * self.model.vertex_area[chosen] * scale
            members += k
        wp.copy(self._start, wp.array(start, dtype=wp.vec3, device=d))
        wp.copy(self._end, wp.array(end, dtype=wp.vec3, device=d))
        wp.copy(self._member_ids, wp.array(ids, dtype=wp.int32, device=d))
        wp.copy(self._member_owner, wp.array(owner, dtype=wp.int32, device=d))
        wp.copy(self._member_offset, wp.array(offset, dtype=wp.vec3, device=d))
        wp.copy(self._member_stiffness, wp.array(stiffness, dtype=float, device=d))
        self._member_count.fill_(members)
        wp.launch(_pull, dim=self.max_members,
                  inputs=[self._member_count, self._member_ids, self._member_owner, self._member_offset,
                          self._member_stiffness, self._start, self._end, s.free, s.target_start,
                          s.target_end, s.attach_stiffness], device=d)
        if woken:
            # With pull_wake, the step scales below the solver's initial one are lifted up to it when a pull's
            # pointer first goes farther than an edge of the cloth from where it pressed, and when its patch is
            # farther from the pointer than the reach. The scales are one per axis for the whole cloth, and the
            # network sets them from its mean over all the vertices. On cloth that has lain still for a second
            # under the release's start of the iterations ("adaptive"), the vertical one is at its floor (2.4e-7 m
            # an iteration): steps that small move little, the gradient repeats, and from that the network keeps
            # the scale where it is. A pointer's patch, some twenty vertices of tens of thousands, cannot move
            # that mean: the cloth stays on the ground under a pointer that rises. Lifted at the pointer's first
            # move, the cloth follows as cloth that has just landed does. A press, or a finger that trembles by a
            # pixel or two, wakes nothing: woken by it, the cloth would fall asleep again before the real move.
            # If the pointer stops after its first move, the cloth can fall asleep again too; the reach then
            # lifts the scales, late, and the patch catches up with a jerk. A scale above the initial one comes
            # from the cloth's own motion and is kept. (A higher floor lifts the cloth too, but cloth at rest
            # then keeps moving: draped on the demo's sphere, its fastest vertex at 15 mm/s instead of 3 to 6.5
            # after 30 s.)
            wp.launch(_raise_scales, dim=3, inputs=[s.log_scale, float(np.log(s.config.initial_scale))], device=d)
        self._pulling = True
        self._led, self._still = led, still

    def frame(self, host_positions: wp.array, host_inverse_mass: wp.array, grabs=(), steps: int | None = None,
              weights=None):
        """Advance by one frame.

        Args:
            host_positions: ``wp.vec3`` [N] on the host: read at the start, overwritten with the result. The copy
                back is asynchronous for a pinned array: wait for the device before reading it.
            host_inverse_mass: float [N] on the host; 0 holds a vertex.
            grabs: ``(pointer, ids, offsets)`` per pointer: where it is at the end of the frame, and the
                vertices it pulls, each toward the point ``offsets[k]`` away from the pointer. ``ids[0]``
                names the grab from frame to frame: its pull starts from where the last frame left it.
            steps: time steps to run (default: a whole frame).
            weights: ``{ids[0]: factors}``: for the grabs named, a factor of each member's spring stiffness.

        A frame that runs out of room for its pairs stands still from there: the lists grow and the frame is run
        again from where it started. Only when they cannot grow does it end still.
        """
        s, n = self.solver, self.solver.vertex_count
        steps = self.steps if steps is None else min(int(steps), self.steps)
        if s.broadphase is not None:
            if s.needs.numpy().any() and s.grow_pairs():
                # The last frame ran out of room for its pairs and stood still from there: there is room now.
                self.grown += 1
            self.stalled = int(s.incomplete.numpy()[0]) != 0
        elif grabs:
            # The host array may still be receiving the result of the last frame (the reads above wait for it).
            wp.synchronize_device(s.device)
        wp.copy(self._host, host_positions)
        wp.copy(self.inverse_mass, host_inverse_mass)
        wp.launch(_adopt, dim=n,
                  inputs=[self._host, self.inverse_mass, self._last, s.positions, s.free, s.target_start,
                          s.target_end, s.refresh], device=s.device)
        self._pull_patches(list(grabs)[:self.max_grabs], host_positions.numpy() if grabs else None, weights)
        start = self._keep(s) if s.broadphase is not None else None
        s.simulate(steps, capture=self.capture)
        while start is not None and s.needs.numpy().any() and s.grow_pairs():
            # The frame ran out of room for its pairs and stood still from there while the colliders went on: it is
            # run again from where it started, with more room (each growth doubles a list at least, up to a limit).
            self.grown += 1
            for name, array in start.items():
                wp.copy(getattr(s, name), array)
            s.simulate(steps, capture=self.capture)
        wp.copy(self._last, s.positions)
        wp.copy(host_positions, s.positions, count=host_positions.shape[0])
