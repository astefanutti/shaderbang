# SPDX-License-Identifier: Apache-2.0
"""A sphere that a hand moves, turns and resizes among the cloth of a `driver.ClothDriver`, over a ground at height 0.

The truncation keeps cloth out of the sphere as long as the cloth can get out of its way, which takes a few bounded hops
per time step. So the sphere's speed is limited (`SphereBody.attach`). Within that, it goes where it is sent, and its
surface carries the cloth in front of it, layer after layer, out of its way (with `SolverConfig.stack`).

At the ground, the sphere is cut flat just above it: its face presses the cloth under it onto the ground and, with more
friction than the ground has, carries it along; its rim goes over the cloth that lies there. Its round part has less
friction, so that a drape slides off it.

With a mass, the sphere that no hand holds keeps the motion and the spin that its last held frames gave it. The cloth
slows it by the momentum that it gives the cloth and never drives it (`slowed`), and it has no weight.
"""

import math
import sys
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import energy

wp.set_module_options({"enable_backward": False})

EPSILON = sys.float_info.epsilon


@dataclass(frozen=True)
class SphereConfig:
    """Settings of a `SphereBody`."""

    thick: bool = False
    """The flat face rests on the cloth under it, one ``cut`` for each layer; else it stays ``cut`` above the ground."""
    mass: float = 0.0
    """Mass [kg] at a radius of 0.5 m; it follows the cube of the radius. 0: it has none, goes where it is sent and
    stops with the hand."""
    air: float = 0.9
    """With a mass: the rate at which the air slows it, whatever its mass [1/s]. It is chosen, so that a throw stops in
    the scene: the air's drag on a real ball depends on its mass."""
    sleep_speed: float = 0.05
    """With a mass: slower than this it stops [m/s]."""
    cut: float = 0.002
    """Height of its flat face above the ground [m]: the largest contact radius of the cloth."""
    friction: float = 0.4
    face_friction: float = 2.0
    ground_friction: float = 0.65


class SphereBody:
    """The sphere, its motion and its colliders. The hand asks for motion with `translate`, `rotate` and `resize` and
    says in ``held`` with how many fingers it holds the sphere; `attach` gives it the cloth. A frame then is
    `start_frame`, `ClothDriver.frame`, `end_frame` and, once it is drawn, `commit`.
    """

    def __init__(self, center: wp.vec3, radius: float, config: SphereConfig = SphereConfig()):
        self.config = config
        self.driver = None
        self.center = center
        self.quat = wp.quat_identity()
        self.radius = radius
        # The edits asked for, that the next frame takes: its move, turn and growth.
        self.dc = wp.vec3()
        self.dq = wp.quat_identity()
        self.dr = 0.0
        # What a frame left of them, for the next ones.
        self.rest_dc = wp.vec3()
        self.rest_dq = wp.quat_identity()
        self.rest_dr = 0.0
        # Height of its flat face at the end of the last frame, and at the end of the next one.
        self.face = config.cut
        self.next_face = config.cut
        # Farthest it moves, and most its radius changes, in one frame [m]; the rest of a faster gesture waits for the
        # next frames.
        self.move_limit = 0.0
        self.grow_limit = 0.0
        # With a mass:
        self.velocity = wp.vec3()  # [m/s]
        self.spin = wp.vec3()      # the rate of the rotation vector [rad/s]
        self.held = 0              # the fingers that hold it since the last frame, ...
        self.placed = False        # whether the hand moved it while the simulation was paused
        self._fingers = 0          # ... at the frame before ...
        self._earlier = 0          # ... and at the one before that
        self._made = []            # the motion of the last frames that they held it with as many fingers
        self._dt = 0.0             # the simulated time of the last frame
        self._sent = wp.vec3()     # the move it was sent since, before the floor: by the hand, or by its flight
        self._flying = False       # whether it flies free in this frame
        self._weighed = False      # whether the cloth's push on it over that frame was taken (_given)

    def attach(self, driver):
        """The cloth it moves among, a `ClothDriver`: its limits are set to what the time steps move cloth out of the
        way, and its kernels are compiled.

        A time step moves cloth out of its way in at most `predictor_passes` hops of one ball radius. One hop goes to
        the growth, and a third of the others to the move: cloth pushed into other cloth covers about that much without
        lagging far inside the sphere. At most 0.5 m a frame, for many time steps."""
        self.driver = driver
        self._dt = driver.frame_dt
        self.grow_limit = driver.steps * driver.config.ball_radius
        self.move_limit = min(0.5, (driver.config.predictor_passes - 1) * self.grow_limit / 3.0)
        device = driver.solver.device
        kernels = [face_layers.module]
        if self.config.mass > 0.0:
            self._sums = wp.zeros(20, dtype=wp.vec3, device=device)  # see _weigh
            self._host_sums = wp.zeros(20, dtype=wp.vec3, device="cpu", pinned=True)
            self._ground = energy.collider_array([self._ground_collider()], device=device)
            kernels.append(weigh_cloth.module)
        wp.force_load(device=device, modules=kernels)

    def translate(self, dc: wp.vec3):
        # Added to what the frames before left of the moves asked for, never lower than the floor.
        self._sent += dc
        self.dc += dc
        self.dc = wp.vec3(self.dc[0], max(self.dc[1], self.floor() - self.center[1]), self.dc[2])

    def rotate(self, dq: wp.quat):
        self.dq = dq * self.dq

    def resize(self, dr: float):
        self.dr += dr

    def floor(self) -> float:
        """Lowest height of its centre: one frame's move and twice the height of its flat face above the ground, so that
        the cloth near the ground always lies below its centre."""
        return 2.0 * self.config.cut + self.move_limit

    def start_frame(self, steps: int, by_hand: bool = False):
        """Its motion over the next frame, of ``steps`` time steps, and its colliders and the ground's in each: what was
        asked of it, no farther than the cloth can follow in them. The rest waits for the next frames: a faster gesture
        gets where it asked, later. ``by_hand``: the frame is a few time steps made by hand."""
        share = steps / self.driver.steps
        if self.config.mass > 0.0:
            self._coast(share)

        # The move and the growth are cut by one factor: translate kept the whole move clear of the ground, and so is
        # any fraction of it. By hand, the turn waits with them; else the whole turn is made.
        keep = min(1.0, self.move_limit * share / max(wp.length(self.dc), EPSILON),
                   self.grow_limit * share / max(abs(self.dr), EPSILON))
        if keep < 1.0:
            self.rest_dc = self.dc * (1.0 - keep)
            self.rest_dr = self.dr * (1.0 - keep)
            if by_hand:
                turn = quat_from_rotation(rotation_vector(self.dq) * keep)
                self.rest_dq = self.dq * wp.quat_inverse(turn)
                self.dq = turn
            self.dc = self.dc * keep
            self.dr = self.dr * keep
        self.next_face = self._face_height() if self.config.thick else self.config.cut
        self._write_colliders(steps)
        if self._flying:
            self._weigh(0)  # the cloth's momentum before and after the frame: what the sphere gave it

    def end_frame(self):
        """The cloth's frame has been launched."""
        if self._flying:
            self._weigh(1)
            self._weighed = True

    def commit(self):
        """The frame has run: the sphere is where it took it, and the next one takes what it left of the edits."""
        if self.config.mass > 0.0:
            self._move_on(self.dc, self.dq, float(self.radius + self.dr))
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

    def _face_height(self) -> float:
        """Height of the flat face at the end of this frame: the thickness of the cloth it presses, one
        `SphereConfig.cut` for each layer of the thickest pile of layers under it, one at least."""
        driver, cut = self.driver, self.config.cut
        center = self.center + self.dc
        radius = float(self.radius) + float(self.dr)
        reach = float(self.face) + driver.config.contact_radius
        if float(center[1]) - radius >= reach:
            return cut
        layers = wp.zeros(1, dtype=wp.int32, device=driver.solver.device)
        wp.launch(face_layers, dim=len(driver.model.rest),
                  inputs=[driver.ray_mesh(), driver.positions, driver.model.faces_wp, center, radius, float(self.face),
                          reach], outputs=[layers], device=layers.device)
        return cut * max(1, int(layers.numpy()[0]))

    # Its colliders

    def _ground_collider(self):
        return energy.half_space((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), contact_radius=self.driver.config.contact_radius,
                                 friction=self.config.ground_friction)

    def _write_colliders(self, steps: int):
        """The ground and the sphere at the end of each of the ``steps`` time steps, with their motion."""
        config, contact_radius = self.config, self.driver.config.contact_radius
        center, dc = np.array(self.center, dtype=np.float64), np.array(self.dc, dtype=np.float64)
        turn = np.array(rotation_vector(self.dq), dtype=np.float64)
        dr = float(self.dr)
        for k in range(steps):
            a = (k + 1) / steps
            end = center + a * dc
            radius = float(self.radius) + a * dr
            face = float(self.face) + a * (float(self.next_face) - float(self.face))
            self.driver.set_colliders(k, [
                self._ground_collider(),
                energy.cut_sphere(end, radius, (0.0, -1.0, 0.0), end[1] - face, contact_radius=contact_radius,
                                  friction=config.friction, face_friction=config.face_friction, linear=dc / steps,
                                  angular=turn / steps, growth=dr / steps),
            ], key=(tuple(end), radius, face, tuple(dc / steps), dr / steps, tuple(turn / steps)))

    # Its flight (with a mass)

    def inertia(self, radius: float):
        """The mass [kg] and the moment of inertia [kg m^2] of the sphere at this radius: a solid of one density."""
        mass = self.config.mass * (radius / 0.5) ** 3
        return mass, 0.4 * mass * radius * radius

    def _coast(self, share: float):
        """The motion of ``share`` of a frame, before the limits cut it. With no hand on it since the last frame, its
        velocity and its spin carry it, and what was left of a gesture's turn is dropped, and of its move too if it
        flies. (A hand that stood still gave it no motion: what waited of its move gets it where the hand sent it, as
        without a mass. Its growth goes on: the radius has no inertia.) Moves and turns that the hand made while paused
        are kept (`_move_on`)."""
        self._dt = share * self.driver.frame_dt
        free = not self.held and not self.placed
        self._flying = free and (wp.length(self.velocity) > 0.0 or wp.length(self.spin) > 0.0)
        if free:
            self._sent = wp.vec3()
            if self._flying:
                self.dc = wp.vec3()
            if self._flying or self.dr != 0.0:  # a still sphere is not moved
                self.translate(self.velocity * self._dt)  # never into the floor: it glides along it
            self.dq = quat_from_rotation(self.spin * self._dt)

    def _move_on(self, made: wp.vec3, turned: wp.quat, radius: float):
        """The velocity and the spin for the next frame, from the motion ``made`` and ``turned`` of the one that ran
        (``radius``: the radius it ends with).

        Its velocity is the move made, of the move it was sent in this frame: the limits and the floor take off their
        part against it (`slowed`). What waited from earlier frames does not count, so that a hand that stops while the
        sphere still catches up gives it no motion.

        Held, the sphere has the mean motion of its last three frames held with as many fingers: touch events come in
        bursts, and a finger that lands or lifts gives the sphere the move of the others, which is not kept, nor the
        next frame's after a lift (a hand lets go over 1 to 3 frames). Free, it has what the frame made of its motion,
        less what the cloth took and the air. Moves and turns that the hand made while paused gather into one frame, and
        are a placement: the sphere goes there, and has no motion until what the limits left of them has run."""
        velocity = slowed(self._sent, made - self._sent) / self._dt
        spin = rotation_vector(turned) / self._dt
        if self.placed:
            self._made = []
            self.velocity = self.spin = wp.vec3()
            self.placed = wp.length(self.rest_dc) > 0.0 or wp.length(rotation_vector(self.rest_dq)) > 0.0
        elif self.held:
            if self.held == self._fingers and self._earlier <= self.held:
                self._made = self._made[-2:] + [(velocity, spin, self._dt)]
            elif self.held > self._fingers:  # a finger landed: the hand's motion starts again
                self._made = []
            # each by its share of their time (1 each, but for frames of other numbers of time steps)
            count = sum(dt / self._dt for _, _, dt in self._made) or 1.0
            self.velocity = sum((v * (dt / self._dt) for v, _, dt in self._made), wp.vec3()) / count
            self.spin = sum((w * (dt / self._dt) for _, w, dt in self._made), wp.vec3()) / count
        else:
            self._made = []
            given = self._given() if self._weighed else None
            if given is not None:  # the cloth's push on it is the other way
                mass, inertia = self.inertia(radius)
                velocity = slowed(velocity, -given[0] / mass)
                spin = slowed(spin, -given[1] / inertia)
            air = math.exp(-self.config.air * self._dt)
            velocity, spin = velocity * air, spin * air
            # Slower than the sleep speed, its centre or its surface stops, as the cloth falls asleep.
            self.velocity = velocity if wp.length(velocity) >= self.config.sleep_speed else wp.vec3()
            self.spin = spin if wp.length(spin) * radius >= self.config.sleep_speed else wp.vec3()
        self._earlier = self._fingers
        self._fingers = self.held
        self.held = 0
        self._sent = wp.vec3()
        self._weighed = False

    def _weigh(self, row: int):
        """The cloth's momentum budget (`weigh_cloth`) at the start (``row`` 0) or at the end (1) of the frame, both
        about the sphere's centre at the end of the frame."""
        driver = self.driver
        solver, config = driver.solver, driver.config
        if row == 0:
            self._sums.zero_()
        center = self.center + self.dc
        reach = float(self.radius) + float(self.dr) + config.contact_radius
        face = float(self.next_face) - config.contact_radius
        count = solver.vertex_count
        wp.launch(weigh_cloth, dim=-(-count // 256) * 256, block_dim=256,
                  inputs=[driver.positions, driver.velocity, driver.model.mass_wp, solver.free,
                          solver.attach_stiffness, solver.target_end, self._ground,
                          driver.model.adjacency_offsets_wp, driver.model.adjacency_wp,
                          1.0 - math.exp(-config.smoothing_rate * config.dt), config.sleep_speed,
                          math.exp(-config.sleep_rate * config.dt),
                          config.friction_epsilon * config.dt, config.dt, center, reach, face, count, row],
                  outputs=[self._sums], device=solver.device)
        if row == 1:
            wp.copy(self._host_sums, self._sums)  # pinned: read once the frame's work is done (`_given`)

    def _given(self):
        """The impulse [N s] and the angular impulse about its centre [N m s] that the sphere gave the cloth over the
        frame that ran (`_weigh`): the change of the cloth's momentum less what gravity, the solver's air drag
        (damping_rate) and velocity filters, the ground (by the energy's own law) and the pointers' springs gave it,
        each taken as the mean of its values at the start and the end of the frame. None when no vertex touches the
        sphere at the end of the frame: the budget of cloth that the sphere does not touch is not the sphere's."""
        wp.synchronize_stream(self._sums.device)  # the copy of the sums
        start, end = self._host_sums.numpy().astype(np.float64).reshape(2, 10, 3)
        if end[7][1] == 0.0:
            return None
        config = self.driver.config
        dt = self._dt
        mean = 0.5 * (start + end)
        weight = np.array([0.0, -config.gravity, 0.0])
        air = 1.0 - math.exp(-config.damping_rate * dt)
        steps = dt / config.dt
        given = end[0] - start[0] - (weight * mean[7][0] + mean[3] + mean[5]) * dt + air * mean[0] - steps * mean[8]
        turned = (end[1] - start[1] - (np.cross(mean[2], weight) + mean[4] + mean[6]) * dt + air * mean[1]
                  - steps * mean[9])
        return wp.vec3(*given), wp.vec3(*turned)


def rotation_vector(q: wp.quat) -> wp.vec3:
    """The rotation of the (normalized) ``q`` as its axis times its angle, from 0 to a whole turn [rad]."""
    w = max(-1.0, min(1.0, float(q[3])))
    s = math.sqrt(1.0 - w * w)
    return wp.vec3(q[0], q[1], q[2]) * (2.0 * math.acos(w) / s) if s > 1.0e-6 else wp.vec3()


def quat_from_rotation(r: wp.vec3) -> wp.quat:
    """The rotation of the rotation vector ``r`` (its axis times its angle) [rad]."""
    angle = float(wp.length(r))
    return wp.quat_from_axis_angle(r / angle, angle) if angle > 1.0e-12 else wp.quat_identity()


def slowed(motion: wp.vec3, change: wp.vec3) -> wp.vec3:
    """A velocity or a spin ``motion`` after a ``change`` that the cloth gives it, of which each part along the axes of
    the scene is only taken toward zero, and never past it: the cloth slows the sphere, but never drives it. (It has no
    weight: the cloth's weight on it would carry it down to the ground.)"""
    return wp.vec3(*(math.copysign(max(abs(m) + min(math.copysign(1.0, m) * c, 0.0), 0.0), m)
                     for m, c in zip(motion, change)))


@wp.kernel(module="unique")  # compiled only with a mass
def weigh_cloth(x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: wp.array[float], free: wp.array[wp.int32],
                stiffness: wp.array[float], target: wp.array[wp.vec3], ground: wp.array[energy.Collider],
                offsets: wp.array[wp.int32], adjacency: wp.array[wp.int32], blend: float, sleep_speed: float,
                sleep_factor: float, slip: float, step: float, center: wp.vec3, reach: float, face: float, count: int,
                row: int, sums: wp.array[wp.vec3]):
    """Over the free vertices, into the row ``row`` of ten sums: the momentum (0), the angular momentum about ``center``
    (1), the first moment of the mass about it (2), the force (3) and the torque about it (4) of the ground by the
    energy's own law (the vertex's slip over a step taken at its velocity), the same of the pointers' springs (5, 6),
    the mass and the vertices that touch the sphere (7: within ``reach`` of its centre and over its flat face), and the
    change of the momentum (8) and of the angular momentum (9) that the solver's velocity filters make in a step
    (`solver._calm`) at these velocities. Summed in each block first (`SphereBody._weigh` launches whole blocks: every
    thread takes part, those past ``count`` with nothing)."""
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
            _energy, _work, load, rub = energy.body_contact_terms(p, p - step * u, ground, 1, slip)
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


@wp.kernel
def face_layers(mesh: wp.uint64, pos: wp.array[wp.vec3], faces: wp.array2d[wp.int32], center: wp.vec3,
                radius: float, level: float, reach: float, layers: wp.array[wp.int32]):
    """The most layers of cloth, counted from the ground, at a vertex over the disc of the flat face (at the height
    ``level`` of the sphere at ``center``) and lower than ``reach``: 1 for the vertex itself, and one for each triangle
    but its own that a ray straight down from it meets before the ground."""
    i = wp.tid()
    p = pos[i]
    if p[1] >= reach:
        return
    rim2 = radius * radius - (center[1] - level) * (center[1] - level)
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
        if faces[hit, 0] != i and faces[hit, 1] != i and faces[hit, 2] != i:
            count += 1
        gone = gone + query.t + 1.0e-6
    wp.atomic_max(layers, 0, count)
