# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

"""
The drawing of the cloth examples
=================================

examples/cloth_nedo.py and examples/cloth_xpbd_dat.py draw their scene with these functions, so that only their
cloth differs: the same background, ground, shadow, sphere, cloth and anchors, under the same OpenGL state. Each
example imports this file from next to it, as it imports nedo_warp, after it has chosen PyOpenGL's platform.

What an example gives them:

- init_gl(width, height), from Scene.init: the viewport and the fixed-function state;
- draw_background(target_distance), from Scene.render, first in the frame: the clear and the background, under
  the camera of the frame (the modelview matrix holds its view);
- draw_ground(cloth, sphere, wireframe), from Ground.render: the ground and the shadows. It reads the sphere's
  ``center``, ``dc``, ``radius`` and ``dr``, and takes the cloth of the frame: from Warp's arrays ``pos`` and
  ``triIds``, with ``numParticles`` and, if its triangles can change, ``meshChanges``, how many times they have, it
  makes the mesh that is drawn, the finer one or for the ``wireframe`` the cloth's own; and it reads ``hostPos``, the
  same positions on the host, and ``restPos``, the vertices in the rest sheet;
- draw_sphere(sphere, paused, cut), from Sphere.render: the sphere (also ``quat`` and ``dq``), cut flat at the
  height ``cut`` (None: never cut);
- draw_cloth(cloth, wireframe, anchors, through), from Cloth.render: the cloth as draw_ground took it, and its anchors,
  with ``through`` also where cloth or the sphere hides them. A cloth
  with a band sewn into its border also has ``border``, half the side of its rest sheet, whose x and z are measured
  from its middle, and the band's width; and the band is drawn. Without a ``border``, or with None, none is;
- load_kernels(), before a display is taken: the kernels of the finer mesh, compiled or loaded from Warp's cache;
- next_light(), from Keyboard.pre_render (key L): the next of the lights, from the next frame drawn on;
- forget_views(*more), from the main thread once the render loop has ended: CUDA's views of the GL buffers are
  let go without a call that CUDA refuses there;
- settle_collector(frame), from Scene.render: once the start is over, Python's garbage collector no longer goes
  through what the start made.
"""

import ctypes
import gc
import math
import os

from typing import Optional

import numpy as np
import warp as wp

from OpenGL.GL import *
from OpenGL.GLU import *


# The lights of the scene, in the order in which next_light() goes through them: sun and top, a key light that stands in
# the room, whose shadows fall on the cloth, the sphere and the ground; 0, a key light that follows the camera, and
# shadows on the ground alone, straight down.
lights = ("sun", "top", "0")
# The one in use: at the start CLOTH_SHADOWS, then the key L's (next_light). The drawing takes it once a frame
# (ClipLook.begin_frame).
clothShadows = os.environ.get("CLOTH_SHADOWS") or "sun"
if clothShadows not in lights:
    raise ValueError(f"CLOTH_SHADOWS={clothShadows}: choose 0, top or sun")


def _srgb_to_linear(*srgb):
    """A colour from sRGB components in [0, 1] to linear light, with gamma 2.2 as tools/cloth_snapshot.py."""
    return tuple(float(c) ** 2.2 for c in srgb)


def _unit(*v):
    length = math.sqrt(sum(c * c for c in v))
    return tuple(c / length for c in v)


def _glsl_vec3(v):
    return "vec3({:.7f}, {:.7f}, {:.7f})".format(*v)


def _gl_program(vertex: str, fragment: str, defines=()):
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

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _half_edges(faces: wp.array2d(dtype=wp.int32), count: int, keys: wp.array(dtype=wp.int64),
                sides: wp.array(dtype=wp.int32)):
    # Side k of face t, from its corner k to the next: the key of its edge, the same from both faces
    side = wp.tid()
    a, b = faces[side // 3, side % 3], faces[side // 3, (side + 1) % 3]
    keys[side] = wp.int64(wp.min(a, b)) * wp.int64(count) + wp.int64(wp.max(a, b))
    sides[side] = side


@wp.kernel
def _first_sides(keys: wp.array(dtype=wp.int64), first: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    first[slot] = 1 if slot == 0 or keys[slot] != keys[slot - 1] else 0


@wp.kernel
def _edges(faces: wp.array2d(dtype=wp.int32), slots: int, keys: wp.array(dtype=wp.int64),
           sides: wp.array(dtype=wp.int32), number: wp.array(dtype=wp.int32), edges: wp.array(dtype=wp.vec4i),
           edge_of: wp.array(dtype=wp.int32)):
    # An edge: its two ends and the corners across it in its two faces, or -1 twice where it has not two faces (a
    # border, or the lip of a tear)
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
def _neighbours(edges: wp.array(dtype=wp.vec4i), vertex: wp.array(dtype=wp.int32),
                neighbour: wp.array(dtype=wp.int32)):
    # Both ends of an edge, each with the other (as -1 - other where the edge is a border)
    slot = wp.tid()
    edge = edges[slot // 2]
    other = edge[1 - slot % 2]
    vertex[slot] = edge[slot % 2]
    neighbour[slot] = other if edge[2] >= 0 else -1 - other


@wp.kernel
def _starts(vertex: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    if slot == 0 or vertex[slot] != vertex[slot - 1]:
        start[vertex[slot]] = slot


@wp.kernel
def _keep_corners(rest: wp.array(dtype=wp.vec3), low: wp.vec3, high: wp.vec3, start: wp.array(dtype=wp.int32)):
    # A corner of the whole sheet: it gets no neighbours, and _split leaves it where it is
    tid = wp.tid()
    x, z = rest[tid][0], rest[tid][2]
    if (x == low[0] or x == high[0]) and (z == low[2] or z == high[2]):
        start[tid] = -1


@wp.kernel
def _split_faces(faces: wp.array2d(dtype=wp.int32), count: int, edge_of: wp.array(dtype=wp.int32),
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
def _places(rest: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    place[tid] = wp.vec2(rest[tid][0], rest[tid][2])


@wp.kernel
def _split_places(count: int, edges: wp.array(dtype=wp.vec4i), place: wp.array(dtype=wp.vec2),
                  fine: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    if tid < count:
        fine[tid] = place[tid]
    else:
        edge = edges[tid - count]
        fine[tid] = 0.5 * (place[edge[0]] + place[edge[1]])


@wp.kernel
def _split(count: int, edges: wp.array(dtype=wp.vec4i), start: wp.array(dtype=wp.int32),
           vertex: wp.array(dtype=wp.int32), neighbour: wp.array(dtype=wp.int32), slots: int,
           x: wp.array(dtype=wp.vec3), over: wp.array(dtype=float), fine_x: wp.array(dtype=wp.vec3),
           fine_over: wp.array(dtype=float)):
    # Loop's rules, with his weights: an edge's new vertex; a vertex of the mesh, moved toward its neighbours; along a
    # border, the same from the border alone, and the sheet's corners stay. What is `over` goes along in proportion.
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
def _over_sphere(x: wp.array(dtype=wp.vec3), center: wp.vec3, radius: float, over: wp.array(dtype=float)):
    tid = wp.tid()
    over[tid] = wp.length(x[tid] - center) - radius


@wp.kernel
def _keep_over_sphere(center: wp.vec3, radius: float, most: float, over: wp.array(dtype=float),
                      x: wp.array(dtype=wp.vec3)):
    # Rounded, cloth that is wound tight on the sphere sinks into it: it stays as far over it as the vertices are, or
    # `most`. Cloth drawn tight over it has its vertices on its very surface, where rounding puts some of them inside
    # by a hair: down to `most` inside, they count as on it. Cloth that is deeper in the sphere stays inside.
    tid = wp.tid()
    out = x[tid] - center
    distance = wp.length(out)
    least = radius + wp.clamp(over[tid], 0.0, most)
    if over[tid] > -most and distance < least and distance > 0.0:
        x[tid] = center + out * (least / distance)


@wp.func
def _to_segment(a: wp.vec3, b: wp.vec3):
    """How far the segment from ``a`` to ``b`` passes from the origin."""
    along = b - a
    return wp.length(a + along * wp.clamp(-wp.dot(a, along) / wp.max(wp.dot(along, along), 1.0e-20), 0.0, 1.0))


@wp.kernel
def _sagging(center: wp.vec3, radius: float, most: float, over: wp.array(dtype=float), x: wp.array(dtype=wp.vec3),
             faces: wp.array2d(dtype=wp.int32), scale: wp.array(dtype=float)):
    # The more a triangle is drawn out, the deeper its flat middle lies in the sphere that its corners are on: by how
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
    if wp.dot(wp.cross(a, b), n) > 0.0 and wp.dot(wp.cross(b, c), n) > 0.0 and wp.dot(wp.cross(c, a), n) > 0.0:
        nearest = wp.abs(wp.dot(a, wp.normalize(n)))
    elif wp.dot(wp.cross(a, b), n) < 0.0 and wp.dot(wp.cross(b, c), n) < 0.0 and wp.dot(wp.cross(c, a), n) < 0.0:
        nearest = wp.abs(wp.dot(a, wp.normalize(n)))
    else:
        nearest = wp.min(_to_segment(a, b), wp.min(_to_segment(b, c), _to_segment(c, a)))
    if nearest > 0.0 and nearest < radius:
        for v in range(3):
            wp.atomic_max(scale, faces[tid, v], radius / nearest)


@wp.kernel
def _out_of_sphere(center: wp.vec3, scale: wp.array(dtype=float), x: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    if scale[tid] > 1.0:
        x[tid] = center + (x[tid] - center) * scale[tid]


def keep_over_sphere(x, faces, over, center, radius: float, most: float):
    """Move the drawn cloth ``x``, which is ``over`` the sphere by that much where the simulation has it, out of it."""
    wp.launch(_keep_over_sphere, dim=len(x), inputs=[center, radius, most, over, x], device=x.device)
    scale = wp.ones(len(x), dtype=float, device=x.device)
    wp.launch(_sagging, dim=len(faces), inputs=[center, radius, most, over, x, faces, scale], device=x.device)
    wp.launch(_out_of_sphere, dim=len(x), inputs=[center, scale, x], device=x.device)


@wp.kernel
def _add_normals(x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), normals: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    a, b, c = faces[tid, 0], faces[tid, 1], faces[tid, 2]
    normal = wp.cross(x[b] - x[a], x[c] - x[a])  # not normalized: the program does it for each pixel
    wp.atomic_add(normals, a, normal)
    wp.atomic_add(normals, b, normal)
    wp.atomic_add(normals, c, normal)


@wp.kernel
def _unit_normals(normals: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    normals[tid] = wp.normalize(normals[tid])


class _Split:
    """Each triangle of a mesh cut into four (Loop's subdivision): what depends on the mesh's faces alone."""

    def __init__(self, faces, count: int, rest, low, high):
        sides = 3 * len(faces)
        keys, order = wp.empty(2 * sides, dtype=wp.int64), wp.empty(2 * sides, dtype=wp.int32)
        wp.launch(_half_edges, dim=sides, inputs=[faces, count, keys, order])
        wp.utils.radix_sort_pairs(keys, order, sides, end_bit=(count * count).bit_length())
        number, edge_of = wp.empty(sides, dtype=wp.int32), wp.empty(sides, dtype=wp.int32)
        wp.launch(_first_sides, dim=sides, inputs=[keys, number])
        wp.utils.array_scan(number, number, inclusive=True)
        self.edges = wp.empty(int(number[-1:].numpy()[0]), dtype=wp.vec4i)
        wp.launch(_edges, dim=sides, inputs=[faces, sides, keys, order, number, self.edges, edge_of])
        self.slots = 2 * len(self.edges)
        self.vertex = wp.empty(2 * self.slots, dtype=wp.int32)
        self.neighbour = wp.empty(2 * self.slots, dtype=wp.int32)
        wp.launch(_neighbours, dim=self.slots, inputs=[self.edges, self.vertex, self.neighbour])
        wp.utils.radix_sort_pairs(self.vertex, self.neighbour, self.slots, end_bit=count.bit_length())
        self.start = wp.full(count, -1, dtype=wp.int32)
        wp.launch(_starts, dim=self.slots, inputs=[self.vertex, self.start])
        wp.launch(_keep_corners, dim=len(rest), inputs=[rest, low, high, self.start])
        self.source = count
        self.faces = wp.empty((4 * len(faces), 3), dtype=wp.int32)
        wp.launch(_split_faces, dim=len(self.faces), inputs=[faces, count, edge_of, self.faces])
        self.count = count + len(self.edges)
        self.x = wp.zeros(self.count, dtype=wp.vec3)
        self.over = wp.zeros(self.count, dtype=float)

    def places(self, place):
        fine = wp.zeros(self.count, dtype=wp.vec2)
        wp.launch(_split_places, dim=self.count, inputs=[self.source, self.edges, place, fine])
        return fine

    def move(self, x, over):
        wp.launch(_split, dim=self.count, inputs=[self.source, self.edges, self.start, self.vertex, self.neighbour,
                                                  self.slots, x, over, self.x, self.over])


class DrawnCloth:
    """The cloth in OpenGL's buffers: the simulation's mesh as it is (``splits`` = 0, for the wireframe), or cut finer
    and rounded that many times over (Loop's subdivision, a smooth surface in the limit).

    The cloth's own triangles show where it is folded as tightly as they are large: a fold that runs across the
    mesh, as those of a twisted cloth do, goes over it in steps of a triangle, in its outline, in the light along its
    ridge and in the edge of its shadow, however the triangles are shaded. With one split, which makes 4 triangles of
    each, the steps of a tight fold still show; with two they do not. The simulation knows nothing of the finer mesh,
    which lies inside the cloth's folds by a part of a triangle's height; it is kept over the sphere, and the sheet's
    corners stay where they are.
    """

    def __init__(self, splits: int):
        self.vertices, self.triangles, self.places = (int(b) for b in glGenBuffers(3))
        self.rows = 0  # the rows of the vertices' storage: the positions, then as many normals
        self.mesh = None  # the mesh that the splits are of: the cloth's count of changes, and its vertices
        self.splits = [None] * splits
        self.updates = 0  # how many times what is drawn has changed
        self._held = None  # what it was made from: the sphere, and the cloth's positions on the host
        self._sheet = None  # the lowest and the highest place in the rest sheet, whose corners stay
        self._views = {}  # CUDA's view of each buffer, and its rows

    def _take_mesh(self, cloth):
        faces, count = cloth.triIds, cloth.numParticles
        if self._sheet is None:
            rest = cloth.restPos.numpy()
            self._sheet = wp.vec3(*rest.min(axis=0)), wp.vec3(*rest.max(axis=0))
        for k in range(len(self.splits)):
            self.splits[k] = _Split(faces, count, cloth.restPos, *self._sheet)
            faces, count = self.splits[k].faces, self.splits[k].count
        self.over = wp.zeros(cloth.numParticles, dtype=float)
        self.normals = wp.empty(count, dtype=wp.vec3)
        self.count, self.faces, self.numTris = count, faces, len(faces)
        if self.rows < count:
            self.rows = count + count // 16  # room for the vertices of later cuts
        self._copy(self.triangles, faces.flatten(), len(faces) * 3)
        if getattr(cloth, "border", None) is not None:
            place = wp.empty(cloth.numParticles, dtype=wp.vec2)
            wp.launch(_places, dim=len(place), inputs=[cloth.restPos, place])
            for split in self.splits:
                place = split.places(place)
            self._copy(self.places, place, self.rows)

    def _copy(self, buffer, values, rows, *more):
        """Copy ``values`` into the GL ``buffer`` of that many ``rows`` of them, and ``more`` as many rows on."""
        view, held = self._views.get(buffer, (None, 0))
        if held != rows:
            self._views.pop(buffer, None)
            view = None  # CUDA lets go of the buffer before its storage changes
            glBindBuffer(GL_ARRAY_BUFFER, buffer)
            glBufferData(GL_ARRAY_BUFFER, wp.types.type_size_in_bytes(values.dtype) * rows * (1 + len(more)), None,
                         GL_DYNAMIC_DRAW)
            glBindBuffer(GL_ARRAY_BUFFER, 0)
            view = wp.RegisteredGLBuffer(buffer, flags=wp.RegisteredGLBuffer.WRITE_DISCARD, fallback_to_copy=False)
            self._views[buffer] = view, rows
        mapped = view.map(dtype=values.dtype, shape=(rows * (1 + len(more)),))
        for k, part in enumerate((values, *more)):
            wp.copy(mapped, part, dest_offset=k * rows)
        view.unmap()  # OpenGL draws from it after the copy, and after all that CUDA was given before it

    def update(self, cloth, center, radius: float, most: float):
        """Take the cloth where it is; the finer mesh over the sphere that is drawn, by ``most`` at most. A cloth that
        has not moved is not taken again."""
        mesh = getattr(cloth, "meshChanges", 0), cloth.numParticles
        host, sphere = cloth.hostPos.numpy(), (*center, radius)
        if self.mesh != mesh:
            self._take_mesh(cloth)
            self.mesh = mesh
        elif self._held[0] == sphere and np.array_equal(self._held[1], host):
            return
        self._held = sphere, host.copy()
        self.updates += 1
        x, over = cloth.pos, self.over
        if self.splits:
            wp.launch(_over_sphere, dim=len(over), inputs=[x, center, radius, over])
            for split in self.splits:
                split.move(x, over)
                x, over = split.x, split.over
            keep_over_sphere(x, self.faces, over, center, radius, most)
        self.normals.zero_()
        wp.launch(_add_normals, dim=self.numTris, inputs=[x, self.faces, self.normals])
        if not self.splits:
            wp.launch(_unit_normals, dim=self.count, inputs=[self.normals])
        self._copy(self.vertices, x, self.rows, self.normals)


class ClipLook:
    """The look of the clips of tools/nedo_scene_clip.py, drawn with OpenGL.

    Those clips are ray cast by tools/cloth_snapshot.py; here the same scene is rasterised by three GLSL 1.20
    programs with its colours, lights and tone:

    - the cloth is two-sided: its front (the side its winding normal points to) orange, its back blue, lit per
      pixel by ambient light, a key and a fill light that both follow the camera (whatever side is seen is lit)
      and a white highlight of the key; smooth normals;
    - the sphere is a grey ball under the same lights, with its lines painted on it a shade darker (to show it
      turn; lines drawn over it would come through the cloth lying on it);
    - the ground y = 0 is an unlit checker of 0.5 m cells, averaged where a pixel covers more than a quarter of
      a cell, darkened to 0.55 where cloth or the sphere is straight above it (with the light 0 the cloth, and a
      disc for the sphere, are drawn flattened onto it), and fading into the background with the distance d as
      exp(-(d / fade)^2), fade = max(24 m, 3 x the camera's distance to its target) (the clip takes 4 x the
      size of the cloth's bounding box where this takes 4 x the cloth's 6 m side);
    - the background is a gradient by the height of the view ray: light grey at the horizon, grey-blue above,
      grey below;
    - light is added up in linear light and written with gamma 1/2.2.

    The cloth is drawn as a finer mesh than the simulation's, rounded (DrawnCloth). Its wireframe is the simulation's
    mesh: wires shade nothing, so that they and the sphere are drawn under the light 0 whatever the light is (the
    ground keeps the light's shadows, those of the whole cloth).

    What the clip has and this has not: 2 x 2 rays per pixel (the display's framebuffer is not multisampled,
    so edges are not smoothed). The wires are in the cloth's two colours; the anchors
    are white balls (red when selected) under OpenGL's fixed-function light (init_gl).

    Under the lights top and sun the key light stands in the room (LIGHTS) in place of following the camera, and
    what it does not reach has the ambient and the fill light alone. The cloth is first drawn from the light into a
    depth texture, the shadow map (_draw_shadow_map), which every pixel of the cloth, the sphere and the ground is
    then compared with. The sphere is not in the map: whether it stands in a point's light is computed, exactly.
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
    # Where the key light stands in the room, by the name of the light: straight above, or where the light 0 is in the
    # examples' first view (41 degrees above the ground).
    LIGHTS = {"top": (0.0, 1.0, 0.0), "sun": KEY_DIRECTION}
    MAP_SIZE = 2048  # texels along a side of the shadow map
    MAP_TAPS = 3     # its samples along a side of the square that softens the shadows' edge, a texel apart
    MAP_LIFT = 0.001  # [m] the cloth is compared from that far off its surface: half the distance of two layers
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
    # The part of the key light that reaches a point, for the ground and the surfaces (top and sun).
    _LIGHT = """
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
    _MAP_VERTEX = """#version 120
uniform mat4 toMap;
void main() {
    gl_Position = vec4(2.0 * (toMap * gl_Vertex).xyz - 1.0, 1.0);
}
"""
    _MAP_FRAGMENT = """#version 120
void main() {}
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
#ifdef SHADOWS
    albedo *= mix(shade, 1.0, lit(world));
    gl_FragColor = vec4(encode(mix(background(d), albedo, exp(-f * f))), 1.0);
#else
    gl_FragColor = vec4(encode(mix(background(d), shade * albedo, exp(-f * f))), 1.0);
#endif
}}
"""
    _SURFACE_VERTEX = """#version 120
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
    // metre apart. By the band, not the width drawn: they have faded out where that is more than the band (4 pixels).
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
#ifdef SHADOWS
    float diffuse = {ambient:.4f} + {key:.4f} * open * max(dot(n, light), 0.0)
                  + {fill:.4f} * max(dot(n, FILL_DIRECTION), 0.0);
    float highlight = open * specular * pow(max(dot(n, normalize(light - d)), 0.0), shininess);
#else
    float diffuse = {ambient:.4f} + {key:.4f} * max(dot(n, KEY_DIRECTION), 0.0)
                  + {fill:.4f} * max(dot(n, FILL_DIRECTION), 0.0);
    float highlight = specular * pow(max(dot(n, normalize(KEY_DIRECTION - d)), 0.0), shininess);
#endif
    gl_FragColor = vec4(encode(albedo * diffuse + vec3(highlight)), 1.0);
}}
"""

    def __init__(self):
        common = self._COMMON.format(sky_top=_glsl_vec3(self.SKY_TOP), sky_horizon=_glsl_vec3(self.SKY_HORIZON),
                                     sky_below=_glsl_vec3(self.SKY_BELOW))
        self.sky = _gl_program(self._SKY_VERTEX, common + self._SKY_FRAGMENT)
        ground_sources = (self._GROUND_VERTEX, common + self._LIGHT + self._GROUND_FRAGMENT.format(
            ground_light=_glsl_vec3(self.GROUND_LIGHT), ground_dark=_glsl_vec3(self.GROUND_DARK)))
        self.surface_sources = (self._SURFACE_VERTEX, common + self._LIGHT + self._SURFACE_FRAGMENT.format(
            key_direction=_glsl_vec3(self.KEY_DIRECTION), fill_direction=_glsl_vec3(self.FILL_DIRECTION),
            ambient=self.AMBIENT, key=self.KEY, fill=self.FILL))
        # The names defined in the programs: under the light 0, and under top and sun. The programs of both are made at
        # the start, and the shadow map too, so that the key L makes nothing: its frame took up to 35 ms, on an empty
        # cache of the driver, when it compiled them.
        self.shadowed = ("SHADOWS", f"TAPS {self.MAP_TAPS}")
        self.grounds = {defines: _gl_program(*ground_sources, defines) for defines in ((), self.shadowed)}
        self.surfaces = {}  # the programs of the cloth and the sphere (_surface)
        self.uniforms = {}
        self._locate(self.sky, "rayX", "rayY", "rayZ")
        for ground in self.grounds.values():
            self._locate(ground, "groundY", "eye", "checker", "fade", "pixelAngle", "shade", "toMap", "light", "ball",
                         "texel")
        self._make_shadow_map()
        self.lightName = None  # the light of the frame (_take_light)
        self.wireframe = False  # the cloth of the frame is drawn as its wires (draw_ground)
        self.eye = np.zeros(3)
        self.fade = 4.0 * self.EXTENT
        self.pixelAngle = 1.0e-3
        self.filled, self.wires = DrawnCloth(2), DrawnCloth(0)
        self.drawn = self.filled  # the one of the frame (draw_ground)
        self.mapped = None  # what the shadow map holds, under the light in use: the mesh, and its count of updates
        self.quad = gluNewQuadric()  # the sphere's and the anchors' balls

    def _locate(self, program, *names):
        for name in names:
            self.uniforms[program, name] = glGetUniformLocation(program, name)

    def _take_light(self):
        """Take the light in use (clothShadows) for the frame."""
        if self.lightName == clothShadows:
            return
        self.lightName = clothShadows
        self.mapped = None
        self.light = self.LIGHTS.get(clothShadows)  # None: it follows the camera
        self.defines = () if self.light is None else self.shadowed
        if self.light is not None:
            z = np.array(self.light)
            x = np.cross((0.0, 0.0, 1.0), z)
            x /= np.linalg.norm(x)
            self.lightAxes = np.array((x, np.cross(z, x), z), dtype=np.float32)  # rows: across the map, up it, to it
            self.mapSide = 0.0  # the side of the square that the map covers [m]; it is chosen anew under each light

    def _surface(self, *defines):
        """The program of the cloth and the sphere with the names ``defines`` defined, under the frame's light (in the
        wireframe, the light 0); at the first use of these names it is made for every light."""
        if defines not in self.surfaces:
            for light in ((), self.shadowed):
                program = self.surfaces[defines + light] = _gl_program(*self.surface_sources, defines + light)
                self._locate(program, "frontAlbedo", "backAlbedo", "specular", "shininess", "sphereLines",
                             "linesAlbedo", "border", "toMap", "light", "ball", "texel", "lift")
        return self.surfaces[defines if self.wireframe else defines + self.defines]

    def begin_frame(self, target_distance: float):
        """Take the light and the camera of this frame (the modelview matrix holds its view) and draw the
        background."""
        self._take_light()
        view = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float64).reshape(4, 4).T
        projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).reshape(4, 4).T
        height = max(int(glGetIntegerv(GL_VIEWPORT)[3]), 1)
        world = np.linalg.inv(view)  # columns: right, up, backward, eye
        self.eye = world[:3, 3]
        self.world = world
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

    def _make_shadow_map(self):
        self.map = _gl_program(self._MAP_VERTEX, self._MAP_FRAGMENT)
        self._locate(self.map, "toMap")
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
        cull, offset = glIsEnabled(GL_CULL_FACE), glIsEnabled(GL_POLYGON_OFFSET_FILL)
        glBindTexture(GL_TEXTURE_2D, 0)
        glBindFramebuffer(GL_FRAMEBUFFER, self.mapFramebuffer)
        glViewport(0, 0, self.MAP_SIZE, self.MAP_SIZE)
        glClear(GL_DEPTH_BUFFER_BIT)
        glDisable(GL_CULL_FACE)
        glDisable(GL_POLYGON_OFFSET_FILL)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glUseProgram(self.map)
        glUniformMatrix4fv(self.uniforms[self.map, "toMap"], 1, GL_TRUE, self.toMap.astype(np.float32))
        self.draw_triangles()
        if cull:
            glEnable(GL_CULL_FACE)
        if offset:
            glEnable(GL_POLYGON_OFFSET_FILL)
        glBindFramebuffer(GL_FRAMEBUFFER, found)
        glViewport(*(int(v) for v in viewport))
        glBindTexture(GL_TEXTURE_2D, self.shadowMap)

    def _light_program(self, program, space, ball=True):
        """Give the ``program`` in use what `lit` reads, for points in the coordinates that ``space`` takes to the
        world (without ``ball``, the sphere casts no shadow)."""
        u = self.uniforms
        turn = space[:3, :3].T
        center = turn @ (self.ball[:3] - space[:3, 3])
        glUniformMatrix4fv(u[program, "toMap"], 1, GL_TRUE, (self.toMap @ space).astype(np.float32))
        glUniform3f(u[program, "light"], *(turn @ self.lightAxes[2]))
        glUniform4f(u[program, "ball"], *center, self.ball[3] if ball else 0.0)
        glUniform2f(u[program, "texel"], 1.0 / self.MAP_SIZE, self.mapSide / self.MAP_SIZE)

    def draw_triangles(self, normals=False, places=False):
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
        """Take the cloth of the frame, and draw the ground and, on it, the shadow of the cloth and of the sphere, cast
        straight down. Under top and sun, first the shadow map of the frame, from which the ground's shadows come
        too, cast along the light. ``wireframe``: the cloth is drawn as its wires in this frame."""
        u, ground = self.uniforms, self.grounds[self.defines]
        self.wireframe = wireframe
        self.drawn = self.wires if wireframe else self.filled
        self.drawn.update(cloth, sphere.center + sphere.dc, sphere.radius + sphere.dr, self.MAP_LIFT)
        if self.light is not None:
            self._draw_shadow_map(cloth)
            self.ball = np.array((*(sphere.center + sphere.dc), sphere.radius + sphere.dr), dtype=np.float64)
        glUseProgram(ground)
        if self.light is not None:
            self._light_program(ground, np.eye(4))
        glUniform1f(u[ground, "groundY"], self.GROUND_Y)
        glUniform3f(u[ground, "eye"], *self.eye)
        glUniform1f(u[ground, "checker"], self.CHECKER)
        glUniform1f(u[ground, "fade"], self.fade)
        glUniform1f(u[ground, "pixelAngle"], self.pixelAngle)
        glUniform1f(u[ground, "shade"], 1.0 if self.light is None else self.SHADOW)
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
        if self.light is None and self.eye[1] > self.GROUND_Y:
            glUniform1f(u[ground, "shade"], self.SHADOW)
            depth = glIsEnabled(GL_DEPTH_TEST)
            glDisable(GL_DEPTH_TEST)
            self.draw_triangles()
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

    def use_surface(self, front, back, specular, shininess, sphere_lines=0, border=None, cloth=False):
        """Draw with the cloth/sphere program until glUseProgram(0): albedos (linear) of the two sides, the count
        of slices of a gluSphere drawn, to paint its lines on it (0: none), and the ``border`` of a cloth with a
        band sewn into it (half the side of its rest sheet and the band's width; None: none). ``cloth``: it is the
        cloth, which is in the shadow map, and which the sphere shades."""
        program = self._surface(*(("BORDER",) if border is not None else ()))
        u = self.uniforms
        glUseProgram(program)
        if border is not None:
            glUniform2f(u[program, "border"], *border)
        if self.light is not None and not self.wireframe:
            self._light_program(program, self.world, ball=cloth)
            # The samples of a pixel reach half of (MAP_TAPS + 1) texels from it along the map's sides.
            reach = math.sqrt(0.5) * (self.MAP_TAPS + 1) * self.mapSide / self.MAP_SIZE
            glUniform2f(u[program, "lift"], *((self.MAP_LIFT, reach) if cloth else (0.0, 0.0)))
        glUniform3f(u[program, "frontAlbedo"], *front)
        glUniform3f(u[program, "backAlbedo"], *back)
        glUniform1f(u[program, "specular"], specular)
        glUniform1f(u[program, "shininess"], shininess)
        glUniform1f(u[program, "sphereLines"], float(sphere_lines))
        glUniform3f(u[program, "linesAlbedo"], *self.SPHERE_LINES)


_clipLook: Optional[ClipLook] = None


def clip_look() -> ClipLook:
    """The GL programs of the look, made at the first use (with the context current)."""
    global _clipLook
    if _clipLook is None:
        _clipLook = ClipLook()
    return _clipLook


# What the examples call


def load_kernels():
    """Compile the kernels of the drawing, or load them from Warp's kernel cache: otherwise they compile inside the
    first frame."""
    wp.force_load(device=wp.get_device(), modules=[_split.module])


#: The drawn frame at which the start is over for Python's garbage collector (settle_collector).
SETTLED_FRAME = 30
_settled = False


def settle_collector(frame):
    """Once, from the SETTLED_FRAME-th drawn ``frame`` on: what the start made is set aside from Python's cyclic
    garbage collector (gc.freeze()). A full collection goes through every object alive, 220 000 of them at 200
    cells, and took 27 to 29 ms, a frame and a half, about every 17 s while an example ran, to find 42 objects.
    With the start's objects set aside it takes 0.5 ms (headless by the clock, 3 runs of each). Nothing that
    the examples drop later waits for that collector: a solver made anew after a cut, and R, give their GPU memory
    back by reference counts (with the collector off, 12 solvers made anew and 4 resets: Warp's pool and the count
    of its arrays came back every time)."""
    global _settled
    if not _settled and frame >= SETTLED_FRAME:
        _settled = True
        gc.freeze()


def forget_views(*more):
    """The end of the drawing, for the main thread once the render loop has ended (shaderbang's run() has
    returned): CUDA's views of the GL buffers, the drawn cloth's and ``more`` (each a view or None), are let go
    without asking CUDA. CUDA gives a buffer back only in the thread that has the OpenGL context, the render
    thread's, which has ended; Warp asks it wherever a view is dropped, at the exit in the main thread, and then
    prints CUDA's refusal ("Warp CUDA error 219: invalid OpenGL or DirectX context"). The process ends with
    them, and the driver takes back what they held."""
    views = [view for view in more if view is not None]
    for drawn in (() if _clipLook is None else (_clipLook.filled, _clipLook.wires)):
        views += [view for view, _ in drawn._views.values()]
        drawn._views.clear()
    for view in views:
        view.resource = None  # what RegisteredGLBuffer.__del__ would hand to CUDA


def next_light():
    """The next of the lights (key L): sun, top, 0 and sun again, from the next frame drawn on. It only notes the name:
    it may be called before there is an OpenGL context, or without one."""
    global clothShadows
    clothShadows = lights[(lights.index(clothShadows) + 1) % len(lights)]


def init_gl(width, height):
    """The viewport and the fixed-function state (Scene.init). Its light is the anchors' (draw_cloth): the cloth, the
    sphere, the ground and the background are drawn by the programs of ClipLook."""
    glViewport(0, 0, width, height)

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


def draw_background(target_distance: float):
    """Clear the frame and draw the background (Scene.render, first in the frame), with the camera at
    ``target_distance`` from its target."""
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    clip_look().begin_frame(target_distance)


def draw_ground(cloth, sphere, wireframe: bool):
    """The ground, and on it the shadows of the cloth, which is drawn as its ``wireframe`` or filled after it, and of
    the sphere (Ground.render, before them)."""
    clip_look().draw_ground(cloth, sphere, wireframe)


def draw_sphere(sphere, paused: bool, cut: Optional[float]):
    """The sphere where the next step takes it (its centre moved by dc, its radius grown by dr, turned by dq); while
    ``paused``, with a move or a growth pending, also the outline of where it is. Cut flat at the height ``cut`` where
    it reaches below it (None: never cut)."""
    if paused and (wp.length(sphere.dc) > 0.0 or sphere.dr != 0.0):
        _draw_ball(sphere.center, sphere.radius, sphere.quat, cut, fill=False)
    _draw_ball(sphere.center + sphere.dc, sphere.radius + sphere.dr, sphere.dq * sphere.quat, cut)


def _draw_ball(pos: wp.vec3, rad: float, quat: wp.quat, cut: Optional[float], fill=True):
    # Where the ball reaches below the height `cut` it is cut flat, as the examples' sphere is: the part under that
    # plane is clipped off (the plane is given in world coordinates: the modelview holds the camera's view here; the
    # programs of ClipLook write gl_ClipVertex) and its face is drawn as a disc.
    look = clip_look()
    if cut is not None and pos[1] - rad >= cut:
        cut = None  # it does not reach down there
    if cut is not None:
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
    # The clip's grey ball, with its lines painted on it a shade darker (to show it turn); the outline of a
    # pending edit (lines only) is drawn in that shade.
    if fill:
        look.use_surface(ClipLook.SPHERE, ClipLook.SPHERE, 0.35, 60.0, sphere_lines=40)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        gluSphere(look.quad, rad, 40, 40)
    else:
        look.use_surface(ClipLook.SPHERE_LINES, ClipLook.SPHERE_LINES, 0.35, 60.0)
        glLineWidth(2.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        gluSphere(look.quad, rad, 40, 40)
    glUseProgram(0)
    glPopMatrix()
    if cut is not None:
        glDisable(GL_CLIP_PLANE0)
        face = math.sqrt(max(rad * rad - (cut - pos[1]) ** 2, 0.0))
        colour = ClipLook.SPHERE if fill else ClipLook.SPHERE_LINES
        glPushMatrix()
        glTranslatef(pos[0], cut, pos[2])
        glRotatef(90.0, 1.0, 0.0, 0.0)  # the disc's normal, +z, turned to face the ground
        look.use_surface(colour, colour, 0.35, 60.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL if fill else GL_LINE)
        gluDisk(look.quad, 0.0, face, 40, 1)
        glUseProgram(0)
        glPopMatrix()


def draw_cloth(cloth, wireframe: bool, anchors, through: bool = False):
    """The cloth, filled or as its ``wireframe`` (as draw_ground was told), and its ``anchors``: (position, selected)
    pairs, drawn as white balls, red when selected, under the fixed-function light (init_gl). ``through``: what cloth
    or the sphere hides of them is drawn too, dim (the examples' key X)."""
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if wireframe else GL_FILL)
    glLineWidth(1.0)

    border = getattr(cloth, "border", None)
    # Its two sides in two colours, both drawn (no culling). Without the polygon offset of the fills: a layer
    # pushed back by its slope came through the layer 2 mm over it (the other side's colour in specks along
    # folds) and the sphere's lines through the cloth.
    look = clip_look()
    look.use_surface(ClipLook.CLOTH_FRONT, ClipLook.CLOTH_BACK, 0.22, 40.0, border=border, cloth=True)
    offset = glIsEnabled(GL_POLYGON_OFFSET_FILL)
    glDisable(GL_POLYGON_OFFSET_FILL)
    glDisable(GL_CULL_FACE)
    look.draw_triangles(normals=True, places=border is not None)
    glEnable(GL_CULL_FACE)
    if offset:
        glEnable(GL_POLYGON_OFFSET_FILL)
    glUseProgram(0)

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
    # The anchors, balls of 0.02 m: as they are seen and, with ``through``, once more, dim, what cloth or the sphere
    # hides of them (the ground hides what is under it). An anchor is a handle: a press near it takes it (the
    # examples' Cloth.drag_anchor), also when a drag has left it under a heap of cloth, and ``through`` shows where
    # it is. Not without being asked for: a ball that shows through the cloth before it reads as lying on it.
    for hidden in (((False, True) if through else (False,)) if anchors else ()):
        if hidden:
            glDepthFunc(GL_GREATER)
            glDepthMask(GL_FALSE)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glClipPlane(GL_CLIP_PLANE0, (0.0, 1.0, 0.0, 0.0))
            glEnable(GL_CLIP_PLANE0)
        for pos, selected in anchors:
            if selected:
                glColor4f(0.9, 0.1, 0.1, 0.4 if hidden else 1.0)
            else:
                glColor4f(1.0, 1.0, 1.0, 0.4 if hidden else 1.0)
            glPushMatrix()
            glTranslatef(pos[0], pos[1], pos[2])
            gluSphere(look.quad, 0.02, 40, 40)
            glPopMatrix()
        if hidden:
            glDisable(GL_CLIP_PLANE0)
            glDisable(GL_BLEND)
            glDepthMask(GL_TRUE)
            glDepthFunc(GL_LESS)
