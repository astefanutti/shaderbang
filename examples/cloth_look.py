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
- draw_ground(cloth, sphere), from Ground.render: the ground and the shadows. It reads the cloth's GL buffers
  (``pos_gl_buffer``, ``triIds_gl_buffer``, ``numTris``), which must hold the mesh of the frame, and the
  sphere's ``center``, ``dc``, ``radius`` and ``dr``;
- draw_sphere(sphere, paused, cut), from Sphere.render: the sphere (also ``quat`` and ``dq``), cut flat at the
  height ``cut`` (None: never cut);
- draw_cloth(cloth, wireframe, anchors), from Cloth.render: the cloth from its GL buffers (also
  ``normals_gl_buffer``), and its anchors.
"""

import ctypes
import math

from typing import Optional

import numpy as np
import warp as wp

from OpenGL.GL import *
from OpenGL.GLU import *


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
    so edges are not smoothed). The cloth can also be drawn as its wireframe, in its two colours; the anchors
    are white balls (red when selected) under OpenGL's fixed-function light (init_gl).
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
        self.quad = gluNewQuadric()  # the sphere's and the anchors' balls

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


# What the examples call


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


def draw_ground(cloth, sphere):
    """The ground, and on it the shadows of the cloth and of the sphere (Ground.render, before them)."""
    clip_look().draw_ground(cloth, sphere)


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


def draw_cloth(cloth, wireframe: bool, anchors):
    """The cloth from its GL buffers, filled or as its ``wireframe``, and its ``anchors``: (position, selected)
    pairs, drawn as white balls, red when selected, under the fixed-function light (init_gl)."""
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if wireframe else GL_FILL)
    glLineWidth(1.0)

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_NORMAL_ARRAY)

    glBindBuffer(GL_ARRAY_BUFFER, cloth.pos_gl_buffer)
    glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
    glBindBuffer(GL_ARRAY_BUFFER, 0)

    glBindBuffer(GL_ARRAY_BUFFER, cloth.normals_gl_buffer)
    glNormalPointer(GL_FLOAT, 0, ctypes.c_void_p(0))
    glBindBuffer(GL_ARRAY_BUFFER, 0)

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cloth.triIds_gl_buffer)
    # Its two sides in two colours, both drawn (no culling). Without the polygon offset of the fills: a layer
    # pushed back by its slope came through the layer 2 mm over it (the other side's colour in specks along
    # folds) and the sphere's lines through the cloth.
    look = clip_look()
    look.use_surface(ClipLook.CLOTH_FRONT, ClipLook.CLOTH_BACK, 0.22, 40.0)
    offset = glIsEnabled(GL_POLYGON_OFFSET_FILL)
    glDisable(GL_POLYGON_OFFSET_FILL)
    glDisable(GL_CULL_FACE)
    glDrawElements(GL_TRIANGLES, 3 * cloth.numTris, GL_UNSIGNED_INT, None)
    glEnable(GL_CULL_FACE)
    if offset:
        glEnable(GL_POLYGON_OFFSET_FILL)
    glUseProgram(0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    glDisableClientState(GL_VERTEX_ARRAY)
    glDisableClientState(GL_NORMAL_ARRAY)

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
    for pos, selected in anchors:
        if selected:
            glColor3f(0.9, 0.1, 0.1)
        else:
            glColor3f(1.0, 1.0, 1.0)
        glPushMatrix()
        glTranslatef(pos[0], pos[1], pos[2])
        gluSphere(look.quad, 0.02, 40, 40)
        glPopMatrix()
