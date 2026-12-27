# SPDX-License-Identifier: Apache-2.0
#
# The benchmark kernels at the end (bounding-sphere pre-cull) are adapted from NeDO
# (https://github.com/zhojyu/nedo, Apache-2.0), file nedo/energy/kernels.py
# (build_primitive_spheres, cloth_vt_gradient, cloth_ee_gradient). Changes: one thread
# per pair over the capacity, pair counts clamped to the capacity, no PyTorch.
"""Tests of ``nedo_warp.energy`` against an independent numpy float64 reference.

Every gradient kernel is compared with the central finite difference of a numpy float64 energy written here.
Friction is the lagged (semi-implicit) friction of the release: its reference is the finite difference of the
friction work with the load, the normal, the barycentric weights and the collider motion frozen at the iterate.

Run from ``examples``:
    WARP_CACHE_PATH=... python nedo_warp/tests/test_energy.py
The last test is a timing run at 401 x 401 (clearly marked). ``--bench`` adds a benchmark of the contact kernels
on two stacked 401 x 201 sheets (about 10 M pairs), with and without the release's bounding-sphere pre-cull.
"""

import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

if hasattr(wp, "LOG_WARNING"):
    wp.config.log_level = wp.LOG_WARNING

from nedo_warp import energy as E  # noqa: E402
from nedo_warp.model import ClothModel, Material, grid_mesh  # noqa: E402

DT = 1.0 / 300.0
FRICTION_EPSILON = 0.01
EPSILON = FRICTION_EPSILON * DT
GRAVITY = 9.81
CLOTH_RADIUS = 0.002
CLOTH_STIFFNESS = 1000.0
CLOTH_FRICTION = 0.6
EDGE_EPSILON = 1.0e-5


# ---------------------------------------------------------------------------------------------------------------------
# Independent numpy float64 reference


def np_contact(distance, radius, stiffness):
    """Cubic penalty ``k p^3 / (3 r)`` and load ``k p^2 / r``, ``p = max(r - d, 0)``."""
    p = np.maximum(radius - distance, 0.0)
    return stiffness * p ** 3 / (3.0 * radius), stiffness * p ** 2 / radius


def np_body_contact(distance, radius, stiffness):
    """`np_contact` outside a body; inside it the load stays at its value on the surface, ``k r``."""
    value, load = np_contact(distance, radius, stiffness)
    inside = np.asarray(distance) < 0.0
    top = stiffness * radius
    return (np.where(inside, top * radius / 3.0 - top * distance, value),
            np.where(inside, top, load))


def np_psi(s, eps):
    """Smoothed Coulomb potential per unit load."""
    return np.where(s < eps, s * s / eps - s ** 3 / (3.0 * eps * eps), s - eps / 3.0)


def np_membrane(x, faces, dm_inverse, area, mu, bulk, slope):
    """Per-face ``A [mu/2 (|F|^2 - 2J) + bulk/2 (J - 1)^2]`` (+ linear continuation in det below 1e-20)."""
    xi, xj, xk = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    ds = np.stack((xj - xi, xk - xi), axis=2)
    f = ds @ dm_inverse
    c = np.cross(f[:, :, 0], f[:, :, 1])
    det = (c * c).sum(1)
    j = np.sqrt(np.maximum(det, 1.0e-20))
    density = 0.5 * mu * ((f * f).sum((1, 2)) - 2.0 * j) + 0.5 * bulk * (j - 1.0) ** 2
    density = density + np.where(det < 1.0e-20, slope * (det - 1.0e-20), 0.0)
    return area * density


def np_bending(x, hinges, weight):
    """Per-hinge ``0.5 w theta^2``, theta the signed dihedral angle (flat rest)."""
    x0, x1, x2, x3 = (x[hinges[:, c]] for c in range(4))
    n1 = np.cross(x2 - x0, x3 - x0)
    n2 = np.cross(x3 - x1, x2 - x1)
    e = x3 - x2
    l1, l2, le = (np.linalg.norm(v, axis=1) for v in (n1, n2, e))
    ok = (l1 >= 1e-6) & (l2 >= 1e-6) & (le >= 1e-6)
    safe = lambda v, n: v / np.where(n > 0, n, 1.0)[:, None]  # noqa: E731
    n1, n2, t = safe(n1, l1), safe(n2, l2), safe(e, le)
    theta = np.arctan2((t * np.cross(n1, n2)).sum(1), (n1 * n2).sum(1))
    return np.where(ok, 0.5 * weight * theta ** 2, 0.0)


def np_point_triangle(p, a, b, c):
    """Distance, closest point and barycentric coordinates of points to triangles (rows), by Gram systems."""
    u, v, w = b - a, c - a, p - a
    uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
    wu, wv = (w * u).sum(1), (w * v).sum(1)
    det = uu * vv - uv * uv
    beta = (vv * wu - uv * wv) / det
    gamma = (uu * wv - uv * wu) / det
    inside = (beta >= 0) & (gamma >= 0) & (beta + gamma <= 1)
    best = np.full(len(p), np.inf)
    closest = np.zeros_like(p)
    bary = np.zeros((len(p), 3))

    def consider(mask, q, weights):
        dist = np.linalg.norm(p - q, axis=1)
        better = mask & (dist < best)
        best[better] = dist[better]
        closest[better] = q[better]
        bary[better] = weights[better]

    consider(inside, a + beta[:, None] * u + gamma[:, None] * v, np.stack((1 - beta - gamma, beta, gamma), 1))
    outside = ~inside
    for start, end, slot in ((a, b, (0, 1)), (b, c, (1, 2)), (c, a, (2, 0))):
        edge = end - start
        t = np.clip(((p - start) * edge).sum(1) / (edge * edge).sum(1), 0.0, 1.0)
        weights = np.zeros((len(p), 3))
        weights[:, slot[0]] = 1 - t
        weights[:, slot[1]] = t
        consider(outside, start + t[:, None] * edge, weights)
    return best, closest, bary


def np_segment_segment(a, b, c, d, edge_epsilon):
    """Distance and parameters ``(s, t)`` of the closest points of segments ``ab``, ``cd`` (rows).

    Candidates: the interior stationary point and the four clamped endpoint projections. A segment with squared
    length at most ``edge_epsilon`` is its first endpoint.
    """
    n = len(a)
    u, v, w0 = b - a, d - c, a - c
    uu, vv, uv = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1)
    best = np.full(n, np.inf)
    best_s, best_t = np.zeros(n), np.zeros(n)

    def consider(mask, s, t):
        dist = np.linalg.norm(a + s[:, None] * u - c - t[:, None] * v, axis=1)
        better = mask & (dist < best)
        best[better] = dist[better]
        best_s[better] = s[better]
        best_t[better] = t[better]

    def clamp_projection(point, origin, direction, length_sq):
        return np.clip(((point - origin) * direction).sum(1) / np.where(length_sq > 0, length_sq, 1.0), 0.0, 1.0)

    deg1, deg2 = uu <= edge_epsilon, vv <= edge_epsilon
    normal = ~deg1 & ~deg2
    zeros, ones = np.zeros(n), np.ones(n)
    consider(normal | (deg2 & ~deg1), clamp_projection(c, a, u, uu), zeros)
    consider(normal, clamp_projection(d, a, u, uu), ones)
    consider(normal | (deg1 & ~deg2), zeros, clamp_projection(a, c, v, vv))
    consider(normal, ones, clamp_projection(b, c, v, vv))
    consider(deg1 & deg2, zeros, zeros)
    denom = uu * vv - uv * uv
    ok = normal & (denom > 1e-14 * uu * vv)
    safe = np.where(ok, denom, 1.0)
    s = (uv * (v * w0).sum(1) - vv * (u * w0).sum(1)) / safe
    t = (uu * (v * w0).sum(1) - uv * (u * w0).sum(1)) / safe
    inside = ok & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    consider(inside, np.where(inside, s, 0.0), np.where(inside, t, 0.0))
    return best, best_s, best_t


def np_collider(col, x):
    """Signed distance, unit normal and surface motion of a collider (dict) at points ``x``."""
    point = np.asarray(col["point"], np.float64)
    if col["kind"] == 1:
        n = np.broadcast_to(np.asarray(col["normal"], np.float64), x.shape)
        d = ((x - point) * n).sum(1)
    elif col["kind"] == 3:
        axis = np.asarray(col["normal"], np.float64)
        offset = x - point
        across = offset - (offset @ axis)[:, None] * axis
        length = np.linalg.norm(across, axis=1)
        assert length.min() > 0, "the reference has no rule for a point on the axis"
        n = across / length[:, None]
        d = length - col["radius"]
    else:
        offset = x - point
        length = np.linalg.norm(offset, axis=1)
        n = np.where(length[:, None] > 0, offset / np.where(length > 0, length, 1.0)[:, None], [0.0, 1.0, 0.0])
        d = length - col["radius"]
    surface = x - d[:, None] * n
    motion = (np.asarray(col["linear"], np.float64) + np.cross(np.asarray(col["angular"], np.float64), surface - point)
              + col["growth"] * n)
    return d, n, motion


def np_body_terms(colliders, x, current, eps):
    """Per-vertex body contact energy, body friction work at ``x``, and the frozen friction state."""
    contact = np.zeros(len(x))
    work = np.zeros(len(x))
    frozen = []
    for col in colliders:
        d, n, motion = np_collider(col, x)
        value, load = np_body_contact(d, col["contact_radius"], col["stiffness"])
        rel = (x - current) - motion
        tangent = rel - (rel * n).sum(1)[:, None] * n
        contact += value
        work += col["friction"] * load * np_psi(np.linalg.norm(tangent, axis=1), eps)
        frozen.append((col["friction"] * load, n.copy(), motion.copy()))
    return contact, work, frozen


def np_body_contact_only(colliders, y):
    total = np.zeros(len(y))
    for col in colliders:
        d, _n, _m = np_collider(col, y)
        total += np_body_contact(d, col["contact_radius"], col["stiffness"])[0]
    return total


def np_frozen_body_friction(frozen, y, current, eps):
    total = np.zeros(len(y))
    for load, n, motion in frozen:
        rel = (y - current) - motion
        tangent = rel - (rel * n).sum(1)[:, None] * n
        total += load * np_psi(np.linalg.norm(tangent, axis=1), eps)
    return total


def np_pair_geometry(x, kind, ids, edge_epsilon):
    """Distance, unit normal (zero at distance 0) and weights of VT (kind 'vt') or EE pairs; ids [P, 4]."""
    p0, p1, p2, p3 = (x[ids[:, c]] for c in range(4))
    if kind == "vt":
        dist, closest, bary = np_point_triangle(p0, p1, p2, p3)
        sep = p0 - closest
        weights = np.concatenate((np.ones((len(ids), 1)), -bary), axis=1)
    else:
        dist, s, t = np_segment_segment(p0, p1, p2, p3, edge_epsilon)
        sep = (p0 + s[:, None] * (p1 - p0)) - (p2 + t[:, None] * (p3 - p2))
        weights = np.stack((1 - s, s, t - 1, -t), axis=1)
    normal = sep / np.where(dist > 0, dist, 1.0)[:, None]
    return dist, normal, weights


def np_cloth_terms(x, current, kind, ids, radius, stiffness, friction, eps, edge_epsilon):
    """Cloth contact energy and friction work summed over pairs, and the frozen friction state."""
    dist, normal, weights = np_pair_geometry(x, kind, ids, edge_epsilon)
    value, load = np_contact(dist, radius, stiffness)
    load = np.where(dist > 0, load, 0.0)
    rel = np.einsum("pc,pcj->pj", weights, x[ids] - current[ids])
    tangent = rel - (rel * normal).sum(1)[:, None] * normal
    work = friction * load * np_psi(np.linalg.norm(tangent, axis=1), eps)
    return value.sum(), work.sum(), (friction * load, normal, weights)


def np_cloth_contact_only(y, kind, ids, radius, stiffness, edge_epsilon):
    dist, _n, _w = np_pair_geometry(y, kind, ids, edge_epsilon)
    return np_contact(dist, radius, stiffness)[0].sum()


def np_frozen_cloth_friction(frozen, y, current, ids, eps):
    load, normal, weights = frozen
    rel = np.einsum("pc,pcj->pj", weights, y[ids] - current[ids])
    tangent = rel - (rel * normal).sum(1)[:, None] * normal
    return (load * np_psi(np.linalg.norm(tangent, axis=1), eps)).sum()


def fd_gradient(energy, x, h):
    """Central finite difference of a scalar function of [N, 3] positions."""
    g = np.zeros_like(x)
    for i in range(x.shape[0]):
        for k in range(3):
            xp = x.copy()
            xm = x.copy()
            xp[i, k] += h
            xm[i, k] -= h
            g[i, k] = (energy(xp) - energy(xm)) / (2.0 * h)
    return g


def fd_separable(energy, x, h):
    """Central finite difference of a per-vertex energy (vertex i depends on x_i only)."""
    g = np.zeros_like(x)
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        g[:, k] = (energy(x + step) - energy(x - step)) / (2.0 * h)
    return g


def vertex_errors(got, want, floor=1e-5):
    """Per-vertex error ``|got - want| / (|want| + floor * max |want|)``, maximum over vertices."""
    norms = np.linalg.norm(want, axis=1)
    scale = max(norms.max(), 1e-30)
    return (np.linalg.norm(got - want, axis=1) / (norms + floor * scale)).max()


NOTES = {}
"""Detail line of each test, printed by ``main`` (the tests themselves return None, as pytest expects)."""


def reported(fn):
    """Store the detail string a test returns in ``NOTES`` and return None."""
    @functools.wraps(fn)
    def wrapper():
        NOTES[fn.__name__] = fn()
    return wrapper


def check(name, value, tol):
    assert value <= tol, f"{name}: error {value:.3g} above {tol:.3g}"
    return f"{name} {value:.1e}"


def relative(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


# ---------------------------------------------------------------------------------------------------------------------
# Launch helpers


def vec3(a):
    return wp.array(np.ascontiguousarray(a, dtype=np.float32), dtype=wp.vec3)


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def ints(a):
    a = np.ascontiguousarray(a, dtype=np.int32)
    return wp.array(a, dtype=wp.int32)


def make_colliders(specs):
    """Warp colliders from dicts, and the same dicts with every value rounded to float32."""
    rounded, structs = [], []
    for spec in specs:
        r = {key: (np.asarray(value, np.float32).astype(np.float64) if key != "kind" else value)
             for key, value in spec.items()}
        if r["kind"] == 1:
            n = np.asarray(spec["normal"], np.float64)
            r["normal"] = f32(n / np.linalg.norm(n))
            c = E.half_space(r["point"], r["normal"], contact_radius=r["contact_radius"], stiffness=r["stiffness"],
                             friction=r["friction"], linear=r["linear"], angular=r["angular"])
            r["growth"] = 0.0
        elif r["kind"] == 3:
            n = np.asarray(spec["normal"], np.float64)
            r["normal"] = f32(n / np.linalg.norm(n))
            c = E.cylinder(r["point"], r["normal"], r["radius"], contact_radius=r["contact_radius"],
                           stiffness=r["stiffness"], friction=r["friction"], linear=r["linear"],
                           angular=r["angular"], growth=r["growth"])
        else:
            c = E.sphere(r["point"], r["radius"], contact_radius=r["contact_radius"], stiffness=r["stiffness"],
                         friction=r["friction"], linear=r["linear"], angular=r["angular"], growth=r["growth"])
        for key in ("contact_radius", "stiffness", "friction", "radius", "growth"):
            if key in r:
                r[key] = float(r[key])
        rounded.append(r)
        structs.append(c)
    return rounded, structs


def new_partials():
    return wp.zeros((len(E.TERM_NAMES), 64), dtype=wp.float64)


def reduced(partials):
    """Term dict from energy partials, through the module's reduction kernel."""
    terms = wp.zeros(len(E.TERM_NAMES), dtype=wp.float64)
    wp.launch(E.reduce_terms, dim=len(E.TERM_NAMES), inputs=[partials, terms])
    values = terms.numpy()
    assert np.allclose(values, partials.numpy().sum(1), rtol=1e-12, atol=0.0)
    return dict(zip(E.TERM_NAMES, values))


def run_vertex_gradient(x, inertial, current, mass, gravity, colliders, collider_count, k=None, target=None):
    n = len(x)
    out = wp.zeros(n, dtype=wp.vec3)
    k = wp.empty(0, dtype=float) if k is None else wp.array(np.asarray(k, np.float32), dtype=float)
    target = wp.empty(0, dtype=wp.vec3) if target is None else vec3(target)
    cols = E.collider_array(colliders) if colliders else wp.empty(0, dtype=E.Collider)
    wp.launch(E.vertex_gradient, dim=n, inputs=[vec3(x), vec3(inertial), vec3(current),
              wp.array(np.asarray(mass, np.float32), dtype=float), DT, gravity, cols, collider_count, EPSILON,
              k, target, out])
    partials = new_partials()
    wp.launch(E.vertex_energy, dim=n, inputs=[vec3(x), vec3(inertial), vec3(current),
              wp.array(np.asarray(mass, np.float32), dtype=float), DT, gravity, cols, collider_count, EPSILON,
              k, target, partials])
    return out.numpy().astype(np.float64), reduced(partials)


def run_elasticity(model, x, mu, bulk, slope, bending_weight=None):
    weights = model.bending_weight if bending_weight is None else bending_weight
    weights_wp = wp.array(np.asarray(weights, np.float32), dtype=float)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    dim = max(model.face_count, model.hinge_count)
    xs = vec3(x)
    wp.launch(E.elasticity_gradient, dim=dim, inputs=[xs, model.faces_wp, model.dm_inverse_wp, model.area_wp,
              model.strap_wp, model.hinges_wp, weights_wp, mu, bulk, slope, out])
    partials = new_partials()
    wp.launch(E.elasticity_energy, dim=dim, inputs=[xs, model.faces_wp, model.dm_inverse_wp, model.area_wp,
              model.strap_wp, model.hinges_wp, weights_wp, mu, bulk, slope, partials])
    return out.numpy().astype(np.float64), reduced(partials)


class Pairs:
    """Pair lists in the broadphase layout."""

    def __init__(self, vt_vertex=(), vt_face=(), ee_first=(), ee_second=(), counts=None):
        self.vt_vertex = ints(vt_vertex)
        self.vt_face = ints(vt_face)
        self.ee_first = ints(ee_first)
        self.ee_second = ints(ee_second)
        counts = (len(vt_vertex), len(ee_first)) if counts is None else counts
        self.pair_counts = ints(counts)


def run_contacts(x, current, faces, edges, pairs, radius=CLOTH_RADIUS, stiffness=CLOTH_STIFFNESS,
                 friction=CLOTH_FRICTION, initial=None):
    n = len(x)
    out = wp.zeros(n, dtype=wp.vec3) if initial is None else vec3(initial)
    terms = new_partials()
    xs, cs = vec3(x), vec3(current)
    faces_wp = wp.array(np.asarray(faces, np.int32).reshape(-1, 3), dtype=wp.int32)
    edges_wp = wp.array(np.asarray(edges, np.int32).reshape(-1, 2), dtype=wp.int32)
    law = [radius, stiffness, friction, EPSILON]
    if pairs.vt_vertex.shape[0]:
        dim = pairs.vt_vertex.shape[0]
        wp.launch(E.contact_vt_gradient, dim=dim,
                  inputs=[xs, cs, faces_wp, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts, *law, dim, out])
        wp.launch(E.contact_vt_energy, dim=dim,
                  inputs=[xs, cs, faces_wp, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts, *law, dim, terms])
    if pairs.ee_first.shape[0]:
        dim = pairs.ee_first.shape[0]
        wp.launch(E.contact_ee_gradient, dim=dim,
                  inputs=[xs, cs, edges_wp, pairs.ee_first, pairs.ee_second, pairs.pair_counts, *law, EDGE_EPSILON,
                          dim, out])
        wp.launch(E.contact_ee_energy, dim=dim,
                  inputs=[xs, cs, edges_wp, pairs.ee_first, pairs.ee_second, pairs.pair_counts, *law, EDGE_EPSILON,
                          dim, terms])
    return out.numpy().astype(np.float64), reduced(terms)


def small_model(nx=6, ny=5, spacing=0.015, material=None):
    p, t = grid_mesh(nx, ny, spacing, origin=(-0.03, 0.1, -0.02))
    return ClothModel(p, t, material or Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003))


def lattice(index, spacing=0.05):
    """Centre of the ``index``-th isolated test case: a 4 x 4 x n lattice near the origin, so that float32
    coordinates stay small (|coordinate| < 0.2 m for 64 cases)."""
    return spacing * (np.array([index % 4, (index // 4) % 4, index // 16], dtype=np.float64) - 1.5)


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def check_membrane_case(model, x, name, tol=2e-3):
    mat = model.material
    x = f32(x)
    got, terms = run_elasticity(model, x, mat.tri_ke, mat.bulk, mat.slope, np.zeros(model.hinge_count))
    dm = model.dm_inverse.astype(np.float64)
    area = model.area.astype(np.float64)
    energy = lambda y: np_membrane(y, model.faces, dm, area, mat.tri_ke, mat.bulk, mat.slope).sum()  # noqa: E731
    want = fd_gradient(energy, x, 1e-7)
    err = vertex_errors(got, want)
    terr = relative(terms["membrane"], energy(x))
    check(f"{name} gradient", err, tol)
    check(f"{name} energy", terr, 1e-4)
    return err


# ---------------------------------------------------------------------------------------------------------------------
# Tests


@reported
def test_dm_inverse_convention():
    """F = [x_j - x_i, x_k - x_i] @ dm_inverse has orthonormal columns at rest (and on the device)."""
    model = small_model()
    rest = model.rest.astype(np.float64)
    f = np.stack((rest[model.faces[:, 1]] - rest[model.faces[:, 0]],
                  rest[model.faces[:, 2]] - rest[model.faces[:, 0]]), axis=2) @ model.dm_inverse.astype(np.float64)
    gram = np.einsum("tki,tkj->tij", f, f)
    err = np.abs(gram - np.eye(2)).max()
    back = model.dm_inverse_wp.numpy()
    assert np.array_equal(back, model.dm_inverse), "mat22 device layout differs from [T, 2, 2]"
    return check("F^T F - I", err, 1e-5)


@reported
def test_membrane_gradient():
    """Membrane gradient = FD of the numpy energy: random, compressed, stretched, nearly degenerate, collapsed."""
    rng = np.random.default_rng(1)
    model = small_model()
    rest = model.rest.astype(np.float64)
    h = 0.015
    details = []
    x = rest + rng.normal(0, 0.25 * h, rest.shape)
    details.append(check_membrane_case(model, x, "random"))
    centre = rest.mean(0)
    x = centre + (rest - centre) * [0.6, 1.0, 0.8] + rng.normal(0, 0.05 * h, rest.shape)
    details.append(check_membrane_case(model, x, "compressed"))
    x = centre + (rest - centre) * [1.5, 1.0, 1.2] + rng.normal(0, 0.05 * h, rest.shape)
    details.append(check_membrane_case(model, x, "stretched"))

    # Nearly degenerate: move the third vertex of a few faces close to the line of the other two.
    x = rest + rng.normal(0, 0.05 * h, rest.shape)
    js = []
    for face, offset in ((7, 2e-3), (24, 3e-4)):
        i, j, k = model.faces[face]
        line = x[j] - x[i]
        perp = np.cross(line, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        x[k] = x[i] + 0.4 * line + offset * h * perp + [0.0, 1e-4, 0.0]
    xf = f32(x)
    for face in (7, 24):
        i, j, k = model.faces[face]
        f = np.stack((xf[j] - xf[i], xf[k] - xf[i]), axis=1) @ model.dm_inverse[face].astype(np.float64)
        js.append(np.linalg.norm(np.cross(f[:, 0], f[:, 1])))
    assert max(js) < 0.05, js
    details.append(check_membrane_case(model, x, "nearly degenerate", tol=5e-3))

    # Collapsed: one triangle with all vertices on the x axis (det = 0 exactly, linear branch), one on a point.
    tri_rest = np.array([[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, 0.0, h]])
    single = ClothModel(tri_rest, [[0, 1, 2]], model.material)
    x = np.array([[0.0, 0.0, 0.0], [0.75 * h, 0.0, 0.0], [0.25 * h, 0.0, 0.0]])
    details.append(check_membrane_case(single, x, "collapsed (det = 0)"))
    got, terms = run_elasticity(single, np.zeros((3, 3)), 20.0, 60.0, model.material.slope, np.zeros(0))
    assert np.abs(got).max() == 0.0, got
    want = np_membrane(np.zeros((3, 3)), single.faces, single.dm_inverse.astype(np.float64),
                       single.area.astype(np.float64), 20.0, 60.0, model.material.slope).sum()
    check("point triangle energy", relative(terms["membrane"], want), 1e-5)
    return "max gradient error " + ", ".join(f"{d:.1e}" for d in details)


@reported
def test_bending_gradient():
    """Bending gradient = FD of the numpy energy on random deformations and sharp folds; known fold angles."""
    rng = np.random.default_rng(2)
    model = small_model(7, 5)
    rest = model.rest.astype(np.float64)
    h = 0.015
    errors = []
    cases = []
    cases.append(("random", rest + rng.normal(0, 0.3 * h, rest.shape)))
    for angle in (np.radians(150.0), np.radians(-170.0)):
        fold_x = rest[:, 0].min() + 3 * h
        x = rest.copy()
        side = x[:, 0] > fold_x + 1e-9
        rel = x[side] - [fold_x, rest[0, 1], 0.0]
        c, s = np.cos(angle), np.sin(angle)
        x[side] = np.stack((c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]), 1) \
            + [fold_x, rest[0, 1], 0.0]
        cases.append((f"fold {np.degrees(angle):.0f}", x + rng.normal(0, 0.02 * h, x.shape)))
    weights = model.bending_weight.astype(np.float64)
    for name, x in cases:
        x = f32(x)
        got, terms = run_elasticity(model, x, 0.0, 0.0, 0.0)
        energy = lambda y: np_bending(y, model.hinges, weights).sum()  # noqa: E731
        want = fd_gradient(energy, x, 1e-7)
        errors.append(vertex_errors(got, want))
        check(f"{name} gradient", errors[-1], 2e-3)
        check(f"{name} energy", relative(terms["bending"], energy(x)), 1e-4)

    # Known fold angles on one hinge: energy 0.5 w alpha^2.
    hinge_rest = np.array([[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.5 * h, 0.0, h], [0.5 * h, 0.0, -h]])
    single = ClothModel(hinge_rest, [[0, 1, 2], [1, 0, 3]], model.material)
    w = float(single.bending_weight[0])
    worst = 0.0
    for alpha in np.radians([0.0, 30.0, 90.0, 150.0, -120.0, 175.0]):
        x = hinge_rest.copy()
        x[3] = [0.5 * h, h * np.sin(alpha), -h * np.cos(alpha)]
        _got, terms = run_elasticity(single, x, 0.0, 0.0, 0.0)
        want = 0.5 * w * alpha ** 2
        worst = max(worst, abs(terms["bending"] - want) / max(want, 1e-12 * w))
    check("known fold angles", worst, 1e-5)
    return "max gradient error " + ", ".join(f"{e:.1e}" for e in errors) + f"; fold-angle energy {worst:.1e}"


@reported
def test_inertia_gravity_attachment():
    """Inertia, gravity and attachment gradients = FD; gravity alone is exactly (0, g m, 0)."""
    rng = np.random.default_rng(3)
    n = 40
    x = f32(rng.uniform(-0.3, 0.3, (n, 3)))
    inertial = f32(x + rng.normal(0, 2e-3, (n, 3)))
    current = f32(x + rng.normal(0, 2e-3, (n, 3)))
    mass = f32(rng.uniform(2e-5, 2e-4, n))
    k = f32(np.where(rng.random(n) < 0.5, rng.uniform(10.0, 1000.0, n), 0.0))
    target = f32(x + rng.normal(0, 5e-3, (n, 3)))

    got, terms = run_vertex_gradient(x, inertial, current, mass, GRAVITY, [], 0)
    per_vertex = lambda y: mass * ((y - inertial) ** 2).sum(1) / (2 * DT * DT) + GRAVITY * mass * y[:, 1]  # noqa
    want = fd_separable(per_vertex, x, 1e-6)
    e1 = check("inertia + gravity", vertex_errors(got, want), 1e-5)
    check("inertia energy", relative(terms["inertia"], (mass * ((x - inertial) ** 2).sum(1) / (2 * DT * DT)).sum()),
          1e-6)
    check("gravity energy", relative(terms["gravity"], (GRAVITY * mass * x[:, 1]).sum()), 1e-6)

    got, terms = run_vertex_gradient(x, inertial, current, mass, GRAVITY, [], 0, k, target)
    springs = lambda y: per_vertex(y) + 0.5 * k * ((y - target) ** 2).sum(1)  # noqa: E731
    want = fd_separable(springs, x, 1e-6)
    e2 = check("with attachment", vertex_errors(got, want), 1e-5)
    check("attachment energy", relative(terms["attachment"], (0.5 * k * ((x - target) ** 2).sum(1)).sum()), 1e-6)

    got, _ = run_vertex_gradient(x, x, current, mass, GRAVITY, [], 0)
    want = np.zeros((n, 3))
    want[:, 1] = GRAVITY * mass
    check("gravity only", np.abs(got - want).max() / (GRAVITY * mass.max()), 1e-6)
    return f"{e1}; {e2}"


def _collider_cases(rng):
    specs = [
        dict(kind=1, point=(0.0, -0.01, 0.0), normal=(0.1, 1.0, -0.2), radius=0.0, linear=(4e-4, 0.0, -3e-4),
             angular=(0.0, 0.02, 0.01), growth=0.0, contact_radius=0.002, stiffness=1000.0, friction=0.5),
        dict(kind=2, point=(0.3, 0.2, -0.1), normal=(0.0, 1.0, 0.0), radius=0.08, linear=(2e-4, -1e-4, 3e-4),
             angular=(0.01, -0.03, 0.02), growth=1e-4, contact_radius=0.003, stiffness=2000.0, friction=0.4),
    ]
    cols, structs = make_colliders(specs)
    xs, currents = [], []
    slips = np.array([0.0, 0.3, 0.9, 1.1, 5.0, 100.0]) * EPSILON
    for c, col in enumerate(cols):
        r = col["contact_radius"]
        for gap in np.array([1.5, 0.99, 0.7, 0.3, 0.0, -0.5, -5.0, -20.0]) * r:
            for s in slips:
                if col["kind"] == 1:
                    n = col["normal"]
                    tangent = np.cross(n, rng.normal(size=3))
                    tangent /= np.linalg.norm(tangent)
                    base = col["point"] + np.cross(n, rng.normal(0, 0.1, 3))
                    x = base + gap * n
                else:
                    n = rng.normal(size=3)
                    n /= np.linalg.norm(n)
                    tangent = np.cross(n, rng.normal(size=3))
                    tangent /= np.linalg.norm(tangent)
                    x = col["point"] + (col["radius"] + gap) * n
                xs.append(x)
                currents.append((s, tangent, rng.normal(0, 3 * EPSILON)))
        if col["kind"] == 2:  # deep inside the sphere, near the centre
            for depth in (0.5, 0.9):
                n = rng.normal(size=3)
                n /= np.linalg.norm(n)
                xs.append(col["point"] + (1 - depth) * col["radius"] * n)
                currents.append((2 * EPSILON, np.cross(n, [1.0, 0.0, 0.0]) / np.linalg.norm(np.cross(n, [1, 0, 0])),
                                 0.0))
    x = f32(np.array(xs))
    current = np.zeros_like(x)
    for i, (s, tangent, normal_part) in enumerate(currents):
        # Pick ``current`` so that the tangential slip at x is about s (normal motion is projected out).
        total_motion = np.zeros(3)
        for col in cols:
            d, n, motion = np_collider(col, x[i:i + 1])
            if d[0] < col["contact_radius"]:
                total_motion = motion[0]
                normal = n[0]
                tangent = tangent - tangent.dot(normal) * normal
                tangent /= np.linalg.norm(tangent)
                current[i] = x[i] - total_motion - s * tangent - normal_part * normal
                break
        else:
            current[i] = x[i] - rng.normal(0, EPSILON, 3)
    return cols, structs, x, f32(current)


@reported
def test_collider_contact_friction():
    """Half-space and sphere contact + friction = FD (outside, in the band, deep inside); sphere centre normal."""
    rng = np.random.default_rng(4)
    cols, structs, x, current = _collider_cases(rng)
    n = len(x)
    zeros = np.zeros(n)
    got, terms = run_vertex_gradient(x, x, current, zeros, 0.0, structs, len(structs))
    contact, work, frozen = np_body_terms(cols, x, current, EPSILON)
    exact = fd_separable(lambda y: np_body_contact_only(cols, y), x, 1e-9)
    lagged = fd_separable(lambda y: np_frozen_body_friction(frozen, y, current, EPSILON), x, 1e-9)
    want = exact + lagged
    err = check("contact + friction", vertex_errors(got, want), 2e-3)
    check("body contact energy", relative(terms["body_contact"], contact.sum()), 1e-4)
    check("body friction energy", relative(terms["body_friction"], work.sum()), 1e-3)
    active = np.linalg.norm(lagged, axis=1) > 0
    regimes = np.linalg.norm(lagged[active], axis=1)
    assert active.sum() > 20 and regimes.min() > 0, "friction cases missing"

    # Contact only (no friction) to check the normal part alone.
    got_c, _ = run_vertex_gradient(x, x, x, zeros, 0.0,
                                   make_colliders([{**c, "friction": 0.0} for c in cols])[1], len(cols))
    check("contact alone", vertex_errors(got_c, exact), 1e-3)

    # A collider count of 1 ignores the sphere; kind 0 does nothing.
    got_1, _ = run_vertex_gradient(x, x, current, zeros, 0.0, structs, 1)
    contact1, _w, frozen1 = np_body_terms(cols[:1], x, current, EPSILON)
    want_1 = (fd_separable(lambda y: np_body_contact_only(cols[:1], y), x, 1e-9)
              + fd_separable(lambda y: np_frozen_body_friction(frozen1, y, current, EPSILON), x, 1e-9))
    check("collider_count 1", vertex_errors(got_1, want_1), 2e-3)
    none = E.Collider()
    none.kind = 0
    got_0, _ = run_vertex_gradient(x, x, current, zeros, 0.0, [none, none], 2)
    assert np.abs(got_0).max() == 0.0

    # Vertex exactly at the sphere centre: normal (0, 1, 0), signed distance -R.
    sph = cols[1]
    xc = sph["point"][None, :].copy()
    cc = xc - [[1e-4, 0.0, 2e-5]]
    got, _ = run_vertex_gradient(xc, xc, cc, [0.0], 0.0, structs[1:], 1)
    _v, load = np_body_contact(-sph["radius"], sph["contact_radius"], sph["stiffness"])
    up = np.array([0.0, 1.0, 0.0])
    surface = xc[0] + sph["radius"] * up
    motion = sph["linear"] + np.cross(sph["angular"], surface - sph["point"]) + sph["growth"] * up
    rel = (xc[0] - cc[0]) - motion
    tangent = rel - rel.dot(up) * up
    s = np.linalg.norm(tangent)
    slope = 1.0 if s >= EPSILON else (s / EPSILON) * (2 - s / EPSILON)
    want = -load * up + sph["friction"] * load * slope * tangent / s
    check("sphere centre", np.linalg.norm(got[0] - want) / np.linalg.norm(want), 1e-5)

    # Inside a body the load stays at its value on the surface: 9 cm under a half-space it is 2 N (the cubic law
    # of the contact band would give 4232 N), and the energy grows linearly from there.
    flat = dict(kind=1, point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), radius=0.0, linear=(0.0, 0.0, 0.0),
                angular=(0.0, 0.0, 0.0), growth=0.0, contact_radius=0.002, stiffness=1000.0, friction=0.0)
    xd = np.array([[0.3, -0.09, -0.2], [0.3, 0.0, -0.2], [0.3, 0.001, -0.2]])
    got, terms = run_vertex_gradient(xd, xd, xd, np.zeros(3), 0.0, make_colliders([flat])[1], 1)
    loads = np.array([2.0, 2.0, 0.5])
    check("load inside a body", np.abs(got - np.outer(-loads, [0.0, 1.0, 0.0])).max() / 2.0, 1e-5)
    inside = 2.0 * 0.002 / 3.0 + 2.0 * 0.09
    check("energy inside a body", relative(terms["body_contact"], inside + 2.0 * 0.002 / 3.0 + 1000.0 * 0.001 ** 3 / 0.006),
          1e-5)
    return f"{err}; {active.sum()} vertices with friction, friction forces {regimes.min():.1e}..{regimes.max():.1e} N"


def _vt_cases(rng, distances=None, centre=(0.0, 0.0, 0.0),
              regions=("interior", "edge", "edge top", "corner", "corner top")):
    """Isolated (point, triangle) cases: interior, above an edge, beyond a corner, at several distances.

    ``centre`` moves the lattice of cases (default: near the origin, where float32 coordinates are fine).
    """
    r = CLOTH_RADIUS
    positions, kinds = [], []
    distances = np.array([0.02, 0.3, 0.6, 0.9, 0.99, 1.01, 1.5, 4.0]) * r if distances is None else distances
    for region in regions:
        for d in distances:
            origin = np.asarray(centre, dtype=np.float64) + lattice(len(kinds))
            while True:
                tri = rng.normal(0, 0.008, (3, 3)) + origin
                e = [tri[1] - tri[0], tri[2] - tri[1], tri[0] - tri[2]]
                lengths = [np.linalg.norm(v) for v in e]
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                if min(lengths) > 0.006 and np.linalg.norm(normal) > 0.3 * max(lengths) ** 2:
                    break
            normal /= np.linalg.norm(normal)
            if rng.random() < 0.5:
                normal = -normal
            if region == "interior":
                bary = rng.dirichlet((2.0, 2.0, 2.0)) * 0.7 + 0.1
                q = bary @ tri
                direction = normal
            elif region.startswith("edge"):
                i = rng.integers(3)
                a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
                q = a + rng.uniform(0.2, 0.8) * (b - a)
                out = np.cross(b - a, np.cross(c - a, b - a))
                out = -out / np.linalg.norm(out)  # in the plane, away from c
                phi = 0.0 if region == "edge top" else rng.uniform(0.3, 1.3)
                direction = np.cos(phi) * normal + np.sin(phi) * out
            else:
                i = rng.integers(3)
                a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
                q = a
                out = -((b - a) / np.linalg.norm(b - a) + (c - a) / np.linalg.norm(c - a))
                out /= np.linalg.norm(out)
                phi = 0.0 if region == "corner top" else rng.uniform(0.3, 1.4)
                direction = np.cos(phi) * normal + np.sin(phi) * out
            positions.extend([q + d * direction, *tri])
            kinds.append((region, d))
    x = f32(np.array(positions))
    count = len(kinds)
    faces = np.arange(4 * count).reshape(count, 4)[:, 1:]
    return x, faces, np.arange(count) * 4, np.arange(count), kinds


@reported
def test_vt_contact_friction():
    """VT contact + friction = FD; the closest point lies in the face, on an edge or at a corner."""
    rng = np.random.default_rng(5)
    x, faces, vt_vertex, vt_face, kinds = _vt_cases(rng)
    current = f32(x + rng.normal(0, 1.0, x.shape) * rng.choice([0.2, 1.0, 5.0], (len(x), 1)) * EPSILON)
    ids = np.concatenate((vt_vertex[:, None], faces[vt_face]), axis=1)
    dist, _n, bary = np_pair_geometry(x, "vt", ids, EDGE_EPSILON)
    for (region, d), dd, w in zip(kinds, dist, bary):
        assert abs(dd - d) < 1e-6, (region, d, dd)
        zero_weights = (np.abs(w[1:]) < (1e-4 if region.endswith("top") else 1e-7)).sum()
        assert zero_weights == {"interior": 0, "edge": 1, "edge top": 1, "corner": 2, "corner top": 2}[region], \
            (region, w)
    pairs = Pairs(vt_vertex, vt_face)
    got, terms = run_contacts(x, current, faces, np.zeros((0, 2)), pairs)
    value, work, frozen = np_cloth_terms(x, current, "vt", ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION,
                                         EPSILON, EDGE_EPSILON)
    exact = fd_gradient(lambda y: np_cloth_contact_only(y, "vt", ids, CLOTH_RADIUS, CLOTH_STIFFNESS,
                                                        EDGE_EPSILON), x, 1e-9)
    lagged = fd_gradient(lambda y: np_frozen_cloth_friction(frozen, y, current, ids, EPSILON), x, 1e-9)
    err = check("VT gradient", vertex_errors(got, exact + lagged), 2e-3)
    check("VT contact energy", relative(terms["cloth_contact"], value), 1e-4)
    check("VT friction energy", relative(terms["cloth_friction"], work), 1e-3)
    active = (dist < CLOTH_RADIUS).sum()
    return f"{err}; {len(kinds)} pairs, {active} inside the band"


def _ee_cases(rng, distances=None, centre=(0.0, 0.0, 0.0),
              regions=("cross", "tee", "ends", "near parallel", "short edge")):
    """Isolated edge pairs: crossing, endpoint-to-interior, endpoint-to-endpoint, near-parallel, short edge."""
    r = CLOTH_RADIUS
    distances = np.array([0.02, 0.3, 0.6, 0.9, 0.99, 1.01, 1.5, 4.0]) * r if distances is None else distances
    quads, kinds = [], []

    def unit(v):
        return v / np.linalg.norm(v)

    for region in regions:
        for d in distances:
            origin = np.asarray(centre, dtype=np.float64) + lattice(len(kinds))
            l1, l2 = rng.uniform(0.008, 0.02, 2)
            u = unit(rng.normal(size=3))
            if region == "cross":
                v = unit(rng.normal(size=3))
                n = unit(np.cross(u, v))
                alpha, beta = rng.uniform(0.15, 0.85, 2)
                a, b = origin - alpha * l1 * u, origin + (1 - alpha) * l1 * u
                c, dd = origin + d * n - beta * l2 * v, origin + d * n + (1 - beta) * l2 * v
            elif region == "tee":
                m = unit(np.cross(u, rng.normal(size=3)))
                v = unit(m + 0.6 * rng.normal(size=3))
                if v.dot(m) < 0.2:
                    v = unit(m + 0.3 * u)
                alpha = rng.uniform(0.2, 0.8)
                a, b = origin - alpha * l1 * u, origin + (1 - alpha) * l1 * u
                c = origin + d * m
                dd = c + l2 * v
            elif region == "ends":
                m = unit(rng.normal(size=3))
                u = unit(-m + 0.8 * unit(np.cross(m, rng.normal(size=3))))
                v = unit(-m + 0.8 * unit(np.cross(m, rng.normal(size=3))))
                b = origin
                a = b - l1 * u
                c = origin - d * m
                dd = c + l2 * v
            elif region == "near parallel":
                m = unit(np.cross(u, rng.normal(size=3)))
                v = unit(u + 0.02 * unit(np.cross(u, m)))
                a, b = origin - 0.5 * l1 * u, origin + 0.5 * l1 * u
                c, dd = origin + d * m - 0.4 * l2 * v, origin + d * m + 0.6 * l2 * v
            else:  # first edge shorter than sqrt(edge_epsilon): treated as its first endpoint
                v = unit(rng.normal(size=3))
                m = unit(np.cross(v, rng.normal(size=3)))
                c, dd = origin - 0.4 * l2 * v, origin + 0.6 * l2 * v
                a = origin + d * m
                b = a + 1e-3 * unit(rng.normal(size=3))
            quads.extend([a, b, c, dd])
            kinds.append((region, d))
    x = f32(np.array(quads))
    count = len(kinds)
    edges = np.arange(4 * count).reshape(-1, 2)
    return x, edges, 2 * np.arange(count), 2 * np.arange(count) + 1, kinds


@reported
def test_ee_contact_friction():
    """EE contact + friction = FD for crossing, tee, end-to-end, near-parallel and short-edge pairs."""
    rng = np.random.default_rng(6)
    x, edges, first, second, kinds = _ee_cases(rng)
    current = f32(x + rng.normal(0, 1.0, x.shape) * rng.choice([0.2, 1.0, 5.0], (len(x), 1)) * EPSILON)
    ids = np.concatenate((edges[first], edges[second]), axis=1)
    dist, _n, weights = np_pair_geometry(x, "ee", ids, EDGE_EPSILON)
    for (region, d), dd in zip(kinds, dist):
        if region != "short edge":
            assert abs(dd - d) < 2e-6, (region, d, dd)
    pairs = Pairs(ee_first=first, ee_second=second)
    got, terms = run_contacts(x, current, np.zeros((0, 3)), edges, pairs)
    value, work, frozen = np_cloth_terms(x, current, "ee", ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION,
                                         EPSILON, EDGE_EPSILON)
    exact = fd_gradient(lambda y: np_cloth_contact_only(y, "ee", ids, CLOTH_RADIUS, CLOTH_STIFFNESS,
                                                        EDGE_EPSILON), x, 1e-9)
    lagged = fd_gradient(lambda y: np_frozen_cloth_friction(frozen, y, current, ids, EPSILON), x, 1e-9)
    err = check("EE gradient", vertex_errors(got, exact + lagged), 3e-3)
    check("EE contact energy", relative(terms["cloth_contact"], value), 1e-4)
    check("EE friction energy", relative(terms["cloth_friction"], work), 1e-3)
    return f"{err}; {len(kinds)} pairs, {(dist < CLOTH_RADIUS).sum()} inside the band"


@reported
def test_ee_parallel():
    """Exactly parallel edges: the distance is right, and each edge's total force is the FD of a rigid shift."""
    rng = np.random.default_rng(7)
    quads, gaps = [], []
    for gap in np.array([0.1, 0.5, 0.9, 1.2]) * CLOTH_RADIUS:
        for shift in (0.25, 0.75, 1.25):  # overlapping, barely overlapping, disjoint along the axis
            length = 0.01
            a = lattice(len(gaps))
            b = a + [length, 0.0, 0.0]
            off = np.array([shift * length, gap * 0.6, gap * 0.8])
            quads.extend([a, b, a + off, b + off])
            gaps.append(np.hypot(max(shift - 1.0, 0.0) * length, gap))
    x = f32(np.array(quads))
    current = f32(x + rng.normal(0, 2 * EPSILON, x.shape))
    count = len(gaps)
    edges = np.arange(4 * count).reshape(-1, 2)
    first, second = 2 * np.arange(count), 2 * np.arange(count) + 1
    ids = np.concatenate((edges[first], edges[second]), axis=1)
    dist, _n, _w = np_pair_geometry(x, "ee", ids, EDGE_EPSILON)
    assert np.allclose(dist, gaps, atol=1e-8), (dist, gaps)
    got, terms = run_contacts(x, current, np.zeros((0, 3)), edges, Pairs(ee_first=first, ee_second=second))
    value, work, frozen = np_cloth_terms(x, current, "ee", ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION,
                                         EPSILON, EDGE_EPSILON)
    check("parallel contact energy", relative(terms["cloth_contact"], value), 1e-4)
    # Force on each edge as a whole: FD of a rigid translation of the edge (the contact part is differentiable
    # along it; friction is frozen at the kernel's own weights, which sum to 1 per edge).
    worst = 0.0
    h = 1e-9
    for p in range(count):
        for edge_slot in (0, 1):
            verts = ids[p, 2 * edge_slot:2 * edge_slot + 2]
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[verts, k] += h
                xm[verts, k] -= h
                fd = (np_cloth_contact_only(xp, "ee", ids[p:p + 1], CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON)
                      - np_cloth_contact_only(xm, "ee", ids[p:p + 1], CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON))
                fd /= 2 * h
                load, normal, weights = frozen[0][p], frozen[1][p], frozen[2][p]
                rel = np.einsum("c,cj->j", weights, x[ids[p]] - current[ids[p]])
                tangent = rel - rel.dot(normal) * normal
                s = np.linalg.norm(tangent)
                slope = 0.0 if s == 0 else (1.0 if s >= EPSILON else (s / EPSILON) * (2 - s / EPSILON))
                sign = 1.0 if edge_slot == 0 else -1.0
                fd += sign * load * slope * (tangent[k] / s if s > 0 else 0.0)
                total = got[verts, k].sum()
                scale = max(np.abs(got[ids[p]]).max(), 1e-12)
                worst = max(worst, abs(total - fd) / scale)
    check("rigid edge shifts", worst, 2e-3)
    return f"rigid-shift force error {worst:.1e}; {count} pairs"


@reported
def test_pair_lists_capacity_and_count():
    """Counts above the capacity read the capacity only; count 0 adds nothing; entries past the count are unread."""
    rng = np.random.default_rng(8)
    x, faces, vt_vertex, vt_face, _k = _vt_cases(rng)
    xe, edges, first, second, _ke = _ee_cases(rng)
    offset = len(x)
    xall = np.concatenate((x, xe))
    edges = edges + offset
    current = f32(xall + rng.normal(0, EPSILON, xall.shape))
    ids_vt = np.concatenate((vt_vertex[:, None], faces[vt_face]), axis=1)
    ids_ee = np.concatenate((edges[first], edges[second]), axis=1)

    def reference(nvt, nee):
        g = np.zeros_like(xall)
        for kind, ids, count in (("vt", ids_vt[:nvt], nvt), ("ee", ids_ee[:nee], nee)):
            if count == 0:
                continue
            _v, _w, frozen = np_cloth_terms(xall, current, kind, ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION,
                                            EPSILON, EDGE_EPSILON)
            g += fd_gradient(lambda y: np_cloth_contact_only(y, kind, ids, CLOTH_RADIUS, CLOTH_STIFFNESS,
                                                             EDGE_EPSILON), xall, 1e-9)
            g += fd_gradient(lambda y: np_frozen_cloth_friction(frozen, y, current, ids, EPSILON), xall, 1e-9)
        return g

    # Capacity 12 VT and 9 EE; the counts claim more (an overflowed list).
    cap_vt, cap_ee = 12, 9
    pairs = Pairs(vt_vertex[:cap_vt], vt_face[:cap_vt], first[:cap_ee], second[:cap_ee], counts=(1000, 2 ** 30))
    got, _ = run_contacts(xall, current, faces, edges, pairs)
    err = check("count > capacity", vertex_errors(got, reference(cap_vt, cap_ee)), 3e-3)

    # Count 0: nothing is added to the incoming gradient, even with garbage entries.
    garbage = np.full(cap_vt, 2 ** 30)
    base = rng.normal(0, 1.0, xall.shape)
    pairs = Pairs(garbage, garbage, garbage[:cap_ee], garbage[:cap_ee], counts=(0, 0))
    got, terms = run_contacts(xall, current, faces, edges, pairs, initial=base)
    assert np.array_equal(got, f32(base)), "count 0 changed the gradient"
    assert terms["cloth_contact"] == 0.0 and terms["cloth_friction"] == 0.0

    # Count below the capacity: the entries past the count are out-of-range garbage and must not be read.
    nvt, nee = 5, 4
    vv, vf, ef, es = (np.full(cap_vt, 2 ** 30) for _ in range(4))
    vv[:nvt], vf[:nvt] = vt_vertex[:nvt], vt_face[:nvt]
    ef[:nee], es[:nee] = first[:nee], second[:nee]
    pairs = Pairs(vv, vf, ef[:cap_ee], es[:cap_ee], counts=(nvt, nee))
    got, _ = run_contacts(xall, current, faces, edges, pairs)
    err2 = check("count < capacity", vertex_errors(got, reference(nvt, nee)), 3e-3)

    # A vertex exactly on a triangle corner (distance 0): no direction, no load, finite.
    xz = xall.copy()
    xz[vt_vertex[0]] = xz[faces[vt_face[0], 1]]
    got, terms = run_contacts(xz, current, faces, edges, Pairs([vt_vertex[0]], [vt_face[0]]))
    assert np.isfinite(got).all() and np.abs(got).max() == 0.0
    assert abs(terms["cloth_contact"] - CLOTH_STIFFNESS * CLOTH_RADIUS ** 2 / 3.0) < 1e-6
    return f"{err}; {err2}"


@reported
def test_rest_and_invariance():
    """Zero elastic gradient at rest (also moved rigidly); g(Rx + t) = R g(x) for a deformed state."""
    rng = np.random.default_rng(9)
    model = small_model(7, 6)
    mat = model.material
    rest = model.rest.astype(np.float64)
    deformed = rest + rng.normal(0, 0.004, rest.shape)
    g_def, _ = run_elasticity(model, deformed, mat.tri_ke, mat.bulk, mat.slope)
    scale = np.linalg.norm(g_def, axis=1).max()
    g_rest, terms = run_elasticity(model, rest, mat.tri_ke, mat.bulk, mat.slope)
    rest_err = np.abs(g_rest).max() / scale
    check("rest gradient", rest_err, 1e-5)
    assert abs(terms["membrane"]) < 1e-9 and abs(terms["bending"]) < 1e-12, terms

    rot = random_rotation(rng)
    shift = np.array([0.7, -0.3, 1.2])
    g_rest_moved, _ = run_elasticity(model, rest @ rot.T + shift, mat.tri_ke, mat.bulk, mat.slope)
    moved_err = np.abs(g_rest_moved).max() / scale
    check("moved rest gradient", moved_err, 1e-4)

    g_moved, _ = run_elasticity(model, f32(deformed) @ rot.T + shift, mat.tri_ke, mat.bulk, mat.slope)
    inv_err = np.linalg.norm(g_moved - f32(g_def) @ rot.T, axis=1).max() / scale
    check("rotation + translation", inv_err, 1e-3)
    g_shift, _ = run_elasticity(model, f32(deformed) + [0.25, 0.5, -0.125], mat.tri_ke, mat.bulk, mat.slope)
    tr_err = np.linalg.norm(g_shift - g_def, axis=1).max() / scale
    check("translation", tr_err, 1e-4)
    return (f"rest {rest_err:.1e}, moved rest {moved_err:.1e}, rotation {inv_err:.1e}, translation {tr_err:.1e} "
            f"(relative to max |g| of a deformed state)")


def _folded_sheet(rng):
    """A small sheet folded over itself (flap 1-4 mm above the base), noisy, with all close pairs (brute force)."""
    h = 0.015
    p, t = grid_mesh(8, 6, h, origin=(-0.06, 0.05, -0.04))
    model = ClothModel(p, t, Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003))
    x = model.rest.astype(np.float64).copy()
    fold_x = x[:, 0].min() + 3.5 * h
    side = x[:, 0] > fold_x
    rel = x[side] - [fold_x, 0.05, 0.0]
    angle = np.radians(176.0)
    c, s = np.cos(angle), np.sin(angle)
    x[side] = np.stack((c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]), 1) \
        + [fold_x, 0.05, 0.0]
    x += rng.normal(0, 2e-4, x.shape)
    x = f32(x)
    query = 0.006
    vt = [(v, f) for f, tri in enumerate(model.faces) for v in range(model.vertex_count) if v not in tri]
    vt = np.array(vt)
    d_vt, _c, _b = np_point_triangle(x[vt[:, 0]], *(x[model.faces[vt[:, 1], c]] for c in range(3)))
    vt = vt[d_vt < query]
    e = model.edges
    ee = np.array([(i, j) for i in range(len(e)) for j in range(i + 1, len(e)) if not set(e[i]) & set(e[j])])
    d_ee, _s, _t = np_segment_segment(x[e[ee[:, 0], 0]], x[e[ee[:, 0], 1]], x[e[ee[:, 1], 0]], x[e[ee[:, 1], 1]],
                                      EDGE_EPSILON)
    ee = ee[d_ee < query]
    return model, x, vt, ee, d_vt[d_vt < query], d_ee[d_ee < query]


@reported
def test_energy_class_total():
    """``Energy.gradient`` and ``Energy.terms`` with every term at once, on a folded sheet with its close pairs."""
    rng = np.random.default_rng(10)
    model, x, vt, ee, d_vt, d_ee = _folded_sheet(rng)
    n = model.vertex_count
    mat = model.material
    inertial = f32(x + rng.normal(0, 1e-3, x.shape))
    current = f32(x + rng.normal(0, 3 * EPSILON, x.shape))
    low = x[:, 1].min()
    specs = [dict(kind=1, point=(0.0, low - 0.001, 0.0), normal=(0.0, 1.0, 0.0), radius=0.0, linear=(1e-4, 0, 0),
                  angular=(0.0, 0.0, 0.0), growth=0.0, contact_radius=0.002, stiffness=1000.0, friction=0.65),
             dict(kind=2, point=(x[0, 0], x[0, 1] + 0.05 - 0.001, x[0, 2]), normal=(0.0, 1.0, 0.0), radius=0.05,
                  linear=(0.0, -2e-4, 0.0), angular=(0.0, 0.05, 0.0), growth=5e-5, contact_radius=0.002,
                  stiffness=1000.0, friction=0.4)]
    cols, structs = make_colliders(specs)
    k = np.zeros(n)
    k[[5, 17]] = [300.0, 800.0]
    target = f32(x + rng.normal(0, 4e-3, x.shape))
    energy = E.Energy(model, gravity=GRAVITY, friction_epsilon=FRICTION_EPSILON, cloth_radius=CLOTH_RADIUS,
                      cloth_stiffness=CLOTH_STIFFNESS, cloth_friction=CLOTH_FRICTION, edge_epsilon=EDGE_EPSILON)
    pairs = Pairs(vt[:, 0], vt[:, 1], ee[:, 0], ee[:, 1])
    out = wp.zeros(n, dtype=wp.vec3)
    colliders = E.collider_array(structs, capacity=4)
    args = (vec3(x), vec3(inertial), vec3(current), DT)
    kwargs = dict(pairs=pairs, colliders=colliders, attach_stiffness=wp.array(k.astype(np.float32), dtype=float),
                  attach_target=vec3(target))
    energy.gradient(*args, out, **kwargs)
    got = out.numpy().astype(np.float64)
    terms = energy.terms_dict(*args, **kwargs)

    mass = model.mass.astype(np.float64)
    dm = model.dm_inverse.astype(np.float64)
    area = model.area.astype(np.float64)
    weight = model.bending_weight.astype(np.float64)
    ids_vt = np.concatenate((vt[:, :1], model.faces[vt[:, 1]]), axis=1)
    ids_ee = np.concatenate((model.edges[ee[:, 0]], model.edges[ee[:, 1]]), axis=1)

    def exact(y):
        return {
            "inertia": (mass * ((y - inertial) ** 2).sum(1)).sum() / (2 * DT * DT),
            "gravity": (GRAVITY * mass * y[:, 1]).sum(),
            "membrane": np_membrane(y, model.faces, dm, area, mat.tri_ke, mat.bulk, mat.slope).sum(),
            "bending": np_bending(y, model.hinges, weight).sum(),
            "body_contact": np_body_contact_only(cols, y).sum(),
            "cloth_contact": (np_cloth_contact_only(y, "vt", ids_vt, CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON)
                              + np_cloth_contact_only(y, "ee", ids_ee, CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON)),
            "attachment": (0.5 * k * ((y - target) ** 2).sum(1)).sum(),
        }

    _c, body_work, body_frozen = np_body_terms(cols, x, current, EPSILON)
    _v1, vt_work, vt_frozen = np_cloth_terms(x, current, "vt", ids_vt, CLOTH_RADIUS, CLOTH_STIFFNESS,
                                             CLOTH_FRICTION, EPSILON, EDGE_EPSILON)
    _v2, ee_work, ee_frozen = np_cloth_terms(x, current, "ee", ids_ee, CLOTH_RADIUS, CLOTH_STIFFNESS,
                                             CLOTH_FRICTION, EPSILON, EDGE_EPSILON)

    def lagged(y):
        return (np_frozen_body_friction(body_frozen, y, current, EPSILON).sum()
                + np_frozen_cloth_friction(vt_frozen, y, current, ids_vt, EPSILON)
                + np_frozen_cloth_friction(ee_frozen, y, current, ids_ee, EPSILON))

    want = fd_gradient(lambda y: sum(exact(y).values()) + lagged(y), x, 1e-8)
    err = check("total gradient", vertex_errors(got, want), 3e-3)

    reference = exact(x)
    reference["body_friction"] = body_work.sum()
    reference["cloth_friction"] = vt_work + ee_work
    worst = 0.0
    for name in E.TERM_NAMES:
        if reference[name] == 0.0:
            assert terms[name] == 0.0, name
            continue
        worst = max(worst, relative(terms[name], reference[name]))
        check(f"term {name}", relative(terms[name], reference[name]), 1e-3)
    active_vt, active_ee = (d_vt < CLOTH_RADIUS).sum(), (d_ee < CLOTH_RADIUS).sum()
    assert active_vt > 0 and active_ee > 0 and reference["body_contact"] > 0 and reference["body_friction"] > 0
    return (f"{err}; terms max relative error {worst:.1e}; {len(vt)} VT ({active_vt} active), "
            f"{len(ee)} EE ({active_ee} active)")


# ---------------------------------------------------------------------------------------------------------------------
# Adversarial tests: large coordinates, graph replay with new data, non-finite input, thresholds and guards


FAR = np.array([2.85, 1.7, -2.9])
"""Near a corner of a 6 m sheet (coordinates up to 3 m), where the float32 spacing is 2.4e-7 m."""


def _contact_reference(x, current, kind, ids):
    """Contact + lagged friction gradient of a pair list: central FD of the float64 reference."""
    _v, _w, frozen = np_cloth_terms(x, current, kind, ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION, EPSILON,
                                    EDGE_EPSILON)
    exact = fd_gradient(lambda y: np_cloth_contact_only(y, kind, ids, CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON),
                        x, 1e-9)
    lagged = fd_gradient(lambda y: np_frozen_cloth_friction(frozen, y, current, ids, EPSILON), x, 1e-9)
    return exact + lagged


def _pair_errors(got, want, ids, gaps, small_tol, large_tol, name):
    """Checks each isolated pair: largest ``|got - want|`` over its four vertices divided by its largest reference
    force (float32 noise on a vertex of weight 1e-6 is not an error). Gaps up to 10 um get ``small_tol``: there the
    float32 floor is about 1e-7 * edge length / gap (two 1 cm vectors cancel down to the gap)."""
    diff = np.linalg.norm(got[ids] - want[ids], axis=2).max(1)
    errors = diff / np.maximum(np.linalg.norm(want[ids], axis=2).max(1), 1e-30)
    small = gaps <= 1e-5
    check(f"{name} gaps <= 10 um", errors[small].max(), small_tol)
    check(f"{name} gaps >= 100 um", errors[~small].max(), large_tol)
    return f"{name} {errors[small].max():.1e} (gaps <= 10 um), {errors[~small].max():.1e} (larger)"


def _worst_angle(g, w):
    """Largest angle (degrees) between the rows of two [P, 3] arrays of forces."""
    cosine = (g * w).sum(1) / np.maximum(np.linalg.norm(g, axis=1) * np.linalg.norm(w, axis=1), 1e-300)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())


@reported
def test_material_per_triangle():
    """A sheet whose triangles all have one factor is a sheet of the material that many times as stiff and heavy;
    with a patch of another material, the membrane's energy is the sum over its triangles, each with its own
    stiffness."""
    rng = np.random.default_rng(15)
    rest, faces = grid_mesh(9, 9, 0.03)
    x = f32(rest + rng.normal(0, 4e-3, rest.shape))
    inertial, current = f32(x + rng.normal(0, 1e-3, x.shape)), f32(x + rng.normal(0, 1e-3, x.shape))
    base = dict(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.003)
    count = len(faces)
    scaled = Material(density=0.6, tri_ke=1400.0, tri_ka=2800.0, edge_ke=0.003)
    factors = Material(**base, stiffness_factor=np.full(count, 7.0), weight_factor=np.full(count, 3.0))
    found = []
    for material in (scaled, factors):
        energy = E.Energy(ClothModel(rest, faces, material), gravity=GRAVITY)
        out = wp.zeros(len(rest), dtype=wp.vec3)
        energy.gradient(vec3(x), vec3(inertial), vec3(current), DT, out)
        found.append((out.numpy(), energy.terms(vec3(x), vec3(inertial), vec3(current), DT).numpy()))
    (g0, e0), (g1, e1) = found
    assert np.abs(g0 - g1).max() < 1e-5 * np.abs(g0).max() and np.allclose(e0, e1, rtol=1e-5)

    patch = np.where(np.arange(count) % 5 == 0, 12.0, 1.0)
    model = ClothModel(rest, faces, Material(**base, stiffness_factor=patch))
    terms = E.Energy(model, gravity=GRAVITY).terms_dict(vec3(x), vec3(inertial), vec3(current), DT)
    mat = model.material
    each = np_membrane(x.astype(np.float64), faces, model.dm_inverse.astype(np.float64), model.area.astype(np.float64),
                       mat.tri_ke, mat.bulk, mat.slope)
    assert abs(terms["membrane"] - (each * patch).sum()) < 1e-5 * terms["membrane"]
    return f"gradient within {np.abs(g0 - g1).max() / np.abs(g0).max():.1e} of the scaled material's"


@reported
def test_strap():
    """A webbing sewn along a direction of the rest shape: stretched evenly s times along it, a sheet pulls with
    ``k (s^2 - 1) s`` per unit width more than without it, whatever the direction; across it, or shorter than at rest,
    no more than without. The gradient is the energy's derivative."""
    k = 700.0
    rest, faces = grid_mesh(9, 9, 0.03)
    base = dict(density=0.2, tri_ke=200.0, tri_ka=400.0, edge_ke=0.0)
    area = 0.24 ** 2

    def energies(x, strap):
        energy = E.Energy(ClothModel(rest, faces, Material(**base, strap=strap)), gravity=0.0)
        out = wp.zeros(len(rest), dtype=wp.vec3)
        energy.gradient(vec3(x), vec3(x), vec3(x), DT, out)
        return energy.terms_dict(vec3(x), vec3(x), vec3(x), DT)["membrane"], out.numpy().astype(np.float64)

    for way in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, 0.8])):
        side = np.array([-way[2], 0.0, way[0]])
        strap = np.tile(k * way, (len(faces), 1))
        for stretch in (0.7, 1.0, 1.5, 4.0):
            for along, extra in ((way, 0.25 * k * area * max(stretch * stretch - 1.0, 0.0) ** 2), (side, 0.0)):
                x = f32(rest + (stretch - 1.0) * np.outer(rest @ along, along))
                (plain, g0), (sewn, g1) = energies(x, None), energies(x, strap)
                assert abs(sewn - plain - extra) < 1e-4 * (plain + extra) + 1e-7, (way, stretch, sewn - plain, extra)
                force = ((g1 - g0) * x).sum()  # the work of the webbing's pull per unit of a further even stretch
                wanted = k * area * max(stretch * stretch - 1.0, 0.0) * stretch * stretch * (extra > 0.0)
                assert abs(force - wanted) < 1e-3 * wanted + 1e-4 * np.abs(g0 * x).sum() + 1e-5, (way, stretch, force)

    rng = np.random.default_rng(16)
    strap = k * rng.normal(size=(len(faces), 3)) * [1.0, 0.0, 1.0]
    x = f32(1.6 * rest + rng.normal(0, 3e-3, rest.shape))
    step = rng.normal(0, 1.0, rest.shape)
    up, down = energies(f32(x + 1e-4 * step), strap)[0], energies(f32(x - 1e-4 * step), strap)[0]
    slope, found = (up - down) / 2e-4, (energies(x, strap)[1] * step).sum()
    assert abs(slope - found) < 2e-3 * abs(slope), (slope, found)
    return f"the gradient's slope within {abs(slope - found) / abs(slope):.1e} of the energy's"


@reported
def test_large_coordinates():
    """Near a corner of a 6 m sheet (|x| up to 3 m), every gradient matches the float64 reference.

    Contact gaps go down to 1 um: the separation must not be formed from absolute closest points, whose float32
    rounding (2.4e-7 m) would tilt the contact force by up to 16 degrees there. Also inertia with displacements of
    one float32 step and of 10 m, and both collider kinds.
    """
    rng = np.random.default_rng(12)
    r = CLOTH_RADIUS
    distances = np.array([1e-6, 1e-5, 1e-4, 0.5 * r, 0.9 * r, 0.99 * r])
    details = []

    # Force of each isolated pair on its first primitive (the vertex, or the whole first edge), small gaps only.
    x, faces, vt_vertex, vt_face, kinds = _vt_cases(rng, distances, FAR)
    assert np.abs(x).max() > 2.8
    current = f32(x + rng.normal(0, 1.0, x.shape) * EPSILON)
    ids = np.concatenate((vt_vertex[:, None], faces[vt_face]), axis=1)
    got, _ = run_contacts(x, current, faces, np.zeros((0, 2)), Pairs(vt_vertex, vt_face))
    want = _contact_reference(x, current, "vt", ids)
    gaps = np.array([d for _region, d in kinds])
    details.append(_pair_errors(got, want, ids, gaps, 1e-2, 1e-3, "VT"))
    tiny = ids[gaps <= 1e-5]
    vt_angle = check("VT force direction at gaps <= 10 um (deg)", _worst_angle(got[tiny[:, 0]], want[tiny[:, 0]]),
                     0.5)

    x, edges, first, second, kinds = _ee_cases(rng, distances, FAR, regions=("cross", "tee", "ends"))
    current = f32(x + rng.normal(0, 1.0, x.shape) * EPSILON)
    ids = np.concatenate((edges[first], edges[second]), axis=1)
    got, _ = run_contacts(x, current, np.zeros((0, 3)), edges, Pairs(ee_first=first, ee_second=second))
    want = _contact_reference(x, current, "ee", ids)
    gaps = np.array([d for _region, d in kinds])
    details.append(_pair_errors(got, want, ids, gaps, 1e-2, 1e-3, "EE"))
    tiny = ids[gaps <= 1e-5]
    ee_angle = check("EE force direction at gaps <= 10 um (deg)",
                     _worst_angle(got[tiny[:, 0]] + got[tiny[:, 1]], want[tiny[:, 0]] + want[tiny[:, 1]]), 0.5)

    # Membrane and bending on a patch at the corner of the sheet.
    p, t = grid_mesh(6, 5, 0.015, origin=FAR)
    model = ClothModel(p, t, Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003))
    rest = model.rest.astype(np.float64)
    deformed = rest + rng.normal(0, 0.003, rest.shape)
    details.append(f"membrane {check_membrane_case(model, deformed, 'far membrane'):.1e}")
    xd = f32(deformed)
    got, _ = run_elasticity(model, xd, 0.0, 0.0, 0.0)
    weights = model.bending_weight.astype(np.float64)
    want = fd_gradient(lambda y: np_bending(y, model.hinges, weights).sum(), xd, 1e-7)
    details.append(check("bending", vertex_errors(got, want), 2e-3))

    # Inertia: displacements of one float32 step (exact differences) and of 10 m; no gravity.
    n = 24
    xs = f32(FAR + rng.normal(0, 0.05, (n, 3)))
    mass = f32(rng.uniform(2e-5, 2e-4, n))
    for label, inertial in (("one-ulp", np.nextafter(xs.astype(np.float32), np.float32(np.inf)).astype(np.float64)),
                            ("10 m", f32(xs + rng.normal(0, 10.0, (n, 3))))):
        assert (inertial != xs).all()
        got, terms = run_vertex_gradient(xs, inertial, xs, mass, 0.0, [], 0)
        want = mass[:, None] * (xs - inertial) / (DT * DT)
        details.append(check(f"inertia {label}", vertex_errors(got, want, floor=0.0), 1e-6))
        energy = (mass * ((xs - inertial) ** 2).sum(1)).sum() / (2 * DT * DT)
        # dt is a float32 kernel argument: float32(1/300)^2 alone is 5e-8 away from the float64 value.
        check(f"inertia energy {label}", relative(terms["inertia"], energy), 1e-6)

    # Colliders: a tilted plane through the corner and a sphere centred there.
    normal = np.array([0.1, 1.0, -0.2]) / np.linalg.norm([0.1, 1.0, -0.2])
    specs = [dict(kind=1, point=FAR, normal=normal, radius=0.0, linear=(3e-4, 0.0, -2e-4), angular=(0.0, 0.02, 0.0),
                  growth=0.0, contact_radius=0.002, stiffness=1000.0, friction=0.5),
             dict(kind=2, point=FAR + [0.0, -0.4, 0.0], normal=(0.0, 1.0, 0.0), radius=0.3, linear=(1e-4, 2e-4, 0.0),
                  angular=(0.02, 0.0, 0.01), growth=1e-4, contact_radius=0.003, stiffness=2000.0, friction=0.4)]
    cols, structs = make_colliders(specs)
    points = []
    for col in cols:
        for gap in (1e-6, 1e-4, 0.5e-3, 0.99e-3, -0.01):
            direction = rng.normal(size=3)
            if col["kind"] == 1:
                points.append(col["point"] + np.cross(col["normal"], direction) * 0.05 + gap * col["normal"])
            else:
                direction /= np.linalg.norm(direction)
                points.append(col["point"] + (col["radius"] + gap) * direction)
    xc = f32(np.array(points))
    cc = f32(xc - rng.normal(0, 2 * EPSILON, xc.shape))
    got, _ = run_vertex_gradient(xc, xc, cc, np.zeros(len(xc)), 0.0, structs, len(structs))
    _c, _w, frozen = np_body_terms(cols, xc, cc, EPSILON)
    want = (fd_separable(lambda y: np_body_contact_only(cols, y), xc, 1e-9)
            + fd_separable(lambda y: np_frozen_body_friction(frozen, y, cc, EPSILON), xc, 1e-9))
    details.append(check("colliders", vertex_errors(got, want), 1e-3))
    return "; ".join(details) + f"; {vt_angle}; {ee_angle}"


@reported
def test_membrane_energy_small_strain():
    """The membrane diagnostic equals the float64 numpy energy at strains of 1e-4 to 1e-2 (float32 ``|F|^2 - 2J``
    cancels: 30 % off at 1e-4)."""
    rng = np.random.default_rng(15)
    p, t = grid_mesh(21, 21, 0.015, origin=FAR)
    model = ClothModel(p, t, Material())
    mat = model.material
    rest = model.rest.astype(np.float64)
    centre = rest.mean(0)
    worst = 0.0
    for strain in (1e-4, 1e-3, 1e-2):
        x = f32(centre + (rest - centre) * [1 + strain, 1.0, 1 - 0.5 * strain]
                + rng.normal(0, 0.1 * strain * 0.015, rest.shape))
        _g, terms = run_elasticity(model, x, mat.tri_ke, mat.bulk, mat.slope)
        want = np_membrane(x, model.faces, model.dm_inverse.astype(np.float64), model.area.astype(np.float64),
                           mat.tri_ke, mat.bulk, mat.slope).sum()
        worst = max(worst, relative(terms["membrane"], want))
        check(f"strain {strain:.0e}", relative(terms["membrane"], want), 1e-5)
    return f"membrane term relative error {worst:.1e} (strains 1e-4..1e-2, coordinates near 3 m)"


@reported
def test_graph_capture_replay():
    """``Energy.gradient`` and ``Energy.terms`` captured once, then replayed with new positions, colliders,
    attachments, pair lists and counts (including 0 and above the capacity)."""
    rng = np.random.default_rng(13)
    model, x, vt, ee, _d_vt, _d_ee = _folded_sheet(rng)
    n = model.vertex_count
    device = wp.get_device()
    settings = dict(gravity=GRAVITY, friction_epsilon=FRICTION_EPSILON, cloth_radius=CLOTH_RADIUS,
                    cloth_stiffness=CLOTH_STIFFNESS, cloth_friction=CLOTH_FRICTION, edge_epsilon=EDGE_EPSILON)
    energy = E.Energy(model, **settings)
    fresh = E.Energy(model, **settings)
    cap_vt, cap_ee = len(vt) + 37, len(ee) + 53

    def padded(values, capacity):
        out = np.full(capacity, 2 ** 30, dtype=np.int64)
        out[:len(values)] = values
        return out

    pairs = Pairs(padded(vt[:, 0], cap_vt), padded(vt[:, 1], cap_vt), padded(ee[:, 0], cap_ee),
                  padded(ee[:, 1], cap_ee), counts=(len(vt), len(ee)))
    xs, inertial, current = vec3(x), vec3(x), vec3(x)
    colliders = E.collider_array([], capacity=3)
    k = wp.zeros(n, dtype=float)
    target = wp.zeros(n, dtype=wp.vec3)
    out = wp.zeros(n, dtype=wp.vec3)
    kwargs = dict(pairs=pairs, colliders=colliders, attach_stiffness=k, attach_target=target)
    energy.gradient(xs, inertial, current, DT, out, **kwargs)
    energy.terms(xs, inertial, current, DT, **kwargs)
    with wp.ScopedCapture(device) as capture:
        energy.gradient(xs, inertial, current, DT, out, **kwargs)
        energy.terms(xs, inertial, current, DT, **kwargs)

    def replay():
        out.fill_(1.0e30)
        energy.term_values.fill_(1.0e30)
        wp.capture_launch(capture.graph)
        return out.numpy().astype(np.float64), energy.term_values.numpy()

    def eager(y, eager_pairs):
        result = wp.zeros(n, dtype=wp.vec3)
        args = (vec3(y), vec3(y_inertial), vec3(y_current), DT)
        extra = dict(pairs=eager_pairs, colliders=E.collider_array(structs, capacity=3),
                     attach_stiffness=wp.array(k_new.astype(np.float32), dtype=float), attach_target=vec3(t_new))
        fresh.gradient(*args, result, **extra)
        return result.numpy().astype(np.float64), fresh.terms(*args, **extra).numpy()

    # 1. New positions, colliders, attachments and half of the VT pairs, in a new order.
    y = f32(x + rng.normal(0, 3e-4, x.shape))
    y_inertial = f32(y + rng.normal(0, 1e-3, x.shape))
    y_current = f32(y + rng.normal(0, 3 * EPSILON, x.shape))
    specs = [dict(kind=1, point=(0.0, y[:, 1].min() + 0.0005, 0.0), normal=(0.1, 1.0, 0.0), radius=0.0,
                  linear=(1e-4, 0.0, 0.0), angular=(0.0, 0.0, 0.0), growth=0.0, contact_radius=0.002,
                  stiffness=1000.0, friction=0.6),
             dict(kind=2, point=(y[3, 0], y[3, 1] - 0.0495, y[3, 2]), normal=(0.0, 1.0, 0.0), radius=0.05,
                  linear=(0.0, -1e-4, 0.0), angular=(0.0, 0.05, 0.0), growth=0.0, contact_radius=0.002,
                  stiffness=1000.0, friction=0.3)]
    cols, structs = make_colliders(specs)
    k_new = np.zeros(n)
    k_new[[4, 9, 30]] = [200.0, 500.0, 900.0]
    t_new = f32(y + rng.normal(0, 2e-3, x.shape))
    keep = rng.permutation(len(vt))[:len(vt) // 2]
    wp.copy(xs, vec3(y))
    wp.copy(inertial, vec3(y_inertial))
    wp.copy(current, vec3(y_current))
    wp.copy(colliders, E.collider_array(structs, capacity=3))
    wp.copy(k, wp.array(k_new.astype(np.float32), dtype=float))
    wp.copy(target, vec3(t_new))
    wp.copy(pairs.vt_vertex, ints(padded(vt[keep, 0], cap_vt)))
    wp.copy(pairs.vt_face, ints(padded(vt[keep, 1], cap_vt)))
    wp.copy(pairs.pair_counts, ints([len(keep), len(ee)]))
    got, terms = replay()
    want, want_terms = eager(y, Pairs(vt[keep, 0], vt[keep, 1], ee[:, 0], ee[:, 1]))
    scale = np.abs(want).max()
    e1 = check("new data", np.abs(got - want).max() / scale, 1e-5)
    check("new data terms", np.abs(terms - want_terms).max() / np.abs(want_terms).max(), 1e-9)

    # The same replay against the numpy reference: contact, both collider kinds, attachments.
    ids_vt = np.concatenate((vt[keep, :1], model.faces[vt[keep, 1]]), axis=1)
    ids_ee = np.concatenate((model.edges[ee[:, 0]], model.edges[ee[:, 1]]), axis=1)
    mass = model.mass.astype(np.float64)
    _c, _w, body_frozen = np_body_terms(cols, y, y_current, EPSILON)
    frozen = [np_cloth_terms(y, y_current, kind, ids, CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION, EPSILON,
                             EDGE_EPSILON)[2] for kind, ids in (("vt", ids_vt), ("ee", ids_ee))]

    def total(z):
        return ((mass * ((z - y_inertial) ** 2).sum(1)).sum() / (2 * DT * DT) + (GRAVITY * mass * z[:, 1]).sum()
                + np_membrane(z, model.faces, model.dm_inverse.astype(np.float64), model.area.astype(np.float64),
                              model.material.tri_ke, model.material.bulk, model.material.slope).sum()
                + np_bending(z, model.hinges, model.bending_weight.astype(np.float64)).sum()
                + np_body_contact_only(cols, z).sum() + np_frozen_body_friction(body_frozen, z, y_current,
                                                                                 EPSILON).sum()
                + np_cloth_contact_only(z, "vt", ids_vt, CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON)
                + np_cloth_contact_only(z, "ee", ids_ee, CLOTH_RADIUS, CLOTH_STIFFNESS, EDGE_EPSILON)
                + np_frozen_cloth_friction(frozen[0], z, y_current, ids_vt, EPSILON)
                + np_frozen_cloth_friction(frozen[1], z, y_current, ids_ee, EPSILON)
                + (0.5 * k_new * ((z - t_new) ** 2).sum(1)).sum())

    reference = fd_gradient(total, y, 1e-8)
    e2 = check("new data vs numpy", vertex_errors(got, reference), 3e-3)

    # 2. Counts (0, 0) with garbage everywhere in the lists: no cloth contact at all.
    wp.copy(pairs.vt_vertex, ints(np.full(cap_vt, 2 ** 30)))
    wp.copy(pairs.ee_first, ints(np.full(cap_ee, 2 ** 30)))
    wp.copy(pairs.pair_counts, ints([0, 0]))
    got, terms = replay()
    want, want_terms = eager(y, None)
    check("counts 0", np.abs(got - want).max() / scale, 1e-5)
    assert terms[6] == 0.0 and terms[7] == 0.0, terms

    # 3. Counts above the capacity with full lists: the same as count = capacity.
    full_vt = np.resize(vt, (cap_vt, 2))
    full_ee = np.resize(ee, (cap_ee, 2))
    for array, values in ((pairs.vt_vertex, full_vt[:, 0]), (pairs.vt_face, full_vt[:, 1]),
                          (pairs.ee_first, full_ee[:, 0]), (pairs.ee_second, full_ee[:, 1])):
        wp.copy(array, ints(values))
    wp.copy(pairs.pair_counts, ints([2 ** 31 - 1, 2 ** 31 - 1]))
    got, terms = replay()
    want, want_terms = eager(y, Pairs(full_vt[:, 0], full_vt[:, 1], full_ee[:, 0], full_ee[:, 1]))
    e3 = check("counts above capacity", np.abs(got - want).max() / scale, 1e-5)
    check("counts above capacity terms", np.abs(terms - want_terms).max() / np.abs(want_terms).max(), 1e-9)
    return f"{e1}; {e2}; {e3}"


@reported
def test_non_finite_input():
    """A NaN or infinite vertex does not crash, shows in the diagnostics, and leaves the gradient of every vertex
    that shares no face, hinge or pair with it unchanged."""
    rng = np.random.default_rng(14)
    model, x, vt, ee, _d_vt, _d_ee = _folded_sheet(rng)
    n = model.vertex_count
    energy = E.Energy(model, gravity=GRAVITY, friction_epsilon=FRICTION_EPSILON, cloth_radius=CLOTH_RADIUS,
                      cloth_stiffness=CLOTH_STIFFNESS, cloth_friction=CLOTH_FRICTION, edge_epsilon=EDGE_EPSILON)
    pairs = Pairs(vt[:, 0], vt[:, 1], ee[:, 0], ee[:, 1])
    colliders = E.collider_array([E.half_space((0.0, x[:, 1].min() - 0.001, 0.0), (0.0, 1.0, 0.0)),
                                  E.sphere(x[7] + [0.0, -0.0505, 0.0], 0.05)])
    inertial = vec3(x + rng.normal(0, 1e-3, x.shape))
    current = vec3(x + rng.normal(0, 3 * EPSILON, x.shape))
    out = wp.zeros(n, dtype=wp.vec3)
    kwargs = dict(pairs=pairs, colliders=colliders)
    clean = energy.gradient(vec3(x), inertial, current, DT, out, **kwargs).numpy().astype(np.float64)
    scale = np.abs(clean).max()
    ids_vt = np.concatenate((vt[:, :1], model.faces[vt[:, 1]]), axis=1)
    ids_ee = np.concatenate((model.edges[ee[:, 0]], model.edges[ee[:, 1]]), axis=1)
    bad = int(vt[0, 0])
    touched = {bad}
    for rows in (model.faces, model.hinges, ids_vt, ids_ee):
        for row in rows[(rows == bad).any(1)]:
            touched.update(int(v) for v in row)
    far = np.setdiff1d(np.arange(n), sorted(touched))
    assert len(far) > n // 3
    for value in (np.nan, np.inf, -np.inf, 1.0e30):
        y = x.copy()
        y[bad] = value
        got = energy.gradient(vec3(y), inertial, current, DT, out, **kwargs).numpy().astype(np.float64)
        terms = energy.terms_dict(vec3(y), inertial, current, DT, **kwargs)
        assert np.isfinite(got[far]).all(), value
        assert np.abs(got[far] - clean[far]).max() <= 1e-5 * scale, value
        assert not np.isfinite(terms["total"]) or terms["total"] > 1e40, (value, terms)
    return f"NaN, +-inf and 1e30 at vertex {bad}: {len(far)} of {n} untouched vertices unchanged"


@wp.kernel
def _friction_probe(relative: wp.array(dtype=wp.vec3), normal: wp.vec3, load: float, epsilon: float,
                    values: wp.array(dtype=float), gradients: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    value, gradient = E.friction_work(relative[i], normal, load, epsilon)
    values[i] = value
    gradients[i] = gradient


@reported
def test_thresholds_and_guards():
    """Values at the thresholds (band edge, friction epsilon, zero distance) and the guards of the launches."""
    r = np.float32(CLOTH_RADIUS)
    # Band edge: a point at exactly d = r above a triangle (exact float32 geometry), just outside, just inside.
    tri = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.01]])
    for d, bound in ((float(r), 1e-9), (float(r) * (1 + 1e-5), 0.0)):
        x = f32(np.vstack(([0.002, d, 0.003], tri)))
        got, terms = run_contacts(x, x, [[1, 2, 3]], np.zeros((0, 2)), Pairs([0], [0]))
        assert np.abs(got).max() <= bound and terms["cloth_contact"] <= 1e-15, (d, got, terms)
    x = f32(np.vstack(([0.002, 0.999 * float(r), 0.003], tri)))
    got, _ = run_contacts(x, x, [[1, 2, 3]], np.zeros((0, 2)), Pairs([0], [0]))
    load = np_contact(x[0, 1], float(r), CLOTH_STIFFNESS)[1]
    check("load at 0.999 r", relative(-got[0, 1], load), 1e-3)

    # Friction exactly at the smoothing length (both branches meet: value 2/3 load eps, slope load).
    eps, load = 2.0 ** -15, 3.0
    slips = np.array([eps * (1 - 2.0 ** -20), eps, eps * (1 + 2.0 ** -20)])
    rel = np.stack((slips, np.full(3, 0.7), np.zeros(3)), axis=1)
    values = wp.zeros(3, dtype=float)
    grads = wp.zeros(3, dtype=wp.vec3)
    wp.launch(_friction_probe, dim=3, inputs=[vec3(rel), wp.vec3(0.0, 1.0, 0.0), load, eps, values, grads])
    v, g = values.numpy().astype(np.float64), grads.numpy().astype(np.float64)
    check("friction value at eps", np.abs(v / (2.0 / 3.0 * load * eps) - 1).max(), 1e-5)
    check("friction slope at eps", np.abs(g - [load, 0.0, 0.0]).max() / load, 1e-5)

    # Two edges crossing at a point (distance 0, exact in binary): no direction, so no load; energy k r^2 / 3.
    q = 2.0 ** -6
    x = f32([[-q, 0.0, 0.0], [q, 0.0, 0.0], [0.0, 0.0, -q], [0.0, 0.0, q]])
    got, terms = run_contacts(x, x, np.zeros((0, 3)), [[0, 1], [2, 3]], Pairs(ee_first=[0], ee_second=[1]))
    assert np.abs(got).max() == 0.0 and abs(terms["cloth_contact"] - CLOTH_STIFFNESS * CLOTH_RADIUS ** 2 / 3) < 1e-9

    # Colliders: contact radius 0 is ignored (no division by zero); a count above the array length is clamped.
    xs = f32([[0.0, 0.0005, 0.0], [0.1, -0.01, 0.0]])
    flat = [dict(kind=1, point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), radius=0.0, linear=(0.0, 0.0, 0.0),
                 angular=(0.0, 0.0, 0.0), growth=0.0, contact_radius=0.0, stiffness=1000.0, friction=0.5)]
    got, terms = run_vertex_gradient(xs, xs, xs, [0.0, 0.0], 0.0, make_colliders(flat)[1], 1)
    assert np.abs(got).max() == 0.0 and terms["body_contact"] == 0.0
    flat[0]["contact_radius"] = 0.002
    structs = make_colliders(flat)[1]
    once, _ = run_vertex_gradient(xs, xs, xs, [0.0, 0.0], 0.0, structs, 1)
    clamped, _ = run_vertex_gradient(xs, xs, xs, [0.0, 0.0], 0.0, structs, 1000)
    assert np.array_equal(once, clamped) and np.abs(once).max() > 0

    # A contact kernel launched over more threads than the capacity, with a huge count, reads only the capacity:
    # the lists are views of longer arrays whose tail holds valid pairs that must not be read.
    rng = np.random.default_rng(16)
    x, faces, vt_vertex, vt_face, _k = _vt_cases(rng)
    capacity = 9
    full_vertex, full_face = ints(vt_vertex), ints(vt_face)
    view = Pairs(counts=(2 ** 30, 0))
    view.vt_vertex, view.vt_face = full_vertex[:capacity], full_face[:capacity]
    law = [CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION, EPSILON]
    faces_wp = wp.array(np.asarray(faces, np.int32), dtype=wp.int32)
    results = []
    for dim in (capacity, 3 * capacity):
        out = wp.zeros(len(x), dtype=wp.vec3)
        wp.launch(E.contact_vt_gradient, dim=dim, inputs=[vec3(x), vec3(x), faces_wp, view.vt_vertex, view.vt_face,
                                                           view.pair_counts, *law, dim, out])
        results.append(out.numpy())
    reference = run_contacts(x, x, faces, np.zeros((0, 2)), Pairs(vt_vertex[:capacity], vt_face[:capacity]))[0]
    tail = run_contacts(x, x, faces, np.zeros((0, 2)), Pairs(vt_vertex[capacity:], vt_face[capacity:]))[0]
    assert np.abs(tail).max() > 0, "the tail must carry forces for this check to mean anything"
    assert np.array_equal(results[0], results[1])
    check("over-launch reads the capacity only", vertex_errors(results[1].astype(np.float64), reference), 1e-6)
    return "band edge, friction epsilon, zero distance, collider guards, launch past the capacity"


def replay_ms(call, device, replays=200):
    """Milliseconds per replay of a CUDA graph capturing ``call()``, from CUDA events."""
    call()
    wp.synchronize_device(device)
    with wp.ScopedCapture(device) as capture:
        call()
    for _ in range(20):
        wp.capture_launch(capture.graph)
    start = wp.Event(device, enable_timing=True)
    end = wp.Event(device, enable_timing=True)
    wp.record_event(start)
    for _ in range(replays):
        wp.capture_launch(capture.graph)
    wp.record_event(end)
    return wp.get_event_elapsed_time(start, end) / replays


@reported
def test_timing_gradient_401():
    """TIMING RUN: one full gradient at 401 x 401 (no pairs), replayed from a CUDA graph."""
    device = wp.get_device()
    p, t = grid_mesh(401, 401, 0.015, origin=(-3.0, 2.2, -3.0))
    model = ClothModel(p, t, Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=0.0044), device=device)
    rng = np.random.default_rng(11)
    x = vec3(model.rest + rng.normal(0, 1e-3, model.rest.shape).astype(np.float32))
    inertial = vec3(model.rest)
    current = vec3(model.rest)
    colliders = E.collider_array([E.sphere((0.0, 1.5, 0.0), 0.5, friction=0.4),
                                  E.half_space((0.0, 0.001, 0.0), (0.0, 1.0, 0.0), friction=0.65)], capacity=4)
    energy = E.Energy(model)
    out = wp.zeros(model.vertex_count, dtype=wp.vec3)
    empty = Pairs(np.zeros(1 << 21), np.zeros(1 << 21), np.zeros(1 << 22), np.zeros(1 << 22), counts=(0, 0))
    results = []
    for label, pairs in (("no contact launches", None), ("empty pair lists 2M VT + 4M EE", empty)):
        ms = replay_ms(lambda: energy.gradient(x, inertial, current, DT, out, pairs=pairs, colliders=colliders),
                       device)
        results.append(f"{label} {ms:.3f} ms")
    ms = replay_ms(lambda: energy.terms(x, inertial, current, DT, colliders=colliders), device, replays=20)
    results.append(f"energy terms {ms:.3f} ms")
    assert np.isfinite(out.numpy()).all()
    return "TIMING full gradient 401x401 (160,801 vertices, 320,000 faces, 479,200 hinges, 2 colliders): " \
        + "; ".join(results)


# ---------------------------------------------------------------------------------------------------------------------
# Optional benchmark (``--bench``): contact kernels on realistic pair lists, with and without the release's
# bounding-sphere pre-cull (``build_primitive_spheres``, adapted from nedo/energy/kernels.py for the comparison).


@wp.kernel
def _bench_primitive_spheres(x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
                             edges: wp.array2d(dtype=wp.int32),
                             face_spheres: wp.array(dtype=wp.vec4), edge_spheres: wp.array(dtype=wp.vec4)):
    idx = wp.tid()
    if idx < face_spheres.shape[0]:
        a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        center = 0.5 * (lo + hi)
        r = wp.max(wp.length(a - center), wp.max(wp.length(b - center), wp.length(c - center)))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        face_spheres[idx] = wp.vec4(center[0], center[1], center[2], r + 1.0e-5 * mag)
    if idx < edge_spheres.shape[0]:
        ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
        ec = 0.5 * (ea + eb)
        emag = wp.max(1.0, wp.max(wp.max(wp.abs(ea)), wp.max(wp.abs(eb))))
        edge_spheres[idx] = wp.vec4(ec[0], ec[1], ec[2], 0.5 * wp.length(eb - ea) + 1.0e-5 * emag)


@wp.kernel
def _bench_vt_precull(x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
                      faces: wp.array2d(dtype=wp.int32), face_spheres: wp.array(dtype=wp.vec4),
                      vt_vertex: wp.array(dtype=wp.int32), vt_face: wp.array(dtype=wp.int32),
                      pair_counts: wp.array(dtype=wp.int32), radius: float, stiffness: float, friction: float,
                      epsilon: float, gradient: wp.array(dtype=wp.vec3)):
    pair = wp.tid()
    if pair >= wp.min(pair_counts[0], vt_vertex.shape[0]):
        return
    face = vt_face[pair]
    point = x[vt_vertex[pair]]
    fs = face_spheres[face]
    limit = fs[3] + radius
    if wp.length_sq(point - wp.vec3(fs[0], fs[1], fs[2])) <= limit * limit:
        kept, separation, ids, weights = E._vt_pair(pair, x, faces, vt_vertex, vt_face, radius)
        if kept:
            E._scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction,
                                        epsilon, gradient)


@wp.kernel
def _bench_ee_precull(x: wp.array(dtype=wp.vec3), current: wp.array(dtype=wp.vec3),
                      edges: wp.array2d(dtype=wp.int32), edge_spheres: wp.array(dtype=wp.vec4),
                      ee_first: wp.array(dtype=wp.int32), ee_second: wp.array(dtype=wp.int32),
                      pair_counts: wp.array(dtype=wp.int32), radius: float, stiffness: float, friction: float,
                      epsilon: float, edge_epsilon: float, gradient: wp.array(dtype=wp.vec3)):
    pair = wp.tid()
    if pair >= wp.min(pair_counts[1], ee_first.shape[0]):
        return
    s0 = edge_spheres[ee_first[pair]]
    s1 = edge_spheres[ee_second[pair]]
    limit = s0[3] + s1[3] + radius
    if wp.length_sq(wp.vec3(s0[0] - s1[0], s0[1] - s1[1], s0[2] - s1[2])) <= limit * limit:
        kept, separation, ids, weights = E._ee_pair(pair, x, edges, ee_first, ee_second, radius, edge_epsilon)
        if kept:
            E._scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction,
                                        epsilon, gradient)


def _stacked_sheet_pairs(nx, ny, h, shift, query, model):
    """All VT and EE pairs within ``query`` between two stacked grids (the second shifted by ``shift``).

    The configuration is periodic, so the pairs follow from a stencil computed once with the numpy reference.
    """
    n_a, cells = nx * ny, (nx - 1) * (ny - 1)
    ii, jj = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy"))
    offsets = [(di, dj) for di in range(-3, 4) for dj in range(-3, 4)]
    vt_v, vt_f = [], []
    for direction in (1, -1):  # A vertices against B faces, then B vertices against A faces
        rel = direction * np.asarray(shift)
        for di, dj in offsets:
            corner = rel + h * np.array([di, 0.0, dj])
            a, b, c, d = corner, corner + [h, 0, 0], corner + [0, 0, h], corner + [h, 0, h]
            for kind, tri in ((0, (a, d, b)), (1, (a, c, d))):
                if np_point_triangle(np.zeros((1, 3)), *(np.array([v]) for v in tri))[0][0] >= query:
                    continue
                ci, cj = ii + di, jj + dj
                ok = (ci >= 0) & (ci < nx - 1) & (cj >= 0) & (cj < ny - 1)
                face = kind * cells + cj[ok] * (nx - 1) + ci[ok]
                vertex = jj[ok] * nx + ii[ok]
                vt_v.append(vertex if direction > 0 else vertex + n_a)
                vt_f.append(face + 2 * cells if direction > 0 else face)
    keys = model.edges[:, 0].astype(np.int64) * model.vertex_count + model.edges[:, 1]
    lookup = lambda u, v: np.searchsorted(keys, np.minimum(u, v).astype(np.int64) * model.vertex_count  # noqa
                                          + np.maximum(u, v))
    ee_a, ee_b = [], []
    types = ((1, 0), (0, 1), (1, 1))
    for ta in types:
        for tb in types:
            for di, dj in offsets:
                b0 = np.asarray(shift) + h * np.array([di, 0.0, dj])
                quad = (np.zeros(3), h * np.array([ta[0], 0.0, ta[1]]), b0, b0 + h * np.array([tb[0], 0.0, tb[1]]))
                if np_segment_segment(*(np.array([v]) for v in quad), EDGE_EPSILON)[0][0] >= query:
                    continue
                bi, bj = ii + di, jj + dj
                ok = (ii + ta[0] < nx) & (jj + ta[1] < ny) & (bi >= 0) & (bj >= 0)
                ok &= (bi + tb[0] < nx) & (bj + tb[1] < ny)
                ee_a.append(lookup(jj[ok] * nx + ii[ok], (jj[ok] + ta[1]) * nx + ii[ok] + ta[0]))
                ee_b.append(lookup(n_a + bj[ok] * nx + bi[ok], n_a + (bj[ok] + tb[1]) * nx + bi[ok] + tb[0]))
    return [np.concatenate(v).astype(np.int32) for v in (vt_v, vt_f, ee_a, ee_b)]


@reported
def bench_contact_pairs():
    """BENCHMARK: contact gradients on two stacked 401 x 201 sheets, all pairs within 0.02 m; pre-cull or not."""
    from nedo_warp.model import merge_meshes

    device = wp.get_device()
    nx, ny, h, query = 401, 201, 0.015, 0.02
    lines = []
    for gap in (0.005, 0.0015):
        shift = (0.3 * h, gap, 0.6 * h)
        sheet_a = grid_mesh(nx, ny, h, origin=(-3.0, 1.0, -1.5))
        sheet_b = grid_mesh(nx, ny, h, origin=(-3.0 + shift[0], 1.0 + shift[1], -1.5 + shift[2]))
        model = ClothModel(*merge_meshes([sheet_a, sheet_b]), Material(), device=device)
        vt_v, vt_f, ee_a, ee_b = _stacked_sheet_pairs(nx, ny, h, shift, query, model)
        x = vec3(model.rest)
        out = wp.zeros(model.vertex_count, dtype=wp.vec3)
        pairs = Pairs(vt_v, vt_f, ee_a, ee_b)
        face_spheres = wp.zeros(model.face_count, dtype=wp.vec4)
        edge_spheres = wp.zeros(model.edge_count, dtype=wp.vec4)
        law = [CLOTH_RADIUS, CLOTH_STIFFNESS, CLOTH_FRICTION, EPSILON]

        def plain():
            wp.launch(E.contact_vt_gradient, dim=len(vt_v),
                      inputs=[x, x, model.faces_wp, pairs.vt_vertex, pairs.vt_face, pairs.pair_counts, *law, len(vt_v),
                              out])
            wp.launch(E.contact_ee_gradient, dim=len(ee_a),
                      inputs=[x, x, model.edges_wp, pairs.ee_first, pairs.ee_second, pairs.pair_counts, *law,
                              EDGE_EPSILON, len(ee_a), out])

        def precull():
            wp.launch(_bench_primitive_spheres, dim=max(model.face_count, model.edge_count),
                      inputs=[x, model.faces_wp, model.edges_wp, face_spheres, edge_spheres])
            wp.launch(_bench_vt_precull, dim=len(vt_v),
                      inputs=[x, x, model.faces_wp, face_spheres, pairs.vt_vertex, pairs.vt_face,
                              pairs.pair_counts, *law, out])
            wp.launch(_bench_ee_precull, dim=len(ee_a),
                      inputs=[x, x, model.edges_wp, edge_spheres, pairs.ee_first, pairs.ee_second,
                              pairs.pair_counts, *law, EDGE_EPSILON, out])

        out.zero_()
        plain()
        reference = out.numpy()
        out.zero_()
        precull()
        assert np.abs(out.numpy() - reference).max() <= 1e-6 * max(np.abs(reference).max(), 1.0)
        active = int((np.linalg.norm(reference, axis=1) > 0).sum())
        lines.append(f"gap {gap * 1e3:.1f} mm: {len(vt_v):,} VT + {len(ee_a):,} EE pairs, {active:,} vertices "
                     f"with force; no pre-cull {replay_ms(plain, device, 100):.3f} ms, "
                     f"pre-cull {replay_ms(precull, device, 100):.3f} ms")
    return "BENCHMARK contact gradients, two stacked 401x201 sheets: " + "; ".join(lines)


def main():
    failures = 0
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    if "--bench" in sys.argv:
        tests.append(("bench_contact_pairs", bench_contact_pairs))
    for name, fn in tests:
        try:
            fn()
            detail = NOTES.get(name)
            print(f"PASS {name}: {detail}" if detail else f"PASS {name}", flush=True)
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
    print(f"{len(tests) - failures} passed, {failures} failed")
    return failures


@wp.kernel
def _surface_probe(x: wp.array(dtype=wp.vec3), colliders: wp.array(dtype=E.Collider),
                   distance: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    d, n, _motion = E.collider_surface(colliders[0], x[i])
    distance[i] = d
    normal[i] = n


@reported
def test_cylinder_contact_friction():
    """Infinite cylinder: contact + friction = FD around it, no force along the axis, a usable normal on the axis."""
    rng = np.random.default_rng(11)
    spec = dict(kind=3, point=(0.2, 1.0, -0.3), normal=(0.3, -0.2, 1.0), radius=0.06, linear=(3e-4, -2e-4, 1e-4),
                angular=(0.0, 0.0, 0.0), growth=5e-5, contact_radius=0.003, stiffness=1500.0, friction=0.4)
    cols, structs = make_colliders([spec])
    col = cols[0]
    axis = col["normal"]
    xs, slips = [], []
    for gap in np.array([1.5, 0.99, 0.7, 0.3, 0.0, -0.5, -5.0]) * col["contact_radius"]:
        for s in np.array([0.0, 0.3, 0.9, 1.1, 5.0, 100.0]) * EPSILON:
            radial = np.cross(axis, rng.normal(size=3))
            radial /= np.linalg.norm(radial)
            xs.append(col["point"] + rng.uniform(-2.0, 2.0) * axis + (col["radius"] + gap) * radial)
            slips.append(s)
    x = f32(np.array(xs))
    d, n, motion = np_collider(col, x)
    current = np.zeros_like(x)
    for i, s in enumerate(slips):
        tangent = np.cross(n[i], rng.normal(size=3))
        tangent /= np.linalg.norm(tangent)
        current[i] = x[i] - motion[i] - s * tangent
    current = f32(current)
    zeros = np.zeros(len(x))
    got, terms = run_vertex_gradient(x, x, current, zeros, 0.0, structs, 1)
    contact, work, frozen = np_body_terms(cols, x, current, EPSILON)
    exact = fd_separable(lambda y: np_body_contact_only(cols, y), x, 1e-9)
    lagged = fd_separable(lambda y: np_frozen_body_friction(frozen, y, current, EPSILON), x, 1e-9)
    # The worst vertex is one 0.99 r out (5e-4 N), where float32 rounds r - d: 2.1e-3 of its own force. The floor
    # of vertex_errors, 1e-5 of the largest force (k r and its friction, inside the body), brings that to 1.9e-3.
    err = check("contact + friction", vertex_errors(got, exact + lagged), 2e-3)
    check("body contact energy", relative(terms["body_contact"], contact.sum()), 1e-4)
    check("body friction energy", relative(terms["body_friction"], work.sum()), 1e-3)

    # Contact alone pushes across the axis only.
    got_c, _ = run_vertex_gradient(x, x, x, zeros, 0.0, make_colliders([{**col, "friction": 0.0, "growth": 0.0,
                                   "linear": (0.0, 0.0, 0.0)}])[1], 1)
    pushed = np.linalg.norm(got_c, axis=1) > 0
    assert pushed.sum() > 20, "contact cases missing"
    along = np.abs(got_c[pushed] @ axis) / np.linalg.norm(got_c[pushed], axis=1)
    check("force along the axis", along.max(), 1e-5)

    # On the axis and next to it, far from the origin: a unit normal across the axis and a distance of -radius.
    far = col["point"] + np.array([-40.0, 0.0, 25.0, 300.0])[:, None] * axis
    far = np.concatenate([far, far + 1e-9 * np.array([1.0, 0.0, 0.0])])
    distance = wp.zeros(len(far), dtype=float)
    normal = wp.zeros(len(far), dtype=wp.vec3)
    wp.launch(_surface_probe, dim=len(far), inputs=[vec3(far), E.collider_array(structs), distance, normal])
    normals = normal.numpy().astype(np.float64)
    check("axis normal length", np.abs(np.linalg.norm(normals, axis=1) - 1.0).max(), 1e-5)
    check("axis normal across the axis", np.abs(normals @ axis).max(), 1e-5)
    # At 300 m along the axis a float32 position is itself up to 3e-5 m off the axis.
    check("axis distance", np.abs(distance.numpy() + col["radius"]).max(), 1e-4)
    return f"{err}; {pushed.sum()} vertices in contact, force along the axis {along.max():.1e} of the force"


def np_cut_sphere(col, x):
    """Signed distance, unit normal, surface motion and friction of a cut sphere (dict) at points ``x``: the
    nearest of the round part and the face disc (rim included) outside, the shallower of the two inside."""
    centre = np.asarray(col["point"], np.float64)
    face = np.asarray(col["normal"], np.float64)
    radius = col["radius"]
    cut = min(col["cut"], radius)
    rim = np.sqrt(max(radius * radius - cut * cut, 0.0))
    offset = x - centre
    length = np.linalg.norm(offset, axis=1)
    height = offset @ face
    across = offset - height[:, None] * face
    spread = np.linalg.norm(across, axis=1)
    # Nearest point of the disc, and of the round part where the ray from the centre meets it.
    disc = cut * face + across * np.minimum(1.0, rim / np.maximum(spread, 1e-300))[:, None]
    ball = radius * offset / length[:, None]
    on_ball = radius * height <= cut * length
    to_disc = np.linalg.norm(offset - disc, axis=1)
    to_ball = np.where(on_ball, np.abs(length - radius), np.inf)
    outside = (length > radius) | (height > cut)
    use_disc = np.where(outside, to_disc <= to_ball, cut - height <= radius - length)
    surface = np.where(use_disc[:, None], disc, ball)
    d = np.where(outside, np.minimum(to_disc, to_ball), -np.minimum(cut - height, radius - length))
    n = np.where(outside[:, None], (offset - surface) / np.maximum(np.abs(d), 1e-300)[:, None],
                 np.where(use_disc[:, None], face, offset / length[:, None]))
    motion = (np.asarray(col["linear"], np.float64) + np.cross(np.asarray(col["angular"], np.float64), surface)
              + (col["growth"] / radius) * surface)
    friction = np.where(use_disc, col["face_friction"], col["friction"])
    return d, n, motion, friction, use_disc


@reported
def test_cut_sphere_contact_friction():
    """Cut sphere: distance and normal = a reference by nearest candidates; contact + friction = FD (outside,
    in the band, inside under the face and in the round part); the face (rim included) has its own friction."""
    rng = np.random.default_rng(13)
    radius, cut, contact_radius = 0.5, 0.248, 0.002
    face_normal = np.array([0.1, -1.0, 0.05]) / np.linalg.norm([0.1, -1.0, 0.05])
    col = dict(point=f32((0.3, 0.25, -0.2)), normal=f32(face_normal), radius=float(np.float32(radius)),
               cut=float(np.float32(cut)), linear=f32((3e-4, -2e-4, 1e-4)), angular=f32((0.0, 2e-3, 1e-3)),
               growth=float(np.float32(4e-5)), contact_radius=float(np.float32(contact_radius)),
               stiffness=float(np.float32(1200.0)), friction=float(np.float32(0.4)),
               face_friction=float(np.float32(1.7)))
    struct = E.cut_sphere(col["point"], col["radius"], col["normal"], col["cut"], contact_radius=contact_radius,
                          stiffness=col["stiffness"], friction=col["friction"], face_friction=col["face_friction"],
                          linear=col["linear"], angular=col["angular"], growth=col["growth"])
    col["normal"] = f32(np.array([struct.normal[0], struct.normal[1], struct.normal[2]]))
    rim = np.sqrt(radius * radius - cut * cut)
    side = np.cross(col["normal"], [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(col["normal"], side)
    xs, slips = [], []
    for gap in np.array([1.5, 0.99, 0.7, 0.3, 0.0, -0.5, -3.0, -20.0]) * contact_radius:
        for s in np.array([0.0, 0.3, 0.9, 1.1, 5.0, 100.0]) * EPSILON:
            turn = rng.uniform(0.0, 2.0 * np.pi)
            ring = np.cos(turn) * side + np.sin(turn) * other
            # under the face, near the rim on either side of it, and on the round part
            for where in (rng.uniform(0.0, 0.9) * rim, rim + rng.uniform(-0.02, 0.02)):
                xs.append(col["point"] + (cut + gap) * col["normal"] + where * ring)
                slips.append(s)
            polar = rng.uniform(0.3, 2.5)
            xs.append(col["point"] + (radius + gap) * (np.cos(polar) * -col["normal"] + np.sin(polar) * ring))
            slips.append(s)
    x = f32(np.array(xs))
    d, n, motion, mu, on_face = np_cut_sphere(col, x)
    # Away from the places where the nearest surface, or the friction, changes over.
    offset = x - col["point"]
    sure = (d > 0.0) | (np.abs((col["cut"] - offset @ col["normal"]) - (radius - np.linalg.norm(offset, axis=1)))
                        > 1e-4)
    level = (x - d[:, None] * n - col["point"]) @ col["normal"]
    sure &= on_face | (level < col["cut"] - 1e-4)
    x, slips = x[sure], np.asarray(slips)[sure]
    d, n, motion, mu, on_face = np_cut_sphere(col, x)
    assert on_face.sum() > 40 and (~on_face).sum() > 40 and (d < 0).sum() > 40, "cases missing"

    distance = wp.zeros(len(x), dtype=float)
    normal = wp.zeros(len(x), dtype=wp.vec3)
    wp.launch(_surface_probe, dim=len(x), inputs=[vec3(x), E.collider_array([struct]), distance, normal])
    check("distance", np.abs(distance.numpy() - d).max(), 2e-6)
    check("normal", np.abs(normal.numpy() - n)[np.abs(d) > 1e-5].max(), 1e-3)

    current = np.zeros_like(x)
    for i, s in enumerate(slips):
        tangent = np.cross(n[i], rng.normal(size=3))
        tangent /= np.linalg.norm(tangent)
        current[i] = x[i] - motion[i] - s * tangent
    current = f32(current)
    zeros = np.zeros(len(x))
    got, terms = run_vertex_gradient(x, x, current, zeros, 0.0, [struct], 1)
    value, load = np_body_contact(d, contact_radius, col["stiffness"])
    contact_energy = lambda y: np_body_contact(np_cut_sphere(col, y)[0], contact_radius, col["stiffness"])[0]
    exact = fd_separable(contact_energy, x, 1e-9)
    frozen = [(mu * load, n.copy(), motion.copy())]
    lagged = fd_separable(lambda y: np_frozen_body_friction(frozen, y, current, EPSILON), x, 1e-9)
    # The worst vertex is one 0.99 r out on the round part (2.6e-4 N), where float32 rounds |x - centre| - radius
    # at 0.5 m: 3.0e-3 of its own force. The floor of vertex_errors, 1e-5 of the largest force (k r and the face's
    # friction, inside the body: 4.7 N), brings that to 2.5e-3.
    err = check("contact + friction", vertex_errors(got, exact + lagged), 3e-3)
    rel = (x - current) - motion
    tangent = rel - (rel * n).sum(1)[:, None] * n
    work = mu * load * np_psi(np.linalg.norm(tangent, axis=1), EPSILON)
    check("body contact energy", relative(terms["body_contact"], value.sum()), 1e-4)
    check("body friction energy", relative(terms["body_friction"], work.sum()), 1e-3)
    pressed = load > 0
    return (f"{err}; {int((pressed & on_face).sum())} vertices pressed by the face, "
            f"{int((pressed & ~on_face).sum())} by the round part, {int((d < 0).sum())} inside")


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
