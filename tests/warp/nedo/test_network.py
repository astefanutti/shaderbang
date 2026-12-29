# SPDX-License-Identifier: Apache-2.0
"""Tests of the Warp network against a numpy float64 implementation of the same network.

Run from the root of the repository: ``python tests/warp/nedo/test_network.py [timing]``.
"""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

import warp as wp  # noqa: E402
from scipy.special import erf  # noqa: E402

from shaderbang.warp.nedo.driver import ClothDriver  # noqa: E402
from shaderbang.warp.nedo.model import mesh_topology  # noqa: E402
from shaderbang.warp.nedo.network import MAX_LOG_SCALE, MIN_LOG_SCALE, MOST_READ, NedoNetwork  # noqa: E402
from helpers import grid_mesh, main  # noqa: E402
from shaderbang.warp.nedo.weights import load_nedw, release_weights  # noqa: E402

WEIGHTS = release_weights()
TINY = 1.1754943508222875e-38
DEVICE = "cuda:0"


def _soft_clip(x):
    return 10.0 * np.tanh(x / 10.0)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _layer_norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1.0e-5) * w + b


def _linear(x, w, name):
    return x @ w[name + ".weight"].T + w[name + ".bias"]


def reference(w, edges, gradient, last_gradient, last_update, free, log_scale):
    """The network in numpy float64. Returns ``(update, new_log_scale, rms)``."""
    n = len(gradient)
    mask = free[:, None].astype(bool)
    g = np.where(mask, gradient, 0.0)
    peak = np.abs(g).max()
    scaled = g / (peak if peak > 0 else 1.0)
    rms = max(peak * np.sqrt(max((scaled ** 2).sum() / max(3.0 * free.sum(), 1.0), TINY)), TINY)
    step = np.maximum(np.exp(log_scale), TINY)
    unit = np.maximum(rms, np.abs(g).max(1, keepdims=True) / MOST_READ)
    features = np.concatenate((_soft_clip(g / unit), _soft_clip(np.where(mask, last_gradient, 0.0) / unit),
                               _soft_clip(np.where(mask, last_update, 0.0) / step)), axis=1)
    h = _linear(_silu(_linear(features, w, "input_encoder.0")), w, "input_encoder.2")
    v = _layer_norm(h, w["blocks.0.norm1.weight"], w["blocks.0.norm1.bias"])
    source = np.concatenate((edges[:, 0], edges[:, 1], np.arange(n)))
    target = np.concatenate((edges[:, 1], edges[:, 0], np.arange(n)))
    mean = np.zeros_like(v)
    np.add.at(mean, target, v[source])
    mean /= np.bincount(target, minlength=n)[:, None]
    h = h + _linear(mean, w, "blocks.0.projection")
    x = _layer_norm(h, w["blocks.0.norm2.weight"], w["blocks.0.norm2.bias"])
    inner = _linear(x, w, "blocks.0.mlp.0")
    h = h + _linear(0.5 * inner * (1.0 + erf(inner * 0.7071067811865476)), w, "blocks.0.mlp.2")
    normed = _layer_norm(h, w["output_norm.weight"], w["output_norm.bias"])
    direction = np.tanh(_linear(_silu(_linear(normed, w, "direction_head.0")), w, "direction_head.2"))
    control = _linear(_silu(_linear(normed.mean(0), w, "scale_head.0")), w, "scale_head.2")
    new_log_scale = np.clip(log_scale + 2.0 * np.tanh(control / 2.0) - 1.0, MIN_LOG_SCALE, MAX_LOG_SCALE)
    return np.where(mask, np.exp(new_log_scale) * direction, 0.0), new_log_scale, rms


def _problem(nx, ny, seed, pinned_fraction=0.05):
    rng = np.random.default_rng(seed)
    positions, faces = grid_mesh(nx, ny, 0.02)
    n = len(positions)
    edges = mesh_topology(faces, n)[0]
    # Smooth fields with noise: closer to a real gradient than white noise.
    wave = np.sin(positions[:, :1] * 9.0 + 1.0) * np.cos(positions[:, 2:] * 7.0)
    gradient = (wave * rng.normal(size=(1, 3)) + 0.3 * rng.normal(size=(n, 3))) * 2.0e-3
    last_gradient = gradient * 0.8 + 0.2e-3 * rng.normal(size=(n, 3))
    last_update = -gradient * 0.02 + 1.0e-6 * rng.normal(size=(n, 3))
    free = (rng.random(n) >= pinned_fraction).astype(np.int32)
    log_scale = np.log(np.array([2.0e-5, 5.0e-5, 1.0e-4]))
    return edges, gradient, last_gradient, last_update, free, log_scale


def _run(net, gradient, last_gradient, last_update, free, log_scale, capture=False):
    d = net.device
    arrays = [wp.array(a.astype(np.float32), dtype=wp.vec3, device=d) for a in (gradient, last_gradient, last_update)]
    free_wp = wp.array(free, dtype=wp.int32, device=d)
    scale = wp.array(log_scale.astype(np.float32), dtype=float, device=d)
    new_scale = wp.zeros(3, dtype=float, device=d)
    update = wp.zeros(len(gradient), dtype=wp.vec3, device=d)
    if capture:
        with wp.ScopedCapture(device=d) as cap:
            net.forward(*arrays, free_wp, scale, new_scale, update)
        update.zero_()
        new_scale.zero_()
        wp.capture_launch(cap.graph)
    else:
        net.forward(*arrays, free_wp, scale, new_scale, update)
    return update.numpy(), new_scale.numpy(), float(net.rms.numpy()[0])


def _compare(nx, ny, seed, capture=False, pinned_fraction=0.05, max_error=1.0e-2, mean_error=1.0e-3):
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(nx, ny, seed, pinned_fraction)
    w64 = {k: v.astype(np.float64) for k, v in weights.items()}
    expected, expected_scale, expected_rms = reference(w64, edges, gradient, last_gradient, last_update, free,
                                                       log_scale)
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    update, new_scale, rms = _run(net, gradient, last_gradient, last_update, free, log_scale, capture)
    step = np.exp(expected_scale)
    error = np.abs(update - expected) / step  # in units of the step scale: the direction error
    assert abs(rms / expected_rms - 1.0) < 1.0e-5, (rms, expected_rms)
    assert np.abs(new_scale - expected_scale).max() < 2.0e-3, (new_scale, expected_scale)
    assert error.max() < max_error and error.mean() < mean_error, (error.max(), error.mean())
    assert (update[free == 0] == 0.0).all()
    moving = (np.linalg.norm(expected, axis=1) > 0) & (free == 1)
    cosine = (update[moving] * expected[moving]).sum(1) / (
        np.linalg.norm(update[moving], axis=1) * np.linalg.norm(expected[moving], axis=1))
    assert cosine.mean() > 0.9999, cosine.mean()
    return error.max(), error.mean(), np.abs(new_scale - expected_scale).max()


def test_matches_reference():
    """A size that is not a multiple of the 64 rows of a block, with pinned vertices."""
    _compare(37, 29, seed=1)


def test_matches_reference_all_free():
    _compare(40, 32, seed=2, pinned_fraction=0.0)


def test_many_parts():
    """160 x 160: 25,600 vertices, 100 parts of 256 (each warp of `encode` reads them all)."""
    _compare(160, 160, seed=5)


def test_lowest_step_is_a_step():
    """The longest step at the lowest scale moves a place 3 m from the origin in float32: a shorter one is dropped."""
    place, step = np.float32(3.0), np.float32(np.exp(MIN_LOG_SCALE))
    assert place + step > place and place - step < place
    assert step < 2.0 * np.spacing(place)  # and it is no longer than it takes


def pull_uphill():
    """How far along its gradient (1: straight uphill, -1: straight downhill) the network sends the corner of a sheet at
    rest whose stiff border is out of place by a hair: the forces, in root mean squares of the whole, of the free
    vertices beside a held corner of the demo's drawn sheet (NEDO_HEM=1), where it was about to burst."""
    weights = load_nedw(WEIGHTS)
    side = 201
    positions, faces = grid_mesh(side, side, 0.03)
    n = len(positions)
    edges = mesh_topology(faces, n)[0]
    gradient = 0.3 * np.random.default_rng(4).normal(size=(n, 3))
    hot = np.array([193, 194, 195, 196, side + 194, side + 195, side + 196])
    gradient[hot] = [(23.5, -27.1, -48.5), (-63.5, 84.3, 116.8), (66.6, -118.6, -131.8), (-35.9, 65.8, 53.3),
                     (36.4, -17.6, -77.2), (-62.2, 45.5, 135.1), (44.0, -60.2, -82.7)]
    free = np.ones(n, dtype=np.int32)
    free[[r * side + c for r in range(4) for c in range(197 + (r == 3), side)]] = 0
    net = NedoNetwork(weights, edges, n, device=DEVICE)
    log_scale = np.array([-10.6, -8.0, -9.5])
    update, new_scale, _ = _run(net, gradient, gradient, np.zeros((n, 3)), free, log_scale)
    step, force = (update / np.exp(new_scale))[hot].ravel(), gradient[hot].ravel()
    return float(step @ force / np.linalg.norm(step) / np.linalg.norm(force))


def test_large_forces_are_answered_downhill():
    uphill = pull_uphill()
    assert uphill < -0.2, f"the steps go along the gradient by {uphill:+.2f}: uphill, or across"


def test_captured_graph():
    """The forward pass recorded in a CUDA graph and replayed gives the same result."""
    _compare(33, 31, seed=4, capture=True)


def test_zero_gradient_is_finite():
    """An all-zero gradient (a cloth at rest with no force) must not produce NaN."""
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 5)
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    zero = np.zeros_like(gradient)
    update, new_scale, _ = _run(net, zero, zero, zero, free, log_scale)
    assert np.isfinite(update).all() and np.isfinite(new_scale).all()


def test_all_pinned_is_finite():
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 6)
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    update, new_scale, _ = _run(net, gradient, last_gradient, last_update, np.zeros_like(free), log_scale)
    assert (update == 0.0).all() and np.isfinite(new_scale).all()


def test_step_scales_stay_in_their_range():
    """The step scales leave the pass between their floor and their ceiling, wherever they start: at the
    ceiling, above it (a state from before the ceiling, or written by hand), under the floor."""
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, _ = _problem(24, 20, 8)
    w64 = {k: v.astype(np.float64) for k, v in weights.items()}
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    capped = 0
    for start in ([MAX_LOG_SCALE, MAX_LOG_SCALE - 0.5, 5.0], [0.0, MAX_LOG_SCALE + 0.9, -30.0],
                  [MAX_LOG_SCALE - 0.2, 3.0, MIN_LOG_SCALE]):
        start = np.array(start)
        # A gradient that keeps growing along its last update asks for longer steps.
        update, new_scale, _ = _run(net, gradient, 0.2 * gradient, -gradient * 0.05, free, start)
        _, expected_scale, _ = reference(w64, edges, gradient, 0.2 * gradient, -gradient * 0.05, free, start)
        assert (new_scale <= MAX_LOG_SCALE + 1.0e-6).all() and (new_scale >= MIN_LOG_SCALE - 1.0e-6).all(), new_scale
        assert np.abs(new_scale - expected_scale).max() < 2.0e-3, (new_scale, expected_scale)
        assert np.isfinite(update).all() and np.abs(update).max() <= np.exp(MAX_LOG_SCALE) * (1.0 + 1.0e-5)
        capped += int((np.abs(new_scale - MAX_LOG_SCALE) < 1.0e-6).sum())
    assert capped >= 3, f"only {capped} of 9 scales ended at the ceiling: the test does not reach it"


def test_same_bits_every_run():
    """No float atomics: the pool is summed in int64 fixed point, the parts in a fixed order."""
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(70, 70, 9)
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    first = _run(net, gradient, last_gradient, last_update, free, log_scale)
    for capture in (False, True, False):
        again = _run(net, gradient, last_gradient, last_update, free, log_scale, capture)
        assert np.array_equal(first[0].view(np.uint32), again[0].view(np.uint32))
        assert np.array_equal(first[1].view(np.uint32), again[1].view(np.uint32))


def test_recut_reads_the_slots_that_the_mesh_fills():
    """The mean over the neighbours ends at the slots of the vertex of most neighbours (`NedoNetwork.count`): after
    `recut` to a mesh where one vertex has more neighbours than any had, and back, the bits of a network made anew."""
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(30, 30, 4)
    n = len(gradient)
    net = NedoNetwork(weights, edges, n, mesh_count=n, slots=16, device=DEVICE)
    whole = int(net.count.numpy()[1])
    centre = n // 2 + 15
    more = np.setdiff1d([centre - 90, centre - 61, centre + 61, centre + 90], [centre])
    star = np.concatenate((edges, [(min(centre, k), max(centre, k)) for k in more])).astype(edges.dtype)
    for mesh, slots in ((star, whole + len(more)), (edges, whole)):
        ends = np.concatenate((mesh, mesh[:, ::-1]))
        ends = ends[np.lexsort((ends[:, 1], ends[:, 0]))]
        offsets = np.concatenate(([0], np.cumsum(np.bincount(ends[:, 0], minlength=n))))
        assert net.recut(mesh, n, adjacency_offsets=offsets, adjacency=ends[:, 1], moved=np.append(more, centre))
        assert net.count.numpy().tolist() == [n, slots]
        inputs = (gradient, last_gradient, last_update, free, log_scale)
        a, b = _run(net, *inputs), _run(NedoNetwork(weights, mesh, n, device=DEVICE), *inputs)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_nan_gradient_reaches_the_update():
    """A NaN in the gradient makes the RMS NaN (the solver then sees it), and a NaN that
    reaches the pool (from the gradient or the last update) sends the step scales to their floor."""
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 7)
    net = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    vertex = np.flatnonzero(free)[3]
    for name in ("gradient", "last_update"):
        inputs = {"gradient": gradient.copy(), "last_gradient": last_gradient, "last_update": last_update.copy()}
        inputs[name][vertex, 1] = np.nan
        _, new_scale, rms = _run(net, inputs["gradient"], inputs["last_gradient"], inputs["last_update"], free,
                                 log_scale)
        assert np.isnan(rms) == (name == "gradient"), (name, rms)
        assert (new_scale == MIN_LOG_SCALE).all(), (name, new_scale)
    _, new_scale, _ = _run(net, gradient, last_gradient, last_update, free, log_scale)  # the flag is cleared
    assert (new_scale > MIN_LOG_SCALE).all(), new_scale


def test_refuses_the_cpu():
    """The error comes before the driver reads the weights or makes a model."""
    rest, faces = grid_mesh(4, 4, 0.02)
    for make in (lambda: NedoNetwork({}, np.zeros((0, 2)), 1, device="cpu"),
                 lambda: ClothDriver(rest, faces, device="cpu", weights="no such file")):
        try:
            make()
        except RuntimeError as error:
            assert "NVIDIA" in str(error)
        else:
            raise AssertionError("the network accepted the CPU device")


def timing(nx=401, ny=401, passes=200):
    """Time of one forward pass at the demo's size, from a CUDA graph of ``passes`` passes."""
    import time
    weights = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(nx, ny, 7)
    d = wp.get_device(DEVICE)
    net = NedoNetwork(weights, edges, len(gradient), device=d)
    arrays = [wp.array(a.astype(np.float32), dtype=wp.vec3, device=d) for a in (gradient, last_gradient, last_update)]
    free_wp = wp.array(free, dtype=wp.int32, device=d)
    scale = wp.array(log_scale.astype(np.float32), dtype=float, device=d)
    new_scale = wp.zeros(3, dtype=float, device=d)
    update = wp.zeros(len(gradient), dtype=wp.vec3, device=d)
    net.forward(*arrays, free_wp, scale, new_scale, update)
    with wp.ScopedCapture(device=d) as cap:
        for _ in range(passes):
            net.forward(*arrays, free_wp, scale, new_scale, update)
    wp.capture_launch(cap.graph)
    wp.synchronize_device(d)
    start = time.perf_counter()
    wp.capture_launch(cap.graph)
    wp.synchronize_device(d)
    print(f"{nx} x {ny} = {len(gradient)} vertices: {(time.perf_counter() - start) / passes * 1e3:.3f} ms per pass")


if __name__ == "__main__":
    if "timing" in sys.argv[1:]:
        for side in (401, 128, 200):
            timing(side, side)
    else:
        main(globals())
