# SPDX-License-Identifier: Apache-2.0
"""Tests of the native network (nedo_warp/native.py, CUDA only) against the numpy float64 network of
test_network.py, and against the tile kernels' own error.

Run from the ``examples`` directory: ``python nedo_warp/tests/test_native.py``.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import warp as wp  # noqa: E402

from nedo_warp.native import NativeNetwork  # noqa: E402
from nedo_warp.network import MAX_LOG_SCALE, MIN_LOG_SCALE, NedoNetwork  # noqa: E402
from nedo_warp.weights import load_nedw  # noqa: E402
from test_network import WEIGHTS, _problem, _run, pull_uphill, reference  # noqa: E402

DEVICE = "cuda:0"


def _errors(net_class, nx, ny, seed, capture=False, pinned_fraction=0.05):
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(nx, ny, seed, pinned_fraction)
    w64 = {k: v.astype(np.float64) for k, v in weights.items()}
    expected, expected_scale, expected_rms = reference(w64, edges, gradient, last_gradient, last_update, free,
                                                       log_scale)
    net = net_class(weights, edges, len(gradient), device=DEVICE)
    update, new_scale, rms = _run(net, gradient, last_gradient, last_update, free, log_scale, capture)
    error = np.abs(update - expected) / np.exp(expected_scale)  # in units of the step scale: the direction error
    assert (update[free == 0] == 0.0).all()
    return error, np.abs(new_scale - expected_scale).max(), abs(rms / expected_rms - 1.0)


def _compare(nx, ny, seed, max_error=1.0e-2, mean_error=1.0e-3, **kw):
    error, scale_error, rms_error = _errors(NativeNetwork, nx, ny, seed, **kw)
    assert rms_error < 1.0e-5, rms_error
    assert scale_error < 2.0e-3, scale_error
    assert error.max() < max_error and error.mean() < mean_error, (error.max(), error.mean())


def test_matches_reference():
    """A size that is not a multiple of the 64 rows of a block, with pinned vertices."""
    _compare(37, 29, seed=1)


def test_matches_reference_all_free():
    _compare(40, 32, seed=2, pinned_fraction=0.0)


def test_many_parts():
    """160 x 160: 25,600 vertices, 100 parts of 256 (each warp of `encode` reads them all)."""
    _compare(160, 160, seed=5)


def test_large_forces_are_answered_downhill():
    uphill = pull_uphill(NativeNetwork)
    assert uphill < -0.2, f"the steps go along the gradient by {uphill:+.2f}: uphill, or across"


def test_captured_graph():
    _compare(33, 31, seed=4, capture=True)


def test_closer_than_the_tiles():
    """Sums in float32 instead of float16: the direction's error is smaller than the tile kernels' (measured
    about half)."""
    native, _, _ = _errors(NativeNetwork, 37, 29, seed=1)
    tiles, _, _ = _errors(NedoNetwork, 37, 29, seed=1)
    assert native.mean() < 0.8 * tiles.mean() and native.max() < tiles.max(), (native.mean(), tiles.mean())


def test_same_bits_every_run():
    """No float atomics: the pool is summed in int64 fixed point, the parts in a fixed order."""
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(70, 70, 9)
    net = NativeNetwork(weights, edges, len(gradient), device=DEVICE)
    first = _run(net, gradient, last_gradient, last_update, free, log_scale)
    for capture in (False, True, False):
        again = _run(net, gradient, last_gradient, last_update, free, log_scale, capture)
        assert np.array_equal(first[0].view(np.uint32), again[0].view(np.uint32))
        assert np.array_equal(first[1].view(np.uint32), again[1].view(np.uint32))


def test_recut_reads_the_slots_that_the_mesh_fills():
    """The mean over the neighbours ends at the slots of the vertex of most neighbours (`NativeNetwork.count`): after
    `recut` to a mesh where one vertex has more neighbours than any had, and back, the bits of a network made anew."""
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(30, 30, 4)
    n = len(gradient)
    net = NativeNetwork(weights, edges, n, mesh_count=n, slots=16, device=DEVICE)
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
        a, b = _run(net, *inputs), _run(NativeNetwork(weights, mesh, n, device=DEVICE), *inputs)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_zero_gradient_is_finite():
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 5)
    net = NativeNetwork(weights, edges, len(gradient), device=DEVICE)
    zero = np.zeros_like(gradient)
    update, new_scale, _ = _run(net, zero, zero, zero, free, log_scale)
    assert np.isfinite(update).all() and np.isfinite(new_scale).all()


def test_all_pinned_is_finite():
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 6)
    net = NativeNetwork(weights, edges, len(gradient), device=DEVICE)
    update, new_scale, _ = _run(net, gradient, last_gradient, last_update, np.zeros_like(free), log_scale)
    assert (update == 0.0).all() and np.isfinite(new_scale).all()


def test_nan_gradient_reaches_the_update():
    """As in the tile kernels: a NaN in the gradient makes the RMS NaN (the solver then sees it), and a NaN that
    reaches the pool (from the gradient or the last update) sends the step scales to their floor."""
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, log_scale = _problem(16, 16, 7)
    net = NativeNetwork(weights, edges, len(gradient), device=DEVICE)
    tiles = NedoNetwork(weights, edges, len(gradient), device=DEVICE)
    vertex = np.flatnonzero(free)[3]
    for name in ("gradient", "last_update"):
        inputs = {"gradient": gradient.copy(), "last_gradient": last_gradient, "last_update": last_update.copy()}
        inputs[name][vertex, 1] = np.nan
        _, new_scale, rms = _run(net, inputs["gradient"], inputs["last_gradient"], inputs["last_update"], free,
                                 log_scale)
        _, tile_scale, _ = _run(tiles, inputs["gradient"], inputs["last_gradient"], inputs["last_update"], free,
                                log_scale)
        assert np.isnan(rms) == (name == "gradient"), (name, rms)
        assert (new_scale == MIN_LOG_SCALE).all() and (tile_scale == MIN_LOG_SCALE).all(), (name, new_scale)
    _, new_scale, _ = _run(net, gradient, last_gradient, last_update, free, log_scale)  # the flag is cleared
    assert (new_scale > MIN_LOG_SCALE).all(), new_scale


def test_step_scales_stay_in_their_range():
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, last_gradient, last_update, free, _ = _problem(24, 20, 8)
    w64 = {k: v.astype(np.float64) for k, v in weights.items()}
    net = NativeNetwork(weights, edges, len(gradient), device=DEVICE)
    for start in ([MAX_LOG_SCALE, MAX_LOG_SCALE - 0.5, 5.0], [0.0, MAX_LOG_SCALE + 0.9, -30.0],
                  [MAX_LOG_SCALE - 0.2, 3.0, MIN_LOG_SCALE]):
        start = np.array(start)
        update, new_scale, _ = _run(net, gradient, 0.2 * gradient, -gradient * 0.05, free, start)
        _, expected_scale, _ = reference(w64, edges, gradient, 0.2 * gradient, -gradient * 0.05, free, start)
        assert (new_scale <= MAX_LOG_SCALE + 1.0e-6).all() and (new_scale >= MIN_LOG_SCALE - 1.0e-6).all(), new_scale
        assert np.abs(new_scale - expected_scale).max() < 2.0e-3, (new_scale, expected_scale)
        assert np.isfinite(update).all() and np.abs(update).max() <= np.exp(MAX_LOG_SCALE) * (1.0 + 1.0e-5)


def test_refuses_the_cpu():
    weights, _ = load_nedw(WEIGHTS)
    edges, gradient, *_ = _problem(8, 8, 1)
    try:
        NativeNetwork(weights, edges, len(gradient), device="cpu")
    except ValueError:
        return
    raise AssertionError("the native network accepted the CPU device")


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    for name, function in list(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print(name, "ok", flush=True)
