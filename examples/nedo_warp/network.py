# SPDX-License-Identifier: Apache-2.0
#
# The NeDO network in Warp.
#
# The architecture and the input conventions follow the NeDO reference
# implementation (https://github.com/zhojyu/nedo, Apache-2.0, files
# nedo/nn/network.py and nedo/nn/fused.py). The implementation is new: Warp
# tile kernels (half-precision matrix products on tensor cores) instead of
# PyTorch and Triton.

"""Forward pass of the NeDO network.

The network turns the gradient of the incremental potential into a position update. Per vertex it reads nine
numbers: the gradient, the gradient of the previous iteration (both divided by the root mean square of the
current gradient over the free vertices) and the update that was applied in the previous iteration (divided
by the previous step scale), each soft-clipped to +-10. It returns a direction per vertex, bounded by tanh,
and the logarithm of one step scale per world axis, shared by all vertices::

    features -> Linear(9, 96) -> SiLU -> Linear(96, 96)                  = h
    h += Linear(96, 96)(mean over the 1-ring and the vertex of LayerNorm(h))
    h += Linear(384, 96)(GELU(Linear(96, 384)(LayerNorm(h))))
    n  = LayerNorm(h)
    direction = tanh(Linear(96, 3)(SiLU(Linear(96, 96)(n))))
    control   = Linear(96, 3)(SiLU(Linear(96, 96)(mean of n over all vertices)))
    log_scale = clamp(log_scale + 2 tanh(control / 2) - 1, -20, -2.3)
    update    = exp(log_scale) * direction        (zero for pinned vertices)

Hidden states are float16 arrays of ``tile`` rows per thread block; the statistics of the layer norms, the
pooled mean and the scale head are float32.
"""

import numpy as np
import warp as wp

WIDTH = 96
PADDED = 16
"""Width of the feature and direction rows: 9 and 3 values padded to 16 half floats."""
PART = 256
"""Vertices per part of the reductions: one atomic operation per part instead of one per vertex. The gradient's
parts are thread blocks of this size, Warp's default: in Warp 1.17 a module launched with two block dimensions can
fail on a fresh compile."""
TINY = 1.1754943508222875e-38
MIN_LOG_SCALE = -20.0
MAX_LOG_SCALE = -2.3
"""Ceiling of the step scales: 0.1 m per iteration. Not in the release. Measured peaks in ordinary motion:
-4.7 and lower in the cloth demo's setting (drop, pulls, release, moving sphere), -3.8 in the release's own
(30 iterations of 1/300 s), -2.7 when a small sheet falls 2 m onto a ball: the ceiling was never reached.
But one absurd position (a vertex 10 m away for a frame) drove the scales to +5, and the cloth then tore
itself apart even after the position was put back."""
LAYER_NORM_EPS = 1.0e-5

f16 = wp.float16
Row = wp.types.vector(length=WIDTH, dtype=wp.float16)


def _row_view(a):
    """The ``[n, 96]`` float16 array ``a`` seen as ``n`` rows (no copy; ``a`` must stay alive)."""
    return wp.array(ptr=a.ptr, dtype=Row, shape=(a.shape[0],), device=a.device, copy=False)


def _tiled_kernels(tile: int, block_dim: int):
    """The four matrix-product kernels, for ``tile`` vertices per thread block of ``block_dim`` threads (at
    least ``tile``), with the layer norms that follow the first three.

    Weights are stored ``[in, out]``. Biases are stored already repeated on ``tile`` rows: they are loaded as
    the initial value of the accumulating product ``tile_matmul(a, b, out)``, which adds ``a @ b`` to ``out``.
    A layer norm takes the float16 rows the product left in shared memory, a thread per row for the mean and the
    variance (in column order), and writes its rows with the block's threads side by side.
    """
    TM = wp.constant(tile)
    BD = wp.constant(block_dim)

    @wp.func
    def silu16(x: f16):
        xf = float(x)
        return f16(xf / (1.0 + wp.exp(-xf)))

    @wp.func
    def gelu16(x: f16):
        xf = float(x)
        return f16(0.5 * xf * (1.0 + wp.erf(xf * 0.7071067811865476)))

    @wp.func
    def tanh16(x: f16):
        return f16(wp.tanh(float(x)))

    @wp.kernel(enable_backward=False, module="unique")
    def encode(features: wp.array2d[f16], w1: wp.array2d[f16], b1: wp.array2d[f16], w2: wp.array2d[f16],
               b2: wp.array2d[f16], gamma: wp.array[float], beta: wp.array[float], hidden: wp.array2d[f16],
               normed: wp.array2d[f16]):
        """``hidden`` = the input encoder's output, ``normed`` = its layer norm with ``gamma`` and ``beta``."""
        i, lane = wp.tid()
        f = wp.tile_load(features, shape=(TM, 16), offset=(i * TM, 0), storage="shared")
        a = wp.tile_load(b1, shape=(TM, 96), storage="shared")
        wa = wp.tile_load(w1, shape=(16, 96), storage="shared")
        wp.tile_matmul(f, wa, a)
        s = wp.tile_map(silu16, a)
        h = wp.tile_load(b2, shape=(TM, 96), storage="shared")
        wb = wp.tile_load(w2, shape=(96, 96), storage="shared")
        wp.tile_matmul(s, wb, h)
        wp.tile_store(hidden, h, offset=(i * TM, 0))
        m = float(0.0)  # mean and scale of row `lane`; threads past the tile's rows keep zeros
        q = float(0.0)
        sc = float(0.0)
        if lane < TM:
            for c in range(WIDTH):
                v = float(h[lane, c])
                m += v
                q += v * v
            m = m * (1.0 / 96.0)
            sc = 1.0 / wp.sqrt(wp.max(q * (1.0 / 96.0) - m * m, 0.0) + LAYER_NORM_EPS)
        mean = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        scale = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        wp.tile_assign(mean, wp.tile(m))
        wp.tile_assign(scale, wp.tile(sc))
        for k in range(lane, TM * WIDTH, BD):
            r = k // WIDTH
            c = k - r * WIDTH
            normed[i * TM + r, c] = f16((float(h[r, c]) - mean[r]) * scale[r] * gamma[c] + beta[c])

    @wp.kernel(enable_backward=False, module="unique")
    def project(mean_rows: wp.array2d[f16], hidden: wp.array2d[f16], w: wp.array2d[f16], b: wp.array2d[f16],
                gamma: wp.array[float], beta: wp.array[float], out: wp.array2d[f16], normed: wp.array2d[f16]):
        """``out`` = ``hidden`` + the projection of the neighbour means, ``normed`` = its layer norm."""
        i, lane = wp.tid()
        mt = wp.tile_load(mean_rows, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        t = wp.tile_load(b, shape=(TM, 96), storage="shared")
        wt = wp.tile_load(w, shape=(96, 96), storage="shared")
        wp.tile_matmul(mt, wt, t)
        residual = wp.tile_load(hidden, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        h = wp.tile_empty(shape=(TM, 96), dtype=f16, storage="shared")
        wp.tile_assign(h, t + residual)
        wp.tile_store(out, h, offset=(i * TM, 0))
        m = float(0.0)  # mean and scale of row `lane`; threads past the tile's rows keep zeros
        q = float(0.0)
        sc = float(0.0)
        if lane < TM:
            for c in range(WIDTH):
                v = float(h[lane, c])
                m += v
                q += v * v
            m = m * (1.0 / 96.0)
            sc = 1.0 / wp.sqrt(wp.max(q * (1.0 / 96.0) - m * m, 0.0) + LAYER_NORM_EPS)
        mean = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        scale = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        wp.tile_assign(mean, wp.tile(m))
        wp.tile_assign(scale, wp.tile(sc))
        for k in range(lane, TM * WIDTH, BD):
            r = k // WIDTH
            c = k - r * WIDTH
            normed[i * TM + r, c] = f16((float(h[r, c]) - mean[r]) * scale[r] * gamma[c] + beta[c])

    @wp.kernel(enable_backward=False, module="unique")
    def expand(x: wp.array2d[f16], w3: wp.array2d[f16], b3: wp.array2d[f16], w4: wp.array2d[f16],
               b4: wp.array2d[f16], chunks: int, residual: wp.array2d[f16], normed: wp.array2d[f16]):
        """The MLP of ``x``, added to ``residual`` and normalised (without the affine part, folded into the next
        linear layers) into ``normed``."""
        i, lane = wp.tid()
        xt = wp.tile_load(x, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        h = wp.tile_load(b4, shape=(TM, 96), storage="shared")
        # The 384 inner channels go 64 at a time. The bound is an argument on purpose: a constant bound would
        # be unrolled, and Warp reserves shared memory for every tile expression of the unrolled body.
        for c in range(chunks):
            w = wp.tile_load(w3, shape=(96, 64), offset=(0, c * 64), storage="shared")
            t = wp.tile_load(b3, shape=(TM, 64), offset=(0, c * 64), storage="shared")
            wp.tile_matmul(xt, w, t)
            g = wp.tile_map(gelu16, t)
            w2 = wp.tile_load(w4, shape=(64, 96), offset=(c * 64, 0), storage="shared")
            wp.tile_matmul(g, w2, h)
        rt = wp.tile_load(residual, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        m = float(0.0)
        q = float(0.0)
        sc = float(0.0)
        if lane < TM:
            for c in range(WIDTH):
                v = float(rt[lane, c]) + float(h[lane, c])
                m += v
                q += v * v
            m = m * (1.0 / 96.0)
            sc = 1.0 / wp.sqrt(wp.max(q * (1.0 / 96.0) - m * m, 0.0) + LAYER_NORM_EPS)
        mean = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        scale = wp.tile_empty(shape=(BD,), dtype=float, storage="shared")
        wp.tile_assign(mean, wp.tile(m))
        wp.tile_assign(scale, wp.tile(sc))
        for k in range(lane, TM * WIDTH, BD):
            r = k // WIDTH
            c = k - r * WIDTH
            normed[i * TM + r, c] = f16((float(rt[r, c]) + float(h[r, c]) - mean[r]) * scale[r])

    @wp.kernel(enable_backward=False, module="unique")
    def direct(normed: wp.array2d[f16], d1: wp.array2d[f16], bd1: wp.array2d[f16], d2: wp.array2d[f16],
               bd2: wp.array2d[f16], direction: wp.array2d[f16]):
        i = wp.tid()
        nt = wp.tile_load(normed, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        u = wp.tile_load(bd1, shape=(TM, 96), storage="shared")
        w = wp.tile_load(d1, shape=(96, 96), storage="shared")
        wp.tile_matmul(nt, w, u)
        s = wp.tile_map(silu16, u)
        d = wp.tile_load(bd2, shape=(TM, 16), storage="shared")
        w2 = wp.tile_load(d2, shape=(96, 16), storage="shared")
        wp.tile_matmul(s, w2, d)
        wp.tile_store(direction, wp.tile_map(tanh16, d), offset=(i * TM, 0))

    return encode, project, expand, direct


def _tiled_kernels_cpu(tile: int):
    """The four matrix-product kernels for Warp's CPU device, which runs a tile kernel on one thread per block:
    the products alone, the layer norms being separate kernels (`layer_norm`, `add_layer_norm`)."""
    TM = wp.constant(tile)

    @wp.func
    def silu16(x: f16):
        xf = float(x)
        return f16(xf / (1.0 + wp.exp(-xf)))

    @wp.func
    def gelu16(x: f16):
        xf = float(x)
        return f16(0.5 * xf * (1.0 + wp.erf(xf * 0.7071067811865476)))

    @wp.func
    def tanh16(x: f16):
        return f16(wp.tanh(float(x)))

    @wp.kernel(enable_backward=False, module="unique")
    def encode(features: wp.array2d[f16], w1: wp.array2d[f16], b1: wp.array2d[f16], w2: wp.array2d[f16],
               b2: wp.array2d[f16], hidden: wp.array2d[f16]):
        i = wp.tid()
        f = wp.tile_load(features, shape=(TM, 16), offset=(i * TM, 0), storage="shared")
        a = wp.tile_load(b1, shape=(TM, 96), storage="shared")
        wa = wp.tile_load(w1, shape=(16, 96), storage="shared")
        wp.tile_matmul(f, wa, a)
        s = wp.tile_map(silu16, a)
        h = wp.tile_load(b2, shape=(TM, 96), storage="shared")
        wb = wp.tile_load(w2, shape=(96, 96), storage="shared")
        wp.tile_matmul(s, wb, h)
        wp.tile_store(hidden, h, offset=(i * TM, 0))

    @wp.kernel(enable_backward=False, module="unique")
    def project(mean: wp.array2d[f16], hidden: wp.array2d[f16], w: wp.array2d[f16], b: wp.array2d[f16],
                out: wp.array2d[f16]):
        i = wp.tid()
        m = wp.tile_load(mean, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        t = wp.tile_load(b, shape=(TM, 96), storage="shared")
        wt = wp.tile_load(w, shape=(96, 96), storage="shared")
        wp.tile_matmul(m, wt, t)
        residual = wp.tile_load(hidden, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        wp.tile_store(out, t + residual, offset=(i * TM, 0))

    @wp.kernel(enable_backward=False, module="unique")
    def expand(x: wp.array2d[f16], w3: wp.array2d[f16], b3: wp.array2d[f16], w4: wp.array2d[f16],
               b4: wp.array2d[f16], chunks: int, out: wp.array2d[f16]):
        i = wp.tid()
        xt = wp.tile_load(x, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        h = wp.tile_load(b4, shape=(TM, 96), storage="shared")
        for c in range(chunks):
            w = wp.tile_load(w3, shape=(96, 64), offset=(0, c * 64), storage="shared")
            t = wp.tile_load(b3, shape=(TM, 64), offset=(0, c * 64), storage="shared")
            wp.tile_matmul(xt, w, t)
            g = wp.tile_map(gelu16, t)
            w2 = wp.tile_load(w4, shape=(64, 96), offset=(c * 64, 0), storage="shared")
            wp.tile_matmul(g, w2, h)
        wp.tile_store(out, h, offset=(i * TM, 0))

    @wp.kernel(enable_backward=False, module="unique")
    def direct(normed: wp.array2d[f16], d1: wp.array2d[f16], bd1: wp.array2d[f16], d2: wp.array2d[f16],
               bd2: wp.array2d[f16], direction: wp.array2d[f16]):
        i = wp.tid()
        nt = wp.tile_load(normed, shape=(TM, 96), offset=(i * TM, 0), storage="shared")
        u = wp.tile_load(bd1, shape=(TM, 96), storage="shared")
        w = wp.tile_load(d1, shape=(96, 96), storage="shared")
        wp.tile_matmul(nt, w, u)
        s = wp.tile_map(silu16, u)
        d = wp.tile_load(bd2, shape=(TM, 16), storage="shared")
        w2 = wp.tile_load(d2, shape=(96, 16), storage="shared")
        wp.tile_matmul(s, w2, d)
        wp.tile_store(direction, wp.tile_map(tanh16, d), offset=(i * TM, 0))

    return encode, project, expand, direct


@wp.func
def soft_clip(x: float):
    return 10.0 * wp.tanh(x * 0.1)


@wp.kernel(enable_backward=False)
def gradient_peak(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], count: int, peak: wp.array[float],
                  free_count: wp.array[float]):
    """Largest absolute gradient component over the free vertices, and their number. Launched over the parts,
    a thread per vertex of the part (block of ``PART``)."""
    p, lane = wp.tid()
    i = p * PART + lane
    m = float(0.0)
    c = float(0.0)
    if i < count:
        if free[i] != 0:
            g = gradient[i]
            m = wp.max(m, wp.max(wp.max(wp.abs(g[0]), wp.abs(g[1])), wp.abs(g[2])))
            c = 1.0
    top = wp.tile_max(wp.tile(m))
    total = wp.tile_sum(wp.tile(c))  # whole numbers: exact in any order
    if lane == 0:
        wp.atomic_max(peak, 0, top[0])
        wp.atomic_add(free_count, 0, total[0])


@wp.kernel(enable_backward=False)
def gradient_squares(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], count: int, peak: wp.array[float],
                     squares: wp.array[float]):
    """Per part, the sum of the squared gradient components divided by the peak (safe from overflow and
    underflow). The parts are added in a fixed order: the same input gives the same bits, as in the release.

    Launched like `gradient_peak`: the block's threads square a vertex each into shared memory (one coalesced
    read of the gradient), then one thread adds them up in vertex order."""
    p, lane = wp.tid()
    i = p * PART + lane
    d = peak[0]
    if not d > 0.0:
        d = 1.0
    v = float(0.0)  # a pinned vertex adds nothing: s + 0 is s
    if i < count:
        if free[i] != 0:
            g = gradient[i] / d
            v = wp.dot(g, g)
    squared = wp.tile_empty(shape=(PART,), dtype=float, storage="shared")
    wp.tile_assign(squared, wp.tile(v))
    if lane == 0:
        s = float(0.0)
        for k in range(PART):
            s += squared[k]
        squares[p] = s


@wp.kernel(enable_backward=False)
def gradient_peak_serial(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], count: int, peak: wp.array[float],
                         free_count: wp.array[float]):
    """`gradient_peak` for Warp's CPU device: a thread per part, in a loop over its vertices."""
    p = wp.tid()
    m = float(0.0)
    c = float(0.0)
    for i in range(p * PART, wp.min(p * PART + PART, count)):
        if free[i] != 0:
            g = gradient[i]
            m = wp.max(m, wp.max(wp.max(wp.abs(g[0]), wp.abs(g[1])), wp.abs(g[2])))
            c += 1.0
    wp.atomic_max(peak, 0, m)
    wp.atomic_add(free_count, 0, c)


@wp.kernel(enable_backward=False)
def gradient_squares_serial(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], count: int,
                            peak: wp.array[float], squares: wp.array[float]):
    """`gradient_squares` for Warp's CPU device: a thread per part, in a loop over its vertices."""
    p = wp.tid()
    d = peak[0]
    if not d > 0.0:
        d = 1.0
    s = float(0.0)
    for i in range(p * PART, wp.min(p * PART + PART, count)):
        if free[i] != 0:
            g = gradient[i] / d
            s += wp.dot(g, g)
    squares[p] = s


@wp.kernel(enable_backward=False)
def gradient_rms(peak: wp.array[float], squares: wp.array[float], free_count: wp.array[float],
                 rms: wp.array[float]):
    total = float(0.0)
    for p in range(squares.shape[0]):
        total += squares[p]
    mean_square = total / wp.max(3.0 * free_count[0], 1.0)
    rms[0] = wp.max(peak[0] * wp.sqrt(wp.max(mean_square, TINY)), TINY)
    if not wp.isfinite(total):  # a NaN in the gradient: `max` skips it, and the result above looks fine
        rms[0] = total


@wp.kernel(enable_backward=False)
def make_features(gradient: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3], last_update: wp.array[wp.vec3],
                  free: wp.array[wp.int32], rms: wp.array[float], log_scale: wp.array[float],
                  features: wp.array2d[f16]):
    """The nine inputs of a vertex, in the world frame. Pinned vertices get zeros."""
    i = wp.tid()
    g = wp.vec3(0.0)
    lg = wp.vec3(0.0)
    lu = wp.vec3(0.0)
    if free[i] != 0:
        g = gradient[i]
        lg = last_gradient[i]
        lu = last_update[i]
    r = rms[0]
    for c in range(3):
        features[i, c] = f16(soft_clip(g[c] / r))
        features[i, 3 + c] = f16(soft_clip(lg[c] / r))
        features[i, 6 + c] = f16(soft_clip(lu[c] / wp.max(wp.exp(log_scale[c]), TINY)))


@wp.kernel(enable_backward=False)
def layer_norm(x: wp.array[Row], gamma: wp.array[float], beta: wp.array[float], out: wp.array[Row]):
    """A layer norm for Warp's CPU device, a thread per row (on CUDA it is part of the matrix kernels)."""
    i = wp.tid()
    r = x[i]
    m = float(0.0)
    q = float(0.0)
    for c in range(WIDTH):
        a = float(r[c])
        m += a
        q += a * a
    m = m * (1.0 / 96.0)
    s = 1.0 / wp.sqrt(wp.max(q * (1.0 / 96.0) - m * m, 0.0) + LAYER_NORM_EPS)
    o = Row()
    for c in range(WIDTH):
        o[c] = f16((float(r[c]) - m) * s * gamma[c] + beta[c])
    out[i] = o


@wp.kernel(enable_backward=False)
def add_layer_norm(a: wp.array[Row], b: wp.array[Row], out: wp.array[Row]):
    """``out = layer_norm(a + b)`` without the affine part (it is folded into the next linear layers), for
    Warp's CPU device."""
    i = wp.tid()
    ra = a[i]
    rb = b[i]
    m = float(0.0)
    q = float(0.0)
    for c in range(WIDTH):
        t = float(ra[c]) + float(rb[c])
        m += t
        q += t * t
    m = m * (1.0 / 96.0)
    s = 1.0 / wp.sqrt(wp.max(q * (1.0 / 96.0) - m * m, 0.0) + LAYER_NORM_EPS)
    o = Row()
    for c in range(WIDTH):
        o[c] = f16((float(ra[c]) + float(rb[c]) - m) * s)
    out[i] = o


@wp.kernel(enable_backward=False)
def neighbour_mean(v: wp.array2d[f16], neighbours: wp.array2d[wp.int32], inverse_degree: wp.array[float],
                   out: wp.array2d[f16]):
    """Launched over (vertex, channel). Unused slots of the table point to a row of zeros."""
    i, c = wp.tid()
    s = float(0.0)
    for k in range(neighbours.shape[1]):
        s += float(v[neighbours[i, k], c])
    out[i, c] = f16(s * inverse_degree[i])


@wp.kernel(enable_backward=False)
def pool_sum(normed: wp.array2d[f16], count: int, parts: wp.array2d[float]):
    """Launched over (part, channel): sum of the normalised hidden state over the vertices of the part."""
    p, c = wp.tid()
    s = float(0.0)
    for i in range(p * PART, wp.min(p * PART + PART, count)):
        s += float(normed[i, c])
    parts[p, c] = s


@wp.kernel(enable_backward=False)
def pool_total(parts: wp.array2d[float], pooled: wp.array[float]):
    """The parts in a fixed order: the same input gives the same bits (the release sums in fixed point)."""
    c = wp.tid()
    s = float(0.0)
    for p in range(parts.shape[0]):
        s += parts[p, c]
    pooled[c] = s


@wp.kernel(enable_backward=False)
def scale_hidden(pooled: wp.array[float], count: float, s1: wp.array2d[float], bs1: wp.array[float],
                 hidden: wp.array[float]):
    j = wp.tid()
    y = bs1[j]
    for c in range(WIDTH):
        y += s1[j, c] * pooled[c] / count
    hidden[j] = y / (1.0 + wp.exp(-y))


@wp.kernel(enable_backward=False)
def scale_control(hidden: wp.array[float], s2: wp.array2d[float], bs2: wp.array[float], log_scale: wp.array[float],
                  new_log_scale: wp.array[float]):
    k = wp.tid()
    z = bs2[k]
    for j in range(WIDTH):
        z += s2[k, j] * hidden[j]
    new_log_scale[k] = wp.clamp(log_scale[k] + 2.0 * wp.tanh(0.5 * z) - 1.0, MIN_LOG_SCALE, MAX_LOG_SCALE)


@wp.kernel(enable_backward=False)
def make_update(direction: wp.array2d[f16], free: wp.array[wp.int32], new_log_scale: wp.array[float],
                update: wp.array[wp.vec3]):
    i = wp.tid()
    u = wp.vec3(0.0)
    if free[i] != 0:
        u = wp.vec3(wp.exp(new_log_scale[0]) * float(direction[i, 0]),
                    wp.exp(new_log_scale[1]) * float(direction[i, 1]),
                    wp.exp(new_log_scale[2]) * float(direction[i, 2]))
    update[i] = u


class NedoNetwork:
    """The NeDO network of the official release: world-frame inputs, one step scale per axis.

    Args:
        weights: tensors by PyTorch name (see ``weights.load_nedw``).
        edges: int [E, 2], the edges of the mesh; the graph adds both directions and a self loop.
        vertex_count: number of vertices.
        tile: vertices per thread block in the matrix-product kernels.
        block_dim: threads per block of those kernels.
    """

    def __init__(self, weights: dict, edges: np.ndarray, vertex_count: int, *, tile: int = 64,
                 block_dim: int = 256, device=None):
        self.device = d = wp.get_device(device)
        self.vertex_count = n = int(vertex_count)
        self.cpu = d.is_cpu
        """Warp's CPU device runs a tile kernel on one thread per block, whatever ``block_dim`` asks: there the
        pass runs the plain kernels (separate layer norms, serial reductions). On CUDA the fused kernels give
        the same bits as the plain ones, which they replaced there."""
        if tile > block_dim and not self.cpu:
            raise ValueError("tile: at most block_dim vertices per block (a thread per row in the layer norms)")
        self.tile, self.block_dim = tile, block_dim
        self.padded_count = padded = ((n + tile - 1) // tile) * tile
        self.tiles = padded // tile
        self.parts = (n + PART - 1) // PART
        w64 = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        self.scales = int(w64["scale_head.2.bias"].size)
        if self.scales != 3:
            raise ValueError("this network needs the world-frame weights (three step scales)")

        def linear(name, norm=None, rows=None, cols=None):
            """Weight as ``[in, out]`` and bias, with the affine part of a preceding layer norm folded in."""
            w = w64[name + ".weight"].T.copy()
            b = w64[name + ".bias"].copy()
            if norm is not None:
                b = b + w64[norm + ".bias"] @ w
                w = w64[norm + ".weight"][:, None] * w
            wo = np.zeros((rows or w.shape[0], cols or w.shape[1]))
            wo[:w.shape[0], :w.shape[1]] = w
            bo = np.zeros(cols or w.shape[1])
            bo[:len(b)] = b
            return wo, bo

        def half(a):
            return wp.array(a.astype(np.float16), dtype=f16, device=d)

        def pair(name, **kw):
            w, b = linear(name, **kw)
            return half(w), half(np.repeat(b[None, :], tile, axis=0))

        self.w1, self.b1 = pair("input_encoder.0", rows=PADDED)
        self.w2, self.b2 = pair("input_encoder.2")
        self.wp_, self.bp = pair("blocks.0.projection")
        self.w3, self.b3 = pair("blocks.0.mlp.0", norm="blocks.0.norm2")
        self.w4, self.b4 = pair("blocks.0.mlp.2")
        self.d1, self.bd1 = pair("direction_head.0", norm="output_norm")
        self.d2, self.bd2 = pair("direction_head.2", cols=PADDED)
        w, b = linear("scale_head.0", norm="output_norm")
        self.s1 = wp.array(w.T.astype(np.float32), dtype=float, device=d)
        self.bs1 = wp.array(b.astype(np.float32), dtype=float, device=d)
        self.s2 = wp.array(w64["scale_head.2.weight"].astype(np.float32), dtype=float, device=d)
        self.bs2 = wp.array(w64["scale_head.2.bias"].astype(np.float32), dtype=float, device=d)
        self.gamma1 = wp.array(w64["blocks.0.norm1.weight"].astype(np.float32), dtype=float, device=d)
        self.beta1 = wp.array(w64["blocks.0.norm1.bias"].astype(np.float32), dtype=float, device=d)
        self.ones = wp.ones(WIDTH, dtype=float, device=d)
        self.zeros = wp.zeros(WIDTH, dtype=float, device=d)

        # Neighbour table: both directions of every edge and the vertex itself. Unused slots hold the index
        # `padded`, an extra row of the normalised hidden state that stays zero.
        edges = np.asarray(edges, dtype=np.int64)
        source = np.concatenate((edges[:, 0], edges[:, 1], np.arange(n)))
        target = np.concatenate((edges[:, 1], edges[:, 0], np.arange(n)))
        order = np.argsort(target, kind="stable")
        source, target = source[order], target[order]
        degree = np.bincount(target, minlength=n)
        start = np.concatenate(([0], np.cumsum(degree)))[:-1]
        table = np.full((padded, int(degree.max())), padded, dtype=np.int32)
        table[target, np.arange(len(target)) - start[target]] = source
        inverse = np.ones(padded, dtype=np.float32)
        inverse[:n] = 1.0 / degree
        self.neighbours = wp.array(table, dtype=wp.int32, device=d)
        self.inverse_degree = wp.array(inverse, dtype=float, device=d)

        def hidden(cols, rows=padded):
            return wp.zeros((rows, cols), dtype=f16, device=d)

        self.features = hidden(PADDED)
        self.h0, self.mean, self.h1, self.x, self.normed = (hidden(WIDTH) for _ in range(5))
        self.v = hidden(WIDTH, padded + 1)
        self.direction = hidden(PADDED)
        self.peak = wp.zeros(1, dtype=float, device=d)
        self.squares = wp.zeros(self.parts, dtype=float, device=d)
        self.free_count = wp.zeros(1, dtype=float, device=d)
        self.rms = wp.zeros(1, dtype=float, device=d)
        """Root mean square of the last gradient over the free vertices and the three axes."""
        self.pool_parts = wp.zeros((self.parts, WIDTH), dtype=float, device=d)
        self.pooled = wp.zeros(WIDTH, dtype=float, device=d)
        self.scale_hidden = wp.zeros(WIDTH, dtype=float, device=d)
        if self.cpu:
            self.h2 = hidden(WIDTH)
            self._rows = {name: _row_view(getattr(self, name)) for name in ("h0", "v", "h1", "x", "h2", "normed")}
            kernels = _tiled_kernels_cpu(tile)
        else:
            kernels = _tiled_kernels(tile, block_dim)
        self._encode, self._project, self._expand, self._direct = kernels

    def forward(self, gradient, last_gradient, last_update, free, log_scale, new_log_scale, update):
        """One evaluation. Every argument is a device array.

        Args:
            gradient, last_gradient, last_update: ``wp.vec3`` [N].
            free: int32 [N], 1 for a free vertex and 0 for a pinned one.
            log_scale: float [3], logarithm of the step scale per axis after the previous iteration.
            new_log_scale: float [3], output. It may not alias ``log_scale``.
            update: ``wp.vec3`` [N], output, zero for pinned vertices.
        """
        d, n, padded, tiles, block = self.device, self.vertex_count, self.padded_count, self.tiles, self.block_dim
        self.peak.zero_()
        self.free_count.zero_()
        if self.cpu:
            wp.launch(gradient_peak_serial, dim=self.parts, inputs=[gradient, free, n],
                      outputs=[self.peak, self.free_count], device=d)
            wp.launch(gradient_squares_serial, dim=self.parts, inputs=[gradient, free, n, self.peak],
                      outputs=[self.squares], device=d)
        else:
            wp.launch_tiled(gradient_peak, dim=[self.parts], inputs=[gradient, free, n],
                            outputs=[self.peak, self.free_count], block_dim=PART, device=d)
            wp.launch_tiled(gradient_squares, dim=[self.parts], inputs=[gradient, free, n, self.peak],
                            outputs=[self.squares], block_dim=PART, device=d)
        wp.launch(gradient_rms, dim=1, inputs=[self.peak, self.squares, self.free_count], outputs=[self.rms],
                  device=d)
        wp.launch(make_features, dim=n, inputs=[gradient, last_gradient, last_update, free, self.rms, log_scale],
                  outputs=[self.features], device=d)
        if self.cpu:
            r = self._rows
            wp.launch_tiled(self._encode, dim=[tiles], inputs=[self.features, self.w1, self.b1, self.w2, self.b2],
                            outputs=[self.h0], block_dim=block, device=d)
            wp.launch(layer_norm, dim=padded, inputs=[r["h0"], self.gamma1, self.beta1], outputs=[r["v"]], device=d)
            wp.launch(neighbour_mean, dim=(padded, WIDTH), inputs=[self.v, self.neighbours, self.inverse_degree],
                      outputs=[self.mean], device=d)
            wp.launch_tiled(self._project, dim=[tiles], inputs=[self.mean, self.h0, self.wp_, self.bp],
                            outputs=[self.h1], block_dim=block, device=d)
            wp.launch(layer_norm, dim=padded, inputs=[r["h1"], self.ones, self.zeros], outputs=[r["x"]], device=d)
            wp.launch_tiled(self._expand, dim=[tiles], inputs=[self.x, self.w3, self.b3, self.w4, self.b4, 6],
                            outputs=[self.h2], block_dim=block, device=d)
            wp.launch(add_layer_norm, dim=padded, inputs=[r["h1"], r["h2"]], outputs=[r["normed"]], device=d)
        else:
            wp.launch_tiled(self._encode, dim=[tiles],
                            inputs=[self.features, self.w1, self.b1, self.w2, self.b2, self.gamma1, self.beta1],
                            outputs=[self.h0, self.v], block_dim=block, device=d)
            wp.launch(neighbour_mean, dim=(padded, WIDTH), inputs=[self.v, self.neighbours, self.inverse_degree],
                      outputs=[self.mean], device=d)
            wp.launch_tiled(self._project, dim=[tiles],
                            inputs=[self.mean, self.h0, self.wp_, self.bp, self.ones, self.zeros],
                            outputs=[self.h1, self.x], block_dim=block, device=d)
            wp.launch_tiled(self._expand, dim=[tiles],
                            inputs=[self.x, self.w3, self.b3, self.w4, self.b4, 6, self.h1],
                            outputs=[self.normed], block_dim=block, device=d)
        wp.launch(pool_sum, dim=(self.parts, WIDTH), inputs=[self.normed, n], outputs=[self.pool_parts], device=d)
        wp.launch(pool_total, dim=WIDTH, inputs=[self.pool_parts], outputs=[self.pooled], device=d)
        wp.launch_tiled(self._direct, dim=[tiles], inputs=[self.normed, self.d1, self.bd1, self.d2, self.bd2],
                        outputs=[self.direction], block_dim=block, device=d)
        wp.launch(scale_hidden, dim=WIDTH, inputs=[self.pooled, float(n), self.s1, self.bs1],
                  outputs=[self.scale_hidden], device=d)
        wp.launch(scale_control, dim=self.scales, inputs=[self.scale_hidden, self.s2, self.bs2, log_scale],
                  outputs=[new_log_scale], device=d)
        wp.launch(make_update, dim=n, inputs=[self.direction, free, new_log_scale], outputs=[update], device=d)
