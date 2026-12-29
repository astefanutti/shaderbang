# SPDX-License-Identifier: Apache-2.0
#
# The NeDO network on CUDA, in four kernels whose activations stay in registers.
#
# The architecture and the input conventions follow the NeDO reference implementation
# (https://github.com/zhojyu/nedo, Apache-2.0, files nedo/nn/network.py and nedo/nn/fused.py), and the layout its
# fused Triton pass. The implementation is new: CUDA snippets (wp.func_native) with inline PTX tensor-core instructions.

"""Forward pass of the NeDO network. It needs a CUDA device of compute capability 8.0 or newer (`check_device`).

The network turns the gradient of the incremental potential into a position update. Per vertex it reads nine
numbers: the gradient, the gradient of the previous iteration (both divided by the root mean square of the
current gradient over the free vertices, or by more: `MOST_READ`) and the update that was applied in the previous
iteration (divided by the previous step scale), each soft-clipped to +-10. It returns a direction per vertex, bounded by
tanh, and the logarithm of one step scale per world axis, shared by all vertices::

    features -> Linear(9, 96) -> SiLU -> Linear(96, 96)                  = h0
    v  = LayerNorm(h0)
    h1 = h0 + Linear(96, 96)(mean of v over the 1-ring and the vertex)
    h2 = h1 + Linear(384, 96)(GELU(Linear(96, 384)(LayerNorm(h1))))
    n  = LayerNorm(h2)
    direction = tanh(Linear(96, 3)(SiLU(Linear(96, 96)(n))))
    control   = Linear(96, 3)(SiLU(Linear(96, 96)(mean of n over all vertices)))
    log_scale = clamp(log_scale + 2 tanh(control / 2) - 1, MIN_LOG_SCALE, MAX_LOG_SCALE)
    update    = exp(log_scale) * direction        (zero for pinned vertices)

The pass is four kernels:

  reduce : per part of the vertices, the largest |gradient| component, the sum of the squared components divided by
           that peak, and the number of free vertices; part 0 also zeroes the pool and its NaN flag.
  encode : every warp derives the gradient's RMS from the parts (same order everywhere: same bits); then per warp of
           16 vertices the features, h0 and v (both stored as float16: `update` reads them).
  update : h1 (the neighbour sums in float32), h2 (64 inner channels at a time) and n; the pool adds n's columns,
           per block, into int64 fixed point (exact, so in any order: the same bits every run; a column sum that
           is not finite sets the NaN flag instead); direction, stored as float32.
  finish : every block derives the pooled mean (NaN if the flag is set: the step scales then go to their floor), the
           scale head and the new log scale (block 0 stores it), then the update of the vertices of its rows.

How a matrix product is done. A warp owns 16 vertices and holds their activations as fragments of the PTX
instruction ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` (16 x 16 float16 times 16 x 8 float16, plus a
16 x 8 float32 accumulator). Lane ``4 g + t`` (g = 0..7, t = 0..3) holds:

  accumulator of the 8 columns 8 j .. 8 j + 7:  rows g and g + 8, columns 8 j + 2 t and 8 j + 2 t + 1 (4 floats);
  A fragment of the 16 columns 16 s .. 16 s + 15: rows g and g + 8, columns 16 s + 2 t, + 1, and 16 s + 8 + 2 t, + 1
           (4 registers of two float16 each, low half first, in the order row g, row g + 8, row g, row g + 8);
  B fragment (weights, ``[in, out]``): rows 16 s + 2 t, + 1, + 8, + 9 of column 8 j + g (2 registers).

So the accumulators of two neighbouring 8-column groups are, once converted to float16, the A fragment of the next
product: the activations never leave the registers between layers. The rows of a layer norm are spread over the
four lanes of a quad (t = 0..3) and summed with two shuffles. The weights are rearranged on the host into B-fragment
order (`_fragments`), so that a lane reads its 8 bytes of a 16 x 8 block in one load.

Numerics. Products take float16 inputs and add in float32; biases, residuals, layer norms
(two-pass) and the neighbour sums are float32.

What a reader must know to change it:
  * the CUDA code is text: Warp passes it to NVRTC unparsed (`wp.func_native`); a typo shows up as a compile error
    at the first launch. Arguments are visible in the snippet under the names of the Python stub; arrays as
    ``wp::array_t`` (``.data`` is the pointer). The snippet bodies sit inside ``#if defined(__CUDA_ARCH__)``, so
    that a CPU build of the module compiles to nothing.
  * the snippets read ``threadIdx.x`` and ``blockIdx.x`` themselves: they rely on `wp.launch_tiled` making one
    one-dimensional CUDA block per tile, as Warp 1.17 does by default (the kernels' ``wp.tid()`` is unused).
    ``max_blocks`` must not be set on these launches.
  * every kernel is launched with `BLOCK` threads and declares it as its module's block size
    (``module_options``): in Warp 1.17 a module loaded with two block sizes can fail on a fresh compile.
  * shapes are fixed: width 96, MLP 384, 9 inputs, 3 step scales; `update` uses 26.6 KB of static shared memory.
"""

import numpy as np
import warp as wp

from .weights import WIDTH

BLOCK = 128
ROWS = 64            # rows per block of `encode` and `update`: 4 warps x 16
FINISH_ROWS = 512    # rows per block of `finish`
MIN_LOG_SCALE = -15.25
"""Floor of the step scales: 2.4e-7 m per iteration, float32's step for a place 2 to 4 m from the origin (2^-22 m).
Rounding drops shorter steps: with a lower scale an axis stands still whatever the network asks while the others move."""
MAX_LOG_SCALE = -2.3
"""Ceiling of the step scales: 0.1 m per iteration, above what motion asks for. Without it one
absurd position (a vertex 10 m away for a frame) drives the scales so high that the cloth tears itself apart, even
after the position is put back."""
MOST_READ = 5.0
"""Largest component of a gradient that the network is given, in root mean squares of the whole. A vertex with a larger
one has its gradients, this iteration's and the last, divided by as much more: the direction stays.
A few vertices can have hundreds, where a webbing much stiffer than the cloth is held and all else is at rest. The soft
clip leaves their components at +-10, and to those the network answers uphill: the force grows, the scales with it, and
the sheet bursts from there."""

UPDATE_REGISTERS = 208
"""Registers a thread of `k_update` may use. Left to itself the compiler makes a slower kernel of the same results."""

f16 = wp.float16


def check_device(device):
    """The Warp device ``device`` (None: the current one); a RuntimeError when the network cannot run on it."""
    d = wp.get_device(device)
    if not d.is_cuda:
        raise RuntimeError(f"The NeDO network runs on an NVIDIA GPU only (CUDA, compute capability 8.0 or newer: "
                           f"RTX 30 series, Jetson Orin); the device is {d}")
    if d.arch < 80:  # the instruction mma.sync.m16n8k16 with float16 inputs
        raise RuntimeError(f"The NeDO network needs a GPU of compute capability 8.0 or newer (RTX 30 series, Jetson "
                           f"Orin); {d.name} has {d.arch // 10}.{d.arch % 10}")
    return d


PRELUDE = r"""
#ifndef NAT_PRELUDE
#define NAT_PRELUDE
#define NAT_FULL 0xffffffffu
#define NAT_MMA(c, a, b0, b1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
    : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]) \
    : "r"((a)[0]), "r"((a)[1]), "r"((a)[2]), "r"((a)[3]), "r"(b0), "r"(b1))
#define NAT_PACK(out, lo, hi) { unsigned short _l, _h; const float _lo = (lo), _hi = (hi); \
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(_l) : "f"(_lo)); asm("cvt.rn.f16.f32 %0, %1;" : "=h"(_h) : "f"(_hi)); \
    out = (unsigned int)_l | ((unsigned int)_h << 16); }
#define NAT_UNPACK(w, lo, hi) { const unsigned int _w = (w); \
    unsigned short _l = (unsigned short)(_w & 0xffffu), _h = (unsigned short)(_w >> 16); \
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(_l)); asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(_h)); }
#define NAT_ID(v) (v)
#define NAT_SILU(v) ((v) / (1.0f + expf(-(v))))
#define NAT_GELU(v) (0.5f * (v) * (1.0f + erff((v) * 0.7071067811865476f)))
/* acc[NT][4] = bias row B (columns 8j + 2t, + 1) */
#define NAT_BIAS(acc, B, NT) _Pragma("unroll") for (int _j = 0; _j < (NT); ++_j) { \
    const float _b0 = (B)[8 * _j + 2 * t], _b1 = (B)[8 * _j + 2 * t + 1]; \
    acc[_j][0] = _b0; acc[_j][1] = _b1; acc[_j][2] = _b0; acc[_j][3] = _b1; }
/* acc[NT][4] += a[KS][4] x W, W in fragment order [KS][NT][32 lanes] (uint2) */
#define NAT_LAYER(acc, a, W, KS, NT) _Pragma("unroll") for (int _s = 0; _s < (KS); ++_s) \
    _Pragma("unroll") for (int _j = 0; _j < (NT); ++_j) { \
        const uint2 _b = __ldg((W) + (_s * (NT) + _j) * 32 + lane); NAT_MMA(acc[_j], a[_s], _b.x, _b.y); }
/* A fragments a[KS][4] from accumulators acc[2 KS][4], through F */
#define NAT_TO_A(a, acc, KS, F) _Pragma("unroll") for (int _s = 0; _s < (KS); ++_s) { \
    NAT_PACK(a[_s][0], F(acc[2 * _s][0]), F(acc[2 * _s][1])); \
    NAT_PACK(a[_s][1], F(acc[2 * _s][2]), F(acc[2 * _s][3])); \
    NAT_PACK(a[_s][2], F(acc[2 * _s + 1][0]), F(acc[2 * _s + 1][1])); \
    NAT_PACK(a[_s][3], F(acc[2 * _s + 1][2]), F(acc[2 * _s + 1][3])); }
#define NAT_QUAD_SUM(x) { x += __shfl_xor_sync(NAT_FULL, x, 1); x += __shfl_xor_sync(NAT_FULL, x, 2); }
/* layer norm of the two rows held by a quad (q 0-1: row g, q 2-3: row g + 8), two-pass, in place */
#define NAT_NORM(acc) { float _sa = 0.f, _sb = 0.f; \
    _Pragma("unroll") for (int _j = 0; _j < 12; ++_j) { _sa += acc[_j][0] + acc[_j][1]; _sb += acc[_j][2] + acc[_j][3]; } \
    NAT_QUAD_SUM(_sa); NAT_QUAD_SUM(_sb); \
    const float _ma = _sa * (1.0f / 96.0f), _mb = _sb * (1.0f / 96.0f); float _qa = 0.f, _qb = 0.f; \
    _Pragma("unroll") for (int _j = 0; _j < 12; ++_j) { acc[_j][0] -= _ma; acc[_j][1] -= _ma; acc[_j][2] -= _mb; \
        acc[_j][3] -= _mb; _qa += acc[_j][0] * acc[_j][0] + acc[_j][1] * acc[_j][1]; \
        _qb += acc[_j][2] * acc[_j][2] + acc[_j][3] * acc[_j][3]; } \
    NAT_QUAD_SUM(_qa); NAT_QUAD_SUM(_qb); \
    const float _ca = 1.0f / sqrtf(_qa * (1.0f / 96.0f) + 1.0e-5f), _cb = 1.0f / sqrtf(_qb * (1.0f / 96.0f) + 1.0e-5f); \
    _Pragma("unroll") for (int _j = 0; _j < 12; ++_j) { acc[_j][0] *= _ca; acc[_j][1] *= _ca; acc[_j][2] *= _cb; \
        acc[_j][3] *= _cb; } }
#endif
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
"""

REDUCE = r"""
#if defined(__CUDA_ARCH__)
""" + PRELUDE + r"""
    const float* G = reinterpret_cast<const float*>(gradient.data);
    const int* F = free.data;
    float* S = stat.data;
    __shared__ float red[2][4];
    const int p = blockIdx.x;
    const int start = p * part_rows, stop = min(start + part_rows, n);
    float m = 0.f, c = 0.f;
    for (int i = start + threadIdx.x; i < stop; i += blockDim.x)
        if (F[i] != 0) {
            m = fmaxf(m, fmaxf(fmaxf(fabsf(G[3 * i]), fabsf(G[3 * i + 1])), fabsf(G[3 * i + 2])));
            c += 1.f;
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(NAT_FULL, m, o)); c += __shfl_xor_sync(NAT_FULL, c, o); }
    if (lane == 0) { red[0][warp] = m; red[1][warp] = c; }
    __syncthreads();
    m = fmaxf(fmaxf(red[0][0], red[0][1]), fmaxf(red[0][2], red[0][3]));
    c = ((red[1][0] + red[1][1]) + red[1][2]) + red[1][3];
    __syncthreads();
    const float d = m > 0.f ? m : 1.f;
    float s = 0.f;
    for (int i = start + threadIdx.x; i < stop; i += blockDim.x)
        if (F[i] != 0) {
            const float x = G[3 * i] / d, y = G[3 * i + 1] / d, z = G[3 * i + 2] / d;
            s += x * x + y * y + z * z;
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(NAT_FULL, s, o);
    if (lane == 0) red[0][warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        S[p] = m;
        S[parts + p] = ((red[0][0] + red[0][1]) + red[0][2]) + red[0][3];
        S[2 * parts + p] = c;
    }
    if (p == 0 && threadIdx.x < 97) pool.data[threadIdx.x] = 0;   /* the 96 column sums and the NaN flag */
#endif
"""

ENCODE = r"""
#if defined(__CUDA_ARCH__)
""" + PRELUDE + r"""
    const float* S = stat.data;
    /* the RMS of the gradient over the free vertices: every warp, in the same order */
    float pk = 0.f;
    for (int q = lane; q < parts; q += 32) pk = fmaxf(pk, S[q]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) pk = fmaxf(pk, __shfl_xor_sync(NAT_FULL, pk, o));
    const float dv = pk > 0.f ? pk : 1.f;
    float tot = 0.f, fc = 0.f;
    for (int q = lane; q < parts; q += 32) { const float r = S[q] / dv; tot += S[parts + q] * r * r; fc += S[2 * parts + q]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { tot += __shfl_xor_sync(NAT_FULL, tot, o); fc += __shfl_xor_sync(NAT_FULL, fc, o); }
    float r = fmaxf(pk * sqrtf(fmaxf(tot / fmaxf(3.0f * fc, 1.0f), 1.1754943508222875e-38f)), 1.1754943508222875e-38f);
    if (!isfinite(tot)) r = tot;
    if (blockIdx.x == 0 && threadIdx.x == 0) rms.data[0] = r;
    const float st0 = fmaxf(expf(log_scale.data[0]), 1.1754943508222875e-38f);
    const float st1 = fmaxf(expf(log_scale.data[1]), 1.1754943508222875e-38f);
    const float st2 = fmaxf(expf(log_scale.data[2]), 1.1754943508222875e-38f);
    const float* G = reinterpret_cast<const float*>(gradient.data);
    const float* LG = reinterpret_cast<const float*>(last_gradient.data);
    const float* LU = reinterpret_cast<const float*>(last_update.data);
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16;
    unsigned int af[1][4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = r0 + g + 8 * half;
        float f[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) f[k] = 0.f;
        if (row < n && free.data[row] != 0) {
            const float own = fmaxf(fmaxf(fabsf(G[3 * row]), fabsf(G[3 * row + 1])), fabsf(G[3 * row + 2]));
            const float unit = own > MOST_READ * r ? own / MOST_READ : r;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                f[k] = 10.0f * tanhf(G[3 * row + k] / unit * 0.1f);
                f[3 + k] = 10.0f * tanhf(LG[3 * row + k] / unit * 0.1f);
            }
            f[6] = 10.0f * tanhf(LU[3 * row] / st0 * 0.1f);
            f[7] = 10.0f * tanhf(LU[3 * row + 1] / st1 * 0.1f);
            f[8] = 10.0f * tanhf(LU[3 * row + 2] / st2 * 0.1f);
        }
        const float lo = t == 0 ? f[0] : t == 1 ? f[2] : t == 2 ? f[4] : f[6];
        const float hi = t == 0 ? f[1] : t == 1 ? f[3] : t == 2 ? f[5] : f[7];
        const float ex = t == 0 ? f[8] : 0.f;
        NAT_PACK(af[0][half], lo, hi);
        NAT_PACK(af[0][2 + half], ex, 0.f);
    }
    const uint2* W1 = reinterpret_cast<const uint2*>(w1f.data);
    const uint2* W2 = reinterpret_cast<const uint2*>(w2f.data);
    float u[12][4];
    NAT_BIAS(u, b1.data, 12);
    NAT_LAYER(u, af, W1, 1, 12);
    unsigned int a1[6][4];
    NAT_TO_A(a1, u, 6, NAT_SILU);
    NAT_BIAS(u, b2.data, 12);
    NAT_LAYER(u, a1, W2, 6, 12);
    unsigned int* H0 = reinterpret_cast<unsigned int*>(h0.data);
    unsigned int* V = reinterpret_cast<unsigned int*>(v.data);
    {
        unsigned int* pa = H0 + (size_t)(r0 + g) * 48 + t;
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            unsigned int wa, wb;
            NAT_PACK(wa, u[j][0], u[j][1]);
            NAT_PACK(wb, u[j][2], u[j][3]);
            pa[4 * j] = wa;
            pa[8 * 48 + 4 * j] = wb;
        }
    }
    NAT_NORM(u);
    {
        const float* GA = gamma.data;
        const float* BE = beta.data;
        unsigned int* pa = V + (size_t)(r0 + g) * 48 + t;
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int c0 = 8 * j + 2 * t;
            const float g0 = GA[c0], g1 = GA[c0 + 1], e0 = BE[c0], e1 = BE[c0 + 1];
            unsigned int wa, wb;
            NAT_PACK(wa, u[j][0] * g0 + e0, u[j][1] * g1 + e1);
            NAT_PACK(wb, u[j][2] * g0 + e0, u[j][3] * g1 + e1);
            pa[4 * j] = wa;
            pa[8 * 48 + 4 * j] = wb;
        }
    }
#endif
"""

UPDATE = r"""
#if defined(__CUDA_ARCH__)
""" + PRELUDE + r"""
    __shared__ float stash[4][12 * 4 * 32];   // h1 per warp, float32: 24 KB
    __shared__ float colsum[4][96];
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16;
    const int ra = r0 + g, rb = ra + 8;
    const unsigned int* V = reinterpret_cast<const unsigned int*>(v.data);
    const int* NB = neighbours.data;
    /* neighbour mean of v: float32 sums in slot order, over the slots that the mesh fills */
    const int slots = count.data[1];
    float sa[6][4], sb[6][4];
#pragma unroll
    for (int s = 0; s < 6; ++s)
#pragma unroll
        for (int q = 0; q < 4; ++q) { sa[s][q] = 0.f; sb[s][q] = 0.f; }
    for (int k = 0; k < slots; ++k) {
        const unsigned int* pa = V + (size_t)NB[k * padded + ra] * 48 + t;
        const unsigned int* pb = V + (size_t)NB[k * padded + rb] * 48 + t;
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            float x0, x1, x2, x3;
            NAT_UNPACK(__ldg(pa + 8 * s), x0, x1);
            NAT_UNPACK(__ldg(pa + 8 * s + 4), x2, x3);
            sa[s][0] += x0; sa[s][1] += x1; sa[s][2] += x2; sa[s][3] += x3;
            NAT_UNPACK(__ldg(pb + 8 * s), x0, x1);
            NAT_UNPACK(__ldg(pb + 8 * s + 4), x2, x3);
            sb[s][0] += x0; sb[s][1] += x1; sb[s][2] += x2; sb[s][3] += x3;
        }
    }
    unsigned int am[6][4];
    {
        const float ia = inverse_degree.data[ra], ib = inverse_degree.data[rb];
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            NAT_PACK(am[s][0], sa[s][0] * ia, sa[s][1] * ia);
            NAT_PACK(am[s][1], sb[s][0] * ib, sb[s][1] * ib);
            NAT_PACK(am[s][2], sa[s][2] * ia, sa[s][3] * ia);
            NAT_PACK(am[s][3], sb[s][2] * ib, sb[s][3] * ib);
        }
    }
    float h[12][4];
    NAT_BIAS(h, bp.data, 12);
    NAT_LAYER(h, am, reinterpret_cast<const uint2*>(wpf.data), 6, 12);
    {
        const unsigned int* pr = reinterpret_cast<const unsigned int*>(h0.data) + (size_t)ra * 48 + t;
        float* sh = stash[warp];
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            float x0, x1, y0, y1;
            NAT_UNPACK(pr[4 * j], x0, x1);
            NAT_UNPACK(pr[8 * 48 + 4 * j], y0, y1);
            h[j][0] += x0; h[j][1] += x1; h[j][2] += y0; h[j][3] += y1;
#pragma unroll
            for (int q = 0; q < 4; ++q) sh[(j * 4 + q) * 32 + lane] = h[j][q];
        }
    }
    NAT_NORM(h);
    unsigned int xa[6][4];
    NAT_TO_A(xa, h, 6, NAT_ID);
    /* the MLP, 64 inner channels at a time */
    const uint2* W3 = reinterpret_cast<const uint2*>(w3f.data);
    const uint2* W4 = reinterpret_cast<const uint2*>(w4f.data);
#pragma unroll
    for (int j = 0; j < 12; ++j) { h[j][0] = 0.f; h[j][1] = 0.f; h[j][2] = 0.f; h[j][3] = 0.f; }
    for (int c = 0; c < 6; ++c) {
        float u[8][4];
        NAT_BIAS(u, (b3.data + 64 * c), 8);
        NAT_LAYER(u, xa, (W3 + c * 1536), 6, 8);
        unsigned int ua[4][4];
        NAT_TO_A(ua, u, 4, NAT_GELU);
        NAT_LAYER(h, ua, (W4 + c * 1536), 4, 12);
    }
    {
        const float* B4 = b4.data;
        const float* sh = stash[warp];
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const float c0 = B4[8 * j + 2 * t], c1 = B4[8 * j + 2 * t + 1];
            h[j][0] += c0 + sh[(j * 4 + 0) * 32 + lane];
            h[j][1] += c1 + sh[(j * 4 + 1) * 32 + lane];
            h[j][2] += c0 + sh[(j * 4 + 2) * 32 + lane];
            h[j][3] += c1 + sh[(j * 4 + 3) * 32 + lane];
        }
    }
    NAT_NORM(h);
    /* the pool: column sums of the valid rows, per warp, then per block, then int64 fixed point */
    {
        const int n = count.data[0];   /* the mesh's rows: read here, where it is used */
        const float ka = ra < n ? 1.f : 0.f, kb = rb < n ? 1.f : 0.f;
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            float p0 = h[j][0] * ka + h[j][2] * kb, p1 = h[j][1] * ka + h[j][3] * kb;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(NAT_FULL, p0, o); p1 += __shfl_xor_sync(NAT_FULL, p1, o); }
            if (g == 0) { colsum[warp][8 * j + 2 * t] = p0; colsum[warp][8 * j + 2 * t + 1] = p1; }
        }
    }
    __syncthreads();
    if (threadIdx.x < 96) {
        const float s = ((colsum[0][threadIdx.x] + colsum[1][threadIdx.x]) + colsum[2][threadIdx.x]) + colsum[3][threadIdx.x];
        if (isfinite(s))
            atomicAdd(reinterpret_cast<unsigned long long*>(pool.data) + threadIdx.x,
                      (unsigned long long)llrint((double)s * 4294967296.0));
        else
            pool.data[96] = 1;   /* a NaN reached the pool: `finish` pools NaN */
    }
    /* the direction head */
    unsigned int an[6][4];
    NAT_TO_A(an, h, 6, NAT_ID);
    NAT_BIAS(h, bd1.data, 12);
    NAT_LAYER(h, an, reinterpret_cast<const uint2*>(d1f.data), 6, 12);
    NAT_TO_A(an, h, 6, NAT_SILU);
    float d[1][4];
    NAT_BIAS(d, bd2.data, 1);
    NAT_LAYER(d, an, reinterpret_cast<const uint2*>(d2f.data), 6, 1);
    if (t < 2) {
        float* D = direction.data;
        D[ra * 4 + 2 * t] = tanhf(d[0][0]);
        D[ra * 4 + 2 * t + 1] = tanhf(d[0][1]);
        D[rb * 4 + 2 * t] = tanhf(d[0][2]);
        D[rb * 4 + 2 * t + 1] = tanhf(d[0][3]);
    }
#endif
"""

FINISH = r"""
#if defined(__CUDA_ARCH__)
    const int n = count.data[0];
    __shared__ float pooled[96], hid[96], nls[3];
    const int tid = threadIdx.x;
    if (tid < 96)
        pooled[tid] = pool.data[96] != 0 ? __int_as_float(0x7fc00000)   /* NaN: the log scales go to their floor */
                                         : (float)((double)pool.data[tid] * (1.0 / 4294967296.0) / (double)n);
    __syncthreads();
    if (tid < 96) {
        float y = bs1.data[tid];
        for (int c = 0; c < 96; ++c) y += s1.data[c * 96 + tid] * pooled[c];
        hid[tid] = y / (1.0f + expf(-y));
    }
    __syncthreads();
    if (tid < 3) {
        float z = bs2.data[tid];
        for (int j = 0; j < 96; ++j) z += s2.data[tid * 96 + j] * hid[j];
        const float l = fminf(fmaxf(log_scale.data[tid] + 2.0f * tanhf(0.5f * z) - 1.0f, MIN_LOG_SCALE), MAX_LOG_SCALE);
        nls[tid] = l;
        if (blockIdx.x == 0) new_log_scale.data[tid] = l;
    }
    __syncthreads();
    const float e0 = expf(nls[0]), e1 = expf(nls[1]), e2 = expf(nls[2]);
    const float* D = direction.data;
    float* U = reinterpret_cast<float*>(update.data);
    const int stop = min(n, (int)(blockIdx.x + 1) * rows);
    for (int i = blockIdx.x * rows + tid; i < stop; i += blockDim.x) {
        float x = 0.f, y = 0.f, z = 0.f;
        if (free.data[i] != 0) { x = e0 * D[4 * i]; y = e1 * D[4 * i + 1]; z = e2 * D[4 * i + 2]; }
        U[3 * i] = x; U[3 * i + 1] = y; U[3 * i + 2] = z;
    }
#endif
"""


def _native(name, src, stub):
    stub.__qualname__ = stub.__name__ = name  # Warp keys functions by qualified name
    for constant in ("MIN_LOG_SCALE", "MAX_LOG_SCALE", "MOST_READ"):
        src = src.replace(constant, f"{globals()[constant]}f")
    return wp.func_native(src)(stub)


def _r(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], n: int, part_rows: int, parts: int,
       stat: wp.array[float], pool: wp.array[wp.int64]): ...


def _e(gradient: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3], last_update: wp.array[wp.vec3],
       free: wp.array[wp.int32], log_scale: wp.array[float], stat: wp.array[float], parts: int, n: int,
       w1f: wp.array[wp.uint16], b1: wp.array[float], w2f: wp.array[wp.uint16], b2: wp.array[float],
       gamma: wp.array[float], beta: wp.array[float], h0: wp.array2d[f16], v: wp.array2d[f16],
       rms: wp.array[float]): ...


def _u(v: wp.array2d[f16], neighbours: wp.array[wp.int32], padded: int, inverse_degree: wp.array[float],
       h0: wp.array2d[f16], wpf: wp.array[wp.uint16], bp: wp.array[float], w3f: wp.array[wp.uint16],
       b3: wp.array[float], w4f: wp.array[wp.uint16], b4: wp.array[float], d1f: wp.array[wp.uint16],
       bd1: wp.array[float], d2f: wp.array[wp.uint16], bd2: wp.array[float], count: wp.array[wp.int32],
       pool: wp.array[wp.int64], direction: wp.array[float]): ...


def _f(pool: wp.array[wp.int64], count: wp.array[wp.int32], s1: wp.array[float], bs1: wp.array[float],
       s2: wp.array[float], bs2: wp.array[float], log_scale: wp.array[float], new_log_scale: wp.array[float],
       direction: wp.array[float], free: wp.array[wp.int32], update: wp.array[wp.vec3], rows: int): ...


nat_reduce = _native("nedo_native_reduce", REDUCE, _r)
nat_encode = _native("nedo_native_encode", ENCODE, _e)
nat_update = _native("nedo_native_update", UPDATE, _u)
nat_finish = _native("nedo_native_finish", FINISH, _f)


@wp.kernel(enable_backward=False, module="unique", module_options={"block_dim": BLOCK})
def k_reduce(gradient: wp.array[wp.vec3], free: wp.array[wp.int32], n: int, part_rows: int, parts: int,
             stat: wp.array[float], pool: wp.array[wp.int64]):
    _b, _l = wp.tid()
    nat_reduce(gradient, free, n, part_rows, parts, stat, pool)


@wp.kernel(enable_backward=False, module="unique", module_options={"block_dim": BLOCK})
def k_encode(gradient: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3], last_update: wp.array[wp.vec3],
             free: wp.array[wp.int32], log_scale: wp.array[float], stat: wp.array[float], parts: int, n: int,
             w1f: wp.array[wp.uint16], b1: wp.array[float], w2f: wp.array[wp.uint16], b2: wp.array[float],
             gamma: wp.array[float], beta: wp.array[float], h0: wp.array2d[f16], v: wp.array2d[f16],
             rms: wp.array[float]):
    _b, _l = wp.tid()
    nat_encode(gradient, last_gradient, last_update, free, log_scale, stat, parts, n, w1f, b1, w2f, b2, gamma, beta,
               h0, v, rms)


@wp.kernel(enable_backward=False, module="unique", module_options={"block_dim": BLOCK},
           cuda_max_registers=UPDATE_REGISTERS)
def k_update(v: wp.array2d[f16], neighbours: wp.array[wp.int32], padded: int,
             inverse_degree: wp.array[float], h0: wp.array2d[f16], wpf: wp.array[wp.uint16], bp: wp.array[float],
             w3f: wp.array[wp.uint16], b3: wp.array[float], w4f: wp.array[wp.uint16], b4: wp.array[float],
             d1f: wp.array[wp.uint16], bd1: wp.array[float], d2f: wp.array[wp.uint16], bd2: wp.array[float],
             count: wp.array[wp.int32], pool: wp.array[wp.int64], direction: wp.array[float]):
    _b, _l = wp.tid()
    nat_update(v, neighbours, padded, inverse_degree, h0, wpf, bp, w3f, b3, w4f, b4, d1f, bd1, d2f, bd2, count,
               pool, direction)


@wp.kernel(enable_backward=False, module="unique", module_options={"block_dim": BLOCK})
def k_finish(pool: wp.array[wp.int64], count: wp.array[wp.int32], s1: wp.array[float], bs1: wp.array[float],
             s2: wp.array[float], bs2: wp.array[float], log_scale: wp.array[float], new_log_scale: wp.array[float],
             direction: wp.array[float], free: wp.array[wp.int32], update: wp.array[wp.vec3], rows: int):
    _b, _l = wp.tid()
    nat_finish(pool, count, s1, bs1, s2, bs2, log_scale, new_log_scale, direction, free, update, rows)


def _fragments(w):
    """``w`` [K, N] (K a multiple of 16, N of 8) as B fragments of mma.m16n8k16, float16: [K/16, N/8, 32 lanes, 4]
    with lane 4 g + t holding w[16 s + 2 t + (0, 1, 8, 9), 8 j + g]."""
    K, N = w.shape
    h = np.asarray(w, dtype=np.float64).astype(np.float16)
    out = np.zeros((K // 16, N // 8, 32, 4), dtype=np.float16)
    s = np.arange(K // 16)[:, None]
    j = np.arange(N // 8)[None, :]
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for q, dk in enumerate((0, 1, 8, 9)):
            out[:, :, lane, q] = h[s * 16 + 2 * t + dk, j * 8 + g]
    return out


def _folded(weights):
    """Weights as ``[in, out]`` float64 and biases, with the affine part of a preceding layer norm folded in."""
    w64 = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    def linear(name, norm=None):
        w = w64[name + ".weight"].T.copy()
        b = w64[name + ".bias"].copy()
        if norm is not None:
            b = b + w64[norm + ".bias"] @ w
            w = w64[norm + ".weight"][:, None] * w
        return w, b

    P = {}
    P["w1"], P["b1"] = linear("input_encoder.0")
    P["w2"], P["b2"] = linear("input_encoder.2")
    P["g1"], P["be1"] = w64["blocks.0.norm1.weight"], w64["blocks.0.norm1.bias"]
    P["wp"], P["bp"] = linear("blocks.0.projection")
    P["w3"], P["b3"] = linear("blocks.0.mlp.0", norm="blocks.0.norm2")
    P["w4"], P["b4"] = linear("blocks.0.mlp.2")
    P["d1"], P["bd1"] = linear("direction_head.0", norm="output_norm")
    P["d2"], P["bd2"] = linear("direction_head.2")
    P["s1"], P["bs1"] = linear("scale_head.0", norm="output_norm")
    P["s2"], P["bs2"] = linear("scale_head.2")
    return P


class NedoNetwork:
    """The network with its weights (`weights.load_nedw`) and the neighbours of the vertices, on one device.

    Args:
        weights: the tensors by name.
        edges: int [E, 2] of the mesh.
        vertex_count: rows of the arrays given to `forward`.
        mesh_count: the mesh's vertices are the first ``mesh_count`` rows (default: all of them); the others are spare
            rows, outside the pool and with no neighbours.
        slots: fewest neighbours a vertex, itself included, has room for in the table (see `recut`).
    """

    def __init__(self, weights: dict, edges: np.ndarray, vertex_count: int, *, mesh_count: int | None = None,
                 slots: int = 0, device=None):
        self.device = d = check_device(device)
        self.vertex_count = n = int(vertex_count)
        self.padded_count = padded = (n + ROWS - 1) // ROWS * ROWS
        self.tiles = padded // ROWS
        P = _folded(weights)

        def frags(w):
            return wp.array(np.ascontiguousarray(_fragments(w)).reshape(-1).view(np.uint16), dtype=wp.uint16, device=d)

        def f32(a):
            return wp.array(np.ascontiguousarray(a, dtype=np.float32).reshape(-1), dtype=float, device=d)

        def pad(a, rows=None, cols=None):
            out = np.zeros((rows or a.shape[0], cols or a.shape[1]))
            out[:a.shape[0], :a.shape[1]] = a
            return out

        self.w1f, self.b1 = frags(pad(P["w1"], rows=16)), f32(P["b1"])
        self.w2f, self.b2 = frags(P["w2"]), f32(P["b2"])
        self.gamma, self.beta = f32(P["g1"]), f32(P["be1"])
        self.wpf, self.bp = frags(P["wp"]), f32(P["bp"])
        f3 = _fragments(P["w3"]).reshape(6, 6, 8, 32, 4).transpose(1, 0, 2, 3, 4)  # by chunk of 64 inner channels
        self.w3f = wp.array(np.ascontiguousarray(f3).reshape(-1).view(np.uint16), dtype=wp.uint16, device=d)
        self.b3 = f32(P["b3"])
        self.w4f, self.b4 = frags(P["w4"]), f32(P["b4"])
        self.d1f, self.bd1 = frags(P["d1"]), f32(P["bd1"])
        self.d2f, self.bd2 = frags(pad(P["d2"], cols=8)), f32(pad(P["bd2"][None, :], cols=8)[0])
        self.s1 = f32(P["s1"])            # [in, out]: thread j reads column j
        self.bs1 = f32(P["bs1"])
        self.s2 = f32(P["s2"].T)          # [3, 96]
        self.bs2 = f32(P["bs2"])

        # Neighbour table, slot-major [degree, padded]: both directions of every edge and the vertex itself; unused
        # slots hold `padded`, a row of `v` that stays zero.
        self.mesh_count = m = n if mesh_count is None else int(mesh_count)
        table, inverse, degree = self._table(edges, m)
        self.degree = max(degree, int(slots))
        self._table_host = np.full((self.degree, padded), padded, dtype=np.int32)
        self._table_host[:degree] = table
        self._inverse_host = inverse
        self.neighbours = wp.array(self._table_host.reshape(-1), dtype=wp.int32, device=d)
        self.inverse_degree = wp.array(inverse, dtype=float, device=d)

        # the parts' size follows the mesh's vertex count (spare rows add parts of nothing): the same mesh gives the
        # same sums with or without spare rows
        self.part_rows = max(256, 1 << max(0, int(np.ceil(np.log2(max(1, -(-m // 256)))))))
        self.parts = -(-n // self.part_rows)
        self.stat = wp.zeros(3 * self.parts, dtype=float, device=d)
        self.pool = wp.zeros(WIDTH + 1, dtype=wp.int64, device=d)  # column sums at 2^32, then the NaN flag
        self.h0 = wp.zeros((padded, WIDTH), dtype=f16, device=d)
        self.v = wp.zeros((padded + 1, WIDTH), dtype=f16, device=d)
        self.direction = wp.zeros(4 * padded, dtype=float, device=d)
        self.rms = wp.zeros(1, dtype=float, device=d)
        self.count = wp.array([m, degree], dtype=wp.int32, device=d)
        """The number of the mesh's vertices, read by UPDATE and FINISH on the device, and the slots that its vertex of
        most neighbours fills, read by UPDATE."""

    def _table(self, edges, mesh_count):
        """The neighbour table [slots, padded] of the mesh's vertices, the inverses of their degrees, and the largest
        degree."""
        n, padded = int(mesh_count), self.padded_count
        edges = np.asarray(edges, dtype=np.int64)
        source = np.concatenate((edges[:, 0], edges[:, 1], np.arange(n)))
        target = np.concatenate((edges[:, 1], edges[:, 0], np.arange(n)))
        degree = np.bincount(target, minlength=n)
        order = np.argsort(target, kind="stable")
        source, target = source[order], target[order]
        start = np.concatenate(([0], np.cumsum(degree)))[:-1]
        slots = int(degree.max())
        table = np.full((slots, padded), padded, dtype=np.int32)
        table[np.arange(len(target)) - start[target], target] = source
        inverse = np.ones(padded, dtype=np.float32)
        inverse[:n] = 1.0 / degree
        return table, inverse, slots

    def _write(self, table, inverse, mesh_count):
        full = np.full((self.degree, self.padded_count), self.padded_count, dtype=np.int32)
        full[:len(table)] = table
        self._table_host, self._inverse_host = full, inverse
        self.neighbours.assign(self._table_host.reshape(-1))
        self.inverse_degree.assign(inverse)
        self.count.assign([int(mesh_count), len(table)])
        self.mesh_count = int(mesh_count)

    def recut(self, edges, mesh_count: int, *, adjacency_offsets=None, adjacency=None, moved=None) -> bool:
        """Go on with another mesh on the same rows: its ``edges`` and its ``mesh_count`` vertices (at most
        ``vertex_count``). Every array keeps its place on the device, so that a captured graph goes on. With
        ``moved`` (the vertices whose neighbours changed, all the new ones among them) and the mesh's sorted
        ``adjacency`` (CSR, ``adjacency_offsets``), only their slots are written again. Returns False, changing
        nothing, when a vertex has more neighbours than the table has slots."""
        if mesh_count > self.vertex_count:
            return False
        if moved is None:
            table, inverse, degree = self._table(edges, mesh_count)
            if degree > self.degree:
                return False
            self._write(table, inverse, mesh_count)
            return True
        moved = np.asarray(moved, dtype=np.int64)
        offsets = np.asarray(adjacency_offsets, dtype=np.int64)
        start, degree = offsets[moved], offsets[moved + 1] - offsets[moved]
        if len(moved) and int(degree.max()) + 1 > self.degree:
            return False
        # each column: the vertex's neighbours in order, then the vertex, then empty slots
        columns = np.full((len(moved), self.degree), self.padded_count, dtype=np.int32)
        row = np.repeat(np.arange(len(moved)), degree)
        slot = np.arange(int(degree.sum())) - np.repeat(np.cumsum(degree) - degree, degree)
        columns[row, slot] = np.asarray(adjacency)[np.repeat(start, degree) + slot]
        columns[np.arange(len(moved)), degree] = moved
        self._table_host[:, moved] = columns.T
        self._inverse_host[moved] = 1.0 / (degree + 1)
        self.neighbours.assign(self._table_host.reshape(-1))
        self.inverse_degree.assign(self._inverse_host)
        self.count.assign([int(mesh_count), int(np.diff(offsets).max()) + 1])
        self.mesh_count = int(mesh_count)
        return True

    def forward(self, gradient, last_gradient, last_update, free, log_scale, new_log_scale, update, sized_by=None):
        """One evaluation. Every argument is a device array.

        Args:
            gradient, last_gradient, last_update: ``wp.vec3`` [N].
            free: int32 [N], 1 for a free vertex and 0 for a pinned one.
            log_scale: float [3], logarithm of the step scale per axis after the previous iteration.
            new_log_scale: float [3], output. It may not alias ``log_scale``.
            update: ``wp.vec3`` [N], output, zero for pinned vertices.
            sized_by: ``wp.vec3`` [N], what the root mean square is taken of, when that is not ``gradient``.
        """
        d, n, padded, count = self.device, self.vertex_count, self.padded_count, self.count
        wp.launch_tiled(k_reduce, dim=[self.parts],
                        inputs=[gradient if sized_by is None else sized_by, free, n, self.part_rows, self.parts,
                                self.stat, self.pool],
                        block_dim=BLOCK, device=d)
        wp.launch_tiled(k_encode, dim=[self.tiles],
                        inputs=[gradient, last_gradient, last_update, free, log_scale, self.stat, self.parts, n,
                                self.w1f, self.b1, self.w2f, self.b2, self.gamma, self.beta, self.h0, self.v, self.rms],
                        block_dim=BLOCK, device=d)
        wp.launch_tiled(k_update, dim=[self.tiles],
                        inputs=[self.v, self.neighbours, padded, self.inverse_degree, self.h0, self.wpf,
                                self.bp, self.w3f, self.b3, self.w4f, self.b4, self.d1f, self.bd1, self.d2f, self.bd2,
                                count, self.pool, self.direction],
                        block_dim=BLOCK, device=d)
        wp.launch_tiled(k_finish, dim=[-(-n // FINISH_ROWS)],
                        inputs=[self.pool, count, self.s1, self.bs1, self.s2, self.bs2, log_scale, new_log_scale,
                                self.direction, free, update, FINISH_ROWS],
                        block_dim=BLOCK, device=d)
