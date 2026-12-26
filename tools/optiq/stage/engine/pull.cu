// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The pull to the vanilla output: the masked ray projection, the clip, the drift of the stream, the energy it adds.

#include "common.cuh"

namespace oqe {

// mask[row][t] = |D| > t_r: the tokens of a row beyond the bound of its tail, in the state of the error that D was built from
__global__ void k_mask_over(const float * D, int64_t T, const float * tvec, int64_t row0, uint8_t * mask) {
    const float t = tvec[row0 + blockIdx.x];
    const float * d = D + (size_t) blockIdx.x * T;
    uint8_t * m = mask + (size_t) blockIdx.x * T;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) m[i] = fabsf(d[i]) > t;
}

// Project on the surviving coordinates of a complete head, not before clipping.
// Every changing pass removes at least one coordinate, so at most head+1 passes
// are needed. Rejected coordinates never re-enter. Q and U are unscaled outputs;
// the bounds and returned pull are in the weighted residual's units.
__global__ void k_pull_ray_masked(const float * Q, float * U, const float * tail, uint8_t * keep,
        int64_t count, int head, float eps, int64_t first, int64_t row0,
        const float * tvec, const float * coeff, const uint8_t * starts,
        const uint8_t * active, unsigned long long * counts) {
    const int64_t t = blockIdx.x;
    const size_t base = (size_t) blockIdx.y * head * count;
    const float c = coeff ? coeff[first + t] : 1.0f;
    const bool bos = starts && starts[first + t];
    const bool normalized = !active || active[blockIdx.y];
    unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int r = threadIdx.x; r < head; r += blockDim.x) {
        const size_t i = base + (size_t) r * count + t;
        const float bound = tvec[row0 + blockIdx.y * head + r];
        const bool over = fabsf(U[i] * c) > bound;
        const bool masked = tail && fabsf(tail[i] * c) > bound;
        keep[i] = !bos && !masked;
        if (bos) { c2 += over; c3 += !over; }
        else c1 += masked;
    }
    __shared__ double dots[4], norms[4];
    __shared__ float alpha;
    __shared__ int changed;
    __syncthreads();
    for (int pass = 0; pass <= head; ++pass) {
        double dot = 0, norm = 0;
        for (int r = threadIdx.x; r < head; r += blockDim.x) {
            const size_t i = base + (size_t) r * count + t;
            if (keep[i]) {
                const double q = Q[i], v = q - U[i];
                dot += q * v; norm += v * v;
            }
        }
        for (int k = 16; k; k >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, k);
            norm += __shfl_down_sync(0xffffffff, norm, k);
        }
        if ((threadIdx.x & 31) == 0) { dots[threadIdx.x / 32] = dot; norms[threadIdx.x / 32] = norm; }
        __syncthreads();
        if (threadIdx.x == 0) {
            dot = norm = 0;
            for (int k = 0; k < 4; ++k) { dot += dots[k]; norm += norms[k]; }
            // Preserve the original BF16-output target when a positive ray
            // solution is unavailable. Orthogonality is promised only for
            // the nondegenerate, positive solution, not this explicit fallback.
            float a = normalized && norm > (double) head * eps && dot > 0 ? (float) (dot / norm) : 1.0f;
            alpha = a > 0 && isfinite(a) ? a : 1.0f;
            changed = 0;
        }
        __syncthreads();
        for (int r = threadIdx.x; r < head; r += blockDim.x) {
            const size_t i = base + (size_t) r * count + t;
            const float u = c * fmaf(-alpha, Q[i] - U[i], Q[i]);
            if (keep[i] && (!isfinite(u) || fabsf(u) > tvec[row0 + blockIdx.y * head + r])) {
                keep[i] = 0; ++c0; atomicExch(&changed, 1);
            }
        }
        __syncthreads();
        if (!changed) break;
    }
    for (int r = threadIdx.x; r < head; r += blockDim.x) {
        const size_t i = base + (size_t) r * count + t;
        U[i] = keep[i] ? c * fmaf(-alpha, Q[i] - U[i], Q[i]) : 0.0f;
    }
    atomicAdd(counts, c0); atomicAdd(counts + 1, c1);
    atomicAdd(counts + 2, c2); atomicAdd(counts + 3, c3);
}

// Sum the unweighted pull energy, then weight U for A' (c U). Each row's
// token tiles are submitted in order on the same stream.
__global__ void k_pull_ray_stats(float * U, int64_t count, int64_t first, const float * coeff, double * sum) {
    __shared__ double sh[256];
    double s = 0;
    for (int64_t t = threadIdx.x; t < count; t += blockDim.x) {
        float & u = U[(size_t) blockIdx.x * count + t];
        s += double(u) * u;
        if (coeff) u *= coeff[first + t];
    }
    sh[threadIdx.x] = s; __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) sum[blockIdx.x] += sh[0];
}

// The pull of a token that cannot be pulled is zero: u (the pull of the row, [row][T]) is beyond t_r by itself, or the token is masked (the tail did
// not bring it inside), or it is the first token of its sequence (first: the sink, never pulled). count[0]: the pairs left out by the first, count[1]:
// by the second only; of the first tokens count[2]: those the first rule would have left out anyway, count[3]: those it would have kept
__global__ void k_pull_clip(float * U, int64_t T, const float * tvec, int64_t row0, const uint8_t * mask, const uint8_t * first, unsigned long long * count) {
    const float t = tvec[row0 + blockIdx.x];
    float * u = U + (size_t) blockIdx.x * T;
    const uint8_t * m = mask ? mask + (size_t) blockIdx.x * T : nullptr;
    unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) {
        const bool a = fabsf(u[i]) > t, b = m && m[i], f = first && first[i];
        if (f) { u[i] = 0.0f; c2 += a; c3 += !a; continue; }
        if (a || b) { u[i] = 0.0f; c0 += a; c1 += !a && b; }
    }
    atomicAdd(&count[0], c0);
    atomicAdd(&count[1], c1);
    atomicAdd(&count[2], c2);
    atomicAdd(&count[3], c3);
}

// D[row][t0 + t] += S[t][row] for a tile of tokens: the distance of the stream where the tensor writes into it; S the tile [tt][rc] in bf16 (the
// columns of the rows of the chunk), D the chunk [rc][T]
__global__ void k_add_drift(float * D, const uint16_t * S, int64_t T, int64_t rc, int64_t t0, int64_t tt) {
    const int64_t total = rc * tt;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t row = i / tt, t = i % tt;
        D[row * T + t0 + t] += __uint_as_float((uint32_t) S[t * rc + row] << 16);
    }
}

// The pull to the vanilla output enters the energy of a row and not its tail. With u the part of the output error that the upstream put on the
// tokens (c W Ad') and D the error of the tensor itself, the energy of the whole is  mean (D + u)^2 = mean D^2 + 2 e . v + mean u^2,  v = the linear
// term the descent already has (v = (c A)' u / TO): the objective of a row is evaluated on D alone (the tail, J, the broken tokens: what the rounding
// of this tensor does) and this adds the rest to its k2. E: the error rows of the launch, [rc][n]; u2: the sum of u^2 of every row of the slice
__global__ void k_pull_k2(const float * E, int n, const float * V, const int * rowmap, int64_t row0, const double * u2, int64_t TO, robj * out) {
    __shared__ double sh[32];
    const int row = rowmap ? rowmap[blockIdx.x] : (int) (row0 + blockIdx.x);
    const float * e = E + (size_t) blockIdx.x * n;
    const float * v = V + (size_t) row * n;
    double s = 0;
    for (int l = threadIdx.x; l < n; l += blockDim.x) s += (double) e[l] * v[l];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += sh[i];
        out[blockIdx.x].k2 += 2.0 * t + u2[row] / (double) TO;
    }
}

}  // namespace oqe
