// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The J descent on the codes of the K and legacy types (the tail of the distribution of D).

#include "common.cuh"

namespace oqe {

// ---------------------------------------------------------------- J descent for rows with broken tokens
//
// at the current point the linearised change of J (sides weighted by pi) along a change dD_t = c_t A_t . de is
// sum_t w1_t dD_t + 1/2 sum_t w2_t dD_t^2 with the tilted weights; with gJ = A' (c w1) and hJ = diag(A' (c^2 w2) A)
// a code move of element l by delta has the second order change delta gJ_l + 1/2 delta^2 hJ_l. Every element takes
// its best move; the whole batch is verified on the exact J by the host and halved when it does not improve.

__device__ __forceinline__ float j_gain(const oq_fmt & F, float deff, float gj, float hj, int q, int & bdq) {
    float best = 0;
    bdq = 0;
    if (F.grid) return 0.0f;           // (the code of a weight of a grid type is part of an entry of the codebook: it does not move alone)
    for (int dq = -1; dq <= 1; dq += 2) {
        const int nq = q + dq;
        if (nq < 0 || nq > F.nmax) continue;
        const float del = deff * oq_dv(F, q, dq);
        const float df = del * gj + 0.5f * del * del * hj;
        if (df < best) { best = df; bdq = dq; }
    }
    return -best;                       // predicted gain, >= 0
}

__global__ void k_j_maxgain(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const uint8_t * Q,
                            const uint8_t * LS, const __half * Dh, unsigned * maxgain) {
    const int QK = F.qk;
    const int ri = blockIdx.y;
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nr || l >= n) return;
    const int row = rows[ri];
    const float deff = __half2float(Dh[(size_t) row * (n / QK) + l / QK]) * (float) ((int) LS[(size_t) row * (n >> F.sbs) + (l >> F.sbs)] - F.offs);
    int bdq;
    const float g = j_gain(F, deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], Q[(size_t) row * n + l], bdq);
    if (g > 0) atomicMax(&maxgain[ri], __float_as_uint(g));
}

// every element of a row takes its best move when its predicted gain is at least thr times the largest of the row
__global__ void k_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const float * thr,
                          const unsigned * maxgain, uint8_t * Q, const uint8_t * LS, const __half * Dh, const int * active = nullptr) {
    const int QK = F.qk;
    const int ri = active ? active[blockIdx.y] : blockIdx.y;
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nr || l >= n) return;
    const int row = rows[ri];
    const float deff = __half2float(Dh[(size_t) row * (n / QK) + l / QK]) * (float) ((int) LS[(size_t) row * (n >> F.sbs) + (l >> F.sbs)] - F.offs);
    uint8_t & q = Q[(size_t) row * n + l];
    int bdq;
    const float g = j_gain(F, deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], q, bdq);
    if (bdq != 0 && g > 0 && g >= thr[ri] * __uint_as_float(maxgain[ri])) q = (uint8_t) (q + bdq);
}

// J's probes change only q, and on grid formats ls. Restore just those fields
// of the rows a probe will touch; d, dm and lm remain the iteration's best.
__global__ void k_restore_j_rows(const int * rows, int n, int nsb, bool grid, stp dst, stp src) {
    const int row = rows[blockIdx.x];
    for (int l = threadIdx.x; l < n; l += blockDim.x) dst.q[(size_t) row * n + l] = src.q[(size_t) row * n + l];
    if (grid) for (int j = threadIdx.x; j < nsb; j += blockDim.x) dst.ls[(size_t) row * nsb + j] = src.ls[(size_t) row * nsb + j];
}

}  // namespace oqe
