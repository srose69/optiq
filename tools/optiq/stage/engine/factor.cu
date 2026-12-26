// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The factor of a row and a token after a nonlinearity (optiq_factor in optiq-engine.h): the derivative of the activation that the error of a projection
// passes through before it reaches the output, made on the device from the pre-activations.

#include "common.cuh"
#include "factor.cuh"
#include "kernels.cuh"

namespace oqe {

// out[(row0 + r) * T + t] = kappa(zo[r][t], zs[r][t]) in half, for r < rc. zo: the pre-activation of the slice, zs: that of the other tensor of the pair
// (the vanilla one for both: the caller took the drift of the input out). A value beyond the range of half is clamped, a nan is a closed activation
__global__ void k_factor_gen(__half * out, const float * zo, const float * zs, int act, int role, float limit, int64_t rc, int64_t T, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rc * T) return;
    const int64_t r = i / T, t = i % T;
    float k;
    if (role == OQ_ROLE_GATE)    k = act_grad(act, zo[i], limit) * zs[i];
    else if (role == OQ_ROLE_UP) k = act_value(act, zs[i], limit);
    else                         k = act_grad(act, zo[i], limit);
    if (!(k == k)) k = 0.0f;
    out[(size_t) (row0 + r) * T + t] = __float2half_rn(fminf(fmaxf(k, -65504.0f), 65504.0f));
}

// out[r][t] = inv c_t^2 kappa_{row0 + r}(t)^2 for r < rc: the weights of the tokens in the curvature of the rows (inv = 1 / TO)
__global__ void k_factor_weights(float * out, oq_factor_ptr f, const float * c, int64_t rc, int64_t T, int64_t row0, float inv) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rc * T) return;
    const int64_t t = i % T;
    const float v = f.at((size_t) row0 * T + i) * (c ? c[t] : 1.0f);
    out[i] = inv * v * v;
}

// out[row] = sum_t c_t^2 kappa_row(t)^2 (c NULL: 1), one block per row: the energy of the factor of a row on the tokens its slice reads
template <int NT>
__global__ void k_factor_energy(oq_factor_ptr f, const float * c, int64_t T, double * out) {
    __shared__ ff sh[3 * (NT / 32)];
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) {
        const float v = f.at((size_t) blockIdx.x * T + t) * (c ? c[t] : 1.0f);
        ff_add(q, v * v);
    }
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) out[blockIdx.x] = s2;
}

// P[p][t] = a_ta a_tb for the pairs (a <= b, row by row) of the SB inputs l0 .. l0 + SB - 1 of the tokens t < count: the products of the pairs of a sub-block,
// laid out with the token fastest so that the threads (one token each) write consecutive addresses (k_sub_pairs of the tail has the pair fastest)
__global__ void k_sub_pairs_t(const float * A, int64_t count, int n, int l0, int SB, float * P) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    float v[32];
    for (int k = 0; k < SB; ++k) v[k] = A[t * n + l0 + k];
    int p = 0;
    for (int a = 0; a < SB; ++a) for (int b = a; b < SB; ++b) { P[(size_t) p * count + t] = v[a] * v[b]; ++p; }
}

// instantiated here, launched from run.cu (see descent.cu)
void oq_instantiate_factor() {
    static const void * const kernels[] = { (const void *) k_factor_energy<256> };
    (void) kernels;
}

}  // namespace oqe
