// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The objective of a row over its tokens (the two saddle points of the tail), the tilted weights, statistics of the group outside the slice, row norms.

#include "common.cuh"

namespace oqe {

// ---------------------------------------------------------------- objective over tokens, one block per row

// tilted sums at s of z = sign * D over the slice tokens D[0, T) and, in group mode, over the tokens of the output the
// slice does not reach (mask == 0) of the group row G[0, TA): K(s) = M + ln(S0 / TO), K' = S1 / S0,
// K'' = S2 / S0 - K'^2 (shift M = s max z)
template <int NT>
__device__ void tilt(const float * D, int64_t T, const float * G, int64_t TA, const uint8_t * mask, int64_t TO, int sign, double s,
                     float zmax, ff * sh, double & K, double & K1, double & K2) {
    ff a = {0, 0}, b = {0, 0}, c = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) {
        const float z = sign * D[t];
        const float w = __expf((float) (s * (z - zmax)));
        ff_add(a, w); ff_add(b, w * z); ff_add(c, w * z * z);
    }
    if (G) {
        for (int64_t t = threadIdx.x; t < TA; t += NT) {
            if (mask[t]) continue;
            const float z = sign * G[t];
            const float w = __expf((float) (s * (z - zmax)));
            ff_add(a, w); ff_add(b, w * z); ff_add(c, w * z * z);
        }
    }
    double S0, S1, S2;
    block_red3<NT>(a, b, c, sh, S0, S1, S2);
    K = s * zmax + log(S0 / (double) TO);
    K1 = S1 / S0;
    K2 = fmax(S2 / S0 - K1 * K1, 0.0);
}

// D: [rows of this launch][T], the slice tokens; G: the group [R][TA] (NULL without a group) with the outside statistics
// omaxp / omaxn / osq of its rows; row r of the launch is group row rowmap[r] (or row0 + r)
template <int NT>
__global__ void k_objective(const float * D, int64_t T, int64_t TO, const float * tvec, robj * out, const float * G, int64_t TA,
                            const uint8_t * mask, const float * omaxp, const float * omaxn, const double * osq,
                            const int * rowmap, int64_t row0) {
    constexpr int NW = NT / 32;
    __shared__ ff sh[3 * NW];
    __shared__ float shm[NW];
    const int row = rowmap ? rowmap[blockIdx.x] : (int) (row0 + blockIdx.x);
    const float * d = D + (size_t) blockIdx.x * T;
    const float * g = G ? G + (size_t) row * TA : nullptr;
    const double t = tvec[row];
    // max of both signs and kappa2
    float mp = -INFINITY, mn = -INFINITY;
    ff q2 = {0, 0}, z0 = {0, 0};
    for (int64_t i = threadIdx.x; i < T; i += NT) { mp = fmaxf(mp, d[i]); mn = fmaxf(mn, -d[i]); ff_add(q2, d[i] * d[i]); }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double k2, dummy1, dummy2;
    block_red3<NT>(q2, z0, z0, sh, k2, dummy1, dummy2);
    if (g) { mp = fmaxf(mp, omaxp[row]); mn = fmaxf(mn, omaxn[row]); k2 += osq[row]; }
    k2 /= (double) TO;
    double lp[2] = { -INFINITY, -INFINITY };
    float sv[2] = { 0, 0 }, kv[2] = { 0, 0 };
    int on[2] = { 0, 0 };
    const float zm[2] = { mp, mn };
    for (int k = 0; k < 2; ++k) {
        const int sign = k == 0 ? 1 : -1;
        if (!(zm[k] > t)) continue;                 // no token beyond t on this side
        double K, K1, K2;
        tilt<NT>(d, T, g, TA, mask, TO, sign, 0.0, zm[k], sh, K, K1, K2);
        if (K1 >= t) { on[k] = 1; lp[k] = 0; kv[k] = (float) K; continue; }
        double lo = 0, hi = (t - K1) / fmax(K2, 1e-300);
        for (int it = 0; it < 200; ++it) {
            tilt<NT>(d, T, g, TA, mask, TO, sign, hi, zm[k], sh, K, K1, K2);
            if (K1 > t) break;
            lo = hi; hi *= 2;
        }
        double r = 0.5 * (lo + hi);
        for (int it = 0; it < 100; ++it) {
            tilt<NT>(d, T, g, TA, mask, TO, sign, r, zm[k], sh, K, K1, K2);
            const double f = K1 - t;
            if (f > 0) hi = r; else lo = r;
            double rn = K2 > 0 ? r - f / K2 : 0.5 * (lo + hi);
            if (!(rn > lo && rn < hi)) rn = 0.5 * (lo + hi);
            if (fabs(rn - r) <= 1e-7 * r) { r = rn; break; }
            r = rn;
        }
        tilt<NT>(d, T, g, TA, mask, TO, sign, r, zm[k], sh, K, K1, K2);
        on[k] = 1; sv[k] = (float) (sign * r); lp[k] = K - r * t; kv[k] = (float) K;
    }
    if (threadIdx.x == 0) {
        robj o;
        o.k2 = k2; o.zmax[0] = zm[0]; o.zmax[1] = zm[1]; o.K[0] = kv[0]; o.K[1] = kv[1];
        o.dmax = (float) (fmaxf(mp, mn) / t);
        if (!on[0] && !on[1]) {
            o.J = -INFINITY; o.s[0] = o.s[1] = 0; o.pi[0] = o.pi[1] = 0;
        } else {
            const double mx = on[0] && on[1] ? fmax(lp[0], lp[1]) : (on[0] ? lp[0] : lp[1]);
            double z = 0;
            for (int k = 0; k < 2; ++k) z += on[k] ? exp(lp[k] - mx) : 0;
            o.J = mx + log(z);
            for (int k = 0; k < 2; ++k) { o.pi[k] = on[k] ? (float) exp(lp[k] - o.J) : 0.0f; o.s[k] = sv[k]; }
        }
        out[blockIdx.x] = o;
    }
}

// tilted weights of the rows with J > -inf, over the slice tokens: in terms of D, side k tilts by exp(s_k D_t) with
// s_+ > 0 and s_- < 0, and the tilted probability of token t is w_kt = exp(s_k D_t - K_k) / TO; the linearised change
// of J along dD is sum_k pi_k (s_k sum_t w_kt dD_t + 1/2 s_k^2 sum_t w_kt dD_t^2), so W1_t = sum_k pi_k s_k w_kt,
// W2_t = sum_k pi_k s_k^2 w_kt
__global__ void k_tilt_weights(const float * D, int64_t T, int64_t TO, const robj * O, float * W1, float * W2, int64_t stride, int64_t first) {
    const int ri = blockIdx.y;
    const robj o = O[ri];
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < T; t += (int64_t) gridDim.x * blockDim.x) {
        float a = 0, b = 0;
        const float d = D[(size_t) ri * stride + first + t];
        for (int k = 0; k < 2; ++k) {
            if (!(o.pi[k] > 0)) continue;
            const float w = __expf(o.s[k] * d - o.K[k]) / (float) TO;
            a += o.pi[k] * o.s[k] * w;
            b += o.pi[k] * o.s[k] * o.s[k] * w;
        }
        W1[(size_t) ri * T + t] = a;
        W2[(size_t) ri * T + t] = b;
    }
}

// what the group holds on the tokens outside the mask: largest value of both signs and the sum of squares, per row
template <int NT>
__global__ void k_out_stats(const float * G, int64_t TA, const uint8_t * mask, float * omaxp, float * omaxn, double * osq) {
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const int row = blockIdx.x;
    const float * g = G + (size_t) row * TA;
    float mp = -INFINITY, mn = -INFINITY;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < TA; t += NT) {
        if (mask && mask[t]) continue;
        const float v = g[t];
        mp = fmaxf(mp, v); mn = fmaxf(mn, -v); ff_add(q, v * v);
    }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) { omaxp[row] = mp; omaxn[row] = mn; osq[row] = s2; }
}

// sum of squares of the rows of D [rows][T]
template <int NT>
__global__ void k_row_sumsq(const float * D, int64_t T, double * out) {
    __shared__ ff sh[3 * (NT / 32)];
    const float * d = D + (size_t) blockIdx.x * T;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) ff_add(q, d[t] * d[t]);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) out[blockIdx.x] = s2;
}

__global__ void k_sigma(const double * s2, float * t, int64_t R, double T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = (float) sqrt(s2[i] / T);
}

// l1[t] = c_t sum_l |a_tl|
__global__ void k_l1(const float * A, int64_t T, int n, const float * c, float * l1) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    double s = 0;
    for (int l = 0; l < n; ++l) s += fabsf(A[t * n + l]);
    l1[t] = (float) (s * (c ? fabsf(c[t]) : 1.0f));
}

// the size of the output of a row cannot count below the error that no representation avoids
__global__ void k_floor(float * t, int64_t R, float floor_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = fmaxf(t[i], floor_t);
}

// instantiated here, launched from other files (see descent.cu)
void oq_instantiate_objective() {
    static const void * const kernels[] = { (const void *) k_objective<256>, (const void *) k_out_stats<256>, (const void *) k_row_sumsq<256> };
    (void) kernels;
}

}  // namespace oqe
