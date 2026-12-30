// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Everything that reads the codebooks of the I-quants (their tables are per translation unit): pack and unpack, the grid descent of kappa2 and of J.

#include "common.cuh"

namespace oqe {

// the codebooks of the grid I-quants into the constant memory of the current device, once per device
cudaError_t oq_upload_grids() {
    static std::mutex mu;
    static std::set<int> done;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    if (done.count(dev)) return cudaSuccess;
    std::vector<uint64_t> all(OQ_GRID_TOTAL, 0);
    const int types[5] = { OQ_IQ2_XXS, OQ_IQ2_XS, OQ_IQ2_S, OQ_IQ3_XXS, OQ_IQ3_S };
    const int sizes[5] = { 256, 512, 1024, 256, 512 };
    for (int i = 0; i < 5; ++i) memcpy(all.data() + oq_grid_off(types[i]), oq_iq_grid_host(types[i]), (size_t) sizes[i] * 8);
    cudaError_t e = cudaMemcpyToSymbol(c_oq_grid, all.data(), (size_t) OQ_GRID_TOTAL * 8);
    if (e != cudaSuccess) return e;
    // the table that gives the entry of a group of magnitudes (oq_grid_find on the device)
    std::vector<uint16_t> rev(OQ_REV_TOTAL, 0);
    for (int i = 0; i < 5; ++i) {
        const int gw = (types[i] == OQ_IQ3_XXS || types[i] == OQ_IQ3_S) ? 4 : 8;
        for (int idx = 0; idx < sizes[i]; ++idx) rev[(size_t) oq_rev_off(types[i]) + oq_rev_key(types[i], oq_iq_grid_host(types[i])[idx], gw)] = (uint16_t) (idx + 1);
    }
    e = cudaMemcpyToSymbol(d_oq_rev, rev.data(), (size_t) OQ_REV_TOTAL * 2);
    if (e == cudaSuccess) done.insert(dev);
    return e;
}

// one thread per super-block
__global__ void k_unpack(const uint8_t * B, oq_fmt F, int64_t nblk_total, stp s) {
    const int QK = F.qk;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nblk_total) return;
    oq_unpack(F.type, B + bi * F.blk_bytes, s.q + bi * QK, s.ls + bi * F.nsbb, s.lm + bi * F.nsbb,
              (uint16_t *) (s.d + bi), (uint16_t *) (s.dm + bi));
}

__global__ void k_pack(uint8_t * B, oq_fmt F, int64_t nblk_total, stp s) {
    const int QK = F.qk;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nblk_total) return;
    oq_pack(F.type, B + bi * F.blk_bytes, s.q + bi * QK, s.ls + bi * F.nsbb, s.lm + bi * F.nsbb,
            *(const uint16_t *) (s.d + bi), *(const uint16_t *) (s.dm + bi));
}

// ---------------------------------------------------------------- the grid I-quants: moves of a unit of 8 weights
//
// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// In IQ2_XXS .. IQ3_S the weight is d ls gscale sign magnitude and the magnitudes of a group of GW weights are an entry of the
// codebook of the type (optiq-iqgrid.h), so the code of a weight cannot move alone. The moves are those of a unit of 8 weights:
//   - the entry of a group replaced by any entry of the grid, the signs kept (NGRID candidates per group)
//   - the signs: one weight flipped (free signs: IQ2_S, IQ3_S) or two (the types with parity: the number of minus signs of the
//     unit stays even, which is what the 7 stored bits of the signs can hold)
// A row is swept unit by unit (Gauss-Seidel): the best candidate of a unit is taken when it lowers f by more than tol, and
// g = G e + v is brought up to date with the rows of G of the weights that moved. The multipliers and d move afterwards, in
// the multiplier and scale tiers of the block descent (k_bd_sub, k_bd_sb), which have no code tier for these types. One template for all five: the traits oq_grid<T> say what differs.
// END mathematical exposition.
template <bool Local>
__device__ __forceinline__ float grid_gram(const float * G, const float * mix, int pairs, size_t stride, int sub, int n, int a, int b) {
    const size_t entry = size_t(a) * n + b;
    if constexpr (!Local) return G[entry];
    const float * block = G + size_t(sub) * n * n;
    if (!mix) return block[entry];
    float value = 0;
    for (int p = 0; p < pairs; ++p) value += mix[p] * block[size_t(p) * stride + entry];
    return value;
}

// the same entry from the block of one row alone (what the factor of its tokens makes of its curvature): the upper triangle, row by row, n x n
__device__ __forceinline__ float grid_gram_packed(const float * pack, int n, int a, int b) {
    const int lo = min(a, b), hi = max(a, b);
    return pack[lo * n - lo * (lo - 1) / 2 + (hi - lo)];
}

template <int T, int NT, bool Local = false>
__global__ void k_grid_sweep(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             int sweeps, unsigned long long * stats, const float * wmix = nullptr, int pairs = 1, float * next_g = nullptr,
                             const float * gpack = nullptr) {
    typedef oq_grid<T> GT;
    constexpr int H = 8 / GT::GW;                  // entries of a unit
    constexpr int NGRID = GT::NGRID;
    extern __shared__ uint64_t gsm[];
    uint64_t * sgrid = gsm;                        // [NGRID] the grid
    float * g = (float *) (gsm + NGRID);           // [n]
    __shared__ float sG[64];                       // the 8 x 8 block of G of the unit
    __shared__ float s_g[8];                       // g of the unit
    __shared__ float s_mag[8], s_sgn[8];           // its magnitudes and signs
    __shared__ float s_new_mag[8], s_new_sgn[8];   // the move that was chosen
    __shared__ float sLin[8], sM[64];              // dscale sign g and dscale^2 sign sign G of the unit: the candidates then cost no multiplications by them
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ int s_acc;
    const int QK = F.qk;
    const int row = rows[Local ? blockIdx.y : blockIdx.x];
    const int width = n, nsb = width >> F.sbs;
    const int sub = Local ? int(blockIdx.x) : 0, first = sub * F.SB;
    if constexpr (Local) n = F.SB;
    const size_t offset = size_t(row) * width + first;
    const size_t multiplier = size_t(row) * nsb + sub, scale_block = offset / QK;
    const float * mix = wmix ? wmix + size_t(row) * pairs : nullptr;
    auto gram = [&](int a, int b) {
        if (gpack) return grid_gram_packed(gpack + ((size_t) row * nsb + sub) * (n * (n + 1) / 2), n, a, b);       // (Local: n is the width of a sub-block)
        return grid_gram<Local>(G, mix, pairs, size_t(width) * F.SB, sub, n, a, b);
    };
    uint8_t * q = S.q + offset;
    const uint8_t * ls = S.ls + multiplier, * lm = S.lm + multiplier;
    const __half * dh = S.d + scale_block, * dmh = S.dm + scale_block;
    const float * x = X + offset;
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        g[l] = G0[offset + l];
        const float el = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        const float vl = V ? V[offset + l] : 0.0f;
        scale += fabsf(el * (g[l] - vl)) + 2.0f * fabsf(vl * el);
        ref += gram(l, l) * x[l] * x[l];
    }
    // the same floor as the descent: a gain below the rounding noise of the energy of the output is no gain
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    if (threadIdx.x == 0) s_acc = 0;
    __syncthreads();
    const int nunit = n / 8;
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int u = 0; u < nunit; ++u) {
            const int l0 = u * 8;
            const float dscale = __half2float(dh[l0 / QK]) * (float) ls[l0 >> F.sbs] * F.gscale;      // the value of a unit of magnitude
            if (dscale == 0.0f) continue;
            for (int i = threadIdx.x; i < 64; i += NT) sG[i] = gram(l0 + (i >> 3), l0 + (i & 7));
            if (threadIdx.x < 8) {
                const int v = q[l0 + threadIdx.x];
                s_g[threadIdx.x] = g[l0 + threadIdx.x];
                s_mag[threadIdx.x] = (float) (v & 0x7F);
                s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
            }
            __syncthreads();
            // the weight of a unit is dscale sign magnitude: what a candidate costs is (dm = the change of the magnitudes)
            //   f = 2 sum_k dm_k sLin_k + sum_ab dm_a dm_b sM_ab,   sLin_k = dscale sign_k g_k,   sM_ab = dscale^2 sign_a sign_b G_ab
            auto refresh = [&]() {
                for (int i = threadIdx.x; i < 64; i += NT) sM[i] = dscale * dscale * s_sgn[i >> 3] * s_sgn[i & 7] * sG[i];
                if (threadIdx.x < 8) sLin[threadIdx.x] = dscale * s_sgn[threadIdx.x] * s_g[threadIdx.x];
                __syncthreads();
            };
            refresh();
            // a move is given as the new magnitudes and signs of the 8 weights; the step of the error of weight k is dscale (new - old)
            auto apply = [&]() {
                float del[8];
                for (int k = 0; k < 8; ++k) del[k] = dscale * (s_new_sgn[k] * s_new_mag[k] - s_sgn[k] * s_mag[k]);
                for (int l = threadIdx.x; l < n; l += NT) {
                    float acc = 0;
                    for (int k = 0; k < 8; ++k) if (del[k] != 0.0f) acc += del[k] * gram(l0 + k, l);
                    g[l] += acc;
                }
                __syncthreads();
                if (threadIdx.x < 8) {
                    s_mag[threadIdx.x] = s_new_mag[threadIdx.x];
                    s_sgn[threadIdx.x] = s_new_sgn[threadIdx.x];
                    q[l0 + threadIdx.x] = (uint8_t) ((int) s_new_mag[threadIdx.x] | (s_new_sgn[threadIdx.x] < 0 ? 0x80 : 0));
                    s_g[threadIdx.x] = g[l0 + threadIdx.x];
                    if (threadIdx.x == 0) ++s_acc;
                }
                __syncthreads();
                refresh();
            };
            // the entries of the groups of the unit
            for (int h = 0; h < H; ++h) {
                const int k0 = h * GT::GW;
                float best = 0.0f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float dm[GT::GW];
                    float lin = 0;
                    for (int k = 0; k < GT::GW; ++k) {
                        dm[k] = (float) ((e >> (8 * k)) & 0x7F) - s_mag[k0 + k];
                        lin += dm[k] * sLin[k0 + k];
                    }
                    float quad = 0;
                    for (int a = 0; a < GT::GW; ++a) {                      // sM is symmetric: the pairs once
                        float r = 0;
                        for (int b = a + 1; b < GT::GW; ++b) r += sM[(k0 + a) * 8 + k0 + b] * dm[b];
                        quad += dm[a] * (sM[(k0 + a) * 9] * dm[a] + 2.0f * r);
                    }
                    const float df = 2.0f * lin + quad;
                    if (df < best) { best = df; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                __syncthreads();                   // (the next argmin writes the same shared memory)
                if (r.x < -tol && cb >= 0) {
                    if (threadIdx.x < 8) {
                        s_new_mag[threadIdx.x] = s_mag[threadIdx.x];
                        s_new_sgn[threadIdx.x] = s_sgn[threadIdx.x];
                        const int k = (int) threadIdx.x - k0;
                        if (k >= 0 && k < GT::GW) s_new_mag[threadIdx.x] = (float) ((sgrid[cb] >> (8 * k)) & 0x7F);
                    }
                    __syncthreads();
                    apply();
                }
            }
            // the signs: one weight (free signs) or two (parity)
            {
                float best = 0.0f;
                int bi = -1;
                int fa = -1, fb = -1;
                if (GT::PARITY) {
                    int cnt = 0;
                    for (int a = 0; a < 8; ++a) for (int b = a + 1; b < 8; ++b) { if (cnt == (int) threadIdx.x) { fa = a; fb = b; } ++cnt; }
                } else if (threadIdx.x < 8) {
                    fa = threadIdx.x;
                }
                if (fa >= 0) {                  // flipping a weight changes its magnitude-times-sign by -2 sign magnitude: dm = -2 m
                    const float ma = s_mag[fa], mb = fb >= 0 ? s_mag[fb] : 0.0f;
                    float df = -4.0f * ma * sLin[fa] + 4.0f * ma * ma * sM[fa * 9];
                    if (fb >= 0) df += -4.0f * mb * sLin[fb] + 4.0f * mb * mb * sM[fb * 9] + 8.0f * ma * mb * sM[fa * 8 + fb];
                    if (df < best) { best = df; bi = fa * 8 + (fb >= 0 ? fb : fa); }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 1);
                const int cb = __float_as_int(r.y);
                __syncthreads();
                if (r.x < -tol && cb >= 0) {
                    const int a = cb >> 3, b = cb & 7;
                    if (threadIdx.x < 8) {
                        s_new_mag[threadIdx.x] = s_mag[threadIdx.x];
                        s_new_sgn[threadIdx.x] = s_sgn[threadIdx.x];
                        if ((int) threadIdx.x == a || (!GT::PARITY ? false : (int) threadIdx.x == b)) s_new_sgn[threadIdx.x] = -s_sgn[threadIdx.x];
                    }
                    __syncthreads();
                    apply();
                }
            }
            __syncthreads();
        }
    }
    if constexpr (Local) for (int l = threadIdx.x; l < n; l += NT) next_g[offset + l] = g[l];
    if (threadIdx.x == 0 && stats) atomicAdd(&stats[0], (unsigned long long) s_acc);
}

// The joint move of a sub-block of the grid types: the multiplier ls and the entries of its groups together.
//
// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// A step of ls moves every weight of the sub-block by a whole level of the grid, so with the entries frozen (the tier 2 of
// the multiplier tier of the block descent) it is almost never a gain, and a single entry replaced under the old ls (k_grid_sweep) never reaches the optimum
// of another ls: the state is a local minimum of both, however far it is from the best of the sub-block. ggml quantizes the other
// way round, it chooses the scale and the entries together. This does the same on the exact form: for a candidate ls' the entries
// are projected onto the weights (signs kept, so the parity of the types that have one holds), then refined group by group on
//     f(de) = 2 de' g + de' G de      over the SB weights of the sub-block   (g and G of the whole row stay exact: g is brought up
//                                                                              to date with the rows of G of the weights that moved)
// and the best candidate is taken when it lowers f by more than the same floor as in the descent.
// END mathematical exposition.
template <int T, int NT, bool Local = false>
__global__ void k_grid_joint(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             unsigned long long * stats, const float * wmix = nullptr, int pairs = 1, const float * gpack = nullptr) {
    typedef oq_grid<T> GT;
    constexpr int GW = GT::GW, NGRID = GT::NGRID, SB = GT::SB, NG = SB / GW;
    extern __shared__ uint64_t gsm[];
    uint64_t * sgrid = gsm;                        // [NGRID] the grid
    float * g = (float *) (gsm + NGRID);           // [n]
    __shared__ float sGs[SB * SB];                 // the block of G of the sub-block
    __shared__ float s_g[SB], s_gc[SB];            // g of the sub-block, and g + G de of the candidate
    __shared__ float s_mag0[SB], s_sgn[SB];        // the magnitudes and signs now
    __shared__ float s_t[SB], s_w[SB];             // the target magnitudes of the candidate and the weights of the projection (the diagonal of G)
    __shared__ float s_cmag[SB], s_bmag[SB], s_del[SB], s_dk[GW];
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_bf;
    __shared__ int s_bls, s_acc;
    const int QK = F.qk;
    const int row = rows[Local ? blockIdx.y : blockIdx.x];
    const int width = n, sub = Local ? int(blockIdx.x) : 0, first = sub * SB;
    if constexpr (Local) n = SB;
    const int nsb = n / SB;
    const size_t offset = size_t(row) * width + first;
    const size_t multiplier = offset / SB, scale_block = offset / QK;
    const float * mix = wmix ? wmix + size_t(row) * pairs : nullptr;
    auto gram = [&](int a, int b) {
        if (gpack) return grid_gram_packed(gpack + ((size_t) row * (width / SB) + sub) * (SB * (SB + 1) / 2), SB, a, b);
        return grid_gram<Local>(G, mix, pairs, size_t(width) * SB, sub, n, a, b);
    };
    uint8_t * q = S.q + offset, * ls = S.ls + multiplier;
    const uint8_t * lm = S.lm + multiplier;
    const __half * dh = S.d + scale_block, * dmh = S.dm + scale_block;
    const float * x = X + offset;
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        g[l] = G0[offset + l];
        const float el = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        const float vl = V ? V[offset + l] : 0.0f;
        scale += fabsf(el * (g[l] - vl)) + 2.0f * fabsf(vl * el);
        ref += gram(l, l) * x[l] * x[l];
    }
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    if (threadIdx.x == 0) s_acc = 0;
    __syncthreads();
    for (int j = 0; j < nsb; ++j) {
        const int b0 = j * SB;
        const int ls0 = (int) ls[j];
        const float dscale0 = __half2float(dh[b0 / QK]) * (float) ls0 * F.gscale;
        if (dscale0 == 0.0f) continue;
        for (int i = threadIdx.x; i < SB * SB; i += NT) sGs[i] = gram(b0 + i / SB, b0 + i % SB);
        if (threadIdx.x < SB) {
            const int v = q[b0 + threadIdx.x];
            s_mag0[threadIdx.x] = (float) (v & 0x7F);
            s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
            s_g[threadIdx.x] = g[b0 + threadIdx.x];
        }
        if (threadIdx.x == 0) { s_bf = 0.0f; s_bls = -1; }
        __syncthreads();
        for (int ci = 0; ci < 4; ++ci) {
            const int ls1 = ls0 + (ci == 0 ? -2 : ci == 1 ? 2 : ci == 2 ? -4 : 4);
            if (ls1 < 1 || ls1 > F.lsmax) continue;
            const float ds1 = dscale0 * (float) ls1 / (float) ls0;
            if (threadIdx.x < SB) {
                s_t[threadIdx.x] = s_sgn[threadIdx.x] * x[b0 + threadIdx.x] / ds1;
                s_w[threadIdx.x] = fmaxf(sGs[threadIdx.x * SB + threadIdx.x], 1e-30f);
            }
            __syncthreads();
            // the entries nearest to the weights under the new ls, the diagonal of G as the metric (what ggml does with its weights)
            for (int h = 0; h < NG; ++h) {
                const int k0 = h * GW;
                float best = 3.4e38f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float cost = 0;
                    for (int k = 0; k < GW; ++k) { const float dd = (float) ((e >> (8 * k)) & 0x7F) - s_t[k0 + k]; cost += s_w[k0 + k] * dd * dd; }
                    if (cost < best) { best = cost; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                if (threadIdx.x < GW) s_cmag[k0 + threadIdx.x] = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                __syncthreads();
            }
            if (threadIdx.x < SB) s_del[threadIdx.x] = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
            __syncthreads();
            if (threadIdx.x < SB) {
                float acc = s_g[threadIdx.x];
                for (int b = 0; b < SB; ++b) acc += sGs[threadIdx.x * SB + b] * s_del[b];
                s_gc[threadIdx.x] = acc;
            }
            __syncthreads();
            // the entries refined on the exact form, two rounds over the groups
            for (int round = 0; round < 2; ++round) {
                for (int h = 0; h < NG; ++h) {
                    const int k0 = h * GW;
                    float best = 0.0f;
                    int bi = -1;
                    for (int c = threadIdx.x; c < NGRID; c += NT) {
                        const uint64_t e = sgrid[c];
                        float dm[GW];
                        float lin = 0;
                        for (int k = 0; k < GW; ++k) {
                            dm[k] = ds1 * s_sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - s_cmag[k0 + k]);
                            lin += dm[k] * s_gc[k0 + k];
                        }
                        float quad = 0;
                        for (int a = 0; a < GW; ++a) {
                            float rr = 0;
                            for (int b = a + 1; b < GW; ++b) rr += sGs[(k0 + a) * SB + k0 + b] * dm[b];
                            quad += dm[a] * (sGs[(k0 + a) * SB + k0 + a] * dm[a] + 2.0f * rr);
                        }
                        const float df = 2.0f * lin + quad;
                        if (df < best) { best = df; bi = c; }
                    }
                    const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                    const int cb = __float_as_int(r.y);
                    __syncthreads();
                    if (r.x < -tol && cb >= 0) {
                        if (threadIdx.x < GW) {
                            const float nm = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                            s_dk[threadIdx.x] = ds1 * s_sgn[k0 + threadIdx.x] * (nm - s_cmag[k0 + threadIdx.x]);
                            s_cmag[k0 + threadIdx.x] = nm;
                        }
                        __syncthreads();
                        if (threadIdx.x < SB) {
                            float acc = 0;
                            for (int k = 0; k < GW; ++k) acc += s_dk[k] * sGs[threadIdx.x * SB + k0 + k];
                            s_gc[threadIdx.x] += acc;
                        }
                        __syncthreads();
                    }
                }
            }
            // the change of f of the whole candidate: de' (g + g_c), g_c = g + G de
            float fv = 0;
            if (threadIdx.x < SB) {
                const float de = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
                fv = de * (s_g[threadIdx.x] + s_gc[threadIdx.x]);
            }
            const float fc = sum_block<NT>(fv, shv);
            if (fc < s_bf) {
                __syncthreads();
                if (threadIdx.x == 0) { s_bf = fc; s_bls = ls1; }
                if (threadIdx.x < SB) s_bmag[threadIdx.x] = s_cmag[threadIdx.x];
            }
            __syncthreads();
        }
        if (s_bf < -tol && s_bls > 0) {
            const float ds = dscale0 * (float) s_bls / (float) ls0;
            if (threadIdx.x < SB) {
                s_del[threadIdx.x] = s_sgn[threadIdx.x] * (ds * s_bmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
                q[b0 + threadIdx.x] = (uint8_t) ((int) s_bmag[threadIdx.x] | (s_sgn[threadIdx.x] < 0 ? 0x80 : 0));
            }
            if (threadIdx.x == 0) { ls[j] = (uint8_t) s_bls; ++s_acc; }
            __syncthreads();
            if constexpr (!Local) {
                for (int l = threadIdx.x; l < n; l += NT) {
                    float acc = 0;
                    for (int k = 0; k < SB; ++k) acc += s_del[k] * gram(b0 + k, l);
                    g[l] += acc;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && stats) atomicAdd(&stats[0], (unsigned long long) s_acc);
}

// Score a grid proposal against the accepted state of its sub-block.
// The existing grid sweeps enumerate and refine the proposal on that same block.
__global__ void k_bd_grid(int n, oq_fmt F, const float * Gs, const float * wmix, int pairs, const float * g, const int * rows,
                          stp cur, stp trial, float * gain, const float * tol, const float * gpack) {
    const int row = rows[blockIdx.y], sub = blockIdx.x, lane = threadIdx.x, SB = F.SB;
    const size_t offset = size_t(row) * n + sub * SB, j = offset / SB, b = offset / F.qk;
    __shared__ float delta[32];
    const float * mix = wmix ? wmix + size_t(row) * pairs : nullptr;
    if (lane < SB) {
        const float scale = __half2float(cur.d[b]);
        delta[lane] = scale * (trial.ls[j] * oq_v(F, trial.q[offset + lane]) - cur.ls[j] * oq_v(F, cur.q[offset + lane]));
    }
    __syncwarp();
    float change = 0;
    if (lane < SB) {
        change = 2 * g[offset + lane];
        for (int k = 0; k < SB; ++k)
            change += (gpack ? grid_gram_packed(gpack + ((size_t) row * (n / SB) + sub) * (SB * (SB + 1) / 2), SB, lane, k)
                             : grid_gram<true>(Gs, mix, pairs, size_t(n) * SB, sub, SB, lane, k)) * delta[k];
        change *= delta[lane];
    }
    change = warp_sum32(change);
    if (lane == 0) gain[j] = change < -tol[row] ? -change : 0.0f;
}

__global__ void k_bd_start_grid(int n, int nsb, const int * rows, stp cur, stp trial) {
    const int row = rows[blockIdx.x];
    for (int i = threadIdx.x; i < n; i += blockDim.x) trial.q[size_t(row) * n + i] = cur.q[size_t(row) * n + i];
    for (int i = threadIdx.x; i < nsb; i += blockDim.x) {
        const size_t j = size_t(row) * nsb + i;
        trial.ls[j] = cur.ls[j];
        trial.lm[j] = cur.lm[j];
    }
}

// the changes of the error per unit of d (u_d) and of dmin (u_m) of every weight of every row
__global__ void k_build_u(int n, oq_fmt F, int64_t total, stp s, float * Ud, float * Um) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / n;
    const int l = (int) (i % n);
    const int nsb = n >> F.sbs;
    const int j = l >> F.sbs;
    Ud[i] = (float) ((int) s.ls[row * nsb + j] - F.offs) * oq_v(F, s.q[i]);
    if (Um) Um[i] = -(float) s.lm[row * nsb + j];
}

// ---------------------------------------------------------------- J descent of the grid types
//
// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The same linearised change of J as for the codes (gj, hj of every element), but the moves are those of k_grid_sweep: in every unit of 8
// weights the entry of a group replaced (signs kept) or the signs flipped (one weight with free signs, two with parity). The best move of
// a unit and its predicted gain -(de' gJ + 1/2 de' H de), including cross-weight terms, go to a cache (the probes start from the same
// state, so they all use it); a unit moves when its gain is at least thr times the largest of the row, as for the codes.

// The rule of the search: the linearisation only proposes, the exact distribution decides. A move of a unit is big (an entry of the codebook,
// two or more weights at once, a whole level of the magnitude at 2 bits) and the tail is heavy, so the second order model is not trusted
// for it. By default the best model candidate is proposed; OPTIQ_J_EXACT additionally ranks the best OQ_J_SHORT on real tokens.
// In both modes the combined row proposal must improve the recomputed objective. For the optional exact bound, let
// w_{k,t} = exp(s_k D_t - K_k) / T_O (sum_t w_k = 1), with saddle points s_k and side weights pi_k
// (sum pi = 1) of the row, the exact J after a move of the unit by de (dD_t = c_t a_t . de) is bounded by
//     J(D') <= J(D) + ln sum_k pi_k [ 1 + sum_{t in slice} w_{k,t} (exp(s_k dD_t) - 1) ]
// (J = inf_s [K(s) - s t]: the old saddle point in place of the infimum; the tokens outside the slice do not change). The bound is exact in the
// step to all orders: a negative bound certifies a lower J for that isolated unit move.
// END mathematical exposition.

__device__ __forceinline__ void oq_top_insert(float (&gain)[OQ_J_SHORT], int (&code)[OQ_J_SHORT], int count, float g, int c) {
    if (!(g > gain[count - 1])) return;
    int i = count - 1;
    while (i > 0 && g > gain[i - 1]) { gain[i] = gain[i - 1]; code[i] = code[i - 1]; --i; }
    gain[i] = g; code[i] = c;
}

// The score and enumeration order are one implementation for both queue lengths.
// Only insertion uses count: selecting one candidate must not change its model.
template <int T>
__device__ __noinline__ void grid_unit_top(const uint64_t * sgrid, const uint8_t * q, const float * gj, const float * hb, int l0, float dscale,
                                         float (&gain)[OQ_J_SHORT], int (&code)[OQ_J_SHORT], int count) {
    typedef oq_grid<T> GT;
    constexpr int H = 8 / GT::GW;
    float mag[8], sgn[8];
    for (int k = 0; k < 8; ++k) { const int v = q[l0 + k]; mag[k] = (float) (v & 0x7F); sgn[k] = (v & 0x80) ? -1.0f : 1.0f; }
    // The tilted second-order model on the unit: weights move together, and its curvature term is
    // 1/2 de' H de with H = sum_t c_t^2 W2_t a_t a_t' over the weights of the unit (k_unit_hessian: the diagonal is hJ). hb has its
    // upper triangle, row by row.
    float M[8][8];
    {
        int p = 0;
        for (int a = 0; a < 8; ++a) for (int b = a; b < 8; ++b) { M[a][b] = M[b][a] = hb[p]; ++p; }
    }
    for (int i = 0; i < OQ_J_SHORT; ++i) { gain[i] = 0.0f; code[i] = -1; }
    for (int h = 0; h < H; ++h) {
        const int k0 = h * GT::GW;
        for (int c = 0; c < GT::NGRID; ++c) {
            const uint64_t e = sgrid[c];
            float d[GT::GW];
            float df = 0;
            for (int k = 0; k < GT::GW; ++k) {
                d[k] = dscale * sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - mag[k0 + k]);
                df += d[k] * gj[l0 + k0 + k];
            }
            float quad = 0;                                                             // q = d' H d, H symmetric: the pairs once
            for (int a = 0; a < GT::GW; ++a) {
                float rr = 0;
                for (int b = a + 1; b < GT::GW; ++b) rr += M[k0 + a][k0 + b] * d[b];
                quad += d[a] * (M[k0 + a][k0 + a] * d[a] + 2.0f * rr);
            }
            df += 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (h << 16) | c);                  // an entry: bit 24 clear
        }
    }
    if (!GT::PARITY) {
        for (int a = 0; a < 8; ++a) {
            const float da = -2.0f * dscale * sgn[a] * mag[a];
            const float quad = da * da * M[a][a];
            const float df = da * gj[l0 + a] + 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (1 << 24) | (a << 8) | a);                            // one sign: bit 24 set, the weight in both fields
        }
    } else {
        for (int a = 0; a < 8; ++a) for (int b = a + 1; b < 8; ++b) {
            const float da = -2.0f * dscale * sgn[a] * mag[a], db = -2.0f * dscale * sgn[b] * mag[b];
            const float quad = da * da * M[a][a] + db * db * M[b][b] + 2.0f * da * db * M[a][b];
            const float df = da * gj[l0 + a] + db * gj[l0 + b] + 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (1 << 24) | (a << 8) | b);                            // two signs
        }
    }
}

// the shortlist of every unit of the rows b0 .. b0 + gridDim.x - 1, by the model
template <int T, int NT, int S = OQ_J_SHORT>
__global__ void k_grid_j_short(const int * rows, int b0, int n, oq_fmt F, const float * HB, const float * GJ, const uint8_t * Q, const uint8_t * LS,
                               const __half * Dh, int * scode, float * ugain, int * ucode) {
    constexpr int NGRID = oq_grid<T>::NGRID;
    extern __shared__ uint64_t gsm[];
    for (int i = threadIdx.x; i < NGRID; i += NT) gsm[i] = oq_grid_at(T, i);
    __syncthreads();
    const int ri = b0 + blockIdx.x, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, nunit = n / 8;
    for (int u = threadIdx.x; u < nunit; u += NT) {
        const int l0 = u * 8;
        const float dscale = __half2float(Dh[(size_t) row * nsp + l0 / QK]) * (float) LS[(size_t) row * nsb + (l0 >> F.sbs)] * F.gscale;
        float gain[OQ_J_SHORT];
        int code[OQ_J_SHORT];
        for (int i = 0; i < OQ_J_SHORT; ++i) { gain[i] = 0.0f; code[i] = -1; }
        if (dscale != 0.0f) grid_unit_top<T>(gsm, Q + (size_t) row * n, GJ + (size_t) ri * n, HB + ((size_t) ri * nunit + u) * 36, l0, dscale, gain, code, S);
        if constexpr (S > 1) {
            for (int i = 0; i < S; ++i) scode[((size_t) ri * nunit + u) * S + i] = code[i];
        }
        ugain[(size_t) ri * nunit + u] = gain[0];                       // the move of the unit by the model alone (the exact pass, when it runs, replaces it)
        ucode[(size_t) ri * nunit + u] = code[0];
    }
}

// the exact bound of the shortlisted candidates over the tokens of a tile of A: acc[s][k] += sum_t w_{k,t} (exp(s_k dD_t) - 1). One block a
// unit of a row; the rows of D are those of the batch (stride T), O the objectives of the rows of the batch
template <int T, int NT>
__global__ void k_grid_j_exact(const float * A, int64_t count, int64_t first, int n, oq_fmt F, int b0, const int * rows, const int * scode, const uint8_t * Q,
                               const uint8_t * LS, const __half * Dh, const float * D, int64_t stride, int64_t TO, const float * c, const robj * O, float * acc,
                               const float * taps, int K, int64_t seq, oq_factor_ptr row_factor, const float * halo) {
    constexpr int GW = oq_grid<T>::GW;
    const int u = blockIdx.x, rl = blockIdx.y, ri = b0 + rl, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, nunit = n / 8, l0 = u * 8;
    __shared__ float s_de[OQ_J_SHORT][8];
    __shared__ int s_on[OQ_J_SHORT];
    __shared__ float s_red[OQ_J_SHORT * 2][NT / 32];
    if (threadIdx.x == 0) {
        const float dscale = __half2float(Dh[(size_t) row * nsp + l0 / QK]) * (float) LS[(size_t) row * nsb + (l0 >> F.sbs)] * F.gscale;
        float mag[8], sgn[8];
        for (int k = 0; k < 8; ++k) { const int v = Q[(size_t) row * n + l0 + k]; mag[k] = (float) (v & 0x7F); sgn[k] = (v & 0x80) ? -1.0f : 1.0f; }
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            const int code = scode[((size_t) ri * nunit + u) * OQ_J_SHORT + s];
            s_on[s] = code >= 0 && dscale != 0.0f;
            for (int k = 0; k < 8; ++k) s_de[s][k] = 0.0f;
            if (!s_on[s]) continue;
            if (code & (1 << 24)) {                                  // signs: -2 sign magnitude of the weights that flip
                const int a = (code >> 8) & 0xFF, b = code & 0xFF;
                s_de[s][a] = -2.0f * dscale * sgn[a] * mag[a];
                if (b != a) s_de[s][b] = -2.0f * dscale * sgn[b] * mag[b];
            } else {                                                  // an entry of a group, the signs kept
                const int h = (code >> 16) & 0xFF, cc = code & 0xFFFF;
                const uint64_t e = oq_grid_at(T, cc);
                for (int k = 0; k < GW; ++k) s_de[s][h * GW + k] = dscale * sgn[h * GW + k] * ((float) ((e >> (8 * k)) & 0x7F) - mag[h * GW + k]);
            }
        }
    }
    __syncthreads();
    const robj o = O[rl];
    float part[OQ_J_SHORT][2];
    for (int s = 0; s < OQ_J_SHORT; ++s) { part[s][0] = 0.0f; part[s][1] = 0.0f; }
    for (int64_t t = threadIdx.x; t < count; t += NT) {
        const float d = D[(size_t) rl * stride + first + t];
        const float ct = c ? c[first + t] : 1.0f;
        float w[2];
        for (int k = 0; k < 2; ++k) w[k] = o.pi[k] > 0 ? __expf(o.s[k] * d - o.K[k]) / (float) TO : 0.0f;
        float a8[8];
        for (int k = 0; k < 8; ++k) {
            if (!taps) {                                   // (no convolution: the input itself, with the factor of the row and the token when it has one)
                const float a = A[(size_t) t * n + l0 + k];
                a8[k] = row_factor ? a * row_factor.at(size_t(row) * stride + first + t) : a;
                continue;
            }
            const int64_t pos = seq > 0 ? (first + t) % seq : first + t;
            const float * wtap = taps + (size_t(row) * n + l0 + k) * K;
            float filtered = 0;
            for (int j = 0; j < K && j <= pos; ++j) {
                const int64_t source = t - j;
                const float * input = source >= 0 ? A + size_t(source) * n : halo + size_t(K - 1 + source) * n;
                filtered += wtap[j] * input[l0 + k];
            }
            a8[k] = row_factor ? filtered * row_factor.at(size_t(row) * stride + first + t) : filtered;
        }
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            if (!s_on[s]) continue;
            float dd = 0;
            for (int k = 0; k < 8; ++k) dd += a8[k] * s_de[s][k];
            dd *= ct;
            for (int k = 0; k < 2; ++k) if (w[k] > 0) part[s][k] += w[k] * expm1f(o.s[k] * dd);
        }
    }
    for (int s = 0; s < OQ_J_SHORT; ++s) for (int k = 0; k < 2; ++k) {
        float v = part[s][k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if ((threadIdx.x & 31) == 0) s_red[s * 2 + k][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < OQ_J_SHORT * 2) {
        float v = 0;
        for (int i = 0; i < NT / 32; ++i) v += s_red[threadIdx.x][i];
        atomicAdd(&acc[((size_t) ri * nunit + u) * (OQ_J_SHORT * 2) + threadIdx.x], v);
    }
}

__global__ void k_j_next_halo(const float * prev, const float * A, float * next, int n, int halo, int64_t count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= int64_t(halo) * n) return;
    const int64_t source = count * n + i - int64_t(halo) * n;
    next[i] = source >= 0 ? A[source] : prev[int64_t(halo) * n + source];
}

// the unit takes its candidate with the lowest bound B = ln sum_k pi_k (1 + acc_k); the gain is -B (> 0: J goes down)
__global__ void k_grid_j_fin(const int * scode, const float * acc, const robj * O, int b0, int nunit, float * ugain, int * ucode) {
    const int rl = blockIdx.x, ri = b0 + rl;
    const robj o = O[rl];
    for (int u = threadIdx.x; u < nunit; u += blockDim.x) {
        const size_t base = ((size_t) ri * nunit + u);
        float best = 0.0f;
        int bc = -1;
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            const int code = scode[base * OQ_J_SHORT + s];
            if (code < 0) continue;
            float arg = 0;
            for (int k = 0; k < 2; ++k) if (o.pi[k] > 0) arg += o.pi[k] * (1.0f + acc[base * (OQ_J_SHORT * 2) + s * 2 + k]);
            if (!(arg > 0)) continue;
            const float gain = -logf(arg);
            if (gain > best) { best = gain; bc = code; }
        }
        ugain[base] = best;
        ucode[base] = bc;
    }
}

__global__ void k_grid_j_maxgain(int nr, int nunit, const float * ugain, unsigned * maxgain) {
    const int ri = blockIdx.x;
    for (int u = threadIdx.x; u < nunit; u += blockDim.x) {
        const float g = ugain[(size_t) ri * nunit + u];
        if (g > 0) atomicMax(&maxgain[ri], __float_as_uint(g));
    }
}

// Extract each unit's upper triangle from the accumulated sub-block Hessian.
// HS is batch-local [row][sub-block][NP]; HB is [row][unit][36] over all searched rows.
__global__ void k_unit_hessian(const float * HS, int b0, int nunit, int SB, float * HB) {
    const int u = blockIdx.x, rl = blockIdx.y, p = threadIdx.x;
    if (p >= 36) return;
    int a = 0, b = p;
    while (b >= 8 - a) { b -= 8 - a; ++a; }
    b += a;
    const int units_per_sub = SB / 8, nsb = nunit / units_per_sub, NP = SB * (SB + 1) / 2;
    const int l0 = (u % units_per_sub) * 8;
    a += l0;
    b += l0;
    HB[((size_t) (b0 + rl) * nunit + u) * 36 + p] =
        HS[((size_t) rl * nsb + u / units_per_sub) * NP + a * SB - a * (a - 1) / 2 + (b - a)];
}

template <int T, int NT>
__global__ void k_grid_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, const float * ugain, const int * ucode, const int * active = nullptr) {
    const int ri = active ? active[blockIdx.x] : blockIdx.x, row = rows[ri];
    const int nunit = n / 8;
    const float lim = thr[ri] * __uint_as_float(maxgain[ri]);
    for (int u = threadIdx.x; u < nunit; u += NT) {
        const float gain = ugain[(size_t) ri * nunit + u];
        const int code = ucode[(size_t) ri * nunit + u];
        if (code < 0 || !(gain > 0) || gain < lim) continue;
        uint8_t * q = Q + (size_t) row * n + u * 8;
        if (code & (1 << 24)) {                                    // signs
            const int a = (code >> 8) & 0xFF, b = code & 0xFF;
            q[a] ^= 0x80;
            if (b != a) q[b] ^= 0x80;
        } else {                                                    // an entry of a group: the magnitudes change, the signs stay
            const int h = (code >> 16) & 0xFF, c = code & 0xFFFF;
            const uint64_t e = oq_grid_at(T, c);
            for (int k = 0; k < oq_grid<T>::GW; ++k) q[h * oq_grid<T>::GW + k] = (uint8_t) (((e >> (8 * k)) & 0x7F) | (q[h * oq_grid<T>::GW + k] & 0x80));
        }
    }
}

// ---- the joint move of a sub-block on J: the multiplier ls and the entries of all its groups together
//
// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// When no move of a unit lowers J any more, the row sits in a minimum of the unit moves, and a step of ls (a whole level of the grid for
// every weight of the sub-block) with the entries re-chosen under it is the move that is not there. Like k_grid_joint on kappa2, but the
// form is the tilted second-order model of J: m(de) = de' gJ + 1/2 de' H de, with H its curvature over the SB weights of the
// sub-block (k_sub_pairs and one GEMM with the tilted weights W2: the blocks of the units alone do not hold the terms between
// the units of a sub-block). The model proposes, the exact J decides, as for the units.
// END mathematical exposition.

// P[t][p] = a_ta a_tb for the NP = SB (SB + 1) / 2 pairs (a <= b, row by row) of the SB weights l0 .. l0 + SB - 1, for the tokens of a tile of A
__global__ void k_sub_pairs(const float * A, int64_t count, int n, int l0, int SB, float * P) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int NP = SB * (SB + 1) / 2;
    float v[OQ_SB_MAX];
    for (int k = 0; k < SB; ++k) v[k] = A[i * n + l0 + k];
    int p = 0;
    for (int a = 0; a < SB; ++a) for (int b = a; b < SB; ++b) { P[i * NP + p] = v[a] * v[b]; ++p; }
}

// the best joint move of every sub-block of the rows b0 .. b0 + gridDim.y - 1 by the model: its gain (> 0: J goes down), the new ls (-1: none)
// and the entries of its groups. HS: the blocks of the batch [row of the batch][sub-block][NP]
template <int T, int NT>
__global__ void k_grid_j_joint_prep(const float * X, const int * rows, int b0, int n, oq_fmt F, const float * HS, const float * GJ, const uint8_t * Q,
                                    const uint8_t * LS, const __half * Dh, float * ugain, int * uls, uint16_t * uent) {
    typedef oq_grid<T> GT;
    constexpr int GW = GT::GW, NGRID = GT::NGRID, SB = GT::SB, NG = SB / GW, NP = SB * (SB + 1) / 2;
    extern __shared__ uint64_t sgrid[];
    __shared__ float sH[SB * SB], s_gj[SB], s_gc[SB], s_mag0[SB], s_sgn[SB], s_t[SB], s_w[SB], s_cmag[SB], s_bmag[SB], s_dk[GW];
    __shared__ int s_cidx[NG], s_bidx[NG];
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_bf;
    __shared__ int s_bls;
    const int j = blockIdx.x, rl = blockIdx.y, ri = b0 + rl, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, bb = j * SB;
    const size_t out = (size_t) ri * nsb + j;
    const int ls0 = (int) LS[(size_t) row * nsb + j];
    const float dscale0 = __half2float(Dh[(size_t) row * nsp + bb / QK]) * (float) ls0 * F.gscale;
    if (dscale0 == 0.0f) {
        if (threadIdx.x == 0) { ugain[out] = 0.0f; uls[out] = -1; }
        return;
    }
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    const float * hs = HS + ((size_t) rl * nsb + j) * NP;
    for (int i = threadIdx.x; i < SB * SB; i += NT) {
        const int a = i / SB, b = i % SB, lo = min(a, b), hi = max(a, b);
        sH[i] = hs[lo * SB - lo * (lo - 1) / 2 + (hi - lo)];          // the upper triangle row by row: row lo starts after SB + (SB - 1) + ... entries
    }
    if (threadIdx.x < SB) {
        const int v = Q[(size_t) row * n + bb + threadIdx.x];
        s_mag0[threadIdx.x] = (float) (v & 0x7F);
        s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
        s_gj[threadIdx.x] = GJ[(size_t) ri * n + bb + threadIdx.x];
    }
    if (threadIdx.x == 0) { s_bf = 0.0f; s_bls = -1; }
    __syncthreads();
    const float * x = X + (size_t) row * n + bb;
    for (int ci = 0; ci < 4; ++ci) {
        const int ls1 = ls0 + (ci == 0 ? -2 : ci == 1 ? 2 : ci == 2 ? -4 : 4);
        if (ls1 < 1 || ls1 > F.lsmax) continue;
        const float ds1 = dscale0 * (float) ls1 / (float) ls0;
        if (threadIdx.x < SB) {
            s_t[threadIdx.x] = s_sgn[threadIdx.x] * x[threadIdx.x] / ds1;
            s_w[threadIdx.x] = fmaxf(sH[threadIdx.x * SB + threadIdx.x], 1e-30f);
        }
        __syncthreads();
        for (int h = 0; h < NG; ++h) {                              // the entries nearest to the weights under the new ls, the diagonal of H as the metric
            const int k0 = h * GW;
            float best = 3.4e38f;
            int bi = -1;
            for (int c = threadIdx.x; c < NGRID; c += NT) {
                const uint64_t e = sgrid[c];
                float cost = 0;
                for (int k = 0; k < GW; ++k) { const float dd = (float) ((e >> (8 * k)) & 0x7F) - s_t[k0 + k]; cost += s_w[k0 + k] * dd * dd; }
                if (cost < best) { best = cost; bi = c; }
            }
            const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
            const int cb = __float_as_int(r.y);
            if (threadIdx.x < GW) s_cmag[k0 + threadIdx.x] = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
            if (threadIdx.x == 0) s_cidx[h] = cb;
            __syncthreads();
        }
        if (threadIdx.x < SB) {                                     // g + H de of the candidate
            float acc = s_gj[threadIdx.x];
            for (int b = 0; b < SB; ++b) acc += sH[threadIdx.x * SB + b] * s_sgn[b] * (ds1 * s_cmag[b] - dscale0 * s_mag0[b]);
            s_gc[threadIdx.x] = acc;
        }
        __syncthreads();
        for (int round = 0; round < 2; ++round) {                  // refined on the model, group by group
            for (int h = 0; h < NG; ++h) {
                const int k0 = h * GW;
                float best = 0.0f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float dm[GW];
                    float lin = 0;
                    for (int k = 0; k < GW; ++k) {
                        dm[k] = ds1 * s_sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - s_cmag[k0 + k]);
                        lin += dm[k] * s_gc[k0 + k];
                    }
                    float quad = 0;
                    for (int a = 0; a < GW; ++a) {
                        float rr = 0;
                        for (int b = a + 1; b < GW; ++b) rr += sH[(k0 + a) * SB + k0 + b] * dm[b];
                        quad += dm[a] * (sH[(k0 + a) * SB + k0 + a] * dm[a] + 2.0f * rr);
                    }
                    const float df = 2.0f * lin + quad;
                    if (df < best) { best = df; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                __syncthreads();
                if (r.x < 0.0f && cb >= 0) {
                    if (threadIdx.x < GW) {
                        const float nm = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                        s_dk[threadIdx.x] = ds1 * s_sgn[k0 + threadIdx.x] * (nm - s_cmag[k0 + threadIdx.x]);
                        s_cmag[k0 + threadIdx.x] = nm;
                    }
                    if (threadIdx.x == 0) s_cidx[h] = cb;
                    __syncthreads();
                    if (threadIdx.x < SB) {
                        float acc = 0;
                        for (int k = 0; k < GW; ++k) acc += s_dk[k] * sH[threadIdx.x * SB + k0 + k];
                        s_gc[threadIdx.x] += acc;
                    }
                    __syncthreads();
                }
            }
        }
        float fv = 0;                                               // 2 m(de) = de' (gJ + g_c)
        if (threadIdx.x < SB) fv = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]) * (s_gj[threadIdx.x] + s_gc[threadIdx.x]);
        const float fc = sum_block<NT>(fv, shv);
        if (fc < s_bf) {
            __syncthreads();
            if (threadIdx.x == 0) { s_bf = fc; s_bls = ls1; }
            if (threadIdx.x < SB) s_bmag[threadIdx.x] = s_cmag[threadIdx.x];
            if (threadIdx.x < NG) s_bidx[threadIdx.x] = s_cidx[threadIdx.x];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const bool ok = s_bls > 0 && s_bf < 0.0f;
        ugain[out] = ok ? -0.5f * s_bf : 0.0f;
        uls[out] = ok ? s_bls : -1;
    }
    if (threadIdx.x < NG) uent[out * NG + threadIdx.x] = (uint16_t) s_bidx[threadIdx.x];
}

// A sub-block takes either the moves of its units or its joint move: both change the same weights (and the joint one the multiplier under
// them). By the model, the units against the joint move: the sum of the gains of the units of the sub-block (the best move of each) or the gain
// of the joint move, whichever is larger; the other is dropped for this iteration. Does not depend on the threshold of the line search.
__global__ void k_grid_j_arbiter(int nr, int nunit, int nsb, int upsb, float * ugain, int * ucode, float * sgain, int * sls) {
    const int ri = blockIdx.x;
    for (int j = threadIdx.x; j < nsb; j += blockDim.x) {
        float sum = 0;
        for (int k = 0; k < upsb; ++k) { const float g = ugain[(size_t) ri * nunit + j * upsb + k]; if (g > 0) sum += g; }
        const float sg = sgain[(size_t) ri * nsb + j];
        if (sg > sum) {
            for (int k = 0; k < upsb; ++k) { ugain[(size_t) ri * nunit + j * upsb + k] = 0.0f; ucode[(size_t) ri * nunit + j * upsb + k] = -1; }
        } else {
            sgain[(size_t) ri * nsb + j] = 0.0f;
            sls[(size_t) ri * nsb + j] = -1;
        }
    }
}

// the sub-blocks whose joint move has the gain of the threshold take it: the new ls, the new entries with the signs kept
template <int T, int NT>
__global__ void k_grid_j_jmoves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, uint8_t * LS,
                                const float * ugain, const int * uls, const uint16_t * uent, const int * active = nullptr) {
    constexpr int GW = oq_grid<T>::GW, SB = oq_grid<T>::SB, NG = SB / GW;
    const int ri = active ? active[blockIdx.x] : blockIdx.x, row = rows[ri];
    const int nsb = n >> F.sbs;
    const float lim = thr[ri] * __uint_as_float(maxgain[ri]);
    for (int j = threadIdx.x; j < nsb; j += NT) {
        const size_t o = (size_t) ri * nsb + j;
        const float gain = ugain[o];
        const int ls1 = uls[o];
        if (ls1 < 0 || !(gain > 0) || gain < lim) continue;
        uint8_t * q = Q + (size_t) row * n + j * SB;
        for (int h = 0; h < NG; ++h) {
            const uint64_t e = oq_grid_at(T, (int) uent[o * NG + h]);
            for (int k = 0; k < GW; ++k) q[h * GW + k] = (uint8_t) (((e >> (8 * k)) & 0x7F) | (q[h * GW + k] & 0x80));
        }
        LS[(size_t) row * nsb + j] = (uint8_t) ls1;
    }
}

// instantiated here, launched from run.cu (see descent.cu): the five grid types of the I-quants
template <int T>
void oq_instantiate_grid() {
    static const void * const kernels[] = {
        (const void *) k_grid_sweep<T, 128, true>, (const void *) k_grid_joint<T, 128, true>,
        (const void *) k_grid_j_short<T, 128, 1>, (const void *) k_grid_j_short<T, 128, OQ_J_SHORT>,
        (const void *) k_grid_j_exact<T, 128>, (const void *) k_grid_j_joint_prep<T, 128>,
        (const void *) k_grid_j_moves<T, 128>, (const void *) k_grid_j_jmoves<T, 128> };
    (void) kernels;
}
template void oq_instantiate_grid<OQ_IQ2_XXS>();
template void oq_instantiate_grid<OQ_IQ2_XS>();
template void oq_instantiate_grid<OQ_IQ2_S>();
template void oq_instantiate_grid<OQ_IQ3_XXS>();
template void oq_instantiate_grid<OQ_IQ3_S>();

}  // namespace oqe
