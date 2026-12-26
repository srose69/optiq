// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The output group of the MoE (and of the values of a gated delta product): its buffer on the device and the members that add to it.

#include "common.cuh"
#include "kernels.cuh"

namespace oqe {

// ---------------------------------------------------------------- output group


extern "C" optiq_group * optiq_group_create(int device, int64_t R, int64_t TA) {
    if (R <= 0 || R > INT_MAX || TA <= 0 || TA > INT_MAX || size_t(R) > SIZE_MAX / (size_t(TA) * 4)) return nullptr;
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    pool_setup(device);
    optiq_group * g = new optiq_group{ device, R, TA, nullptr };
    if (cudaMalloc((void **) &g->D, (size_t) R * TA * 4) != cudaSuccess) {
        // what the pool keeps (this thread's and the other workers' freed memory) is not available to cudaMalloc: give it back
        cudaGetLastError();
        oq_trim_device(device);
        if (cudaMalloc((void **) &g->D, (size_t) R * TA * 4) != cudaSuccess) { cudaGetLastError(); delete g; return nullptr; }
    }
    if (cudaMemset(g->D, 0, (size_t) R * TA * 4) != cudaSuccess) { cudaFree(g->D); delete g; return nullptr; }
    return g;
}

extern "C" void optiq_group_free(optiq_group * g) {
    if (!g) return;
    cudaSetDevice(g->device);
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaFree(g->D);
    delete g;
}

// Gather BOS inputs from the already uploaded member tile, together with their routing metadata.
__global__ void k_group_first_inputs(const float * A, int n, int64_t tile_first, const int64_t * rows, int64_t count,
                                     const int32_t * tok, const float * c, float * out, int32_t * otok, float * oc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * n) return;
    const int64_t t = i / n, r = rows[t];
    out[i] = A[(r - tile_first) * n + i % n];
    if (i % n == 0) { otok[t] = tok[r]; oc[t] = c ? c[r] : 1.0f; }
}

__global__ void k_reference_tile(const float * A, const uint16_t * Ad, float * Av, int64_t count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) Av[i] = A[i] - __uint_as_float(uint32_t(Ad[i]) << 16);
}

static int group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                     const int32_t * tok, float alpha, const float * W, const int64_t * first_rows, int64_t nfirst, const optiq_activation_source * source = nullptr,
                     const uint16_t * A16 = nullptr, const optiq_taps * taps = nullptr, const uint16_t * Ad = nullptr) {
    if (!g || (!A && !source && !A16) || !E || R != g->R || T <= 0 || T > INT_MAX || n <= 0) return -2;
    if (nfirst < 0 || nfirst > T || (nfirst && (!W || !first_rows))) return -2;
    if (taps && (tok || !taps->w || taps->K < 1 || taps->K > OQ_TAP_MAX || T > g->TA)) return -2;
    // the first token of a sequence reads only the current token through the taps: its first-row correction is the one of the matrix, times w_0 and the row factor
    if (taps && taps->seq > 0) for (int64_t i = 0; i < nfirst; ++i) if (first_rows[i] % taps->seq) return -2;
    for (int64_t i = 0; i < nfirst; ++i)
        if (first_rows[i] < 0 || first_rows[i] >= T || (i && first_rows[i] <= first_rows[i - 1])) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    const size_t requested = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    allocations.limit = workspace_bytes();
    if (!requested || !allocations.limit) return -2;
    const size_t tile_bytes = std::min(requested, std::max<size_t>(size_t(n) * 4, allocations.limit / 16));
    allocations.external = 2 * std::min(tile_bytes, size_t(T) * n * 4);
    oq_activation_tiles tiles;
    CK(A16 && !A && !source ? tiles.init16(A16, T, n, tile_bytes) : tiles.init(A, T, n, tile_bytes, false, source));
    const int64_t TC = tiles.capacity();
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (size_t(32) << 20) / (size_t(TC) * 4)));
    float *dE, *dD, *dc = nullptr;
    int32_t * dtok;
    DA(dE, size_t(R) * n * 4); DA(dD, size_t(RC) * TC * 4); DA(dtok, T * 4);
    uint16_t * dDelta16 = nullptr;
    float * dReference = nullptr;
    if (Ad) {
        DA(dDelta16, size_t(TC) * n * sizeof(uint16_t));
        DA(dReference, size_t(TC) * n * sizeof(float));
    }
    CK(cudaMemcpy(dE, E, size_t(R) * n * 4, cudaMemcpyHostToDevice));
    if (c) { DA(dc, T * 4); CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice)); }
    // the convolution of the rows: their taps, and the last K - 1 projected errors of the tile before, per row
    float * dTapW = nullptr, * dCarry = nullptr, * dRowcG = nullptr;
    if (taps) {
        DA(dTapW, size_t(R) * taps->K * 4);
        CK(cudaMemcpy(dTapW, taps->w, size_t(R) * taps->K * 4, cudaMemcpyHostToDevice));
        if (taps->K > 1) { DA(dCarry, size_t(R) * (taps->K - 1) * 4); CK(cudaMemset(dCarry, 0, size_t(R) * (taps->K - 1) * 4)); }
        if (taps->rowc) { DA(dRowcG, size_t(R) * T * 4); CK(cudaMemcpy(dRowcG, taps->rowc, size_t(R) * T * 4, cudaMemcpyHostToDevice)); }
    }
    std::vector<int32_t> identity;
    if (!tok) { identity.resize(T); for (int64_t t = 0; t < T; ++t) identity[t] = int32_t(t); tok = identity.data(); }
    CK(cudaMemcpy(dtok, tok, T * 4, cudaMemcpyHostToDevice));
    float * dW = nullptr, * dFirstA = nullptr, * dFirstC = nullptr;
    int64_t * dFirstRows = nullptr;
    int32_t * dFirstTok = nullptr;
    if (nfirst) {
        const size_t capacity = (size_t) std::min(nfirst, TC);
        DA(dW, size_t(R) * n * 4); DA(dFirstA, capacity * n * 4);
        DA(dFirstC, capacity * 4); DA(dFirstTok, capacity * 4); DA(dFirstRows, size_t(nfirst) * 8);
        CK(cudaMemcpy(dW, W, size_t(R) * n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dFirstRows, first_rows, size_t(nfirst) * 8, cudaMemcpyHostToDevice));
    }
    int64_t bos_end = 0;
    if (tiles.each([&](const float * a, int64_t first, int64_t count) -> int {
        if (Ad) {
            const int64_t elements = count * n;
            CK(cudaMemcpy(dDelta16, Ad + size_t(first) * n, size_t(elements) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            k_reference_tile<<<nblk(elements), 256>>>(a, dDelta16, dReference, elements);
            a = dReference;
        }
        const int64_t bos_begin = bos_end;
        while (bos_end < nfirst && first_rows[bos_end] < first + count) ++bos_end;
        const int64_t nbos = bos_end - bos_begin;
        if (nbos) k_group_first_inputs<<<nblk(nbos * n), 256>>>(a, n, first, dFirstRows + bos_begin, nbos, dtok, dc, dFirstA, dFirstTok, dFirstC);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(a, count, n, dE + size_t(r0) * n, rc, dD, count)) return -1;
            if (taps) {
                k_tap_fir<<<(unsigned) rc, 256>>>(dD, count, count, first, taps->seq, dTapW, taps->K, nullptr, r0, dCarry);
                if (dRowcG) k_row_factor<<<nblk(rc * count), 256>>>(dD, count, count, rc, oq_factor_ptr{dRowcG + first, nullptr}, T, nullptr, r0, 0);
            }
            k_scatter_add<<<nblk(rc * count), 256>>>(g->D, g->TA, dtok + first, dD, count, rc, r0, dc ? dc + first : nullptr, alpha);
            if (nbos) {
                if (gemm_D(dFirstA, nbos, n, dW + size_t(r0) * n, rc, dD, nbos)) return -1;
                if (taps) k_first_taps<<<nblk(rc * nbos), 256>>>(dD, nbos, rc, r0, dTapW, taps->K, oq_factor_ptr{dRowcG, nullptr}, T, dFirstRows + bos_begin);
                k_scatter_add<<<nblk(rc * nbos), 256>>>(g->D, g->TA, dFirstTok, dD, nbos, rc, r0, dFirstC, -1.0f);
            }
        }
        return 0;
    })) return -1;
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int optiq_group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                               const int32_t * tok, float alpha) {
    return group_add(g, A, T, n, E, R, c, tok, alpha, nullptr, nullptr, 0);
}

extern "C" int optiq_group_add_start(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                                     const int32_t * tok, const float * W, const int64_t * first_rows, int64_t nfirst) {
    return group_add(g, A, T, n, E, R, c, tok, 1.0f, W, first_rows, nfirst);
}

extern "C" int optiq_group_add_source(optiq_group * g, const float * A, const optiq_activation_source * source, const uint16_t * A16,
    int64_t T, int n, const float * E, int64_t R, const float * c, const int32_t * tok,
    float alpha, const float * W, const int64_t * first_rows, int64_t nfirst) {
    return group_add(g, A, T, n, E, R, c, tok, alpha, W, first_rows, nfirst, source, A16);
}

extern "C" int optiq_group_add_source_taps(optiq_group * g, const float * A, const optiq_activation_source * source, const uint16_t * A16,
    int64_t T, int n, const float * E, int64_t R, const float * c, float alpha, const optiq_taps * taps,
    const float * W, const int64_t * first_rows, int64_t nfirst) {
    if (!taps) return -2;
    return group_add(g, A, T, n, E, R, c, nullptr, alpha, W, first_rows, nfirst, source, A16, taps);
}

extern "C" int optiq_group_subtract_reference_taps(optiq_group * g, const float * A, const uint16_t * A16, const uint16_t * Ad,
    int64_t T, int n, const float * W, int64_t R, const float * c, const optiq_taps * taps) {
    if (!Ad || !taps) return -2;
    return group_add(g, A, T, n, W, R, c, nullptr, -1.0f, nullptr, nullptr, 0, nullptr, A16, taps, Ad);
}

__global__ void k_group_clear_first(float * G, int64_t TA, int64_t total, int64_t first_count, int seq) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) G[(i / first_count) * TA + (i % first_count) * seq] = 0.0f;
}

extern "C" int optiq_group_clear_first(optiq_group * g, int seq) {
    if (!g || seq <= 0) return -2;
    oq_device_guard lock(g->device);
    CK(cudaSetDevice(g->device));
    const int64_t count = (g->TA + seq - 1) / seq;
    k_group_clear_first<<<nblk(g->R * count), 256>>>(g->D, g->TA, g->R * count, count, seq);
    CK(cudaGetLastError());
    return 0;
}

// G[r][t0 + t] += S[t][r] for a chunk of tokens, S the chunk as [tt][R] bf16; the tokens t0 + t that are the first of a sequence (seq > 0) are skipped
__global__ void k_group_add_drift(float * G, int64_t TA, int64_t R, const uint16_t * S, int64_t t0, int64_t tt, int seq) {
    const int64_t total = R * tt;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / tt, t = i % tt;
        if (seq > 0 && (t0 + t) % seq == 0) continue;
        G[r * TA + t0 + t] += __uint_as_float((uint32_t) S[t * R + r] << 16);
    }
}

// The group rows are the channels col0 .. col0 + R of the stream: the distance of the stream from the vanilla one where the group writes into it,
// S [TA][ld] in bf16, is added to the group (the first token of every `seq` tokens is left out, seq = 0: none)
extern "C" int optiq_group_add_drift(optiq_group * g, const uint16_t * S, int64_t ld, int64_t col0, int seq) {
    if (!g || !S || ld < col0 + g->R) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    const int64_t tt_max = std::max<int64_t>(1, std::min<int64_t>(g->TA, (size_t(64) << 20) / (size_t(g->R) * 2)));
    uint16_t * dS;
    DA(dS, size_t(tt_max) * g->R * 2);
    for (int64_t t0 = 0; t0 < g->TA; t0 += tt_max) {
        const int64_t tt = std::min(tt_max, g->TA - t0);
        CK(cudaMemcpy2D(dS, (size_t) g->R * 2, S + t0 * ld + col0, (size_t) ld * 2, (size_t) g->R * 2, (size_t) tt, cudaMemcpyHostToDevice));
        k_group_add_drift<<<nblk(g->R * tt), 256>>>(g->D, g->TA, g->R, dS, t0, tt, seq);
    }
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

template <int NT>
__global__ void k_group_stats(const float * G, int64_t TA, double * sum2, float * maxabs) {
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const float * g = G + (size_t) blockIdx.x * TA;
    float mx = 0;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < TA; t += NT) { const float v = g[t]; mx = fmaxf(mx, fabsf(v)); ff_add(q, v * v); }
    mx = block_max<NT>(mx, shm);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) { sum2[blockIdx.x] = s2; maxabs[blockIdx.x] = mx; }
}

extern "C" int optiq_group_row_stats(optiq_group * g, double * sum2, double * max_abs) {
    if (!g) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    double * ds;
    float * dm;
    DA(ds, (size_t) g->R * 8); DA(dm, (size_t) g->R * 4);
    k_group_stats<256><<<(unsigned) g->R, 256>>>(g->D, g->TA, ds, dm);
    std::vector<float> m(g->R);
    CK(cudaMemcpy(sum2, ds, (size_t) g->R * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(m.data(), dm, (size_t) g->R * 4, cudaMemcpyDeviceToHost));
    for (int64_t r = 0; r < g->R; ++r) max_abs[r] = m[r];
    dfree(ds); dfree(dm);
    return 0;
}

// (k_group_stats is also launched from run.cu: see descent.cu)
void oq_instantiate_group() {
    static const void * const kernels[] = { (const void *) k_group_stats<256> };
    (void) kernels;
}

}  // namespace oqe
