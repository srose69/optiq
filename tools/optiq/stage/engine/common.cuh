// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// OptiQ GPU search for K-quants, legacy blocks and IQ codebooks on real inputs.
//
// For a row x with error e the output error on token t is D_t = c_t (A_t . e) + R_t, where A are the real inputs of the
// slice, c_t a per token factor (router weight, shared expert gate, else 1) and R_t the error the other members of an
// output group put on the same output (other experts, the shared expert). Per row:
//   primary  : J estimates ln P(|D| > t_r) from the empirical cumulant function K(s) = ln mean_t exp(s D_t) over all
//              tokens of the output (two saddle points), t_r = RMS of the reference output (no mean subtraction);
//              J = -inf when no token gets an error as large as the output itself
//   secondary: kappa2 = mean_t D_t^2 (the exact second moment over the tokens, full Gram matrix)
// Rows with J = -inf minimise kappa2 under the constraint that they stay at J = -inf; rows with broken tokens minimise
// J first. Dense reference pull is added only to kappa2; J still sees local error, with the bound RMS(c W Av).
// Group D includes reference/routing/residual corrections when supplied. Moves respect the selected format's codes,
// multipliers, fp16 scales and optional min; grid IQ moves whole codebook units. kappa2 uses g = G e + v kept up
// to date (O(n) per accepted move); J moves use the tilted moments of the exact token distribution and every pass is
// verified on the exact D (GEMM), rows that broke or got worse are reverted.
//
// The output group lives on the device. Of the TA tokens of the output only the T tokens of the slice change while a
// slice is searched; what the other members put on the remaining tokens is constant, so for every row its largest
// values and its sum of squares are taken once, the objective of a candidate reads only the T slice tokens, and the
// full token set is read only by the rows whose error reaches the size of the output (the saddle point sums).
//
// Host side: device memory comes from the stream ordered pool (no synchronisation on free), every host thread has its
// own default stream, cuBLAS handle and cached device state, so worker threads can drive several slices (and GPUs)
// at the same time.

// Internal header of the engine (engine/*.cu): the state shared by its translation units. Public API: optiq-engine.h.
// The files: run.cu (one call of the engine), group.cu (output groups), memory.cu (the device pool, cuBLAS), and the kernels by topic:
// descent.cu (block descent of kappa2), grid.cu (everything that reads the codebooks of the I-quants), tail.cu (J on codes), objective.cu,
// pull.cu, taps.cu (convolution of the rows), factor.cu (the factor of a row and a token after an activation; its activations are in factor.cuh), curvature.cu, util.cu. The kernels launched from another file are declared in kernels.cuh.

#include "optiq-engine.h"
#include "optiq-fmt.h"
#include "optiq-tap-stack.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <memory>
#include <functional>
#include "optiq-cuda-memory.cuh"
#include "optiq-progress.h"
#include <set>

// Set by a call that failed for want of device memory (the retry in optiq_engine_run looks at it), and the share of the workspace
// that a retry is allowed to take.
inline thread_local bool   oq_oom = false;
inline thread_local double oq_vram_scale = 1.0;
inline thread_local bool   oq_group_touched = false;   // a member of an output group has put its error into the group: it is not repeated
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { if (e_ == cudaErrorMemoryAllocation) oq_oom = true; fprintf(stderr, "optiq-engine %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { if (s_ == CUBLAS_STATUS_ALLOC_FAILED) oq_oom = true; fprintf(stderr, "optiq-engine %s:%d cublas %d\n", __FILE__, __LINE__, (int) s_); return -1; } } while (0)
#define DA(p, bytes) CK(dalloc(&(p), (size_t) (bytes)))

struct optiq_group {
    int      device;
    int64_t  R, TA;
    float *  D;
};

namespace oqe {

// defined in memory.cu (and grid.cu for the codebooks)
void pool_setup(int device);
cublasHandle_t blas();
void oq_trim_device(int device);
cudaError_t oq_upload_grids();

static const int QKMAX = 256;                // the largest block of one fp16 scale; QK of a format is F.qk (256, or 32 for the legacy types)

template <class T>
inline cudaError_t dalloc(T ** p, size_t bytes) {
    if (oq_current_allocations) {
        const auto & scope = *oq_current_allocations;
        if (scope.external > scope.limit || scope.allocated > scope.limit - scope.external ||
            bytes > scope.limit - scope.external - scope.allocated) {
            fprintf(stderr, "optiq-engine: workspace budget exceeded (request %zu MiB, live %zu MiB, external %zu MiB, limit %zu MiB)\n",
                    bytes >> 20, (scope.allocated + scope.external) >> 20, scope.external >> 20, scope.limit >> 20);
            if (getenv("OPTIQ_DEBUG_ALLOC")) for (const auto & e : scope.live) fprintf(stderr, "   live %zu MiB\n", e.bytes >> 20);
            return cudaErrorMemoryAllocation;
        }
    }
    const auto e = cudaMallocAsync((void **) p, bytes ? bytes : 1, cudaStreamPerThread);
    if (getenv("OPTIQ_DEBUG_ALLOC") && bytes >= (size_t(16) << 20)) fprintf(stderr, "optiq-engine: alloc %zu MiB\n", bytes >> 20);
    if (e == cudaSuccess && oq_current_allocations) {
        int dev = 0; cudaGetDevice(&dev);
        try { oq_current_allocations->live.push_back({ *p, dev, bytes }); oq_current_allocations->allocated += bytes; }
        catch (...) { cudaFreeAsync(*p, cudaStreamPerThread); *p = nullptr; return cudaErrorMemoryAllocation; }
    }
    return e;
}

inline void dfree(void * p) {
    if (p && cudaFreeAsync(p, cudaStreamPerThread) == cudaSuccess) {
        for (auto * scope = oq_current_allocations; scope; scope = scope->previous) scope->forget(p);
    }
}

// ---------------------------------------------------------------- K-quant structure

// unpacked state of the rows: codes, multipliers, fp16 scale and min of every super-block
struct stp {
    uint8_t * q;      // [R][n]
    uint8_t * ls;     // [R][n/SB]
    uint8_t * lm;     // [R][n/SB]
    __half  * d;      // [R][n/256]
    __half  * dm;     // [R][n/256]
};

// the factor of a row and a token [R][T], on the device as given (float: the table of the caller, the taps of a gated delta product) or as made by the
// engine from the activation (half: R T 2 bytes). One of the two pointers, or none
struct oq_factor_ptr {
    const float * f = nullptr;
    const __half * h = nullptr;
    __host__ __device__ explicit operator bool() const { return f || h; }
    __host__ __device__ oq_factor_ptr operator+(int64_t n) const { oq_factor_ptr p; p.f = f ? f + n : nullptr; p.h = h ? h + n : nullptr; return p; }
    __device__ __forceinline__ float at(size_t i) const { return f ? f[i] : __half2float(h[i]); }
};

// the value of code q (the factor of d (ls - offs)): q - offq for the K and legacy types, the entry of the table for the I-quants
// with one (F.lut), and the step of the value when the code moves by dq (+-1)
// The 16 values are four registers of bytes and a lookup is a select and a shift: the index differs from thread to thread, which
// constant memory serves one thread at a time
constexpr uint32_t oq_lut_word(int i) {
    return (uint32_t) (uint8_t) oq_iq4nl_values[i] | ((uint32_t) (uint8_t) oq_iq4nl_values[i + 1] << 8) |
           ((uint32_t) (uint8_t) oq_iq4nl_values[i + 2] << 16) | ((uint32_t) (uint8_t) oq_iq4nl_values[i + 3] << 24);
}
constexpr uint32_t OQ_LUT_W0 = oq_lut_word(0), OQ_LUT_W1 = oq_lut_word(4), OQ_LUT_W2 = oq_lut_word(8), OQ_LUT_W3 = oq_lut_word(12);
__device__ __forceinline__ float oq_lut(int q) {
    const uint32_t w = (q & 8) ? ((q & 4) ? OQ_LUT_W3 : OQ_LUT_W2) : ((q & 4) ? OQ_LUT_W1 : OQ_LUT_W0);
    return (float) (int) (int8_t) ((w >> (8 * (q & 3))) & 0xFF);
}
constexpr uint32_t oq_mx_word(int i) {
    return (uint32_t) (uint8_t) oq_mxfp4_values[i] | ((uint32_t) (uint8_t) oq_mxfp4_values[i + 1] << 8) |
           ((uint32_t) (uint8_t) oq_mxfp4_values[i + 2] << 16) | ((uint32_t) (uint8_t) oq_mxfp4_values[i + 3] << 24);
}
constexpr uint32_t OQ_MX_W0 = oq_mx_word(0), OQ_MX_W1 = oq_mx_word(4), OQ_MX_W2 = oq_mx_word(8), OQ_MX_W3 = oq_mx_word(12);
__device__ __forceinline__ float oq_lut_mx(int q) {
    const uint32_t w = (q & 8) ? ((q & 4) ? OQ_MX_W3 : OQ_MX_W2) : ((q & 4) ? OQ_MX_W1 : OQ_MX_W0);
    return (float) (int) (int8_t) ((w >> (8 * (q & 3))) & 0xFF);
}
__device__ __forceinline__ float oq_table(const oq_fmt & F, int q) { return F.lut == 2 ? oq_lut_mx(q & 15) : oq_lut(q & 15); }
__device__ __forceinline__ float oq_v(const oq_fmt & F, int q) {
    if (F.grid) return ((q & 0x80) ? -1.0f : 1.0f) * (float) (q & 0x7F) * F.gscale;        // the grid types: bit 7 the sign, the rest the magnitude
    return F.lut ? oq_table(F, q) : (float) (q - F.offq);
}
__device__ __forceinline__ float oq_dv(const oq_fmt & F, int q, int dq) { return F.lut ? oq_table(F, q + dq) - oq_table(F, q) : (float) dq; }

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The fp16 scale a line search lands on: the nearest fp16 to nv; for a power-of-two scale (MXFP4) the better of the two powers
// of two around it for the quadratic change 2 delta lin + delta^2 quad of the objective (positive: the sign is in the codes)
// END mathematical exposition.
__device__ __forceinline__ __half oq_scale_to(const oq_fmt & F, float nv, float hv, float lin, float quad) {
    if (!F.pow2) return __float2half_rn(nv);
    const float lo_min = 5.9604645e-8f, hi_max = 32768.0f;  // 2^-24 and 2^15: the powers of two fp16 has
    const float v = fminf(fmaxf(nv, lo_min), hi_max);
    const float lo = exp2f(floorf(log2f(v))), hi = fminf(2.0f * lo, hi_max);
    auto df = [&](float s) { const float d = s - hv; return 2.0f * d * lin + d * d * quad; };
    return __float2half_rn(df(hi) < df(lo) ? hi : lo);
}

__device__ __forceinline__ float recon(const oq_fmt & F, const uint8_t * q, const uint8_t * ls, const uint8_t * lm, const __half * d, const __half * dm, int l) {
    const int QK = F.qk;
    const int j = l >> F.sbs, s = l / QK;
    return __half2float(d[s]) * (float) ((int) ls[j] - F.offs) * oq_v(F, q[l]) - __half2float(dm[s]) * (float) lm[j];
}

// ---------------------------------------------------------------- block reductions on shuffles

struct ff { float hi, lo; };
__device__ __forceinline__ void ff_add(ff & a, float x) { const float s = a.hi + x, bp = s - a.hi; a.lo += (a.hi - (s - bp)) + (x - bp); a.hi = s; }
__device__ __forceinline__ ff ff_merge(ff a, ff b) { const float s = a.hi + b.hi, bp = s - a.hi; const float lo = (a.hi - (s - bp)) + (b.hi - bp) + a.lo + b.lo; const float hi = s + lo; return { hi, lo - (hi - s) }; }

// sh: at least NT / 32 entries; every thread gets the result, summed in the same order
template <int NT>
__device__ __forceinline__ float sum_block(float v, float * sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) r += sh[i];
    __syncthreads();
    return r;
}

template <int NT>
__device__ __forceinline__ float block_max(float v, float * sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) r = fmaxf(r, sh[i]);
    __syncthreads();
    return r;
}

// shv / shi hold two sets of NT / 32 slots, par picks one: a call needs no barrier after its reads, the next call with the
// same par is at least one barrier later (the caller alternates par and keeps a barrier between calls of equal par)
template <int NT>
__device__ __forceinline__ float2 argmin_block(float v, int idx, float * shv, int * shi, int par) {
    shv += par * (NT / 32); shi += par * (NT / 32);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, v, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov < v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((threadIdx.x & 31) == 0) { shv[threadIdx.x >> 5] = v; shi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    float bv = shv[0];
    int bi = shi[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) if (shv[i] < bv || (shv[i] == bv && shi[i] < bi)) { bv = shv[i]; bi = shi[i]; }
    return make_float2(bv, __int_as_float(bi));
}

// sh: at least 3 * NT / 32 entries
template <int NT>
__device__ inline void block_red3(ff a, ff b, ff c, ff * sh, double & ra, double & rb, double & rc) {
    constexpr int NW = NT / 32;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const ff oa = { __shfl_xor_sync(0xffffffff, a.hi, o), __shfl_xor_sync(0xffffffff, a.lo, o) };
        const ff ob = { __shfl_xor_sync(0xffffffff, b.hi, o), __shfl_xor_sync(0xffffffff, b.lo, o) };
        const ff oc = { __shfl_xor_sync(0xffffffff, c.hi, o), __shfl_xor_sync(0xffffffff, c.lo, o) };
        a = ff_merge(a, oa); b = ff_merge(b, ob); c = ff_merge(c, oc);
    }
    if ((threadIdx.x & 31) == 0) { const int w = threadIdx.x >> 5; sh[w] = a; sh[NW + w] = b; sh[2 * NW + w] = c; }
    __syncthreads();
    ff ta = sh[0], tb = sh[NW], tc = sh[2 * NW];
    #pragma unroll
    for (int i = 1; i < NW; ++i) { ta = ff_merge(ta, sh[i]); tb = ff_merge(tb, sh[NW + i]); tc = ff_merge(tc, sh[2 * NW + i]); }
    ra = (double) ta.hi + ta.lo; rb = (double) tb.hi + tb.lo; rc = (double) tc.hi + tc.lo;
    __syncthreads();
}

struct robj {
    double J;          // ln P(|D| > t), -inf when no token reaches t
    double k2;         // mean D^2
    float  s[2];       // saddle points (+, -)
    float  pi[2];      // side weights
    float  zmax[2];
    float  K[2];       // K at the saddle point of each side
    float  dmax;       // max |D| / t
};

#define OQ_NP_MAX 36
__device__ __forceinline__ float warp_sum32(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// A CTA of OQ_BD_WPB warps, one sub-block per warp (a CTA of one warp hits the limit of 32 resident CTAs per SM: half of the warps of a Pascal SM). The Gram block is the
// matrix itself when the row has no taps (np == 1: DIRECT), and the symmetric matrix is read as rows (coalesced, hot in L1) from where it is, so a warp keeps no copy of it in
// shared memory (4.4 KB a warp: 21 warps an SM at most); with the mix of taps (np > 1) the mixed block is made once into shared memory
#define OQ_BD_WPB 4

struct bd_packet {
    float strongest;
    float next_cut;
    float predicted_gain;
    int winner;
};

#define OQ_J_SHORT 3

// ---------------------------------------------------------------- host

// D (R x T, row major, rows contiguous over tokens) = E A' with E R x n and A T x n (both row major)
inline int gemm_D(const float * dA, int64_t T, int n, const float * dE, int64_t R, float * dD, int64_t ldd, float alpha = 1.0f, float beta = 0.0f) {
    CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, (int) T, (int) R, n, &alpha, dA, n, dE, n, &beta, dD, (int) ldd));
    return 0;
}

inline unsigned nblk(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// D = alpha A E' + beta D over the tokens of the source (tiles streamed from the host, or A resident on the device)
inline int gemm_source(oq_activation_tiles * tiles, const float * dA, int64_t T, int n,
                       const float * E, int64_t R, float * D, int64_t ldd, float alpha = 1.0f, float beta = 0.0f) {
    if (!tiles) return gemm_D(dA, T, n, E, R, D, ldd, alpha, beta);
    return tiles->each([&](const float * A, int64_t first, int64_t count) -> int {
        CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, (int) count, (int) R, n,
                      &alpha, A, n, E, n, &beta, D + first, (int) ldd));
        return 0;
    });
}

inline size_t workspace_bytes(size_t reusable = 0, bool per_worker = true) {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return 0;
    int device = 0; cudaGetDevice(&device);
    cudaMemPool_t pool;
    uint64_t reserved = 0, used = 0;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && reserved > used) {
        free += size_t(reserved - used);
    }
    free = std::min(total, free + reusable);
    const size_t reserve = size_t(512) << 20;
    const size_t share = per_worker ? size_t(std::max(1, oq_device_workers().load())) : 1;
    const size_t available = size_t(double(free > reserve ? free - reserve : free / 2) * oq_vram_scale) / share;
    return std::min(available, oq_env_mb("OPTIQ_VRAM_MB", available));
}

#define OQ_TAP_MAX 8
#define OQ_TAP_CHUNK 2048

}  // namespace oqe
