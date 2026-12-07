// OptiQ engine: q4_K quantization of the rows of one slice against the real activations of its input
//
// For a row x with error e the output error on token t is D_t = c_t (A_t . e) + R_t, where A are the real inputs of the
// slice, c_t a per token factor (router weight, shared expert gate, else 1) and R_t the error the other members of an
// output group put on the same output (other experts, the shared expert). Per row:
//   primary  : J = ln P(|D| > t_r) from the exact empirical cumulant function K(s) = ln mean_t exp(s D_t) over all
//              tokens of the output (two saddle points), t_r = sigma of the output of the row in bf16;
//              J = -inf when no token gets an error as large as the output itself
//   secondary: kappa2 = mean_t D_t^2 (the exact second moment over the tokens, full Gram matrix)
// Rows with J = -inf minimise kappa2 under the constraint that they stay at J = -inf; rows with broken tokens minimise
// J first. The search runs on the real q4_K structure: 4-bit codes, 6-bit sub-block multipliers, fp16 super-block
// scale and min, by coordinate moves to a local minimum; kappa2 moves cost O(1) per trial with g = G e + v kept up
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
#include "optiq-engine.h"
#include "optiq-fmt.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "optiq-engine %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "optiq-engine %s:%d cublas %d\n", __FILE__, __LINE__, (int) s_); return -1; } } while (0)
#define DA(p, bytes) CK(dalloc(&(p), (size_t) (bytes)))

static const int QKMAX = 256;                 // the largest block of one fp16 scale; QK of a format is F.qk (256, or 32 for the legacy types)

struct optiq_group {
    int      device;
    int64_t  R, TA;
    float *  D;
};

// ---------------------------------------------------------------- device memory and cuBLAS

static void pool_setup(int device) {
    static std::mutex mu;
    static bool done[16];
    std::lock_guard<std::mutex> lk(mu);
    if (device < 0 || device >= 16 || done[device]) return;
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        uint64_t thr = UINT64_MAX;                       // keep what was allocated, a free must not return it to the OS
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);
    }
    done[device] = true;
}

template <class T>
static cudaError_t dalloc(T ** p, size_t bytes) {
    return cudaMallocAsync((void **) p, bytes ? bytes : 1, cudaStreamPerThread);
}

static void dfree(void * p) {
    if (p) cudaFreeAsync(p, cudaStreamPerThread);
}

static cublasHandle_t blas() {
    thread_local cublasHandle_t h[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!h[dev]) {
        if (cublasCreate(&h[dev]) != CUBLAS_STATUS_SUCCESS) { h[dev] = nullptr; return nullptr; }
        cublasSetStream(h[dev], cudaStreamPerThread);
    }
    return h[dev];
}

extern "C" void optiq_engine_trim(void) {
    int cur = 0, n = 0;
    cudaGetDevice(&cur);
    if (cudaGetDeviceCount(&n) != cudaSuccess) return;
    for (int d = 0; d < n; ++d) {
        cudaMemPool_t pool;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        cudaDeviceSynchronize();
        if (cudaDeviceGetDefaultMemPool(&pool, d) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    }
    cudaSetDevice(cur);
}

// The maximum dynamic shared memory of a kernel is a property of the function, shared by every thread that launches it: set to
// what one row needs it would be changed under the feet of another thread working on a row of another width. It is set once
// per function and device to everything the device allows after the static shared memory of the kernel; a launch asks for
// what it needs
#include <set>
template <class K>
static cudaError_t max_dyn_smem(K fn) {
    static std::mutex mu;
    static std::set<std::pair<const void *, int>> done;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    if (done.count({ (const void *) fn, dev })) return cudaSuccess;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaError_t e = cudaFuncGetAttributes(&fa, (const void *) fn);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int) fa.sharedSizeBytes);
    if (e == cudaSuccess) done.insert({ (const void *) fn, dev });
    return e;
}

extern "C" int optiq_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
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

__device__ __forceinline__ float recon(const oq_fmt & F, const uint8_t * q, const uint8_t * ls, const uint8_t * lm, const __half * d, const __half * dm, int l) {
    const int QK = F.qk;
    const int j = l >> F.sbs, s = l / QK;
    return __half2float(d[s]) * (float) ((int) ls[j] - F.offs) * (float) ((int) q[l] - F.offq) - __half2float(dm[s]) * (float) lm[j];
}

// e = x_hat - x for all rows
__global__ void k_err(const float * X, int n, oq_fmt F, int64_t total, stp s, float * E) {
    const int QK = F.qk;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / n;
    const int l = (int) (i % n);
    const int nsb = n >> F.sbs;
    E[i] = recon(F, s.q + row * n, s.ls + row * nsb, s.lm + row * nsb, s.d + row * (n / QK), s.dm + row * (n / QK), l) - X[i];
}

// the rows with mask[row] set are copied from src to dst: one launch instead of five copies per row
__global__ void k_copy_rows(const uint8_t * mask, int n, int nsb, int QK, stp dst, stp src) {
    const int row = blockIdx.x;
    if (!mask[row]) return;
    const int nb = n / QK;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst.q[(size_t) row * n + i] = src.q[(size_t) row * n + i];
    for (int i = threadIdx.x; i < nsb; i += blockDim.x) {
        dst.ls[(size_t) row * nsb + i] = src.ls[(size_t) row * nsb + i];
        dst.lm[(size_t) row * nsb + i] = src.lm[(size_t) row * nsb + i];
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        dst.d[(size_t) row * nb + i]  = src.d[(size_t) row * nb + i];
        dst.dm[(size_t) row * nb + i] = src.dm[(size_t) row * nb + i];
    }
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
__device__ void block_red3(ff a, ff b, ff c, ff * sh, double & ra, double & rb, double & rc) {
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

struct robj {
    double J;          // ln P(|D| > t), -inf when no token reaches t
    double k2;         // mean D^2
    float  s[2];       // saddle points (+, -)
    float  pi[2];      // side weights
    float  zmax[2];
    float  K[2];       // K at the saddle point of each side
    float  dmax;       // max |D| / t
};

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
__global__ void k_tilt_weights(const float * D, int64_t T, int64_t TO, const robj * O, float * W1, float * W2) {
    const int ri = blockIdx.y;
    const robj o = O[ri];
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < T; t += (int64_t) gridDim.x * blockDim.x) {
        float a = 0, b = 0;
        const float d = D[(size_t) ri * T + t];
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

// ---------------------------------------------------------------- kappa2 descent: one block per row
//
// f(e) = e' G e + 2 v' e up to a constant, g = G e + v; a code move of element l by dq changes e_l by
// delta = d_eff dq and f by 2 delta g_l + delta^2 G_ll; a multiplier move of sub-block j changes its 32 errors by
// d_blk q_l (ls) or -dmin_blk (lm); a fp16 step of the super-block scale or min changes its 256 errors.
// Moves are taken steepest first (the best of all candidates of the row) until none improves f.

// diagonal blocks of G in compact form, shared by all rows: Gs[j] = G[SB j.., SB j..] (SB x SB), Gb[s] (256 x 256)
__global__ void k_diag_blocks(const float * G, int n, int SB, int QK, float * Gs, float * Gb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ns = (int64_t) (n / SB) * SB * SB, nbk = (int64_t) (n / QK) * QK * QK;
    if (i < ns) {
        const int64_t j = i / (SB * SB), a = (i % (SB * SB)) / SB, c = i % SB;
        Gs[i] = G[(j * SB + a) * n + j * SB + c];
    } else if (i < ns + nbk) {
        const int64_t k = i - ns, sb = k / (QK * QK), a = (k % (QK * QK)) / QK, c = k % QK;
        Gb[k] = G[(sb * QK + a) * n + sb * QK + c];
    }
}

// kappa2 descent of one row per block (NT = 128 or 256 threads): f(e) = e'Ge + 2v'e, g = Ge + v given in G0 (from a GEMM).
// Tiers: code moves (O(1) per candidate), then multiplier moves (SB x SB form), then fp16 super-block moves
// (256 x 256 form, one candidate at a time by the whole block); any accepted move returns to the code tier. A move
// is taken only when it lowers f by more than tol = 1e-7 of |e'(g - v)| + 2|v'e|, so the descent terminates.
template <int NT>
__global__ void k_k2_descent(const float * X, int n, oq_fmt F, const float * G, const float * Gs, const float * Gb, const float * G0,
                             const float * V, const int * rows, stp S, float * E, int max_moves,
                             unsigned long long * stats, unsigned long long * prof) {
    const int QK = F.qk;
    extern __shared__ float smem[];
    float * g = smem;                 // [n]
    // e: shared memory next to g, or for rows too wide for it (n > 8192) the output row E itself, in global memory
    float * e = n > 8192 ? E + (size_t) rows[blockIdx.x] * n : g + n;
    // w_d = Gb u_d and w_m = Gb u_m of every super-block (u_d: change of the error per unit of d, u_m per unit of dmin),
    // kept up to date by the moves, so that a tier 3 candidate is two dot products of length 256 instead of a 256 x 256
    // matrix-vector product read from memory (a row of up to 4096 weights; wider rows use the plain evaluation)
    const bool use_w = n <= 4096;
    float * wd = e + n;               // [n]
    float * wm = wd + n;              // [n], affine types only
    __shared__ float s_du, s_u[32];
    __shared__ int s_sp, s_ll, s_i0, s_ismin;
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_del[QKMAX];
    __shared__ int s_l0, s_cnt;
    const int SB = F.SB, sbs = F.sbs, SB2 = SB * SB, SBS = SB + 1;
    const int row = rows[blockIdx.x];
    const int nsb = n >> sbs, nsp = n / QK;
    const int nlm = F.has_min ? 2 : 1;                    // candidates per sub-block / block: the multiplier (and the min)
    uint8_t * q = S.q + (size_t) row * n;
    uint8_t * ls = S.ls + (size_t) row * nsb;
    uint8_t * lm = S.lm + (size_t) row * nsb;
    __half * dh = S.d + (size_t) row * nsp;
    __half * dmh = S.dm + (size_t) row * nsp;
    const float * x = X + (size_t) row * n;
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        e[l] = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        g[l] = G0[(size_t) row * n + l];
        const float vl = V ? V[(size_t) row * n + l] : 0.0f;
        scale += fabsf(e[l] * (g[l] - vl)) + 2.0f * fabsf(vl * e[l]);
        ref += Gs[(size_t) (l >> sbs) * SB2 + (l & (SB - 1)) * SBS] * x[l] * x[l];
    }
    // a gain below the rounding noise of the energy of the output itself (ref = sum G_ll x_l^2) is no gain: without
    // the floor a row whose error is already ~0 (few tokens, rank deficient G) cycles on rounding noise forever
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    max_moves = min(max_moves, 64 * n);
    if (use_w) {
        for (int sp = 0; sp < nsp; ++sp) {
            for (int pass = 0; pass < (F.has_min ? 2 : 1); ++pass) {
                for (int a = threadIdx.x; a < QK; a += NT) {
                    const int la = sp * QK + a;
                    s_del[a] = pass == 0 ? (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -(float) lm[la >> sbs];
                }
                __syncthreads();
                float * w = pass == 0 ? wd : wm;
                for (int a = threadIdx.x; a < QK; a += NT) {
                    const float * B = Gb + (size_t) sp * QK * QK + a;
                    float acc = 0;
                    for (int b2 = 0; b2 < QK; ++b2) acc += B[(size_t) b2 * QK] * s_del[b2];
                    w[sp * QK + a] = acc;
                }
                __syncthreads();
            }
        }
    }
    int accepted = 0, ev2 = 0, ev3 = 0, mv2 = 0, mv3 = 0;
    long long c_t1 = 0, c_t2 = 0, c_t3 = 0, c_ap = 0, c_init = 0;
    const long long k_start = prof ? clock64() : 0;
    long long pd = k_start;                // stamps: the clock64 around the phases of a move, kept for thread 0 only
    if (prof) c_init = 0;
    for (int mv = 0; mv < max_moves; ++mv) {
        const long long p0 = prof ? clock64() : 0;
        // tier 1: code moves
        float best = 0.0f;
        int bi = -1;
        for (int l = threadIdx.x; l < n; l += NT) {
            const int j = l >> sbs;
            const float deff = __half2float(dh[l / QK]) * (float) ((int) ls[j] - F.offs);
            const float Gll = Gs[(size_t) j * SB2 + (l & (SB - 1)) * SBS];
            for (int dq = -1; dq <= 1; dq += 2) {
                const int nq = q[l] + dq;
                if (nq < 0 || nq > F.nmax) continue;
                const float del = deff * dq;
                const float df = 2 * del * g[l] + del * del * Gll;
                if (df < best) { best = df; bi = l * 2 + (dq > 0); }
            }
        }
        float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
        int kind = 0;
        unsigned short bnh = 0;                // tier 3: the chosen new fp16 value
        const long long pa = prof ? clock64() : 0;
        long long pb = pa, pc = pa;
        if (!(r.x < -tol)) {
            __syncthreads();                   // tiers 2 and 3 read the g and q of other threads (the end of a move has no barrier)
            ++ev2;
            // tier 2: multiplier moves; every (sub-block, ls or lm) is a line along u (per unit of the multiplier), the
            // change of f for s units is 2 s lin + s^2 quad exactly, so the best integer s comes in one evaluation:
            // candidate c = nlm j + (lm), packed as c * 1024 + s + 512
            best = 0.0f; bi = -1;
            for (int c = threadIdx.x; c < (F.nols ? 0 : nsb * nlm); c += NT) {
                const int j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                const float * B = Gs + (size_t) j * SB2;
                float lin = 0, quad = 0;
                for (int a = 0; a < SB; ++a) {
                    const float da = isls ? db * (float) ((int) q[j * SB + a] - F.offq) : -dmb;
                    lin += da * g[j * SB + a];
                    float row_acc = 0;
                    for (int b2 = 0; b2 < SB; ++b2) {
                        const float dbv = isls ? db * (float) ((int) q[j * SB + b2] - F.offq) : -dmb;
                        row_acc += B[a * SB + b2] * dbv;
                    }
                    quad += da * row_acc;
                }
                if (!(quad > 0)) continue;
                const int cur = isls ? ls[j] : lm[j];
                const int hi = isls ? F.lsmax : F.lmmax;
                int s = (int) lrintf(-lin / quad);
                s = max(-cur, min(hi - cur, s));
                if (s == 0) continue;
                const float df = 2.0f * s * lin + (float) s * s * quad;
                if (df < best) { best = df; bi = c * 1024 + s + 512; }
            }
            r = argmin_block<NT>(best, bi, shv, shi, 1);
            kind = 1;
            if (prof) pb = clock64(); pc = pb;
        }
        if (!(r.x < -tol)) {
            ++ev3;
            // tier 3: fp16 scale (c = nlm sp) and min (c = nlm sp + 1) of a super-block, one line search per candidate:
            // u_a per unit of the fp16 value, delta = -lin / quad rounded to the nearest fp16
            best = 0.0f; bi = -1;
            for (int c = 0; c < nsp * nlm; ++c) {
                const int sp = F.has_min ? c / 2 : c;
                const bool isd = F.has_min ? (c & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                float plin = 0, pquad = 0;
                if (use_w) {
                    const float * w = isd ? wd : wm;
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        const int la = sp * QK + a;
                        const float u = isd ? (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -(float) lm[la >> sbs];
                        plin += u * g[la];
                        pquad += u * w[la];
                    }
                } else {
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        const int la = sp * QK + a;
                        s_del[a] = isd ? (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -(float) lm[la >> sbs];
                    }
                    __syncthreads();
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        // G is symmetric: thread a reads column a, so a warp reads consecutive floats of one row
                        const float * B = Gb + (size_t) sp * QK * QK + a;
                        float acc = 0;
                        for (int b2 = 0; b2 < QK; ++b2) acc += B[(size_t) b2 * QK] * s_del[b2];
                        plin += s_del[a] * g[sp * QK + a];
                        pquad += s_del[a] * acc;
                    }
                }
                const float lin = sum_block<NT>(plin, shv);
                const float quad = sum_block<NT>(pquad, shv);
                if (!(quad > 0)) continue;
                const float hv = __half2float(h);
                float nv = hv - lin / quad;
                if (F.has_min && F.qk == 256) nv = max(nv, 0.0f);        // the affine K types have non-negative scale and min; Q3_K and Q6_K scales carry a sign (the legacy ones keep their sign)
                const __half nh = __float2half_rn(nv);
                const float delta = __half2float(nh) - hv;
                if (delta == 0.0f || !isfinite(delta)) continue;
                const float df = 2.0f * delta * lin + delta * delta * quad;
                if (df < best) { best = df; bi = c; bnh = __half_as_ushort(nh); }
            }
            r = make_float2(best, __int_as_float(bi));
            kind = 2;
            if (prof) pc = clock64();
        }
        const int code = __float_as_int(r.y);
        if (!(r.x < -tol) || code < 0) break;
        mv2 += kind == 1; mv3 += kind == 2;
        if (threadIdx.x == 0) {
            if (kind == 0) {
                const int l = code / 2, dq = (code & 1) ? 1 : -1;
                s_l0 = l; s_cnt = 1;
                s_del[0] = __half2float(dh[l / QK]) * (float) ((int) ls[l >> sbs] - F.offs) * dq;
                s_du = (float) ((int) ls[l >> sbs] - F.offs) * dq; s_sp = l / QK; s_ll = l % QK;
                q[l] = (uint8_t) (q[l] + dq);
            } else if (kind == 1) {
                const int c = code / 1024, s = code % 1024 - 512, j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                s_l0 = j * SB; s_cnt = SB;
                s_sp = sp; s_i0 = (j * SB) % QK; s_ismin = isls ? 0 : 1;
                for (int a = 0; a < SB; ++a) {
                    s_del[a] = s * (isls ? db * (float) ((int) q[j * SB + a] - F.offq) : -dmb);
                    s_u[a] = isls ? (float) s * (float) ((int) q[j * SB + a] - F.offq) : -(float) s;
                }
                if (isls) ls[j] = (uint8_t) (ls[j] + s); else lm[j] = (uint8_t) (lm[j] + s);
            } else {
                const int sp = F.has_min ? code / 2 : code;
                const bool isd = F.has_min ? (code & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                const __half nh = __ushort_as_half(bnh);
                const float delta = __half2float(nh) - __half2float(h);
                s_l0 = sp * QK; s_cnt = QK;
                for (int a = 0; a < QK; ++a) {
                    const int la = sp * QK + a;
                    s_del[a] = isd ? delta * (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -delta * (float) lm[la >> sbs];
                }
                if (isd) dh[sp] = nh; else dmh[sp] = nh;
            }
        }
        __syncthreads();
        const int l0 = s_l0, cnt = s_cnt;
        for (int l = threadIdx.x; l < n; l += NT) {
            float acc = 0;
            for (int k = 0; k < cnt; ++k) acc += s_del[k] * G[(size_t) (l0 + k) * n + l];
            g[l] += acc;
        }
        if (use_w && kind == 0) {                       // a code moved: u_d changes at one weight
            const float * Bl = Gb + (size_t) s_sp * QK * QK + (size_t) s_ll * QK;
            for (int a = threadIdx.x; a < QK; a += NT) wd[s_sp * QK + a] += Bl[a] * s_du;
        } else if (use_w && kind == 1) {                // a multiplier moved: u_d (ls) or u_m (lm) changes on the sub-block
            float * w = s_ismin ? wm : wd;
            for (int a = threadIdx.x; a < QK; a += NT) {
                float acc = 0;
                for (int i = 0; i < SB; ++i) acc += Gb[(size_t) s_sp * QK * QK + (size_t) (s_i0 + i) * QK + a] * s_u[i];
                w[s_sp * QK + a] += acc;
            }
        }
        for (int k = threadIdx.x; k < cnt; k += NT) e[l0 + k] += s_del[k];
        ++accepted;
        if (prof) { pd = clock64(); c_t1 += pa - p0; c_t2 += pb - pa; c_t3 += pc - pb; c_ap += pd - pc; }
    }
    __syncthreads();
    for (int l = threadIdx.x; l < n; l += NT) E[(size_t) row * n + l] = e[l];
    if (threadIdx.x == 0 && stats) {
        atomicAdd(&stats[0], (unsigned long long) accepted); atomicMax(&stats[1], (unsigned long long) accepted);
        atomicAdd(&stats[2], (unsigned long long) ev2); atomicAdd(&stats[3], (unsigned long long) ev3);
        atomicAdd(&stats[4], (unsigned long long) mv2); atomicAdd(&stats[5], (unsigned long long) mv3);
        if (prof) {
            atomicAdd(&prof[0], (unsigned long long) c_t1); atomicAdd(&prof[1], (unsigned long long) c_t2);
            atomicAdd(&prof[2], (unsigned long long) c_t3); atomicAdd(&prof[3], (unsigned long long) c_ap);
            atomicAdd(&prof[4], (unsigned long long) (clock64() - k_start)); atomicAdd(&prof[5], 1ull);
        }
    }
}


// The same descent as k_k2_descent with the state of a row in registers. NT * EPT = n exactly (no guards): thread t owns
// the groups of four consecutive weights 4 (t + k4 NT) + c, k4 < EPT / 4, so the rows of G, Gs, Gb come in as float4 and the
// addresses of the unrolled loops are tid * 16 plus constants. In registers per weight: g, deff and w_q (= Gs_j (q - offq) of
// the sub-block); the four codes of a group are one 32-bit register; G_ll and the block sums of Gs_j are in shared memory. All
// indices are 32 bit (a row has at most 4096 weights, G at most 4096^2 entries). Tier 2 candidates come from sums over the
// sub-block (lin and quad of a multiplier line need only u g, u w_q, and for the min g and the sum of the block), tier 3 from
// the maintained w_d, w_m. The decisions are those of k_k2_descent
template <int NT, int EPT, int MINB, bool ZV>
__global__ void __launch_bounds__(NT, MINB) k_k2_reg(const float * __restrict__ X, int n, oq_fmt F, const float * __restrict__ G,
                         const float * __restrict__ Gs, const float * __restrict__ Gb, const float * __restrict__ G0,
                         const float * __restrict__ Zd, const float * __restrict__ Zm, const float * __restrict__ V, const int * __restrict__ rows, stp S, int max_moves,
                         unsigned long long * stats, unsigned long long * prof) {
    const int QK = F.qk;
    static_assert(EPT % 4 == 0, "groups of four");
    constexpr int NG = EPT / 4;
    extern __shared__ float4 smem4[];
    float * smem = (float *) smem4;
    // ZV (rows of up to 1024 weights): z_d[sp] = G[:, block sp] u_d and z_m[sp] = G[:, block sp] u_m for every super-block, n
    // values each, kept up to date by the moves: a code move adds du G[l0][.] to z_d (the row it adds to g anyway), a tier 3
    // move changes g by delta z[sp] and costs one row instead of 256 rows of G; w_d is z_d on the block itself.
    // Otherwise w_d, w_m = the 256 values of the block only
    const int nsp0 = n / QK;
    float * g = smem;                 // [n] g, for tier 3 (written by every move)
    float * wd = g + n;               // ZV: z_d [nsp][n]; else w_d [n]
    float * wm = wd + (ZV ? nsp0 * n : n);      // ZV: z_m [nsp][n]; else w_m [n] (affine types)
    float * sGl = F.has_min ? wm + (ZV ? nsp0 * n : n) : wm;      // [n] G_ll
    float * Sj = sGl + n;             // [n / SB] sum of the entries of Gs_j
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_del[QKMAX];
    __shared__ int s_l0, s_cnt, s_sp, s_ll, s_i0, s_ismin, s_dq;
    __shared__ float s_du, s_u[32], s_delta;
    __shared__ int s_isd;
    // code moves wait in a queue (the weight, its super-block, its place in it, the step, du): w_d and w_q are needed only by
    // tiers 2 and 3, which come once every ~20 moves; applied in a batch there their loads are independent of each other
    constexpr int PQ = 64;
    __shared__ int p_l[PQ], p_dq[PQ], p_n;
    __shared__ float p_du[PQ];
    const int SB = F.SB, sbs = F.sbs, SB2 = SB * SB;
    const int tid = threadIdx.x;
    const int row = rows[blockIdx.x];
    const int nsb = n >> sbs, nsp = n / QK;
    const int nlm = F.has_min ? 2 : 1;
    uint8_t * q = S.q + row * n;
    uint8_t * ls = S.ls + row * nsb;
    uint8_t * lm = S.lm + row * nsb;
    __half * dh = S.d + row * nsp;
    __half * dmh = S.dm + row * nsp;
    const float * x = X + row * n;
    const int base = 4 * tid;                          // first weight of the first group; group k4 starts at base + 4 NT k4
    const int j0t = base >> sbs;                       // sub-block of the first group (SB >= 16 > 4: a group is in one sub-block)
    float rg[EPT], rd[EPT], rw[EPT];
    uint32_t rq4[NG];
    float scale = 0, ref = 0;
    #pragma unroll
    for (int k4 = 0; k4 < NG; ++k4) {
        rq4[k4] = 0;
        const int l4 = base + 4 * NT * k4;
        const int j = j0t + ((4 * NT * k4) >> sbs);
        const float dl = __half2float(dh[l4 / QK]);
        const float dml = __half2float(dmh[l4 / QK]);
        const int lsj = (int) ls[j] - F.offs;
        const float4 g4 = *(const float4 *) (G0 + row * n + l4);
        *(float4 *) (g + l4) = g4;
        float v4[4] = { 0.f, 0.f, 0.f, 0.f };
        if (V) { const float4 vv = *(const float4 *) (V + row * n + l4); v4[0] = vv.x; v4[1] = vv.y; v4[2] = vv.z; v4[3] = vv.w; }
        const float gg[4] = { g4.x, g4.y, g4.z, g4.w };
        float rs4 = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l = l4 + c;
            const int qc = q[l];
            rq4[k4] |= (uint32_t) qc << (8 * c);
            rg[4 * k4 + c] = gg[c];
            rd[4 * k4 + c] = dl * (float) lsj;
            const float * Br = Gs + j * SB2 + (l & (SB - 1)) * SB;
            float w = 0, rs = 0;
            for (int b = 0; b < SB; b += 4) {
                const float4 gb = *(const float4 *) (Br + b);
                const uchar4 qb = *(const uchar4 *) (q + (j << sbs) + b);
                rs += (gb.x + gb.y) + (gb.z + gb.w);
                w += gb.x * (float) ((int) qb.x - F.offq) + gb.y * (float) ((int) qb.y - F.offq)
                   + gb.z * (float) ((int) qb.z - F.offq) + gb.w * (float) ((int) qb.w - F.offq);
            }
            rw[4 * k4 + c] = w;
            rs4 += rs;
            const float gl = Br[l & (SB - 1)];
            sGl[l] = gl;
            const float el = dl * (float) lsj * (float) (qc - F.offq) - dml * (float) lm[j] - x[l];
            scale += fabsf(el * (gg[c] - v4[c])) + 2.0f * fabsf(v4[c] * el);
            ref += gl * x[l] * x[l];
        }
        // the sum over the sub-block: the groups of it are on SB / 4 consecutive lanes
        for (int o = (SB >> 2) >> 1; o > 0; o >>= 1) rs4 += __shfl_xor_sync(0xffffffff, rs4, o);
        if (((base >> 2) & ((SB >> 2) - 1)) == 0) Sj[j] = rs4;
    }
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    max_moves = min(max_moves, 64 * n);
    if (ZV) {                                              // z_d, z_m of the row (computed by the GEMMs of the pass)
        for (int i = tid; i < nsp * n; i += NT) {
            wd[i] = Zd[row * nsp * n + i];
            if (F.has_min) wm[i] = Zm[row * nsp * n + i];
        }
        __syncthreads();
    }
    for (int sp = 0; !ZV && sp < nsp; ++sp) {              // w_d, w_m of every super-block, exact
        for (int pass = 0; pass < (F.has_min ? 2 : 1); ++pass) {
            for (int a = tid; a < QK; a += NT) {
                const int la = sp * QK + a;
                s_del[a] = pass == 0 ? (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -(float) lm[la >> sbs];
            }
            __syncthreads();
            float * w = pass == 0 ? wd : wm;
            for (int a = tid; a < QK; a += NT) {
                const float * B = Gb + sp * QK * QK + a;
                float acc = 0;
                for (int b2 = 0; b2 < QK; ++b2) acc += B[b2 * QK] * s_del[b2];
                w[sp * QK + a] = acc;
            }
            __syncthreads();
        }
    }
    if (tid == 0) p_n = 0;
    __syncthreads();
    // the queued code moves into w_d (Gb rows) and w_q (Gs rows); every thread ends at the barrier, thread 0 empties the queue
    auto flush = [&]() {
        const int np = p_n;
        if (np > 0) {
            for (int a = tid; !ZV && a < QK; a += NT) {
                float acc[8];                                  // a super-block of the queue entries at a time, independent loads
                for (int i0 = 0; i0 < np; i0 += 8) {
                    const int cn = min(8, np - i0);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        acc[u] = 0.0f;
                        if (u < cn) { const int l = p_l[i0 + u]; acc[u] = Gb[(l / QK) * QK * QK + (l % QK) * QK + a] * p_du[i0 + u]; }
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) if (u < cn) wd[(p_l[i0 + u] / QK) * QK + a] += acc[u];
                }
            }
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                const int jk = j0t + ((4 * NT * k4) >> sbs);
                for (int i = 0; i < np; ++i) {
                    const int l0 = p_l[i];
                    if ((l0 >> sbs) == jk) {
                        const float4 gv = *(const float4 *) (Gs + jk * SB2 + (l0 & (SB - 1)) * SB + (l4 & (SB - 1)));
                        const float dqf = (float) p_dq[i];
                        rw[4 * k4 + 0] += gv.x * dqf; rw[4 * k4 + 1] += gv.y * dqf; rw[4 * k4 + 2] += gv.z * dqf; rw[4 * k4 + 3] += gv.w * dqf;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) p_n = 0;
        __syncthreads();
    };
    int accepted = 0, ev2 = 0, ev3 = 0, mv2 = 0, mv3 = 0;
    long long c_t1 = 0, c_t2 = 0, c_t3 = 0, c_ap = 0, c_ap1 = 0, c_ap2 = 0;
    const long long k_start = prof ? clock64() : 0;
    for (int mv = 0; mv < max_moves; ++mv) {
        const long long p0 = prof ? clock64() : 0;
        // tier 1: code moves, all from registers
        float best = 0.0f;
        int bi = -1;
        #pragma unroll
        for (int k4 = 0; k4 < NG; ++k4) {
            const float4 gl4 = *(const float4 *) (sGl + base + 4 * NT * k4);
            const float glv[4] = { gl4.x, gl4.y, gl4.z, gl4.w };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k = 4 * k4 + c;
                const int qc = (int) ((rq4[k4] >> (8 * c)) & 255u);
                const float d0 = rd[k];
                const int l = base + 4 * NT * k4 + c;
                if (qc > 0) {
                    const float df = -2.0f * d0 * rg[k] + d0 * d0 * glv[c];
                    if (df < best) { best = df; bi = l * 2; }
                }
                if (qc < F.nmax) {
                    const float df = 2.0f * d0 * rg[k] + d0 * d0 * glv[c];
                    if (df < best) { best = df; bi = l * 2 + 1; }
                }
            }
        }
        float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
        int kind = 0;
        unsigned short bnh = 0;
        const long long pa = prof ? clock64() : 0;
        long long pb = pa, pc = pa;
        if (!(r.x < -tol) && !F.nols) {          // (the legacy types have no multiplier to move)
            ++ev2;
            flush();
            // tier 2: the multiplier of a sub-block (and its min) as a line along u
            best = 0.0f; bi = -1;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                float s_g = 0, s_ug = 0, s_uw = 0;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int k = 4 * k4 + c;
                    const float uq = (float) ((int) ((rq4[k4] >> (8 * c)) & 255u) - F.offq);
                    s_g += rg[k]; s_ug += uq * rg[k]; s_uw += uq * rw[k];
                }
                for (int o = (SB >> 2) >> 1; o > 0; o >>= 1) {
                    s_g  += __shfl_xor_sync(0xffffffff, s_g,  o);
                    s_ug += __shfl_xor_sync(0xffffffff, s_ug, o);
                    s_uw += __shfl_xor_sync(0xffffffff, s_uw, o);
                }
                if (((base >> 2) & ((SB >> 2) - 1)) == 0) {
                    const int j = j0t + ((4 * NT * k4) >> sbs), sp = (j * SB) / QK;
                    const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                    for (int ci = 0; ci < nlm; ++ci) {
                        const bool isls = ci == 0;
                        const int cc = F.has_min ? 2 * j + ci : j;
                        const float lin = isls ? db * s_ug : -dmb * s_g;
                        const float quad = isls ? db * db * s_uw : dmb * dmb * Sj[j];
                        if (!(quad > 0)) continue;
                        const int cur = isls ? ls[j] : lm[j];
                        const int hi = isls ? F.lsmax : F.lmmax;
                        int st = (int) lrintf(__fdividef(-lin, quad));
                        st = max(-cur, min(hi - cur, st));
                        if (st == 0) continue;
                        const float df = 2.0f * st * lin + (float) st * st * quad;
                        if (df < best) { best = df; bi = cc * 1024 + st + 512; }
                    }
                }
            }
            r = argmin_block<NT>(best, bi, shv, shi, 1);
            kind = 1;
            if (prof) pb = clock64();
            pc = pb;
        }
        if (!(r.x < -tol)) {
            ++ev3;
            flush();                           // (tier 2 may have been skipped)
            // tier 3: fp16 scale and min of a super-block, from the maintained w_d, w_m
            best = 0.0f; bi = -1;
            for (int c = 0; c < nsp * nlm; ++c) {
                const int sp = F.has_min ? c / 2 : c;
                const bool isd = F.has_min ? (c & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                float plin = 0, pquad = 0;
                const float * w = isd ? wd : wm;
                for (int a = tid; a < QK; a += NT) {
                    const int la = sp * QK + a;
                    const float u = isd ? (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -(float) lm[la >> sbs];
                    plin += u * g[la];
                    pquad += u * w[ZV ? sp * n + la : la];
                }
                const float lin = sum_block<NT>(plin, shv);
                const float quad = sum_block<NT>(pquad, shv);
                if (!(quad > 0)) continue;
                const float hv = __half2float(h);
                float nv = hv - __fdividef(lin, quad);
                if (F.has_min && F.qk == 256) nv = max(nv, 0.0f);
                const __half nh = __float2half_rn(nv);
                const float delta = __half2float(nh) - hv;
                if (delta == 0.0f || !isfinite(delta)) continue;
                const float df = 2.0f * delta * lin + delta * delta * quad;
                if (df < best) { best = df; bi = c; bnh = __half_as_ushort(nh); }
            }
            r = make_float2(best, __int_as_float(bi));
            kind = 2;
            if (prof) pc = clock64();
        }
        const int code = __float_as_int(r.y);
        if (!(r.x < -tol) || code < 0) break;
        mv2 += kind == 1; mv3 += kind == 2;
        const long long q0 = prof ? clock64() : 0;
        if (tid == 0) {
            if (kind == 0) {
                const int l = code / 2, dq = (code & 1) ? 1 : -1;
                s_l0 = l; s_cnt = 1; s_dq = dq;
                s_del[0] = __half2float(dh[l / QK]) * (float) ((int) ls[l >> sbs] - F.offs) * dq;
                s_du = (float) ((int) ls[l >> sbs] - F.offs) * dq; s_sp = l / QK; s_ll = l % QK;
                p_l[p_n] = l; p_dq[p_n] = dq; p_du[p_n] = s_du; p_n = p_n + 1;
                q[l] = (uint8_t) (q[l] + dq);
            } else if (kind == 1) {
                const int c = code / 1024, st = code % 1024 - 512, j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                s_l0 = j * SB; s_cnt = SB;
                s_sp = sp; s_i0 = (j * SB) % QK; s_ismin = isls ? 0 : 1;
                for (int a = 0; a < SB; ++a) {
                    s_del[a] = st * (isls ? db * (float) ((int) q[j * SB + a] - F.offq) : -dmb);
                    s_u[a] = isls ? (float) st * (float) ((int) q[j * SB + a] - F.offq) : -(float) st;
                }
                if (isls) ls[j] = (uint8_t) (ls[j] + st); else lm[j] = (uint8_t) (lm[j] + st);
            } else {
                const int sp = F.has_min ? code / 2 : code;
                const bool isd = F.has_min ? (code & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                const __half nh = __ushort_as_half(bnh);
                const float delta = __half2float(nh) - __half2float(h);
                if (ZV) {
                    s_l0 = 0; s_cnt = 0; s_delta = delta; s_isd = isd ? 1 : 0; s_sp = sp;
                } else {
                    s_l0 = sp * QK; s_cnt = QK;
                    for (int a = 0; a < QK; ++a) {
                        const int la = sp * QK + a;
                        s_del[a] = isd ? delta * (float) ((int) ls[la >> sbs] - F.offs) * (float) ((int) q[la] - F.offq) : -delta * (float) lm[la >> sbs];
                    }
                }
                if (isd) dh[sp] = nh; else dmh[sp] = nh;
            }
        }
        __syncthreads();
        const long long q1 = prof ? clock64() : 0;
        const int l0 = s_l0, cnt = s_cnt;
        // g += sum_k s_del[k] G[l0 + k][.]: float4 rows, the thread adds to its own groups
        if (ZV && kind == 2) {
            // a fp16 scale or min moved: g changes by delta z[sp] (z does not change: u is the same)
            const float * zs = (s_isd ? wd : wm) + s_sp * n + base;
            const float dl2 = s_delta;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const float4 zv = *(const float4 *) (zs + 4 * NT * k4);
                rg[4 * k4 + 0] += dl2 * zv.x; rg[4 * k4 + 1] += dl2 * zv.y; rg[4 * k4 + 2] += dl2 * zv.z; rg[4 * k4 + 3] += dl2 * zv.w;
            }
        } else if (ZV) {
            // a code (one row) or a multiplier (SB rows): g += s_del G rows, and z of the block += du G rows with the same rows
            float * zt = ((kind == 1 && s_ismin) ? wm : wd) + s_sp * n + base;
            for (int kk2 = 0; kk2 < cnt; ++kk2) {
                const float sd = s_del[kk2], su = kind == 0 ? s_du : s_u[kk2];
                const float * Gr = G + (l0 + kk2) * n + base;
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) {
                    const float4 gv = __ldg((const float4 *) (Gr + 4 * NT * k4));
                    rg[4 * k4 + 0] += sd * gv.x; rg[4 * k4 + 1] += sd * gv.y; rg[4 * k4 + 2] += sd * gv.z; rg[4 * k4 + 3] += sd * gv.w;
                    float4 * zp = (float4 *) (zt + 4 * NT * k4);
                    float4 zv = *zp;
                    zv.x += su * gv.x; zv.y += su * gv.y; zv.z += su * gv.z; zv.w += su * gv.w;
                    *zp = zv;
                }
            }
        } else {
        // U rows of G per step with all their loads issued first (a tier 3 move has 256 rows: the loads were one row deep)
        constexpr int U = NG <= 4 ? 4 : (NG <= 8 ? 2 : 1);
        int kk = 0;
        for (; kk + U <= cnt; kk += U) {
            float4 gv[U][NG];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float * Gr = G + (l0 + kk + u) * n + base;
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) gv[u][k4] = __ldg((const float4 *) (Gr + 4 * NT * k4));
            }
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float sd = s_del[kk + u];
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) {
                    rg[4 * k4 + 0] += sd * gv[u][k4].x; rg[4 * k4 + 1] += sd * gv[u][k4].y;
                    rg[4 * k4 + 2] += sd * gv[u][k4].z; rg[4 * k4 + 3] += sd * gv[u][k4].w;
                }
            }
        }
        for (; kk < cnt; ++kk) {
            const float sd = s_del[kk];
            const float * Gr = G + (l0 + kk) * n + base;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const float4 gv = __ldg((const float4 *) (Gr + 4 * NT * k4));
                rg[4 * k4 + 0] += sd * gv.x; rg[4 * k4 + 1] += sd * gv.y; rg[4 * k4 + 2] += sd * gv.z; rg[4 * k4 + 3] += sd * gv.w;
            }
        }
        }
        #pragma unroll
        for (int k4 = 0; k4 < NG; ++k4)
            *(float4 *) (g + base + 4 * NT * k4) = make_float4(rg[4 * k4], rg[4 * k4 + 1], rg[4 * k4 + 2], rg[4 * k4 + 3]);
        const long long q2 = prof ? clock64() : 0;
        if (kind == 0) {
            const int dq = s_dq;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                if (l0 >= l4 && l0 < l4 + 4) rq4[k4] += (uint32_t) (dq << (8 * (l0 - l4)));
            }
            if (p_n >= PQ) flush();                                  // (the queue is full: all threads see the same count)
        } else {
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                const float dl = __half2float(dh[l4 / QK]) * (float) ((int) ls[(l4 >> sbs)] - F.offs);
                rd[4 * k4] = rd[4 * k4 + 1] = rd[4 * k4 + 2] = rd[4 * k4 + 3] = dl;
            }
            if (kind == 1 && !ZV) {
                float * w = s_ismin ? wm : wd;
                for (int a = tid; a < QK; a += NT) {
                    float acc = 0;
                    for (int i = 0; i < SB; ++i) acc += Gb[s_sp * QK * QK + (s_i0 + i) * QK + a] * s_u[i];
                    w[s_sp * QK + a] += acc;
                }
            }
        }
        ++accepted;
        if (prof) { const long long pd = clock64(); c_t1 += pa - p0; c_t2 += pb - pa; c_t3 += pc - pb; c_ap += pd - pc; c_ap1 += q1 - q0; c_ap2 += q2 - q1; }
    }
    if (tid == 0 && stats) {
        atomicAdd(&stats[0], (unsigned long long) accepted); atomicMax(&stats[1], (unsigned long long) accepted);
        atomicAdd(&stats[2], (unsigned long long) ev2); atomicAdd(&stats[3], (unsigned long long) ev3);
        atomicAdd(&stats[4], (unsigned long long) mv2); atomicAdd(&stats[5], (unsigned long long) mv3);
        if (prof) {
            atomicAdd(&prof[0], (unsigned long long) c_t1); atomicAdd(&prof[1], (unsigned long long) c_t2);
            atomicAdd(&prof[2], (unsigned long long) c_t3); atomicAdd(&prof[3], (unsigned long long) c_ap);
            atomicAdd(&prof[4], (unsigned long long) (clock64() - k_start)); atomicAdd(&prof[5], 1ull);
            atomicAdd(&prof[6], (unsigned long long) c_ap1); atomicAdd(&prof[7], (unsigned long long) c_ap2);
        }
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
    Ud[i] = (float) ((int) s.ls[row * nsb + j] - F.offs) * (float) ((int) s.q[i] - F.offq);
    if (Um) Um[i] = -(float) s.lm[row * nsb + j];
}

// ---------------------------------------------------------------- J descent for rows with broken tokens
//
// at the current point the linearised change of J (sides weighted by pi) along a change dD_t = c_t A_t . de is
// sum_t w1_t dD_t + 1/2 sum_t w2_t dD_t^2 with the tilted weights; with gJ = A' (c w1) and hJ = diag(A' (c^2 w2) A)
// a code move of element l by delta has the second order change delta gJ_l + 1/2 delta^2 hJ_l. Every element takes
// its best move; the whole batch is verified on the exact J by the host and halved when it does not improve.

__device__ __forceinline__ float j_gain(float deff, float gj, float hj, int q, int nmax, int & bdq) {
    float best = 0;
    bdq = 0;
    for (int dq = -1; dq <= 1; dq += 2) {
        const int nq = q + dq;
        if (nq < 0 || nq > nmax) continue;
        const float del = deff * dq;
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
    const float g = j_gain(deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], Q[(size_t) row * n + l], F.nmax, bdq);
    if (g > 0) atomicMax(&maxgain[ri], __float_as_uint(g));
}

// every element of a row takes its best move when its predicted gain is at least thr times the largest of the row
__global__ void k_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const float * thr,
                          const unsigned * maxgain, uint8_t * Q, const uint8_t * LS, const __half * Dh) {
    const int QK = F.qk;
    const int ri = blockIdx.y;
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nr || l >= n) return;
    const int row = rows[ri];
    const float deff = __half2float(Dh[(size_t) row * (n / QK) + l / QK]) * (float) ((int) LS[(size_t) row * (n >> F.sbs) + (l >> F.sbs)] - F.offs);
    uint8_t & q = Q[(size_t) row * n + l];
    int bdq;
    const float g = j_gain(deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], q, F.nmax, bdq);
    if (bdq != 0 && g > 0 && g >= thr[ri] * __uint_as_float(maxgain[ri])) q = (uint8_t) (q + bdq);
}

// ---------------------------------------------------------------- small kernels

// D (rc x T, rows of one launch) <- c_t D + group[row][tok_t]; row r of the launch is group row rowmap[r] or row0 + r
__global__ void k_finish(float * D, int64_t T, int64_t rc, const float * c, const float * G, const int32_t * tok, int64_t TA,
                         const int * rowmap, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = D[i];
    if (c) v *= c[t];
    if (G) {
        const int64_t grow = rowmap ? rowmap[r] : row0 + r;
        v += G[grow * TA + tok[t]];
    }
    D[i] = v;
}

// G[row0 + r][tok_t] += alpha c_t B[r][t]
__global__ void k_scatter_add(float * G, int64_t TA, const int32_t * tok, const float * B, int64_t T, int64_t rc, int64_t row0,
                              const float * c, float alpha) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = B[i] * alpha;
    if (c) v *= c[t];
    G[(row0 + r) * TA + (tok ? tok[t] : t)] += v;
}

// dst[r][t] = G[row0 + r][tok_t]
__global__ void k_gather_grp(float * dst, const float * G, int64_t TA, const int32_t * tok, int64_t T, int64_t rc, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    dst[i] = G[(row0 + r) * TA + tok[t]];
}

__global__ void k_mark(uint8_t * mask, const int32_t * tok, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) mask[tok[i]] = 1;
}

__global__ void k_gather_rows(float * dst, const float * src, const int * rows, int64_t rc, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rc * n) dst[i] = src[(int64_t) rows[i / n] * n + i % n];
}

__global__ void k_scale_rows_by(float * W, int64_t T, int64_t R, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * R) return;
    W[i] *= c[i % T];
}

__global__ void k_square(const float * a, float * b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * a[i];
}

__global__ void k_scale_copy(float * dst, const float * src, int64_t T, int n, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * n) dst[i] = src[i] * c[i / n];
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

// ---------------------------------------------------------------- shrinkage of the Gram matrix
//
// The T slice tokens give a Gram matrix of rank at most T, below the width n for the experts that few tokens reach: the
// objective is blind to the directions outside the span of the tokens and a move along them costs nothing. G is shrunk to
// its diagonal, G_eff = (1 - rho) G + rho diag(G), with the Ledoit-Wolf intensity of the estimator of S = (c o A)'(c o A) / T
// (rho = sum of the sampling variances of the off-diagonal entries over their squared size, no tuned constant): rho -> 0
// with many tokens, G_eff = diag(G) (what the imatrix assumes) when the tokens say nothing about the correlations

__global__ void k_lw_gram(const float * G, int n, double * acc) {
    double f = 0, d = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) n * n; i += (int64_t) gridDim.x * blockDim.x) {
        const double v = G[i];
        f += v * v;
        if (i / n == i % n) d += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) { f += __shfl_xor_sync(0xffffffff, f, o); d += __shfl_xor_sync(0xffffffff, d, o); }
    if ((threadIdx.x & 31) == 0) { atomicAdd(acc + 0, f); atomicAdd(acc + 1, d); }
}

// one block per token: b = column t of B (n floats), y = G b; acc: sum |b|^4, sum b'Gb, sum_i (b_i^2 - S_ii)^2
__global__ void k_lw_tok(const float * B, const float * Y, const float * G, int n, double kscale, double * acc) {
    const float * b = B + (size_t) blockIdx.x * n;
    const float * y = Y + (size_t) blockIdx.x * n;
    double bb = 0, q = 0, p = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = b[i];
        const double sii = kscale * G[(size_t) i * n + i];
        bb += v * v; q += v * y[i]; p += (v * v - sii) * (v * v - sii);
    }
    for (int o = 16; o > 0; o >>= 1) { bb += __shfl_xor_sync(0xffffffff, bb, o); q += __shfl_xor_sync(0xffffffff, q, o); p += __shfl_xor_sync(0xffffffff, p, o); }
    __shared__ double sh[3][32];
    if ((threadIdx.x & 31) == 0) { sh[0][threadIdx.x >> 5] = bb; sh[1][threadIdx.x >> 5] = q; sh[2][threadIdx.x >> 5] = p; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double x = 0, z = 0, w = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) { x += sh[0][i]; z += sh[1][i]; w += sh[2][i]; }
        atomicAdd(acc + 0, x * x); atomicAdd(acc + 1, z); atomicAdd(acc + 2, w);
    }
}

__global__ void k_shrink_offdiag(float * G, int n, float keep) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) n * n; i += (int64_t) gridDim.x * blockDim.x)
        if (i / n != i % n) G[i] *= keep;
}

// ---------------------------------------------------------------- host

// D (R x T, row major, rows contiguous over tokens) = E A' with E R x n and A T x n (both row major)
static int gemm_D(const float * dA, int64_t T, int n, const float * dE, int64_t R, float * dD, int64_t ldd) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, (int) T, (int) R, n, &one, dA, n, dE, n, &zero, dD, (int) ldd));
    return 0;
}

static inline unsigned nblk(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// G (n x n, normalised by TO) of the T columns of B (n x T, column major: row-major T x n) shrunk to its diagonal
static int shrink_gram(const float * dB, float * dG, int64_t T, int n, int64_t TO, bool verbose) {
    double rho = 1.0;
    if (T >= 2) {
        const double kscale = (double) TO / (double) T;
        double * dacc;
        DA(dacc, 5 * sizeof(double));
        CK(cudaMemset(dacc, 0, 5 * sizeof(double)));
        k_lw_gram<<<nblk((int64_t) n * n), 256>>>(dG, n, dacc);
        const int64_t tc = std::min<int64_t>(T, 8192);
        float * dY;
        DA(dY, (size_t) tc * n * 4);
        const float one = 1.0f, zero = 0.0f;
        for (int64_t t0 = 0; t0 < T; t0 += tc) {
            const int64_t c = std::min(tc, T - t0);
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) c, n, &one, dG, n, dB + (size_t) t0 * n, n, &zero, dY, n));
            k_lw_tok<<<(unsigned) c, 128>>>(dB + (size_t) t0 * n, dY, dG, n, kscale, dacc + 2);
        }
        double h[5];
        CK(cudaMemcpy(h, dacc, sizeof(h), cudaMemcpyDeviceToHost));
        dfree(dY); dfree(dacc);
        const double k2 = kscale * kscale, Td = (double) T;
        const double sumF = k2 * h[0], sumD = k2 * h[1];
        const double var_all = (h[2] - 2.0 * kscale * h[3] + Td * sumF) / (Td * (Td - 1.0));
        const double var_diag = h[4] / (Td * (Td - 1.0));
        const double gamma = sumF - sumD;
        if (gamma > 0) rho = std::min(1.0, std::max(0.0, (var_all - var_diag) / gamma));
    }
    if (verbose) fprintf(stderr, "optiq-engine: Gram matrix %d x %d from %lld tokens, shrinkage to the diagonal %.4f\n", n, n, (long long) T, rho);
    if (rho > 0) k_shrink_offdiag<<<nblk((int64_t) n * n), 256>>>(dG, n, (float) (1.0 - rho));
    return 0;
}

extern "C" int optiq_gemm_D(const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, float * D, int device) {
    CK(cudaSetDevice(device));
    pool_setup(device);
    float *dA, *dE, *dD, *dc = nullptr;
    DA(dA, (size_t) T * n * 4); DA(dE, (size_t) R * n * 4); DA(dD, (size_t) R * T * 4);
    CK(cudaMemcpy(dA, A, (size_t) T * n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dE, E, (size_t) R * n * 4, cudaMemcpyHostToDevice));
    if (gemm_D(dA, T, n, dE, R, dD, T)) return -1;
    if (c) {
        DA(dc, T * 4);
        CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice));
        k_finish<<<nblk(R * T), 256>>>(dD, T, R, dc, nullptr, nullptr, 0, nullptr, 0);
    }
    CK(cudaMemcpy(D, dD, (size_t) R * T * 4, cudaMemcpyDeviceToHost));
    dfree(dA); dfree(dE); dfree(dD); dfree(dc);
    return 0;
}

// ---------------------------------------------------------------- output group

extern "C" optiq_group * optiq_group_create(int device, int64_t R, int64_t TA) {
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    pool_setup(device);
    optiq_group * g = new optiq_group{ device, R, TA, nullptr };
    if (cudaMalloc((void **) &g->D, (size_t) R * TA * 4) != cudaSuccess) { delete g; return nullptr; }
    cudaMemset(g->D, 0, (size_t) R * TA * 4);
    return g;
}

extern "C" void optiq_group_free(optiq_group * g) {
    if (!g) return;
    cudaSetDevice(g->device);
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaFree(g->D);
    delete g;
}

extern "C" int optiq_group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                               const int32_t * tok, float alpha) {
    if (!g || R != g->R) return -2;
    CK(cudaSetDevice(g->device));
    float *dA, *dE, *dD, *dc = nullptr;
    int32_t * dtok = nullptr;
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (int64_t) (((size_t) 1 << 30) / ((size_t) T * 4))));
    DA(dA, (size_t) T * n * 4); DA(dE, (size_t) R * n * 4); DA(dD, (size_t) RC * T * 4);
    CK(cudaMemcpy(dA, A, (size_t) T * n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dE, E, (size_t) R * n * 4, cudaMemcpyHostToDevice));
    if (c) { DA(dc, T * 4); CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice)); }
    if (tok) { DA(dtok, T * 4); CK(cudaMemcpy(dtok, tok, T * 4, cudaMemcpyHostToDevice)); }
    for (int64_t r0 = 0; r0 < R; r0 += RC) {
        const int64_t rc = std::min(RC, R - r0);
        if (gemm_D(dA, T, n, dE + (size_t) r0 * n, rc, dD, T)) return -1;
        k_scatter_add<<<nblk(rc * T), 256>>>(g->D, g->TA, dtok, dD, T, rc, r0, dc, alpha);
    }
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    dfree(dA); dfree(dE); dfree(dD); dfree(dc); dfree(dtok);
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

// ---------------------------------------------------------------- engine

// device copy of A and its Gram matrix kept between two calls of a thread (gate and up of one expert)
struct shared_a {
    uint64_t id = 0;
    int      dev = -1;
    int64_t  T = 0;
    int      n = 0;
    float *  dA = nullptr;
    float *  dG = nullptr;
};
static thread_local shared_a g_sh;

extern "C" void optiq_engine_release(void) {
    if (g_sh.dev >= 0) cudaSetDevice(g_sh.dev);
    dfree(g_sh.dA); dfree(g_sh.dG);
    cudaStreamSynchronize(cudaStreamPerThread);
    g_sh = shared_a();
}

extern "C" int optiq_engine_run(const optiq_slice * sl, void * blocks, optiq_report * rep) {
    optiq_group * grp = sl->group;
    const int64_t R = sl->nrow, T = sl->T;
    const int64_t TO = grp ? grp->TA : T;
    const int n = sl->n;
    const oq_fmt F = oq_fmt_of(sl->type);
    const int QK = F.qk;
    const int nb = n / QK, nsb = n >> F.sbs;
    if (n % QK) return -2;
    if (grp && (!sl->tok || grp->R != R)) return -2;
    CK(cudaSetDevice(sl->device));
    pool_setup(sl->device);
    if (!blas()) return -1;
    const bool verbose = getenv("OPTIQ_VERBOSE") != nullptr;
    auto clk = [] { return std::chrono::steady_clock::now(); };
    auto t_start = clk();
    auto since = [&](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(clk() - a).count(); };
    const size_t nel = (size_t) R * n;
    const float one = 1.0f, zero = 0.0f;

    float *dX, *dE, *dD, *dt, *dc = nullptr, *dV = nullptr, *dA, *dG, *dAc = nullptr, *dAc_own = nullptr, *dA2 = nullptr, *dEg = nullptr;
    DA(dX, nel * 4); DA(dE, nel * 4); DA(dt, R * 4);
    CK(cudaMemcpy(dX, sl->x, nel * 4, cudaMemcpyHostToDevice));
    if (sl->t) CK(cudaMemcpy(dt, sl->t, R * 4, cudaMemcpyHostToDevice));
    else if (grp) return -2;
    if (sl->c) { DA(dc, T * 4); CK(cudaMemcpy(dc, sl->c, T * 4, cudaMemcpyHostToDevice)); }

    // A and the Gram matrix of c o A normalised by the tokens of the whole output: kappa2 = e'Ge + 2v'e + const
    const bool keepA = !grp && sl->share_id != 0;
    const bool reuseA = keepA && g_sh.id == sl->share_id && g_sh.dev == sl->device && g_sh.T == T && g_sh.n == n && g_sh.dA && g_sh.dG;
    if (reuseA) {
        dA = g_sh.dA; dG = g_sh.dG;
    } else {
        if (g_sh.dA || g_sh.dG) optiq_engine_release();
        CK(cudaSetDevice(sl->device));
        DA(dA, (size_t) T * n * 4); DA(dG, (size_t) n * n * 4);
        CK(cudaMemcpy(dA, sl->A, (size_t) T * n * 4, cudaMemcpyHostToDevice));
        dAc = dA;
        if (dc) {
            DA(dAc_own, (size_t) T * n * 4);
            k_scale_copy<<<nblk((int64_t) T * n), 256>>>(dAc_own, dA, T, n, dc);
            dAc = dAc_own;
        }
        const float a = 1.0f / (float) TO;
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, n, (int) T, &a, dAc, n, dAc, n, &zero, dG, n));
        // auto: only when the tokens cannot span the input space (T < n, G is singular); OPTIQ_SHRINK=always|never overrides
        const char * shr = getenv("OPTIQ_SHRINK");
        const bool do_shrink = shr ? !strcmp(shr, "always") : T < n;
        if (do_shrink && shrink_gram(dAc, dG, T, n, TO, verbose)) return -1;
        if (keepA) { g_sh.id = sl->share_id; g_sh.dev = sl->device; g_sh.T = T; g_sh.n = n; g_sh.dA = dA; g_sh.dG = dG; }
    }
    // D buffer: chunks of rows over the slice tokens
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (int64_t) (((size_t) 2 << 30) / ((size_t) T * 4))));
    DA(dD, (size_t) RC * T * 4);
    if (!sl->t) {                         // t_r = sigma over the slice tokens of the bf16 output of the row
        double * dS;
        DA(dS, (size_t) R * 8);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(dA, T, n, dX + (size_t) r0 * n, rc, dD, T)) return -1;
            if (dc) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, nullptr, nullptr, 0, nullptr, 0);
            k_row_sumsq<256><<<(unsigned) rc, 256>>>(dD, T, dS + r0);
        }
        k_sigma<<<nblk(R), 256>>>(dS, dt, R, (double) T);
        // t_r is the size of the bf16 output of the row; a row whose output is below what the format can resolve (its weights are
        // below the smallest step of an fp16 scale, 2^-24) is wrong by its whole output in any representation. The floor is
        // that smallest step applied to every input channel, root mean square over the tokens: no row counts as smaller
        {
            float * dl1;
            DA(dl1, T * 4);
            k_l1<<<nblk(T), 256>>>(dA, T, n, dc, dl1);
            std::vector<float> l1((size_t) T);
            CK(cudaMemcpy(l1.data(), dl1, (size_t) T * 4, cudaMemcpyDeviceToHost));
            dfree(dl1);
            double acc = 0;
            for (float v : l1) acc += (double) v * v;
            const float floor_t = (float) (ldexp(1.0, -24) * sqrt(acc / (double) T));
            k_floor<<<nblk(R), 256>>>(dt, R, floor_t);
        }
        dfree(dS);
    }

    // state: the current one (what the kernels work on) and the best one of every row
    uint8_t *dq, *dls, *dlm, *bq, *bls, *blm;
    __half *dd, *ddm, *bd, *bdm;
    uint8_t * dB;
    robj * dO;
    uint8_t * dmask;
    int * drows;
    unsigned * dmaxg;
    float * dthr;
    DA(dq, nel); DA(dls, (size_t) R * nsb); DA(dlm, (size_t) R * nsb); DA(dd, (size_t) R * nb * 2); DA(ddm, (size_t) R * nb * 2);
    DA(bq, nel); DA(bls, (size_t) R * nsb); DA(blm, (size_t) R * nsb); DA(bd, (size_t) R * nb * 2); DA(bdm, (size_t) R * nb * 2);
    DA(dB, (size_t) R * nb * F.blk_bytes); DA(dO, R * sizeof(robj));
    DA(dmask, R); DA(drows, R * 4); DA(dmaxg, R * 4); DA(dthr, R * 4);
    const stp cur = { dq, dls, dlm, dd, ddm }, best = { bq, bls, blm, bd, bdm };
    std::vector<robj> hO(R), hB(R);

    // output group: the slice tokens, what the group holds outside of them, the slice taken out of the group
    int32_t * dtok = nullptr;
    uint8_t * dinm = nullptr;
    float *omaxp = nullptr, *omaxn = nullptr;
    double * osq = nullptr;
    float * Gd = grp ? grp->D : nullptr;
    auto unpack_start = [&](int si) -> int {
        CK(cudaMemcpy(dB, sl->starts[si], (size_t) R * nb * F.blk_bytes, cudaMemcpyHostToDevice));
        k_unpack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
        return 0;
    };
    // G[rows][tok] += alpha c (A E') for the error E of the current state
    auto group_add_state = [&](float alpha) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(dA, T, n, dE + (size_t) r0 * n, rc, dD, T)) return -1;
            k_scatter_add<<<nblk(rc * T), 256>>>(Gd, TO, dtok, dD, T, rc, r0, dc, alpha);
        }
        return 0;
    };
    if (grp) {
        DA(dtok, T * 4); DA(dinm, TO); DA(omaxp, R * 4); DA(omaxn, R * 4); DA(osq, R * 8); DA(dV, nel * 4);
        CK(cudaMemcpy(dtok, sl->tok, T * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dinm, 0, TO));
        k_mark<<<nblk(T), 256>>>(dinm, dtok, T);
        if (unpack_start(0)) return -1;
        if (group_add_state(-1.0f)) return -1;            // the slice leaves the group
        k_out_stats<256><<<(unsigned) R, 256>>>(Gd, TO, dinm, omaxp, omaxn, osq);
        // v = (c o A)' rest / TO, rest = what the group holds on the slice tokens
        const float a = 1.0f / (float) TO;
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            k_gather_grp<<<nblk(rc * T), 256>>>(dD, Gd, TO, dtok, T, rc, r0);
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) T, &a, dAc, n, dD, (int) T, &zero, dV + (size_t) r0 * n, n));
        }
        CK(cudaGetLastError());
    }
    dfree(dAc_own);
    dAc_own = nullptr;

    auto objective = [&](int64_t r0, int64_t rc, const int * rowmap, robj * out, const float * tv) {
        k_objective<256><<<(unsigned) rc, 256>>>(dD, T, TO, tv, out, Gd, TO, dinm, omaxp, omaxn, osq, rowmap, r0);
    };
    // D of rows [r0, r0 + rc) of the current error (dE) into dD, or of the rows rowmap[0, rc) (device list)
    auto build_D = [&](int64_t r0, int64_t rc, const int * rowmap) -> int {
        const float * src = dE + (size_t) r0 * n;
        if (rowmap) {
            if (!dEg) DA(dEg, (size_t) RC * n * 4);
            k_gather_rows<<<nblk(rc * n), 256>>>(dEg, dE, rowmap, rc, n);
            src = dEg;
        }
        if (gemm_D(dA, T, n, src, rc, dD, T)) return -1;
        if (dc || grp) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, Gd, dtok, TO, rowmap, r0);
        return 0;
    };
    auto eval = [&]() -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (build_D(r0, rc, nullptr)) return -1;
            objective(r0, rc, nullptr, dO + r0, dt);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(hO.data(), dO, R * sizeof(robj), cudaMemcpyDeviceToHost));
        return 0;
    };
    // the objective of the rows rl (their device list is drows[b0 ...] when the caller uploaded it there), into hO
    robj * dOl = nullptr;
    DA(dOl, RC * sizeof(robj));
    auto eval_rows = [&](const std::vector<int> & rl) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (size_t b0 = 0; b0 < rl.size(); b0 += RC) {
            const int64_t bc = std::min<int64_t>(RC, (int64_t) (rl.size() - b0));
            if (build_D(0, bc, drows + b0)) return -1;
            objective(0, bc, drows + b0, dOl, dt);
            std::vector<robj> ol(bc);
            CK(cudaMemcpy(ol.data(), dOl, bc * sizeof(robj), cudaMemcpyDeviceToHost));
            for (int64_t k = 0; k < bc; ++k) hO[rl[b0 + k]] = ol[k];
        }
        CK(cudaGetLastError());
        return 0;
    };
    auto better = [](const robj & a, const robj & b) {          // lexicographic: J, then kappa2
        const bool ia = std::isinf(a.J) && a.J < 0, ib = std::isinf(b.J) && b.J < 0;
        if (ia != ib) return ia;
        if (!ia && a.J != b.J) return a.J < b.J - 1e-9 * fabs(b.J);
        return a.k2 < b.k2 * (1 - 1e-7);
    };
    auto copy_to_best = [&](const std::vector<int> & rows) -> int {     // rows of the current state become their best
        if (rows.empty()) return 0;
        std::vector<uint8_t> m(R, 0);
        for (int r : rows) m[r] = 1;
        CK(cudaMemcpy(dmask, m.data(), R, cudaMemcpyHostToDevice));
        k_copy_rows<<<(unsigned) R, 256>>>(dmask, n, nsb, QK, best, cur);
        return 0;
    };
    auto load_best = [&]() -> int {
        CK(cudaMemcpy(dq, bq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dls, bls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dlm, blm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dd, bd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(ddm, bdm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };
    auto store_best_all = [&]() -> int {
        CK(cudaMemcpy(bq, dq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bls, dls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(blm, dlm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bd, dd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bdm, ddm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };

    // ---- starts: per row the better of the given quantizations
    for (int si = 0; si < sl->n_starts; ++si) {
        if (unpack_start(si)) return -1;
        if (eval()) return -1;
        if (si == 0) {
            hB = hO;
            if (store_best_all()) return -1;
            continue;
        }
        std::vector<int> take;
        for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r])) { hB[r] = hO[r]; take.push_back((int) r); }
        if (verbose) fprintf(stderr, "optiq-engine: start %d better than the first one on %zu of %lld rows\n", si, take.size(), (long long) R);
        if (copy_to_best(take)) return -1;
    }
    auto broken = [&](const robj & o) { return !(std::isinf(o.J) && o.J < 0); };
    rep->start_broken = 0;
    for (int64_t r = 0; r < R; ++r) rep->start_broken += broken(hB[r]);
    if (verbose) fprintf(stderr, "optiq-engine: %lld rows x %d, %lld tokens (%lld of the output): starts %.3f s, broken rows %lld\n",
                         (long long) R, n, (long long) T, (long long) TO, since(t_start), (long long) rep->start_broken);
    auto t_p1 = clk();

    // ---- phase 1: rows with broken tokens descend on J (codes, second order on the exact tilted distribution,
    //      batches verified on the exact J with a line search over the share of moves)
    rep->j_iters = 0;
    for (int it = 0; it < 64; ++it) {
        std::vector<int> brk;
        for (int64_t r = 0; r < R; ++r) if (broken(hB[r])) brk.push_back((int) r);
        if (brk.empty()) break;
        if (load_best()) return -1;
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        const int nr = (int) brk.size();
        CK(cudaMemcpy(drows, brk.data(), nr * 4, cudaMemcpyHostToDevice));
        float *dGJ, *dHJ, *dW1, *dW2;
        robj * dlo;
        DA(dGJ, (size_t) nr * n * 4); DA(dHJ, (size_t) nr * n * 4);
        DA(dW1, (size_t) RC * T * 4); DA(dW2, (size_t) RC * T * 4); DA(dlo, RC * sizeof(robj));
        if (!dA2) {                                         // A squared, only rows with broken tokens need it
            DA(dA2, (size_t) T * n * 4);
            k_square<<<nblk((int64_t) T * n), 256>>>(dA, dA2, (int64_t) T * n);
        }
        for (int b0 = 0; b0 < nr; b0 += (int) RC) {
            const int bc = (int) std::min<int64_t>(RC, nr - b0);
            if (build_D(0, bc, drows + b0)) return -1;
            std::vector<robj> lo(bc);
            for (int k = 0; k < bc; ++k) lo[k] = hB[brk[b0 + k]];
            CK(cudaMemcpy(dlo, lo.data(), bc * sizeof(robj), cudaMemcpyHostToDevice));
            dim3 grid((unsigned) std::min<int64_t>((T + 255) / 256, 2048), (unsigned) bc);
            k_tilt_weights<<<grid, 256>>>(dD, T, TO, dlo, dW1, dW2);
            // only the slice tokens move: the weights times c (and c^2 for the curvature)
            if (dc) {
                k_scale_rows_by<<<nblk((int64_t) bc * T), 256>>>(dW1, T, bc, dc);
                k_scale_rows_by<<<nblk((int64_t) bc * T), 256>>>(dW2, T, bc, dc);
                k_scale_rows_by<<<nblk((int64_t) bc * T), 256>>>(dW2, T, bc, dc);
            }
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) T, &one, dA, n, dW1, (int) T, &zero, dGJ + (size_t) b0 * n, n));
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) T, &one, dA2, n, dW2, (int) T, &zero, dHJ + (size_t) b0 * n, n));
        }
        CK(cudaMemset(dmaxg, 0, nr * 4));
        dim3 gm((n + 255) / 256, nr);
        k_j_maxgain<<<gm, 256>>>(drows, nr, n, F, dGJ, dHJ, dq, dls, dd, dmaxg);
        std::vector<float> thr(nr, 0.0f);
        std::vector<char> done(nr, 0);
        bool any = false;
        for (int tr = 0; tr < 16; ++tr) {
            if (load_best()) return -1;
            CK(cudaMemcpy(dthr, thr.data(), nr * 4, cudaMemcpyHostToDevice));
            k_j_moves<<<gm, 256>>>(drows, nr, n, F, dGJ, dHJ, dthr, dmaxg, dq, dls, dd);
            if (eval_rows(brk)) return -1;
            std::vector<int> keep;
            bool pending = false;
            for (int k = 0; k < nr; ++k) {
                if (done[k]) continue;
                const int r = brk[k];
                if (better(hO[r], hB[r])) { hB[r] = hO[r]; keep.push_back(r); done[k] = 1; any = true; }
                else { thr[k] = 1.0f - 0.5f * (1.0f - thr[k]); pending = pending || thr[k] < 1.0f - 1.0f / 4096; }
            }
            if (copy_to_best(keep)) return -1;
            ++rep->j_iters;
            if (!pending) break;
        }
        dfree(dGJ); dfree(dHJ); dfree(dW1); dfree(dW2); dfree(dlo);
        if (!any) break;
    }

    if (verbose) {
        int64_t b = 0;
        for (int64_t r = 0; r < R; ++r) b += broken(hB[r]);
        fprintf(stderr, "optiq-engine: phase 1 %.3f s, %d batches, broken rows %lld\n", since(t_p1), rep->j_iters, (long long) b);
    }
    auto t_p2 = clk();

    // ---- phase 2: kappa2 descent on the q4_K structure for all rows; a row that got broken tokens or a worse
    //      objective keeps its previous state
    {
        std::vector<int> all(R);
        for (int64_t r = 0; r < R; ++r) all[r] = (int) r;
        CK(cudaMemcpy(drows, all.data(), R * 4, cudaMemcpyHostToDevice));
    }
    // up to 4096 weights a row goes to the register kernel (g, w_d and w_m in shared memory), wider rows to the plain one
    const bool reg_kernel = (n == 512 || n == 1024 || n == 2048 || n == 4096) && !getenv("OPTIQ_PLAIN_KERNEL");
    const size_t smem = (size_t) (reg_kernel ? (F.has_min ? 4 : 3) * n + n / F.SB + 4 : 2 * n) * 4;      // plain: g and e (and for n <= 4096 w_d, w_m below)
    const size_t smem_plain = (size_t) (n > 8192 ? 1 : n <= 4096 ? (F.has_min ? 4 : 3) : 2) * n * 4;
    // 512 weights: the z vectors (z_d, z_m: nsp x n each) instead of w_d, w_m
    const bool zmode = reg_kernel && n == 512;
    const size_t smem_z = (size_t) ((zmode ? (1 + (F.has_min ? 2 : 1) * nb + 1) * n : 0) + n / F.SB + 4) * 4;
    CK(max_dyn_smem(k_k2_descent<256>));
    CK(max_dyn_smem(k_k2_descent<128>));
    if (reg_kernel) {                                   // (a wide row has the plain kernel only: its shared memory request would be refused)
        #define OQ_ATTR(NT_, EPT_, MINB_, ZV_, SM_) CK(max_dyn_smem(k_k2_reg<NT_, EPT_, MINB_, ZV_>))
        OQ_ATTR(128, 4, 4, true, smem_z); OQ_ATTR(128, 4, 4, false, smem); OQ_ATTR(128, 8, 3, false, smem); OQ_ATTR(256, 8, 2, false, smem); OQ_ATTR(256, 16, 1, false, smem);
        #undef OQ_ATTR
    }
    // a row of a few hundred weights gives a thread only a couple of elements per move and the move is a chain of barriers:
    // half the threads per row means twice the rows in flight on an SM
    const bool small_rows = n <= 1024;
    float *dGs, *dGb, *dG0;
    unsigned long long * dstats;
    DA(dGs, (size_t) nsb * F.SB * F.SB * 4); DA(dGb, (size_t) nb * QK * QK * 4); DA(dG0, nel * 4); DA(dstats, 64);
    float *dZd = nullptr, *dZm = nullptr, *dUd = nullptr, *dUm = nullptr;
    if (zmode) {
        DA(dZd, (size_t) R * nb * n * 4); DA(dUd, nel * 4);
        if (F.has_min) { DA(dZm, (size_t) R * nb * n * 4); DA(dUm, nel * 4); }
    }
    unsigned long long * dprof = nullptr;
    const bool prof_on = getenv("OPTIQ_PROF") != nullptr;
    if (prof_on) { DA(dprof, 64); }
    {
        const int64_t tot = (int64_t) nsb * F.SB * F.SB + (int64_t) nb * QK * QK;
        k_diag_blocks<<<nblk(tot), 256>>>(dG, n, F.SB, QK, dGs, dGb);
    }
    rep->passes = 0;
    const int max_moves = getenv("OPTIQ_MAXMOVES") ? atoi(getenv("OPTIQ_MAXMOVES")) : 1 << 22;
    for (int pass = 0; pass < 8; ++pass) {
        if (load_best()) return -1;
        CK(cudaMemset(dstats, 0, 64));
        if (prof_on) CK(cudaMemset(dprof, 0, 64));
        auto tk = clk();
        // g0 = E G + V for all rows (G symmetric)
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, n, &one, dG, n, dE, n, &zero, dG0, n));
        if (dV) CB(cublasSaxpy(blas(), (int) nel, &one, dV, 1, dG0, 1));
        if (zmode) {                                   // z_d[sp] = u_d(block sp) G, z_m[sp] likewise, for all rows: R x 256 times 256 x n
            k_build_u<<<nblk((int64_t) nel), 256>>>(n, F, (int64_t) nel, cur, dUd, dUm);
            for (int sp = 0; sp < nb; ++sp) {
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, QK, &one, dG + (size_t) sp * QK * n, n, dUd + sp * QK, n, &zero, dZd + (size_t) sp * n, nb * n));
                if (F.has_min) CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, QK, &one, dG + (size_t) sp * QK * n, n, dUm + sp * QK, n, &zero, dZm + (size_t) sp * n, nb * n));
            }
        }
        if (reg_kernel) {
            #define OQ_REG(NT_, EPT_, MINB_, ZV_, SM_) k_k2_reg<NT_, EPT_, MINB_, ZV_><<<(unsigned) R, NT_, (SM_)>>>(dX, n, F, dG, dGs, dGb, dG0, dZd, dZm, dV, drows, cur, max_moves, dstats, dprof)
            if      (n == 512)  { if (zmode) { OQ_REG(128, 4, 4, true, smem_z); } else { OQ_REG(128, 4, 4, false, smem); } }
            else if (n == 1024) { OQ_REG(128, 8, 3, false, smem); }
            else if (n == 2048) { OQ_REG(256, 8, 2, false, smem); }
            else                { OQ_REG(256, 16, 1, false, smem); }
            #undef OQ_REG
        } else if (small_rows) {
            k_k2_descent<128><<<(unsigned) R, 128, smem_plain>>>(dX, n, F, dG, dGs, dGb, dG0, dV, drows, cur, dE, max_moves, dstats, dprof);
        } else {
            k_k2_descent<256><<<(unsigned) R, 256, smem_plain>>>(dX, n, F, dG, dGs, dGb, dG0, dV, drows, cur, dE, max_moves, dstats, dprof);
        }
        CK(cudaGetLastError());
        unsigned long long st[8];
        CK(cudaMemcpy(st, dstats, 64, cudaMemcpyDeviceToHost));
        const double tdesc = since(tk);
        if (prof_on) {
            unsigned long long pr[8];
            CK(cudaMemcpy(pr, dprof, 64, cudaMemcpyDeviceToHost));
            const double tot = (double) (pr[0] + pr[1] + pr[2] + pr[3]);
            fprintf(stderr, "optiq-engine: PROF pass %d  %.3f s  moves %llu  cycles per block %.0f (moves loop %.0f): tier-1 scan+argmin %.0f%%  tier 2 %.0f%%  tier 3 %.0f%%  apply %.0f%%  = %.0f cycles per move\n",
                    pass, tdesc, st[0], (double) pr[4] / std::max<double>(pr[5], 1), tot / std::max<double>(pr[5], 1), 100 * pr[0] / std::max(tot, 1.0), 100 * pr[1] / std::max(tot, 1.0),
                    100 * pr[2] / std::max(tot, 1.0), 100 * pr[3] / std::max(tot, 1.0), tot / std::max<double>(st[0], 1));
            fprintf(stderr, "optiq-engine: PROF2 apply = thread-0 section + barrier %.0f%% | g update %.0f%% | tail (rq4, queue) %.0f%% of the moves loop\n",
                    100 * pr[6] / std::max(tot, 1.0), 100 * pr[7] / std::max(tot, 1.0), 100 * (pr[3] - pr[6] - pr[7]) / std::max(tot, 1.0));
        }
        if (st[0] == 0) {                       // nothing moved: the state is the best one, nothing to verify
            if (verbose) fprintf(stderr, "optiq-engine: pass %d descent %.3f s, no moves\n", pass, tdesc);
            break;
        }
        auto te = clk();
        if (eval()) return -1;
        if (verbose) {
            double k2b = 0, k2n = 0;
            int64_t worse = 0;
            for (int64_t r = 0; r < R; ++r) { k2b += hB[r].k2; k2n += hO[r].k2; worse += hO[r].k2 > hB[r].k2; }
            fprintf(stderr, "optiq-engine: pass %d descent %.3f s (moves %llu, max per row %llu; tier 2: %llu evaluations %llu moves, tier 3: %llu evaluations %llu moves), eval %.3f s, mean kappa2 %.6e -> %.6e, rows worse %lld\n",
                    pass, tdesc, st[0], st[1], st[2], st[4], st[3], st[5], since(te), k2b / R, k2n / R, (long long) worse);
        }
        std::vector<int> keep;
        for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r])) { hB[r] = hO[r]; keep.push_back((int) r); }
        if (copy_to_best(keep)) return -1;
        ++rep->passes;
        if (keep.empty()) break;
    }
    if (verbose) fprintf(stderr, "optiq-engine: phase 2 %.3f s, %d passes\n", since(t_p2), rep->passes);

    if (load_best()) return -1;
    k_pack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
    CK(cudaMemcpy(blocks, dB, (size_t) R * nb * F.blk_bytes, cudaMemcpyDeviceToHost));
    if (grp) {
        if (group_add_state(1.0f)) return -1;             // the slice goes back into the group
        if (getenv("OPTIQ_CHECK")) {
            // the group must hold exactly what the engine thinks the output is: kappa2 of the rows against the group
            double * ds;
            float * dm;
            DA(ds, (size_t) R * 8); DA(dm, (size_t) R * 4);
            k_group_stats<256><<<(unsigned) R, 256>>>(Gd, TO, ds, dm);
            std::vector<double> s2(R);
            CK(cudaMemcpy(s2.data(), ds, (size_t) R * 8, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int64_t r = 0; r < R; ++r) worst = std::max(worst, fabs(s2[r] / (double) TO - hB[r].k2) / std::max(hB[r].k2, 1e-30));
            fprintf(stderr, "optiq-engine: group check, largest relative difference of kappa2 between the group and the engine %.3e\n", worst);
            dfree(ds); dfree(dm);
        }
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    rep->end_broken = 0; rep->k2 = 0; rep->dmax = 0;
    if (const char * dump = getenv("OPTIQ_DUMP_BROKEN")) {            // debug: the rows that end broken, one index per line
        if (FILE * f = fopen(dump, "w")) {
            for (int64_t r = 0; r < R; ++r) if (broken(hB[r])) fprintf(f, "%lld %.6e\n", (long long) r, (double) hB[r].dmax);
            fclose(f);
        }
    }
    for (int64_t r = 0; r < R; ++r) {
        rep->end_broken += broken(hB[r]);
        rep->k2 += hB[r].k2;
        rep->dmax = std::max(rep->dmax, (double) hB[r].dmax);
    }
    dfree(dX); dfree(dE); dfree(dD); dfree(dt); dfree(dc); dfree(dV); dfree(dA2); dfree(dEg); dfree(dOl);
    if (!keepA) { dfree(dA); dfree(dG); }
    dfree(dq); dfree(dls); dfree(dlm); dfree(dd); dfree(ddm);
    dfree(bq); dfree(bls); dfree(blm); dfree(bd); dfree(bdm);
    dfree(dB); dfree(dO); dfree(dmask); dfree(drows); dfree(dmaxg); dfree(dthr);
    dfree(dtok); dfree(dinm); dfree(omaxp); dfree(omaxn); dfree(osq);
    dfree(dGs); dfree(dGb); dfree(dG0); dfree(dstats); dfree(dprof); dfree(dZd); dfree(dZm); dfree(dUd); dfree(dUm);
    return 0;
}
