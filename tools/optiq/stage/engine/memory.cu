// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Device memory pool, cuBLAS handles, the capacity of a group, the GEMM of D for callers outside the engine.

#include "common.cuh"
#include "kernels.cuh"

namespace oqe {

// ---------------------------------------------------------------- device memory and cuBLAS

void pool_setup(int device) {
    static std::mutex mu;
    static bool done[16];
    std::lock_guard<std::mutex> lk(mu);
    if (device < 0 || device >= 16 || done[device]) return;
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        // what the pool keeps after a free. Unbounded, it held the high-water mark of the biggest call (and the cached A of
        // every size seen) until the end of the stage, away from the group buffers and the model; the driver gives back
        // what is above this at the next synchronization
        const uint64_t thr = oq_env_mb("OPTIQ_POOL_KEEP_MB", size_t(1) << 30);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, (void *) &thr);
    }
    done[device] = true;
}


cublasHandle_t blas() {
    struct handles {
        cublasHandle_t h[16] = {};
        ~handles() {
            int original = 0; cudaGetDevice(&original);
            for (int d = 0; d < 16; ++d) if (h[d]) { cudaSetDevice(d); cublasDestroy(h[d]); }
            cudaSetDevice(original);
        }
    };
    thread_local handles owner;
    auto & h = owner.h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!h[dev]) {
        if (cublasCreate(&h[dev]) != CUBLAS_STATUS_SUCCESS) { h[dev] = nullptr; return nullptr; }
        cublasSetStream(h[dev], cudaStreamPerThread);
        // OPTIQ_TF32=1: the fp32 GEMMs (the Gram matrix, D = E A', the pull) on the tensor cores of Ampere and later, with
        // 10-bit mantissas in the products and fp32 sums. Off by default: it changes the rows, check it on the quality tool
        static const bool tf32 = getenv("OPTIQ_TF32") && !strcmp(getenv("OPTIQ_TF32"), "1");
        if (tf32) cublasSetMathMode(h[dev], CUBLAS_TF32_TENSOR_OP_MATH);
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

extern "C" int optiq_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" int64_t optiq_group_row_capacity(int device, int64_t tokens, int64_t rows, int workers, int width, int64_t member_tokens) {
    oq_device_guard lock(device);
    if (tokens <= 0 || rows <= 0 || workers <= 0 || width <= 0 || member_tokens <= 0 || cudaSetDevice(device) != cudaSuccess) return 0;
    const size_t share = workspace_bytes(0, false) / size_t(workers);
    const size_t tile = std::min(oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20), std::max<size_t>(size_t(width) * 4, share / 16));
    const long double activation = (long double) member_tokens * width * 4;
    const char * mode = getenv("OPTIQ_STREAM");
    // Cover either automatic residency choice, including the two cached device tiles.
    const long double inputs = mode && !strcmp(mode, "0") ? 2 * activation + tile :
        mode && strcmp(mode, "0") ? 7.L * tile : std::max(7.L * tile, (long double) share / 2);
    const int block_width = std::min(width, 256) + std::min(width, 32);
    const bool sequential = getenv("OPTIQ_SEQ_DESCENT");
    const long double fixed = (long double) width * (sequential ? width : block_width) * 4 + inputs +
        20.L * member_tokens + tokens + (size_t(32) << 20);
    const long double per_row = 4.L * tokens + 64.L * width;
    if (fixed + per_row > share) return 0;
    return (int64_t) std::min<long double>(rows, (share - fixed) / per_row);
}

__global__ void k_accumulate(float * dst, const float * src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// dst += src over n floats of device memory, on `stream` (a cudaStream_t of the caller, on the current device)
extern "C" int optiq_device_accumulate(float * dst, const float * src, int64_t n, void * stream) {
    if (!dst || !src || n <= 0) return -2;
    k_accumulate<<<nblk(n), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int optiq_gemm_D(const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, float * D, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if (!A || !E || !D || T <= 0 || T > INT_MAX || n <= 0 || R <= 0 || R > INT_MAX) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    const size_t requested = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    allocations.limit = workspace_bytes();
    if (!requested || !allocations.limit) return -2;
    const size_t tile_bytes = std::min(requested, std::max<size_t>(size_t(n) * 4, allocations.limit / 16));
    allocations.external = 2 * std::min(tile_bytes, size_t(T) * n * 4);
    oq_activation_tiles tiles;
    CK(tiles.init(A, T, n, tile_bytes));
    const int64_t TC = tiles.capacity();
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (size_t(32) << 20) / (size_t(TC) * 4)));
    float *dE, *dD, *dc = nullptr;
    DA(dE, size_t(R) * n * 4); DA(dD, size_t(RC) * TC * 4);
    CK(cudaMemcpy(dE, E, size_t(R) * n * 4, cudaMemcpyHostToDevice));
    if (c) { DA(dc, T * 4); CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice)); }
    return tiles.each([&](const float * a, int64_t first, int64_t count) -> int {
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(a, count, n, dE + size_t(r0) * n, rc, dD, count)) return -1;
            if (dc) k_finish<<<nblk(rc * count), 256>>>(dD, count, rc, dc + first, nullptr, nullptr, 0, nullptr, 0);
            CK(cudaMemcpy2D(D + size_t(r0) * T + first, size_t(T) * 4, dD, size_t(count) * 4,
                            size_t(count) * 4, rc, cudaMemcpyDeviceToHost));
        }
        return 0;
    });
}

// Hand the unused memory of the stream-ordered pool of a device back to the driver.
void oq_trim_device(int device) {
    int original = 0; cudaGetDevice(&original);
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaStreamSynchronize(cudaStreamPerThread);
        cudaMemPool_t pool;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    }
    cudaSetDevice(original);
}

}  // namespace oqe
