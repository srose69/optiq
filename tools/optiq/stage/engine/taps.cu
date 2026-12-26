// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The convolution of a row on the token axis (taps), its adjoint, the factor of the row and the token, the shifted inputs of the stack of Gram matrices.

#include "common.cuh"

namespace oqe {

// The tokens first .. first + count of the inputs shifted by tau and scaled by the token factor, for the stack of Gram matrices of the taps:
//     out[i] = c[first + i] A[first + i - tau]   if the token first + i - tau is in the sequence of first + i, else 0
// `comb` holds the K - 1 tokens before `first` and then the tokens of the piece (so A[first + i - tau] is comb row halo + i - tau)
__global__ void k_shift_scale(float * out, const float * comb, int halo, int n, int64_t count, int tau, int64_t first, int64_t seq, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * n) return;
    const int64_t t = i / n, l = i % n;
    const int64_t pos = seq > 0 ? (first + t) % seq : first + t;
    out[i] = pos >= tau ? (c ? c[first + t] : 1.0f) * comb[(size_t) (halo + t - tau) * n + l] : 0.0f;
}


// M <- M + M' for `count` square matrices of size bs stored one after another
__global__ void k_symmetrize_blocks(float * M, int count, int bs) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) count * bs * bs) return;
    const int64_t k = i / ((int64_t) bs * bs);
    const int r = (int) ((i / bs) % bs), c = (int) (i % bs);
    if (c < r) return;
    float * m = M + k * bs * bs;
    const float s = m[r * bs + c] + m[c * bs + r];
    m[r * bs + c] = s; m[c * bs + r] = s;
}


// M[r][i] *= f[rowmap[r]] over rows of len floats (the energy of the taps of a row on the weights of the curvature of the tail)
__global__ void k_scale_rows_by_row(float * M, int64_t len, int64_t rows, const float * f, const int * rowmap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len * rows) return;
    M[i] *= f[rowmap[i / len]];
}

// The depthwise causal convolution of a row, on the token axis of its projected error e (D before the token factor):
//     D[r][t] <- sum_{tau < K, tau <= position of t in its sequence} w[row][tau] e[r][t - tau]
// in place, a block per row. D holds the tokens first .. first + count of the row (row stride ld); the values of the K - 1 tokens before
// `first` come from carry [row][K - 1] (null at the first token of the stream), and the last K - 1 values of this piece go back into it
// for the next piece. A chunk is staged in shared memory with the halo before it, so no output overwrites an input another thread reads.
// The row of launch row r is rowmap[r] or row0 + r (its taps, its carry).

__global__ void k_tap_fir(float * D, int64_t ld, int64_t count, int64_t first, int64_t seq, const float * w, int K,
                          const int * rowmap, int64_t row0, float * carry) {
    __shared__ float s[OQ_TAP_CHUNK + OQ_TAP_MAX];
    __shared__ float s_w[OQ_TAP_MAX];
    const int64_t row = rowmap ? rowmap[blockIdx.x] : row0 + blockIdx.x;
    float * d = D + (size_t) blockIdx.x * ld;
    float * cr = carry ? carry + (size_t) row * (K - 1) : nullptr;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s_w[k] = w[(size_t) row * K + k];
    for (int k = threadIdx.x; k < K - 1; k += blockDim.x) s[k] = cr ? cr[k] : 0.0f;
    __syncthreads();
    for (int64_t c0 = 0; c0 < count; c0 += OQ_TAP_CHUNK) {
        const int len = (int) min((int64_t) OQ_TAP_CHUNK, count - c0);
        for (int i = threadIdx.x; i < len; i += blockDim.x) s[K - 1 + i] = d[c0 + i];
        __syncthreads();
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const int64_t t = first + c0 + i;
            const int64_t pos = seq > 0 ? t % seq : t;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) if (k <= pos) acc += s_w[k] * s[K - 1 + i - k];
            d[c0 + i] = acc;
        }
        __syncthreads();
        // the halo of the next chunk: the last K - 1 inputs of the stage (the original values, which are still in s)
        float tail[OQ_TAP_MAX];
        for (int k = 0; k < K - 1; ++k) tail[k] = s[len + k];
        __syncthreads();
        if (threadIdx.x == 0) for (int k = 0; k < K - 1; ++k) s[k] = tail[k];
        __syncthreads();
    }
    if (cr) for (int k = threadIdx.x; k < K - 1; k += blockDim.x) cr[k] = s[k];
}

// The adjoint of k_tap_fir on a whole row of T tokens, in place: x[r][t] <- sum_{tau < K, t + tau in the sequence of t} w[row][tau] x[r][t + tau]
// (what a vector of the output tokens becomes on the input tokens of the convolution)
__global__ void k_tap_fir_adj(float * X, int64_t ld, int64_t count, int64_t first, int64_t seq, const float * w, int K, const int * rowmap, int64_t row0) {
    __shared__ float s[OQ_TAP_CHUNK + OQ_TAP_MAX];
    __shared__ float s_w[OQ_TAP_MAX];
    const int64_t row = rowmap ? rowmap[blockIdx.x] : row0 + blockIdx.x;
    float * x = X + (size_t) blockIdx.x * ld;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s_w[k] = w[(size_t) row * K + k];
    __syncthreads();
    // the row holds the tokens first .. first + count; what lies beyond is not known: the last K - 1 outputs of a piece that does not reach
    // the end of the stream are partial (the caller reads the ones that have all their inputs)
    for (int64_t c0 = 0; c0 < count; c0 += OQ_TAP_CHUNK) {
        const int len = (int) min((int64_t) OQ_TAP_CHUNK, count - c0);
        const int ext = (int) min((int64_t) (len + K - 1), count - c0);   // the inputs the chunk reads: its own and the next K - 1
        for (int i = threadIdx.x; i < ext; i += blockDim.x) s[i] = x[c0 + i];
        __syncthreads();
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const int64_t t = c0 + i;
            float acc = 0.0f;
            for (int k = 0; k < K && i + k < ext; ++k) {
                const int64_t u = first + t + k;
                if ((seq > 0 ? u % seq : u) >= k) acc += s_w[k] * s[i + k];
            }
            x[c0 + i] = acc;
        }
        __syncthreads();
    }
}

// D [rows][ld] over `count` tokens <- D * f (or f^2), f = rowc[row * stride + t]: the factor of the row and the token after the convolution.
// rowc points at the first token of the piece; the row of launch row r is rowmap[r] or row0 + r
__global__ void k_row_factor(float * D, int64_t ld, int64_t count, int64_t rows, oq_factor_ptr rowc, int64_t stride, const int * rowmap, int64_t row0, int square) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * rows) return;
    const int64_t r = i / count, t = i % count;
    const int64_t row = rowmap ? rowmap[r] : row0 + r;
    const float f = rowc.at((size_t) row * stride + t);
    D[(size_t) r * ld + t] *= square ? f * f : f;
}

// D [rc][count] over the first tokens of the sequences (the local rows rows[i] of the member) <- D w_0[row] rowc[row][rows[i]]: what a first token has of the taps
__global__ void k_first_taps(float * D, int64_t count, int64_t rc, int64_t row0, const float * w, int K, oq_factor_ptr rowc, int64_t T, const int64_t * rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * rc) return;
    const int64_t r = i / count, t = i % count, row = row0 + r;
    D[i] *= w[(size_t) row * K] * (rowc ? rowc.at((size_t) row * T + rows[t]) : 1.0f);
}

// test entry: <F x, y> and <x, F' y> of the taps kernels on one row (x, y [T], w [K], sequences of seq tokens), in double
extern "C" int optiq_tap_adjoint_check(const float * x, const float * y, const float * w, int K, int64_t T, int64_t seq, double * lhs, double * rhs) {
    float * dx, * dy, * dw;
    if (cudaMalloc(&dx, T * 4) || cudaMalloc(&dy, T * 4) || cudaMalloc(&dw, K * 4)) return -1;
    cudaMemcpy(dx, x, T * 4, cudaMemcpyHostToDevice); cudaMemcpy(dy, y, T * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, w, K * 4, cudaMemcpyHostToDevice);
    std::vector<float> fx(T), fty(T);
    k_tap_fir<<<1, 256>>>(dx, T, T, 0, seq, dw, K, nullptr, 0, nullptr);
    cudaMemcpy(fx.data(), dx, T * 4, cudaMemcpyDeviceToHost);
    k_tap_fir_adj<<<1, 256>>>(dy, T, T, 0, seq, dw, K, nullptr, 0);
    cudaMemcpy(fty.data(), dy, T * 4, cudaMemcpyDeviceToHost);
    double a = 0, b = 0;
    for (int64_t t = 0; t < T; ++t) { a += double(fx[t]) * y[t]; b += double(x[t]) * fty[t]; }
    *lhs = a; *rhs = b;
    cudaFree(dx); cudaFree(dy); cudaFree(dw);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // namespace oqe
