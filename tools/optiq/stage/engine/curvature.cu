// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The Ledoit-Wolf shrinkage of the curvature blocks and the regularized gradient.

#include "common.cuh"

namespace oqe {

// ---------------------------------------------------------------- shrinkage of the Gram matrix
//
// The T slice tokens give a Gram matrix of rank at most T, below the width n for the experts that few tokens reach: the
// objective is blind to the directions outside the span of the tokens and a move along them costs nothing. G is shrunk to
// its diagonal, G_eff = (1 - rho) G + rho diag(G), with the Ledoit-Wolf intensity of the estimator of S = (c o A)'(c o A) / T
// (rho = sum of the sampling variances of the off-diagonal entries over their squared size, no tuned constant): rho -> 0
// with many tokens, G_eff = diag(G) (what the imatrix assumes) when the tokens say nothing about the correlations




__global__ void k_shrink_blocks(float * G, int size, int64_t elements, float keep) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements && (i / size) % size != i % size) G[i] *= keep;
}

__global__ void k_block_diagonal(const float * blocks, float * diagonal, int n, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) diagonal[i] = blocks[size_t(i / size) * size * size + (i % size) * (size + 1)];
}

__global__ void k_squared_norm(const float * x, int64_t count, double * sum) {
    double part = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const double v = x[i];
        part += v * v;
    }
    for (int o = 16; o; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, part);
}

// Sum squared off-diagonal entries of b'b for each token b.
__global__ void k_lw_offdiag_energy(const float * B, int n, double * sum) {
    const float * b = B + size_t(blockIdx.x) * n;
    double l2 = 0, l4 = 0;
    for (int i = threadIdx.x; i < n; i += 128) {
        const double q = double(b[i]) * b[i];
        l2 += q; l4 += q * q;
    }
    for (int o = 16; o; o >>= 1) {
        l2 += __shfl_xor_sync(0xffffffffu, l2, o);
        l4 += __shfl_xor_sync(0xffffffffu, l4, o);
    }
    __shared__ double squares[4], fourths[4];
    if ((threadIdx.x & 31) == 0) { squares[threadIdx.x / 32] = l2; fourths[threadIdx.x / 32] = l4; }
    __syncthreads();
    if (threadIdx.x == 0) {
        l2 = 0; l4 = 0;
        for (int i = 0; i < 4; ++i) { l2 += squares[i]; l4 += fourths[i]; }
        atomicAdd(sum, l2 * l2 - l4);
    }
}

__global__ void k_regularize_vjp(float * grad, const float * error, const int * rows, int64_t count, int n,
                                 const float * diagonal, const float * offset, float rho) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int col = i % n;
    const float v = offset ? offset[size_t(rows[i / n]) * n + col] : 0.0f;
    grad[i] = (1 - rho) * grad[i] + rho * (diagonal[col] * error[i] + v);
}

}  // namespace oqe
