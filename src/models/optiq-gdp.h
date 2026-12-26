// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "ggml.h"

#include <vector>

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// A gated delta product token is r updates of one state, in the order of ggml_gated_delta_net:
//     S <- exp(g) S;   for j = 1..r:   d_j = beta_j (v_j - S' k_j),  S <- S + k_j d_j',   o = scale S' q  (read after the last update)
// d = (I + diag(beta) L)^-1 diag(beta) (v - S'_0 k) with L[j][m] = k_m . k_j for m < j (strictly lower), so the output is
//     o = scale (S'_0' q + sum_i gamma_i vt_i),   vt_i = v_i - S'_0' k_i,   gamma_i = scale sum_{j >= i} (k_j . q) T[j][i]
// with T = (I + diag(beta) L)^-1 diag(beta), lower triangular. Given q, k and beta the output is exactly linear in the values
// of the r updates, and gamma_i depends on nothing else: not on the state, not on the decay. The values of the update i of a head are
// therefore members of one output group of that head (the weights of the MoE sum of experts), gamma_i the weight of the member.
// END mathematical exposition.

// gamma_i for i = 0..r-1, each [n_head, n_tokens] f32.
//   q:    [d, h, 1, n_tokens]   the normalized queries (any strides)
//   k:    [d, h, r, n_tokens]   the normalized keys of the r updates (any strides)
//   beta: [h * r, n_tokens]     after the sigmoid, the head the fastest, then the update (contiguous)
inline std::vector<ggml_tensor *> optiq_gdp_gamma(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * beta, int64_t r, float scale) {
    const int64_t d = k->ne[0], h = k->ne[1], n = k->ne[3];
    auto key = [&](int64_t j) { return ggml_view_3d(ctx, k, d, h, n, k->nb[1], k->nb[3], (size_t) j * k->nb[2]); };
    auto * qv = ggml_view_3d(ctx, q, d, h, n, q->nb[1], q->nb[3], 0);
    auto dot = [&](ggml_tensor * a, ggml_tensor * b) { return ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, a, b)), h, n); };
    auto bet = [&](int64_t j) { return ggml_cont(ctx, ggml_view_2d(ctx, beta, h, n, beta->nb[1], (size_t) j * h * ggml_element_size(beta))); };

    std::vector<ggml_tensor *> a(r), b(r);
    for (int64_t j = 0; j < r; ++j) {
        a[j] = dot(key(j), qv);
        b[j] = bet(j);
    }
    // T[j][i], i <= j: T[j][j] = beta_j, T[j][i] = -beta_j sum_{m=i}^{j-1} (k_m . k_j) T[m][i]
    std::vector<std::vector<ggml_tensor *>> T(r, std::vector<ggml_tensor *>(r, nullptr));
    for (int64_t j = 0; j < r; ++j) {
        T[j][j] = b[j];
        for (int64_t i = 0; i < j; ++i) {
            ggml_tensor * sum = nullptr;
            for (int64_t m = i; m < j; ++m) {
                ggml_tensor * term = ggml_mul(ctx, dot(key(m), key(j)), T[m][i]);
                sum = sum ? ggml_add(ctx, sum, term) : term;
            }
            T[j][i] = ggml_scale(ctx, ggml_mul(ctx, b[j], sum), -1.0f);
        }
    }
    std::vector<ggml_tensor *> gamma(r);
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * sum = nullptr;
        for (int64_t j = i; j < r; ++j) {
            ggml_tensor * term = ggml_mul(ctx, a[j], T[j][i]);
            sum = sum ? ggml_add(ctx, sum, term) : term;
        }
        gamma[i] = ggml_scale(ctx, sum, scale);
    }
    return gamma;
}
