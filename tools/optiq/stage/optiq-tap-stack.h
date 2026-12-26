// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// A projection whose output goes through a depthwise causal convolution (taps w_0..w_{K-1} of the row, w_0 on the current token,
// the state zero at the start of a sequence) and then through a per-token factor kappa reaches the output as
//     D_r(t) = kappa(t) sum_tau w_tau[r] (a_{t-tau} . e_r)            (a_{t-tau} = 0 before the start of the sequence of t).
// The taps are coefficients of the row; the inputs are shared. The quadratic form of a row is
//     sum_t D_r(t)^2 = e' ( sum_{tau,tau'} w_tau[r] w_tau'[r] G_{tau,tau'} ) e,    G_{tau,tau'} = sum_t kappa(t)^2 a_{t-tau} a_{t-tau'}',
// a stack of K (K + 1) / 2 matrices common to all rows, mixed by the coefficients of the row; the cross term with the part of the
// group that is fixed (rest R_r(t)) is  sum_t kappa(t) R_r(t) D_r(t) = ( sum_tau w_tau[r] V_tau[r] ) . e,
// V_tau[r] = sum_t kappa(t) R_r(t) a_{t-tau}.
// END mathematical exposition.

namespace optiq_tap_stack {

// the pair (tau, tau'), tau <= tau', as an index of the stack
inline int pair_index(int K, int tau, int tau2) {
    if (tau > tau2) { const int s = tau; tau = tau2; tau2 = s; }
    return tau * K - tau * (tau - 1) / 2 + (tau2 - tau);
}
inline int pair_count(int K) { return K * (K + 1) / 2; }

// the stack G [pair_count][n][n] of A [T][n] with kappa [T] (null: 1), sequences of seq tokens (seq <= 0: one sequence)
inline void gram_stack(const float * A, int64_t T, int n, const float * kappa, int K, int64_t seq, std::vector<double> & G) {
    G.assign(size_t(pair_count(K)) * n * n, 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pos = seq > 0 ? t % seq : t;
        const double k2 = kappa ? double(kappa[t]) * kappa[t] : 1.0;
        for (int tau = 0; tau < K && tau <= pos; ++tau) for (int tau2 = tau; tau2 < K && tau2 <= pos; ++tau2) {
            const float * x = A + size_t(t - tau) * n, * y = A + size_t(t - tau2) * n;
            double * g = G.data() + size_t(pair_index(K, tau, tau2)) * n * n;
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) g[size_t(i) * n + j] += k2 * double(x[i]) * y[j];
        }
    }
}

// the quadratic form of the row: e' (sum w_tau w_tau' G_{tau,tau'}) e (the pair (tau, tau'), tau < tau', counts twice)
inline double row_form(const std::vector<double> & G, int n, int K, const float * w, const float * e) {
    double total = 0;
    for (int tau = 0; tau < K; ++tau) for (int tau2 = tau; tau2 < K; ++tau2) {
        const double * g = G.data() + size_t(pair_index(K, tau, tau2)) * n * n;
        double q = 0;
        for (int i = 0; i < n; ++i) { double s = 0; for (int j = 0; j < n; ++j) s += g[size_t(i) * n + j] * e[j]; q += s * e[i]; }
        total += (tau == tau2 ? 1.0 : 2.0) * double(w[tau]) * w[tau2] * q;
    }
    return total;
}

// the linear term of the row with the rest R [T]: ( sum_tau w_tau V_tau ) . e, V_tau = sum_t kappa(t) R(t) a_{t-tau}
inline double row_cross(const float * A, int64_t T, int n, const float * kappa, const float * R, int K, int64_t seq, const float * w, const float * e) {
    double total = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pos = seq > 0 ? t % seq : t;
        const double k = kappa ? kappa[t] : 1.0;
        for (int tau = 0; tau < K && tau <= pos; ++tau) {
            const float * x = A + size_t(t - tau) * n;
            double dot = 0;
            for (int i = 0; i < n; ++i) dot += double(x[i]) * e[i];
            total += k * R[t] * w[tau] * dot;
        }
    }
    return total;
}

}  // namespace optiq_tap_stack
