// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-tap-stack.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

// The stack of Gram matrices of the taps against the direct evaluation of the convolved output of a row, with several sequences
// (the state is zero at the start of each), a token factor, and rows with taps of their own.

static void check(bool ok, const char * what) { if (!ok) throw std::runtime_error(std::string("tap stack check failed: ") + what); }

int main() {
    const int n = 12, K = 4, rows = 5;
    const int64_t seq = 7, T = 3 * seq;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A(size_t(T) * n), kappa(T), R(T);
    for (auto & x : A) x = nd(rng);
    for (auto & x : kappa) x = 0.5f + std::fabs(nd(rng));
    for (auto & x : R) x = nd(rng);
    std::vector<double> G;
    optiq_tap_stack::gram_stack(A.data(), T, n, kappa.data(), K, seq, G);

    double worst_form = 0, worst_cross = 0, scale_form = 0, scale_cross = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> e(n), w(K);
        for (auto & x : e) x = nd(rng);
        for (auto & x : w) x = nd(rng);                       // the taps of this row only
        // the direct evaluation: convolve the projection error of the row over the tokens of each sequence
        double form = 0, cross = 0;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t pos = t % seq;
            double d = 0;
            for (int tau = 0; tau <= std::min<int64_t>(K - 1, pos); ++tau) {
                double dot = 0;
                for (int i = 0; i < n; ++i) dot += double(A[size_t(t - tau) * n + i]) * e[i];
                d += double(w[tau]) * dot;
            }
            d *= kappa[t];
            form += d * d;
            cross += double(R[t]) * d;
        }
        const double f = optiq_tap_stack::row_form(G, n, K, w.data(), e.data());
        const double c = optiq_tap_stack::row_cross(A.data(), T, n, kappa.data(), R.data(), K, seq, w.data(), e.data());
        worst_form = std::max(worst_form, std::fabs(f - form)); scale_form = std::max(scale_form, std::fabs(form));
        worst_cross = std::max(worst_cross, std::fabs(c - cross)); scale_cross = std::max(scale_cross, std::fabs(cross));
        check(std::fabs(f - form) <= 1e-9 * std::max(1.0, std::fabs(form)), "quadratic form");
        check(std::fabs(c - cross) <= 1e-9 * std::max(1.0, std::fabs(cross)), "cross term");
    }
    printf("tap stack: form error %.3e (scale %.3e), cross error %.3e (scale %.3e)\n", worst_form, scale_form, worst_cross, scale_cross);
    printf("tap stack test passed\n");
    return 0;
}
