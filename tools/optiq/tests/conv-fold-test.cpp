// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/geometry/optiq-conv-fold.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <vector>

static void check(bool ok) { if (!ok) throw std::runtime_error("conv fold check failed"); }
#ifdef _WIN32
#undef near
#endif
static bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); }

// the forward of the writer, the model of the fold: y_t = (x_t + sum_k h_k x_{t-k}) / sqrt(K + 1), zero state before
// the sequence; h_k the weight of x_{t-k}. The model holds the taps as c[0] the weight of x_{t-K+1} .. c[K-1] that of x_t
static std::vector<double> forward(const std::vector<float> & c, const std::vector<double> & x) {
    const size_t K = c.size(), n = x.size();
    std::vector<double> y(n, 0.0);
    for (size_t t = 0; t < n; ++t) {
        double s = x[t];
        for (size_t k = 0; k < K && t >= k; ++k) s += c[K - 1 - k] * x[t - k];
        y[t] = s / std::sqrt(double(K) + 1.0);
    }
    return y;
}

// the same through the real ggml_ssm_conv (one channel, one sequence, K - 1 zero states before the tokens)
static std::vector<double> ggml_forward(const std::vector<float> & c, const std::vector<double> & x) {
    const size_t K = c.size(), n = x.size();
    ggml_init_params ip{size_t(4) << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml context");
    struct guard { ggml_context * c; ~guard() { ggml_free(c); } } g{ctx};
    auto * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, int64_t(K - 1 + n), 1, 1);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(K), 1);
    std::vector<float> window(K - 1 + n, 0.0f);
    for (size_t t = 0; t < n; ++t) window[K - 1 + t] = float(x[t]);
    for (size_t i = 0; i < window.size(); ++i) ((float *) sx->data)[i] = window[i];
    for (size_t k = 0; k < K; ++k) ((float *) w->data)[k] = c[k];
    auto * conv = ggml_ssm_conv(ctx, sx, w);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, conv);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) throw std::runtime_error("ssm_conv compute");
    const float * y = (const float *) conv->data;
    std::vector<double> out(n);
    for (size_t t = 0; t < n; ++t) out[t] = (y[t] + x[t]) / std::sqrt(double(K) + 1.0);
    return out;
}

static uint16_t to_bf16(float f) { return optiq_conv::fold::f32_to_bf16(f); }
static float from_bf16(uint16_t h) { return optiq_conv::fold::bf16_to_f32(h); }

int main() {
    try {
        std::vector<float> c = {0.125f, -0.25f, 0.5f};                 // K = 3: c[0] the oldest tap, c[2] that of x_t
        const size_t K = c.size();

        // impulse: x = e_0 reaches y_0 as (1 + c[K-1]) / sqrt(K+1) and y_k as c[K-1-k] / sqrt(K+1): the direction of the
        // taps is the one ggml reads, and the model agrees with the real op on every input
        {
            const auto y = forward(c, {1, 0, 0, 0, 0});
            for (size_t k = 0; k < K; ++k) check(near(y[k], (c[K - 1 - k] + (k == 0 ? 1.0 : 0.0)) / std::sqrt(4.0)));
            check(y[3] == 0 && y[4] == 0);
            for (const auto & x : {std::vector<double>{1, 0, 0, 0, 0}, std::vector<double>{0.3, -1.2, 0.7, 2.1, -0.4, 0.9}, std::vector<double>{5, 5, 5, 5}}) {
                const auto a = forward(c, x), b = ggml_forward(c, x);
                for (size_t t = 0; t < x.size(); ++t) check(near(a[t], b[t], 1e-5));
            }
        }
        // adjoint: <H x, d> = <x, H^T d> over the whole sequence, H^T d at s = sum_k a_k d_{s+k}, a_k = (c[K-1-k] + [k=0]) / sqrt(K+1)
        auto adjoint = [&](const std::vector<double> & d) {
            std::vector<double> h(K);
            for (size_t k = 0; k < K; ++k) h[k] = (c[K - 1 - k] + (k == 0 ? 1.0 : 0.0)) / std::sqrt(double(K) + 1.0);
            std::vector<double> r(d.size(), 0.0);
            for (size_t s = 0; s < d.size(); ++s) for (size_t k = 0; k < K && s + k < d.size(); ++k) r[s] += h[k] * d[s + k];
            return r;
        };
        {
            std::vector<double> x = {0.3, -1.2, 0.7, 2.1, -0.4, 0.9, 0.0, 1.1}, d = {1.5, -0.2, 0.8, 0.3, -1.7, 0.6, 0.4, -0.9};
            const auto y = forward(c, x);
            double lhs = 0, rhs = 0;
            for (size_t t = 0; t < x.size(); ++t) lhs += y[t] * d[t];
            const auto ad = adjoint(d);
            for (size_t s = 0; s < x.size(); ++s) rhs += x[s] * ad[s];
            check(near(lhs, rhs, 1e-9));
        }
        // the fold (the ggml graph, on the CPU backend): S = diag(H^T H)^-1 H^T d per sequence, two sequences of 6 and two
        // channels with different taps; against the analytic adjoint and energy, in bf16 as the pull reads it
        {
            const int64_t R = 2, seq = 6, nseq = 2, T = seq * nseq;
            // taps [R][K], as the model holds them: channel 0 the taps above, channel 1 others
            std::vector<float> taps = {c[0], c[1], c[2], 0.2f, -0.1f, 0.3f};
            std::vector<double> d = {0.5, -0.3, 1.0, 0.2, -0.7, 0.4, 0.1, -1.1, 0.6, 0.9, -0.2, 0.3,   // sequence 0: channel 0 then 1 per token
                                     0.8, 0.25, -0.6, 1.3, 0.15, -0.9, -0.4, 0.5, 1.2, -1.0, 0.7, 0.05}; // sequence 1
            std::vector<uint16_t> db((size_t) (T * R));
            for (size_t i = 0; i < db.size(); ++i) db[i] = to_bf16(float(d[i]));
            std::vector<uint16_t> out((size_t) (T * R));
            ggml_backend_t cpu = ggml_backend_cpu_init();
            if (!cpu) throw std::runtime_error("cpu backend");
            struct bg { ggml_backend_t b; ~bg() { ggml_backend_free(b); } } bguard{cpu};
            check(optiq_conv::fold{cpu}(db.data(), taps.data(), R, (int64_t) K, seq, T, out.data()));
            // the same one sequence at a time (a budget that admits a single sequence per group): the groups do not mix
            {
                optiq_conv::fold one{cpu};
                one.budget = size_t(R) * (size_t(K) + size_t(seq)) * sizeof(float) + size_t(R) * (3 * size_t(seq) + 3 * size_t(K - 1)) * sizeof(float);
                std::vector<uint16_t> out1((size_t) (T * R));
                check(one(db.data(), taps.data(), R, (int64_t) K, seq, T, out1.data()));
                check(out1 == out);
            }
            // analytic: per sequence, per channel, column t over the outputs t .. min(seq, t+K)-1
            for (int64_t s = 0; s < nseq; ++s) for (int64_t r = 0; r < R; ++r) {
                std::vector<double> dc(seq);
                for (int64_t t = 0; t < seq; ++t) dc[t] = from_bf16(db[((size_t) s * seq + t) * R + r]);
                std::vector<double> h(K);
                for (int64_t k = 0; k < K; ++k) h[k] = (taps[r * K + (K - 1 - k)] + (k == 0 ? 1.0 : 0.0)) / std::sqrt(double(K) + 1.0);
                for (int64_t t = 0; t < seq; ++t) {
                    double lin = 0, en = 0;
                    for (int64_t k = 0; k < K && t + k < seq; ++k) { lin += h[k] * dc[t + k]; en += h[k] * h[k]; }
                    const double want = en > 0 ? lin / en : 0;
                    const double got = from_bf16(out[((size_t) s * seq + t) * R + r]);
                    check(near(got, want, 2e-2));                 // bf16 in and out: two bf16 roundings
                }
            }
            // the fold takes back: for the drift of sequence 0 channel 0, the residual d - H S is smaller in energy than d
            for (int64_t r = 0; r < R; ++r) {
                std::vector<double> dc(seq), sc(seq);
                for (int64_t t = 0; t < seq; ++t) { dc[t] = from_bf16(db[((size_t) t) * R + r]); sc[t] = from_bf16(out[((size_t) t) * R + r]); }
                std::vector<double> h(K);
                for (int64_t k = 0; k < K; ++k) h[k] = (taps[r * K + (K - 1 - k)] + (k == 0 ? 1.0 : 0.0)) / std::sqrt(double(K) + 1.0);
                double before = 0, after = 0;
                for (int64_t t = 0; t < seq; ++t) {
                    double hs = 0;
                    for (int64_t k = 0; k < K && t - k >= 0; ++k) hs += h[k] * sc[t - k];
                    before += dc[t] * dc[t]; after += (dc[t] - hs) * (dc[t] - hs);
                }
                check(after < before);
            }
        }
        std::cout << "conv fold: taps as ggml reads them, adjoint, per-sequence per-channel fold on the backend OK\n";
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
