// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "models/optiq-gdp.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

// The weight gamma of the value of every update of a gated delta product token (optiq_gdp_gamma) against the real
// ggml_gated_delta_net on the layout the model gives it: r updates per token, the decay on the first, the read on the last.
// The output is linear in the values, so a change of the values of one token must change the output of that token by
// sum_i gamma_i dv_i exactly, for any state, and leave the earlier tokens alone.

static void check(bool ok, const char * what) { if (!ok) throw std::runtime_error(std::string("gdp gamma check failed: ") + what); }

int main() {
    const int64_t d = 16, h = 3, r = 3, n = 5;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.05f, 0.95f);

    ggml_init_params ip{size_t(64) << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml context");
    struct guard { ggml_context * c; ~guard() { ggml_free(c); } } g_guard{ctx};

    auto * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, 1, n);
    auto * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, r, n);
    auto * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, r, n);
    auto * beta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h * r, n);
    auto * g    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, n);
    auto * st   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, h, 1);

    // unit rows like the model's L2 norm of q and k
    auto fill_unit = [&](ggml_tensor * t) {
        float * p = (float *) t->data;
        const int64_t rows = ggml_nelements(t) / d;
        for (int64_t i = 0; i < rows; ++i) {
            double s = 0;
            for (int64_t c = 0; c < d; ++c) { p[i * d + c] = nd(rng); s += double(p[i * d + c]) * p[i * d + c]; }
            for (int64_t c = 0; c < d; ++c) p[i * d + c] = float(p[i * d + c] / std::sqrt(s));
        }
    };
    fill_unit(q);
    fill_unit(k);
    for (int64_t i = 0; i < ggml_nelements(v); ++i) ((float *) v->data)[i] = nd(rng);
    for (int64_t i = 0; i < ggml_nelements(beta); ++i) ((float *) beta->data)[i] = ud(rng);
    for (int64_t i = 0; i < ggml_nelements(g); ++i) ((float *) g->data)[i] = -ud(rng);
    for (int64_t i = 0; i < ggml_nelements(st); ++i) ((float *) st->data)[i] = 0.3f * nd(rng);   // a state that is not empty

    // the layout of the model: the query read on the last update, the decay on the first
    auto * qp = ggml_reshape_4d(ctx, ggml_pad_ext(ctx, q, 0, 0, 0, 0, r - 1, 0, 0, 0), d, h, n * r, 1);
    auto * kr = ggml_reshape_4d(ctx, k, d, h, n * r, 1);
    auto * vr = ggml_reshape_4d(ctx, v, d, h, n * r, 1);
    auto * gp = ggml_reshape_4d(ctx, ggml_pad(ctx, ggml_reshape_3d(ctx, g, h, 1, n), 0, r - 1, 0, 0), 1, h, n * r, 1);
    auto * br = ggml_reshape_4d(ctx, beta, 1, h, n * r, 1);
    auto * out = ggml_gated_delta_net_ext(ctx, qp, kr, vr, gp, br, st, nullptr, nullptr, nullptr, nullptr, false);

    const float scale = 1.0f / std::sqrt(float(d));
    const auto gamma = optiq_gdp_gamma(ctx, q, k, beta, r, scale);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (auto * t : gamma) ggml_build_forward_expand(gf, t);

    auto run = [&]() { check(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute"); };
    // the output of token t, head hh, channel c is the read of its last update
    auto o_at = [&](const std::vector<float> & o, int64_t t, int64_t hh, int64_t c) { return o[c + d * (hh + h * (t * r + r - 1))]; };
    auto snapshot = [&]() { return std::vector<float>((float *) out->data, (float *) out->data + d * h * n * r); };

    run();
    const std::vector<float> o0 = snapshot();
    std::vector<std::vector<float>> gam(r);
    for (int64_t i = 0; i < r; ++i) gam[i].assign((float *) gamma[i]->data, (float *) gamma[i]->data + h * n);

    const std::vector<float> v_saved((float *) v->data, (float *) v->data + ggml_nelements(v));
    double worst = 0, scale_o = 0;
    for (int64_t t0 = 0; t0 < n; ++t0) {
        std::vector<float> dv(size_t(d * h * r));
        for (auto & x : dv) x = nd(rng);
        float * pv = (float *) v->data;
        auto at = [&](int64_t c, int64_t hh, int64_t i, int64_t t) -> float & { return pv[c + d * (hh + h * (i + r * t))]; };
        for (int64_t i = 0; i < r; ++i) for (int64_t hh = 0; hh < h; ++hh) for (int64_t c = 0; c < d; ++c) at(c, hh, i, t0) += dv[size_t(c + d * (hh + h * i))];
        run();
        const std::vector<float> o1 = snapshot();
        std::memcpy(v->data, v_saved.data(), v_saved.size() * sizeof(float));     // exactly: (v + dv) - dv is not v in float

        for (int64_t t = 0; t < n; ++t) for (int64_t hh = 0; hh < h; ++hh) for (int64_t c = 0; c < d; ++c) {
            const double delta = double(o_at(o1, t, hh, c)) - o_at(o0, t, hh, c);
            double want = 0;
            if (t == t0) for (int64_t i = 0; i < r; ++i) want += double(gam[i][size_t(hh + h * t)]) * dv[size_t(c + d * (hh + h * i))];
            if (t < t0) check(delta == 0.0, "an earlier token changed");
            if (t >= t0 && t == t0) { worst = std::max(worst, std::fabs(delta - want)); scale_o = std::max(scale_o, std::fabs(want)); }
        }
    }
    printf("gdp gamma: worst error %.3e on outputs up to %.3e\n", worst, scale_o);
    check(worst <= 1e-4 * std::max(1.0, scale_o), "gamma does not give the change of the output");
    run();
    printf("gdp gamma test passed\n");
    return 0;
}
