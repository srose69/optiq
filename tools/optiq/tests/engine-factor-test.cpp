// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-engine.h"
#include "../stage/format/optiq-fmt.h"
#ifdef _WIN32
#include "../stage/util/optiq-env.h"
#endif
#include "ggml.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The factor of the rows after an activation (optiq_factor): the engine makes kappa = act'(z) (alone), act'(g) u (the gate of a pair) or act(g) (the up)
// from the pre-activations at the vanilla input, and the output error of a row is c kappa (A e). What it returns must be what a direct evaluation on the
// CPU says (kappa2 with and without the pull to the vanilla output), a search that knows the factor must beat one that does not on the metric that has it,
// and the same must come out when the inputs are streamed in tiles.

static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
static bool near(double a, double b, double rel = 2e-3, double abs = 1e-12) { return std::fabs(a - b) <= abs + rel * std::max(std::fabs(a), std::fabs(b)); }

static std::vector<uint8_t> quantize(const std::vector<float> & x, int R, int n, ggml_type qt) {
    ggml_quantize_init(qt);
    std::vector<uint8_t> q(ggml_row_size(qt, n) * R);
    const std::vector<float> importance(n, 1.0f);
    ggml_quantize_chunk(qt, x.data(), q.data(), 0, R, n, ggml_quantize_requires_imatrix(qt) ? importance.data() : nullptr);
    return q;
}
static std::vector<float> error(const std::vector<uint8_t> & q, const std::vector<float> & x, ggml_type qt) {
    std::vector<float> e(x.size());
    ggml_get_type_traits(qt)->to_float(q.data(), e.data(), int64_t(e.size()));
    for (size_t i = 0; i < e.size(); ++i) e[i] -= x[i];
    return e;
}
static uint16_t to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) { const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static double half_round(double v) { return double(__half2float(__float2half_rn(float(std::min(std::max(v, -65504.0), 65504.0))))); }

static double g_limit = 0;                  // the soft clamp of the relu^2 of the model under test (0: none)
static double act_value(int act, double z) {
    switch (act) {
        case OQ_ACT_RELU:     return std::max(z, 0.0);
        case OQ_ACT_RELU_SQR: { const double r = std::max(g_limit > 0 ? g_limit * std::tanh(z / g_limit) : z, 0.0); return r * r; }
        case OQ_ACT_SILU:     return z / (1 + std::exp(-z));
        case OQ_ACT_GELU:     return 0.5 * z * (1 + std::tanh(0.79788456080286535588 * (z + 0.044715 * z * z * z)));
        default:              return 0.5 * z * (1 + std::erf(z * 0.70710678118654752440));
    }
}
// the derivative by the definition, not by the formula of the engine: a central difference of the activation itself, and the closed forms checked against it
static double act_grad(int act, double z) {
    const double h = 1e-5;
    return (act_value(act, z + h) - act_value(act, z - h)) / (2 * h);
}

struct dense {
    int n = 256, R = 8, T = 768;
    std::vector<float> A, x, y, c;             // inputs [T][n], the rows of the slice, the rows of its sibling, the token factor
    std::vector<uint16_t> Ad;                  // bf16 A - Av (the drift of the input from the vanilla one), empty: none
    dense(int seed, bool drift) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0, 1);
        A.resize(size_t(T) * n); x.resize(size_t(R) * n); y.resize(size_t(R) * n); c.resize(T);
        for (auto & v : A) v = 0.5f * nd(rng);
        for (auto & v : x) v = 0.1f * nd(rng);
        for (auto & v : y) v = 0.1f * nd(rng);
        for (int t = 0; t < T; ++t) c[t] = 0.5f + float(t % 7) / 7;
        if (drift) {
            Ad.resize(size_t(T) * n);
            for (auto & v : Ad) v = to_bf16(0.05f * nd(rng));
        }
    }
    float av(int64_t t, int l) const { return A[size_t(t) * n + l] - (Ad.empty() ? 0.0f : from_bf16(Ad[size_t(t) * n + l])); }
    // kappa of every row and token on the vanilla input, in the precision the engine keeps it in
    std::vector<double> kappa(int act, int role) const {
        std::vector<double> k(size_t(R) * T);
        for (int r = 0; r < R; ++r) for (int t = 0; t < T; ++t) {
            double zo = 0, zs = 0;
            for (int l = 0; l < n; ++l) { zo += double(x[size_t(r) * n + l]) * av(t, l); zs += double(y[size_t(r) * n + l]) * av(t, l); }
            double v;
            if (role == OQ_ROLE_GATE) v = act_grad(act, zo) * zs;
            else if (role == OQ_ROLE_UP) v = act_value(act, zs);
            else v = act_grad(act, zo);
            k[size_t(r) * T + t] = half_round(v);
        }
        return k;
    }
};

struct outcome { std::vector<uint8_t> q; optiq_report rep; };

static outcome run(const dense & P, const std::vector<uint8_t> & plain, const optiq_factor * fac, const float * t = nullptr, int type = OQ_Q4_K) {
    const void * starts[] = { plain.data() };
    optiq_slice sl{};
    sl.A = P.A.data(); sl.T = P.T; sl.n = P.n; sl.nrow = P.R; sl.x = P.x.data(); sl.c = P.c.data(); sl.t = t;
    sl.Ad = P.Ad.empty() ? nullptr : P.Ad.data();
    sl.type = type; sl.starts = starts; sl.n_starts = 1; sl.factor = fac;
    outcome o;
    o.q.resize(plain.size());
    check(optiq_engine_run(&sl, o.q.data(), &o.rep) == 0, "the engine failed");
    optiq_engine_release();
    return o;
}

// the output error of the rows on the CPU: sum over rows of the mean of (c kappa A e + u)^2, u the pull of the drift of the input (zero tokens beyond the bound
// t of the row: the pull of a token that the activation of the vanilla output cannot hold is not asked for)
static double metric(const dense & P, const std::vector<double> & kappa, const std::vector<float> & e, const std::vector<double> & bound, bool pull) {
    double total = 0;
    for (int r = 0; r < P.R; ++r) {
        double sum = 0;
        for (int t = 0; t < P.T; ++t) {
            double d = 0, u = 0;
            for (int l = 0; l < P.n; ++l) {
                d += double(P.A[size_t(t) * P.n + l]) * e[size_t(r) * P.n + l];
                if (pull) u += double(P.x[size_t(r) * P.n + l]) * (P.A[size_t(t) * P.n + l] - P.av(t, l));
            }
            const double k = kappa.empty() ? 1.0 : kappa[size_t(r) * P.T + t];
            d *= P.c[t] * k;
            u *= P.c[t] * k;
            if (pull && std::fabs(u) <= bound[r]) d += u;
            sum += d * d;
        }
        total += sum / P.T;
    }
    return total;
}

// RMS of the reference output c kappa W Av of every row: the bound t that the engine takes when it is not given one
static std::vector<double> bound_of(const dense & P, const std::vector<double> & kappa) {
    std::vector<double> t(P.R);
    for (int r = 0; r < P.R; ++r) {
        double s = 0;
        for (int i = 0; i < P.T; ++i) {
            double z = 0;
            for (int l = 0; l < P.n; ++l) z += double(P.x[size_t(r) * P.n + l]) * P.av(i, l);
            const double o = P.c[i] * kappa[size_t(r) * P.T + i] * z;
            s += o * o;
        }
        t[r] = std::sqrt(s / P.T);
    }
    return t;
}

static void formula_test() {
    // the closed forms of the engine are the derivatives of the activations: seen through the kappa of a row (a pair with the gate act(g) u and the up act(g))
    for (int act : { OQ_ACT_RELU, OQ_ACT_RELU_SQR, OQ_ACT_SILU, OQ_ACT_GELU, OQ_ACT_GELU_ERF }) {
        dense P(7, false);
        const ggml_type qt = GGML_TYPE_Q4_K;
        auto plain = quantize(P.x, P.R, P.n, qt);
        optiq_factor fac{ act, OQ_ROLE_ALONE, nullptr };
        const auto o = run(P, plain, &fac);
        const auto k = P.kappa(act, OQ_ROLE_ALONE);
        const double expected = metric(P, k, error(o.q, P.x, qt), {}, false);
        printf("alone act %d: kappa2 engine %.6e, direct %.6e\n", act, o.rep.k2, expected);
        check(near(o.rep.k2, expected), "kappa2 of a slice with a factor differs from the direct evaluation");
    }
}

// The curvature of the rows with a factor of their tokens is summed over the tokens in pieces (OPTIQ_PAIR_TOKENS caps the piece; the piece is otherwise as
// large as 64 MiB of pairs allow, which the 768 tokens of this problem never reach): a piece of 17 tokens, and of one, give the energy of the direct evaluation too
static void pieces_test() {
    for (const char * piece : { "17", "1" }) {
        setenv("OPTIQ_PAIR_TOKENS", piece, 1);
        dense P(7, false);
        const ggml_type qt = GGML_TYPE_Q4_K;
        auto plain = quantize(P.x, P.R, P.n, qt);
        optiq_factor fac{ OQ_ACT_SILU, OQ_ROLE_ALONE, nullptr };
        const auto o = run(P, plain, &fac);
        const double expected = metric(P, P.kappa(OQ_ACT_SILU, OQ_ROLE_ALONE), error(o.q, P.x, qt), {}, false);
        printf("pieces of %s tokens: kappa2 engine %.6e, direct %.6e\n", piece, o.rep.k2, expected);
        check(near(o.rep.k2, expected), "kappa2 of a slice with a factor, curvature in pieces, differs from the direct evaluation");
    }
    unsetenv("OPTIQ_PAIR_TOKENS");
}

static void pair_test() {
    for (int role : { OQ_ROLE_GATE, OQ_ROLE_UP }) {
        dense P(11, false);
        const ggml_type qt = GGML_TYPE_Q4_K;
        auto plain = quantize(P.x, P.R, P.n, qt);
        // the engine reads the sibling as the rows of the other tensor: for the gate the up, for the up the gate. dense.kappa keeps x as the slice and y as the sibling
        optiq_factor fac{ OQ_ACT_SILU, role, P.y.data() };
        const auto o = run(P, plain, &fac);
        const auto k = P.kappa(OQ_ACT_SILU, role);
        const double expected = metric(P, k, error(o.q, P.x, qt), {}, false);
        printf("%s of a pair (silu): kappa2 engine %.6e, direct %.6e\n", role == OQ_ROLE_GATE ? "gate" : "up", o.rep.k2, expected);
        check(near(o.rep.k2, expected), "kappa2 of a member of a gated pair differs from the direct evaluation");
    }
}

static void pull_test() {
    dense P(13, true);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    for (int role : { OQ_ROLE_ALONE, OQ_ROLE_GATE }) {
        optiq_factor fac{ role == OQ_ROLE_ALONE ? OQ_ACT_RELU_SQR : OQ_ACT_SILU, role, role == OQ_ROLE_ALONE ? nullptr : P.y.data() };
        const auto o = run(P, plain, &fac);
        const auto k = P.kappa(fac.act, role);
        const auto t = bound_of(P, k);
        check(o.rep.start_broken == 0, "the test needs a start without broken rows (the pull of the tokens beyond the bound is left out after the tail)");
        const double expected = metric(P, k, error(o.q, P.x, qt), t, true);
        printf("with the pull to the vanilla output, role %d: kappa2 engine %.6e, direct %.6e\n", role, o.rep.k2, expected);
        check(near(o.rep.k2, expected), "kappa2 with the pull and a factor differs from the direct evaluation");
    }
}

// the search that has the factor must beat the one that has not, on the metric that has it
static void benefit_test() {
    for (int act : { OQ_ACT_RELU_SQR, OQ_ACT_SILU }) {
        dense P(17, false);
        const ggml_type qt = GGML_TYPE_Q4_K;
        auto plain = quantize(P.x, P.R, P.n, qt);
        optiq_factor fac{ act, OQ_ROLE_ALONE, nullptr };
        const auto k = P.kappa(act, OQ_ROLE_ALONE);
        const auto aware = run(P, plain, &fac);
        const auto blind = run(P, plain, nullptr);
        const double ma = metric(P, k, error(aware.q, P.x, qt), {}, false), mb = metric(P, k, error(blind.q, P.x, qt), {}, false), m0 = metric(P, k, error(plain, P.x, qt), {}, false);
        printf("act %d, error of the output (with the factor): plain %.6e, searched without it %.6e, with it %.6e (%.1f%% of the blind search)\n", act, m0, mb, ma, 100 * ma / mb);
        check(ma <= mb * (1 + 1e-3), "the search that knows the factor is worse than the one that does not");
    }
}

// rows that start with tokens beyond the bound go through the tail (J) with the factor in the gradient; the result is what the direct evaluation says
static void tail_test() {
    dense P(19, false);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    optiq_factor fac{ OQ_ACT_SILU, OQ_ROLE_ALONE, nullptr };
    const auto k = P.kappa(OQ_ACT_SILU, OQ_ROLE_ALONE);
    std::vector<float> target(P.R);
    const auto e0 = error(plain, P.x, qt);
    for (int r = 0; r < P.R; ++r) {
        double m = 0;
        for (int t = 0; t < P.T; ++t) {
            double d = 0;
            for (int l = 0; l < P.n; ++l) d += double(P.A[size_t(t) * P.n + l]) * e0[size_t(r) * P.n + l];
            m = std::max(m, std::fabs(d * P.c[t] * k[size_t(r) * P.T + t]));
        }
        target[r] = float(0.7 * m);
    }
    const auto o = run(P, plain, &fac, target.data());
    const double expected = metric(P, k, error(o.q, P.x, qt), {}, false);
    printf("tail with a factor: broken rows %lld -> %lld, kappa2 engine %.6e, direct %.6e\n", (long long) o.rep.start_broken, (long long) o.rep.end_broken, o.rep.k2, expected);
    check(o.rep.start_broken > 0, "the bound did not break the start");
    check(o.rep.end_broken <= o.rep.start_broken, "the tail made more rows broken");
    check(near(o.rep.k2, expected), "the tail result with a factor differs from the direct evaluation");
}

// the inputs read in tiles instead of resident: the same rows (up to the order of the sums)
static void streamed_test() {
    dense P(23, true);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    optiq_factor fac{ OQ_ACT_SILU, OQ_ROLE_GATE, P.y.data() };
    setenv("OPTIQ_STREAM", "0", 1);
    const auto resident = run(P, plain, &fac);
    setenv("OPTIQ_STREAM", "1", 1);
    setenv("OPTIQ_TILE_MB", "1", 1);
    const auto streamed = run(P, plain, &fac);
    unsetenv("OPTIQ_STREAM"); unsetenv("OPTIQ_TILE_MB");
    size_t diff = 0;
    for (size_t i = 0; i < resident.q.size(); ++i) diff += resident.q[i] != streamed.q[i];
    printf("resident / streamed: kappa2 %.6e / %.6e, %zu of %zu bytes differ\n", resident.rep.k2, streamed.rep.k2, diff, resident.q.size());
    check(near(resident.rep.k2, streamed.rep.k2, 5e-3), "the streamed search differs from the resident one");
}

// the soft clamp of the relu^2 of some models (hparams.relu_clamp): the derivative of relu(L tanh(z / L))^2
static void limit_test() {
    dense P(31, false);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    g_limit = 1.0;                                          // (the pre-activations here are of the order of 1: the clamp bites)
    optiq_factor fac{ OQ_ACT_RELU_SQR, OQ_ROLE_ALONE, nullptr, float(g_limit) };
    const auto k = P.kappa(OQ_ACT_RELU_SQR, OQ_ROLE_ALONE);
    const auto o = run(P, plain, &fac);
    const double expected = metric(P, k, error(o.q, P.x, qt), {}, false);
    printf("relu^2 with the clamp %.1f: kappa2 engine %.6e, direct %.6e\n", g_limit, o.rep.k2, expected);
    g_limit = 0;
    check(near(o.rep.k2, expected), "kappa2 of a clamped relu^2 differs from the direct evaluation");
}

static void iquant_test() {
    // a type with a codebook: the same factor through the grid moves
    dense P(29, false);
    const ggml_type qt = GGML_TYPE_IQ3_S;
    auto plain = quantize(P.x, P.R, P.n, qt);
    optiq_factor fac{ OQ_ACT_RELU_SQR, OQ_ROLE_ALONE, nullptr };
    const auto k = P.kappa(OQ_ACT_RELU_SQR, OQ_ROLE_ALONE);
    const auto o = run(P, plain, &fac, nullptr, OQ_IQ3_S);
    const double expected = metric(P, k, error(o.q, P.x, qt), {}, false);
    printf("iq3_s with a factor: kappa2 engine %.6e, direct %.6e\n", o.rep.k2, expected);
    check(near(o.rep.k2, expected), "kappa2 of an I-quant slice with a factor differs from the direct evaluation");
}

static int run() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { puts("no CUDA device: skipped"); return 0; }
    formula_test();
    pieces_test();
    pair_test();
    pull_test();
    benefit_test();
    tail_test();
    streamed_test();
    limit_test();
    iquant_test();
    puts("engine factor test passed");
    return 0;
}

int main() {
    try { return run(); }
    catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
