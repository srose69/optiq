// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-engine.h"
#include "../stage/format/optiq-fmt.h"
#ifdef _WIN32
#include "../stage/util/optiq-env.h"
#endif
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The convolution of the rows (taps) in the engine: the output error of a row, its kappa2 and its tail against a direct evaluation on the CPU, for a slice
// alone and for a member of an output group; and how far the cheaper Gram models of the descent are from the exact one on inputs that follow each other.

static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
#ifdef _WIN32
#undef near
#endif
static bool near(double a, double b, double rel = 5e-4, double abs = 1e-9) { return std::fabs(a - b) <= abs + rel * std::max(std::fabs(a), std::fabs(b)); }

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

struct problem {
    int n = 256, K = 4, R = 5, T = 0, seq = 0;
    std::vector<float> A, x, c, w, rowc;          // rowc [R][T]: a factor of the row and the token after the convolution (empty: none)
    const float * rowc_data() const { return rowc.empty() ? nullptr : rowc.data(); }
    // inputs that follow each other: a_t = rho a_{t-1} + noise inside a sequence
    problem(std::mt19937 & rng, int sequences, int seq_len, float rho, bool with_rowc = false) {
        std::normal_distribution<float> nd(0, 1);
        seq = seq_len; T = sequences * seq_len;
        if (with_rowc) {                                  // like the derivative of a SiLU: between -0.1 and 1.1, in places near zero
            std::uniform_real_distribution<float> ud(-0.1f, 1.1f);
            rowc.resize(size_t(R) * T);
            for (auto & v : rowc) v = ud(rng);
        }
        A.resize(size_t(T) * n); x.resize(size_t(R) * n); c.resize(T); w.resize(size_t(R) * K);
        for (int t = 0; t < T; ++t) for (int l = 0; l < n; ++l) {
            const float prev = t % seq ? A[size_t(t - 1) * n + l] : 0.0f;
            A[size_t(t) * n + l] = (t % seq ? rho * prev : 0.0f) + std::sqrt(1 - rho * rho) * 0.2f * nd(rng) + (t % seq ? 0.0f : 0.2f * nd(rng));
        }
        for (auto & v : x) v = 0.1f * nd(rng);
        for (int t = 0; t < T; ++t) c[t] = 0.3f + float(t % 11) / 11;
        for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) w[size_t(r) * K + k] = (k == 0 ? 0.7f : 0.3f / k) * (1.0f + 0.4f * nd(rng)) * (r % 2 ? -1.0f : 1.0f);
    }
    // c_t sum_tau w[r][tau] (A_{t - tau} . e_r) of every row and token
    std::vector<double> out(const std::vector<float> & e) const {
        std::vector<double> D(size_t(R) * T);
        for (int r = 0; r < R; ++r) for (int t = 0; t < T; ++t) {
            double d = 0;
            for (int k = 0; k < K && k <= t % seq; ++k) {
                double dot = 0;
                for (int l = 0; l < n; ++l) dot += double(A[size_t(t - k) * n + l]) * e[size_t(r) * n + l];
                d += double(w[size_t(r) * K + k]) * dot;
            }
            D[size_t(r) * T + t] = d * c[t] * (rowc.empty() ? 1.0 : double(rowc[size_t(r) * T + t]));
        }
        return D;
    }
};

// the tail (phase 1 of the engine): rows with tokens beyond the bound t descend on J, with the adjoint of the taps on the gradient; what comes back must be
// what the direct evaluation says (the largest |D| / t and kappa2), and no worse than the start in the number of broken rows
static void tail_test(bool rowc) {
    std::mt19937 rng(21);
    problem P(rng, 4, 256, 0.9f, rowc);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    const void * starts[] = { plain.data() };
    const auto D0 = P.out(error(plain, P.x, qt));
    std::vector<float> target(P.R);
    for (int r = 0; r < P.R; ++r) {                       // a bound a little under the largest start error of each row: every row starts broken
        double m = 0;
        for (int t = 0; t < P.T; ++t) m = std::max(m, std::fabs(D0[size_t(r) * P.T + t]));
        target[r] = float(0.7 * m);
    }
    optiq_taps taps{ P.K, P.w.data(), P.seq, P.rowc_data() };
    optiq_slice sl{};
    sl.A = P.A.data(); sl.T = P.T; sl.n = P.n; sl.nrow = P.R; sl.x = P.x.data(); sl.c = P.c.data(); sl.t = target.data();
    sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1; sl.taps = &taps;
    std::vector<float> row_dmax(P.R);
    sl.row_dmax = row_dmax.data();
    unsetenv("OPTIQ_TAP_GRAM");
    std::vector<uint8_t> q(plain.size());
    optiq_report rep{};
    check(optiq_engine_run(&sl, q.data(), &rep) == 0, "tail with taps failed");
    const auto D = P.out(error(q, P.x, qt));
    double k2 = 0, dmax = 0;
    for (int r = 0; r < P.R; ++r) {
        double peak = 0;
        for (int t = 0; t < P.T; ++t) {
            const double d = D[size_t(r) * P.T + t];
            k2 += d * d / P.T;
            peak = std::max(peak, std::fabs(d) / target[r]);
        }
        dmax = std::max(dmax, peak);
        check(near(row_dmax[r], peak), "the reported row peak differs from the direct evaluation");
    }
    printf("tail with taps%s: broken rows %lld -> %lld, J batches %d, largest |D|/t %.4f (engine %.4f), kappa2 %.6e (engine %.6e)\n",
        rowc ? " and a factor of row and token" : "", (long long) rep.start_broken, (long long) rep.end_broken, rep.j_iters, dmax, rep.dmax, k2, rep.k2);
    check(rep.start_broken > 0, "the bound did not break the start");
    check(rep.end_broken <= rep.start_broken, "the tail made more rows broken");
    check(near(rep.k2, k2) && near(rep.dmax, dmax), "the tail result differs from the direct evaluation of the convolved output");
    optiq_engine_release();
}

static void slice_test(const char * mode, bool rowc = false) {
    std::mt19937 rng(5);
    problem P(rng, 4, 256, 0.9f, rowc);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto plain = quantize(P.x, P.R, P.n, qt);
    const void * starts[] = { plain.data() };
    optiq_taps taps{ P.K, P.w.data(), P.seq, P.rowc_data() };
    optiq_slice sl{};
    sl.A = P.A.data(); sl.T = P.T; sl.n = P.n; sl.nrow = P.R; sl.x = P.x.data(); sl.c = P.c.data();
    sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1; sl.taps = &taps;
    setenv("OPTIQ_TAP_GRAM", mode, 1);
    std::vector<uint8_t> q(plain.size());
    optiq_report rep{};
    check(optiq_engine_run(&sl, q.data(), &rep) == 0, "engine slice with taps failed");
    // the exact quality of what the engine returned, on the CPU
    const auto D = P.out(error(q, P.x, qt));
    const auto D0 = P.out(error(plain, P.x, qt));
    double k2 = 0, k20 = 0;
    for (size_t i = 0; i < D.size(); ++i) { k2 += D[i] * D[i] / P.T; k20 += D0[i] * D0[i] / P.T; }
    printf("taps %-4s%s: kappa2 start %.6e -> %.6e (engine %.6e)\n", mode, rowc ? " + row factor" : "", k20, k2, rep.k2);
    check(near(rep.k2, k2), "kappa2 of the engine differs from the direct evaluation of the convolved output");
    check(k2 <= k20 * (1 + 1e-6), "the search made the output error worse than the start");
    optiq_engine_release();
}

static void group_test(bool rowc, ggml_type qt = GGML_TYPE_Q4_K, int format = OQ_Q4_K, bool streamed_exact = false) {
    std::mt19937 rng(9);
    // At 256 channels a 1 MiB tile holds 1024 tokens, inside the last sequence here.
    problem P(rng, 4, streamed_exact ? 300 : 256, 0.9f, rowc);
    // two members of one group (two steps of one channel): the same inputs and own taps, the second as the rest of the first
    std::normal_distribution<float> nd(0, 0.1f);
    std::vector<float> x2(P.x.size()), w2(P.w.size());
    for (auto & v : x2) v = nd(rng);
    for (size_t i = 0; i < w2.size(); ++i) w2[i] = 0.5f * P.w[(i + 3) % w2.size()];
    auto q2 = quantize(x2, P.R, P.n, qt);
    const auto e2 = error(q2, x2, qt);
    auto plain = quantize(P.x, P.R, P.n, qt);
    const void * starts[] = { plain.data() };
    optiq_taps taps{ P.K, P.w.data(), P.seq, P.rowc_data() }, taps2{ P.K, w2.data(), P.seq, P.rowc_data() };
    std::vector<float> target(P.R, streamed_exact ? 0.002f : 0.05f);
    std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, P.R, P.T), optiq_group_free);
    check(bool(g), "group allocation failed");
    check(optiq_group_add_source_taps(g.get(), P.A.data(), nullptr, nullptr, P.T, P.n, e2.data(), P.R, P.c.data(), 1.0f, &taps2, nullptr, nullptr, 0) == 0, "the second member failed");
    const auto e = error(plain, P.x, qt);
    check(optiq_group_add_source_taps(g.get(), P.A.data(), nullptr, nullptr, P.T, P.n, e.data(), P.R, P.c.data(), 1.0f, &taps, nullptr, nullptr, 0) == 0, "the first member failed");
    std::vector<int32_t> tok(P.T);
    for (int t = 0; t < P.T; ++t) tok[t] = t;
    optiq_slice sl{};
    sl.group = g.get(); sl.tok = tok.data(); sl.A = P.A.data(); sl.T = P.T; sl.n = P.n; sl.nrow = P.R; sl.x = P.x.data(); sl.c = P.c.data(); sl.t = target.data();
    sl.type = format; sl.starts = starts; sl.n_starts = 1; sl.taps = &taps;
    unsetenv("OPTIQ_TAP_GRAM");
    if (streamed_exact) {
        setenv("OPTIQ_STREAM", "1", 1);
        setenv("OPTIQ_TILE_MB", "1", 1);
        setenv("OPTIQ_J_EXACT", "1", 1);
    }
    std::vector<uint8_t> q(plain.size());
    optiq_report rep{};
    check(optiq_engine_run(&sl, q.data(), &rep) == 0, "group member with taps failed");
    if (streamed_exact) {
        check(rep.j_iters > 0, "streamed IQ tap test did not exercise phase J");
        unsetenv("OPTIQ_STREAM");
        unsetenv("OPTIQ_TILE_MB");
        unsetenv("OPTIQ_J_EXACT");
    }
    // the group now holds the first member's new error and the second one's: its energy against the CPU
    const auto D1 = P.out(error(q, P.x, qt));
    problem P2 = P; P2.w = w2;
    const auto D2 = P2.out(e2);
    std::vector<double> s2(P.R), mx(P.R);
    check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "group statistics failed");
    for (int r = 0; r < P.R; ++r) {
        double sum = 0, mxv = 0;
        for (int t = 0; t < P.T; ++t) { const double d = D1[size_t(r) * P.T + t] + D2[size_t(r) * P.T + t]; sum += d * d; mxv = std::max(mxv, std::fabs(d)); }
        check(near(s2[r], sum, 2e-3) && near(mx[r], mxv, 2e-3), "the group after the member differs from the direct evaluation of the two convolved members");
    }
    printf("%s group with taps%s: energy and maximum match direct evaluation on %d rows\n",
           ggml_type_name(qt), rowc ? " and a factor of row and token" : "", P.R);
    optiq_engine_release();
}

// the first tokens of the sequences: a member added as its whole start (the quantized rows) holds, on those tokens, only its error (start - original weights)
static void first_test() {
    std::mt19937 rng(13);
    problem P(rng, 4, 256, 0.9f, true);
    const ggml_type qt = GGML_TYPE_Q4_K;
    auto q = quantize(P.x, P.R, P.n, qt);
    std::vector<float> deq(P.x.size());
    ggml_get_type_traits(qt)->to_float(q.data(), deq.data(), int64_t(deq.size()));
    std::vector<int64_t> first;
    for (int t = 0; t < P.T; t += P.seq) first.push_back(t);
    optiq_taps taps{ P.K, P.w.data(), P.seq, P.rowc_data() };
    std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, P.R, P.T), optiq_group_free);
    check(bool(g), "group allocation failed");
    check(optiq_group_add_source_taps(g.get(), P.A.data(), nullptr, nullptr, P.T, P.n, deq.data(), P.R, P.c.data(), 1.0f, &taps,
                                      P.x.data(), first.data(), int64_t(first.size())) == 0, "the member with first rows failed");
    const auto Dq = P.out(deq), De = P.out(error(q, P.x, qt));
    std::vector<double> s2(P.R), mx(P.R);
    check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "group statistics failed");
    for (int r = 0; r < P.R; ++r) {
        double sum = 0;
        for (int t = 0; t < P.T; ++t) { const double d = (t % P.seq == 0 ? De : Dq)[size_t(r) * P.T + t]; sum += d * d; }
        check(near(s2[r], sum, 2e-3), "the first tokens of a member with taps do not hold only its error");
    }
    puts("first tokens with taps: the member holds its error on them and its output on the others, as the direct evaluation");
    optiq_engine_release();
}

static void paired_reference_test() {
    std::mt19937 rng(17);
    problem quant(rng, 4, 320, 0.9f, true);
    problem vanilla = quant;
    std::vector<uint16_t> aq(quant.A.size()), ad(quant.A.size());
    for (size_t i = 0; i < aq.size(); ++i) {
        aq[i] = ggml_fp32_to_bf16(quant.A[i]).bits;
        ad[i] = ggml_fp32_to_bf16(float(int(i % 7) - 3) / 64).bits;
        quant.A[i] = ggml_bf16_to_fp32({aq[i]});
        vanilla.A[i] = quant.A[i] - ggml_bf16_to_fp32({ad[i]});
    }
    for (int t = 0; t < quant.T; ++t) vanilla.c[t] *= 1.0f + float(t % 5) / 16;
    for (size_t i = 0; i < vanilla.rowc.size(); ++i) vanilla.rowc[i] -= float(i % 3) / 32;

    std::vector<int64_t> first;
    for (int t = 0; t < quant.T; t += quant.seq) first.push_back(t);
    const optiq_taps qt{ quant.K, quant.w.data(), quant.seq, quant.rowc.data() };
    const optiq_taps vt{ vanilla.K, vanilla.w.data(), vanilla.seq, vanilla.rowc.data() };
    const auto q = quantize(quant.x, quant.R, quant.n, GGML_TYPE_Q4_K);
    std::vector<float> deq(quant.x.size());
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.data(), deq.data(), int64_t(deq.size()));
    const auto Dq = quant.out(deq), Dv = vanilla.out(vanilla.x);
    const auto De = quant.out(error(q, quant.x, GGML_TYPE_Q4_K));

    // A 1 MiB tile ends inside a sequence, so the vanilla projection must also carry across tiles.
    const char * tile_env = getenv("OPTIQ_TILE_MB");
    const std::string old_tile = tile_env ? tile_env : "";
    const bool had_tile = tile_env != nullptr;
    setenv("OPTIQ_TILE_MB", "1", 1);
    std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, quant.R, quant.T), optiq_group_free);
    check(bool(g), "paired reference group allocation failed");
    check(optiq_group_subtract_reference_taps(g.get(), nullptr, aq.data(), ad.data(), quant.T, quant.n,
              quant.x.data(), quant.R, vanilla.c.data(), &vt) == 0, "paired vanilla projection failed");
    std::vector<double> s2(quant.R), mx(quant.R);
    check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "vanilla signal statistics failed");
    for (int r = 0; r < quant.R; ++r) {
        double energy = 0;
        for (int t = 0; t < quant.T; ++t) {
            const double v = Dv[size_t(r) * quant.T + t];
            energy += v * v;
        }
        check(near(s2[r], energy), "paired vanilla signal differs from direct evaluation");
    }
    check(optiq_group_clear_first(g.get(), quant.seq) == 0, "clearing the first tokens failed");
    check(optiq_group_add_source_taps(g.get(), nullptr, nullptr, aq.data(), quant.T, quant.n, deq.data(), quant.R,
              quant.c.data(), 1.0f, &qt, quant.x.data(), first.data(), int64_t(first.size())) == 0, "adding the quantized start failed");
    check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "paired reference group statistics failed");
    for (int r = 0; r < quant.R; ++r) {
        double energy = 0, max_abs = 0;
        for (int t = 0; t < quant.T; ++t) {
            const size_t i = size_t(r) * quant.T + t;
            const double d = t % quant.seq == 0 ? De[i] : Dq[i] - Dv[i];
            energy += d * d;
            max_abs = std::max(max_abs, std::fabs(d));
        }
        check(near(s2[r], energy) && near(mx[r], max_abs), "paired reference pull differs from direct evaluation");
    }
    if (had_tile) setenv("OPTIQ_TILE_MB", old_tile.c_str(), 1); else unsetenv("OPTIQ_TILE_MB");
    optiq_engine_release();
}

extern "C" int optiq_tap_adjoint_check(const float * x, const float * y, const float * w, int K, int64_t T, int64_t seq, double * lhs, double * rhs);

// the taps kernels: <F x, y> = <x, F' y> for random vectors, one sequence and several, any K
static void adjoint_test() {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0, 1);
    for (int K : { 1, 2, 4, 8 }) for (int64_t seq : { int64_t(0), int64_t(256), int64_t(100) }) {
        const int64_t T = seq ? seq * 5 : 1500;
        std::vector<float> x(T), y(T), w(K);
        for (auto & v : x) v = nd(rng);
        for (auto & v : y) v = nd(rng);
        for (auto & v : w) v = nd(rng);
        double a = 0, b = 0;
        check(optiq_tap_adjoint_check(x.data(), y.data(), w.data(), K, T, seq, &a, &b) == 0, "adjoint check failed to run");
        printf("adjoint K=%d seq=%lld: <Fx,y> %.6e, <x,F'y> %.6e\n", K, (long long) seq, a, b);
        check(near(a, b, 1e-4, 1e-4), "the adjoint of the taps is not the adjoint");
    }
}

static int run() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { puts("no CUDA device: skipped"); return 0; }
    adjoint_test();
    for (const char * m : { "full", "lag" }) { slice_test(m); slice_test(m, true); }
    for (bool rowc : { false, true }) { tail_test(rowc); group_test(rowc); }
    for (const auto & format : {std::pair{GGML_TYPE_IQ2_XXS, OQ_IQ2_XXS}, std::pair{GGML_TYPE_IQ2_XS, OQ_IQ2_XS},
                                std::pair{GGML_TYPE_IQ2_S, OQ_IQ2_S}, std::pair{GGML_TYPE_IQ3_XXS, OQ_IQ3_XXS},
                                std::pair{GGML_TYPE_IQ3_S, OQ_IQ3_S}, std::pair{GGML_TYPE_IQ4_NL, OQ_IQ4_NL},
                                std::pair{GGML_TYPE_IQ4_XS, OQ_IQ4_XS}, std::pair{GGML_TYPE_MXFP4, OQ_MXFP4}}) {
        group_test(true, format.first, format.second);
    }
    group_test(true, GGML_TYPE_IQ2_XS, OQ_IQ2_XS, true);
    first_test();
    paired_reference_test();
    puts("engine tap test passed");
    return 0;
}

int main() {
    try { return run(); }
    catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
