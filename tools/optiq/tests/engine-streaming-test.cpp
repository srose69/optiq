// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-engine.h"
#include "../stage/format/optiq-fmt.h"
#include "../stage/memory/optiq-storage.h"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
#ifdef _WIN32
#undef near
#endif
static bool near(double a, double b, double rel = 2e-4, double abs = 2e-7) {
    return std::fabs(a - b) <= abs + rel * std::max(std::fabs(a), std::fabs(b));
}
static std::vector<uint8_t> quantize(const std::vector<float> & x, int R, int n, ggml_type qt, const float * imatrix = nullptr) {
    ggml_quantize_init(qt);
    std::vector<uint8_t> q(ggml_row_size(qt, n) * R);
    ggml_quantize_chunk(qt, x.data(), q.data(), 0, R, n, imatrix);
    return q;
}
static std::vector<float> error(const std::vector<uint8_t> & q, const std::vector<float> & x, ggml_type qt) {
    std::vector<float> e(x.size());
    ggml_get_type_traits(qt)->to_float(q.data(), e.data(), int64_t(e.size()));
    for (size_t i = 0; i < e.size(); ++i) e[i] -= x[i];
    return e;
}

static void gemm_test(std::mt19937 & rng) {
    const int n = 33, R = 5, T = 30000;                            // the sample set is larger than the pinned slots: it is what gets evicted
    std::normal_distribution<float> normal(0, 0.2f);
    // fill the budget up to the room the pinned slots of the streamed path need (two tiles of OPTIQ_TILE_MB plus the
    // widened tile): the sample set then cannot stay in RAM and is evicted to a scratch file, which the streamed path
    // reads tile by tile while the pinned slots take what the fillers left
    std::vector<optiq_buffer<float>> fillers;
    // the pinned slots of the streamed path (two 1 MiB tiles and the widened tile) must still fit after the fill: the
    // budget is filled up to that room, and the sample set, larger than the room, is what goes to the file
    const size_t pinned_room = size_t(3) << 20;
    while (optiq_storage_detail::ram_limit() - optiq_storage_detail::ram_used().load() > pinned_room) {
        optiq_buffer<float> f(size_t(1) << 18, 1.0f);               // 1 MiB
        check(!f.file_backed(), "a filler went to a file before the budget was full");
        fillers.push_back(std::move(f));
    }
    printf("gemm_test: fillers %zu, used %zu MiB of %zu MiB, sample set %zu MiB\n", fillers.size(), optiq_storage_detail::ram_used().load() >> 20,
           optiq_storage_detail::ram_limit() >> 20, size_t(T) * n * sizeof(float) >> 20);
    optiq_buffer<float> A(size_t(T) * n);
    check(A.file_backed(), "the sample set should be file backed once the budget is full");
    std::vector<float> E(R * n), c(T), D(size_t(R) * T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : E) v = normal(rng);
    for (auto & v : c) v = normal(rng);
    check(optiq_gemm_D(A.data(), T, n, E.data(), R, c.data(), D.data(), 0) == 0, "streamed GEMM failed");
    double worst = 0;
    for (int r = 0; r < R; ++r) for (int t = 0; t < T; ++t) {
        double d = 0; for (int k = 0; k < n; ++k) d += double(A[size_t(t) * n + k]) * E[r * n + k];
        worst = std::max(worst, std::fabs(D[size_t(r) * T + t] - d * c[t]));
    }
    check(worst < 2e-6, "streamed GEMM differs from CPU reference");
    for (const auto & f : fillers) check(!f.file_backed() && f[123] == 1.0f, "an earlier RAM buffer was disturbed by the eviction");
    printf("GEMM: nonaligned width, three tiles, partial last tile, weights; sample set evicted to a file at a full budget; max error %.3g\n", worst);
}

// J measures local error on Aq against RMS(c W Av): changing Aq must not rescale
// the reference bound when Ad = Aq - Av reconstructs the same vanilla input.
static void pull_threshold_test() {
    std::mt19937 rng(8421);
    const int n = 256, R = 4, T = 1301;
    std::normal_distribution<float> normal(0, 0.15f);
    std::vector<float> base(size_t(T) * n), A(base.size()), x(R * n), start_x(R * n), c(T);
    std::vector<uint16_t> Ad(base.size());
    for (auto & v : base) v = float(int(rng() % 33) - 16) / 32; // dyadic values: every scaled delta is exactly bf16
    for (auto & v : x) v = normal(rng);
    for (int r = 0; r < R; ++r) for (int k = 0; k < n; ++k) start_x[r * n + k] = x[r * n + k] * (1.15f + 0.1f * r);
    for (int t = 0; t < T; ++t) c[t] = 0.5f + float(t % 11) / 16;
    const auto start = quantize(start_x, R, n, GGML_TYPE_Q4_K);
    const auto initial_error = error(start, x, GGML_TYPE_Q4_K);
    const void * starts[] = {start.data()};
    std::vector<double> sigma(R), initial_max(R);
    for (int r = 0; r < R; ++r) {
        double sum2 = 0, mx = 0;
        for (int t = 0; t < T; ++t) {
            double y = 0, d = 0;
            for (int k = 0; k < n; ++k) {
                y += double(base[size_t(t) * n + k]) * x[r * n + k];
                d += double(base[size_t(t) * n + k]) * initial_error[r * n + k];
            }
            y *= c[t]; sum2 += y * y; mx = std::max(mx, std::fabs(d * c[t]));
        }
        sigma[r] = std::sqrt(sum2 / T);
        initial_max[r] = mx;
    }
    setenv("OPTIQ_SHRINK", "never", 1);
    for (int mode : {0, 1}) for (float alpha : {0.5f, 1.0f, 1.5f, 2.0f}) {
        setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
        for (size_t i = 0; i < A.size(); ++i) {
            A[i] = alpha * base[i];
            const float delta = (alpha - 1) * base[i];
            uint32_t bits; std::memcpy(&bits, &delta, sizeof(bits)); Ad[i] = uint16_t(bits >> 16);
        }
        optiq_slice sl{};
        sl.A = A.data(); sl.Ad = Ad.data(); sl.T = T; sl.n = n; sl.nrow = R;
        sl.x = x.data(); sl.c = c.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        std::vector<uint8_t> q(start.size()); optiq_report report{};
        check(optiq_engine_run(&sl, q.data(), &report) == 0, "pull threshold run failed");
        int64_t expected_start_broken = 0;
        for (int r = 0; r < R; ++r) expected_start_broken += alpha * initial_max[r] > sigma[r];
        check(report.start_broken == expected_start_broken, "initial local errors were not compared with the vanilla RMS under input scaling");
        const auto e = error(q, x, GGML_TYPE_Q4_K);
        double dmax = 0; int64_t broken = 0;
        for (int r = 0; r < R; ++r) {
            double mx = 0;
            for (int t = 0; t < T; ++t) {
                double d = 0;
                for (int k = 0; k < n; ++k) d += double(A[size_t(t) * n + k]) * e[r * n + k];
                mx = std::max(mx, std::fabs(d * c[t]));
            }
            dmax = std::max(dmax, mx / sigma[r]);
            broken += mx > sigma[r];
        }
        check(near(report.dmax, dmax), "pull tail ratio differs from local error / vanilla RMS on CPU");
        check(report.end_broken == broken, "pull final broken-row count differs from the vanilla-bound CPU reference");
        optiq_engine_release(); optiq_engine_trim();
    }
    puts("pull J: fixed vanilla RMS and local errors agree with CPU at input scales 0.5/1/1.5/2, resident and streamed");
}

// Fixed starts isolate the target geometry: no candidate can move, and the CPU
// reference independently constructs the projected, clipped pull on complete heads.
static void ray_pull_test(int head = 2, bool partial = false, int ngroups = 2, bool clipped = false) {
    const int n = 256, R = ngroups * head, T = 1301;
    std::vector<float> weights(R * n, 0), x, A(size_t(T) * n, 0), delta(A.size(), 0), sigma(R);
    for (int r = 0; r < R; ++r) weights[r * n + r] = 1;
    const auto start = quantize(weights, R, n, GGML_TYPE_Q4_K);
    x.resize(R * n); ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(start.data(), x.data(), x.size());
    std::vector<uint16_t> Ad(A.size());
    std::vector<float> coeff(T);
    std::vector<uint8_t> first(T);
    for (int t = 0; t < T; ++t) { coeff[t] = t % 2 ? 0.5f : 1.f; first[t] = t % 127 == 0; }
    const uint8_t groups[] = {1, 0}; // query is normalized, gate/V keeps the original target
    setenv("OPTIQ_MAXMOVES", "0", 1); setenv("OPTIQ_SHRINK", "never", 1);
    for (bool radial_only : {true, false}) {
        for (int t = 0; t < T; ++t) for (int r = 0; r < R; ++r) {
            float q = 110, v = 100;
            if (!radial_only) switch ((t + r / head) % 4) {
                case 0: q = r % head ? 99 : 101; break;
                case 1: q = 1; v = -1; break;                 // nonpositive correlation: original target
                case 2: q = 0.125f; v = 0; break;            // zero norm: original target
                default: break;
            }
            if (clipped && !radial_only) {
                const float offsets[] = {4, 1, -1, -4};
                q = 100 + offsets[r % 4]; v = 100;
            }
            A[size_t(t) * n + r] = q;
            delta[size_t(t) * n + r] = q - v;
        }
        for (size_t i = 0; i < Ad.size(); ++i) {
            uint32_t bits; std::memcpy(&bits, &delta[i], 4); Ad[i] = uint16_t(bits >> 16);
            bits = uint32_t(Ad[i]) << 16; std::memcpy(&delta[i], &bits, 4);
        }
        std::vector<double> q0(R * T), u(R * T), sums(R);
        for (int r = 0; r < R; ++r) for (int t = 0; t < T; ++t) {
            double q = 0, d = 0;
            for (int k = 0; k < n; ++k) { q += double(A[size_t(t) * n + k]) * x[r * n + k]; d += double(delta[size_t(t) * n + k]) * x[r * n + k]; }
            q0[r * T + t] = q; u[r * T + t] = d; sums[r] += (q - d) * (q - d);
        }
        for (int r = 0; r < R; ++r) sigma[r] = std::sqrt(sums[r] / T);
        if (clipped) {
            const float bounds[] = {3, 2, 2, 10};
            for (int r = 0; r < R; ++r) sigma[r] = bounds[r % 4];
        }
        double expected = 0;
        bool repeated = false, removed = false;
        for (int h = 0; h < R; h += head) for (int t = 0; t < T; ++t) {
            std::vector<uint8_t> keep(head, !(clipped && first[t]));
            double alpha = 1;
            const float c = clipped ? coeff[t] : 1.f;
            for (int pass = 0; pass <= head; ++pass) {
                double dot = 0, norm = 0;
                for (int k = 0; k < head; ++k) if (keep[k]) {
                    const int r = h + k;
                    const double q = q0[r * T + t], v = q - u[r * T + t]; dot += q * v; norm += v * v;
                }
                alpha = (!partial || groups[h / head]) && norm > head * 1e-6 && dot > 0 ? dot / norm : 1;
                bool changed = false;
                for (int k = 0; k < head; ++k) if (keep[k]) {
                    const int r = h + k;
                    const double target = c * (q0[r * T + t] - alpha * (q0[r * T + t] - u[r * T + t]));
                    if (std::fabs(target) > sigma[r]) { keep[k] = 0; changed = true; removed = true; repeated |= pass > 0; }
                }
                if (!changed) break;
            }
            double radial = 0;
            for (int r = h; r < h + head; ++r) {
                const double v = q0[r * T + t] - u[r * T + t];
                const double target = keep[r - h] ? c * (q0[r * T + t] - alpha * v) : 0;
                radial += v * target;
                expected += target * target / T;
            }
            if (clipped) check(std::fabs(radial) < 1e-5, "masked CPU target is not orthogonal to the reference");
        }
        if (clipped && !radial_only) check(removed && repeated, "ray test failed to exercise iterative clipping");
        for (int mode : {0, 1}) for (bool sharded : {false, true}) {
            setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
            if (mode && head == 128) setenv("OPTIQ_VRAM_MB", "44", 1); // row capacity is smaller than a head
            else unsetenv("OPTIQ_VRAM_MB");
            double k2 = 0;
            for (int r0 = 0; r0 < R; r0 += sharded ? head : R) {
                const int rows = sharded ? head : R;
                const void * part_start[] = {start.data() + ggml_row_size(GGML_TYPE_Q4_K, n) * r0};
                optiq_slice sl{}; sl.A = A.data(); sl.Ad = Ad.data(); sl.T = T; sl.n = n; sl.nrow = rows;
                sl.x = x.data() + r0 * n; sl.starts = part_start; sl.n_starts = 1; sl.type = OQ_Q4_K;
                sl.pull_head = head; sl.pull_rms_eps = 1e-6f;
                sl.pull_groups = partial ? groups + r0 / head : nullptr;
                if (clipped) { sl.t = sigma.data() + r0; sl.c = coeff.data(); sl.first = first.data(); }
                std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_K, n) * rows); optiq_report report{};
                check(optiq_engine_run(&sl, q.data(), &report) == 0, "ray pull run failed");
                check(std::equal(q.begin(), q.end(), (const uint8_t *) part_start[0]), "fixed-start ray test moved a weight");
                check(report.start_broken == 0 && report.end_broken == 0, "ray pull changed the local tail criterion");
                k2 += report.k2; optiq_engine_release(); optiq_engine_trim();
            }
            check(near(k2, expected, 2e-4, 2e-7), "ray pull differs from CPU projected/clipped target");
            if (radial_only && !partial) check(k2 < 1e-7, "radial upstream drift was not removed");
            if (radial_only && partial) check(k2 > 1, "unnormalized gate/V incorrectly lost its radial pull");
        }
    }
    unsetenv("OPTIQ_MAXMOVES"); unsetenv("OPTIQ_VRAM_MB");
    printf("ray pull head=%d masked=%d: radial invariance, angular target, fallback, complete-head shards, resident/streamed CPU reference OK\n", head, partial);
}

// BOS exclusion must retain the full vanilla statistics and then fit quantization alone
// at sequence starts, with sparse routing and tile boundaries handled in member-local coordinates.
static void group_bos_test() {
    std::mt19937 rng(1741);
    const int n = 33, R = 5, T = 19871, seq = 512;
    std::normal_distribution<float> normal(0, 0.2f);
    std::vector<float> A(size_t(T) * n), W(R * n), Q(R * n), c(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : W) v = normal(rng);
    for (auto & v : Q) v = normal(rng);
    for (auto & v : c) v = normal(rng);
    for (bool routed : {false, true}) for (bool weighted : {false, true}) {
        const int TA = routed ? 30011 : T;
        std::vector<int32_t> tok(T), btok;
        std::vector<int64_t> first;
        std::vector<float> BA, bc;
        for (int t = 0; t < T; ++t) {
            tok[t] = routed ? (t * 7) % TA : t;
            if (tok[t] % seq == 0) {
                first.push_back(t); btok.push_back(tok[t]); bc.push_back(c[t]);
                BA.insert(BA.end(), A.begin() + size_t(t) * n, A.begin() + size_t(t + 1) * n);
            }
        }
        const float * coeff = weighted ? c.data() : nullptr;
        const int32_t * tokens = routed ? tok.data() : nullptr;
        auto make_group = [&]() {
            return std::unique_ptr<optiq_group, decltype(&optiq_group_free)>(optiq_group_create(0, R, TA), optiq_group_free);
        };
        auto g = make_group(), legacy = make_group();
        check(bool(g) && bool(legacy), "BOS group allocation failed");
        check(optiq_group_add(g.get(), A.data(), T, n, W.data(), R, coeff, tokens, -1) == 0, "BOS vanilla init failed");
        check(optiq_group_clear_first(g.get(), seq) == 0, "BOS clear failed");
        check(optiq_group_add_start(g.get(), A.data(), T, n, Q.data(), R, coeff, tokens, W.data(), first.data(), first.size()) == 0, "BOS fused init failed");
        check(optiq_group_add(legacy.get(), A.data(), T, n, W.data(), R, coeff, tokens, -1) == 0, "BOS legacy vanilla failed");
        check(optiq_group_add(legacy.get(), BA.data(), first.size(), n, W.data(), R, weighted ? bc.data() : nullptr, btok.data(), 1) == 0, "BOS legacy exclusion failed");
        check(optiq_group_add(legacy.get(), A.data(), T, n, Q.data(), R, coeff, tokens, 1) == 0, "BOS legacy quantized failed");
        check(optiq_group_add(legacy.get(), BA.data(), first.size(), n, W.data(), R, weighted ? bc.data() : nullptr, btok.data(), -1) == 0, "BOS legacy correction failed");
        std::vector<double> sum(R), mx(R), oldsum(R), oldmx(R);
        check(optiq_group_row_stats(g.get(), sum.data(), mx.data()) == 0, "BOS stats failed");
        check(optiq_group_row_stats(legacy.get(), oldsum.data(), oldmx.data()) == 0, "BOS legacy stats failed");
        for (int r = 0; r < R; ++r) {
            double s2 = 0, maxabs = 0;
            for (int t = 0; t < T; ++t) {
                double value = 0;
                for (int k = 0; k < n; ++k) value += double(A[size_t(t) * n + k]) * (double(Q[r * n + k]) - W[r * n + k]);
                if (weighted) value *= c[t];
                s2 += value * value; maxabs = std::max(maxabs, std::fabs(value));
            }
            check(near(sum[r], s2) && near(mx[r], maxabs), "BOS result differs from CPU reference");
            check(near(sum[r], oldsum[r]) && near(mx[r], oldmx[r]), "BOS result differs from separate correction");
        }
    }
    puts("BOS: sparse and identity routing, optional weights, multiple tiles, CPU and legacy references OK");
}

static void slice_test(std::mt19937 & rng, int n, int T, ggml_type qt, int oq, bool broken, bool shrink, int R = 4, bool limited = false) {
    std::normal_distribution<float> normal(0, 0.15f);
    optiq_buffer<float> A(size_t(T) * n);
    std::vector<float> x(R * n), c(T), target(R, broken ? 0.008f : 1.0f);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (int t = 0; t < T; ++t) c[t] = 0.25f + float(t % 13) / 13;
    auto plain = quantize(x, R, n, qt);
    const void * starts[] = {plain.data(), plain.data()};
    optiq_slice sl{};
    sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.c = c.data();
    sl.type = oq; sl.starts = starts; sl.n_starts = 2; sl.share_id = 71;
    sl.t = broken ? target.data() : nullptr;
    std::vector<uint8_t> q[2]; optiq_report report[2]{};
    setenv("OPTIQ_SHRINK", shrink ? "always" : "never", 1);
    for (int mode = 0; mode < 2; ++mode) {
        setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
        if (mode && limited) setenv("OPTIQ_VRAM_MB", "40", 1);
        else unsetenv("OPTIQ_VRAM_MB");
        q[mode].resize(plain.size());
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "engine slice failed");
        // Same source ID deliberately exercises the persistent Gram / A cache.
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "cached engine slice failed");
        const auto e = error(q[mode], x, qt);
        double k2 = 0, dmax = 0;
        for (int r = 0; r < R; ++r) {
            double y2 = 0, maxerr = 0;
            for (int t = 0; t < T; ++t) {
                double d = 0, y = 0;
                for (int k = 0; k < n; ++k) {
                    const double a = A[size_t(t) * n + k];
                    d += a * e[r * n + k]; y += a * x[r * n + k];
                }
                d *= c[t]; y *= c[t]; k2 += d * d / T; y2 += y * y / T;
                maxerr = std::max(maxerr, std::fabs(d));
            }
            dmax = std::max(dmax, maxerr / (broken ? target[r] : std::sqrt(y2)));
        }
        check(near(report[mode].k2, k2), "kappa2 differs from independent full-sample CPU reference");
        check(near(report[mode].dmax, dmax), "tail maximum differs from full-sample CPU reference");
        optiq_engine_release(); optiq_engine_trim();
    }
    unsetenv("OPTIQ_VRAM_MB");
    size_t differing = 0; for (size_t i = 0; i < q[0].size(); ++i) differing += q[0][i] != q[1][i];
    printf("slice n=%d T=%d type=%s broken=%d shrink=%d: k2 %.9g / %.9g, max %.6g / %.6g, byte differences %zu\n",
           n, T, ggml_type_name(qt), broken, shrink, report[0].k2, report[1].k2, report[0].dmax, report[1].dmax, differing);
    check(report[0].end_broken == report[1].end_broken, "streaming changed broken-row count");
    check(near(report[0].k2, report[1].k2, 0.01), "streaming changed reconstruction quality");
    check(near(report[0].dmax, report[1].dmax, 0.02), "streaming changed tail quality");
}

static void group_test(std::mt19937 & rng) {
    const int n = 256, R = 4, T = 1397, TA = 2309;
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> A(size_t(T) * n), x(R * n), c(T), restA(size_t(TA) * n), restE(R * n), target(R, 0.01f);
    std::vector<int32_t> tok(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (auto & v : restA) v = normal(rng);
    for (auto & v : restE) v = normal(rng) * 0.01f;
    for (int t = 0; t < T; ++t) { c[t] = 0.1f + float(t % 7) / 7; tok[t] = (t * 17) % TA; }
    auto plain = quantize(x, R, n, GGML_TYPE_Q4_K);
    auto e = error(plain, x, GGML_TYPE_Q4_K);
    const void * starts[] = {plain.data()};
    optiq_report reports[3]{};
    // modes 0 and 1: the exact output on every step, resident and streamed; mode 2: the folded local search of a group member (no OPTIQ_STREAM), whose
    // result is only kept when the exact output of the whole group says it is better
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 2) { unsetenv("OPTIQ_STREAM"); setenv("OPTIQ_FOLDED_MIN", "1", 1); setenv("OPTIQ_FOLDED_GROUP", "1", 1); }
        else { setenv("OPTIQ_STREAM", mode ? "1" : "0", 1); unsetenv("OPTIQ_FOLDED_MIN"); unsetenv("OPTIQ_FOLDED_GROUP"); }
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, R, TA), optiq_group_free);
        check(bool(g), "group allocation failed");
        check(optiq_group_add(g.get(), restA.data(), TA, n, restE.data(), R, nullptr, nullptr, 1) == 0, "group rest init failed");
        check(optiq_group_add(g.get(), A.data(), T, n, e.data(), R, c.data(), tok.data(), 1) == 0, "group routed init failed");
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = tok.data(); sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R;
        sl.x = x.data(); sl.c = c.data(); sl.t = target.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        std::vector<uint8_t> q(plain.size());
        check(optiq_engine_run(&sl, q.data(), &reports[mode]) == 0, "group optimization failed");
        const auto err = error(q, x, GGML_TYPE_Q4_K);
        double k2 = 0, maxratio = 0;
        for (int r = 0; r < R; ++r) {
            std::vector<double> expected(TA);
            for (int t = 0; t < TA; ++t) for (int k = 0; k < n; ++k)
                expected[t] += double(restA[size_t(t) * n + k]) * restE[r * n + k];
            for (int t = 0; t < T; ++t) for (int k = 0; k < n; ++k)
                expected[tok[t]] += double(A[size_t(t) * n + k]) * err[r * n + k] * c[t];
            for (double d : expected) { k2 += d * d / TA; maxratio = std::max(maxratio, std::fabs(d) / target[r]); }
        }
        check(near(reports[mode].k2, k2), "group full-output error differs from CPU reference");
        check(near(reports[mode].dmax, maxratio), "group full-output tail differs from CPU reference");
        std::vector<double> s2(R), mx(R);
        check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "group final stats failed");
        double actual = 0; for (double v : s2) actual += v / TA;
        check(near(actual, k2), "group buffer was not restored correctly");
    }
    check(reports[0].end_broken == reports[1].end_broken, "streaming changed group broken rows");
    check(near(reports[0].k2, reports[1].k2, 0.01), "streaming changed group quality");
    unsetenv("OPTIQ_FOLDED_MIN"); unsetenv("OPTIQ_FOLDED_GROUP");
    check(reports[2].k2 <= reports[0].k2 * 1.25, "the folded search of a group member is much worse than the exact one");
    printf("group: noncontiguous routing, missing tokens, fixed rest and group restoration OK; k2 %.9g / %.9g, folded %.9g\n", reports[0].k2, reports[1].k2, reports[2].k2);
}

// A group with a pull (optiq-engine.h): the tail (J, the broken rows, dmax) is the one of the error of the rounding alone, kappa2 the energy of that error and the
// pull clipped at t, against the CPU. The pull is made in the buffer (every token reads one channel of bf16 weights: exact), and the engine gets the term of the
// member and the constant of its rows (the rest is the other member of the group)
static void group_pull_test(std::mt19937 & rng) {
    const int n = 256, R = 4, T = 1397, TA = 2309;
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> A(size_t(T) * n), x(R * n), c(T), restA(size_t(TA) * n), restE(R * n), target(R, 0.01f);
    std::vector<float> pullA(size_t(TA) * n, 0.0f), pullW(R * n);
    std::vector<int32_t> tok(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (auto & v : restA) v = normal(rng);
    for (auto & v : restE) v = normal(rng) * 0.01f;
    auto bf16 = [](float f) { uint32_t u; memcpy(&u, &f, 4); u &= 0xffff0000u; memcpy(&f, &u, 4); return f; };
    for (auto & v : pullW) v = bf16(normal(rng) * 0.08f);                         // |pull| > t on about a fifth of the tokens: those are not pulled
    for (int t = 0; t < TA; ++t) pullA[size_t(t) * n + t % n] = 1.0f;
    for (int t = 0; t < T; ++t) { c[t] = 0.1f + float(t % 7) / 7; tok[t] = (t * 17) % TA; }
    auto plain = quantize(x, R, n, GGML_TYPE_Q4_K);
    auto e = error(plain, x, GGML_TYPE_Q4_K);
    const void * starts[] = {plain.data()};
    optiq_report reports[3]{};
    int64_t clipped = 0;
    // the clipped pull on the host, and the linear term of the member and the sum of squares of every row it makes
    auto pulled = [&](int r, int t) { const double p = pullW[r * n + t % n]; return std::fabs(p) <= target[r] ? p : 0.0; };
    std::vector<double> v_ref(R * n, 0.0), sq_ref(R, 0.0);
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < TA; ++t) sq_ref[r] += pulled(r, t) * pulled(r, t);
        for (int t = 0; t < T; ++t) for (int k = 0; k < n; ++k) v_ref[r * n + k] += double(c[t]) * A[size_t(t) * n + k] * pulled(r, tok[t]) / TA;
    }
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 2) { unsetenv("OPTIQ_STREAM"); setenv("OPTIQ_FOLDED_MIN", "1", 1); setenv("OPTIQ_FOLDED_GROUP", "1", 1); }
        else { setenv("OPTIQ_STREAM", mode ? "1" : "0", 1); unsetenv("OPTIQ_FOLDED_MIN"); unsetenv("OPTIQ_FOLDED_GROUP"); }
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, R, TA), optiq_group_free);
        check(bool(g), "group allocation failed");
        check(optiq_group_add(g.get(), pullA.data(), TA, n, pullW.data(), R, nullptr, nullptr, 1) == 0, "group pull init failed");
        std::vector<double> pull_sq(R);
        check(optiq_group_clip(g.get(), target.data(), pull_sq.data()) == 0, "group pull clip failed");
        std::vector<float> v(R * n), vrest(R * n);
        check(optiq_group_adjoint_source(g.get(), A.data(), nullptr, nullptr, T, n, c.data(), tok.data(), v.data()) == 0, "group adjoint of the member failed");
        check(optiq_group_adjoint_source(g.get(), restA.data(), nullptr, nullptr, TA, n, nullptr, nullptr, vrest.data()) == 0, "group adjoint of the rest failed");
        for (int r = 0; r < R; ++r) {
            check(near(pull_sq[r], sq_ref[r]), "group clip: the sum of squares of the clipped pull differs from the CPU reference");
            double dv = 0, nv = 0;
            for (int k = 0; k < n; ++k) { dv += (v[r * n + k] - v_ref[r * n + k]) * (v[r * n + k] - v_ref[r * n + k]); nv += v_ref[r * n + k] * v_ref[r * n + k]; }
            check(dv <= 1e-8 * nv, "group adjoint: the linear term of the member differs from the CPU reference");
        }
        check(optiq_group_clear(g.get()) == 0, "group clear failed");
        check(optiq_group_add(g.get(), restA.data(), TA, n, restE.data(), R, nullptr, nullptr, 1) == 0, "group rest init failed");
        check(optiq_group_add(g.get(), A.data(), T, n, e.data(), R, c.data(), tok.data(), 1) == 0, "group routed init failed");
        // the constant of the rows of the member: sum P~^2 + 2 sum_t (the rest) P~, the rest being the other member
        std::vector<double> pull_c(R);
        for (int r = 0; r < R; ++r) {
            double dot = 0;
            for (int k = 0; k < n; ++k) dot += double(restE[r * n + k]) * vrest[r * n + k];
            pull_c[r] = pull_sq[r] + 2.0 * TA * dot;
        }
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = tok.data(); sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R;
        sl.x = x.data(); sl.c = c.data(); sl.t = target.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        sl.pull_v = v.data(); sl.pull_c = pull_c.data();
        std::vector<uint8_t> q(plain.size());
        check(optiq_engine_run(&sl, q.data(), &reports[mode]) == 0, "group optimization with a pull failed");
        const auto err = error(q, x, GGML_TYPE_Q4_K);
        double k2 = 0, maxratio = 0, own = 0;
        int64_t broken = 0;
        clipped = 0;
        for (int r = 0; r < R; ++r) {
            std::vector<double> expected(TA);
            for (int t = 0; t < TA; ++t) for (int k = 0; k < n; ++k)
                expected[t] += double(restA[size_t(t) * n + k]) * restE[r * n + k];
            for (int t = 0; t < T; ++t) for (int k = 0; k < n; ++k)
                expected[tok[t]] += double(A[size_t(t) * n + k]) * err[r * n + k] * c[t];
            double row_max = 0;
            for (int t = 0; t < TA; ++t) {
                const double u = pulled(r, t);
                clipped += u == 0.0 && pullW[r * n + t % n] != 0.0f;
                k2 += (expected[t] + u) * (expected[t] + u) / TA;
                own += expected[t] * expected[t] / TA;
                row_max = std::max(row_max, std::fabs(expected[t]) / target[r]);
            }
            maxratio = std::max(maxratio, row_max);
            broken += row_max > 1;
        }
        check(near(reports[mode].k2, k2), "group kappa2 with the clipped pull differs from the CPU reference");
        check(near(reports[mode].dmax, maxratio), "group tail is not the one of the error of the rounding alone");
        check(reports[mode].end_broken == broken, "group broken rows are not the ones of the error of the rounding alone");
        std::vector<double> s2(R), mx(R);
        check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "group final stats failed");
        double actual = 0; for (double v : s2) actual += v / TA;
        check(near(actual, own), "group stats are not the error of the rounding the group holds");
    }
    unsetenv("OPTIQ_FOLDED_MIN"); unsetenv("OPTIQ_FOLDED_GROUP");
    check(clipped > 0 && clipped < int64_t(R) * TA / 2, "the pull of the test is not clipped on a part of the tokens");
    printf("group pull: tail of the rounding, kappa2 with the clipped pull (%lld of %lld pairs clipped) OK; k2 %.9g / %.9g, folded %.9g\n",
           (long long) clipped, (long long) R * TA, reports[0].k2, reports[1].k2, reports[2].k2);
}

static void group_tail_repair_test() {
    const int n = 32, R = 2, T = 4, TA = 6;
    const int32_t tok[T] = {0, 2, 3, 5};
    const float bounds[R] = {1.5f, 1.5f};
    std::vector<float> A(T * n), fixed_a(TA * n), fixed(R * n), x(R * n);
    for (int t = 0; t < T; ++t) A[t * n] = 1.0f;
    for (int t = 0; t < TA; ++t) fixed_a[t * n + t] = 1.0f;
    // Both rows start with code 2 at coordinate 0 and a scale of 1. Lowering
    // that code fixes row 0 and would also fix row 1, but raises row 1's energy.
    x[1] = x[n + 1] = 127.0f;
    fixed[n + tok[0]] = -0.2f;
    for (int t = 1; t < T; ++t) fixed[n + tok[t]] = -2.2f;
    auto seed_x = x;
    seed_x[0] = seed_x[n] = 2.0f;
    const auto seed = quantize(seed_x, R, n, GGML_TYPE_Q8_0);
    const auto initial = error(seed, x, GGML_TYPE_Q8_0);
    const void * starts[] = {seed.data()};
    std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, R, TA), optiq_group_free);
    check(bool(g), "tail repair group allocation failed");
    check(optiq_group_add(g.get(), fixed_a.data(), TA, n, fixed.data(), R, nullptr, nullptr, 1) == 0, "tail repair rest init failed");
    check(optiq_group_add(g.get(), A.data(), T, n, initial.data(), R, nullptr, tok, 1) == 0, "tail repair member init failed");
    optiq_slice sl{};
    sl.group = g.get(); sl.tok = tok; sl.x = x.data(); sl.nrow = R; sl.n = n; sl.A = A.data(); sl.T = T;
    sl.t = bounds; sl.starts = starts; sl.n_starts = 1; sl.type = OQ_Q8_0; sl.repair_tail = 1;
    std::vector<uint8_t> out(seed.size());
    optiq_report rep{};
    check(optiq_engine_run(&sl, out.data(), &rep) == 0, "group tail repair failed");
    check(rep.start_broken == 2 && rep.end_broken == 1, "tail repair did not fix just the row with an energy-decreasing move");
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, n);
    check(std::memcmp(seed.data() + rb, out.data() + rb, rb) == 0, "tail repair accepted a row with greater energy");
    double sq[R], peak[R];
    check(optiq_group_row_stats(g.get(), sq, peak) == 0, "tail repair group stats failed");
    check(peak[0] <= bounds[0] && peak[1] > bounds[1] && near(rep.k2, (sq[0] + sq[1]) / TA), "tail repair group was not updated");
}

// The knobs of the search that a slice shows: the cap of the block descent (OPTIQ_BD_ITERS), the stall of the tail search (OPTIQ_J_STALL), the sketch of the
// folded search (OPTIQ_FOLD_SKETCH, a switch that "=0" does not switch on), the Hard-Concrete refit of the ternary types (OPTIQ_TQ_HC, 16 steps by default, 0: none; kept only when the exact
// objective of the row improves, and said to do nothing for another type when it is set). A value that is not a number is not 0: the default stays
static void knob_test() {
    const int n = 256, T = 1500, R = 8;
    struct result { optiq_report rep; std::vector<uint8_t> q; };
    auto run_once = [&](ggml_type qt, int oq, float target_t) {
        std::mt19937 g(5);
        std::normal_distribution<float> normal(0, 0.15f);
        std::vector<float> A(size_t(T) * n), x(R * n), c(T), target(R, target_t);
        for (auto & v : A) v = normal(g);
        for (auto & v : x) v = normal(g);
        for (int t = 0; t < T; ++t) c[t] = 0.25f + float(t % 13) / 13;
        auto plain = quantize(x, R, n, qt);
        const void * starts[] = {plain.data()};
        optiq_slice sl{};
        sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.c = c.data(); sl.t = target.data();
        sl.type = oq; sl.starts = starts; sl.n_starts = 1;
        result r; r.q.resize(plain.size());
        check(optiq_engine_run(&sl, r.q.data(), &r.rep) == 0, "knob slice failed");
        optiq_engine_release();
        return r;
    };
    setenv("OPTIQ_SHRINK", "never", 1);
    setenv("OPTIQ_STREAM", "0", 1);
    // the cap of the block descent
    const auto free_run = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f);
    check(free_run.rep.passes > 3, "the descent of the knob test stops by itself in a few iterations: it cannot show a cap");
    setenv("OPTIQ_BD_ITERS", "3", 1);
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f).rep.passes <= 3, "OPTIQ_BD_ITERS=3 did not cap the descent");
    setenv("OPTIQ_BD_ITERS", "0", 1);
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f).rep.passes == 0, "OPTIQ_BD_ITERS=0 did not switch the descent off");
    for (const char * bad : { "abc", "-4", "3x", "" }) {
        setenv("OPTIQ_BD_ITERS", bad, 1);
        const auto r = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f);
        check(r.rep.passes == free_run.rep.passes && r.q == free_run.q, "a value of OPTIQ_BD_ITERS that is not a number changed the search");
    }
    unsetenv("OPTIQ_BD_ITERS");
    // the stall of the tail search: a row broken at the start (a bound of 0.008)
    const auto tail = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 0.008f);
    check(tail.rep.start_broken > 0, "no row of the knob test is broken at the start: the tail search does not run");
    setenv("OPTIQ_J_STALL", "1", 1);
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 0.008f).rep.j_iters <= tail.rep.j_iters, "OPTIQ_J_STALL=1 searched the tail for longer than the default");
    setenv("OPTIQ_J_STALL", "abc", 1);
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 0.008f).rep.j_iters == tail.rep.j_iters, "a value of OPTIQ_J_STALL that is not a number changed the tail search");
    unsetenv("OPTIQ_J_STALL");
    // the folded search with the exact Gram, with its sketch ("=0" is not the sketch), and the same quality in all of them (OPTIQ_STREAM, any value of it, asks
    // for the exact search and leaves the folded one out)
    unsetenv("OPTIQ_STREAM");
    setenv("OPTIQ_FOLDED_MIN", "1", 1);
    const auto folded = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f);
    setenv("OPTIQ_FOLD_SKETCH", "0", 1);
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f).q == folded.q, "OPTIQ_FOLD_SKETCH=0 switched the sketch on");
    setenv("OPTIQ_FOLD_SKETCH", "1", 1);
    const auto sketch = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f);
    check(sketch.rep.k2 <= 1.1 * folded.rep.k2 && folded.rep.k2 <= 1.1 * sketch.rep.k2, "the sketch of the folded search is not within 10% of the exact Gram");
    unsetenv("OPTIQ_FOLD_SKETCH"); unsetenv("OPTIQ_FOLDED_MIN");
    // the Hard-Concrete refit of a ternary type is on (16 steps): not worse in the energy of any row than without it (OPTIQ_TQ_HC=0; a row keeps the refit only
    // when its objective improves), and the codes of another type untouched
    setenv("OPTIQ_TQ_HC", "0", 1);
    const auto trits = run_once(GGML_TYPE_TQ2_0, OQ_TQ2_0, 10.0f);
    const auto codes = run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f);
    unsetenv("OPTIQ_TQ_HC");
    const auto refit = run_once(GGML_TYPE_TQ2_0, OQ_TQ2_0, 10.0f);
    check(refit.rep.k2 <= trits.rep.k2 * (1 + 1e-9), "the Hard-Concrete refit made the energy of the ternary slice worse");
    setenv("OPTIQ_TQ_HC", "abc", 1);
    check(run_once(GGML_TYPE_TQ2_0, OQ_TQ2_0, 10.0f).q == refit.q, "a value of OPTIQ_TQ_HC that is not a number changed the default");
    setenv("OPTIQ_TQ_HC", "8", 1);
    check(run_once(GGML_TYPE_TQ2_0, OQ_TQ2_0, 10.0f).rep.k2 <= trits.rep.k2 * (1 + 1e-9), "the Hard-Concrete refit of 8 steps made the energy of the ternary slice worse");
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f).q == codes.q, "OPTIQ_TQ_HC changed the codes of a type that is not ternary");
    unsetenv("OPTIQ_TQ_HC");
    check(run_once(GGML_TYPE_Q4_K, OQ_Q4_K, 10.0f).q == codes.q, "the default of OPTIQ_TQ_HC changed the codes of a type that is not ternary");
    unsetenv("OPTIQ_SHRINK"); unsetenv("OPTIQ_STREAM");
    printf("knobs: descent cap %d passes -> 3 -> 0, bad values keep the default; tail %d iterations (stall 1: not more); sketch k2 %.6g against exact %.6g; Hard-Concrete k2 %.6g against %.6g\n",
           free_run.rep.passes, tail.rep.j_iters, sketch.rep.k2, folded.rep.k2, refit.rep.k2, trits.rep.k2);
}

// The rows of a group do not depend on each other: all rows in one call against two row shards run by two threads at the same
// time on the same device (OPTIQ_GROUP_WORKERS of the MoE stage). Same bytes of the rows, up to the order of the sums.
static void concurrent_test(std::mt19937 & rng, int n = 256, int R = 8, int T = 1397, int TA = 2309, int W = 2, float target_t = 0.01f) {
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> A(size_t(T) * n), x(R * n), c(T), restA(size_t(TA) * n), restE(R * n), target(R, target_t);
    std::vector<int32_t> tok(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (auto & v : restA) v = normal(rng);
    for (auto & v : restE) v = normal(rng) * 0.01f;
    for (int t = 0; t < T; ++t) { c[t] = 0.1f + float(t % 7) / 7; tok[t] = (t * 17) % TA; }
    auto plain = quantize(x, R, n, GGML_TYPE_Q4_K);
    const size_t rb = ggml_row_size(GGML_TYPE_Q4_K, n);
    setenv("OPTIQ_STREAM", "0", 1);
    // rows r0 .. r0 + Rs of the group, one engine call
    auto shard = [&](int r0, int Rs, std::vector<uint8_t> & out, optiq_report & rep) {
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, Rs, TA), optiq_group_free);
        check(bool(g), "group allocation failed");
        std::vector<float> xs(x.begin() + size_t(r0) * n, x.begin() + size_t(r0 + Rs) * n);
        std::vector<float> re(restE.begin() + size_t(r0) * n, restE.begin() + size_t(r0 + Rs) * n);
        std::vector<float> t(target.begin() + r0, target.begin() + r0 + Rs);
        const auto e = error(std::vector<uint8_t>(plain.begin() + r0 * rb, plain.begin() + (r0 + Rs) * rb), xs, GGML_TYPE_Q4_K);
        check(optiq_group_add(g.get(), restA.data(), TA, n, re.data(), Rs, nullptr, nullptr, 1) == 0, "group rest init failed");
        check(optiq_group_add(g.get(), A.data(), T, n, e.data(), Rs, c.data(), tok.data(), 1) == 0, "group routed init failed");
        const void * starts[] = {plain.data() + r0 * rb};
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = tok.data(); sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = Rs;
        sl.x = xs.data(); sl.c = c.data(); sl.t = t.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        out.resize(rb * Rs);
        check(optiq_engine_run(&sl, out.data(), &rep) == 0, "group optimization failed");
        optiq_engine_release();
    };
    std::vector<uint8_t> whole;
    std::vector<std::vector<uint8_t>> part(W);
    optiq_report rw{};
    std::vector<optiq_report> rp(W);
    auto clock = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = clock();
    shard(0, R, whole, rw);
    const auto t1 = clock();
    optiq_engine_set_device_workers(W);
    std::vector<std::thread> th;
    std::string failure;
    for (int i = 0; i < W; ++i) th.emplace_back([&, i] { try { shard(i * (R / W), R / W, part[i], rp[i]); } catch (const std::exception & e) { failure = e.what(); } });
    for (auto & t : th) t.join();
    const auto t2 = clock();
    optiq_engine_set_device_workers(1);
    check(failure.empty(), failure.c_str());
    std::vector<uint8_t> joined;
    for (int i = 0; i < W; ++i) joined.insert(joined.end(), part[i].begin(), part[i].end());
    size_t differing = 0; for (size_t i = 0; i < whole.size(); ++i) differing += whole[i] != joined[i];
    double k2 = 0; for (int i = 0; i < W; ++i) k2 += rp[i].k2;
    check(near(rw.k2, k2, 0.01), "concurrent shards changed the quality");
    int64_t broken = 0; for (int i = 0; i < W; ++i) broken += rp[i].end_broken;
    check(rw.end_broken == broken, "concurrent shards changed the broken rows");
    check(differing * 100 <= whole.size(), "concurrent shards changed the rows");
    printf("concurrent shards: %d row shards on one device at the same time, k2 %.9g / %.9g, byte differences %zu of %zu, broken rows %lld -> %lld; %.2f s in one call, %.2f s in %d at once\n", W, rw.k2, k2, differing, whole.size(), (long long) rw.start_broken, (long long) rw.end_broken, secs(t0, t1), secs(t1, t2), W);
}

// The line search of phase 1 (rows with broken tokens), the probes one after the other against the probes of a group in one pass
// over A: the same decisions, up to the last digits of J.
static void search_test(std::mt19937 & rng, int n, int T, int R, ggml_type qt, int oq, bool limited, float target_t = 0.008f, int nbroken = -1) {
    std::normal_distribution<float> normal(0, 0.15f);
    optiq_buffer<float> A(size_t(T) * n);
    std::vector<float> x(R * n), c(T), target(R, target_t);
    if (nbroken >= 0) for (int r = nbroken; r < R; ++r) target[r] = 10.0f;      // only the first rows can be broken
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (int t = 0; t < T; ++t) c[t] = 0.25f + float(t % 13) / 13;
    auto plain = quantize(x, R, n, qt);
    const void * starts[] = {plain.data(), plain.data()};
    optiq_slice sl{};
    sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.c = c.data();
    sl.type = oq; sl.starts = starts; sl.n_starts = 2; sl.t = target.data();
    std::vector<uint8_t> q[2]; optiq_report report[2]{};
    double seconds[2] = {0, 0};
    setenv("OPTIQ_SHRINK", "never", 1);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) setenv("OPTIQ_SEQ_SEARCH", "1", 1); else unsetenv("OPTIQ_SEQ_SEARCH");
        if (limited) { setenv("OPTIQ_STREAM", "1", 1); setenv("OPTIQ_VRAM_MB", "40", 1); }
        else { setenv("OPTIQ_STREAM", "0", 1); unsetenv("OPTIQ_VRAM_MB"); }
        q[mode].resize(plain.size());
        const auto t0 = std::chrono::steady_clock::now();
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "engine slice failed");
        seconds[mode] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        optiq_engine_release(); optiq_engine_trim();
    }
    unsetenv("OPTIQ_SEQ_SEARCH"); unsetenv("OPTIQ_VRAM_MB"); unsetenv("OPTIQ_STREAM");
    if (report[0].start_broken == 0) { printf("line search t=%g: no broken rows at the start, nothing to search\n", target_t); return; }
    check(report[1].end_broken <= report[0].end_broken, "the one-pass search leaves more broken rows");
    check(near(report[0].k2, report[1].k2, 0.01), "the one-pass search changed the reconstruction quality");
    size_t differing = 0; for (size_t i = 0; i < q[0].size(); ++i) differing += q[0][i] != q[1][i];
    printf("line search n=%d T=%d rows %d t=%g%s: broken rows %lld -> %lld sequential, %lld -> %lld in one pass; k2 %.9g / %.9g; bytes differing %zu of %zu; %.2fx faster\n",
           n, T, R, target_t, limited ? " (tiled)" : "", (long long) report[0].start_broken, (long long) report[0].end_broken,
           (long long) report[1].start_broken, (long long) report[1].end_broken, report[0].k2, report[1].k2, differing, q[0].size(), seconds[0] / std::max(seconds[1], 1e-9));
}

// Validate every representation on the production search path against a
// direct CPU reconstruction. Mixed zero/broken rows exercise sparse row maps;
// the group case also checks that replacing a member leaves the right output.
static void format_search_test() {
    const std::pair<ggml_type, int> formats[] = {
        {GGML_TYPE_IQ2_XXS, OQ_IQ2_XXS}, {GGML_TYPE_IQ2_XS, OQ_IQ2_XS}, {GGML_TYPE_IQ2_S, OQ_IQ2_S},
        {GGML_TYPE_IQ3_XXS, OQ_IQ3_XXS}, {GGML_TYPE_IQ3_S, OQ_IQ3_S}, {GGML_TYPE_IQ4_NL, OQ_IQ4_NL},
        {GGML_TYPE_IQ4_XS, OQ_IQ4_XS}, {GGML_TYPE_MXFP4, OQ_MXFP4},
        {GGML_TYPE_TQ1_0, OQ_TQ1_0}, {GGML_TYPE_TQ2_0, OQ_TQ2_0},
        {GGML_TYPE_Q2_K, OQ_Q2_K}, {GGML_TYPE_Q3_K, OQ_Q3_K}, {GGML_TYPE_Q4_K, OQ_Q4_K},
        {GGML_TYPE_Q5_K, OQ_Q5_K}, {GGML_TYPE_Q6_K, OQ_Q6_K}, {GGML_TYPE_Q4_0, OQ_Q4_0},
        {GGML_TYPE_Q4_1, OQ_Q4_1}, {GGML_TYPE_Q5_0, OQ_Q5_0}, {GGML_TYPE_Q5_1, OQ_Q5_1}, {GGML_TYPE_Q8_0, OQ_Q8_0},
    };
    for (auto [qt, oq] : formats) for (bool group : {false, true}) for (int mode : {0, 1}) {
        std::mt19937 rng(17381);
        const int n = 256, R = 9, T = 193, TA = group ? 311 : T;
        std::normal_distribution<float> normal(0, 0.1f);
        std::vector<float> A(size_t(T) * n), x(R * n), c(T), target(R), imatrix(n, 1.f);
        for (auto & value : A) value = normal(rng);
        for (int r = 0; r < R; ++r) {
            target[r] = r % 3 ? 0.02f : 100.f;
            for (int k = 0; k < n; ++k) x[r * n + k] = r % 3 ? normal(rng) : 0.f;
        }
        auto start_x = x;
        std::fill(start_x.begin() + 4 * n, start_x.begin() + 5 * n, 0.f);
        const auto start = quantize(start_x, R, n, qt, imatrix.data());
        const auto initial = error(start, x, qt);
        const void * starts[] = {start.data()};
        std::vector<int32_t> tok(T);
        for (int t = 0; t < T; ++t) { c[t] = 0.25f + float(t % 13) / 13; tok[t] = group ? (t * 7) % TA : t; }
        setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
        setenv("OPTIQ_MAXMOVES", "8", 1); setenv("OPTIQ_SHRINK", "never", 1);
        // One representative case exercises exact shortlist evaluation too.
        const bool exact = qt == GGML_TYPE_IQ3_S && group && mode;
        if (exact) setenv("OPTIQ_J_EXACT", "1", 1); else unsetenv("OPTIQ_J_EXACT");
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(
            group ? optiq_group_create(0, R, TA) : nullptr, optiq_group_free);
        if (group) {
            check(bool(g), "IQ group allocation failed");
            check(optiq_group_add(g.get(), A.data(), T, n, initial.data(), R, c.data(), tok.data(), 1) == 0, "IQ group start failed");
        }
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = group ? tok.data() : nullptr;
        sl.A = A.data(); sl.x = x.data(); sl.c = c.data(); sl.T = T; sl.n = n; sl.nrow = R;
        sl.t = target.data(); sl.starts = starts; sl.n_starts = 1; sl.type = oq;
        std::vector<uint8_t> q(start.size()); optiq_report rep{};
        check(optiq_engine_run(&sl, q.data(), &rep) == 0, "IQ search failed");
        check(rep.start_broken > 0 && rep.start_broken < R && rep.j_model_rows > 0, "IQ fixture did not exercise sparse J search");
        const auto e = error(q, x, qt);
        double k2 = 0, dmax = 0; int64_t broken = 0;
        std::vector<double> sums(R), maxima(R);
        if (group) check(optiq_group_row_stats(g.get(), sums.data(), maxima.data()) == 0, "IQ group stats failed");
        for (int r = 0; r < R; ++r) {
            double sum = 0, mx = 0;
            for (int t = 0; t < T; ++t) {
                double d = 0;
                for (int k = 0; k < n; ++k) d += double(A[size_t(t) * n + k]) * e[r * n + k];
                d *= c[t]; sum += d * d; mx = std::max(mx, std::fabs(d));
            }
            k2 += sum / TA; dmax = std::max(dmax, mx / target[r]); broken += mx > target[r];
            if (group) check(near(sums[r], sum) && near(maxima[r], mx), "IQ member replacement differs from CPU output");
        }
        check(near(rep.k2, k2) && near(rep.dmax, dmax) && rep.end_broken == broken, "IQ report differs from CPU reconstruction");
        optiq_engine_release(); optiq_engine_trim();
        printf("search: %s group=%d streamed=%d exact=%d, CPU energy/tail/group output OK\n", ggml_type_name(qt), group, mode, exact);
    }
    unsetenv("OPTIQ_J_EXACT"); unsetenv("OPTIQ_MAXMOVES"); unsetenv("OPTIQ_STREAM");
}

// A call that fails for want of device memory is run again with half of the workspace; the rows it makes are the same.
static void retry_test(std::mt19937 & rng) {
    setenv("OPTIQ_TEST_OOM_ATTEMPTS", "2", 1);
    slice_test(rng, 512, 2479, GGML_TYPE_Q4_K, OQ_Q4_K, false, false);
    unsetenv("OPTIQ_TEST_OOM_ATTEMPTS");
    printf("retry: two simulated out-of-memory failures, the third attempt ran with a quarter of the workspace, same rows OK\n");
}

static void failure_cleanup_test() {
    setenv("OPTIQ_STREAM", "0", 1);
    std::vector<float> x(512, 1.0f);
    auto plain = quantize(x, 1, 512, GGML_TYPE_Q4_K);
    const void * starts[] = {plain.data()};
    optiq_slice sl{}; sl.A = x.data(); sl.T = INT32_MAX; sl.n = 512; sl.nrow = 1;
    sl.x = x.data(); sl.starts = starts; sl.n_starts = 1; sl.type = OQ_Q4_K;
    // What this process holds is read from its own memory pool: the free memory of the device moves by hundreds of MiB with the other processes of the
    // machine (a display can run on the same GPU), so a comparison of it cannot show a leak of a few MiB. The free memory stays as a gross guard.
    auto pool_bytes = [] {
        int device = 0; cudaGetDevice(&device);
        cudaMemPool_t pool; uint64_t reserved = 0;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
        return (size_t) reserved;
    };
    optiq_engine_trim(); cudaDeviceSynchronize();
    size_t before = 0, total = 0; cudaMemGetInfo(&before, &total);
    const size_t pool_before = pool_bytes();
    for (int i = 0; i < 3; ++i) {
        optiq_report report{};
        check(optiq_engine_run(&sl, plain.data(), &report) != 0, "impossible resident allocation unexpectedly succeeded");
        cudaGetLastError(); optiq_engine_release(); optiq_engine_trim();
    }
    cudaDeviceSynchronize();
    size_t after = 0; cudaMemGetInfo(&after, &total);
    const size_t pool_after = pool_bytes();
    if (pool_after > pool_before + (size_t(2) << 20)) fprintf(stderr, "pool bytes before %zu, after %zu (%.1f MiB held)\n", pool_before, pool_after, double(pool_after - pool_before) / (1 << 20));
    check(pool_after <= pool_before + (size_t(2) << 20), "GPU memory leaked on failed allocation");
    check(after + (size_t(1) << 30) >= before, "GPU memory of the device went down by a gigabyte on failed allocations");
    printf("failure cleanup: three partial-allocation failures, free bytes %zu -> %zu OK\n", before, after);
}

int main() {
    try {
        // a budget that holds the pinned slots of the streamed path (two tiles of OPTIQ_TILE_MB) but not the activations:
        // the sample set goes to a scratch file and is streamed from there, which is what the budget is for
        setenv("OPTIQ_TILE_MB", "1", 1); setenv("OPTIQ_RAM_MB", "32", 1); setenv("OPTIQ_CHECK", "1", 1);
        std::mt19937 rng(1259);
        gemm_test(rng);
        pull_threshold_test();
        format_search_test();
        ray_pull_test();
        ray_pull_test(128);
        ray_pull_test(2, true);
        ray_pull_test(128, true);
        ray_pull_test(256, false, 1);
        ray_pull_test(4, false, 1, true);
        group_bos_test();
        slice_test(rng, 512, 2479, GGML_TYPE_Q4_K, OQ_Q4_K, false, false);
        slice_test(rng, 512, 2479, GGML_TYPE_Q2_K, OQ_Q2_K, true, false);
        slice_test(rng, 1024, 613, GGML_TYPE_Q4_K, OQ_Q4_K, false, true);
        retry_test(rng);
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.4f);       // 23 of 24 rows are repaired
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, true, 0.4f);        // the same with A in tiles
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.06f);      // nothing can be repaired: every probe is tried
        search_test(rng, 512, 30000, 4, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.4f);       // few rows over many tokens, like a member of the MoE group
        if (getenv("OPTIQ_BENCH_SEARCH"))                                           // the size of a member of the MoE group (slow on a small GPU)
            for (float tt : {0.4f, 0.06f}) search_test(rng, 2048, 100000, 256, GGML_TYPE_Q2_K, OQ_Q2_K, false, tt, 3);
        slice_test(rng, 8192, 259, GGML_TYPE_Q8_0, OQ_Q8_0, false, false);
        slice_test(rng, 256, 10001, GGML_TYPE_Q4_K, OQ_Q4_K, false, false, 64, true);
        group_test(rng);
        group_pull_test(rng);
        group_tail_repair_test();
        knob_test();
        concurrent_test(rng);
        if (getenv("OPTIQ_BENCH_SEARCH")) for (int W : {2, 4}) concurrent_test(rng, 512, 64, 6000, 20000, W, 0.0015f);   // the size of a member of the MoE group
        failure_cleanup_test();
        puts("ALL STREAMING CHECKS PASSED"); return 0;
    } catch (const std::exception & e) { fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
