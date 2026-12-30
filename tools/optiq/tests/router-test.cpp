// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The router that reads the stream after the attention writer: its names and the type it must have in the file, the fit of the router to its input (the normal equations, the
// weight of the gap of the choice, the report), the offsets of the pull of the engine against the host, and the offset that the clip of the pull does not take.
#include "../stage/driver/internal.h"

#include <cuda_runtime.h>
#include <filesystem>
#include <random>
#include <stdexcept>

static void check(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
#ifdef _WIN32
#undef near
#endif
static bool near(double a, double b, double rel, double abs = 0) { return std::fabs(a - b) <= abs + rel * std::max(std::fabs(a), std::fabs(b)); }

static uint16_t to_bf16(float v) { uint32_t bits; std::memcpy(&bits, &v, sizeof(bits)); return uint16_t(bits >> 16); }
static float from_bf16(uint16_t h) { const uint32_t bits = uint32_t(h) << 16; float v; std::memcpy(&v, &bits, sizeof(v)); return v; }

// the names of the router of a layer, and the type of the tensor in the file
static void names_test(const std::string & path) {
    check(router_of_writer("blk.3.attn_output.weight") == "blk.3.ffn_gate_inp.weight", "the router of the writer of layer 3");
    check(router_of_writer("blk.12.attn_output.weight") == "blk.12.ffn_gate_inp.weight", "the router of the writer of layer 12");
    check(router_of_writer("blk.3.attn_q.weight").empty() && router_of_writer("blk.3.ffn_down.weight").empty() && router_of_writer("attn_output.weight").empty() &&
          router_of_writer("blk.3.attn_output.bias").empty(), "a tensor that is not an attention writer has no router");
    check(is_router_tensor("blk.0.ffn_gate_inp.weight") && is_router_tensor("blk.31.ffn_gate_inp.weight"), "the router tensors");
    check(!is_router_tensor("blk.0.ffn_gate_inp_shexp.weight") && !is_router_tensor("blk.0.attn_q.weight") && !is_router_tensor("ffn_gate_inp.weight"), "the tensors that are not routers");
    check(router_source_f32("blk.0.ffn_gate_inp.weight"), "a float router is float in the file");
    check(!router_source_f32("blk.1.ffn_gate_inp.weight"), "a half router is not float in the file");
    check(!router_source_f32("blk.2.ffn_gate_inp.weight"), "a router that is not in the file is not float");
    (void) path;
}

// the matrix of the router: the norm weight in front of it folded in, the gain of the writer, and the inverse of its Gram matrix
static void matrix_test(int n, int E, const std::vector<float> & router, const std::vector<float> & norm) {
    optiq_dumps D;
    std::vector<float> Rt;
    int Ne = 0;
    check(router_matrix("blk.0.attn_output.weight", D, n, Rt, Ne) && Ne == E, "the matrix of the router");
    for (int i = 0; i < E; ++i) for (int r = 0; r < n; ++r) check(near(Rt[(size_t) i * n + r], norm[r] * router[(size_t) i * n + r], 1e-6), "the norm weight is folded into the router");
    D.writer_gain["blk.0.attn_output.weight"] = 0.5;
    check(router_matrix("blk.0.attn_output.weight", D, n, Rt, Ne), "the matrix of the router with a gain");
    for (int i = 0; i < E; ++i) for (int r = 0; r < n; ++r) check(near(Rt[(size_t) i * n + r], 0.5f * norm[r] * router[(size_t) i * n + r], 1e-6), "the gain of the writer is folded into the router");
    check(!router_matrix("blk.0.attn_output.weight", D, n + 1, Rt, Ne), "a router that has another width than the writer");
    check(!router_matrix("blk.0.attn_q.weight", D, n, Rt, Ne), "no router for a tensor that is not a writer");
    std::vector<float> Minv;
    check(router_metric(Rt, n, Ne, Minv), "the metric of the router");
    for (int i = 0; i < E; ++i) for (int j = 0; j < E; ++j) {
        double s = 0;
        for (int k = 0; k < E; ++k) {
            double m = 0;
            for (int r = 0; r < n; ++r) m += (double) Rt[(size_t) k * n + r] * Rt[(size_t) j * n + r];
            s += (double) Minv[(size_t) i * E + k] * m;
        }
        check(near(s, i == j ? 1.0 : 0.0, 1e-4, 1e-4), "Minv is the inverse of Rt Rt'");
    }
    std::vector<float> dependent((size_t) 2 * n, 1.0f);
    check(!router_metric(dependent, n, 2, Minv), "dependent rows have no metric");
}

// a router [E][n] and T inputs whose distance from the vanilla one is the linear map B of the input and a little noise
static void fit_case(int E, int n, int64_t T, unsigned seed, wtensor & w, inputs & in, std::vector<float> & B) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0, 1);
    w.name = "blk.0.ffn_gate_inp.weight"; w.ne0 = n; w.ne1 = E; w.ne2 = 1;
    w.data.resize_uninitialized((size_t) E * n);
    for (auto & v : w.data) v = 0.3f * normal(rng);
    B.resize((size_t) n * n);
    for (auto & v : B) v = 0.2f * normal(rng);
    auto A = std::make_shared<optiq_buffer<float>>();
    auto Ad = std::make_shared<optiq_buffer<uint16_t>>();
    A->resize_uninitialized((size_t) T * n);
    Ad->resize_uninitialized((size_t) T * n);
    for (int64_t t = 0; t < T; ++t) {
        for (int l = 0; l < n; ++l) (*A)[(size_t) t * n + l] = normal(rng);
        for (int j = 0; j < n; ++j) {
            double d = 0;
            for (int l = 0; l < n; ++l) d += (double) B[(size_t) j * n + l] * (*A)[(size_t) t * n + l];
            (*Ad)[(size_t) t * n + j] = to_bf16((float) (d + 0.05 * normal(rng)));
        }
    }
    in.A = A; in.Ad = Ad; in.T = T;
}

// the fit finds the linear part of the distance
static void fit_test() {
    const int E = 8, n = 64, K = 2;
    const int64_t T = 3000;
    wtensor w;
    inputs in;
    std::vector<float> B;
    fit_case(E, n, T, 77, w, in, B);
    const auto & Ad = in.Ad;
    optiq_buffer<float> dW;
    router_fit_report rep;
    // every token alike: dW is minus the router times the linear map, and what is left of the distance is the noise
    check(router_fit(w, in, n, 0, 0, dW, rep), "the fit of the router");
    double num = 0, den = 0;
    for (int i = 0; i < E; ++i) for (int l = 0; l < n; ++l) {
        double wb = 0;
        for (int j = 0; j < n; ++j) wb += (double) w.data[(size_t) i * n + j] * B[(size_t) j * n + l];
        num += std::pow((double) dW[(size_t) i * n + l] + wb, 2); den += wb * wb;
    }
    check(num < 4e-4 * den, "the fit finds minus the router times the linear map");
    check(rep.plain_after < 0.01 * rep.plain_before && rep.after < 0.01 * rep.before, "what the fit leaves of the distance of the logits is the noise");
    check(rep.top == 0 && rep.flips_before == 0 && rep.flips_after == 0 && rep.tokens == T, "no top-K is counted without K");
    // the gap of the choice: the sets of experts, the report, the logits asked for
    optiq_buffer<float> dW2, drift, left;
    router_fit_report rep2;
    check(router_fit(w, in, n, K, 0, dW2, rep2, &drift, &left), "the fit of the router with the gap of the choice");
    check(rep2.top == K && rep2.tokens == T, "the report has K and the tokens");
    check(rep2.flips_before > T / 10, "the distance changes the experts of many tokens");
    check(rep2.flips_after < rep2.flips_before / 10, "the fitted router keeps the experts of the vanilla one");
    check(rep2.after < rep2.before, "the weighed fit lowers the weighed energy");
    check(near(rep2.plain_before, rep.plain_before, 1e-9), "the energy before is the same with every weight");
    check(drift.size() == (size_t) T * E && left.size() == (size_t) T * E, "the logits of every token");
    double dr = 0, lf = 0, ref = 0;
    for (int64_t t = 0; t < T; ++t) for (int i = 0; i < E; ++i) {
        dr += (double) drift[(size_t) t * E + i] * drift[(size_t) t * E + i];
        lf += (double) left[(size_t) t * E + i] * left[(size_t) t * E + i];
        double g = 0;
        for (int l = 0; l < n; ++l) g += (double) w.data[(size_t) i * n + l] * from_bf16((*Ad)[(size_t) t * n + l]);
        ref += g * g;
    }
    check(near(dr, ref, 1e-4) && near(dr, rep2.plain_before, 1e-4), "drift is W d");
    check(near(lf, rep2.plain_after, 1e-4), "left is W d + dW x");
    // a router without the reference, and with a width that is not the input's, is not fitted
    inputs bare = in;
    bare.Ad = nullptr;
    check(!router_fit(w, bare, n, 0, 0, dW, rep), "no fit without the distance of the input");
    check(!router_fit(w, in, n - 1, 0, 0, dW, rep), "no fit of a router of another width than the input");
    puts("router fit: the normal equations, the gap of the choice, the report and the logits agree with the construction");
}

// what the engine makes of the error of the rows of a writer: G = E A', Z = Rt G, the offset Rt' Sinv Z, and with the logits of the distance Rt' Sinv c left
static void offsets_test() {
    const int R = 24, n = 40, Ne = 5;
    const int64_t T = 700;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> A((size_t) T * n), E((size_t) R * n), Rt((size_t) Ne * R), drift((size_t) T * Ne), left((size_t) T * Ne);
    for (auto & v : A) v = normal(rng);
    for (auto & v : E) v = 0.1f * normal(rng);
    for (auto & v : Rt) v = 0.3f * normal(rng);
    for (auto & v : drift) v = normal(rng);
    for (auto & v : left) v = normal(rng);
    std::vector<float> Sinv;
    check(router_metric(Rt, R, Ne, Sinv), "the metric");
    std::vector<double> G((size_t) T * R), Z((size_t) T * Ne);
    double g2 = 0, z2 = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) { double s = 0; for (int l = 0; l < n; ++l) s += (double) E[(size_t) r * n + l] * A[(size_t) t * n + l]; G[(size_t) t * R + r] = s; g2 += s * s; }
        for (int i = 0; i < Ne; ++i) { double s = 0; for (int r = 0; r < R; ++r) s += (double) Rt[(size_t) i * R + r] * G[(size_t) t * R + r]; Z[(size_t) t * Ne + i] = s; z2 += s * s; }
    }
    for (int cofit = 0; cofit < 2; ++cofit) {
        std::vector<uint16_t> out((size_t) T * R);
        double stats[4] = { 0, 0, 0, 0 };
        check(optiq_router_pull(A.data(), nullptr, nullptr, T, n, nullptr, E.data(), R, nullptr, Rt.data(), Ne, Sinv.data(), cofit ? drift.data() : nullptr, cofit ? left.data() : nullptr,
                                out.data(), stats, 0) == 0, "the offsets of the engine");
        check(near(stats[0], g2, 1e-4) && near(stats[1], z2, 1e-4), "the energy of the error and of what the router sees");
        double none = 0, cos2 = 0, worst = 0, scale = 0;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> want((size_t) Ne);
            double c = 1;
            if (cofit) {
                double dz = 0, dd = 0, zz = 0;
                for (int i = 0; i < Ne; ++i) { dz += drift[(size_t) t * Ne + i] * Z[(size_t) t * Ne + i]; dd += (double) drift[(size_t) t * Ne + i] * drift[(size_t) t * Ne + i]; zz += Z[(size_t) t * Ne + i] * Z[(size_t) t * Ne + i]; }
                c = dd > 0 && zz > 0 && dz > 0 ? std::sqrt(zz / dd) : 0.0;
                if (c <= 0) none += 1; else cos2 += dz * dz / (zz * dd);
            }
            for (int i = 0; i < Ne; ++i) want[(size_t) i] = cofit ? c * left[(size_t) t * Ne + i] : Z[(size_t) t * Ne + i];
            for (int r = 0; r < R; ++r) {
                double y = 0;
                for (int i = 0; i < Ne; ++i) { double mu = 0; for (int j = 0; j < Ne; ++j) mu += (double) Sinv[(size_t) i * Ne + j] * want[(size_t) j]; y += Rt[(size_t) i * R + r] * mu; }
                scale = std::max(scale, std::fabs(y));
                worst = std::max(worst, std::fabs(y - from_bf16(out[(size_t) t * R + r])) - 0.004 * std::fabs(y));
            }
        }
        check(worst < 1e-3 * scale, "the offset of the engine is the offset of the host");
        if (cofit) check(near(stats[2], none, 1e-9) && near(stats[3], cos2, 1e-3), "the tokens without an offset and the cosines of Z and the distance");
        check(cofit || (stats[2] == 0 && stats[3] == 0), "no cofit statistics without the logits");
    }
    optiq_engine_release();
    puts("router offsets: the energies, the offset Rt' Sinv Z and the offset Rt' Sinv c left agree with the host");
}

// the offset U is added after the clip of the pull: where S is cut by the bound t, U is not, and the first tokens of the sequences and the tokens that the tail leaves out have none
static void offset_clip_test() {
    const int n = 256, R = 4, T = 1301, hot = 600;
    std::mt19937 rng(8421);
    std::normal_distribution<float> normal(0, 0.15f);
    std::vector<float> A((size_t) T * n), x((size_t) R * n);
    std::vector<uint16_t> Ad((size_t) T * n, 0);
    for (auto & v : A) v = float(int(rng() % 33) - 16) / 32;
    for (auto & v : x) v = normal(rng);
    std::vector<float> rms(R, 0.0f);                                      // the bound t of every row, the RMS of its output
    for (int r = 0; r < R; ++r) {
        double s = 0;
        for (int t = 0; t < T; ++t) { double y = 0; for (int k = 0; k < n; ++k) y += (double) A[(size_t) t * n + k] * x[(size_t) r * n + k]; s += y * y; }
        rms[r] = (float) std::sqrt(s / T);
    }
    const double sigma = rms[0];
    const double M = 40 * sigma;                                          // beyond the bound t of the row 0, whatever it is
    std::vector<float> tight(rms);
    tight[0] = (float) (1e-6 * sigma);                                    // a bound no error of the row 0 is inside: the tail leaves every token of it out
    std::vector<uint16_t> pull((size_t) T * R, 0);
    pull[(size_t) hot * R] = to_bf16((float) M);
    std::vector<uint8_t> first(T, 0);
    first[hot] = 1;
    std::vector<float> start_x(x);
    for (auto & v : start_x) v *= 1.1f;
    ggml_quantize_init(GGML_TYPE_Q4_K);
    std::vector<uint8_t> start(ggml_row_size(GGML_TYPE_Q4_K, n) * R);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, start_x.data(), start.data(), 0, R, n, nullptr);
    const void * starts[] = { start.data() };
    auto run = [&](const uint16_t * S, const uint16_t * U, const uint8_t * f, const float * t = nullptr) {
        optiq_slice sl{};
        sl.A = A.data(); sl.Ad = Ad.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        sl.S = S; sl.S_ld = R; sl.U = U; sl.first = f; sl.t = t;
        std::vector<uint8_t> q(start.size());
        optiq_report rep{};
        check(optiq_engine_run(&sl, q.data(), &rep) == 0, "the slice with a pull failed");
        optiq_engine_release();
        return rep.k2;
    };
    const double plain = run(nullptr, nullptr, nullptr), clipped = run(pull.data(), nullptr, nullptr), offset = run(nullptr, pull.data(), nullptr);
    const double masked = run(nullptr, pull.data(), first.data());
    const double plain_tight = run(nullptr, nullptr, nullptr, tight.data()), tail = run(nullptr, pull.data(), nullptr, tight.data());
    check(near(clipped, plain, 1e-3), "a pull beyond the bound is left out");
    check(offset > plain + 0.5 * M * M / T, "an offset beyond the bound is taken");
    check(near(masked, plain, 1e-3), "the offset on the first token of a sequence is left out");
    check(tail < plain_tight + 0.1 * M * M / T, "the offset on a token the tail leaves out is left out");
    printf("offset after the clip: kappa2 %.4g without a pull, %.4g with it as the stream (clipped), %.4g as the offset, %.4g on a first token; "
           "with the row 0 beyond its bound everywhere %.4g without a pull, %.4g with the offset\n", plain, clipped, offset, masked, plain_tight, tail);
}

int main() {
    const auto path = std::filesystem::temp_directory_path() / "optiq-router-test.gguf";
    ggml_context * ctx = nullptr;
    gguf_context * file = nullptr;
    try {
        const int n = 48, E = 6;
        ctx = ggml_init({size_t(8) << 20, nullptr, false});
        check(ctx != nullptr, "tensor context failed");
        auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, E);
        auto * half = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, E);
        auto * norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(router, "blk.0.ffn_gate_inp.weight");
        ggml_set_name(half, "blk.1.ffn_gate_inp.weight");
        ggml_set_name(norm, "blk.0.ffn_norm.weight");
        std::mt19937 rng(3); std::normal_distribution<float> normal(0, 0.4f);
        std::vector<float> rv((size_t) n * E), nv(n);
        for (auto & v : rv) v = normal(rng);
        for (auto & v : nv) v = 1.0f + 0.3f * normal(rng);
        std::memcpy(router->data, rv.data(), rv.size() * 4);
        std::memcpy(norm->data, nv.data(), nv.size() * 4);
        std::memset(half->data, 0, ggml_nbytes(half));
        file = gguf_init_empty(); gguf_set_val_str(file, "general.architecture", "granitemoe");
        gguf_add_tensor(file, router); gguf_add_tensor(file, half); gguf_add_tensor(file, norm);
        check(gguf_write_to_file(file, path.string().c_str(), false), "fixture write failed");
        g_models = { path.string() };
        optiq_set_arch(optiq_arch_find("granitemoe"));
        optiq_set_recipe({ { "blk.0.ffn_gate_inp.weight", GGML_TYPE_F32 }, { "blk.1.ffn_gate_inp.weight", GGML_TYPE_F32 } }, {}, GGML_TYPE_Q4_K);   // the routers of a recipe with method fit
        check(g_arch != nullptr && g_arch->router == "ffn_gate_inp" && g_arch->router_norm == "ffn_norm", "the table of the architecture names the router and its norm");
        names_test(path.string());
        matrix_test(n, E, rv, nv);
        fit_test();
        offsets_test();
        offset_clip_test();
        gguf_free(file); ggml_free(ctx);
        std::filesystem::remove(path);
        puts("router test passed");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "router test failed: %s\n", e.what());
        if (file) gguf_free(file);
        if (ctx) ggml_free(ctx);
        std::filesystem::remove(path);
        return 1;
    }
}
