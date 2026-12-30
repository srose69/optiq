// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The starts of the search made by ggml, the ternary start, and where the finished rows go.
#include "internal.h"
#ifdef _WIN32
#include <io.h>
#endif

void emit(sink & k, const std::string & name, optiq_buffer<uint8_t> && q) {
    if (!k.dir.empty()) write_file(k.dir + "/" + name + ".q", q.data(), q.size());
    if (k.mem) (*k.mem)[name] = std::move(q);
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// A block of 256 weights of a ternary type (TQ1_0, TQ2_0): w = d t, t in {-1, 0, 1}, one fp16 d. ggml's quantizer takes d = max |x| and rounds, and
// it reads no importance. With an importance w_i of the weights (the diagonal of E a a' of the inputs) this is the exact minimum of
//     sum_i w_i (x_i - d t_i)^2
// over d and the trits: for a given d the best trits are sign(x_i) [|x_i| > d / 2], whose support is the k weights of largest |x| for some k; for a
// support S with A = sum_S w |x| and B = sum_S w, the gain over zero is 2 A d - B d^2. Its maximum is at the finite fp16 scale
// nearest A / B. Compare these gains across supports, then take the best trits for the winning scale. Zero total importance uses equal weights.
// END mathematical exposition.
static void ternary_block(const float * x, const float * w, uint8_t * blk, int oq) {
    float ones[256];
    double total = 0;
    for (int i = 0; i < 256; ++i) total += w[i];
    if (!(total > 0)) { std::fill(ones, ones + 256, 1.0f); w = ones; }
    int order[256];
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::sort(order, order + 256, [&](int a, int b) { return std::fabs(x[a]) > std::fabs(x[b]); });
    constexpr uint16_t max_half = 0x7bff;
    double A = 0, B = 0, best = 0;
    uint16_t dh = 0;
    for (int k = 0; k < 256; ++k) {
        const int i = order[k];
        A += double(w[i]) * std::fabs(x[i]);
        B += w[i];
        if (B <= 0 || A * A <= best * B) continue;

        const double optimum = std::min(A / B, 65504.0);
        uint16_t scale = ggml_fp32_to_fp16(float(optimum));
        double d = ggml_fp16_to_fp32(scale);
        // The conversion through float can round to an FP16 midpoint. Check the adjacent scale toward the optimum.
        if (d != optimum) {
            const uint16_t adjacent = d < optimum ? std::min<int>(scale + 1, max_half) : scale - 1;
            const double other = ggml_fp16_to_fp32(adjacent);
            if (std::abs(other - optimum) < std::abs(d - optimum)) {
                scale = adjacent;
                d = other;
            }
        }
        const double gain = d * (2 * A - B * d);
        if (gain > best) {
            best = gain;
            dh = scale;
        }
    }
    const float dr = ggml_fp16_to_fp32(dh);
    uint8_t q[256], ls[8], lm[8];
    for (int i = 0; i < 256; ++i) q[i] = dr > 0 && std::fabs(x[i]) > 0.5f * dr ? (x[i] > 0 ? 2 : 0) : 1;
    for (int j = 0; j < 8; ++j) { ls[j] = 1; lm[j] = 0; }
    oq_pack(oq, blk, q, ls, lm, dh, 0);
}

void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, optiq_buffer<uint8_t> & out, int qt) {
    const size_t rs = ggml_row_size((ggml_type) qt, n);
    out.resize(rs * nrow);
    uint8_t * const out_ptr = out.data();
    std::vector<float> flat;                                // the 2-bit types of ggml do not quantize without an importance of the weights: all equal then
    if (!imat && ggml_quantize_requires_imatrix((ggml_type) qt)) { flat.assign((size_t) n, 1.0f); imat = flat.data(); }
    // the ternary types with an importance: the exact minimum of the weighted error of every block (ternary_block); without it ggml's own
    const bool ternary = imat && (qt == GGML_TYPE_TQ1_0 || qt == GGML_TYPE_TQ2_0);
    const int oq = ternary ? oq_type_of(qt) : 0;
    const int64_t bb = ternary ? oq_fmt_of(oq).blk_bytes : 0;
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    const int64_t chunks = (nrow + 63) / 64;                 // no more threads than there are chunks of rows
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), chunks));
    auto work = [&]() {
        for (int64_t r; (r = next.fetch_add(64)) < nrow; ) {
            const int64_t m = std::min<int64_t>(64, nrow - r);
            if (!ternary) { ggml_quantize_chunk((ggml_type) qt, x + r * n, out_ptr + r * rs, 0, m, n, imat); continue; }
            for (int64_t i = r; i < r + m; ++i)
                for (int64_t b = 0; b < n / 256; ++b) ternary_block(x + i * n + b * 256, imat + b * 256, out_ptr + i * rs + b * bb, oq);
        }
    };
    for (int64_t i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto & t : th) t.join();
}

void dequant(const uint8_t * q, int64_t nrow, int64_t n, optiq_buffer<float> & out, int qt) {
    out.resize(nrow * n);
    ggml_get_type_traits((ggml_type) qt)->to_float(q, out.data(), nrow * n);
}

void write_file(const std::string & path, const void * p, size_t n) {
    const std::string temporary = path + ".tmp";
#ifdef _WIN32
    const auto dst_path = std::filesystem::u8path(path);
    const auto tmp_path = std::filesystem::u8path(temporary);
    FILE * f = _wfopen(tmp_path.c_str(), L"wb");
    if (!f) throw std::system_error(errno, std::generic_category(), temporary);
    try {
        if (fwrite(p, 1, n, f) != n || fflush(f) || _commit(_fileno(f)))
            throw std::system_error(errno ? errno : EIO, std::generic_category(), temporary);
        const int rc = fclose(f); f = nullptr;
        if (rc) throw std::system_error(errno, std::generic_category(), temporary);
        std::filesystem::rename(tmp_path, dst_path);
    } catch (...) {
        if (f) fclose(f);
        std::error_code ec; std::filesystem::remove(tmp_path, ec); throw;
    }
#else
    FILE * f = fopen(temporary.c_str(), "wb");
    if (!f) throw std::system_error(errno, std::generic_category(), temporary);
    try {
        if (fwrite(p, 1, n, f) != n || fflush(f) || fsync(fileno(f)))
            throw std::system_error(errno ? errno : EIO, std::generic_category(), temporary);
        const int rc = fclose(f); f = nullptr;
        if (rc) throw std::system_error(errno, std::generic_category(), temporary);
        std::filesystem::rename(temporary, path);
    } catch (...) {
        if (f) fclose(f);
        std::error_code ec; std::filesystem::remove(temporary, ec); throw;
    }
#endif
}
