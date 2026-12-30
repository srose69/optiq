// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-stage.h"
#include "../stage/capture/optiq-reference.h"
#include "../arch/arch.h"
#include "ggml.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>

static void check(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
int main() {
    const auto path = std::filesystem::temp_directory_path() / "optiq-matrix-bank-test.gguf";
    ggml_context * ctx = nullptr;
    gguf_context * file = nullptr;
    try {
        const int n = 256, rows = 4, groups = 2, T = 173;
        ctx = ggml_init({size_t(8) << 20, nullptr, false});
        check(ctx != nullptr, "tensor context failed");
        auto * batched = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, rows, groups);
        auto * dot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, groups);
        auto * dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n - 1, rows);
        auto * routed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, rows, groups);
        auto * shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        ggml_set_name(batched, "blk.0.attn_output_a.weight");
        ggml_set_name(dot, "blk.0.engram_gate.weight");
        ggml_set_name(dense, "blk.0.attn_output_b.weight");
        ggml_set_name(routed, "blk.0.ffn_down_exps.weight");
        ggml_set_name(shared, "blk.0.ffn_down_shexp.weight");
        std::mt19937 rng(8193); std::normal_distribution<float> normal(0, 0.15f);
        for (auto * tensor : {batched, dot, dense}) for (int64_t i = 0; i < ggml_nelements(tensor); ++i) static_cast<float *>(tensor->data)[i] = normal(rng);
        // Exactly Q8_0-representable rows isolate reference rounding from local
        // quantization error. The imatrix start must remain unchanged.
        for (auto * tensor : {routed, shared}) {
            auto * values = static_cast<float *>(tensor->data);
            std::fill(values, values + ggml_nelements(tensor), 0.f);
            for (int64_t r = 0; r < ggml_nelements(tensor) / n; ++r) values[r * n + r % rows] = 63.5f;
        }
        file = gguf_init_empty(); gguf_set_val_str(file, "general.architecture", "deepseek41");
        gguf_add_tensor(file, batched); gguf_add_tensor(file, dot); gguf_add_tensor(file, dense);
        gguf_add_tensor(file, routed); gguf_add_tensor(file, shared);
        check(gguf_write_to_file(file, path.string().c_str(), false), "fixture write failed");
        g_models = {path.string()}; optiq_set_arch(optiq_arch_find("deepseek41"));
        setenv("OPTIQ_STREAM", "1", 1); setenv("OPTIQ_TILE_MB", "1", 1); setenv("OPTIQ_SHRINK", "never", 1);
        for (bool direct : {false, true}) {
            optiq_dumps D;
            auto dump = std::make_shared<optiq_dump>();
            dump->C = n; dump->nu = 1; dump->slot_routing = true; dump->token_stride = groups;
            dump->sequence_length = T;
            dump->X.resize_uninitialized(size_t(T) * groups * n);
            dump->ids.resize(T * groups);
            for (int t = 0; t < T; ++t) for (int g = 0; g < groups; ++g) {
                const int r = t * groups + g; dump->ids[r] = g;
                for (int k = 0; k < n; ++k) dump->X[size_t(r) * n + k] = normal(rng);
            }
            const char * name = direct ? dot->name : batched->name;
            if (direct) { dump->weight_rows = 1; dump->weight_groups = groups; }
            D.mem[name] = dump;
            std::map<std::string, optiq_buffer<uint8_t>> q;
            check(optiq_run_stage_buffered(0, direct ? 2 : 6, 0, D, &q, "", GGML_TYPE_Q4_K) == 0, "matrix-bank stage failed");
            const int output_rows = direct ? groups : rows * groups;
            check(q.count(name) == 1 && q.at(name).size() == ggml_row_size(GGML_TYPE_Q4_K, n) * output_rows, "matrix bank lost or duplicated weight rows");
            std::vector<float> values(size_t(output_rows) * n);
            ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.at(name).data(), values.data(), values.size());
            for (float x : values) check(std::isfinite(x), "non-finite matrix-bank output");
        }

        // A non-block-aligned dense projection must accept a delta-only
        // reference, pad its delta (not nonexistent Xh), and produce exactly
        // the same search result as a reference retaining both BF16 buffers.
        std::vector<float> aq(size_t(T) * (n - 1)), av(aq.size());
        for (size_t i = 0; i < aq.size(); ++i) { av[i] = normal(rng); aq[i] = av[i] + float(int(i % 5) - 2) / 128; }
        optiq_buffer<uint8_t> full_result;
        for (bool delta_only : {false, true}) {
            optiq_dumps D, V;
            auto q = std::make_shared<optiq_dump>(), v = std::make_shared<optiq_dump>();
            q->C = v->C = n - 1; q->sequence_length = v->sequence_length = T;
            q->X.assign(aq.begin(), aq.end());
            v->half = true; v->delta_only = delta_only;
            optiq_reference::append(*v, q.get(), av.data(), 0, av.size(), av.size(),
                [](size_t count, auto && fn) { fn(0, count); });
            D.mem[dense->name] = q; V.mem[dense->name] = v;
            std::map<std::string, optiq_buffer<uint8_t>> result;
            check(optiq_run_stage_buffered(0, 7, 0, D, &result, "", GGML_TYPE_Q4_K, &V) == 0, "padded reference stage failed");
            check(v->C == n && v->values() == size_t(T) * n && v->delta.size() == v->values(), "reference padding lost its shape/delta");
            check(!delta_only || v->Xh.empty(), "delta-only padding allocated reference activations");
            for (int t = 0; t < T; ++t) {
                check(v->delta[size_t(t) * n + n - 1] == 0, "padded delta channel is nonzero");
                for (int k = 0; k < n - 1; ++k) {
                    const size_t i = size_t(t) * (n - 1) + k;
                    check(v->delta[size_t(t) * n + k] == optiq_reference::bf16(aq[i] - av[i]), "padding changed a paired delta");
                }
            }
            const auto & dense_result = result.at(dense->name);
            if (!delta_only) full_result = dense_result;
            else check(dense_result.size() == full_result.size() && std::equal(dense_result.begin(), dense_result.end(), full_result.begin()),
                       "delta-only reference changed the padded dense search result");
        }
        // Reordered routing must pair by token and expert, not by slot. The
        // shared expert exercises its separate input path at the same time.
        {
            optiq_dumps D, V;
            auto q = std::make_shared<optiq_dump>(), v = std::make_shared<optiq_dump>();
            auto qs = std::make_shared<optiq_dump>(), vs = std::make_shared<optiq_dump>();
            auto coeff = std::make_shared<optiq_dump>();
            q->C = v->C = qs->C = vs->C = n; q->nu = v->nu = groups;
            q->X.resize_uninitialized(size_t(T) * groups * n); v->half = vs->half = true;
            v->Xh.resize_uninitialized(q->X.size()); q->ids.resize(T * groups); v->ids.resize(T * groups);
            qs->X.resize_uninitialized(size_t(T) * n); vs->Xh.resize_uninitialized(qs->X.size());
            coeff->C = groups; coeff->X.assign(T * groups, 0.5f);
            for (int t = 0; t < T; ++t) {
                for (int slot = 0; slot < groups; ++slot) {
                    q->ids[t * groups + slot] = slot; v->ids[t * groups + slot] = groups - 1 - slot;
                    const float a = slot ? 6900.f : 1001.f;
                    for (int k = 0; k < n; ++k) {
                        q->X[(size_t(t) * groups + slot) * n + k] = a;
                        v->Xh[(size_t(t) * groups + groups - 1 - slot) * n + k] = optiq_reference::bf16(a);
                    }
                }
                for (int k = 0; k < n; ++k) { qs->X[size_t(t) * n + k] = 1001.f; vs->Xh[size_t(t) * n + k] = optiq_reference::bf16(1001.f); }
            }
            D.mem[routed->name] = q; V.mem[routed->name] = v;
            D.mem[shared->name] = qs; V.mem[shared->name] = vs;
            D.mem["moe_weights"] = V.mem["moe_weights"] = coeff;
            std::map<std::string, optiq_buffer<uint8_t>> result;
            check(optiq_run_stage_buffered(0, 11, 0, D, &result, "", GGML_TYPE_Q8_0, &V) == 0, "MoE reference precision stage failed");
            for (auto * tensor : {routed, shared}) {
                check(result.count(tensor->name) == 1, "MoE reference lost a member");
                std::vector<float> values(ggml_nelements(tensor));
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(result.at(tensor->name).data(), values.data(), values.size());
                check(std::equal(values.begin(), values.end(), static_cast<const float *>(tensor->data)),
                      "MoE compensated BF16 capture noise despite identical streams");
            }
        }
        gguf_free(file); file = nullptr; ggml_free(ctx); ctx = nullptr;
        std::filesystem::remove(path);
        puts("matrix banks and reference: grouped slices, delta-only padding, MoE BF16-noise floor, reordered routing and shared expert OK");
        return 0;
    } catch (const std::exception & e) {
        if (file) gguf_free(file); if (ctx) ggml_free(ctx);
        std::filesystem::remove(path);
        std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
    }
}
