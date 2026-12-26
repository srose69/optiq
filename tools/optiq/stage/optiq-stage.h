// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include "optiq-storage.h"
#include "optiq-engine.h"

struct optiq_arch;

// the inputs of the matmuls of one stage over the sample set, X [rows][C]; for expert weights ids [tokens][nu] is the
// router's choices for shared input rows, or one id per activation row (slot_routing).
// Batched matrix banks also use token-major/group-minor rows.
// Append-only expert rows; only the final partial segment has unused capacity.
struct optiq_expert_rows {
    static constexpr size_t segment_rows = 256;
    std::vector<optiq_buffer<float>> segments;
    std::vector<int32_t> tokens;
    optiq_buffer<float> contiguous;
    float * append(int32_t token, size_t width) {
        if (!width || width > SIZE_MAX / segment_rows) throw std::length_error("expert row width");
        const size_t row = tokens.size();
        if (row % segment_rows == 0) {
            segments.emplace_back();
            segments.back().resize_uninitialized(segment_rows * width);
        }
        tokens.push_back(token);
        float * dst = segments.back().data() + (row % segment_rows) * width;
        std::fill_n(dst, width, 0.0f);
        return dst;
    }
    float * row(size_t i, size_t width) {
        return segments.at(i / segment_rows).data() + (i % segment_rows) * width;
    }
    optiq_buffer<size_t> order;
    size_t stored_width = 0;
    const float * borrowed_rows = nullptr;
    static const float * logical_row(const void * context, int64_t i) {
        const auto & self = *static_cast<const optiq_expert_rows *>(context);
        const size_t physical = self.order.empty() ? size_t(i) : self.order[size_t(i)];
        if (self.borrowed_rows) return self.borrowed_rows + physical * self.stored_width;
        return self.segments[physical / segment_rows].data() + (physical % segment_rows) * self.stored_width;
    }
    static int64_t logical_span(const void * context, int64_t i, int64_t limit) {
        const auto & self = *static_cast<const optiq_expert_rows *>(context);
        const size_t physical = self.order.empty() ? size_t(i) : self.order[size_t(i)];
        const int64_t cap = self.borrowed_rows ? limit : std::min<int64_t>(limit, segment_rows - physical % segment_rows);
        if (self.order.empty()) return cap;
        int64_t count = 1;
        while (count < cap && self.order[size_t(i + count)] == physical + size_t(count)) ++count;
        return count;
    }
    optiq_activation_source source() const {
        return {this, logical_row, int(stored_width), logical_span};
    }
    // Sort only the logical index. Payload stays in its original segments.
    void prepare(size_t width, size_t padded) {
        if (segments.empty()) return;
        if (!width || padded < width || tokens.size() > SIZE_MAX / padded) throw std::length_error("expert extent");
        if (stored_width) {
            if (stored_width != width) throw std::length_error("expert width changed");
            return;
        }
        if (!std::is_sorted(tokens.begin(), tokens.end())) {
            order.resize_uninitialized(tokens.size());
            size_t * idx = order.data();
            std::iota(idx, idx + tokens.size(), size_t(0));
            std::sort(idx, idx + tokens.size(), [&](size_t a, size_t b) { return tokens[a] < tokens[b]; });
            optiq_buffer<int32_t> sorted;
            sorted.resize_uninitialized(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) sorted[i] = tokens[idx[i]];
            std::copy_n(static_cast<const optiq_buffer<int32_t> &>(sorted).data(), tokens.size(), tokens.data());
        }
        stored_width = width;
    }

};
struct optiq_dump {
    std::map<int32_t, optiq_expert_rows> experts;
    int64_t C = 0, ne1 = 0;
    optiq_buffer<float> X;
    // the rows of a matmul input in bf16 (X empty): a capture is compressed once its vanilla pairing is done (the distance from
    // the vanilla input is taken in fp32 before that); the engine reads them at half the size and widens them on the device
    optiq_buffer<uint16_t> Xb;
    size_t rows_values() const { return Xb.empty() ? X.size() : Xb.size(); }
    static float widen(uint16_t h) { const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
    static uint16_t narrow(float f) {                     // round to nearest even (a nan stays a nan)
        uint32_t u; std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return uint16_t(u >> 16);
    }
    // the rows [first, first + count) of width C as floats into dst
    void rows_f32(size_t first, size_t count, float * dst) const {
        const size_t c = size_t(C);
        if (Xb.empty()) { std::memcpy(dst, X.data() + first * c, count * c * sizeof(float)); return; }
        const uint16_t * s = Xb.data() + first * c;
        for (size_t i = 0; i < count * c; ++i) dst[i] = widen(s[i]);
    }
    template<class Parallel> void compress(Parallel && parallel) {
        if (X.empty() || !Xb.empty()) return;
        Xb.resize_uninitialized(X.size());
        const float * s = static_cast<const optiq_buffer<float> &>(X).data();
        uint16_t * d = Xb.data();
        parallel(X.size(), [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) d[i] = narrow(s[i]); });
        X.clear();
    }
    template<class Parallel> void expand(Parallel && parallel) {
        if (Xb.empty()) return;
        X.resize_uninitialized(Xb.size());
        const uint16_t * s = static_cast<const optiq_buffer<uint16_t> &>(Xb).data();
        float * d = X.data();
        parallel(Xb.size(), [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) d[i] = widen(s[i]); });
        Xb.clear();
    }
    optiq_buffer<uint16_t> Xh;           // BF16 reference rows; omitted when complete pairing permits delta_only
    // Routed reference capture can retain independently releasable BF16 rows.
    static constexpr size_t reference_segment_rows = 256;
    bool segmented_reference = false;
    size_t reference_values = 0;
    std::vector<optiq_buffer<uint16_t>> reference_segments;
    size_t reference_size() const { return segmented_reference ? reference_values : Xh.size(); }
    const uint16_t * reference_row(size_t r) const {
        return segmented_reference ? reference_segments.at(r / reference_segment_rows).data() + (r % reference_segment_rows) * size_t(C) : Xh.data() + r * size_t(C);
    }
    void clear_reference() { Xh.clear(); reference_segments.clear(); reference_values = 0; }
    optiq_buffer<uint16_t> delta;        // paired FP32 difference, rounded after subtraction; populated on reference dumps
    bool half = false;                   // X is empty, the rows are in Xh or delta
    bool delta_only = false;             // complete positional pairing: retain delta and shape, not reference activations
    size_t values() const { return half ? (delta_only ? delta.size() : reference_size()) : X.size(); }
    std::vector<int32_t> ids;
    int64_t nu = 0;
    int64_t token_stride = 1; // adjacent activation rows belonging to the same token (slots or static matrix groups)
    bool slot_routing = false; // ids are per activation row rather than a list of experts sharing one input row
    int64_t weight_rows = 0, weight_groups = 0; // optional logical matrix-bank shape for non-matmul dot products
    int sequence_length = 0; // 0: caller default, -1: unknown/inconsistent, >0: input rows per sequence
    size_t captured = 0; // decoder-owned append position; X is writer-owned until capture drains
};

// the dumps of a stage by name: in memory (filled by the capture) or, for what is not there, read from files
// <dir><name>.f32 / .shape / .ids / .idshape / .layout; .alias names a shared dump.
// Paired reference deltas and consumer geometry are passed in memory, not exported by capture-only mode.
struct optiq_pull_geometry {
    int head = 0;
    float rms_eps = 0;
    std::vector<uint8_t> groups; // one flag per head; empty means all groups are normalized
};

struct optiq_dumps {
    std::map<std::string, std::shared_ptr<optiq_dump>> mem;
    std::string dir;
    // Physical calibration token for each routed visit row (empty outside loop core).
    std::vector<int32_t> loop_tokens;
    size_t folded_tokens = 0;
    bool consume_group_inputs = false; // caller no longer needs visit-wise group payload
    // Co-adaptation: current quantized rows are the expansion point, not original weights.
    std::map<std::string, optiq_buffer<uint8_t>> current_rows;
    std::shared_ptr<const optiq_buffer<uint16_t>> exit_drift;
    std::map<std::string, float> writer_gain; // constant multiplier between a writer projection and its residual addition
    // a writer whose output reaches the residual through a causal convolution with a residual tap (per channel): the taps
    // [K][channels] and K; the distance of the stream is folded into the writer's units before the pull (optiq_conv)
    struct conv_geometry { std::vector<float> taps; int64_t K = 0, channels = 0; };
    std::map<std::string, conv_geometry> writer_conv;
    // the values of a gated delta product (a stage with `gdp`): the heads, the updates per token, the width of a value, and the first channel of the values in
    // the convolution of the state; the taps of that convolution are writer_conv["ssm_conv1d"]
    struct gdp_geometry { int64_t heads = 0, updates = 0, width = 0, first_channel = 0; } gdp;
    std::map<std::string, optiq_pull_geometry> pull; // consumer geometry is per tensor, even when inputs alias
};

extern std::vector<std::string> g_models;
// tokens of a sequence of the calibration: the dumps hold the sequences one after another, and the first token of each is never pulled to the vanilla
// output (0: unknown, the pull has no such guard)
extern int g_seq_len;
// the attention-residual block size of the model (0: none): a layer at a multiple of it starts a block and has no attention base
extern int g_block_size;
// the device the stage runs on (the fold of a writer behind a convolution runs there)
extern int g_device;

// Quantizes one architecture stage to a supported K, legacy or IQ ggml_type; qout is keyed by tensor name.
// and, when out_dir is not empty, are also written to <out_dir>/<name>.q
// ref (optional): the same dumps taken on the vanilla (bf16) model from the stream the vanilla model would have at this layer. A tensor is then
// fitted with local J on Aq, a vanilla RMS bound and a clipped reference pull in kappa2.
// MoE groups compare the summed output using reference routing. Calls are stage-serial (shared recipe/reference state).
int optiq_run_stage_buffered(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, optiq_buffer<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref = nullptr);

// starts reading the weights of the layer's stages in the background (bf16 to float and the plain quantization), in the order
// of the stages; a stage takes what is ready. Call it as early as the layer is known (the next layer's while this one runs)
void optiq_prefetch_layer(int layer, int qtype);
// waits for the prefetch threads and frees what was prepared and not taken; call it before main returns
void optiq_prefetch_clear();

// the architecture the stages belong to (the layer driver takes it from the loaded model, optiq-stage from the gguf)
void optiq_set_arch(const optiq_arch * a);
// the importance matrix of the calibration text (a common_imatrix, loaded by the driver): the start of the search of a K-quant
void optiq_set_imatrix(const void * imatrix);
#include <set>
void optiq_set_present(const std::set<std::string> * have);
const optiq_arch * optiq_arch_of_file(const std::string & path);

// the soft clamp of the relu^2 of the model (hparams.relu_clamp, 0: none): the derivative of the activation that the factor of the rows is made of
void optiq_set_relu_clamp(float limit);

// the recipe of the run: the ggml type of the tensors it names, the tensors left to the vanilla quantizer, and the type of the rest
void optiq_set_recipe(const std::map<std::string, int> & types, const std::set<std::string> & skip, int default_type);
int optiq_type_of(const std::string & tensor);
bool optiq_wanted(const std::string & tensor);
