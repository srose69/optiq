// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// OptiQ for one architecture stage: search K, legacy or IQ formats against the inputs
// dumped over the sample set (with the earlier stages already swapped in); optiq-layer calls it for every stage
//
//   optiq-stage --model shard1.gguf [--model shard2.gguf ...] --layer <L> --dump <dir/ad.> --out <dir> --stage <k> [--qtype q4_K]
//   optiq-stage --model ... --layer <L> --out <dir> --baseline plain|imat [--imatrix file] [--qtype q4_K]
//
// the stages of a layer are those of its architecture (arch/<name>/arch.cpp), in graph order. A stage of plain weights
// scores every weight at its own output; a group stage (the MoE down projections) scores the routed experts and the
// shared expert at the MoE output D = sum_k w_k D_k + g D_shexp with the real router weights w and shared expert gate g,
// members optimised in turn against the rest of the group.
// Writes <out>/<weight>.q (raw rows of --qtype, experts in order) and prints a report per weight.
#include "ggml.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "imatrix-loader.h"
#include "optiq-engine.h"
#include "../arch/arch.h"
#include "optiq-fmt.h"
#include "optiq-stage.h"
#include "optiq-progress.h"
#include "optiq-residual.h"
#include "optiq-conv-fold.h"
#include "optiq-reference.h"
#include "../optiq-license.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

struct wtensor {
    std::string name;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;     // ne0 is padded with zero channels to whole blocks of its type (ne0_orig before)
    int64_t ne0_orig = 0;
    optiq_buffer<float> data;          // ne2 x ne1 x ne0: a matrix as floats, all of it (the engine takes it whole)
    // a bank of experts (ne2 > 1) stays as the file has it (bf16, q8_0, mxfp4 ...: rows of ne0_src values of `type`), and the
    // rows of an expert are made floats when that expert is worked on: a bank as floats was 2-8 times the bytes of the file
    optiq_buffer<uint8_t> raw;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne0_src = 0;

    // rows [r0, r0 + count) of expert e (0 for a matrix) as floats, padded with zeros to ne0, into dst
    void rows(int64_t e, int64_t r0, int64_t count, float * dst) const {
        if (!data.empty()) {
            std::memcpy(dst, static_cast<const optiq_buffer<float> &>(data).data() + ((size_t) e * ne1 + r0) * ne0, (size_t) count * ne0 * sizeof(float));
            return;
        }
        const size_t rs = ggml_row_size(type, ne0_src);
        const uint8_t * src = static_cast<const optiq_buffer<uint8_t> &>(raw).data() + ((size_t) e * ne1 + r0) * rs;
        const auto * tr = ggml_get_type_traits(type);
        for (int64_t i = 0; i < count; ++i) {
            float * d = dst + (size_t) i * ne0;
            if (type == GGML_TYPE_F32) std::memcpy(d, src + (size_t) i * rs, (size_t) ne0_src * sizeof(float));
            else tr->to_float(src + (size_t) i * rs, d, ne0_src);
            std::fill(d + ne0_src, d + ne0, 0.0f);
        }
    }
    // the rows of expert e as floats: in place for a matrix, made into `tmp` for a bank kept as the file has it
    const float * expert(int64_t e, optiq_buffer<float> & tmp) const {
        if (!data.empty()) return static_cast<const optiq_buffer<float> &>(data).data() + (size_t) e * ne1 * ne0;
        tmp.resize_uninitialized((size_t) ne1 * ne0);
        rows(e, 0, ne1, tmp.data());
        return static_cast<const optiq_buffer<float> &>(tmp).data();
    }
};

std::vector<std::string> g_models;
int g_seq_len = 0;
int g_block_size = 0;
int g_device = 0;

// the importance matrix of the calibration text (llama-imatrix on the same Pansophia file and the same chunks): the start
// of the search of a K-quant is the quantization with it, as the stock quantizer would make it, where the matrix has the
// tensor (a tensor it does not have starts from the diagonal of E a^2 of its own inputs)
static const common_imatrix * g_imatrix = nullptr;
void optiq_set_imatrix(const void * imatrix) { g_imatrix = static_cast<const common_imatrix *>(imatrix); }

static const optiq_arch * g_arch = nullptr;     // the architecture of the model: its stages and graph nodes

void optiq_set_arch(const optiq_arch * a) { g_arch = a; }

static float g_relu_clamp = 0.0f;
void optiq_set_relu_clamp(float limit) { g_relu_clamp = limit; }

// the tensors the loaded model has (the layer driver sets it): a weight of the model that the weight files do not hold is an
// error, not something to skip
static const std::set<std::string> * g_have = nullptr;

void optiq_set_present(const std::set<std::string> * have) { g_have = have; }

static bool must_have(const std::string & name) { return g_have && g_have->count(name); }

// the architecture entry of a model file (general.architecture)
const optiq_arch * optiq_arch_of_file(const std::string & path) {
    gguf_init_params ip = { true, nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) return nullptr;
    const int64_t k = gguf_find_key(g, "general.architecture");
    const optiq_arch * a = k >= 0 ? optiq_arch_find(gguf_get_val_str(g, k)) : nullptr;
    gguf_free(g);
    return a;
}

static int g_qtype = GGML_TYPE_Q4_K;          // the quantization type of the tensors the recipe does not name

// the recipe: the type of a tensor, and the tensors it leaves to the vanilla quantizer (method plain or keep, or a type the
// search does not do)
static std::map<std::string, int> g_types;
static std::set<std::string> g_skip;
static int type_for(const std::string & name) { const auto it = g_types.find(name); return it != g_types.end() ? it->second : g_qtype; }
static bool wanted(const std::string & name) { return !g_skip.count(name); }

void optiq_set_recipe(const std::map<std::string, int> & types, const std::set<std::string> & skip, int default_type) {
    g_types = types;
    g_skip = skip;
    g_qtype = default_type;
    ggml_quantize_init((ggml_type) g_qtype);
    for (const auto & kv : g_types) ggml_quantize_init((ggml_type) kv.second);
}
int optiq_type_of(const std::string & name) { return type_for(name); }
bool optiq_wanted(const std::string & name) { return wanted(name); }

static int oq_type_of(int ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_Q2_K: return OQ_Q2_K;
        case GGML_TYPE_Q3_K: return OQ_Q3_K;
        case GGML_TYPE_Q5_K: return OQ_Q5_K;
        case GGML_TYPE_Q6_K: return OQ_Q6_K;
        case GGML_TYPE_Q4_0: return OQ_Q4_0;
        case GGML_TYPE_Q4_1: return OQ_Q4_1;
        case GGML_TYPE_Q5_0: return OQ_Q5_0;
        case GGML_TYPE_Q5_1: return OQ_Q5_1;
        case GGML_TYPE_Q8_0: return OQ_Q8_0;
        case GGML_TYPE_IQ4_NL: return OQ_IQ4_NL;
        case GGML_TYPE_IQ4_XS: return OQ_IQ4_XS;
        case GGML_TYPE_MXFP4: return OQ_MXFP4;
        case GGML_TYPE_IQ2_XXS: return OQ_IQ2_XXS;
        case GGML_TYPE_IQ2_XS:  return OQ_IQ2_XS;
        case GGML_TYPE_IQ2_S:   return OQ_IQ2_S;
        case GGML_TYPE_IQ3_XXS: return OQ_IQ3_XXS;
        case GGML_TYPE_IQ3_S:   return OQ_IQ3_S;
        default:             return OQ_Q4_K;
    }
}

// Join already launched workers even if a later thread launch throws.
struct stage_thread_join {
    std::vector<std::thread> & threads;
    ~stage_thread_join() noexcept {
        for (auto & t : threads) if (t.joinable()) t.join();
    }
};

// fn(begin, end) over contiguous ranges of [0, n) on all hardware threads
template <class F>
static void par_for(int64_t n, F fn, int64_t min_chunk = 1) {
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), n / std::max<int64_t>(min_chunk, 1)));
    if (nt <= 1) {
        fn((int64_t) 0, n);
        return;
    }
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    const int64_t per = (n + nt - 1) / nt;
    for (int64_t i = 0; i < nt; ++i) {
        const int64_t b = i * per, e = std::min(n, b + per);
        if (b < e) th.emplace_back([=, &fn]() { fn(b, e); });
    }
    for (auto & t : th) t.join();
}

// pread of a whole range on all threads
static bool read_par(const std::string & path, size_t off, void * dst, size_t n) {
    FILE * probe = fopen(path.c_str(), "rb");
    if (!probe) return false;
    const int fd = fileno(probe);
    std::atomic<bool> ok{true};
    par_for((int64_t) n, [&](int64_t b, int64_t e) {
        size_t done = 0;
        while ((int64_t) done < e - b) {
            const ssize_t r = pread(fd, (char *) dst + b + done, (size_t) (e - b) - done, (off_t) (off + b + done));
            if (r <= 0) { ok = false; return; }
            done += (size_t) r;
        }
    }, 1 << 22);
    fclose(probe);
    return ok;
}

// Where every tensor of the weight files is: the file, the offset of its bytes, its type and shape. The headers of the files
// are read once (a header holds the whole metadata, the vocabulary too: reading it again for every tensor of every shard
// took seconds per layer on a model of many shards)
struct weight_location { std::string path; size_t offset = 0; ggml_type type = GGML_TYPE_F32; int64_t ne[4] = { 1, 1, 1, 1 }; };
static const weight_location * locate_weight(const std::string & name) {
    static std::mutex mu;
    static std::map<std::string, weight_location> index;
    static size_t indexed = 0;                              // the files of g_models already in the index
    std::lock_guard<std::mutex> lk(mu);
    for (; indexed < g_models.size(); ++indexed) {
        const std::string & path = g_models[indexed];
        ggml_context * ctx = nullptr;
        gguf_init_params ip = { true, &ctx };
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), ip), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ctx, ggml_free);
        if (!g) throw std::runtime_error("cannot read the weight file " + path);
        for (int64_t id = 0; id < gguf_get_n_tensors(g.get()); ++id) {
            const char * tn = gguf_get_tensor_name(g.get(), id);
            const ggml_tensor * t = ggml_get_tensor(tensors.get(), tn);
            if (!t || index.count(tn)) continue;            // the first file that has a tensor is the one it is read from
            weight_location & l = index[tn];
            l.path = path;
            l.offset = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), id);
            l.type = t->type;
            for (int i = 0; i < 4; ++i) l.ne[i] = t->ne[i];
        }
    }
    const auto it = index.find(name);
    return it == index.end() ? nullptr : &it->second;
}

static bool load_weight(const std::string & name, wtensor & w) {
    if (const weight_location * l = locate_weight(name)) {
        w.name = name; w.ne0 = l->ne[0]; w.ne1 = l->ne[1]; w.ne2 = l->ne[2] * l->ne[3];
        const size_t ne = size_t(l->ne[0] * l->ne[1] * l->ne[2] * l->ne[3]);
        optiq_buffer<uint8_t> raw(ggml_row_size(l->type, l->ne[0]) * (ne / size_t(l->ne[0])));
        if (!read_par(l->path, l->offset, raw.data(), raw.size())) return false;
        const auto * tr = ggml_get_type_traits(l->type);
        if (l->type != GGML_TYPE_F32 && !tr->to_float) throw std::runtime_error(name + ": no conversion from " + ggml_type_name(l->type));
        if (w.ne2 > 1) {
            // a bank of experts: as the file has it, the rows of an expert are made floats when it is worked on
            w.ne0_orig = w.ne0_src = w.ne0;
            const int64_t blck = ggml_blck_size((ggml_type) type_for(name));
            w.ne0 = (w.ne0 + blck - 1) / blck * blck;
            w.raw = std::move(raw);
            w.type = l->type;
            return true;
        }
        w.data.resize(ne);
        if (l->type == GGML_TYPE_F32) memcpy(w.data.data(), raw.data(), ne * 4);
        else {
            // whole rows per task so that block types (q8_0, mxfp4 sources too) convert on block boundaries
            const int64_t row = l->ne[0], nrow = (int64_t) ne / row, tsz = ggml_row_size(l->type, row);
            const uint8_t * src = raw.data();
            float * dst = w.data.data();
            par_for(nrow, [&](int64_t b, int64_t e) { tr->to_float(src + b * tsz, dst + b * row, (e - b) * row); });
        }
        w.ne0_orig = w.ne0;
        const int64_t blck = ggml_blck_size((ggml_type) type_for(name));      // 256 for the K types, 32 for the legacy ones
        if (w.ne0 % blck != 0) {
            // the K-quants store whole super-blocks: the rows are padded with zero channels (the inputs get the same zero
            // channels, so the padded weights change neither the output error nor its Gram matrix)
            const int64_t n0 = (w.ne0 + blck - 1) / blck * blck, rows = w.ne1 * w.ne2;
            optiq_buffer<float> padded((size_t) rows * n0, 0.0f);
            float * dst = padded.data();
            const float * src = static_cast<const wtensor &>(w).data.data();
            par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(dst + r * n0, src + r * w.ne0, (size_t) w.ne0 * 4); });
            w.data = std::move(padded);
            w.ne0 = n0;
        }
        return true;
    }
    return false;
}

// the inputs of a weight with padded rows get the same zero channels (once: dumps shared by several weights are padded together)
static void pad_dump(optiq_dump & d, int64_t n) {
    if (d.C >= n) return;
    if (!d.delta.empty()) {
        const size_t values = d.values();
        if (d.delta.size() == values) {
            const int64_t rows = (int64_t) values / d.C;
            optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
            const auto & delta = d.delta;
            for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, delta.data() + r * d.C, (size_t) d.C * 2);
            d.delta = std::move(padded);
        } else d.delta.clear();
    }
    if (d.half && d.delta_only) { d.C = n; return; }
    if (d.half && d.segmented_reference) {
        size_t remaining = d.reference_values / d.C;
        for (auto & segment : d.reference_segments) {
            optiq_buffer<uint16_t> padded(optiq_dump::reference_segment_rows * size_t(n), uint16_t(0));
            const auto & src = static_cast<const optiq_buffer<uint16_t> &>(segment);
            for (size_t r = 0; r < std::min(remaining, optiq_dump::reference_segment_rows); ++r)
                memcpy(padded.data() + r * n, src.data() + r * d.C, size_t(d.C) * 2);
            remaining -= std::min(remaining, optiq_dump::reference_segment_rows);
            segment = std::move(padded);
        }
        d.reference_values = d.reference_values / d.C * n;
        d.C = n;
        return;
    }
    if (d.half) {                                         // a dump of the vanilla reference: the rows in bf16 (a zero is a zero in both)
        const int64_t rows = (int64_t) d.Xh.size() / d.C;
        optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
        for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.Xh.data() + r * d.C, (size_t) d.C * 2);
        d.Xh = std::move(padded);
        d.C = n;
        return;
    }
    if (!d.Xb.empty()) {                                  // the compressed rows of a capture (bf16)
        const int64_t rows = (int64_t) d.Xb.size() / d.C;
        optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
        const uint16_t * src = static_cast<const optiq_buffer<uint16_t> &>(d.Xb).data();
        uint16_t * dst = padded.data();
        par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(dst + r * n, src + r * d.C, (size_t) d.C * 2); }, 1024);
        d.Xb = std::move(padded);
        d.C = n;
        return;
    }
    const int64_t rows = (int64_t) d.X.size() / d.C;
    optiq_buffer<float> padded((size_t) rows * n, 0.0f);
    for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.X.data() + r * d.C, (size_t) d.C * 4);
    d.X = std::move(padded);
    d.C = n;
}

// What depends on the weights only is done ahead, by a background thread, while the capture and the device work (the CPU is
// idle then): the bf16 weights as float and their plain quantization (the second start of the engine, which does not see
// the activations). A stage takes what is ready (waits for what is being made, makes what nobody asked for)
struct prepared {
    wtensor w;
    int qt = 0;                           // the ggml type of its quantization
    const optiq_buffer<uint8_t> * current = nullptr; // borrowed from stage-owned rollback rows
    const optiq_buffer<uint8_t> & plain_rows() const { return current ? *current : plain; }
    optiq_buffer<uint8_t> plain;           // quantize_chunk without an imatrix of all rows of w (experts one after the other)
};
static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, optiq_buffer<uint8_t> & out, int qt);
static std::mutex g_prep_mu;
static std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> g_prep;
static std::vector<std::future<void>> g_prep_threads;

static std::shared_ptr<prepared> prepare_tensor(const std::string & name) {
    auto p = std::make_shared<prepared>();
    if (!load_weight(name, p->w)) return nullptr;
    p->qt = type_for(name);
    if (!p->w.data.empty()) {
        quantize_rows(p->w.data.data(), p->w.ne1 * p->w.ne2, p->w.ne0, nullptr, p->plain, p->qt);
        return p;
    }
    // a bank kept as the file has it: an expert at a time as floats, into its place in the plain rows
    const size_t rb = ggml_row_size((ggml_type) p->qt, p->w.ne0) * (size_t) p->w.ne1;
    p->plain.resize_uninitialized(rb * (size_t) p->w.ne2);
    optiq_buffer<float> x;
    optiq_buffer<uint8_t> q;
    for (int64_t e = 0; e < p->w.ne2; ++e) {
        quantize_rows(p->w.expert(e, x), p->w.ne1, p->w.ne0, nullptr, q, p->qt);
        std::memcpy(p->plain.data() + (size_t) e * rb, q.data(), rb);
    }
    return p;
}

static void put_tensor(const std::string & name, std::shared_ptr<prepared> p) {
    std::promise<std::shared_ptr<prepared>> pr;
    pr.set_value(std::move(p));
    std::lock_guard<std::mutex> lk(g_prep_mu);
    g_prep[name] = pr.get_future().share();
}

static std::shared_ptr<prepared> take_tensor_original(const std::string & name) {
    std::shared_future<std::shared_ptr<prepared>> f;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        auto it = g_prep.find(name);
        if (it != g_prep.end()) { f = it->second; g_prep.erase(it); }
    }
    return f.valid() ? f.get() : prepare_tensor(name);
}

// Read only the GGUF tensor descriptor. The expansion point is the installed
// quantized tensor, not a new quantization of the original weight payload.
static bool load_weight_geometry(const std::string & name, wtensor & w) {
    const weight_location * l = locate_weight(name);
    if (!l) return false;
    w.name = name;
    w.ne0_orig = w.ne0 = l->ne[0];
    w.ne1 = l->ne[1];
    w.ne2 = l->ne[2] * l->ne[3];
    return true;
}

static std::shared_ptr<prepared> prepare_current_tensor(const std::string & name, const optiq_buffer<uint8_t> & q) {
    auto p = std::make_shared<prepared>();
    if (!load_weight_geometry(name, p->w)) throw std::runtime_error("missing current weight geometry: " + name);
    p->qt = type_for(name);
    auto & w = p->w;
    const auto type = (ggml_type) p->qt;
    const auto * tr = ggml_get_type_traits(type);
    const int64_t block = ggml_blck_size(type);
    if (!tr || !tr->to_float || block <= 0 || w.ne0 <= 0 || w.ne1 <= 0 || w.ne2 <= 0 ||
        w.ne0 > std::numeric_limits<int64_t>::max() - (block - 1) ||
        w.ne1 > std::numeric_limits<int64_t>::max() / w.ne2)
        throw std::runtime_error("invalid current weight geometry: " + name);
    w.ne0 = ((w.ne0 + block - 1) / block) * block;
    const int64_t rows = w.ne1 * w.ne2;
    const size_t rs = ggml_row_size(type, w.ne0);
    if (!rs || q.size() % rs || q.size() / rs != (size_t) rows ||
        rows > std::numeric_limits<int64_t>::max() / w.ne0 ||
        (size_t) rows > SIZE_MAX / sizeof(float) / (size_t) w.ne0)
        throw std::runtime_error("current row geometry mismatch: " + name);
    p->current = &q;
    if (w.ne2 > 1) {
        // a bank: its current rows as they are, made floats an expert at a time (as a bank of the file)
        w.raw = q;
        w.type = type;
        w.ne0_src = w.ne0;
        return p;
    }
    w.data.resize((size_t) rows * w.ne0);
    float * dst = w.data.data();
    // Each task starts at a quantized row boundary. Decode directly into the
    // final padded FP32 weight buffer, without an original-weight allocation.
    par_for(rows, [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r)
            tr->to_float(q.data() + (size_t) r * rs, dst + (size_t) r * w.ne0, w.ne0);
    }, 64);
    p->current = &q;
    return p;
}

static const optiq_dumps * g_current = nullptr;
static std::shared_ptr<prepared> take_tensor(const std::string & name) {
    if (g_current) {
        const auto it = g_current->current_rows.find(name);
        if (it != g_current->current_rows.end()) {
            // Do not consume a prefetched original as the expansion point.
            { std::lock_guard<std::mutex> lk(g_prep_mu); g_prep.erase(name); }
            return prepare_current_tensor(name, it->second);
        }
    }
    return take_tensor_original(name);
}

using dumpf = optiq_dump;

static bool load_dump(const std::string & pfx, dumpf & d) {
    std::ifstream sh(pfx + ".shape");
    if (!sh) return false;
    std::vector<std::array<int64_t, 3>> shapes;
    int64_t a, b, c;
    while (sh >> a >> b >> c) shapes.push_back({a, b, c});
    d.C = shapes[0][0]; d.ne1 = shapes[0][1];
    {
        std::ifstream f(pfx + ".f32", std::ios::binary | std::ios::ate);
        const size_t bytes = f.tellg();
        d.X.resize_uninitialized(bytes / 4);
        if (!read_par(pfx + ".f32", 0, d.X.data(), bytes)) return false;
    }
    std::ifstream is(pfx + ".idshape");
    if (is) {
        std::vector<std::pair<int64_t, int64_t>> ish;
        while (is >> a >> b) ish.push_back({a, b});
        d.nu = ish[0].first;
        const int64_t nt = ish[0].second;
        std::ifstream fi(pfx + ".ids", std::ios::binary | std::ios::ate);
        const size_t ib = fi.tellg();
        std::vector<int32_t> raw(ib / 4);
        if (!read_par(pfx + ".ids", 0, raw.data(), ib)) return false;
        const int64_t per = (int64_t) raw.size() / (int64_t) ish.size();
        const int64_t stride = nt > 1 ? (per - d.nu) / (nt - 1) : d.nu;
        d.ids.resize(ish.size() * nt * d.nu);
        par_for((int64_t) ish.size(), [&](int64_t b0, int64_t b1) {
            for (int64_t bch = b0; bch < b1; ++bch)
                for (int64_t t = 0; t < nt; ++t)
                    for (int64_t k = 0; k < d.nu; ++k) d.ids[(bch * nt + t) * d.nu + k] = raw[bch * per + t * stride + k];
        });
    }
    std::ifstream meta(pfx + ".layout");
    if (meta) meta >> d.token_stride >> d.slot_routing >> d.weight_rows >> d.weight_groups >> d.sequence_length;
    return true;
}

// weights fed by the same node of the graph (gate and up of the experts, of the shared expert) share one dump: in memory
// the same object, on disk the dump of the second is only <prefix>.alias with the prefix of the first
static std::shared_ptr<dumpf> get_dump(optiq_dumps & D, const std::string & name) {
    auto it = D.mem.find(name);
    if (it != D.mem.end()) return it->second;
    std::string pfx = D.dir + name, key = pfx;
    {
        std::ifstream a(pfx + ".alias");
        std::string t;
        if (a && std::getline(a, t) && !t.empty()) key = t;
    }
    for (auto & kv : D.mem) {                        // an alias of something already loaded
        if (D.dir + kv.first == key) { D.mem[name] = kv.second; return kv.second; }
    }
    auto d = std::make_shared<dumpf>();
    if (!load_dump(key, *d)) return nullptr;
    D.mem[name] = d;
    return d;
}

// The vanilla reference of the stage being run (optiq_run_stage_buffered sets it, null without): the dumps of the same nodes taken on the bf16 model
// from the stream it would have without the quantization of the layers before this one, in bf16
static const optiq_dumps * g_ref = nullptr;

static inline float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// any dump of the reference by name (the router weights and the gate of the shared expert are small and stay in float)
static std::shared_ptr<optiq_dump> ref_find(const std::string & name) {
    if (!g_ref) return nullptr;
    const auto it = g_ref->mem.find(name);
    return it == g_ref->mem.end() ? nullptr : it->second;
}

// the dump of a node of the reference in bf16 (padded to `width` like the dump it is paired with), null when the reference has none
static std::shared_ptr<optiq_dump> ref_dump(const std::string & name, int64_t width) {
    auto d = ref_find(name);
    if (!d || !d->half) return nullptr;
    if (width > 0) pad_dump(*d, width);
    return d;
}

static inline uint16_t float_to_bf16(float f) {                    // round to nearest even
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);       // nan stays a nan
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// A minus the input of the same tensor on the vanilla stream, row for row, in bf16: the difference is small against the activations, and the
// engine reads it in tiles and widens it on the device (null: no reference for it, the tensor is fitted as before)
static std::shared_ptr<const optiq_buffer<uint16_t>> make_delta(const optiq_dump & dq, const std::string & name) {
    const auto dv = ref_dump(name, dq.C);
    if (!dv) return nullptr;
    if (dv->C != dq.C || dv->values() != dq.rows_values()) {
        fprintf(stderr, "%s: the vanilla reference has %zu values of width %lld, the dump %zu of width %lld: the tensor is fitted without the pull\n",
                name.c_str(), dv->values(), (long long) dv->C, dq.rows_values(), (long long) dq.C);
        return nullptr;
    }
    if (dv->delta.size() != dq.rows_values()) {
        fprintf(stderr, "%s: no complete paired FP32 input difference: the tensor is fitted without the pull\n", name.c_str());
        return nullptr;
    }
    return std::shared_ptr<const optiq_buffer<uint16_t>>(dv, &dv->delta);
}

// The distance of the carried stream from the vanilla one at the place where the tensor writes into it, [T][R] in bf16, R the output width of the
// tensor (null: the tensor does not close a block or the distance is not known there). The tensor that closes the attention (convolution) block
// writes where the stream entered the layer; the one that closes the feed-forward block (the dense down projection, the MoE group) where it was after
// the attention block, which the capture took from the graph on both streams.
// With hyper-connections the stream is hc channels sets wide and the block output y is written into every one of them with a weight w_s of its own
// after the block it is d_s + wq_s D + (wq_s-wv_s)y. Fold both the incoming drift and the injection-weight error into S so that the energy is
// W2 (D+S)^2 + const. W2's token weighting is not included in the search. `y` is the reference block output, before scatter.
template<class Get>
static std::shared_ptr<const optiq_buffer<uint16_t>> fold_streams(Get && get, int64_t C, int64_t R, int64_t T,
    const optiq_dump * w, const optiq_dump * v = nullptr, const optiq_dump * y = nullptr) {
    auto s = std::make_shared<optiq_buffer<uint16_t>>();
    s->resize_uninitialized((size_t) (T * R));
    uint16_t * o = s->data();
    if (!w) {
        par_for(T * R, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; ++i) o[i] = float_to_bf16(get(i / R, i % R)); }, 1 << 16);
        return s;
    }
    const int64_t hc = C / R;
    par_for(T, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const float * ws = w->X.data() + t * hc;
            const float * vs = v->X.data() + t * hc;
            const optiq_residual::scatter scatter(ws, vs, hc);
            for (int64_t r = 0; r < R; ++r) {
                o[t * R + r] = float_to_bf16(scatter.correction([&](int64_t k) { return get(t, k * R + r); }, y->X[t * R + r]));
            }
        }
    }, 16);
    return s;
}

// the weights of block k (0: attention, 1: feed-forward) of the quantized model, when the streams are hc wide
static const optiq_dump * hc_weights(const optiq_dumps & D, int k, int64_t C, int64_t R, int64_t T) {
    if (C % R != 0) return nullptr;
    const auto it = D.mem.find("hc_post_w." + std::to_string(k));
    if (it == D.mem.end() || it->second->X.size() != (size_t) (T * (C / R))) return nullptr;
    return it->second.get();
}

static bool hc_reference(int k, int64_t C, int64_t R, int64_t T, const optiq_dump * & v, const optiq_dump * & y) {
    if (C == R && g_arch->hc_weight_node.empty()) return true;
    if (!g_ref) return false;
    v = hc_weights(*g_ref, k, C, R, T);
    const auto output = ref_find("hc_block_out." + std::to_string(k));
    y = output.get();
    return v && y && !y->half && y->C == R && y->X.size() == (size_t) (T * R);
}

static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name);

// Paired base snapshots include PLE and, for mHC, the independently evaluated
// comb matrices. Layer-entry drift alone is not in this insertion-point frame.
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_hc(const optiq_dumps & D, int k, int64_t R, int64_t T) {
    const std::string name = "hc_residual." + std::to_string(k);
    const auto q = D.mem.find(name);
    const auto v = ref_find(name);
    if (R <= 0 || T <= 0 || q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || C % R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, k, C, R, T), * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(k, C, R, T, vw, y)) return nullptr;
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

static std::shared_ptr<const optiq_buffer<uint16_t>> drift_mid(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name) {
    if (g_arch->ffn_at_entry) return drift_attn(D, R, T, name);
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 1, R, T);
    if (!g_ref) return nullptr;
    const auto q = D.mem.find("stream_mid");
    const auto v = ref_find("stream_mid");
    if (q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, 1, C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if ((C != R && !w) || !hc_reference(1, C, R, T, vw, y)) return nullptr;
    if (C == R && !w) return std::shared_ptr<const optiq_buffer<uint16_t>>(v, &v->delta);
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// the distance the stream entered the layer with (the block output is written into the stream there)
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name) {
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 0, R, T);
    if (!g_arch->entry_node.empty()) {
        // the attention writer writes onto a base of its own (the stream before the layer's mix and controls): its distance (in
        // a looped core, at the last visit: the summed output of the visits takes back what is left there). A block start has no such base (the earlier stream joins the mixed blocks and is not written onto): it
        // takes back nothing, which is known from the layer index, not from a capture that happens to be missing
        const std::shared_ptr<const optiq_dump> e = ref_find("stream_entry");
        int layer = -1;
        if (name.size() > 4 && name.compare(0, 4, "blk.") == 0) layer = atoi(name.c_str() + 4);
        const int bs = g_block_size;
        const bool block_start = layer >= 0 && bs > 0 && layer % bs == 0;
        if (e) {
            if (e->half && e->C == R && e->delta.size() == (size_t) (T * R)) return std::shared_ptr<const optiq_buffer<uint16_t>>(e, &e->delta);
            throw std::runtime_error(name + ": the attention base was captured with another shape than the tensor (" + std::to_string(e->C) + " x " +
                                     std::to_string(e->delta.size() / (size_t) std::max<int64_t>(1, e->C)) + ", the tensor " + std::to_string(R) + " x " + std::to_string(T) + ")");
        }
        if (!block_start) throw std::runtime_error(name + ": the attention base of the layer was not captured (layer " + std::to_string(layer) + ", block size " + std::to_string(bs) + ")");
        return nullptr;
    }
    const std::shared_ptr<const optiq_dump> d = ref_find("stream_drift");
    if (!d && g_ref) {
        // The first layer can have zero entry drift but already changed HC weights.
        const auto weights = D.mem.find("hc_post_w.0");
        if (weights == D.mem.end() || T <= 0 || weights->second->X.size() % T) return nullptr;
        const int64_t C = (int64_t) (weights->second->X.size() / T) * R;
        const optiq_dump * w = hc_weights(D, 0, C, R, T), * vw = nullptr, * y = nullptr;
        if (!w || !hc_reference(0, C, R, T, vw, y)) return nullptr;
        return fold_streams([](int64_t, int64_t) { return 0.0f; }, C, R, T, w, vw, y);
    }
    if (!d || !d->half || d->C < R || d->Xh.size() != (size_t) (T * d->C)) return nullptr;
    if (d->C == R) return std::shared_ptr<const optiq_buffer<uint16_t>>(d, &d->Xh);
    const optiq_dump * w = hc_weights(D, 0, d->C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(0, d->C, R, T, vw, y)) return nullptr;
    const int64_t C = d->C;
    const uint16_t * b = d->Xh.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// Express a residual-stream distance in the raw writer's output units. A constant
// residual multiplier scales the complete energy by gain^2, leaving its minimizer unchanged.
// A writer behind a causal convolution with a residual tap takes back, per channel, what the convolution spreads over
// the next K positions: the fold is the ggml convolution itself (the adjoint window), on the device of the stage
// (optiq_conv::fold); the sequences (g_seq_len tokens) are folded separately
static std::shared_ptr<const optiq_buffer<uint16_t>> fold_conv_writer(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                                      const optiq_dumps::conv_geometry & conv, int64_t R, int64_t T) {
    if (!drift) return nullptr;
    if (conv.K <= 0 || conv.channels != R || (int64_t) conv.taps.size() != conv.K * R || g_seq_len <= 0 || T % g_seq_len || drift->size() != size_t(T * R)) throw std::runtime_error("invalid convolution fold geometry");
    auto s = std::make_shared<optiq_buffer<uint16_t>>();
    s->resize_uninitialized((size_t) (T * R));
    const std::unique_ptr<std::remove_pointer_t<ggml_backend_t>, decltype(&ggml_backend_free)>
        backend(ggml_backend_cuda_init(std::max(0, g_device)), ggml_backend_free);
    if (!backend || !optiq_conv::fold{backend.get()}(drift->data(), conv.taps.data(), R, conv.K, g_seq_len, T, s->data())) {
        throw std::runtime_error("convolution fold failed on device " + std::to_string(g_device));
    }
    return s;
}

static void require_finite_exit_drift(const optiq_buffer<uint16_t> & drift) {
    for (const uint16_t h : drift)
        if ((h & 0x7f80u) == 0x7f80u)
            throw std::runtime_error("non-finite BF16 writer drift");
}

static std::shared_ptr<const optiq_buffer<uint16_t>> writer_units(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                               const optiq_dumps & D, const std::string & name, int64_t R, int64_t T) {
    if (drift && (R <= 0 || T <= 0 || drift->size() != size_t(R)*size_t(T))) throw std::runtime_error("writer drift geometry mismatch: " + name);
    const auto conv = D.writer_conv.find(name);
    if (drift && conv != D.writer_conv.end()) {
        drift = fold_conv_writer(drift, conv->second, R, T);
    }
    const auto gain = D.writer_gain.find(name);
    if (!drift) return nullptr;
    if (gain == D.writer_gain.end() || gain->second == 1) {
        require_finite_exit_drift(*drift);
        return drift;
    }
    if (!std::isfinite(gain->second) || gain->second == 0) return nullptr;
    auto scaled = std::make_shared<optiq_buffer<uint16_t>>(); scaled->resize_uninitialized(drift->size());
    uint16_t * out = scaled->data();
    par_for((int64_t) drift->size(), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) out[i] = float_to_bf16(bf16_to_float((*drift)[i]) / gain->second);
    }, 1 << 16);
    require_finite_exit_drift(*scaled);
    return scaled;
}

static std::shared_ptr<const optiq_buffer<uint16_t>> make_drift(const optiq_dumps & D, const std::string & name, int64_t R, int64_t T) {
    if (D.exit_drift) { if (D.exit_drift->size()!=size_t(R*T)) throw std::runtime_error("coadaptation drift shape mismatch"); return writer_units(D.exit_drift,D,name,R,T); }
    if (!g_ref) return nullptr;
    auto matches = [&](const std::vector<std::string> & writers) {
        for (const auto & w : writers) {
            const std::string suffix = "." + w + ".weight";
            if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) return true;
        }
        return false;
    };
    if (matches(g_arch->attention_writers)) return writer_units(drift_attn(D, R, T, name), D, name, R, T);
    return matches(g_arch->feedforward_writers) ? writer_units(drift_mid(D, R, T, name), D, name, R, T) : nullptr;
}

// 1 on the first token of every sequence of a dump of T tokens (the rows `rows` of it when given), null without a sequence length
static std::shared_ptr<const optiq_buffer<uint8_t>> first_tokens(int64_t T, const std::vector<int64_t> * rows = nullptr, int sequence_length = 0) {
    const int seq = sequence_length ? sequence_length : g_seq_len;
    if (seq <= 0) return nullptr;
    auto f = std::make_shared<optiq_buffer<uint8_t>>(rows ? rows->size() : (size_t) T, 0);
    for (size_t i = 0; i < f->size(); ++i) (*f)[i] = ((rows ? (*rows)[i] : (int64_t) i) % seq) == 0;
    return f;
}

// where the quantized rows go: memory for the caller, files when asked
struct sink {
    std::map<std::string, optiq_buffer<uint8_t>> * mem = nullptr;
    std::string dir;
};

static void write_file(const std::string & path, const void * p, size_t n);

static void emit(sink & k, const std::string & name, optiq_buffer<uint8_t> && q) {
    if (!k.dir.empty()) write_file(k.dir + "/" + name + ".q", q.data(), q.size());
    if (k.mem) (*k.mem)[name] = std::move(q);
}

static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, optiq_buffer<uint8_t> & out, int qt) {
    const size_t rs = ggml_row_size((ggml_type) qt, n);
    out.resize(rs * nrow);
    uint8_t * const out_ptr = out.data();
    std::vector<float> flat;                                // the 2-bit types of ggml do not quantize without an importance of the weights: all equal then
    if (!imat && ggml_quantize_requires_imatrix((ggml_type) qt)) { flat.assign((size_t) n, 1.0f); imat = flat.data(); }
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    const int64_t chunks = (nrow + 63) / 64;                 // no more threads than there are chunks of rows
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), chunks));
    auto work = [&]() {
        for (int64_t r; (r = next.fetch_add(64)) < nrow; ) {
            const int64_t m = std::min<int64_t>(64, nrow - r);
            ggml_quantize_chunk((ggml_type) qt, x + r * n, out_ptr + r * rs, 0, m, n, imat);
        }
    };
    for (int64_t i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto & t : th) t.join();
}

static void dequant(const uint8_t * q, int64_t nrow, int64_t n, optiq_buffer<float> & out, int qt) {
    out.resize(nrow * n);
    ggml_get_type_traits((ggml_type) qt)->to_float(q, out.data(), nrow * n);
}

static void write_file(const std::string & path, const void * p, size_t n) {
    const std::string temporary = path + ".tmp";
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
}

struct result {
    optiq_buffer<uint8_t> blocks;
    optiq_report rep{};
    std::vector<float> row_dmax;
};

// Median of the per-row peaks, over all rows searched, including split slices.
static double median_peak(std::vector<float> & peaks) {
    if (peaks.empty()) return 0.0;
    const auto mid = peaks.begin() + peaks.size() / 2;
    std::nth_element(peaks.begin(), mid, peaks.end());
    return peaks.size() % 2 ? *mid : (double(*mid) + *std::max_element(peaks.begin(), mid)) / 2;
}

static std::vector<float> diag_m2(const float * A, int64_t T, int n, const optiq_activation_source * source = nullptr,
                                  const uint16_t * A16 = nullptr);

// the devices to work on: all of them (at most OPTIQ_DEVICES) or the one asked for
static std::vector<int> devices_for(int device) {
    if (device >= 0) return { device };
    int n = optiq_device_count();
    if (const char * e = getenv("OPTIQ_DEVICES")) n = std::min(n, atoi(e));
    std::vector<int> d;
    for (int i = 0; i < std::max(n, 1); ++i) d.push_back(i);
    return d;
}

// the activations of a slice and their diagonal second moment; id names them to the engine (equal id: equal inputs)
struct inputs {
    std::shared_ptr<const optiq_buffer<float>> A;
    std::shared_ptr<const optiq_buffer<uint16_t>> A16;  // or the same in bf16 (A null), as the capture keeps it
    std::shared_ptr<const optiq_buffer<uint16_t>> Ad;   // A minus the same input on the vanilla stream, bf16 (null: no reference)
    std::shared_ptr<const optiq_buffer<uint8_t>> first;  // 1 on the first token of a sequence, never pulled (null: not known)
    std::shared_ptr<const optiq_buffer<uint16_t>> S;    // the distance of the stream where the tensor writes into it, [T][R] bf16 (null: none)
    std::vector<float> m2;
    int64_t T = 0;
    uint64_t id = 0;
    int pull_head = 0;
    float pull_rms_eps = 0;
    std::vector<uint8_t> pull_groups;
};

static std::atomic<uint64_t> g_share_id{0};

static std::shared_ptr<inputs> make_inputs(std::shared_ptr<const optiq_buffer<float>> A, int n) {
    auto p = std::make_shared<inputs>();
    p->A = std::move(A);
    p->T = (int64_t) p->A->size() / n;
    p->id = ++g_share_id;
    return p;
}

static std::shared_ptr<inputs> make_inputs16(std::shared_ptr<const optiq_buffer<uint16_t>> A16, int n) {
    auto p = std::make_shared<inputs>();
    p->A16 = std::move(A16);
    p->T = (int64_t) p->A16->size() / n;
    p->id = ++g_share_id;
    return p;
}

// the inputs of a dump as the engine takes them: its rows as they are, fp32 or bf16
static std::shared_ptr<inputs> dump_inputs(const std::shared_ptr<dumpf> & d, int n) {
    if (!d->Xb.empty()) return make_inputs16(std::shared_ptr<const optiq_buffer<uint16_t>>(d, &d->Xb), n);
    return make_inputs(std::shared_ptr<const optiq_buffer<float>>(d, &d->X), n);
}

// Slice starts: imatrix weights from the inputs and precomputed plain rows.
// IQ searches use only the imatrix start; other formats compare both.
struct starts_t {
    const uint8_t * plain = nullptr;      // the plain quantization of the rows (prepared ahead)
    optiq_buffer<uint8_t> s_mse;
    const uint8_t * mse() const { return s_mse.empty() ? plain : s_mse.data(); }
};

// the importance of the columns of expert `expert` (0 for a 2D weight) as llama-quantize makes it from the loaded imatrix:
// in_sum2 over the count of the expert (all ones when the expert was never routed), `width` the columns of the model tensor,
// zero on the padded channels up to n (their weights and inputs are zero). Empty when the imatrix does not have the tensor
// in that shape; that is said once per tensor, and the start falls back to E a^2 of its own inputs
static std::vector<float> imatrix_columns(const std::string & name, int64_t expert, int64_t width, int n) {
    std::vector<float> v;
    if (!g_imatrix || width <= 0 || width > n || expert < 0) return v;
    const char * why = nullptr;
    const auto it = g_imatrix->entries.find(name);
    if (it == g_imatrix->entries.end()) why = "not in the importance matrix";
    else {
        const auto & e = it->second;
        const size_t base = size_t(expert) * size_t(width);
        const size_t slices = e.sums.size() / size_t(width);
        if (e.sums.empty() || e.sums.size() % size_t(width) || base + size_t(width) > e.sums.size()) why = "importance matrix rows of another shape";
        else if (e.counts.empty() || (!g_imatrix->is_legacy && e.counts.size() != slices)) why = "importance matrix counts of another shape";
        else {
            const int64_t count = g_imatrix->is_legacy ? e.counts[0] : e.counts[size_t(expert)];
            v.assign((size_t) n, 0.0f);
            for (int64_t i = 0; i < width; ++i) {
                const float s = e.sums[base + size_t(i)];
                v[(size_t) i] = count > 0 ? s / float(count) : (g_imatrix->is_legacy ? s : 1.0f);
            }
        }
    }
    if (why) {
        static std::mutex mu;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> lk(mu);
        if (said.insert(name).second) fprintf(stderr, "%s: %s, the start uses E a^2 of its inputs\n", name.c_str(), why);
    }
    return v;
}

// the two starts of the search: the plain quantization, and the quantization with an importance matrix. With the imatrix of
// the calibration text loaded (--ol-imatrix) the second is the stock quantizer's own start of this tensor (in_sum2 / counts
// of the tensor, the slice of expert `expert` of a 3D weight; `width` its columns before the padding to n); without it, the
// diagonal of E a^2 of the inputs
static starts_t make_starts(const std::string & name, int64_t expert, int64_t width, const float * x, int64_t R, int n, inputs & in,
                            const uint8_t * plain, int qt) {
    starts_t st;
    st.plain = plain;
    if (in.T <= 0) return st;
    const std::vector<float> imat = imatrix_columns(name, expert, width, n);
    if (!imat.empty()) quantize_rows(x, R, n, imat.data(), st.s_mse, qt);
    else {
        if (in.m2.empty()) in.m2 = in.A16 ? diag_m2(nullptr, in.T, n, nullptr, in.A16->data()) : diag_m2(in.A->data(), in.T, n);
        quantize_rows(x, R, n, in.m2.data(), st.s_mse, qt);
    }
    return st;
}

static std::vector<float> diag_m2(const float * A, int64_t T, int n, const optiq_activation_source * source, const uint16_t * A16) {
    std::vector<double> s(n, 0);
    optiq_progress progress("CPU", "input moments n=" + std::to_string(n), T, size_t(T) * n * 4 >= (size_t(1) << 30), "tokens");
    std::mutex mu;
    par_for(T, [&](int64_t b, int64_t e) {
        std::vector<double> loc(n, 0);
        for (int64_t t0 = b; t0 < e; t0 += 1024) {
            const int64_t end = std::min<int64_t>(e, t0 + 1024);
            for (int64_t t = t0; t < end; ++t) {
                if (A16) {
                    const uint16_t * row = A16 + t * n;
                    for (int l = 0; l < n; ++l) { const double v = optiq_dump::widen(row[l]); loc[l] += v * v; }
                    continue;
                }
                const float * row = source ? source->row(source->context, t) : A + t * n;
                for (int l = 0; l < (source ? source->width : n); ++l) loc[l] += (double) row[l] * row[l];
            }
            progress.advance(end - t0);
        }
        std::lock_guard<std::mutex> lk(mu);
        for (int l = 0; l < n; ++l) s[l] += loc[l];
    }, 256);
    progress.finish();
    std::vector<float> d(n);
    for (int l = 0; l < n; ++l) d[l] = (float) (s[l] / std::max<int64_t>(T, 1));
    return d;
}

static void merge_report(optiq_report & tot, const optiq_report & r) {
    tot.start_broken += r.start_broken; tot.end_broken += r.end_broken; tot.k2 += r.k2;
    tot.dmax = std::max(tot.dmax, r.dmax); tot.passes = std::max(tot.passes, r.passes); tot.j_iters += r.j_iters;
}

// The I-quants are made with the importance of the weights, and a start without it is not what they are for: the search starts from the imatrix
// quantization only (the plain one stays for what the search does not touch)
static bool is_iquant(int qt) {
    switch ((ggml_type) qt) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
        case GGML_TYPE_MXFP4: return true;                 // its quantizer takes no importance: the two starts would be one
        default: return false;
    }
}

// A dense slice that does not fit the workspace of its device runs as two halves of its rows, one after the other, and each half again
// when it must: the rows are independent, the Gram matrix and the inputs stay on the device between the parts (share_id). Pull groups
// are not cut. The report of the parts is merged. A group slice or a slice of one group is not cut.
static int run_rows_fitting(const optiq_slice & sl, uint8_t * blocks, size_t rb, int64_t unit, optiq_report * rep) {
    optiq_report first{};
    const int rc = optiq_engine_run(&sl, blocks, &first);
    if (rc != OPTIQ_ENGINE_SHORT || sl.group || sl.nrow < 2 * unit) {
        *rep = first;
        return rc;
    }
    const int64_t r0 = (sl.nrow / unit / 2) * unit, r1 = sl.nrow - r0;
    fprintf(stderr, "optiq-stage: %lld rows do not fit the workspace of GPU %d, run as %lld and %lld\n", (long long) sl.nrow, sl.device, (long long) r0, (long long) r1);
    optiq_report lo{}, hi{};
    optiq_slice a = sl, b = sl;
    const void * starts_a[2] = { sl.starts[0], sl.starts[1] };
    const void * starts_b[2] = { static_cast<const uint8_t *>(sl.starts[0]) + r0 * rb, static_cast<const uint8_t *>(sl.starts[1]) + r0 * rb };
    a.nrow = r0; a.starts = starts_a;
    b.nrow = r1; b.starts = starts_b; b.x = sl.x + (size_t) r0 * sl.n;
    optiq_factor factor_b{};                          // (the rows of the sibling of a pair follow the rows of the slice)
    if (sl.factor) { factor_b = *sl.factor; if (factor_b.sib) factor_b.sib += (size_t) r0 * sl.n; b.factor = &factor_b; }
    if (sl.S) b.S = sl.S + r0;
    if (sl.pull_groups) b.pull_groups = sl.pull_groups + r0 / unit;
    if (sl.row_dmax) b.row_dmax = sl.row_dmax + r0;
    int rc_a = run_rows_fitting(a, blocks, rb, unit, &lo);
    if (rc_a) return rc_a;
    const int rc_b = run_rows_fitting(b, blocks + r0 * rb, rb, unit, &hi);
    if (rc_b) return rc_b;
    merge_report(lo, hi);
    *rep = lo;
    return 0;
}

// one slice against its own output on one device
static bool run_slice(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, int device, int qt,
                      const optiq_factor * factor = nullptr) {
    const void * starts[2] = { st.mse(), st.plain };
    optiq_slice sl{};
    sl.factor = factor;
    sl.x = x; sl.nrow = R; sl.n = n; sl.A = in.A ? in.A->data() : nullptr; sl.A16 = in.A16 ? in.A16->data() : nullptr;
    sl.Ad = in.Ad ? in.Ad->data() : nullptr; sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
    sl.S = in.S ? in.S->data() : nullptr; sl.S_ld = R;
    sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
    sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data();
    sl.starts = starts; sl.n_starts = (is_iquant(qt) || st.mse() == st.plain) ? 1 : 2; sl.device = device; sl.share_id = in.id; sl.type = oq_type_of(qt);
    res.row_dmax.resize(R);
    sl.row_dmax = res.row_dmax.data();
    res.blocks.resize(ggml_row_size((ggml_type) qt, n) * R);
    auto t0 = std::chrono::steady_clock::now();
    const int rc = run_rows_fitting(sl, res.blocks.data(), ggml_row_size((ggml_type) qt, n), in.pull_head > 0 ? in.pull_head : 1, &res.rep);
    secs =std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc == 0;
}

// a big tensor: its rows are independent, every device takes a share of them
static bool run_split(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, const std::vector<int> & devs, int qt,
                      const optiq_factor * factor = nullptr) {
    const int64_t unit = in.pull_head > 0 ? in.pull_head : 1;
    const int64_t nd = std::min<int64_t>(devs.size(), R / unit);
    if (nd < 2 || R < 256) return run_slice(x, R, n, in, st, res, secs, devs[0], qt, factor);
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    res.blocks.resize(rb * R);
    res.row_dmax.resize(R);
    uint8_t * const blocks_ptr = res.blocks.data();
    std::vector<optiq_report> reps(nd);
    std::vector<int> rcs(nd, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    for (int64_t d = 0; d < nd; ++d) th.emplace_back([&, d]() {
        const int64_t r0 = (R / unit * d / nd) * unit, r1 = (R / unit * (d + 1) / nd) * unit;
        const void * starts[2] = { st.mse() + r0 * rb, st.plain + r0 * rb };
        optiq_slice sl{};
        optiq_factor part{};                                 // (the rows of the sibling of a pair follow the rows of the share)
        if (factor) { part = *factor; if (part.sib) part.sib += (size_t) r0 * n; sl.factor = &part; }
        sl.x = x + (size_t) r0 * n; sl.nrow = r1 - r0; sl.n = n; sl.A = in.A ? in.A->data() : nullptr; sl.A16 = in.A16 ? in.A16->data() : nullptr;
        sl.Ad = in.Ad ? in.Ad->data() : nullptr;
        sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
        sl.S = in.S ? in.S->data() + r0 : nullptr; sl.S_ld = R;
        sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
        sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data() + r0 / unit;
        sl.starts = starts; sl.n_starts = (is_iquant(qt) || st.mse() == st.plain) ? 1 : 2; sl.device = devs[d]; sl.type = oq_type_of(qt);
        sl.row_dmax = res.row_dmax.data() + r0;
        try { rcs[d] = run_rows_fitting(sl, blocks_ptr + r0 * rb, rb, unit, &reps[d]); }
        catch (const std::exception & e) { fprintf(stderr, "tensor worker: %s\n", e.what()); rcs[d] = -1; }
        catch (...) { fprintf(stderr, "tensor worker failed\n"); rcs[d] = -1; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.rep = {};
    for (int64_t d = 0; d < nd; ++d) { if (rcs[d]) return false; merge_report(res.rep, reps[d]); }
    return true;
}

static std::string quality_counts(int64_t rows, int64_t broken, int64_t start_broken = -1) {
    char count[48];
    if (start_broken >= 0) std::snprintf(count, sizeof(count), "%lld -> %lld", (long long) start_broken, (long long) broken);
    else std::snprintf(count, sizeof(count), "%lld", (long long) broken);
    char text[96];
    std::snprintf(text, sizeof(text), "rows %8lld | broken %12s", (long long) rows, count);
    return text;
}

static std::string quality_metrics(double k2, double peak, double median) {
    char text[128];
    std::snprintf(text, sizeof(text), "kappa2 %10.4e | max|D|/t %7.3f | med|D|/t %7.3f", k2, peak, median);
    return text;
}

static void report(const std::string & name, const char * what, const optiq_report & r, double median, int64_t rows, double secs) {
    const std::string label = *what ? name + " / " + what : name;
    const auto counts = quality_counts(rows, r.end_broken, r.start_broken);
    const auto metrics = quality_metrics(r.k2 / std::max<int64_t>(rows, 1), r.dmax, median);
    optiq_log::write(stdout, "tensor", optiq_log::tone::complete,
        "%-36s | %s\n%s | %6.1fs | passes %3d | J %3d",
        label.c_str(), counts.c_str(), metrics.c_str(), secs, r.passes, r.j_iters);
}

struct item {
    std::shared_ptr<prepared> pw;
    wtensor w;
    int qt = 0;
    std::shared_ptr<dumpf> d;
    optiq_buffer<uint8_t> all_q;
};

// Non-group stages score each tensor at its own output; matrix-bank members are independent slices.
static int run_plain_stage(const std::vector<std::string> & bases, const std::string & L, const std::vector<int> & devs,
                           optiq_dumps & D, sink & out) {
    std::vector<item> items;
    for (size_t i = 0; i < bases.size(); ++i) {
        item it;
        if (!wanted(L + bases[i] + ".weight")) continue;         // left to the vanilla quantizer by the recipe
        it.pw = take_tensor(L + bases[i] + ".weight");
        if (!it.pw) {
            if (must_have(L + bases[i] + ".weight")) { fprintf(stderr, "%s%s.weight is in the model but not in the weight files (--ol-model lists every shard)\n", L.c_str(), bases[i].c_str()); return 1; }
            continue;                                          // the layer does not have this weight
        }
        it.d = get_dump(D, it.pw->w.name);
        if (!it.d) {
            // loaded but not used by the graph (the K and V projections of a shared-KV layer): nothing depends on it, it gets
            // the plain quantization
            fprintf(stderr, "%s: not used by the graph, plain quantization\n", it.pw->w.name.c_str());
            emit(out, it.pw->w.name, optiq_buffer<uint8_t>(it.pw->plain_rows()));
            continue;
        }
        it.qt = it.pw->qt;
        it.w = std::move(it.pw->w);
        if (it.d->weight_groups > 0) {
            if (it.d->weight_groups * it.d->weight_rows != it.w.ne1 * it.w.ne2) throw std::runtime_error("logical matrix-bank shape mismatch: " + it.w.name);
            it.w.ne1 = it.d->weight_rows; it.w.ne2 = it.d->weight_groups;
        }
        // Independent expert search has no group exit-drift objective. Do not
        // silently substitute the local input pull for coadaptation, including
        // logical matrix banks exposed by the dump rather than the weight shape.
        if (D.exit_drift && it.w.ne2 != 1)
            throw std::runtime_error("coadaptation requires a group solver for expert bank: " + it.w.name);
        pad_dump(*it.d, it.w.ne0);
        if (it.w.ne2 == 1 && getenv("OPTIQ_ROWS")) it.w.ne1 = std::min<int64_t>(it.w.ne1, atoll(getenv("OPTIQ_ROWS")));
        items.push_back(std::move(it));
    }
    if (items.empty()) return 0;
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // The activation after the projections of a feed-forward block (arch.h). The output of the block reads the channel r through h_r = act(g_r) u_r (a gated pair) or
    // h_r = act(u_r), so the error of a row of the gate or of the up reaches it multiplied by a factor of the row and the token (the derivative of h with respect to
    // that projection, optiq-engine.h). A tensor that has a link is scored through that factor, where its tokens open the activation, instead of at its own output; a gated
    // pair needs both of its tensors in this stage (the factor of the one reads the pre-activation of the other), and an up with no gate stands alone.
    // END mathematical exposition.
    struct act_link { optiq_act act = optiq_act::silu; int role = OQ_ROLE_ALONE; int sibling = -1; bool on = false; };
    std::vector<act_link> links(items.size());
    // off unless asked for (OPTIQ_ACT_FACTOR=1): on LFM the output error of the block falls 1.3% (the gate and the up alone 3.7%) at three times the time of their stages
    const char * act_setting = getenv("OPTIQ_ACT_FACTOR");
    if (g_arch && act_setting && !strcmp(act_setting, "1")) {
        auto base_of = [&](const item & it) { return it.w.name.substr(L.size(), it.w.name.size() - L.size() - std::strlen(".weight")); };
        for (const auto & a : g_arch->activations) {
            int iu = -1, ig = -1;
            for (size_t i = 0; i < items.size(); ++i) {
                const std::string b = base_of(items[i]);
                if (b == a.up) iu = (int) i;
                else if (!a.gate.empty() && b == a.gate) ig = (int) i;
            }
            if (iu < 0) continue;
            if (a.gate.empty()) { links[(size_t) iu] = { a.act, OQ_ROLE_ALONE, -1, true }; continue; }
            if (ig < 0 || items[(size_t) ig].w.ne0 != items[(size_t) iu].w.ne0 || items[(size_t) ig].w.ne1 != items[(size_t) iu].w.ne1 ||
                items[(size_t) ig].w.ne2 != items[(size_t) iu].w.ne2) continue;
            links[(size_t) ig] = { a.act, OQ_ROLE_GATE, iu, true };
            links[(size_t) iu] = { a.act, OQ_ROLE_UP, ig, true };
        }
    }
    auto engine_act = [](optiq_act a) {
        switch (a) {
            case optiq_act::gelu:     return (int) OQ_ACT_GELU;
            case optiq_act::gelu_erf: return (int) OQ_ACT_GELU_ERF;
            case optiq_act::relu:     return (int) OQ_ACT_RELU;
            case optiq_act::relu_sqr: return (int) OQ_ACT_RELU_SQR;
            default:                  return (int) OQ_ACT_SILU;
        }
    };
    // single tensors; the ones fed by the same dump (gate and up of the shared expert) share inputs, A and its Gram matrix
    std::map<const dumpf *, std::shared_ptr<inputs>> shared;
    for (item & it : items) {
        if (it.w.ne2 != 1) continue;
        const size_t idx = size_t(&it - items.data());
        optiq_progress tensor_progress("tensor", it.w.name, 2, true, "");
        const int n = (int) it.w.ne0;
        auto & inp = shared[it.d.get()];
        if (!inp) {
            inp = dump_inputs(it.d, n);
            inp->Ad = D.exit_drift ? nullptr : make_delta(*it.d, it.w.name);
            inp->first = first_tokens(inp->T, nullptr, it.d->sequence_length);
        }
        // Input/Gram storage can be shared by Q/K/V, but the consumer geometry and stream pull are tensor-specific.
        const auto geometry = D.pull.find(it.w.name);
        const int head = geometry != D.pull.end() ? geometry->second.head : 0;
        inp->pull_head = inp->Ad && head > 0 && it.w.ne1 % head == 0 ? head : 0;
        inp->pull_rms_eps = geometry != D.pull.end() ? geometry->second.rms_eps : 0;
        inp->pull_groups = inp->pull_head ? geometry->second.groups : std::vector<uint8_t>{};
        if (inp->pull_head && optiq_log::full()) {
            const int64_t total = it.w.ne1 / head;
            const int64_t active = inp->pull_groups.empty() ? total : std::count_if(inp->pull_groups.begin(), inp->pull_groups.begin() + total, [](uint8_t x) { return x != 0; });
            fprintf(stderr, "%s: reference-ray pull on %lld/%lld normalized groups of width %d, epsilon %.3g\n", it.w.name.c_str(),
                    (long long) active, (long long) total, head, inp->pull_rms_eps);
        }
        inp->S = (inp->Ad || D.exit_drift) ? make_drift(D, it.w.name, it.w.ne1, inp->T) : nullptr;
        starts_t st;
        if (it.pw->current) st.plain = it.pw->plain_rows().data();
        else st = make_starts(it.w.name, 0, it.w.ne0_orig, it.w.data.data(), it.w.ne1, n, *inp, it.pw->plain_rows().data(), it.qt);
        tensor_progress.set(1);
        if (optiq_log::full() || inp->T >= 100000) tensor_progress.stop();
        result res;
        double secs;
        // through the activation: the factor of its rows and tokens, with the rows of the other tensor of its pair (a stream drift S and a ray pull are not with it)
        optiq_factor fac{};
        optiq_buffer<float> sib_rows;
        const optiq_factor * facp = nullptr;
        if (links[idx].on && inp->T > 0 && !inp->S && inp->pull_head == 0) {
            fac.act = engine_act(links[idx].act); fac.role = links[idx].role; fac.limit = g_relu_clamp;
            if (links[idx].sibling >= 0) fac.sib = items[(size_t) links[idx].sibling].w.expert(0, sib_rows);
            facp = &fac;
        }
        if (!run_split(it.w.data.data(), it.w.ne1, n, *inp, st, res, secs, devs, it.qt, facp)) { fprintf(stderr, "engine failed on %s\n", it.w.name.c_str()); return 1; }
        tensor_progress.finish();
        report(it.w.name, facp ? "through the activation" : "", res.rep, median_peak(res.row_dmax), it.w.ne1, secs);
        it.all_q = std::move(res.blocks);
    }
    // experts: a pool of workers, four per device; a worker takes an expert and does all the expert tensors of the stage
    // on it (gate and up see the same tokens: one gather, one upload of A, one Gram matrix)
    std::vector<int> ex;
    for (size_t i = 0; i < items.size(); ++i) if (items[i].w.ne2 > 1) ex.push_back((int) i);
    if (!ex.empty()) {
        const int64_t E = items[ex[0]].w.ne2;
        const int n = (int) items[ex[0]].w.ne0;
        std::map<const dumpf *, std::vector<std::vector<int64_t>>> erm;          // tokens of every expert, per dump
        for (int i : ex) {
            const dumpf * dp = items[i].d.get();
            if (erm.count(dp)) continue;
            auto & er = erm[dp];
            er.resize(E);
            const int64_t ntok = (int64_t) dp->rows_values() / n;
            if (dp->nu <= 0 || dp->ids.size() != (size_t) ntok * (dp->slot_routing ? 1 : dp->nu))
                throw std::runtime_error("expert input/routing shape mismatch");
            for (int64_t t = 0; t < ntok; ++t) {
                const int64_t choices = dp->slot_routing ? 1 : dp->nu;
                for (int64_t k = 0; k < choices; ++k) {
                    const int32_t e = dp->ids[t * choices + k];
                    if (e < 0 || e >= E) throw std::runtime_error("expert id outside matrix bank");
                    if (er[e].empty() || er[e].back() != t) er[e].push_back(t);
                }
            }
        }
        std::vector<uint8_t *> expert_out(items.size(), nullptr);
        for (int i : ex) {
            items[i].all_q.resize((size_t) E * items[i].w.ne1 * ggml_row_size((ggml_type) items[i].qt, n));
            expert_out[i] = items[i].all_q.data();
        }
        // the pull to the vanilla input, token rows like the dump: an expert takes the rows of its tokens from it as it does from the dump
        std::map<const dumpf *, std::shared_ptr<const optiq_buffer<uint16_t>>> edelta;
        for (int i : ex) if (!edelta.count(items[i].d.get())) edelta[items[i].d.get()] = make_delta(*items[i].d, items[i].w.name);
        std::vector<optiq_report> tot(items.size());
        std::vector<std::vector<float>> peaks(items.size());
        std::vector<double> esecs(items.size(), 0.0);
        // seconds the workers spend per phase, all workers added (OPTIQ_PROFILE)
        std::atomic<long long> ph_gather{0}, ph_inputs{0}, ph_starts{0}, ph_engine{0};
        auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return (long long) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
        std::mutex mu;
        std::atomic<int64_t> next{0}, done{0};
        std::atomic<bool> failed{false};
        const auto t_all = std::chrono::steady_clock::now();
        optiq_progress expert_progress("L" + L.substr(4, L.size() - 5) + "/MoE", "expert projections", E, true, "experts");
        auto work = [&](int widx) {
            const int dev = devs[widx % devs.size()];
            while (!failed) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                const int64_t e = next.fetch_add(1);
                if (e >= E) break;
                std::map<const dumpf *, std::shared_ptr<inputs>> mine;
                // one reservation for everything this expert gathers (A and what is made of it, once per dump), taken before
                // anything is gathered: a worker that held one and waited for another could wait for the others for ever
                size_t need = 0;
                {
                    std::set<const dumpf *> counted;
                    for (int i : ex) if (counted.insert(items[i].d.get()).second) need += erm[items[i].d.get()][e].size() * (size_t) n * sizeof(float) * (edelta[items[i].d.get()] ? 5 : 4) / 2;
                }
                optiq_mem::gate gate(need, "expert inputs");
                for (int i : ex) {
                    item & it = items[i];
                    const int64_t R = it.w.ne1;
                    optiq_buffer<float> xe;                     // the rows of this expert as floats, for as long as it is worked on
                    const float * x = it.w.expert(e, xe);
                    auto & inp = mine[it.d.get()];
                    if (!inp) {
                        const auto tg0 = std::chrono::steady_clock::now();
                        const auto & rows = erm[it.d.get()][e];
                        const dumpf & dump = *it.d;
                        if (!dump.Xb.empty()) {                // the rows as the capture keeps them, bf16: the engine widens them
                            auto A = std::make_shared<optiq_buffer<uint16_t>>();
                            A->reserve(rows.size() * n);
                            for (int64_t t : rows) A->insert(A->end(), dump.Xb.begin() + t * n, dump.Xb.begin() + (t + 1) * n);
                            inp = make_inputs16(A, n);
                        } else {
                            auto A = std::make_shared<optiq_buffer<float>>();
                            A->reserve(rows.size() * n);
                            for (int64_t t : rows) A->insert(A->end(), dump.X.begin() + t * n, dump.X.begin() + (t + 1) * n);
                            inp = make_inputs(A, n);
                        }
                        const auto tg1 = std::chrono::steady_clock::now();
                        if (const auto & dl = edelta[it.d.get()]) {
                            auto Ad = std::make_shared<optiq_buffer<uint16_t>>();
                            Ad->reserve(rows.size() * n);
                            for (int64_t t : rows) Ad->insert(Ad->end(), dl->begin() + t * n, dl->begin() + (t + 1) * n);
                            inp->Ad = Ad;
                            std::vector<int64_t> tokens(rows.size());
                            for (size_t i = 0; i < rows.size(); ++i) tokens[i] = rows[i] / std::max<int64_t>(1, it.d->token_stride);
                            inp->first = first_tokens(0, &tokens, it.d->sequence_length);
                        }
                        ph_gather += us(tg0, tg1); ph_inputs += us(tg1, std::chrono::steady_clock::now());
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    const size_t rbytes = (size_t) R * ggml_row_size((ggml_type) it.qt, n);
                    starts_t st;
                    const auto * plain = it.pw->plain_rows().data() + (size_t) e * rbytes;
                    if (it.pw->current) st.plain = plain;
                    else st = make_starts(it.w.name, e, it.w.ne0_orig, x, R, n, *inp, plain, it.qt);
                    ph_starts += us(ts0, std::chrono::steady_clock::now());
                    const auto te0 = std::chrono::steady_clock::now();
                    result res;
                    double secs = 0;
                    // through the activation (the rows of this expert of the other tensor of its pair are the sibling)
                    optiq_factor fac{};
                    optiq_buffer<float> sib_rows;
                    const optiq_factor * facp = nullptr;
                    if (links[(size_t) i].on && inp->T > 0) {
                        fac.act = engine_act(links[(size_t) i].act); fac.role = links[(size_t) i].role; fac.limit = g_relu_clamp;
                        if (links[(size_t) i].sibling >= 0) fac.sib = items[(size_t) links[(size_t) i].sibling].w.expert(e, sib_rows);
                        facp = &fac;
                    }
                    if (inp->T == 0) {
                        res.blocks.assign(st.plain, st.plain + rbytes);   // an expert the sample set never reached
                    } else if (!run_slice(x, R, n, *inp, st, res, secs, dev, it.qt, facp)) {
                        fprintf(stderr, "engine failed on %s expert %lld\n", it.w.name.c_str(), (long long) e);
                        failed = true;
                        break;
                    }
                    ph_engine += us(te0, std::chrono::steady_clock::now());
                    memcpy(expert_out[i] + (size_t) e * R * ggml_row_size((ggml_type) it.qt, n), res.blocks.data(), res.blocks.size());
                    std::lock_guard<std::mutex> lk(mu);
                    if (inp->T > 0) {
                        merge_report(tot[i], res.rep);
                        peaks[i].insert(peaks[i].end(), res.row_dmax.begin(), res.row_dmax.end());
                    }
                    esecs[i] += secs;
                }
                ++done;
                expert_progress.advance();
            }
            optiq_engine_release();
        };
        std::vector<std::thread> th;
        stage_thread_join join_guard{th};
        // CPU (starts) and GPU (descent) were both about half busy with two workers per device: four keep both fed
        const size_t per_dev = getenv("OPTIQ_WORKERS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_WORKERS"))) : 4;
        for (size_t w = 0; w < per_dev * devs.size(); ++w) th.emplace_back([&, w] {
            try { work(int(w)); }
            catch (const std::exception & e) { fprintf(stderr, "expert worker: %s\n", e.what()); failed = true; }
            catch (...) { fprintf(stderr, "expert worker failed\n"); failed = true; }
            optiq_engine_release();
        });
        for (auto & t : th) t.join();
        if (failed) return 1;
        expert_progress.finish();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        if (getenv("OPTIQ_PROFILE"))
            fprintf(stderr, "experts: wall %.1f s; worker seconds: gather %.1f, moments %.1f, starts %.1f, engine call %.1f (%zu workers)\n", wall,
                    ph_gather / 1e6, ph_inputs / 1e6, ph_starts / 1e6, ph_engine / 1e6, th.size());
        for (int i : ex) report(items[i].w.name, links[(size_t) i].on ? "experts through the activation" : "experts", tot[i], median_peak(peaks[i]), items[i].w.ne1 * items[i].w.ne2, wall);
    }
    optiq_engine_release();                 // the shared A and Gram matrix of this thread
    for (item & it : items) emit(out, it.w.name, std::move(it.all_q));
    return 0;
}

// group stage: the MoE output D = sum_k w_k D_k + g D_shexp over all tokens of the sample set, kept on the device; the
// members (the shared expert first, then the experts) are optimised in turn against the rest of the group. The rows (the
// output channels) of the group do not interact at all, every one has its own D, sigma and objective, so the rows are cut
// into shards that run independently, one thread, stream and piece of the group each, two per device: the same arithmetic
// as one pass over all rows, the devices and the tails of the slow rows keep each other busy
static int run_group_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out) {
    const auto t_enter = std::chrono::steady_clock::now();
    wtensor wd, ws;
    const std::string name_sh = st.weights.size() > 1 ? L + st.weights[1] + ".weight" : "";
    if (!wanted(L + st.weights[0] + ".weight")) {                // the routed experts are left to the vanilla quantizer
        return !name_sh.empty() && wanted(name_sh) ? run_plain_stage({ st.weights[1] }, L, devs, D, out) : 0;
    }
    auto pwd = take_tensor(L + st.weights[0] + ".weight");
    if (!pwd) {                                                  // a layer without routed experts
        if (must_have(L + st.weights[0] + ".weight")) { fprintf(stderr, "%s%s.weight is in the model but not in the weight files (--ol-model lists every shard)\n", L.c_str(), st.weights[0].c_str()); return 1; }
        return name_sh.empty() ? 0 : run_plain_stage({ st.weights[1] }, L, devs, D, out);
    }
    std::shared_ptr<prepared> pws = name_sh.empty() || !wanted(name_sh) ? nullptr : take_tensor(name_sh);
    if (!name_sh.empty() && !pws && must_have(name_sh)) { fprintf(stderr, "%s is in the model but not in the weight files (--ol-model lists every shard)\n", name_sh.c_str()); return 1; }
    // the shared expert joins the group when it writes to the same space as the routed experts (not with a latent MoE,
    // where the routed experts work in a narrower space and a projection brings them back); otherwise it has its own stage
    const bool has_sh = pws && pws->w.ne1 == pwd->w.ne1;
    if (pws && !has_sh) {
        if (!pws->current) put_tensor(name_sh, pws);
        pws = nullptr;
    }
    wd = std::move(pwd->w);
    if (has_sh) ws = std::move(pws->w);
    auto dd = get_dump(D, wd.name), ds = has_sh ? get_dump(D, ws.name) : nullptr;
    const bool sparse = D.folded_tokens != 0;
    auto dw = sparse ? nullptr : get_dump(D, "moe_weights"), dg = has_sh ? get_dump(D, "shexp_gate") : nullptr;
    if (!dd || (!sparse && !dw) || (has_sh && !ds)) { fprintf(stderr, "missing group dumps\n"); return 1; }
    if (!sparse) pad_dump(*dd, wd.ne0);
    if (has_sh) pad_dump(*ds, ws.ne0);
    if (has_sh && !dg) {                                         // an ungated shared expert: factor 1
        dg = std::make_shared<optiq_dump>();
        dg->C = 1;
        dg->X.assign(ds->rows_values() / ds->C, 1.0f);
    }
    const int n = (int) wd.ne0;
    const int64_t R = wd.ne1;                    // output channels
    const int64_t E = wd.ne2, NU = dd->nu;
    const int64_t M = E + (has_sh ? 1 : 0);                            // members: the routed experts, then the shared expert
    int64_t TA = 0, GT = 0;
    bool folded = sparse;
    auto valid_experts = [&](const optiq_dump & dump) {
        if (dump.C <= 0 || dump.C > n || dump.experts.empty()) return false;
        for (const auto & kv : dump.experts) {
            if (kv.first < 0 || kv.first >= E || kv.second.tokens.empty()) return false;
            for (int32_t t : kv.second.tokens) if (t < 0 || size_t(t) >= D.folded_tokens) return false;
        }
        return true;
    };
    if (sparse) {
        if (has_sh || NU != 1 || n <= 0 || D.folded_tokens > INT32_MAX || !valid_experts(*dd)) {
            fprintf(stderr, "%s: invalid folded group dump (shared expert %d, slots %lld, width %d, tokens %zu, experts %zu)\n", wd.name.c_str(),
                    has_sh ? 1 : 0, (long long) NU, n, D.folded_tokens, dd->experts.size());
            return 1;
        }
        GT = TA = D.folded_tokens;
    } else {
        if (NU <= 0 || dw->X.size() % NU || dd->ids.size() != dw->X.size() ||
            std::any_of(dd->ids.begin(), dd->ids.end(), [&](int32_t id) { return id < 0 || id >= E; })) {
            fprintf(stderr, "invalid group routing\n"); return 1;
        }
        TA = (int64_t) dw->X.size() / NU;                    // all tokens
        if (n <= 0 || dd->rows_values() % n || (int64_t) dd->rows_values() / n != TA * NU ||
            (has_sh && (ds->C != ws.ne0 || ds->rows_values() != size_t(TA) * ws.ne0 || (int64_t) dg->X.size() != TA))) {
            fprintf(stderr, "group dump sizes do not match: rows %lld tokens %lld weights %lld gate %lld\n", (long long) (dd->rows_values() / n),
                    (long long) TA, (long long) dw->X.size(), (long long) (dg ? dg->X.size() : 0));
            return 1;
        }
        folded = !D.loop_tokens.empty();
        if (folded && (D.loop_tokens.size() != size_t(TA) ||
            *std::min_element(D.loop_tokens.begin(), D.loop_tokens.end()) != 0)) {
            fprintf(stderr, "unsupported loop group layout\n"); return 1;
        }
        GT = folded ? int64_t(*std::max_element(D.loop_tokens.begin(), D.loop_tokens.end())) + 1 : TA;
        if (folded && (GT <= 0 || (!sparse && GT > TA) ||
            std::any_of(D.loop_tokens.begin(), D.loop_tokens.end(), [&](int32_t t){ return t < 0 || t >= GT; }))) {
            fprintf(stderr, "%s: invalid loop group tokens (%lld physical, %lld visit rows)\n", wd.name.c_str(), (long long) GT, (long long) TA);
            return 1;
        }
        // the visit rows of a legacy loop dump are summed per token in fp32 over the dump itself (the compaction below works in
        // place): that layout takes them as floats (the folded capture of a looped core does not come this way)
        if (folded) {
            dd->expand([](size_t count, auto && fn) { par_for((int64_t) count, [&](int64_t b, int64_t e) { fn(size_t(b), size_t(e)); }, 1 << 16); });
            if (has_sh) ds->expand([](size_t count, auto && fn) { par_for((int64_t) count, [&](int64_t b, int64_t e) { fn(size_t(b), size_t(e)); }, 1 << 16); });
        }
    }
    auto token_of = [&](int64_t t) -> int64_t { return folded ? D.loop_tokens[t] : t; };
    if (!sparse && optiq_log::verbose()) {
        auto nf = [](const auto & v) { int64_t c = 0; for (float x : v) c += !std::isfinite(x); return c; };
        if (!dd->Xb.empty() || (has_sh && !ds->Xb.empty())) {     // bf16 captures: an exponent of all ones is an inf or a nan
            auto nf16 = [](const optiq_buffer<uint16_t> & v) { int64_t c = 0; for (uint16_t h : v) c += (h & 0x7f80u) == 0x7f80u; return c; };
            fprintf(stderr, "group non-finite (bf16 captures): expert inputs %lld, shexp inputs %lld\n",
                    (long long) nf16(dd->Xb), (long long) (has_sh ? nf16(ds->Xb) : 0));
        }
        for (size_t i = 0; i < dd->X.size(); ++i) if (!std::isfinite(dd->X[i])) {
            const int64_t row = (int64_t) (i / n), tk = row / NU;
            fprintf(stderr, "group non-finite at token %lld slot %lld channel %lld value %g expert %d router weight %g; row max |x| of the same token slots:", (long long) tk, (long long) (row % NU), (long long) (i % n), (double) dd->X[i], (int) dd->ids[row], (double) dw->X[row]);
            for (int64_t k = 0; k < NU; ++k) { float mx = 0; for (int l = 0; l < n; ++l) { float v = dd->X[(tk * NU + k) * n + l]; if (std::isfinite(v)) mx = std::max(mx, std::fabs(v)); } fprintf(stderr, " %g", (double) mx); }
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "group non-finite: expert inputs %lld, router weights %lld, shexp gate %lld, shexp inputs %lld\n",
                (long long) nf(dd->X), (long long) nf(dw->X), (long long) (dg ? nf(dg->X) : 0), (long long) (ds ? nf(ds->X) : 0));
    }
    // members: expert e over its (token, slot) rows with c = router weight; the shared expert over all tokens with c = gate
    std::vector<std::vector<int64_t>> erows(E);           // row index into dd->X (token * NU + slot)
    std::vector<std::vector<int64_t>> first_rows(M);     // local positions in each member's gathered inputs, shared by all output shards
    if (!sparse) for (int64_t t = 0; t < TA; ++t) {
        const bool first = g_seq_len > 0 && token_of(t) % g_seq_len == 0;
        for (int64_t k = 0; k < NU; ++k) {
            const int64_t m = dd->ids[t * NU + k];
            if (first) first_rows[m].push_back((int64_t) erows[m].size());
            erows[m].push_back(t * NU + k);
        }
        if (first && has_sh) first_rows[E].push_back(t);
    }
    // The pull to the vanilla output: the same MoE output made by the bf16 experts from the inputs of the vanilla stream, with the routing the
    // vanilla model made there. The group starts as minus that output; what the quantized members put on a token is added to it, so the group
    // holds D = quantized - vanilla, and every member is searched, in the sweeps as before, against a rest that includes the constant
    const std::shared_ptr<optiq_dump> rdd = sparse ? ref_find(wd.name) : ref_dump(wd.name, wd.ne0), rdw = ref_find("moe_weights");
    const std::shared_ptr<optiq_dump> rds = has_sh ? ref_dump(ws.name, ws.ne0) : nullptr, rdg = has_sh ? ref_find("shexp_gate") : nullptr;
    const bool ref_ok = sparse ? (rdd && g_ref && g_ref->folded_tokens == D.folded_tokens && valid_experts(*rdd)) : rdd && rdw && rdd->ids.size() == rdw->X.size() &&
                        std::none_of(rdd->ids.begin(), rdd->ids.end(), [&](int32_t id) { return id < 0 || id >= E; }) && rdd->nu == NU && rdd->C == wd.ne0 && (int64_t) rdw->X.size() == TA * NU && rdd->reference_size() == (size_t) (TA * NU) * n &&
                        (!has_sh || (rds && rds->C == ws.ne0 && rds->Xh.size() == (size_t) TA * ws.ne0 && (!rdg || (int64_t) rdg->X.size() == TA)));
    if (g_ref && !ref_ok) fprintf(stderr, "%s: the vanilla reference of the group does not match the dumps: the group is fitted without the pull\n", wd.name.c_str());
    if (folded && g_ref && (!ref_ok || (!sparse && g_ref->loop_tokens != D.loop_tokens))) {
        fprintf(stderr, "invalid loop group reference\n"); return 1;
    }
    std::vector<std::vector<int64_t>> erows_v;            // the vanilla routing: row index into rdd (token * NU + slot)
    if (ref_ok && !sparse) {
        erows_v.resize(E);
        for (int64_t t = 0; t < TA; ++t) for (int64_t k = 0; k < NU; ++k) erows_v[rdd->ids[t * NU + k]].push_back(t * NU + k);
    }

    // The group closes the feed-forward block: it writes into the stream, which already is some distance from the vanilla one after the attention
    // block; that distance is part of what the output of the group is pulled to take back (null: the graph did not give it)
    std::shared_ptr<const optiq_buffer<uint16_t>> drift = D.exit_drift ? writer_units(D.exit_drift,D,wd.name,R,GT) : ref_ok ? writer_units(drift_mid(D, R, sparse ? GT : TA, wd.name), D, wd.name, R, sparse ? GT : TA) : nullptr;
    if (folded && !sparse && drift && !D.exit_drift) {
        if (drift->size() != size_t(TA) * R) throw std::runtime_error("visit drift geometry mismatch");
        auto sum = std::make_shared<optiq_buffer<uint16_t>>();
        sum->resize_uninitialized(size_t(GT) * R);
        uint16_t * const sum_ptr = sum->data();
        std::vector<std::vector<int64_t>> rows(GT);
        for (int64_t t = 0; t < TA; ++t) rows[token_of(t)].push_back(t);
        par_for(GT, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) for (int64_t r = 0; r < R; ++r) {
                float v = 0;
                for (auto j : rows[t]) v += bf16_to_float((*drift)[j * R + r]);
                sum_ptr[t * R + r] = float_to_bf16(v);
            }
        }, 64);
        require_finite_exit_drift(*sum);
        drift = std::move(sum);
    }
    if (drift && drift->size() != size_t(GT) * R) throw std::runtime_error("group drift geometry mismatch");
    std::vector<size_t> counts(E), counts_v(E);
    auto count_runs = [&](const std::vector<int64_t> & rows) {
        size_t count = 0;
        int64_t last = -1;
        for (auto row : rows) {
            const int64_t t = token_of(row / NU);
            if (t != last) { ++count; last = t; }
        }
        return count;
    };
    if (folded && !sparse) {
        // A member must have unique output tokens: CUDA scatter is not atomic.
        for (int64_t m = 0; m < E; ++m) {
            auto order = [&](int64_t a, int64_t b) { return token_of(a / NU) < token_of(b / NU); };
            std::stable_sort(erows[m].begin(), erows[m].end(), order);
            if (ref_ok) std::stable_sort(erows_v[m].begin(), erows_v[m].end(), order);
            first_rows[m].clear();
            int64_t last = -1, pos = -1;
            for (auto row : erows[m]) {
                const auto t = token_of(row / NU);
                if (t == last) continue;
                last = t; ++pos;
                if (g_seq_len > 0 && t % g_seq_len == 0) first_rows[m].push_back(pos);
            }
        }
    }
    if (!sparse) for (int64_t m = 0; m < E; ++m) {
        counts[m] = folded ? count_runs(erows[m]) : erows[m].size();
        if (ref_ok) counts_v[m] = folded ? count_runs(erows_v[m]) : erows_v[m].size();
    }
    // Shared expert: fold its gated visit rows once, independently for Q and
    // reference, then share the immutable result across all output shards.
    optiq_buffer<float> shared_q, shared_v;
    std::vector<int32_t> shared_tokens;
    if (folded && has_sh) {
        const size_t width = ws.ne0;
        std::vector<int32_t> positions(GT, -1);
        for (auto t : D.loop_tokens) positions[t] = 0;
        first_rows[E].clear();
        for (int64_t t = 0; t < GT; ++t) if (positions[t] == 0) {
            positions[t] = (int32_t) shared_tokens.size();
            if (g_seq_len > 0 && t % g_seq_len == 0) first_rows[E].push_back(positions[t]);
            shared_tokens.push_back((int32_t) t);
        }
        shared_q.assign(shared_tokens.size() * width, 0.0f);
        if (ref_ok) shared_v.assign(shared_tokens.size() * width, 0.0f);
        const auto & qx = static_cast<const optiq_dump &>(*ds).X;
        const auto & qg = static_cast<const optiq_dump &>(*dg).X;
        // Stable counting scatter: each destination owns its visits in original order.
        optiq_buffer<size_t> offsets(shared_tokens.size() + 1, 0);
        optiq_buffer<size_t> visits(TA);
        auto * const off = offsets.data();
        auto * const visit = visits.data();
        for (int64_t row = 0; row < TA; ++row)
            ++off[size_t(positions[token_of(row)]) + 1];
        for (size_t i = 1; i < offsets.size(); ++i) off[i] += off[i - 1];
        // Scatter backwards using end offsets, then restore run boundaries.
        for (int64_t row = TA; row > 0; --row)
            visit[--off[size_t(positions[token_of(row - 1)]) + 1]] = size_t(row - 1);
        for (size_t i = 0; i < shared_tokens.size(); ++i) off[i] = off[i + 1];
        off[shared_tokens.size()] = size_t(TA);
        float * const sq = shared_q.data();
        float * const sv = ref_ok ? shared_v.data() : nullptr;
        const float * const x = qx.data();
        const float * const g = qg.data();
        const float * const vg = ref_ok && rdg ? static_cast<const optiq_dump &>(*rdg).X.data() : nullptr;
        const uint16_t * const vx = ref_ok ? static_cast<const optiq_dump &>(*rds).Xh.data() : nullptr;
        par_for(shared_tokens.size(), [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const size_t dst = size_t(i) * width;
                for (size_t j = off[i]; j < off[i + 1]; ++j) {
                    const size_t row = visit[j], src = row * width;
                    const float gq = g[row], gv = vg ? vg[row] : 1.0f;
                    for (size_t k = 0; k < width; ++k) {
                        sq[dst + k] += gq * x[src + k];
                        if (ref_ok) sv[dst + k] += gv * optiq_reference::within_reference_precision(
                            x[src + k], vx[src + k]);
                    }
                }
            }
        }, 64);
    }
    if (folded && has_sh) {
        if (D.consume_group_inputs) ds->X.clear();
        if (ref_ok && g_ref->consume_group_inputs) rds->Xh.clear();
    }
    // Legacy visit rows are reduced once per stage, in stable token-run order.
    // The reference must be prepared first: precision matching reads Q rows.
    optiq_buffer<float> legacy_q_backing;
    std::vector<optiq_expert_rows> legacy_q, legacy_v;
    if (folded && !sparse) {
        legacy_q.resize(E);
        if (ref_ok) legacy_v.resize(E);
        const float * actual = static_cast<const optiq_dump &>(*dd).X.data();
        auto prepare_legacy = [&](bool vanilla) {
            auto & cache = vanilla ? legacy_v : legacy_q;
            const auto & routing = static_cast<const optiq_dump &>(*(vanilla ? rdw : dw)).X;

            const bool inplace = !vanilla && D.consume_group_inputs;
            float * backing = inplace ? legacy_q_backing.data() : nullptr;
            if (inplace) actual = backing;
            for (int64_t m = 0; m < E; ++m) {
                const auto & rows = vanilla ? erows_v[m] : erows[m];
                auto & dst = cache[m];
                std::vector<size_t> runs;
                for (size_t i = 0; i < rows.size(); ++i) {
                    const int32_t t = (int32_t) token_of(rows[i] / NU);
                    if (dst.tokens.empty() || dst.tokens.back() != t) {
                        dst.tokens.push_back(t);
                        runs.push_back(i);
                    }
                }
                runs.push_back(rows.size());
                if (dst.tokens.size() > SIZE_MAX / size_t(n)) throw std::length_error("folded member extent");
                if (inplace) {
                    dst.stored_width = n;
                    dst.borrowed_rows = backing;
                    dst.order.resize_uninitialized(dst.tokens.size());
                    for (size_t i = 0; i < dst.tokens.size(); ++i) dst.order[i] = rows[runs[i]];
                } else dst.contiguous.resize_uninitialized(dst.tokens.size() * size_t(n));
                float * const out = inplace ? backing : dst.contiguous.data();
                par_for(dst.tokens.size(), [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        float * d = out + (inplace ? size_t(rows[runs[i]]) : size_t(i)) * n;
                        for (size_t j = runs[i]; j < runs[i+1]; ++j) {
                            const int64_t row = rows[j];
                            const float c = routing[row];
                            const float * matched = nullptr;
                            if (vanilla) for (int64_t slot = 0; slot < NU; ++slot) {
                                const int64_t r = row / NU * NU + slot;
                                if (dd->ids[r] == m) { matched = actual + size_t(r) * n; break; }
                            }
                            for (int k = 0; k < n; ++k) {
                                const size_t pos = size_t(row) * n + k;
                                const float v = c * (vanilla ? (matched ? optiq_reference::within_reference_precision(matched[k], rdd->reference_row(size_t(row))[k]) : bf16_to_float(rdd->reference_row(size_t(row))[k])) : actual[pos]);
                                if (j == runs[i]) d[k] = v; else d[k] += v;
                            }
                        }
                    }
                }, 64);
            }
        };
        if (ref_ok && rdd->segmented_reference) {
            // Visit order is the stable tie-breaker in erows_v. Process each
            // source segment once, allocating accumulators only on first use.
            struct accumulator_index { size_t row, segment, task; };
            std::vector<std::unordered_map<int32_t, accumulator_index>> index(E);
            const auto & routing = static_cast<const optiq_dump &>(*rdw).X;
            const size_t total = size_t(TA) * NU;
            constexpr size_t S = optiq_dump::reference_segment_rows;
            struct visit { const uint16_t * ref; const float * matched; float coeff; size_t next; };
            struct task { float * out; size_t first, last; bool fresh; };
            std::array<visit, S> visits;
            std::array<task, S> tasks;
            for (size_t b = 0; b < total; b += S) {
                const size_t end = std::min(total, b + S), segment = b / S;
                size_t ntasks = 0;
                // Resolve allocations and mutable accessors before workers start.
                // A task owns one destination row and its stable visit chain.
                for (size_t row = b; row < end; ++row) {
                    const int32_t m = rdd->ids[row], token = int32_t(token_of(row / NU));
                    auto & dst = legacy_v[m];
                    auto inserted = index[m].try_emplace(token, accumulator_index{dst.tokens.size(), segment, ntasks});
                    auto & entry = inserted.first->second;
                    const size_t j = row - b;
                    const uint16_t * vr = rdd->reference_row(row);
                    const float * matched = nullptr;
                    for (int64_t slot = 0; slot < NU; ++slot) {
                        const size_t r = row / NU * NU + slot;
                        if (dd->ids[r] == m) { matched = actual + r * n; break; }
                    }
                    visits[j] = {vr, matched, routing[row], S};
                    if (inserted.second || entry.segment != segment) {
                        float * out = inserted.second ? dst.append(token, n) : dst.row(entry.row, n);
                        entry.segment = segment;
                        entry.task = ntasks;
                        tasks[ntasks++] = {out, j, j, inserted.second};
                    } else {
                        auto & t = tasks[entry.task];
                        visits[t.last].next = j;
                        t.last = j;
                    }
                }
                par_for(ntasks, [&](int64_t first, int64_t last) {
                    for (int64_t i = first; i < last; ++i) {
                        const auto & t = tasks[i];
                        bool fresh = t.fresh;
                        for (size_t j = t.first; j != S; j = visits[j].next) {
                            const auto & v = visits[j];
                            for (int k = 0; k < n; ++k) {
                                const float value = v.coeff * (v.matched ? optiq_reference::within_reference_precision(v.matched[k], v.ref[k]) : bf16_to_float(v.ref[k]));
                                if (fresh) t.out[k] = value; else t.out[k] += value;
                            }
                            fresh = false;
                        }
                    }
                }, 16);
                // All readers have joined before releasing the BF16 segment.
                if (g_ref->consume_group_inputs) rdd->reference_segments[segment].clear();
            }
            for (auto & dst : legacy_v) dst.prepare(n, n);
        } else if (ref_ok) prepare_legacy(true);
        if (ref_ok && g_ref->consume_group_inputs) rdd->clear_reference();
        if (D.consume_group_inputs) legacy_q_backing = std::move(dd->X);
        prepare_legacy(false);
        if (D.consume_group_inputs && !legacy_q_backing.empty()) {
            // Compact in ascending physical-row order: destination <= source,
            // so no unread folded row can be overwritten.
            struct folded_row { size_t physical, target; };
            size_t count = 0;
            for (const auto & dst : legacy_q) count += dst.tokens.size();
            optiq_buffer<folded_row> index;
            index.resize_uninitialized(count);
            auto * entries = index.data();
            size_t j = 0;
            for (const auto & dst : legacy_q) {
                for (size_t i = 0; i < dst.tokens.size(); ++i) {
                    entries[j] = {dst.order[i], j};
                    ++j;
                }
            }
            if (count) std::sort(entries, entries + count, [](const folded_row & a, const folded_row & b) {
                return a.physical < b.physical;
            });
            float * backing = legacy_q_backing.data();
            for (size_t i = 0; i < count; ++i) {
                const auto & row = entries[i];
                if (row.physical != i)
                    std::memmove(backing + i * size_t(n), backing + row.physical * size_t(n), size_t(n) * sizeof(float));
            }
            // Each target is unique and denotes expert-major logical order.
            // Resolve permutation cycles within the compact prefix only.
            for (size_t i = 0; i < count; ++i) {
                while (entries[i].target != i) {
                    const size_t target = entries[i].target;
                    std::swap_ranges(backing + i * size_t(n), backing + (i + 1) * size_t(n),
                                     backing + target * size_t(n));
                    std::swap(entries[i].target, entries[target].target);
                }
            }
            index.clear();
            legacy_q_backing.trim_tail(count * size_t(n));
            size_t offset = 0;
            for (auto & dst : legacy_q) {
                dst.borrowed_rows = backing + offset * size_t(n);
                offset += dst.tokens.size();
                dst.order.clear();
            }
        }
        if (D.consume_group_inputs) {
            dd->X.clear();
            if (has_sh) ds->X.clear();
        }
        if (ref_ok && g_ref->consume_group_inputs && has_sh) rds->Xh.clear();
        erows.clear(); erows_v.clear();
    }
    if (sparse) {
        auto prepare = [&](optiq_dump & dump) {
            for (auto & kv : dump.experts) kv.second.prepare(dump.C, n);

        };
        prepare(*dd);
        if (ref_ok && rdd != dd) prepare(*rdd);
        for (const auto & kv : dd->experts) {
            const auto & tokens = kv.second.tokens;
            for (size_t i = 0; i < tokens.size(); ++i)
                if (g_seq_len > 0 && tokens[i] % g_seq_len == 0) first_rows[kv.first].push_back(i);
        }
    }
    if (ref_ok && !drift && g_ref) fprintf(stderr, "%s: the distance of the stream after the attention block is not known: the group is pulled to the vanilla output only\n", wd.name.c_str());

    // Rows of the group are split over the devices. Every shard keeps its error group (rows x tokens floats) resident while the
    // members go through it, so a member's input rows cross the PCIe bus once per device and pass. With one shard per device
    // that is 4 uploads of a member (Y, D, two sweeps); many small shards uploaded it 4 times each. When the devices cannot
    // hold their share, the rows are cut into more shards (a multiple of the number of devices) that run one after another.
    const int64_t nd = (int64_t) devs.size();
    // Shared expert activations and prepared weights are already resident. Only
    // incremental per-shard allocations belong in the concurrency calculation.
    const int max_width = std::max(n, has_sh ? (int) ws.ne0 : n);
    int64_t max_tokens = 1;
    size_t max_gather = 0, max_metadata = 0;
    for (int64_t m = 0; m < M; ++m) {
        const size_t width = m < E ? wd.ne0 : ws.ne0;
        size_t tq = 0, tv = 0;
        if (sparse) {
            auto q = dd->experts.find(m);
            if (q != dd->experts.end()) tq = q->second.tokens.size();
            if (ref_ok) { auto v = rdd->experts.find(m); if (v != rdd->experts.end()) tv = v->second.tokens.size(); }
        } else {
            tq = m < E ? counts[m] : folded ? shared_tokens.size() : TA;
            tv = ref_ok ? (m < E ? counts_v[m] : folded ? shared_tokens.size() : TA) : 0;
            if (!folded) max_gather = std::max(max_gather, std::max(m < E ? tq : size_t(0), folded && m == E ? size_t(0) : tv) * width * sizeof(float));
            if (!folded) max_metadata = std::max(max_metadata, std::max(tq, tv) * (sizeof(float) + sizeof(int32_t)));
        }
        max_tokens = std::max<int64_t>(max_tokens, std::max(tq, tv));
    }
    int workers = getenv("OPTIQ_GROUP_WORKERS") ? std::max(1, std::min(16, atoi(getenv("OPTIQ_GROUP_WORKERS")))) : 2;
    size_t kAhead = getenv("OPTIQ_AHEAD") ? (size_t) std::max(1, atoi(getenv("OPTIQ_AHEAD"))) : 4;
    kAhead = std::min<size_t>(kAhead, M);
    const size_t requested_shards = getenv("OPTIQ_SHARDS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_SHARDS"))) : 1;
    std::vector<int64_t> bound;
    int64_t S = 0, nthreads = 0;
    std::vector<std::vector<int64_t>> lane_shards;
    std::vector<int> shard_devices;
    optiq_buffer<uint8_t> all_q(pwd->plain_rows().size());
    optiq_buffer<uint8_t> sh(has_sh ? pws->plain_rows().size() : 0);
    optiq_mem::shed();
    const size_t host_room = optiq_storage_detail::incremental_room();
    const size_t tile_mb = getenv("OPTIQ_TILE_MB") ? std::strtoull(getenv("OPTIQ_TILE_MB"), nullptr, 10) : 32;
    const long double tile = std::min<long double>((long double) tile_mb * (1 << 20), (long double) max_tokens * max_width * 4);
    const long double shared_moments = D.exit_drift ? 0 : (long double) M * max_width * sizeof(float);
    // Cached pinned tiles can be up to twice the requested size plus 8 MiB each.
    const long double pinned = 4 * tile + (size_t(16) << 20);
    const long double member_fixed = max_gather + (long double) max_metadata;
    for (; workers >= 1; --workers) {
        struct lane { int device; int64_t cap; };
        std::vector<lane> candidates;
        for (int64_t i = 0; i < nd; ++i) {
            const int64_t cap = optiq_group_row_capacity(devs[i], GT, R, workers, max_width, max_tokens);
            if (cap > 0) for (int j = 0; j < workers; ++j) candidates.push_back({devs[i], cap});
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](const lane & a, const lane & b) { return a.cap > b.cap; });
        if (candidates.size() > size_t(R)) candidates.resize(R);
        const long double moment_scratch = D.exit_drift ? 0 : 8.L * max_width * (1 + std::max(1u, std::thread::hardware_concurrency()));
        for (size_t ahead = kAhead; ahead >= 1 && bound.empty(); --ahead) {
            const long double fixed = pinned + 4.L * max_tokens + M + (ahead + 1) * (member_fixed + moment_scratch);
            const long double per_row = 4.L * max_width + 1024.L + (ahead + 1) * 12.L * max_width;
            for (int64_t lanes = candidates.size(); lanes >= 1; --lanes) {
                const long double room = host_room - shared_moments - lanes * fixed;
                if (room < lanes * per_row) continue;
                const int64_t host_rows = (int64_t) std::min<long double>(R, std::floor(room / per_row));
                // Allocate the shared host row budget proportionally to each lane's GPU capacity.
                // Each lane keeps its own maximum for its entire lifetime, including cached tiles.
                std::vector<int64_t> caps(lanes, 1);
                long double total = 0;
                for (int64_t j = 0; j < lanes; ++j) total += candidates[j].cap - 1;
                int64_t left = host_rows - lanes;
                const int64_t extra = (int64_t) std::min<long double>(left, total);
                for (int64_t j = 0; j < lanes; ++j) {
                    const int64_t add = total ? (int64_t) std::floor(extra * (long double)(candidates[j].cap - 1) / total) : 0;
                    caps[j] += add; left -= add;
                }
                for (int64_t j = 0; j < lanes && left > 0; ++j) {
                    const int64_t add = std::min(left, candidates[j].cap - caps[j]);
                    caps[j] += add; left -= add;
                }
                int64_t wave_cap = 0;
                for (auto c : caps) wave_cap += c;
                const int64_t wanted = std::min<int64_t>(R, requested_shards);
                const int64_t waves = std::max(1 + (R - 1) / wave_cap, 1 + (wanted - 1) / lanes);
                // Divide each wave proportionally, then split existing shards if the requested minimum needs it.
                std::vector<std::pair<int64_t, int64_t>> pieces;
                int64_t remaining = R;
                for (int64_t w = 0; w < waves && remaining; ++w) {
                    const int64_t count = 1 + (remaining - 1) / (waves - w);
                    int64_t assigned = 0, cumulative = 0;
                    for (int64_t j = 0; j < lanes; ++j) {
                        cumulative += caps[j];
                        const int64_t end = (int64_t)((long double)count * cumulative / wave_cap);
                        const int64_t rows = (j + 1 == lanes ? count : end) - assigned;
                        if (rows) pieces.emplace_back(j, rows);
                        assigned += rows;
                    }
                    remaining -= count;
                }
                for (size_t j = 0; pieces.size() < size_t(wanted) && j < pieces.size(); ++j) {
                    while (pieces[j].second > 1 && pieces.size() < size_t(wanted)) {
                        const auto lane_id = pieces[j].first;
                        const auto half = pieces[j].second / 2;
                        pieces[j].second -= half;
                        pieces.emplace_back(lane_id, half);
                    }
                }
                bound.push_back(0);
                lane_shards.resize(lanes);
                for (const auto & piece : pieces) {
                    const auto j = piece.first, rows = piece.second;
                    if (rows <= 0 || rows > caps[j]) throw std::runtime_error("invalid group shard capacity");
                    lane_shards[j].push_back(shard_devices.size());
                    shard_devices.push_back(candidates[j].device);
                    bound.push_back(bound.back() + rows);
                }
                if (bound.back() != R) throw std::runtime_error("invalid group shard coverage");
                S = shard_devices.size(); nthreads = lanes; kAhead = ahead;
                break;
            }
        }
        if (!bound.empty()) break;
    }
    if (bound.empty()) { fprintf(stderr, "no workspace for one MoE output row\n"); return 1; }
    const std::string group_scope = "L" + L.substr(4, L.size() - 5) + "/MoE";
    optiq_log::write(stderr, group_scope, optiq_log::tone::label,
        "%lld routed experts + %d shared | %lld output-row shards | %lld GPUs | build 2 passes + search 2 sweeps",
        (long long) E, has_sh ? 1 : 0, (long long) S, (long long) nd);
    struct sweep_stat { double k2 = 0, dmax = 0, secs = 0; int64_t brk = 0, sb = 0, eb = 0; };
    std::vector<std::array<sweep_stat, 2>> stat(S);
    std::array<std::vector<float>, 2> peaks{std::vector<float>(R), std::vector<float>(R)};
    std::atomic<bool> failed{false};
    const auto t_all = std::chrono::steady_clock::now();
    const double t_load = std::chrono::duration<double>(t_all - t_enter).count();
    // Every expert is visited once per shard in each of four phases. These are
    // work visits, not neurons or distinct experts; build/search costs differ.
    std::array<std::atomic<int64_t>, 4> phase_done;
    for (auto & phase : phase_done) phase.store(0);
    optiq_progress group_progress(group_scope, "", S * M * 4, true, "", 0, [&] {
        const char * names[] = {ref_ok ? "reference" : "signal", "starts", "search 1/2", "search 2/2"};
        std::string text;
        for (int i = 0; i < 4; ++i) {
            char percent[32];
            std::snprintf(percent, sizeof(percent), " %3.0f%%", 100.0 * double(phase_done[i].load()) / double(S * M));
            if (i) text += " | ";
            text += names[i]; text += percent;
        }
        return text;
    });
    auto visit_done = [&](int phase) { ++phase_done[phase]; group_progress.advance(); };

    // Moments depend on member inputs, not on the output rows of a shard.
    struct member_moments { std::once_flag once; std::vector<float> values; };
    std::vector<member_moments> moments(D.exit_drift ? 0 : M);
    uint8_t * const all_q_ptr = all_q.data();
    uint8_t * const sh_ptr = sh.data();
    auto shard = [&](int64_t si) {
        const int device = shard_devices[si];
        const int64_t r0 = bound[si], r1 = bound[si + 1], Rs = r1 - r0;
        optiq_buffer<uint8_t> ready_owner(M, 0);
        uint8_t * const ready = ready_owner.data();
        // the members differ in the width of their inputs (the routed experts and the shared expert have their own hidden widths)
        auto nm = [&](int64_t m) { return m < E ? (int) wd.ne0 : (int) ws.ne0; };
        auto qm = [&](int64_t m) { return m < E ? pwd->qt : pws->qt; };                    // and the type of its quantization
        // the rows of this shard of member m as floats: in place for a matrix, made into `own` for a bank kept as the file has it
        auto shard_rows = [&](int64_t m, optiq_buffer<float> & own) -> const float * {
            const wtensor & w = m < E ? wd : ws;
            if (!w.data.empty()) return static_cast<const optiq_buffer<float> &>(w.data).data() + ((size_t) (m < E ? m : 0) * R + r0) * nm(m);
            own.resize_uninitialized((size_t) Rs * nm(m));
            w.rows(m < E ? m : 0, r0, Rs, own.data());
            return static_cast<const optiq_buffer<float> &>(own).data();
        };
        auto plain_at = [&](int64_t m) -> const uint8_t * {
            const size_t rb = ggml_row_size((ggml_type) qm(m), nm(m));
            return (m < E ? pwd->plain_rows().data() + (size_t) m * R * rb : pws->plain_rows().data()) + (size_t) r0 * rb;
        };
        auto candidate_at = [&](int64_t m) -> uint8_t * {
            const size_t rb = ggml_row_size((ggml_type) qm(m), nm(m));
            return (m < E ? all_q_ptr + (size_t) m * R * rb : sh_ptr) + (size_t) r0 * rb;
        };
        auto current_at = [&](int64_t m) -> const uint8_t * {
            return ready[m] ? candidate_at(m) : plain_at(m);
        };
        // what a member needs on the host; built by a task that runs while the device works on the member before
        struct memb {
            optiq_owned_array<float> Aown;      // short-lived gather target: plain memory, never a scratch file
            optiq_buffer<float> c, err;
            std::vector<int32_t> tok;
            const std::vector<int32_t> * shared_tokens = nullptr;
            const int32_t * token_data() const { return shared_tokens ? shared_tokens->data() : tok.data(); }
            const float * coefficients() const { return shared_tokens ? nullptr : c.data(); }
            const float * A = nullptr;
            optiq_owned_array<uint16_t> A16own;  // the gather of a member whose capture is bf16
            const uint16_t * A16 = nullptr;      // its inputs in bf16 (A null): the engine widens them on the device
            optiq_activation_source source{};
            const optiq_activation_source * input_source() const { return source.row ? &source : nullptr; }
            int64_t T = 0;
            optiq_mem::gate hold;                 // the memory of Aown, from the issue of the member to its use
            optiq_buffer<float> xown;             // the rows of the shard of an expert of a bank kept as the file has it, as floats
            const float * x = nullptr;            // the rows of the shard of the member as floats
        };
        // Legacy loop dumps contain one row per visit. Count the sorted token runs
        // before allocating the member, so no unfused activation array is needed.
        // (an input in bf16 is 2 bytes; the rows of the shard of an expert of a bank kept as the file has it are made floats too)
        const size_t in_q = !dd->Xb.empty() ? 2 : sizeof(float), in_v = !dd->Xb.empty() ? 2 : sizeof(float);
        auto shard_bytes = [&](int64_t m) -> size_t { return m < E && wd.data.empty() ? (size_t) Rs * nm(m) * sizeof(float) : 0; };
        auto member_bytes = [&](int64_t m) -> size_t { return shard_bytes(m) + (folded ? 0 : m < E ? counts[m] * (size_t) nm(m) * in_q : 0); };
        auto member_bytes_v = [&](int64_t m) -> size_t {
            return shard_bytes(m) + (folded ? 0 : m < E ? counts_v[m] * (size_t) nm(m) * in_v : (has_sh && !ds->Xb.empty()) ? 0 : (size_t) TA * nm(m) * sizeof(float));
        };
        auto make_memb = [&](int64_t m, bool init, bool vanilla = false) {
            const int n = nm(m);
            memb mb;
            mb.x = shard_rows(m, mb.xown);              // (the buffer moves with the member, its data stays where it is)
            if (folded && m == E) {
                mb.T = shared_tokens.size();
                mb.A = vanilla ? static_cast<const optiq_buffer<float> &>(shared_v).data() : static_cast<const optiq_buffer<float> &>(shared_q).data();
                mb.shared_tokens = &shared_tokens;
                if (vanilla) return mb;
            } else if (folded && !sparse) {
                const auto & prepared = (vanilla ? legacy_v : legacy_q)[m];
                mb.T = prepared.tokens.size();
                if (prepared.borrowed_rows || !prepared.segments.empty()) mb.source = prepared.source();
                else mb.A = prepared.contiguous.data();
                mb.shared_tokens = &prepared.tokens;
                if (vanilla) return mb;
            } else if (sparse) {
                const auto & experts = static_cast<const optiq_dump &>(*(vanilla ? rdd : dd)).experts;
                auto it = experts.find(m);
                if (it != experts.end()) {
                    mb.T = it->second.tokens.size();
                    mb.source = it->second.source();
                    mb.shared_tokens = &it->second.tokens;
                }
                if (vanilla) return mb;
            } else if (vanilla) {
                // the member on the vanilla stream: the inputs of the bf16 expert there, the router weights of the vanilla routing
                const uint16_t * src = m < E ? nullptr : static_cast<const optiq_dump &>(*rds).Xh.data();
                // a bf16 capture: the quantized input is a bf16 value too, so where it is in the rounding cell of the reference it
                // is the reference: the vanilla inputs are the reference rows as they are
                if (!(m < E ? dd : ds)->Xb.empty()) {
                    if (m < E) {
                        const auto & rows = erows_v[m];
                        mb.T = (int64_t) rows.size();
                        mb.c.resize(mb.T); mb.tok.resize(mb.T);
                        float * const coeff = mb.c.data();
                        if (mb.T) mb.A16own = optiq_owned_array<uint16_t>((size_t) mb.T * n);
                        uint16_t * dst = mb.T ? mb.A16own.data() : nullptr;
                        par_for(mb.T, [&](int64_t b, int64_t e) {
                            for (int64_t i = b; i < e; ++i) {
                                memcpy(dst + (size_t) i * n, rdd->reference_row(size_t(rows[i])), (size_t) n * 2);
                                coeff[i] = static_cast<const optiq_dump &>(*rdw).X[rows[i]];
                                mb.tok[i] = (int32_t) (rows[i] / NU);
                            }
                        }, 256);
                        mb.A16 = mb.T ? mb.A16own.data() : nullptr;
                    } else {
                        mb.T = TA;
                        mb.A16 = src;
                        if (rdg) { const auto & gate = static_cast<const optiq_dump &>(*rdg).X; mb.c.assign(gate.begin(), gate.end()); } else mb.c.assign((size_t) TA, 1.0f);
                        mb.tok.resize(TA);
                        for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
                    }
                    return mb;
                }
                if (m < E) {
                    const auto & rows = erows_v[m];
                    mb.T = (int64_t) rows.size();
                    mb.c.resize(mb.T); mb.tok.resize(mb.T);
                    float * const coeff = mb.c.data();
                    if (mb.T) mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                    float * dst = mb.T ? mb.Aown.data() : nullptr;
                    par_for(mb.T, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) {
                            const uint16_t * s = rdd->reference_row(size_t(rows[i]));
                            float * d = dst + (size_t) i * n;
                            // Routes may differ (or be reordered): only compare
                            // the same expert on the same output token.
                            const int64_t token = rows[i] / NU;
                            const float * actual = nullptr;
                            for (int64_t slot = 0; slot < NU; ++slot) {
                                const int64_t row = token * NU + slot;
                                if (dd->ids[row] == m) { actual = static_cast<const optiq_dump &>(*dd).X.data() + size_t(row) * n; break; }
                            }
                            for (int l = 0; l < n; ++l) d[l] = actual
                                ? optiq_reference::within_reference_precision(actual[l], s[l]) : bf16_to_float(s[l]);
                            coeff[i] = static_cast<const optiq_dump &>(*rdw).X[rows[i]];
                            mb.tok[i] = (int32_t) (rows[i] / NU);
                        }
                    }, 256);
                } else {
                    mb.T = TA;
                    mb.Aown = optiq_owned_array<float>((size_t) TA * n);
                    float * dst = mb.Aown.data();
                    par_for(TA, [&](int64_t b, int64_t e) {
                        for (int64_t t = b; t < e; ++t) {
                            const uint16_t * s = src + (size_t) t * n;
                            float * d = dst + (size_t) t * n;
                            const float * actual = static_cast<const optiq_dump &>(*ds).X.data() + size_t(t) * n;
                            for (int l = 0; l < n; ++l)
                                d[l] = optiq_reference::within_reference_precision(actual[l], s[l]);
                        }
                    }, 256);
                    if (rdg) { const auto & gate = static_cast<const optiq_dump &>(*rdg).X; mb.c.assign(gate.begin(), gate.end()); } else mb.c.assign((size_t) TA, 1.0f);
                    mb.tok.resize(TA);
                    for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
                }
                mb.A = mb.T ? mb.Aown.data() : nullptr;
                return mb;
            }
            if (folded) { /* immutable expert input already bound */ }
            else if (m < E && !dd->Xb.empty()) {
                // the rows of one expert, bf16 as the capture keeps them, gathered on all cores
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.A16own = optiq_owned_array<uint16_t>((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                float * const coeff = mb.c.data();
                const uint16_t * src = static_cast<const optiq_dump &>(*dd).Xb.data();
                const auto & weights_x = static_cast<const optiq_dump &>(*dw).X;
                uint16_t * dst = mb.A16own.data();
                par_for(mb.T, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        memcpy(dst + (size_t) i * n, src + (size_t) rows[i] * n, (size_t) n * 2);
                        coeff[i] = weights_x[rows[i]];
                        mb.tok[i] = (int32_t) (rows[i] / NU);
                    }
                }, 1024);
                mb.A16 = mb.A16own.data();
            } else if (m == E && !ds->Xb.empty()) {
                mb.T = TA;
                mb.A16 = static_cast<const optiq_dump &>(*ds).Xb.data();
                const auto & gate = static_cast<const optiq_dump &>(*dg).X;
                mb.c.assign(gate.begin(), gate.end());
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            } else if (m < E) {
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                float * const coeff = mb.c.data();
                // the rows of one expert are scattered over the whole dump: gather them on all cores
                const optiq_buffer<float> & rows_x = dd->X, & weights_x = dw->X;
                const float * src = rows_x.data();
                float * dst = mb.Aown.data();
                par_for(mb.T, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        memcpy(dst + (size_t) i * n, src + (size_t) rows[i] * n, (size_t) n * 4);
                        coeff[i] = weights_x[rows[i]];
                        mb.tok[i] = (int32_t) (rows[i] / NU);
                    }
                }, 1024);
                mb.A = mb.Aown.data();
            } else {
                mb.T = TA;
                mb.A = static_cast<const optiq_dump &>(*ds).X.data();
                const auto & gate = static_cast<const optiq_dump &>(*dg).X;
                mb.c.assign(gate.begin(), gate.end());
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            }
            if (mb.T == 0 || init) {
                const size_t bytes = (size_t) Rs * ggml_row_size((ggml_type) qm(m), n);
                if (!D.exit_drift && !ready[m]) {
                    optiq_buffer<uint8_t> initial;
                    // with the imatrix of the calibration text, the stock quantizer's start of the member (its slice of in_sum2)
                    const std::vector<float> imat = mb.T == 0 ? std::vector<float>()
                        : imatrix_columns(m < E ? wd.name : ws.name, m < E ? m : 0, m < E ? wd.ne0_orig : ws.ne0_orig, n);
                    if (mb.T == 0) quantize_rows(mb.x, Rs, n, nullptr, initial, qm(m));
                    else if (!imat.empty()) quantize_rows(mb.x, Rs, n, imat.data(), initial, qm(m));
                    else {
                        auto & mm = moments[m];
                        std::call_once(mm.once, [&] { mm.values = diag_m2(mb.A, mb.T, n, mb.input_source(), mb.A16); });
                        quantize_rows(mb.x, Rs, n, mm.values.data(), initial, qm(m));
                    }
                    memcpy(candidate_at(m), initial.data(), bytes);
                    ready[m] = 1;
                }
                if (mb.T == 0) {
                    if (!ready[m]) { memcpy(candidate_at(m), plain_at(m), bytes); ready[m] = 1; }
                    return mb;
                }
                optiq_buffer<float> xq;
                dequant(current_at(m), Rs, n, xq, qm(m));
                mb.err.resize((size_t) Rs * n);
                const float * x = mb.x;
                // what the member adds to the group: its error; with the pull to the vanilla output, the whole start (the bf16 part of it is the
                // output of the member on its own input, which the vanilla output is compared with)
                float * const err = mb.err.data();
                const float * const quant = xq.data();
                par_for((int64_t) mb.err.size(), [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) err[i] = ref_ok ? quant[i] : quant[i] - x[i]; }, 1 << 16);
            }
            return mb;
        };

        // members gathered ahead of the device. The sweeps used to look one member ahead and spent their time waiting for
        // a single-threaded gather: the engine itself was idle for most of the stage
        // two passes over the members, one error group alive at a time: the bf16 output of the group (only for the row sizes
        // t_r) and then the error of the start. Both groups at once would not fit next to the model for the rows of a device
        // With the pull to the vanilla output the group of the first pass (minus the vanilla output) is the one the second pass adds the
        // quantized members to: one group, as before, not two
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> gD_owner(nullptr, optiq_group_free), vanilla_group(nullptr, optiq_group_free);
        std::vector<float> tsig(Rs);
        for (int pass = 0; pass < 2 && !failed; ++pass) {
            std::unique_ptr<optiq_group, decltype(&optiq_group_free)> own(ref_ok && pass == 1 ? vanilla_group.release() : optiq_group_create(device, Rs, GT), optiq_group_free);
            if (!own) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) Rs, (long long) TA); failed = true; return; }
            std::deque<std::future<memb>> ahead;
            int64_t issued = 0;
            const bool init = pass == 1;
            const bool vanilla = ref_ok && pass == 0;           // the members of the first pass are the vanilla ones
            auto fill = [&]() {
                while (ahead.size() < kAhead && issued < M) {
                    optiq_mem::gate g(vanilla ? member_bytes_v(issued) : member_bytes(issued), "MoE member", ahead.empty());
                    if (!g.ok()) break;               // not enough memory for one more ahead: the device gets on with what it has
                    const int64_t m = issued++;
                    ahead.push_back(std::async(std::launch::async, [&make_memb, m, init, vanilla, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, init, vanilla);
                        mb.hold = std::move(g);
                        return mb;
                    }));
                }
            };
            fill();
            for (int64_t m = 0; m < M && !failed; ++m) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                memb mb = ahead.front().get();
                ahead.pop_front();
                fill();
                if (mb.T == 0) { visit_done(pass); continue; }
                const int n = nm(m);
                const auto & first = first_rows[m];
                const bool bos = init && ref_ok && !first.empty();
                const int rc = optiq_group_add_source(own.get(), mb.A, mb.input_source(), mb.A16, mb.T, n,
                    init ? mb.err.data() : mb.x, Rs, mb.coefficients(), mb.token_data(),
                    vanilla ? -1.0f : 1.0f, bos ? mb.x : nullptr,
                    bos ? first.data() : nullptr, bos ? int64_t(first.size()) : 0);
                if (rc) { failed = true; break; }
                visit_done(pass);
            }
            if (failed) return;
            if (!init) {
                std::vector<double> s2(Rs), mx(Rs);
                if (optiq_group_row_stats(own.get(), s2.data(), mx.data())) { failed = true; return; }
                for (int64_t r = 0; r < Rs; ++r) tsig[r] = (float) sqrt(s2[r] / (double) GT);
                if (ref_ok) {
                    // tsig includes every vanilla token. BOS then starts at zero: only quantization error is fitted there.
                    if (g_seq_len > 0 && optiq_group_clear_first(own.get(), g_seq_len)) { failed = true; return; }
                    if (drift && optiq_group_add_drift(own.get(), drift->data(), R, r0, g_seq_len)) { failed = true; return; }
                    vanilla_group = std::move(own);
                }
            } else {
                gD_owner = std::move(own);
            }
        }
        if (failed) return;
        optiq_group * gD = gD_owner.get();
        for (int sweep = 0; sweep < 2 && !failed; ++sweep) {
            optiq_report tot{};
            double secs_tot = 0;
            std::deque<std::future<memb>> sweep_ahead;
            int64_t sweep_issued = M - 1;
            auto sweep_fill = [&]() {
                while (sweep_ahead.size() < kAhead && sweep_issued >= 0) {
                    optiq_mem::gate g(member_bytes(sweep_issued), "MoE member", sweep_ahead.empty());
                    if (!g.ok()) break;
                    const int64_t m = sweep_issued--;
                    sweep_ahead.push_back(std::async(std::launch::async, [&make_memb, m, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, false);
                        mb.hold = std::move(g);
                        return mb;
                    }));
                }
            };
            sweep_fill();
            for (int64_t m = M - 1; m >= 0 && !failed; --m) {              // the shared expert first, then the experts
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                memb mb = sweep_ahead.front().get();
                sweep_ahead.pop_front();
                sweep_fill();
                if (mb.T == 0) { visit_done(2 + sweep); continue; }
                const int n = nm(m);
                const size_t rb = ggml_row_size((ggml_type) qm(m), n);
                const uint8_t * plain = (m < E ? pwd->plain_rows().data() + (size_t) m * R * rb : pws->plain_rows().data()) + (size_t) r0 * rb;
                const void * starts[2] = { current_at(m), plain };
                optiq_slice sl{};
                sl.group = gD; sl.tok = mb.token_data();
                sl.x = mb.x; sl.nrow = Rs; sl.n = n; sl.A = mb.A; sl.A16 = mb.A16; sl.source = mb.input_source(); sl.T = mb.T; sl.c = mb.coefficients(); sl.t = tsig.data();
                sl.starts = starts; sl.n_starts = (is_iquant(qm(m)) || starts[0] == starts[1]) ? 1 : 2; sl.device = device; sl.type = oq_type_of(qm(m));
                result res;
                res.blocks.resize(ggml_row_size((ggml_type) qm(m), n) * Rs);
                auto t0 = std::chrono::steady_clock::now();
                if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) { fprintf(stderr, "engine failed on member %lld\n", (long long) m); failed = true; break; }
                visit_done(2 + sweep);
                secs_tot += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tot.start_broken += res.rep.start_broken; tot.end_broken += res.rep.end_broken;
                memcpy(candidate_at(m), res.blocks.data(), res.blocks.size());
                ready[m] = 1;
            }
            if (failed) break;
            // the group after the sweep: kappa2 and broken rows of the MoE output
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gD, s2.data(), mx.data())) { failed = true; break; }
            sweep_stat & st = stat[si][sweep];
            for (int64_t r = 0; r < Rs; ++r) {
                st.k2 += s2[r] / (double) GT;
                st.brk += mx[r] > tsig[r];
                const double peak = mx[r] / std::max<double>(tsig[r], 1e-30);
                peaks[sweep][r0 + r] = float(peak);
                st.dmax = std::max(st.dmax, peak);
            }
            st.sb = tot.start_broken; st.eb = tot.end_broken; st.secs = secs_tot;
        }
        gD_owner.reset();
        optiq_engine_release();
    };
    // Each lane executes only shards admitted for its own device.
    optiq_engine_set_device_workers(workers);
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    for (int64_t j = 0; j < nthreads; ++j) th.emplace_back([&, j] {
        try {
            for (int64_t si : lane_shards[j]) { if (failed) break; shard(si); }
        } catch (const std::exception & e) {
            fprintf(stderr, "group worker: %s\n", e.what()); failed = true;
        } catch (...) { fprintf(stderr, "group worker failed\n"); failed = true; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    optiq_engine_set_device_workers(1);
    if (failed) return 1;
    group_progress.finish();
    for (int sweep = 0; sweep < 2; ++sweep) {
        double k2 = 0, dmax = 0, secs = 0;
        int64_t brk = 0, sb = 0, eb = 0;
        for (int64_t si = 0; si < S; ++si) {
            const sweep_stat & st = stat[si][sweep];
            k2 += st.k2; brk += st.brk; sb += st.sb; eb += st.eb; dmax = std::max(dmax, st.dmax); secs = std::max(secs, st.secs);
        }
        const auto counts = quality_counts(R, brk);
        const auto metrics = quality_metrics(k2 / R, dmax, median_peak(peaks[sweep]));
        const std::string label = "search " + std::to_string(sweep + 1) + "/2";
        optiq_log::write(stdout, group_scope, optiq_log::tone::complete,
            "%-36s | %s\n%s | %6.1fs\nexpert rows broken %lld -> %lld",
            label.c_str(), counts.c_str(), metrics.c_str(), secs, (long long) sb, (long long) eb);
    }
    optiq_log::write(stdout, group_scope, optiq_log::tone::complete, "done | load %.1fs | build + search %.1fs", t_load,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    emit(out, wd.name, std::move(all_q));
    if (has_sh) {
        emit(out, ws.name, std::move(sh));
    } else if (!name_sh.empty()) {
        if (run_plain_stage({ st.weights[1] }, L, devs, D, out)) return 1;
    }
    return 0;
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The values of a gated delta product (a stage with `gdp`; the weights of src/models/optiq-gdp.h): the r updates of a token add their values into the
// state of a head, and what the layer takes from the token is, per head and channel c of the value, the sum over the updates j of
//     gamma[j][h][t] * silu'(z[j][h][c][t]) * sum_tau w[j][h][c][tau] (a_{t - tau} . e[j][h][c])
// (gamma: the weight of the update, silu' and the taps w: the activation and the convolution of the channel, a: the input of the projection, e: the error of the row).
// The updates are the members of one output group of V channels per head, as the experts of a MoE: the group is searched the same way (a pass that makes it
// of the vanilla members and one that adds the quantized ones, then two sweeps of members, each against the rest of the group), with the taps and the factor of the
// row in the engine. The errors of the updates of a channel may cancel on the output: the rows of different updates are searched against each other.
// END mathematical exposition.
static int run_gdp_value_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out) {
    const std::string name = L + st.weights[0] + ".weight";
    if (!wanted(name)) return 0;
    auto pw = take_tensor(name);
    if (!pw) {
        if (must_have(name)) { fprintf(stderr, "%s is in the model but not in the weight files (--ol-model lists every shard)\n", name.c_str()); return 1; }
        return 0;
    }
    const auto & geo = D.gdp;
    const auto conv = D.writer_conv.find("ssm_conv1d");
    auto dd = get_dump(D, name);
    const auto git = D.mem.find("gdp_gamma"), sit = D.mem.find("gdp_silu_v");
    if (!dd || git == D.mem.end() || sit == D.mem.end() || conv == D.writer_conv.end() || geo.heads <= 0 || geo.updates <= 0 || geo.width <= 0) {
        fprintf(stderr, "%s: the dumps of the values of the gated delta product are missing\n", name.c_str());
        return 1;
    }
    const wtensor & w = pw->w;
    const int n = (int) w.ne0;
    pad_dump(*dd, n);
    const int64_t H = geo.heads, Rr = geo.updates, V = geo.width, RT = Rr * H * V;
    const int K = (int) conv->second.K;
    const optiq_dump & gq = *git->second, & sq = *sit->second;
    const int64_t T = (int64_t) (dd->rows_values() / (size_t) n);
    const int64_t seq = g_seq_len;
    if (w.ne1 != RT || w.ne2 != 1 || K < 1 || K > 8 || geo.first_channel + RT > conv->second.channels || int64_t(conv->second.taps.size()) != K * conv->second.channels ||
        gq.C != H * Rr || int64_t(gq.rows_values() / size_t(gq.C)) != T || sq.C != RT || int64_t(sq.rows_values() / size_t(sq.C)) != T || (seq > 0 && T % seq)) {
        fprintf(stderr, "%s: the geometry of the values of the gated delta product does not match the dumps (rows %lld, updates %lld, heads %lld, width %lld, taps %d, tokens %lld)\n",
                name.c_str(), (long long) w.ne1, (long long) Rr, (long long) H, (long long) V, K, (long long) T);
        return 1;
    }
    // The paired capture stores Aq - Av in BF16. Use it with Aq to recover the vanilla projection, with the
    // vanilla gamma and SiLU derivative applied after convolution. Also accept a stored, unpaired Av.
    const std::shared_ptr<optiq_dump> rdd = ref_dump(name, n), rg = ref_find("gdp_gamma"), rs = ref_find("gdp_silu_v");
    const size_t input_values = size_t(T) * n;
    const bool paired_ref = rdd && rdd->C == n && rdd->delta.size() == input_values;
    const bool stored_ref = rdd && rdd->C == n && !rdd->segmented_reference && rdd->Xh.size() == input_values;
    const bool ref_ok = (paired_ref || stored_ref) && rg && rs && rg->C == gq.C && rg->rows_values() == gq.rows_values() &&
                        rs->C == sq.C && rs->rows_values() == sq.rows_values();
    if (g_ref && !ref_ok) fprintf(stderr, "%s: the vanilla reference of the values does not match the dumps: fitted without the pull\n", name.c_str());
    auto at = [](const optiq_dump & d, int64_t t, int64_t c) -> float {
        const size_t i = size_t(t * d.C + c);
        return d.Xb.empty() ? static_cast<const optiq_buffer<float> &>(d.X)[i] : optiq_dump::widen(static_cast<const optiq_buffer<uint16_t> &>(d.Xb)[i]);
    };
    const float * A = dd->Xb.empty() ? static_cast<const optiq_buffer<float> &>(dd->X).data() : nullptr;
    const uint16_t * A16 = dd->Xb.empty() ? nullptr : static_cast<const optiq_buffer<uint16_t> &>(dd->Xb).data();
    const uint16_t * Ad = ref_ok && paired_ref ? std::as_const(rdd->delta).data() : nullptr;
    const uint16_t * R16 = ref_ok && !paired_ref ? std::as_const(rdd->Xh).data() : nullptr;
    const int qt = pw->qt;
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    // the start of a member: the stock quantizer with the importance of the calibration text, or the second moments of the inputs
    const std::vector<float> imat = imatrix_columns(name, 0, w.ne0_orig, n);
    const std::vector<float> moments = imat.empty() ? diag_m2(A, T, n, nullptr, A16) : std::vector<float>();
    std::vector<int64_t> first;
    if (seq > 0) for (int64_t t = 0; t < T; t += seq) first.push_back(t);
    std::vector<int32_t> ident;
    ident.resize(size_t(T));
    for (int64_t t = 0; t < T; ++t) ident[(size_t) t] = (int32_t) t;
    optiq_buffer<uint8_t> all_q(pw->plain_rows().size());
    struct sweep_stat { double k2 = 0, dmax = 0; int64_t brk = 0; };
    std::array<sweep_stat, 2> agg;
    std::array<std::vector<float>, 2> peaks{std::vector<float>(H * V), std::vector<float>(H * V)};
    std::array<double, 3> worker_seconds{};
    std::mutex mu;
    std::atomic<int64_t> next_head{0};
    std::atomic<bool> failed{false};
    const std::string scope = "L" + L.substr(4, L.size() - 5) + "/GDP";
    optiq_log::write(stderr, scope, optiq_log::tone::label, "%lld heads x %lld updates x %lld channels, %d taps | %lld GPUs | build 2 passes + search 2 sweeps",
        (long long) H, (long long) Rr, (long long) V, K, (long long) devs.size());
    // progress by the unit of work, as the MoE groups: a head x an update in each of four phases (the vanilla group, the start, two sweeps), with the share of every
    // phase and the heads that are done, so that it moves with every member and not once in a few minutes
    std::array<std::atomic<int64_t>, 4> phase_done;
    for (auto & phase : phase_done) phase.store(0);
    std::atomic<int64_t> heads_done{0};
    optiq_progress heads_progress(scope, "", H * Rr * 4, true, "", 0, [&] {
        const char * names[] = { ref_ok ? "reference" : "signal", "starts", "search 1/2", "search 2/2" };
        std::string text;
        for (int i = 0; i < 4; ++i) {
            char percent[32];
            std::snprintf(percent, sizeof(percent), " %3.0f%%", 100.0 * double(phase_done[(size_t) i].load()) / double(H * Rr));
            if (i) text += " | ";
            text += names[i]; text += percent;
        }
        char heads[48];
        std::snprintf(heads, sizeof(heads), " | heads %*lld/%lld", int(std::to_string(H).size()), (long long) heads_done.load(), (long long) H);
        return text + heads;
    });
    auto visit_done = [&](int phase) { ++phase_done[(size_t) phase]; heads_progress.advance(); };
    const auto t_all = std::chrono::steady_clock::now();
    auto head_worker = [&](int device) {
        using clock = std::chrono::steady_clock;
        std::array<double, 3> elapsed{};
        struct memb {
            std::vector<float> cq, cr, tapw, rq, rv, xown;
            optiq_buffer<uint8_t> cur;
            const float * x = nullptr;
            int64_t rho0 = 0;
        };
        std::vector<memb> M;
        M.resize(size_t(Rr));
        std::vector<float> tsig;
        tsig.resize(size_t(V));
        for (;;) {
            const int64_t h = next_head++;
            if (h >= H || failed) break;
            const auto build_start = clock::now();
            for (int64_t j = 0; j < Rr; ++j) {
                memb & m = M[(size_t) j];
                m.rho0 = (j * H + h) * V;                         // the rows of the update j of the head h: contiguous
                if (!w.data.empty()) m.x = static_cast<const optiq_buffer<float> &>(w.data).data() + (size_t) m.rho0 * n;
                else { m.xown.resize((size_t) V * n); w.rows(0, m.rho0, V, m.xown.data()); m.x = m.xown.data(); }
                m.cq.resize((size_t) T); m.cr.assign(ref_ok ? (size_t) T : 0, 0.0f);
                m.rq.resize((size_t) V * T); m.rv.assign(ref_ok ? (size_t) V * T : 0, 0.0f);
                for (int64_t t = 0; t < T; ++t) {
                    m.cq[(size_t) t] = at(gq, t, j * H + h);
                    if (ref_ok) m.cr[(size_t) t] = at(*rg, t, j * H + h);
                }
                // [channel][token] from the rows of tokens, on all cores (a head is V x T values, read strided)
                par_for(V, [&](int64_t c0, int64_t c1) {
                    for (int64_t c = c0; c < c1; ++c) for (int64_t t = 0; t < T; ++t) {
                        m.rq[(size_t) (c * T + t)] = at(sq, t, m.rho0 + c);
                        if (ref_ok) m.rv[(size_t) (c * T + t)] = at(*rs, t, m.rho0 + c);
                    }
                }, 4);
                // the taps of the channel of every row: w[tau] on the token t - tau is the entry K - 1 - tau of its row of the convolution
                m.tapw.resize((size_t) V * K);
                for (int64_t c = 0; c < V; ++c) for (int k = 0; k < K; ++k)
                    m.tapw[(size_t) (c * K + k)] = conv->second.taps[(size_t) ((geo.first_channel + m.rho0 + c) * K + (K - 1 - k))];
                optiq_buffer<uint8_t> initial;
                quantize_rows(m.x, V, n, imat.empty() ? moments.data() : imat.data(), initial, qt);
                m.cur = std::move(initial);
            }
            auto taps_of = [&](memb & m, bool vanilla) { return optiq_taps{ K, m.tapw.data(), seq, vanilla ? m.rv.data() : m.rq.data() }; };
            std::unique_ptr<optiq_group, decltype(&optiq_group_free)> group(optiq_group_create(device, V, T), optiq_group_free);
            if (!group) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) V, (long long) T); failed = true; break; }
            const auto reference_start = clock::now();
            // pass 1: the group as minus the vanilla output (the vanilla members on the vanilla inputs); without a reference, as the signal of the members
            bool bad = false;
            for (int64_t j = 0; j < Rr && !bad; ++j) {
                memb & m = M[(size_t) j];
                const optiq_taps tp = taps_of(m, ref_ok);
                if (Ad) {
                    bad = optiq_group_subtract_reference_taps(group.get(), A, A16, Ad, T, n, m.x, V, m.cr.data(), &tp) != 0;
                } else {
                    bad = optiq_group_add_source_taps(group.get(), ref_ok ? nullptr : A, nullptr, ref_ok ? R16 : A16, T, n, m.x, V,
                                                     ref_ok ? m.cr.data() : m.cq.data(), ref_ok ? -1.0f : 1.0f, &tp, nullptr, nullptr, 0) != 0;
                }
                if (!bad) visit_done(0);
            }
            if (bad) { failed = true; break; }
            std::vector<double> s2, mx;
            s2.resize(size_t(V)); mx.resize(size_t(V));
            if (optiq_group_row_stats(group.get(), s2.data(), mx.data())) { failed = true; break; }
            for (int64_t r = 0; r < V; ++r) tsig[(size_t) r] = (float) std::sqrt(s2[(size_t) r] / (double) T);
            if (ref_ok) {
                if (seq > 0 && optiq_group_clear_first(group.get(), (int) seq)) { failed = true; break; }
            } else {
                group.reset(optiq_group_create(device, V, T));
                if (!group) { failed = true; break; }
            }
            const auto starts_start = clock::now();
            elapsed[1] += std::chrono::duration<double>(starts_start - reference_start).count();
            // pass 2: the quantized members of the start (their whole output with a reference, only their error without), on their own inputs
            for (int64_t j = 0; j < Rr && !bad; ++j) {
                memb & m = M[(size_t) j];
                optiq_buffer<float> xq;
                dequant(m.cur.data(), V, n, xq, qt);
                std::vector<float> err((size_t) V * n);
                for (size_t i = 0; i < err.size(); ++i) err[i] = ref_ok ? static_cast<const optiq_buffer<float> &>(xq)[i] : static_cast<const optiq_buffer<float> &>(xq)[i] - m.x[i];
                const optiq_taps tp = taps_of(m, false);
                const bool bos = ref_ok && !first.empty();
                bad = optiq_group_add_source_taps(group.get(), A, nullptr, A16, T, n, err.data(), V, m.cq.data(), 1.0f, &tp,
                                                  bos ? m.x : nullptr, bos ? first.data() : nullptr, bos ? int64_t(first.size()) : 0) != 0;
                if (!bad) visit_done(1);
            }
            if (bad) { failed = true; break; }
            const auto search_start = clock::now();
            elapsed[0] += std::chrono::duration<double>((reference_start - build_start) + (search_start - starts_start)).count();
            // two sweeps: every update against the rest of the group, the last update first
            for (int sweep = 0; sweep < 2 && !failed; ++sweep) {
                for (int64_t j = Rr - 1; j >= 0 && !failed; --j) {
                    memb & m = M[(size_t) j];
                    const optiq_taps tp = taps_of(m, false);
                    const uint8_t * plain = pw->plain_rows().data() + (size_t) m.rho0 * rb;
                    const void * starts[2] = { m.cur.data(), plain };
                    optiq_slice sl{};
                    sl.group = group.get(); sl.tok = ident.data(); sl.x = m.x; sl.nrow = V; sl.n = n; sl.A = A; sl.A16 = A16; sl.T = T;
                    sl.c = m.cq.data(); sl.t = tsig.data(); sl.starts = starts; sl.n_starts = is_iquant(qt) ? 1 : 2;
                    sl.device = device; sl.type = oq_type_of(qt); sl.taps = &tp;
                    result res;
                    res.blocks.resize(rb * (size_t) V);
                    if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) {
                        fprintf(stderr, "engine failed on the update %lld of the head %lld of %s\n", (long long) j, (long long) h, name.c_str());
                        failed = true; break;
                    }
                    memcpy(m.cur.data(), res.blocks.data(), res.blocks.size());
                    visit_done(2 + sweep);
                }
                if (failed) break;
                if (optiq_group_row_stats(group.get(), s2.data(), mx.data())) { failed = true; break; }
                std::lock_guard<std::mutex> lk(mu);
                for (int64_t r = 0; r < V; ++r) {
                    agg[(size_t) sweep].k2 += s2[(size_t) r] / (double) T / (double) (H * V);
                    agg[(size_t) sweep].brk += mx[(size_t) r] > tsig[(size_t) r];
                    const double peak = mx[r] / std::max<double>(tsig[r], 1e-30);
                    peaks[sweep][h * V + r] = float(peak);
                    agg[(size_t) sweep].dmax = std::max(agg[(size_t) sweep].dmax, peak);
                }
            }
            if (failed) break;
            elapsed[2] += std::chrono::duration<double>(clock::now() - search_start).count();
            {
                std::lock_guard<std::mutex> lk(mu);
                for (int64_t j = 0; j < Rr; ++j) memcpy(all_q.data() + (size_t) M[(size_t) j].rho0 * rb, M[(size_t) j].cur.data(), (size_t) V * rb);
            }
            ++heads_done;
        }
        optiq_engine_release();
        std::lock_guard<std::mutex> lk(mu);
        for (size_t phase = 0; phase < elapsed.size(); ++phase) worker_seconds[phase] += elapsed[phase];
    };
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    // The descent of a row is one block and sequential in its moves, and a head is only V rows: one head at a time leaves most of a device idle (power ~100 W of
    // 180). Several heads run at once on a device, each in its own thread with its own group; each call takes its share of the device memory
    const int per_device = std::max(1, std::min<int>(8, getenv("OPTIQ_GDP_WORKERS") ? atoi(getenv("OPTIQ_GDP_WORKERS")) : 4));
    optiq_engine_set_device_workers(per_device);
    for (int device : devs) for (int k = 0; k < per_device; ++k) th.emplace_back([&, device] {
        try { head_worker(device); }
        catch (const std::exception & e) { fprintf(stderr, "gdp worker: %s\n", e.what()); failed = true; }
        catch (...) { fprintf(stderr, "gdp worker failed\n"); failed = true; }
    });
    for (auto & t : th) t.join();
    optiq_engine_set_device_workers(1);
    if (failed) return 1;
    heads_progress.finish();
    optiq_log::write(stderr, scope, optiq_log::tone::complete, "worker time | prepare and starts %.2fs | %s %.2fs | search %.2fs",
        worker_seconds[0], ref_ok ? "reference" : "signal", worker_seconds[1], worker_seconds[2]);
    for (int sweep = 0; sweep < 2; ++sweep) {
        const auto & st = agg[sweep];
        const auto counts = quality_counts(H * V, st.brk);
        const auto metrics = quality_metrics(st.k2, st.dmax, median_peak(peaks[sweep]));
        const std::string label = "search " + std::to_string(sweep + 1) + "/2";
        optiq_log::write(stdout, scope, optiq_log::tone::complete, "%-36s | %s\n%s", label.c_str(), counts.c_str(), metrics.c_str());
    }
    optiq_log::write(stdout, scope, optiq_log::tone::complete, "done | %.1fs", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    emit(out, name, std::move(all_q));
    return 0;
}

void optiq_prefetch_layer(int layer, int qtype) {
    g_qtype = qtype;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    std::vector<std::pair<std::string, std::promise<std::shared_ptr<prepared>>>> jobs;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (const optiq_stage & st : g_arch->stages) {
            for (const std::string & b : st.weights) {
                const std::string name = L + b + ".weight";
                if (g_prep.count(name) || !wanted(name)) continue;
                jobs.emplace_back(name, std::promise<std::shared_ptr<prepared>>());
                g_prep[name] = jobs.back().second.get_future().share();
            }
        }
    }
    {   // the threads of the earlier layers are done: join them (a finished thread keeps its stack and its allocator arena until then)
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (auto it = g_prep_threads.begin(); it != g_prep_threads.end();) {
            if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) it = g_prep_threads.erase(it); else ++it;
        }
    }
    g_prep_threads.push_back(std::async(std::launch::async, [jobs = std::move(jobs)]() mutable {
        for (auto & j : jobs) {
            try { j.second.set_value(prepare_tensor(j.first)); } catch (...) { j.second.set_value(nullptr); }
        }
    }));
}

// Waits for the background threads and drops what they made and nobody took (the weights of a stage that was skipped). The
// buffers free into the RAM accounting of optiq-storage, which is a function-local static built after g_prep: left to the static
// destructors they would free into an accounting that is already gone
void optiq_prefetch_clear() {
    std::vector<std::future<void>> threads;
    std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> left;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        threads.swap(g_prep_threads);
    }
    for (auto & t : threads) t.wait();
    threads.clear();
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        left.swap(g_prep);
    }
    left.clear();
}

static int run_stage_impl(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, optiq_buffer<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref) {
    g_qtype = qtype;
    g_device = device;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    if (!g_arch || stage < 1 || stage > (int) g_arch->stages.size()) { fprintf(stderr, "bad stage %d\n", stage); return 1; }
    const optiq_stage & st = g_arch->stages[stage - 1];
    const std::vector<int> devs = devices_for(device);
    sink out;
    out.mem = qout;
    out.dir = out_dir;
    // Declared first so workspace cleanup runs after borrowed context is cleared.
    struct workspace_guard {
        ~workspace_guard() noexcept {
            optiq_engine_set_device_workers(1);
            optiq_engine_release(); // caller-thread cache, including exceptional exits
            optiq_engine_trim();    // return unused device pool memory
        }
    } workspace;
    struct context_guard {
        context_guard(const optiq_dumps * reference, const optiq_dumps * current) noexcept {
            g_ref = reference;
            g_current = current;
        }
        ~context_guard() noexcept {
            g_ref = nullptr;
            g_current = nullptr;
        }
    } context(ref, dumps.exit_drift ? &dumps : nullptr);
    if (dumps.exit_drift) require_finite_exit_drift(*dumps.exit_drift);
    if (st.gdp && dumps.mem.count("gdp_gamma")) return run_gdp_value_stage(L, st, devs, dumps, out);      // (an attention layer has no gamma: its values are a plain stage)
    return st.group ? run_group_stage(L, st, devs, dumps, out) : run_plain_stage(st.weights, L, devs, dumps, out);
}

int optiq_run_stage_buffered(int layer, int stage, int device, optiq_dumps & dumps,
                    std::map<std::string, optiq_buffer<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref) {
    return run_stage_impl(layer, stage, device, dumps, qout, out_dir, qtype, ref);
}

#ifndef OPTIQ_STAGE_NO_MAIN
static int main_impl(int argc, char ** argv) {
    optiq_mem::init();
    int layer = 0, stage = 0, device = -1;
    std::string dump, out, baseline, imat_path, qtype = "q4_K";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--progress" || a == "--ol-progress") {
            if (++i >= argc || !optiq_log::set_level(argv[i])) {
                fprintf(stderr, "%s requires silent, full, or verbose\n", a.c_str());
                return 1;
            }
        } else if (a == "--model") g_models.push_back(argv[++i]);
        else if (a == "--layer") layer = atoi(argv[++i]);
        else if (a == "--dump") dump = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--stage") stage = atoi(argv[++i]);
        else if (a == "--baseline") baseline = argv[++i];
        else if (a == "--imatrix") imat_path = argv[++i];
        else if (a == "--device") device = atoi(argv[++i]);
        else if (a == "--qtype") qtype = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    {
        const std::map<std::string, int> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                    {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K} };
        auto it = types.find(qtype);
        if (it == types.end()) { fprintf(stderr, "unknown --qtype %s (q2_K q3_K q4_K q5_K q6_K)\n", qtype.c_str()); return 1; }
        g_qtype = it->second;
    }
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    g_arch = optiq_arch_of_file(g_models.empty() ? "" : g_models[0]);
    if (!g_arch) { fprintf(stderr, "the architecture of the model is not known to OptiQ (tools/optiq/arch)\n"); return 1; }
    std::vector<std::string> all;
    for (const optiq_stage & st : g_arch->stages) all.insert(all.end(), st.weights.begin(), st.weights.end());

    if (!baseline.empty()) {
        common_imatrix imx;
        if (baseline == "imat" && !common_imatrix_load(imat_path, imx)) { fprintf(stderr, "cannot load %s\n", imat_path.c_str()); return 1; }
        for (const std::string & base : all) {
            wtensor w;
            if (!load_weight(L + base + ".weight", w)) continue;                  // the layer does not have it
            optiq_buffer<uint8_t> q, all_q;
            for (int64_t e = 0; e < w.ne2; ++e) {
                const float * im = nullptr;
                std::vector<float> iv;
                if (baseline == "imat") {
                    auto it = imx.entries.find(w.name);
                    if (it != imx.entries.end() && (int64_t) it->second.sums.size() == w.ne0 * w.ne2) {
                        const auto & en = it->second;
                        iv.resize(w.ne0);
                        const float cnt = en.counts.size() > (size_t) e ? (float) en.counts[e] : (float) en.counts[0];
                        for (int64_t l = 0; l < w.ne0; ++l) iv[l] = cnt > 0 ? en.sums[e * w.ne0 + l] / cnt : 1.0f;
                        im = iv.data();
                    }
                }
                optiq_buffer<float> xe;
                quantize_rows(w.expert(e, xe), w.ne1, w.ne0, im, q, g_qtype);
                all_q.insert(all_q.end(), q.begin(), q.end());
            }
            write_file(out + "/" + w.name + ".q", all_q.data(), all_q.size());
            printf("%-34s %s %lld x %lld x %lld\n", w.name.c_str(), baseline.c_str(), (long long) w.ne2, (long long) w.ne1, (long long) w.ne0);
        }
        return 0;
    }

    optiq_dumps D;
    D.dir = dump;
    return optiq_run_stage_buffered(layer, stage, device, D, nullptr, out, g_qtype);
}
int main(int argc, char ** argv) {
    if (optiq_print_licenses(argc, argv)) {
        return 0;
    }
    int result = 1;
    try { result = main_impl(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "optiq-stage: %s\n", e.what()); }
    catch (...) { fprintf(stderr, "optiq-stage: unknown failure\n"); }
    optiq_prefetch_clear();
    return result;
}
#endif
