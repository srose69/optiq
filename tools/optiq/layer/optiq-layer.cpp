// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// OptiQ over layers in one process: the model is loaded once, the quantized residual stream is carried from layer to
// layer (or the quantized prefix is replayed when required), inputs use RAM or temporary file mappings, several sequences are decoded
// in one batch, and the quantized tensors are swapped into the loaded model, so nothing is reloaded between stages and layers
//
// usage: optiq-layer -m shard1.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model shard1 [--ol-model shard2 ...]
//            [--ol-from 0] [--ol-to <last layer>] [--ol-seqs <the whole vocabulary>] [--ol-chunks 100] [--ol-out rows] [--ol-seed 1] [--ol-par 4]
//            [--ol-type TYPE]   K, legacy or supported IQ type (default q4_K); recipe overrides per tensor
//            [--ol-recipe recipe.yaml]   the type and method of every tensor (llama-quantize --recipe-out writes one)
//            [--ol-no-quant --ol-dir dir]   only capture: the inputs of every stage are written to <dir>/L<layer>.s<stage>/
//            [--ol-no-vanilla]   without the pull of every tensor to the bf16 tensor on the stream of the bf16 model (see below)
//
// The vanilla reference: next to the carried stream x_q the distance d = x_q - x_v from the stream x_v that the bf16 model has at the layer is
// carried (in bf16). Before a stage the layer runs once more with its bf16 weights from x_q - d and captures the same nodes (the weights of the
// stages before it are swapped back for it), so a tensor is fitted to W a_v, the bf16 tensor on the vanilla input, as well as to W a. The carry
// runs the quantized layer and then the bf16 one over the same group of batches, and keeps the new d: nothing of x_v is kept on its own.
// This reference is disabled for prefix replay, looped/block-residual graphs and cross-layer KV reads. Dense J uses local error on Aq
// with a vanilla RMS bound; the clipped pull enters kappa2. Positional deltas are subtracted in FP32 before BF16 compression.
//
// the sample set is sequences of tokens cut from random permutations of the vocabulary (control tokens excluded, BOS in
// front; by default enough of them for every token to appear once, ol-seqs for a number of your own) and ol-chunks chunks of the text file; every position of every sequence is one sample of the state the
// layer sees. ol-par sequences are decoded together (one batch of ol-par * c tokens, a sequence id each). For every
// layer the stages of optiq_run_stage_buffered run in graph order; before a stage the layer is run over the whole sample set with
// the earlier stages already swapped in, which captures the inputs of the stage, and the graph is stopped as soon as the
// stage has them. <ol-out>/<tensor>.q keeps the quantized tensors
// needs the QS_START / QS_STOP graph cut in the graph of the architecture (src/models/optiq-cut.h) and an entry for the
// architecture in tools/optiq/arch
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "optiq-stage.h"
#include "imatrix-loader.h"
#include "optiq-progress.h"
#include "optiq-capture.h"
#include "optiq-capture-layout.h"
#include "optiq-reference.h"
#include "optiq-drift.h"
#include "optiq-pull-geometry.h"
#include "../optiq-license.h"
#include "../arch/arch.h"
#include "../recipe/recipe-yaml.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <unordered_map>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <exception>
#include <cerrno>
#include <system_error>
#include <unistd.h>


using optiq_streams = std::vector<optiq_buffer<float>>;
// The bf16 distance from the vanilla stream, contiguous in sequence order.
// All sequences have the same length; the unfilled suffix of the first carry has zero distance.
struct optiq_deltas {
    optiq_buffer<uint16_t> values;
    size_t sequence_size = 0;
    size_t ready_sequences = 0;         // initialized prefix; later sequences have no distance yet

    void prepare(size_t count, size_t size) {
        if (size && count > SIZE_MAX / size) throw std::length_error("stream distance size overflow");
        if (values.empty()) {
            values.resize_uninitialized(count * size);
            sequence_size = size;
        } else if (sequence_size != size || values.size() != count * size) {
            throw std::runtime_error("the distance of the vanilla stream does not match the stream");
        }
    }
    const uint16_t * sequence(size_t i) const { return values.data() + i * sequence_size; }
    uint16_t * sequence(size_t i) { return values.data() + i * sequence_size; }

    // a copy of the distance, for a stream that is kept (a block start) while the carried one goes on: the kept stream and its distance must not change
    optiq_deltas clone() const {
        optiq_deltas d;
        d.values = values;
        d.sequence_size = sequence_size;
        d.ready_sequences = ready_sequences;
        return d;
    }
};

static inline float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t float_to_bf16(float f) {                    // round to nearest even
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);       // nan stays a nan
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// fn(begin, end) over [0, n) on all cores
template<class F> static void par_range(size_t n, F && fn, size_t min_chunk = 1 << 16) {
    const size_t nt = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n / min_chunk));
    if (nt <= 1) { fn(size_t(0), n); return; }
    std::vector<std::thread> th;
    for (size_t t = 0; t < nt; ++t) th.emplace_back([&, t] { fn(n * t / nt, n * (t + 1) / nt); });
    for (auto & x : th) x.join();
}

// the stream of the vanilla model from a carried one and its distance: o -= d, over the sequences [first, first + count) of the batch, a sequence
// at a time (the distance is bf16, the stream fp32); a sequence that has no distance yet is left as it is
static void subtract_delta(optiq_owned_array<float> & o, size_t first, size_t count, const optiq_streams & in, const optiq_deltas & delta) {
    float * p = o.data();
    for (size_t k = 0; k < count; ++k) {
        const size_t sz = in[first + k].size();
        if (first + k < delta.ready_sequences) {
            if (delta.sequence_size != sz) throw std::runtime_error("the distance of the vanilla stream does not match the stream");
            const uint16_t * dd = delta.sequence(first + k);
            par_range(sz, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) p[i] -= bf16_to_float(dd[i]); });
        }
        p += sz;
    }
}

struct capture {
    int layer = 0, stage = 0;
    std::string prefix;
    bool half = false;             // the dumps of the weights are taken in bf16 (the vanilla reference): the capture is the one of the reference
    optiq_dumps * D = nullptr;
    std::vector<optiq_direct_input> direct;
    const optiq_dumps * paired = nullptr; // FP32 quantized captures for subtraction before reference compression
    const optiq_dumps * paired_stream = nullptr; // positional residual pairing, independent of expert routing
    std::set<std::string> only;    // the weights of the stage (full tensor names)
    bool want_moe = false;
    bool gdp = false;              // the stage is the values of a gated delta product: the weights of its updates and the activation derivative of the channels are dumped
    bool want_out = false;
    bool mid = false;              // the stream between the attention block and the feed-forward block is dumped as "stream_mid" (the arch's mid_nodes)
    bool entry = false;            // the additive base of the attention output is dumped as "stream_entry" (optiq_entry nodes of the graph)
    bool entry_required = false;   // the layer is not a block start: the graph must show the base on every visit
    bool hcw = false;              // hyper-connections: the weights the two blocks of the layer are written into the streams with, "hc_post_w.0" and ".1"
    std::map<std::string, int> occ;    // how many times a node of this name was evaluated in this batch (the arch's nodes that a layer has twice)
    const optiq_owned_array<float> * inject = nullptr;
    std::map<std::string, optiq_owned_array<float>> extra;      // the streams of the further injection nodes of the batch (optiq_blk<j>)
    optiq_capture_queue * writer = nullptr;
    optiq_streams * out = nullptr;
    size_t out_first = 0, out_count = 0, out_tokens = 0;
    bool out_seen = false;
    // a looped core: its exit state is captured (optiq_export_* nodes) into these, one entry per sequence, like the carried streams
    bool export_out = false;
    size_t export_size = 0;       // the sequences of the sample set: one entry per sequence in every captured stream
    std::map<std::string, optiq_streams> export_streams;
    std::map<std::string, optiq_deltas> export_deltas;
    bool export_reference = false; // final Q capture: replace saved vanilla exit with Q and form Q-V
    // how many times a dump was taken in this batch; a weight a graph uses `visits` times (the core layers of a looped model run
    // once per pass, with the same weights) is dumped on every use
    std::map<std::string, int> seen;
    int visits = 1;
    bool measure_exit = false;
    std::shared_ptr<optiq_buffer<uint16_t>> measured_drift;
    double measured_loss = 0;
    bool fold_group = false, fold_dense = false;
    struct route_pending { optiq_buffer<float> x, c; std::vector<int32_t> ids; int64_t width = 0, slots = 0, tokens = 0, coeff_slots = 0, coeff_tokens = 0; };
    std::map<int, route_pending> pending;
    std::string route_name;
    std::unordered_map<uint64_t, size_t> route_rows;

    // a looped model: the nodes of the later passes are named after the cache slot (n_phys and up), not the layer
    int n_phys = 0, loop_start = 0, loop_end = 0;
    // weights fed by the same graph node (and the same routing) share one dump object; by_ptr is per batch (the graph
    // nodes are rebuilt)
    struct first { std::string name; const ggml_tensor * ids; int64_t g2 = 1, g3 = 1; int visit = 0; };
    std::map<std::pair<const ggml_tensor *, int>, first> by_ptr;
    // the dumps a stage needs; when all of them were seen in a batch the graph is stopped there (the observer returns
    // false, ggml aborts the rest of the layer); not while the layer output is wanted
    std::set<std::string> want;
    size_t n_batches = 1;          // decodes of a capture, to reserve the dumps
    double t_dump = 0;             // seconds spent in the observer copying dumps (profile)
    std::string error;
};

static capture C;

// A second capture of the same decode, with its own state and dumps: the vanilla inputs of the folded writer that follows a
// stage of the layer, taken in the vanilla decode of that stage (both see the layer on its bf16 weights, from the vanilla
// stream), so the writer needs no vanilla decode of its own. The injection of the streams, the carried output and the exit
// of the core belong to the primary capture alone. While a side_swap lives, C is the side capture.
static capture * side = nullptr;
struct side_swap {
    side_swap() { std::swap(C, *side); }
    ~side_swap() { std::swap(C, *side); }
    side_swap(const side_swap &) = delete;
    side_swap & operator=(const side_swap &) = delete;
};

static const optiq_arch * A = nullptr;          // the architecture of the loaded model (its stages and graph nodes)

// true when the stage has everything it needs from this batch: the graph can stop
static bool stage_done() {
    // a carry has what it needs once the output of its layer is taken (a stage riding on it may still want the rest of the graph)
    if (C.want_out) return C.out_seen;
    if (C.export_out || C.measure_exit || !C.pending.empty() || C.want.empty()) {
        return false;
    }
    for (const auto & k : C.want) {
        const auto it = C.seen.find(k);
        if (it == C.seen.end() || it->second < C.visits) {
            return false;
        }
    }
    return true;
}

// both captures of the decode have what they need from it
static bool captures_done() {
    if (!stage_done()) return false;
    if (!side) return true;
    side_swap s;
    return stage_done();
}

// what a batch must have produced for a capture: every wanted dump on every visit, and no routed input without its
// router weights (a missing one is a wrong graph or a wrong expectation, not something to go on with)
static void check_batch() {
    for (const auto & k : C.want) {
        const auto s = C.seen.find(k);
        if (s == C.seen.end() || s->second < C.visits) {
            throw std::runtime_error("layer " + std::to_string(C.layer) + " stage " + std::to_string(C.stage) + ": " + k +
                                     " was captured " + std::to_string(s == C.seen.end() ? 0 : s->second) + " of " + std::to_string(C.visits) + " times in a batch");
        }
    }
    if (!C.pending.empty()) throw std::runtime_error("unpaired loop routing capture");
    C.route_rows.clear();
}

static optiq_buffer<uint8_t> raw(const ggml_tensor * t) {
    optiq_buffer<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// the CUDA device a tensor of the graph is on, or -1 (host memory, another backend; OPTIQ_D2D=0: always -1)
static int tensor_device(const ggml_tensor * t) {
    static const bool d2d = !(getenv("OPTIQ_D2D") && !strcmp(getenv("OPTIQ_D2D"), "0"));
    if (!d2d || !t->buffer || ggml_backend_buffer_is_host(t->buffer) || !t->data) return -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t->data) != cudaSuccess) { cudaGetLastError(); return -1; }
    return attr.type == cudaMemoryTypeDevice ? attr.device : -1;
}

// A snapshot of a whole tensor of the graph: on a GPU it is copied on the device and the graph goes on while it reaches the
// host; in host memory it is read as it is
template<class Write> static void snapshot_tensor(const ggml_tensor * t, Write && write) {
    const size_t bytes = ggml_nbytes(t);
    const int device = tensor_device(t);
    if (device >= 0) C.writer->snapshot_device(t->data, device, bytes, std::forward<Write>(write));
    else C.writer->snapshot(bytes, [&](void * dst) { ggml_backend_tensor_get(t, dst, 0, bytes); }, std::forward<Write>(write));
}

// Append canonical token/group rows. A paired half capture retains BF16(Aq-Av) only;
// an unpaired reference (including MoE inputs) retains BF16 Av for its own routing.
static void dump_node(const std::string & key, const ggml_tensor * a, bool half = false, int64_t g2 = 1, int64_t g3 = 1, int64_t token_stride = 0,
                      int64_t width = 0) {
    int & n_seen = C.seen[key];
    if (n_seen >= C.visits) {
        return;
    }
    ++n_seen;
    auto & d = C.D->mem[key];
    if (!d) {
        d = std::make_shared<optiq_dump>();
        d->C = width > 0 ? width : a->ne[0];
        d->ne1 = a->ne[1];
        d->half = half;
        d->segmented_reference = half && token_stride > 1 && !C.paired;
    }
    const optiq_capture_layout layout(*a, g2, g3);
    const size_t old = d->captured, elements = layout.elements();
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // a folded writer: its inputs are summed over the visits (the errors of the visits add up at the exit of the core); the base
    // it writes onto is the one of the last visit, which holds what the earlier visits left: what the summed output takes back
    // END mathematical exposition.
    const bool base = key == "stream_mid" || key == "stream_entry";
    if (C.fold_dense || (C.fold_group && base)) {
        if (d->C <= 0) throw std::runtime_error("invalid dense loop fold width: " + key);
        if (g2 != 1 || g3 != 1 || token_stride > 1 || !C.out_count || elements % C.out_count)
            throw std::runtime_error("invalid dense loop fold layout: " + key);
        const size_t per_seq = elements / C.out_count;
        if (per_seq % d->C || C.out_first > SIZE_MAX / per_seq || C.out_count > SIZE_MAX / per_seq - C.out_first)
            throw std::runtime_error("invalid dense loop fold extent: " + key);
        if (base && n_seen < C.visits) return;
        const size_t offset = C.out_first * per_seq;
        const bool first = base || n_seen == 1;
        d->captured = offset + elements;
        d->sequence_length = int(per_seq / d->C);
        // the rows of a visit (first: they start the sum of the batch) into the dump
        auto rows_into = [d, layout, offset, elements](bool first) {
            return [d, layout, offset, elements, first](const void * src) {
                if (first) {
                    if (d->X.size() != offset) throw std::runtime_error("noncontiguous dense loop fold");
                    d->X.resize_uninitialized(offset + elements);
                } else if (d->X.size() != offset + elements) throw std::runtime_error("dense loop fold visit shape changed");
                optiq_owned_array<float> packed;
                const float * v = static_cast<const float *>(src);
                if (!layout.direct) {
                    packed = optiq_owned_array<float>(elements);
                    layout.pack(packed.data(), src, 0, size_t(layout.rows()));
                    v = packed.data();
                }
                float * dst = d->X.data() + offset;
                par_range(elements, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) { if (first) dst[i] = v[i]; else dst[i] += v[i]; }
                });
            };
        };
        // the inputs of a folded writer on a GPU, as one block: summed over the visits on the device, and the sum of the batch goes
        // to the host once (not once per visit)
        const int device = !base && layout.direct && C.visits > 1 && a->type == GGML_TYPE_F32 ? tensor_device(a) : -1;
        if (device >= 0) {
            const std::string sum = key + "#" + std::to_string(reinterpret_cast<uintptr_t>(d.get()));
            C.writer->add(sum, a->data, device, ggml_nbytes(a), n_seen == 1, [&](void * acc, const void * src, cudaStream_t st) {
                if (optiq_device_accumulate(static_cast<float *>(acc), static_cast<const float *>(src), (int64_t) elements, st))
                    throw std::runtime_error("device sum of the visits of " + key);
            });
            if (n_seen == C.visits) C.writer->snapshot_sum(sum, rows_into(true));
            return;
        }
        snapshot_tensor(a, rows_into(first));
        return;
    }
    if (g2 * g3 > 1) {
        d->nu = 1;
        d->slot_routing = true;
        const size_t offset = d->ids.size();
        d->ids.resize(offset + (size_t) layout.rows());
        for (int64_t i = 0; i < layout.rows(); ++i) d->ids[offset + i] = (int32_t) (i % layout.groups());
    }
    d->token_stride = token_stride > 0 ? token_stride : layout.groups();
    if (C.out_count) {
        const int64_t tokens = layout.rows() / d->token_stride;
        const int length = tokens % C.out_count ? -1 : (int) (tokens / C.out_count);
        if (!old) d->sequence_length = length;
        else if (d->sequence_length != length) d->sequence_length = -1;
    }
    if (elements > SIZE_MAX - old) throw std::length_error("capture append overflow");
    const size_t visits = size_t(std::max(1, C.visits));
    if (C.n_batches > SIZE_MAX / visits || elements > SIZE_MAX / (C.n_batches * visits)) throw std::length_error("capture reservation overflow");
    const size_t reserve = elements * C.n_batches * visits;
    d->captured += elements;
    std::shared_ptr<const optiq_dump> paired;
    const auto * pairs = key == "stream_mid" || key == "stream_entry" || key.compare(0, 12, "hc_residual.") == 0 ? C.paired_stream : C.paired;
    if (half && pairs) {
        const auto it = pairs->mem.find(key);
        if (it != pairs->mem.end()) paired = it->second;
    }
    if (!old && half) d->delta_only = paired != nullptr;
    snapshot_tensor(a,
        [d, paired, layout, old, elements, reserve](const void * src) {
            if (d->half) {
                optiq_owned_array<float> packed;
                const float * values = static_cast<const float *>(src);
                if (!layout.direct) {
                    packed = optiq_owned_array<float>(elements);
                    layout.pack(packed.data(), src, 0, (size_t) layout.rows());
                    values = packed.data();
                }
                optiq_reference::append(*d, paired.get(), values, old, elements, reserve,
                    [](size_t count, auto && fn) { par_range(count, fn); });
                return;
            }
            if (!old) d->X.reserve(reserve);
            d->X.resize_uninitialized(old + elements);
            float * dst = d->X.data() + old;
            if (layout.direct) optiq_parallel_copy(dst, src, elements * sizeof(float));
            else par_range((size_t) layout.rows(), [&](size_t b, size_t e) { layout.pack(dst, src, b, e); }, 256);
        });
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// For each physical token and expert, sum the expert input weighted by the
// routing coefficient over every visit and slot that selects that expert.
// END mathematical exposition.
// Each batch owns a sparse union of (physical token, expert) rows. No visit axis.
static void fold_route(int visit, const std::string & name) {
    auto & p = C.pending.at(visit);
    if (p.x.empty() || p.c.empty()) return;
    if (!C.out_count || !C.out_tokens || C.out_count > SIZE_MAX / C.out_tokens)
        throw std::runtime_error("invalid folded batch geometry");
    const size_t nt = C.out_count * C.out_tokens;
    if (p.tokens <= 0 || size_t(p.tokens) != nt || p.slots <= 0 ||
        p.coeff_tokens != p.tokens || p.coeff_slots != p.slots ||
        size_t(p.slots) > SIZE_MAX / nt || p.ids.size() != nt * size_t(p.slots))
        throw std::runtime_error("folded routing geometry mismatch");
    if (p.ids.size() != p.c.size() || p.width <= 0 ||
        size_t(p.width) > SIZE_MAX / p.ids.size() || p.x.size() != p.ids.size() * size_t(p.width))
        throw std::runtime_error("invalid folded expert capture");
    auto & d = C.D->mem[name];
    if (!d) { d = std::make_shared<optiq_dump>(); d->C = p.width; d->nu = 1; d->slot_routing = true; }
    if (d->C != p.width) throw std::runtime_error("expert width changed");
    const size_t nu = size_t(p.slots);
    const size_t width = size_t(p.width);
    const float * x = static_cast<const optiq_buffer<float> &>(p.x).data();
    const float * c = static_cast<const optiq_buffer<float> &>(p.c).data();
    // Resolve sparse rows on the capture thread: append and mutable data()
    // may allocate or detach storage. Workers only touch stable payload pointers.
    // Keep all slots of a token together, including duplicate expert IDs.
    const size_t tile_tokens = std::max<size_t>(1, 4096 / nu);
    const size_t min_tokens = std::max<size_t>(1, (size_t(1) << 16) / (nu * width));
    std::vector<float *> destinations(std::min(nt, tile_tokens) * nu);
    for (size_t t0 = 0; t0 < nt; ) {
        const size_t count = std::min(tile_tokens, nt - t0);
        for (size_t j = 0; j < count * nu; ++j) {
            const size_t i = t0 * nu + j;
            const size_t token = C.out_first * C.out_tokens + i / nu;
            if (token > INT32_MAX || p.ids[i] < 0) throw std::runtime_error("loop routing index overflow");
            auto & expert = d->experts[p.ids[i]];
            const uint64_t key = (uint64_t(uint32_t(token)) << 32) | uint32_t(p.ids[i]);
            auto ins = C.route_rows.try_emplace(key, expert.tokens.size());
            destinations[j] = ins.second ? expert.append(int32_t(token), width) : expert.row(ins.first->second, width);
        }
        par_range(count, [&](size_t b, size_t e) {
            for (size_t j = b * nu; j < e * nu; ++j) {
                const size_t i = t0 * nu + j;
                float * dst = destinations[j];
                const float * src = x + i * width;
                const float weight = c[i];
                for (size_t k = 0; k < width; ++k) dst[k] += weight * src[k];
            }
        }, min_tokens);
        t0 += count;
    }
    C.pending.erase(visit);
}

// the router's choice of every token of the batch, compact [tokens][n_used]
static void dump_ids(const std::string & key, const ggml_tensor * ids) {
    auto & d = C.D->mem[key];
    const optiq_buffer<uint8_t> b = raw(ids);
    const int64_t nu = ids->ne[0], nt = ids->ne[1];
    d->nu = nu;
    const size_t old = d->ids.size();
    d->ids.resize(old + (size_t) (nu * nt));
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t k = 0; k < nu; ++k) {
            d->ids[old + t * nu + k] = *(const int32_t *) (b.data() + t * ids->nb[1] + k * ids->nb[0]);
        }
    }
}

// the node `name` is <base>-<slot> of the layer being captured (a slot of a later loop pass has the weights of its physical layer)
static bool node_of_layer(const char * name, const std::string & base) {
    const size_t n = base.size();
    if (strncmp(name, base.c_str(), n) != 0 || name[n] != '-') {
        return false;
    }
    char * end = nullptr;
    const int slot = (int) strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') {          // the name ends with the slot (not "... (view)", "... (copy)")
        return false;
    }
    const int phys = C.n_phys > 0 && slot >= C.n_phys ? C.loop_start + (slot - C.n_phys) % (C.loop_end - C.loop_start) : slot;
    return phys == C.layer;
}

static bool cb_eval_impl(ggml_tensor * t, bool ask) {
    if (!C.extra.empty() && !strncmp(t->name, "optiq_blk", 9)) {
        const auto it = C.extra.find(t->name);
        if (it != C.extra.end()) {
            if (ask) {
                return true;
            }
            if (ggml_nbytes(t) != it->second.size() * sizeof(float)) {
                LOG_ERR("the kept stream has %zu floats, the node %s of the graph %zu\n", it->second.size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid kept layer state";
                return false;
            }
            ggml_backend_tensor_set(t, it->second.data(), 0, ggml_nbytes(t));
            return true;
        }
    }
    if (t->name == A->inject_node) {
        if (ask) {
            return C.inject != nullptr;
        }
        if (C.inject) {
            if (ggml_nbytes(t) != C.inject->size() * sizeof(float)) {
                LOG_ERR("the carried stream has %zu floats, the node %s of the graph %zu\n", C.inject->size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid carried layer state";
                return false;
            }
            ggml_backend_tensor_set(t, C.inject->data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const std::string sfx = "-" + std::to_string(C.layer);
    if (C.want_out && t->name == A->out_node + sfx) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            const size_t elements = size_t(ggml_nelements(t));
            if (!C.out || !C.out_count || elements % (C.out_count * C.out_tokens)) {
                C.error = "invalid carried layer output shape"; return false;
            }
            auto * out = C.out;
            const size_t first = C.out_first, count = C.out_count, per_seq = elements / count;
            snapshot_tensor(t,
                [out, first, count, per_seq](const void * src) {
                    std::vector<optiq_copy_region> regions;
                    for (size_t k = 0; k < count; ++k) {
                        auto & state = (*out)[first + k];
                        state.resize_uninitialized(per_seq);
                        regions.push_back({state.data(), static_cast<const float *>(src) + k * per_seq, per_seq * sizeof(float)});
                    }
                    optiq_copies().copy(regions);
                });
            C.out_seen = true;
        }
        return true;
    }
    // the state a looped core leaves (optiq_export_out, optiq_export_blk<j>): the output of its last visit and the block
    // vector of its last pass, laid out as the carried streams (one entry per sequence of the batch)
    if (C.measure_exit && !strcmp(t->name,"optiq_export_out")) {
        if (ask) return true;
        if (++C.seen[t->name]!=1 || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !C.out_count || ggml_nelements(t)%C.out_count)
            throw std::runtime_error("invalid coadaptation exit");
        const size_t n=ggml_nelements(t)/C.out_count;
        const auto & v=C.export_streams.at("optiq_export_out");
        optiq_buffer<float> q(ggml_nelements(t));
        ggml_backend_tensor_get(t,q.data(),0,q.size()*sizeof(float));
        if (C.measured_drift && C.measured_drift->empty()) C.measured_drift->resize_uninitialized(v.size()*n);
        for (size_t k=0;k<C.out_count;++k) {
            const size_t j=C.out_first+k;
            if (v.at(j).size()!=n) throw std::runtime_error("coadaptation boundary mismatch");
            for (size_t i=0;i<n;++i) {
                const float d=q[k*n+i]-v[j][i];
                C.measured_loss+=double(d)*d;
                if (C.measured_drift) {
                    const uint16_t h = float_to_bf16(d);
                    // A finite FP32 difference can round to infinity in BF16.
                    if ((h & 0x7f80u) == 0x7f80u)
                        C.measured_loss = HUGE_VAL;
                    (*C.measured_drift)[j*n+i] = h;
                }
            }
        }
        return true;
    }
    if (C.export_out && !strncmp(t->name, "optiq_export_", 13)) {
        const auto it = C.export_streams.find(t->name);
        if (it == C.export_streams.end()) return false; // not needed by suffix
        if (ask) return true;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !C.out_count ||
            ggml_nelements(t) <= 0 || size_t(ggml_nelements(t)) % C.out_count) {
            C.error = "invalid core exit shape"; return false;
        }
        if (++C.seen[t->name] != 1) { C.error = "duplicate core export"; return false; }
        auto * out = &it->second;
        const size_t first = C.out_first, count = C.out_count;
        const size_t per_seq = size_t(ggml_nelements(t)) / count;
        auto * delta = C.export_reference ? &C.export_deltas.at(t->name) : nullptr;
        const size_t total = C.export_size;
        snapshot_tensor(t,
            [out, delta, first, count, per_seq, total](const void * src) {
                const float * v = static_cast<const float *>(src);
                if (delta) {
                    delta->prepare(total, per_seq);
                    for (size_t k = 0; k < count; ++k) {
                        auto & saved_v = out->at(first + k);
                        if (saved_v.size() != per_seq) throw std::runtime_error("core export Q/V shape mismatch");
                        auto * d = delta->sequence(first + k);
                        float * state = saved_v.data();
                        const float * q = v + k * per_seq;
                        par_range(per_seq, [&](size_t b, size_t e) {
                            for (size_t i = b; i < e; ++i) {
                                d[i] = float_to_bf16(q[i] - state[i]);
                                state[i] = q[i];
                            }
                        });
                    }
                    delta->ready_sequences = first + count;
                } else {
                    for (size_t k = 0; k < count; ++k) {
                        auto & q = out->at(first + k);
                        q.resize_uninitialized(per_seq);
                        std::memcpy(q.data(), v + k * per_seq, per_seq * sizeof(float));
                    }
                }
            });
        return true;
    }
    for (const auto & direct : C.direct) {
        if (!node_of_layer(t->name, direct.node)) continue;
        if (ask) return true;
        ggml_tensor view = *t;
        int64_t groups = 1;
        if (direct.group_axis == 1) {
            groups = view.ne[1];
            std::swap(view.ne[1], view.ne[2]); std::swap(view.nb[1], view.nb[2]);
        }
        const std::string name = C.prefix + direct.weight + ".weight";
        dump_node(name, &view, C.half, groups);
        if (direct.group_axis == 1) {
            C.D->mem[name]->weight_rows = 1;
            C.D->mem[name]->weight_groups = groups;
        }
        return !stage_done();
    }

    // the values of a gated delta product (optiq-gdp.h): the weight of the value of every update on the output, and the derivative of the activation after the
    // convolution of the value channels, one row per token each, in float (the group search reads them as coefficients)
    if (C.gdp) {
        for (const char * key : { "gdp_gamma", "gdp_silu_v" }) {
            if (!node_of_layer(t->name, key)) continue;
            if (ask) return true;
            if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) dump_node(key, t);
            return !stage_done();
        }
    }
    if (C.mid) {
        for (const auto & mn : A->mid_nodes) {
            if (!node_of_layer(t->name, mn)) continue;
            if (ask) {
                return true;
            }
            // the first one of the layer (a hc graph has a second after the feed-forward block); a looped layer has one per
            // visit and every one is dumped (dump_node stops at the visits of the layer)
            if ((C.visits > 1 || C.occ[mn]++ == 0) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
                // the rows of the dump are tokens: with hyper-connections the node is [n_embd, hc, tokens], a token is all its streams
                dump_node("stream_mid", t, C.half, 1, 1, 0, ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
            }
            return !stage_done();
        }
    }
    // the additive base the attention output of the layer is written onto (inkling2: the stream before its mix and the loop
    // controls), on every visit of the layer (a folded writer keeps the last one, dump_node); absent on a block start, where the
    // earlier stream is not written onto
    if (C.entry && node_of_layer(t->name, A->entry_node)) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            dump_node("stream_entry", t, C.half, 1, 1, 0, ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
        }
        return !stage_done();
    }
    if (C.hcw && !A->hc_weight_node.empty() && node_of_layer(t->name, A->hc_weight_node)) {
        if (ask) {
            return true;
        }
        const int k = C.occ[A->hc_weight_node]++;
        if (k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            dump_node("hc_post_w." + std::to_string(k), t); // keep both sets of injection weights in FP32
        }
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_block_out")) {
        if (ask) return true;
        const int k = C.occ["hc_block_out"]++;
        if (C.half && k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_block_out." + std::to_string(k), t);
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_residual")) {
        if (ask) return true;
        const int k = C.occ["hc_residual"]++;
        if (k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_residual." + std::to_string(k), t, C.half, 1, 1, 0,
                ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
        return !stage_done();
    }
    const bool is_weights = C.want_moe && node_of_layer(t->name, A->moe_weights_node);
    if (is_weights || (C.want_moe && !A->shexp_gate_node.empty() && node_of_layer(t->name, A->shexp_gate_node))) {
        if (ask) {
            return true;
        }
        const bool weighted = is_weights;
        const ggml_tensor * a = weighted ? t->src[1] : t;
        if (weighted && C.fold_group) {
            // ffn_moe_weighted is MUL([channel, slot, token], [1, slot, token]).
            // Contiguity alone does not establish these axes.
            if (t->op != GGML_OP_MUL || !a || a->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(a) || a->ne[0] != 1 || a->ne[1] <= 0 ||
                a->ne[2] <= 0 || a->ne[3] != 1 || !C.out_count || !C.out_tokens ||
                C.out_count > SIZE_MAX / C.out_tokens ||
                size_t(a->ne[2]) != C.out_count * C.out_tokens ||
                t->ne[1] != a->ne[1] || t->ne[2] != a->ne[2] || t->ne[3] != 1)
                throw std::runtime_error("invalid folded routing coefficient geometry");
        }
        if (a->type == GGML_TYPE_F32 && ggml_is_contiguous(a)) {
            if (weighted && C.fold_group) {
                const int visit = C.seen["moe_weights"]++;
                if (visit >= C.visits) throw std::runtime_error("extra router visit");
                auto & p = C.pending[visit];
                p.coeff_slots = a->ne[1]; p.coeff_tokens = a->ne[2];
                p.c.resize_uninitialized(ggml_nelements(a));
                ggml_backend_tensor_get(a,p.c.data(),0,p.c.size()*sizeof(float));
                fold_route(visit,C.route_name);
                return !stage_done();
            }
            if (weighted && C.visits > 1 && C.seen["moe_weights"] < C.visits) {
                const size_t nt = C.out_count * C.out_tokens;
                const size_t first = C.out_first * C.out_tokens;
                if (!nt || first + nt > INT32_MAX || ggml_nelements(a) % nt)
                    throw std::runtime_error("invalid loop routing token layout");
                for (size_t i = 0; i < nt; ++i) C.D->loop_tokens.push_back(int32_t(first + i));
            }
            dump_node(weighted ? "moe_weights" : "shexp_gate", a);
        }
        return !stage_done();
    }
    if (C.only.empty() || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    if (!w || !C.only.count(w->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    const std::string name = w->name;
    if (C.seen.count(name) && C.seen[name] >= C.visits) {
        return true;
    }
    const ggml_tensor * a = t->src[1];
    if (a->type != GGML_TYPE_F32 && !ggml_get_type_traits(a->type)->to_float) {
        LOG_WRN("%s: unsupported activation type %s, skipped\n", name.c_str(), ggml_type_name(a->type));
        C.seen[name] = C.visits;
        return true;
    }
    const ggml_tensor * ids_t = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    if (C.fold_group && ids_t) {
        const int visit = C.seen[name]++;
        auto & p = C.pending[visit];
        const optiq_capture_layout layout(*a,1,1);
        if (ids_t->type != GGML_TYPE_I32 || ids_t->ne[0]<=0 || ids_t->ne[1]<=0 ||
            !C.out_count || !C.out_tokens || C.out_count > SIZE_MAX / C.out_tokens ||
            size_t(ids_t->ne[1]) != C.out_count * C.out_tokens ||
            ids_t->ne[2]!=1 || ids_t->ne[3]!=1 ||
            a->ne[1]!=ids_t->ne[0] || a->ne[2]!=ids_t->ne[1] || a->ne[3]!=1)
            throw std::runtime_error("incompatible routed input geometry");
        p.width=a->ne[0]; p.slots=ids_t->ne[0]; p.tokens=ids_t->ne[1];
        p.x.resize_uninitialized(layout.elements());
        if (layout.direct) ggml_backend_tensor_get(a,p.x.data(),0,ggml_nbytes(a));
        else {
            optiq_buffer<uint8_t> bytes;
            bytes.resize_uninitialized(ggml_nbytes(a));
            ggml_backend_tensor_get(a,bytes.data(),0,bytes.size());
            layout.pack(p.x.data(),bytes.data(),0,layout.rows());
        }
        const auto ib=raw(ids_t);
        for (int64_t t=0;t<p.tokens;++t) for (int64_t k=0;k<p.slots;++k) {
            int32_t id; memcpy(&id,ib.data()+t*ids_t->nb[1]+k*ids_t->nb[0],sizeof(id)); p.ids.push_back(id);
        }
        fold_route(visit,name);
        return !stage_done();
    }
    const int64_t g2 = ids_t ? 1 : w->ne[2], g3 = ids_t ? 1 : w->ne[3];
    // Inkling2 uses inputs[0] for q/rel/sink/gate, inputs[1] for k/k_conv_proj,
    // and inputs[2] for v/v_conv_proj on EVERY pass (including controlled passes).
    // Never merge across these families: q/k/v can alias on pass zero only.
    auto family = [&](const std::string & n) {
        if (n.compare(0, C.prefix.size(), C.prefix) != 0) return 0;
        const auto base = n.substr(C.prefix.size());
        if (base == "attn_q.weight" || base == "attn_rel.weight" || base == "attn_sink_proj.weight" || base == "attn_gate.weight") return 1;
        if (base == "attn_k.weight" || base == "attn_k_conv_proj.weight") return 2;
        if (base == "attn_v.weight" || base == "attn_v_conv_proj.weight") return 3;
        return 0;
    };
    const auto ptr_key = std::make_pair(a, C.visits > 1 ? family(name) : 0);
    const auto same = C.by_ptr.find(ptr_key);
    const bool paired_alias = !C.paired || (C.paired->mem.count(name) && same != C.by_ptr.end() &&
        C.paired->mem.count(same->second.name) && C.paired->mem.at(name) == C.paired->mem.at(same->second.name));
    const int visit = C.seen[name];
    const bool same_visit = same != C.by_ptr.end() && same->second.visit == visit;
    const bool loop_alias = C.visits > 1 && family(name) != 0 && same_visit && family(name) == family(same->second.name);
    const auto existing = C.D->mem.find(name);
    const bool compatible = same_visit && same->second.ids == ids_t && paired_alias && same->second.g2 == g2 && same->second.g3 == g3;
    if ((C.visits == 1 || loop_alias) && compatible &&
        (C.visits == 1 || existing == C.D->mem.end() || existing->second == C.D->mem.at(same->second.name))) {
        C.D->mem[name] = C.D->mem.at(same->second.name);
        ++C.seen[name];
        return !stage_done();
    }
    // A shared append buffer must never receive a second, different visit.
    if (C.visits > 1 && existing != C.D->mem.end()) {
        for (const auto & kv : C.D->mem) {
            if (kv.first != name && kv.second == existing->second && C.seen[kv.first] > visit)
                throw std::runtime_error("loop capture alias topology changed: " + name);
        }
    }
    C.by_ptr[ptr_key] = { name, ids_t, g2, g3, visit };
    const auto td = std::chrono::steady_clock::now();
    const int64_t slot_stride = ids_t && a->ne[1] == ids_t->ne[0] ? ids_t->ne[0] : 0;
    dump_node(name, a, C.half, g2, g3, slot_stride);
    if (ids_t) C.D->mem[name]->slot_routing = slot_stride > 1;
    if (ids_t) {
        dump_ids(name, ids_t);
    }
    C.t_dump += std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    return !stage_done();
}

// With a side capture both see every node, the primary first (it injects the streams). The graph goes on while either of
// them wants more of it; a capture that did not ask for the node answers with its own state. An error of either stops it
static bool cb_eval_both(ggml_tensor * t, bool ask) {
    if (ask) {
        const bool primary = cb_eval_impl(t, true);
        side_swap s;
        return cb_eval_impl(t, true) || primary;
    }
    bool go = cb_eval_impl(t, true) ? cb_eval_impl(t, false) : !stage_done();
    if (!C.error.empty()) return false;
    side_swap s;
    go = (cb_eval_impl(t, true) ? cb_eval_impl(t, false) : !stage_done()) || go;
    return go && C.error.empty();
}

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    try { return side ? cb_eval_both(t, ask) : cb_eval_impl(t, ask); }
    catch (const std::exception & e) { C.error = e.what(); return false; }
    catch (...) { C.error = "capture callback failed"; return false; }
}

// the tensor as it is with rows of `type`, padded to whole blocks (the shape the quantized rows of a tensor have)
static void quant_shape(ggml_tensor & t, ggml_type type) {
    t.type  = type;
    t.ne[0] = (t.ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, t.ne[0]);
    t.nb[2] = t.nb[1] * t.ne[1];
    t.nb[3] = t.nb[2] * t.ne[2];
}

// Layer residency. The weights stay where the model loaded them (host memory: the mapping of the file); the tensors of the
// layers a context builds are moved to a device buffer of their own for as long as a context builds them, so the device
// holds the layer being searched (a looped core: the core), not the model. A tensor that gets quantized rows has room for
// them next to its loaded bytes (dual): the way to the vanilla tensor and back only points it at one or the other, nothing
// crosses the bus. The room is sized for the rows, so a source smaller than its target (MXFP4 under q4_K) fits. A layer
// leaves the device when no context builds it any more; a tensor that holds quantized rows by then goes back to its loaded
// state, and its rows are installed again from <out>/<name>.q (pending) if a later context builds the layer.
struct optiq_residency {
    struct entry {
        ggml_backend_buffer_t host_buffer = nullptr;
        void * host_data = nullptr;
        ggml_type type = GGML_TYPE_F32;        // the tensor as loaded
        int64_t ne0 = 0;
        size_t nb[4] = { 0, 0, 0, 0 };
        char * orig = nullptr;                 // the loaded bytes on the device
        size_t orig_room = 0;
        char * quant = nullptr;                // the room of the quantized rows; null: they go over the loaded bytes
        size_t quant_room = 0;
        ggml_type quant_type = GGML_TYPE_COUNT; // what the quant room holds (GGML_TYPE_COUNT: nothing yet)
        size_t quant_bytes = 0;
    };
    struct pending_rows { ggml_type type; std::string dir; };
    bool enabled = false;
    std::vector<ggml_backend_dev_t> devices;               // the GPUs, in the order of the model's devices
    std::function<ggml_backend_dev_t(int)> home;           // the device llama gave a layer (its cache is there)
    size_t margin = size_t(1) << 30;                       // what a device keeps free for the graph, the cache and the search
    std::map<int, std::vector<ggml_tensor *>> by_layer;    // the tensors blk.<L>.* of every layer
    std::map<const ggml_tensor *, ggml_type> quant_types;  // the type of the rows a tensor may get: the size of its quant room
    std::map<int, std::vector<ggml_backend_buffer_t>> buffers;   // the layers on the devices (a buffer per device a layer uses)
    std::map<const ggml_tensor *, entry> entries;
    std::map<std::string, pending_rows> pending;           // rows to install when the layer of the tensor is built again
    std::string out;                                       // where the rows of a tensor that leaves the device are

    entry * find(const ggml_tensor * t) { const auto it = entries.find(t); return it == entries.end() ? nullptr : &it->second; }
    bool dual(const ggml_tensor * t) { const entry * e = find(t); return e && e->quant; }

    void evict(int layer) {
        for (ggml_tensor * t : by_layer[layer]) {
            const entry * e = find(t);
            if (!e) continue;
            if (t->type != e->type || t->ne[0] != e->ne0) pending[t->name] = { t->type, out };
            t->type = e->type; t->ne[0] = e->ne0;
            for (int i = 0; i < 4; ++i) t->nb[i] = e->nb[i];
            t->buffer = e->host_buffer; t->data = e->host_data;
            entries.erase(t);
        }
        const auto b = buffers.find(layer);
        if (b != buffers.end()) {
            for (ggml_backend_buffer_t buf : b->second) ggml_backend_buffer_free(buf);
            buffers.erase(b);
        }
    }

    // The tensors of a layer go to the device llama gave the layer (its cache and the rest of its graph are there); what does
    // not fit there goes, the largest tensor first, to the device with the most room left: a layer larger than one device
    // (the experts of a big MoE layer) is spread over them, the graph moves the activations between them.
    void admit(int layer) {
        if (buffers.count(layer)) return;
        struct plan { ggml_tensor * t; size_t orig = 0, quant = 0; int device = -1; };
        std::vector<plan> plans;
        for (ggml_tensor * t : by_layer[layer]) {
            // only what the model holds in host memory, as one plain tensor (a view or a split tensor stays where it is)
            if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || t->view_src || t->extra) continue;
            plans.push_back({ t });
        }
        if (plans.empty()) return;
        const int nd = (int) devices.size();
        int home_device = 0;
        if (home) for (int d = 0; d < nd; ++d) if (devices[d] == home(layer)) home_device = d;
        std::vector<size_t> left(nd);
        for (int d = 0; d < nd; ++d) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(devices[d], &free, &total);
            left[d] = free > margin ? free - margin : 0;
        }
        auto sizes = [&](plan & p, int d) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(devices[d]);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            p.orig = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, p.t), align);
            p.quant = 0;
            const auto qt = quant_types.find(p.t);
            if (qt != quant_types.end()) { ggml_tensor shaped = *p.t; quant_shape(shaped, qt->second); p.quant = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, &shaped), align); }
        };
        // with the rooms of the quantized rows next to the loaded ones if the devices have them, else one room per tensor
        bool dual_rooms = true;
        auto assign = [&](bool dual) {
            std::vector<size_t> room = left;
            std::sort(plans.begin(), plans.end(), [](const plan & a, const plan & b) { return ggml_nbytes(a.t) > ggml_nbytes(b.t); });
            for (plan & p : plans) {
                sizes(p, home_device);
                const size_t need = dual ? p.orig + p.quant : std::max(p.orig, p.quant);
                int d = home_device;
                if (room[d] < need) d = int(std::max_element(room.begin(), room.end()) - room.begin());
                if (room[d] < need) return false;
                p.device = d;
                room[d] -= need;
            }
            return true;
        };
        if (!assign(true)) {
            dual_rooms = false;
            if (!assign(false)) throw std::runtime_error("layer " + std::to_string(layer) + " does not fit the devices");
            LOG_WRN("layer %d: no room for the quantized rows next to the loaded ones: the vanilla tensors are copied back and forth\n", layer);
        }
        const size_t away = std::count_if(plans.begin(), plans.end(), [&](const plan & p) { return p.device != home_device; });
        if (away) LOG_INF("layer %d: %zu of its %zu tensors do not fit %s and go to the other devices\n", layer, away, plans.size(),
                          ggml_backend_dev_name(devices[home_device]));
        auto & bufs = buffers[layer];
        for (int d = 0; d < nd; ++d) {
            size_t bytes = 0;
            for (plan & p : plans) if (p.device == d) { sizes(p, d); bytes += dual_rooms ? p.orig + p.quant : std::max(p.orig, p.quant); }
            if (!bytes) continue;
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(devices[d]), bytes);
            if (!buf) throw std::runtime_error("layer " + std::to_string(layer) + ": cannot allocate " + std::to_string(bytes >> 20) +
                                               " MiB on " + ggml_backend_dev_name(devices[d]));
            ggml_backend_buffer_clear(buf, 0);          // the padding of the rows reads zeros
            bufs.push_back(buf);
            char * at = static_cast<char *>(ggml_backend_buffer_get_base(buf));
            for (const plan & p : plans) {
                if (p.device != d) continue;
                entry e;
                ggml_tensor * t = p.t;
                e.host_buffer = t->buffer; e.host_data = t->data;
                e.type = t->type; e.ne0 = t->ne[0];
                for (int i = 0; i < 4; ++i) e.nb[i] = t->nb[i];
                e.orig = at; e.orig_room = dual_rooms ? p.orig : std::max(p.orig, p.quant);
                at += e.orig_room;
                if (dual_rooms && p.quant) { e.quant = at; e.quant_room = p.quant; at += p.quant; }
                t->buffer = buf; t->data = e.orig;
                ggml_backend_tensor_set(t, e.host_data, 0, ggml_nbytes(t));
                entries[t] = e;
            }
        }
    }

    // the device holds exactly the layers of `layers`
    void place(const std::set<int> & layers) {
        std::vector<int> leave;
        for (const auto & kv : buffers) if (!layers.count(kv.first)) leave.push_back(kv.first);
        for (int l : leave) evict(l);
        for (int l : layers) admit(l);
    }

    void release() {
        std::vector<int> all;
        for (const auto & kv : buffers) all.push_back(kv.first);
        for (int l : all) evict(l);
    }
};
static optiq_residency g_res;

// true when the rows of the tensor had to be padded (the graph of the loaded context has to be built again). `reinstall`: the
// rows are the ones the tensor got last (the way back from the vanilla tensor), a quant room that holds them is only pointed at
static bool set_quant(ggml_tensor * t, ggml_type type, const optiq_buffer<uint8_t> & q, bool reinstall = false) {
    auto * e = g_res.find(t);
    if (!e && g_res.enabled && t->buffer && ggml_backend_buffer_is_host(t->buffer))
        throw std::logic_error(std::string(t->name) + ": quantized rows for a tensor whose layer is not on the device");
    // a tensor in the buffer the model loaded it into is written over in place: the rows must fit the room it has there
    static std::map<const ggml_tensor *, size_t> in_place;
    if (!e && !in_place.count(t)) in_place[t] = ggml_backend_buffer_get_alloc_size(t->buffer, t);
    const int64_t ne0_before = t->ne[0];
    quant_shape(*t, type);
    const size_t room = e ? (e->quant ? e->quant_room : e->orig_room) : in_place.at(t);
    if (q.size() != ggml_nbytes(t) || q.size() > room)
        throw std::runtime_error(std::string(t->name) + ": " + std::to_string(q.size()) + " bytes of " + ggml_type_name(type) +
                                 " rows for a room of " + std::to_string(room) + (e ? "" : " (the source type is smaller than the target: run with layer residency)"));
    if (e) {
        t->data = e->quant ? e->quant : e->orig;
        if (e->quant) {
            if (reinstall && e->quant_type == type && e->quant_bytes == q.size()) return t->ne[0] != ne0_before;
            e->quant_type = type; e->quant_bytes = q.size();
        }
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    return t->ne[0] != ne0_before;
}

// A coadaptation trial owns only changed tensors. The existing current rows
// remain immutable until every candidate file has been published.
class coadapt_trial {
    struct entry {
        ggml_tensor * tensor;
        ggml_type type;
        optiq_buffer<uint8_t> * current;
        optiq_buffer<uint8_t> * candidate;
        std::filesystem::path path, staged, backup;
        bool installed = false, published = false;
    };
    std::vector<entry> entries;
    std::filesystem::path dir;
    bool committed = false;

    static void write_rows(const std::filesystem::path & path, const optiq_buffer<uint8_t> & rows) {
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) throw std::system_error(errno, std::generic_category(), path.string());
        const bool ok = fwrite(rows.data(), 1, rows.size(), f) == rows.size() &&
                        fflush(f) == 0 && fsync(fileno(f)) == 0;
        const int rc = fclose(f);
        if (!ok || rc) throw std::system_error(errno ? errno : EIO, std::generic_category(), path.string());
    }

public:
    coadapt_trial() = default;
    coadapt_trial(const coadapt_trial &) = delete;
    coadapt_trial & operator=(const coadapt_trial &) = delete;

    void add(ggml_tensor * tensor, ggml_type type, optiq_buffer<uint8_t> & current,
             optiq_buffer<uint8_t> & candidate, const std::filesystem::path & path) {
        if (tensor->type != type || current.size() != ggml_nbytes(tensor) || candidate.size() != current.size())
            throw std::runtime_error("invalid coadaptation trial geometry: " + path.string());
        entries.push_back({tensor, type, &current, &candidate, path, {}, {}});
    }

    void install() {
        for (auto & e : entries) {
            e.installed = true;
            set_quant(e.tensor, e.type, *e.candidate);
        }
    }

    void commit(const std::string & out) {
        // Same filesystem as the destination; backups are hard links, not
        // copies of the old quantized payload. Prepare everything before publish.
        auto pattern = (std::filesystem::path(out) / ".coadapt-XXXXXX").string();
        if (!mkdtemp(pattern.data())) throw std::system_error(errno, std::generic_category(), pattern);
        try { dir = pattern; }
        catch (...) { rmdir(pattern.c_str()); throw; }
        for (size_t i = 0; i < entries.size(); ++i) {
            auto & e = entries[i];
            e.staged = dir / (std::to_string(i) + ".new");
            e.backup = dir / (std::to_string(i) + ".old");
            if (!std::filesystem::is_regular_file(e.path) || std::filesystem::file_size(e.path) != e.current->size())
                throw std::runtime_error("missing or invalid current rows: " + e.path.string());
            std::filesystem::create_hard_link(e.path, e.backup);
            write_rows(e.staged, *e.candidate);
        }
        for (auto & e : entries) {
            std::filesystem::rename(e.staged, e.path);
            e.published = true;
        }
        // No throwing operation between changing the expansion point and commit.
        for (auto & e : entries) e.current->swap(*e.candidate);
        committed = true;
    }

    ~coadapt_trial() noexcept {
        if (!committed) {
            // A failed rollback is fatal: never continue with mixed weights.
            try {
                for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
                    if (it->published) std::filesystem::rename(it->backup, it->path);
                    if (it->installed) set_quant(it->tensor, it->type, *it->current);
                }
            } catch (...) { std::terminate(); }
        }
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

// analysis mode: the dumps of a stage as files <dir>/ad.<name>.f32 / .shape / .ids / .idshape, a shared dump once and
// the others as <name>.alias
static void save_dumps(const optiq_dumps & D, const std::string & dir) {
    std::map<const optiq_dump *, std::string> first;
    auto put = [](const std::string & path, const void * p, size_t n, const char * mode) {
        FILE * f = fopen(path.c_str(), mode);
        if (!f) throw std::system_error(errno, std::generic_category(), path);
        const bool ok = fwrite(p, 1, n, f) == n;
        if (fclose(f) != 0 || !ok) throw std::runtime_error("cannot write " + path);
    };
    for (const auto & kv : D.mem) {
        const std::string pfx = dir + "/ad." + kv.first;
        auto it = first.find(kv.second.get());
        if (it != first.end()) {
            put(pfx + ".alias", it->second.data(), it->second.size(), "w");
            continue;
        }
        first[kv.second.get()] = pfx;
        const optiq_dump & d = *kv.second;
        put(pfx + ".f32", d.X.data(), d.X.size() * 4, "wb");
        const std::string sh = std::to_string(d.C) + " " + std::to_string(d.X.size() / std::max<int64_t>(d.C, 1)) + " 1\n";
        put(pfx + ".shape", sh.data(), sh.size(), "w");
        const std::string layout = std::to_string(d.token_stride) + " " + std::to_string(d.slot_routing) + " " +
            std::to_string(d.weight_rows) + " " + std::to_string(d.weight_groups) + " " + std::to_string(d.sequence_length) + "\n";
        put(pfx + ".layout", layout.data(), layout.size(), "w");
        if (d.nu > 0) {
            put(pfx + ".ids", d.ids.data(), d.ids.size() * 4, "wb");
            const std::string is = std::to_string(d.nu) + " " + std::to_string(d.ids.size() / d.nu) + "\n";
            put(pfx + ".idshape", is.data(), is.size(), "w");
        }
    }
}

// the types the search does: the K types, the legacy blocks of 32, the I-quants it has codebooks for, and MXFP4
static bool searchable(int t) {
    return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
           t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_MXFP4;
}

static int main_impl(int argc, char ** argv) {
    optiq_mem::init();
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    int from = 0, to = -1, n_seqs = 0, n_chunks = 100, seed = 1, device = -1, par = 4;   // device -1: all devices
    bool quantize = true;
    bool vanilla_ref = true;       // fit every tensor also to the bf16 tensor on the stream the bf16 model would have (--ol-no-vanilla: as before)
    std::string dir = "/dev/shm/ol", out = "rows", qtype_name = "q4_K", recipe_path, load_rows, imatrix_file;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ol-progress" || a == "--progress") {
            if (++i >= argc || !optiq_log::set_level(argv[i])) {
                fprintf(stderr, "%s requires silent, full, or verbose\n", a.c_str());
                return 1;
            }
        } else if (a == "--ol-from" && i + 1 < argc) from = atoi(argv[++i]);
        else if (a == "--ol-to" && i + 1 < argc) to = atoi(argv[++i]);
        else if (a == "--ol-seqs" && i + 1 < argc) n_seqs = atoi(argv[++i]);
        else if (a == "--ol-chunks" && i + 1 < argc) n_chunks = atoi(argv[++i]);
        else if (a == "--ol-seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--ol-device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--ol-par" && i + 1 < argc) par = std::max(1, atoi(argv[++i]));
        else if (a == "--ol-type" && i + 1 < argc) qtype_name = argv[++i];
        else if (a == "--ol-recipe" && i + 1 < argc) recipe_path = argv[++i];
        else if (a == "--ol-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ol-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--ol-load-rows" && i + 1 < argc) load_rows = argv[++i];
        else if (a == "--ol-model" && i + 1 < argc) g_models.push_back(argv[++i]);
        else if (a == "--ol-no-quant") quantize = false;
        else if (a == "--ol-no-vanilla") vanilla_ref = false;
        else if (a == "--ol-imatrix" && i + 1 < argc) imatrix_file = argv[++i];
        else args.push_back(argv[i]);
    }
    const std::map<std::string, ggml_type> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                      {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
                                                      {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q8_0", GGML_TYPE_Q8_0},
                                                      {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq4_xs", GGML_TYPE_IQ4_XS},
                                                      {"iq2_xxs", GGML_TYPE_IQ2_XXS}, {"iq2_xs", GGML_TYPE_IQ2_XS}, {"iq2_s", GGML_TYPE_IQ2_S},
                                                      {"iq3_xxs", GGML_TYPE_IQ3_XXS}, {"iq3_s", GGML_TYPE_IQ3_S}, {"mxfp4", GGML_TYPE_MXFP4} };
    if (!types.count(qtype_name)) {
        fprintf(stderr, "unknown --ol-type %s (q2_K q3_K q4_K q5_K q6_K q4_0 q4_1 q5_0 q5_1 q8_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4)\n", qtype_name.c_str());
        return 1;
    }
    ggml_type qtype = types.at(qtype_name);

    // the recipe (YAML): the type of every tensor it names; a tensor whose type is not a K type, or whose method is plain or keep,
    // is left to the vanilla quantizer (llama-quantize --optiq-dir), the others are searched by OptiQ with that type
    std::map<std::string, int> recipe_types;
    std::set<std::string> recipe_skip;
    std::map<std::string, int> rows_types;                  // method: rows, the rows come from --ol-load-rows as they are
    if (!recipe_path.empty()) {
        recipe rc;
        std::string err;
        if (!recipe_read(recipe_path, rc, err)) {
            fprintf(stderr, "recipe: %s\n", err.c_str());
            return 1;
        }
        auto type_by_name = [](const std::string & n) {
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                if (ggml_type_name((ggml_type) t) && n == ggml_type_name((ggml_type) t)) return t;
            }
            return -1;
        };
        auto is_k = [](int t) { return searchable(t); };
        if (!rc.default_type.empty()) {
            const int t = type_by_name(rc.default_type);
            if (t >= 0 && is_k(t)) { qtype = (ggml_type) t; }
            else { LOG_WRN("recipe: default_type %s is not a type the search does; the tensors that name no type get %s\n", rc.default_type.c_str(), ggml_type_name(qtype)); }
        }
        for (const recipe_entry & e : rc.tensors) {
            const int t = type_by_name(e.type);
            if (t < 0) {
                fprintf(stderr, "recipe: unknown type '%s' for %s\n", e.type.c_str(), e.name.c_str());
                return 1;
            }
            const std::string method = e.method.empty() ? (is_k(t) ? "optiq" : "plain") : e.method;
            if (method != "optiq" && method != "plain" && method != "keep" && method != "rows") {
                fprintf(stderr, "recipe: unknown method '%s' for %s (optiq, plain, keep or rows)\n", method.c_str(), e.name.c_str());
                return 1;
            }
            if (method == "rows") {
                if (!is_k(t) || load_rows.empty()) {
                    fprintf(stderr, "recipe: %s is method rows: it needs a type the search does (K types and q4_0 ... q8_0) and --ol-load-rows\n", e.name.c_str());
                    return 1;
                }
                rows_types[e.name] = t;
                recipe_skip.insert(e.name);
                continue;
            }
            if (method == "optiq" && !is_k(t)) {
                // the search needs the codes and the multipliers of the format (K types and q4_0 ... q8_0); an IQ type is an index into a codebook
                LOG_WRN("recipe: %s is %s, which the search does not do (K types and q4_0 ... q8_0); it is left to the vanilla quantizer\n", e.name.c_str(), e.type.c_str());
            }
            if (method == "optiq" && is_k(t)) {
                recipe_types[e.name] = t;
            } else {
                recipe_skip.insert(e.name);
            }
        }
        LOG_INF("recipe %s: %zu tensors for OptiQ, %zu left to the vanilla quantizer, default %s\n", recipe_path.c_str(), recipe_types.size(), recipe_skip.size(), ggml_type_name(qtype));
    }
    optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 512;
    }
    const int seq_len = params.n_ctx;                  // tokens of a sequence, BOS included
    g_seq_len = seq_len;
    // `par` sequences per decode, a sequence id each, the whole batch in one ubatch (the sequences are of one length: the equal
    // split takes them all, in order). Every sequence has a cache of its own, as a sequence has when the model runs: its
    // attention is the flash attention of inference over its own cells (a unified cache attends over the cells of all of them
    // through a mask, as the attention over the rows of a sequence exists only for one query per sequence)
    params.n_parallel = par;
    params.kv_unified = false;
    params.n_ctx = seq_len * par;
    params.n_batch = params.n_ubatch = params.n_ctx;
    params.warmup = false;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = nullptr;
    // Layer residency (OPTIQ_RESIDENT=0: the whole model on the devices, as llama places it): the tensors of the layers stay in
    // host memory, mapped from the file, and the layers a graph builds go to the devices for as long as it builds them. llama
    // spreads the layers over the GPUs as usual (the cache of a layer, the device its tensors go to first); the output head,
    // which no graph builds, stays on the host. The weights are not repacked for the CPU (the device copy is taken from the
    // bytes as the file has them: the model runs on its own types and the stock kernels)
    const char * resident_env = getenv("OPTIQ_RESIDENT");
    g_res.enabled = !(resident_env && !strcmp(resident_env, "0"));
    if (g_res.enabled) {
        if (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides.front().pattern) {
            LOG_ERR("layer residency places the tensors itself: drop -ot / --override-tensor, or run with OPTIQ_RESIDENT=0\n");
            return 1;
        }
        static const char * const host_tensors[] = { "^blk\\.", "^output\\." };
        params.tensor_buft_overrides.clear();
        for (const char * pattern : host_tensors) params.tensor_buft_overrides.push_back({ pattern, ggml_backend_cpu_buffer_type() });
        params.tensor_buft_overrides.push_back({ nullptr, nullptr });
        params.n_gpu_layers = -2;                          // every layer on a GPU: its cache and its compute
        params.fit_params = false;
        params.no_extra_bufts = true;
        params.no_op_offload = true;                       // a graph only builds resident layers: nothing to offload per op
    }

    setenv("QS_START", "0", 1);
    setenv("QS_STOP", "-1", 1);
    setenv("OPTIQ_NO_PREFETCH", "1", 0);                   // the weights are faulted in as the layers are built (OPTIQ_NO_PREFETCH=0 populates the whole file)
    llama_backend_init();
    LOG_INF("%s\n", optiq_mem::describe().c_str());
    auto init = common_init_from_params(params, true);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const llama_token bos = llama_vocab_bos(vocab);
    const int per = seq_len - (add_bos ? 1 : 0);

    std::vector<std::vector<llama_token>> chunks;
    {
        std::vector<llama_token> usable;
        const int nv = llama_vocab_n_tokens(vocab);
        for (int t = 0; t < nv; ++t) {
            if (!llama_vocab_is_control(vocab, t) && !llama_vocab_is_eog(vocab, t)) {
                usable.push_back(t);
            }
        }
        // the random sequences are cut from a stream of random permutations of the vocabulary, so every token of it appears once
        // before any token appears twice; without --ol-seqs there are as many sequences as cover the whole vocabulary
        std::mt19937_64 rng(seed);
        if (n_seqs <= 0) {
            n_seqs = (int) ((usable.size() + per - 1) / per);
        }
        std::vector<llama_token> perm = usable;
        size_t at = perm.size();
        auto next_token = [&]() {
            if (at == perm.size()) {
                std::shuffle(perm.begin(), perm.end(), rng);
                at = 0;
            }
            return perm[at++];
        };
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<llama_token> c(per);
            for (auto & t : c) {
                t = next_token();
            }
            chunks.push_back(std::move(c));
        }
        if (!params.prompt.empty() && n_chunks > 0) {
            const std::vector<llama_token> tokens = common_tokenize(vocab, params.prompt, false, true);
            const int nc = std::min(n_chunks, (int) (tokens.size() / per));
            for (int c = 0; c < nc; ++c) {
                chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
            }
        }
    }
    {   // without --ol-to the search goes to the last layer of the model
        const int n_layer = llama_model_n_layer(model);
        if (to >= n_layer) {
            LOG_WRN("--ol-to %d is past the last layer, using %d\n", to, n_layer - 1);
        }
        if (to < 0 || to >= n_layer) {
            to = n_layer - 1;
        }
    }
    LOG_INF("%zu sequences of %d tokens (%d random, rest text), %d per decode, layers %d..%d, %s\n", chunks.size(), seq_len, n_seqs, par, from, to, qtype_name.c_str());

    std::string arch_name_s;
    {
        char arch_name[64] = { 0 };
        llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
        A = optiq_arch_find(arch_name);
        arch_name_s = arch_name;
        if (!A) {
            LOG_ERR("the architecture '%s' is not known to OptiQ (tools/optiq/arch)\n", arch_name);
            return 1;
        }
        optiq_set_arch(A);
        optiq_set_relu_clamp(model->hparams.relu_clamp);         // (the derivative of the relu^2 of the feed-forward blocks has it)
        g_block_size = A->blocks ? (int) model->hparams.attn_res_block_size : 0;
        if (quantize && !imatrix_file.empty()) {
            // the importance matrix of the calibration text, from llama-imatrix on the same text and chunks: the start of the
            // search of every K-quant is then the stock quantizer's own start of the tensor
            static common_imatrix imatrix;
            if (!common_imatrix_load(imatrix_file, imatrix)) throw std::runtime_error("cannot load the importance matrix: " + imatrix_file);
            LOG_INF("OptiQ: importance matrix of %d chunks, %zu tensors: the search starts from the stock quantization\n", imatrix.chunk_count, imatrix.entries.size());
            optiq_set_imatrix(&imatrix);
        }
    }

    std::vector<recipe_entry> done_tensors;                     // what OptiQ quantized, for the recipe it writes
    std::map<std::string, ggml_tensor *> tmap;
    static std::set<std::string> have;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        tmap[kv.first] = kv.second;
        have.insert(kv.first);
    }
    optiq_set_present(&have);
    std::filesystem::create_directories(out);
    // A source tensor in a type the search does that is not larger than its target (the MXFP4 experts of a native FP4 model
    // under q4_K, a q8_0 tensor under q8_0) is searched in its own type: the same size and the same kernels as the source,
    // with the search's error instead of the source's. A larger target would only be bloat over the same information
    {
        size_t native = 0;
        auto bpw = [](ggml_type t) { return double(ggml_type_size(t)) * 8.0 / double(ggml_blck_size(t)); };
        for (const auto & kv : tmap) {
            const ggml_type source = kv.second->type, target = ggml_type(optiq_type_of(kv.first));
            if (source == target || !searchable(source) || !optiq_wanted(kv.first) || rows_types.count(kv.first)) continue;
            if (kv.second->ne[0] % ggml_blck_size(source) || bpw(source) > bpw(target)) continue;
            bool staged = false;
            for (const auto & stage : A->stages) for (const auto & w : stage.weights) {
                int layer = -1;
                if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && kv.first == "blk." + std::to_string(layer) + "." + w + ".weight") staged = true;
            }
            if (!staged) continue;
            recipe_types[kv.first] = source;
            ++native;
        }
        if (native) {
            optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);
            LOG_INF("%zu tensors of the source are not larger than their target: they are searched in their own type\n", native);
        }
    }
    struct residency_release { ~residency_release() { g_res.release(); g_res.enabled = false; } } residency_guard;
    if (g_res.enabled) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) g_res.devices.push_back(d);
        }
        if (g_res.devices.empty()) {
            LOG_ERR("layer residency needs a GPU: none found; run with OPTIQ_RESIDENT=0\n");
            return 1;
        }
        g_res.home = [model](int il) { return model->dev_layer(il); };
        g_res.out = out;
        if (const char * m = getenv("OPTIQ_RESIDENT_MARGIN_MB")) g_res.margin = size_t(std::max(0LL, atoll(m))) << 20;   // the room a device keeps free
        for (const auto & kv : tmap) {
            int layer = -1;
            if (sscanf(kv.first.c_str(), "blk.%d.", &layer) != 1) continue;
            g_res.by_layer[layer].push_back(kv.second);
        }
        // the tensors that may get quantized rows: those of the stages that the search does, and those of method rows
        for (const auto & kv : tmap) {
            const auto rows = rows_types.find(kv.first);
            if (rows != rows_types.end()) { g_res.quant_types[kv.second] = ggml_type(rows->second); continue; }
            if (!optiq_wanted(kv.first)) continue;
            for (const auto & stage : A->stages) for (const auto & w : stage.weights) {
                int layer = -1;
                if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && kv.first == "blk." + std::to_string(layer) + "." + w + ".weight")
                    g_res.quant_types[kv.second] = ggml_type(optiq_type_of(kv.first));
            }
        }
        LOG_INF("layer residency on %zu GPUs: the weights stay in host memory, the layers of a graph go to their devices while it is built\n",
                g_res.devices.size());
    }

    // The vanilla reference needs a layer to be a function of the stream that enters it alone (and of the inputs of the block starts, which are
    // kept with their distances): not a looped model (the core layers run from the embeddings), not a layer that reads the cache of an earlier one
    bool use_ref = vanilla_ref && quantize;
    if (use_ref) {
        std::string why;
        if (A->replay_prefix) why = "the architecture requires its full prefix state (residual-only vanilla injection is not valid)";
        else for (int k = from; k <= to && why.empty(); ++k) if ((int) model->hparams.kv_source(k) < k) why = "a layer reads the cache of an earlier one";
        if (!why.empty()) {
            LOG_WRN("the vanilla reference is off: %s\n", why.c_str());
            use_ref = false;
        }
    }
    // a tensor as the model file has it (type and row widths as the graph reads them, and the bytes), and the rows it holds when it is quantized
    struct tensor_ref { ggml_type type = GGML_TYPE_F32; int64_t ne0 = 0; size_t nb[4] = { 0, 0, 0, 0 }; optiq_buffer<uint8_t> bytes; };
    struct tensor_q { ggml_type type = GGML_TYPE_F32; optiq_buffer<uint8_t> bytes; };
    uint64_t snapshot_bytes = 0, restore_bytes = 0, install_bytes = 0;   // weight traffic over the bus, for the log
    auto snapshot = [&](const ggml_tensor * t) {
        tensor_ref r;
        r.type = t->type; r.ne0 = t->ne[0];
        for (int i = 0; i < 4; ++i) r.nb[i] = t->nb[i];
        if (!g_res.dual(t)) {                              // a resident tensor with a room of its own keeps its loaded bytes on the device
            r.bytes = raw(t);
            snapshot_bytes += r.bytes.size();
        }
        return r;
    };
    // the way back to the vanilla tensor: its type and strides as they were, and its bytes: those it kept on the device, or the
    // snapshot over the quantized rows (they shared the room)
    auto restore = [&](ggml_tensor * t, const tensor_ref & r) {
        t->type = r.type; t->ne[0] = r.ne0;
        for (int i = 0; i < 4; ++i) t->nb[i] = r.nb[i];
        if (auto * e = g_res.find(t)) {
            t->data = e->orig;
            if (e->quant) return;
        }
        if (r.bytes.size() != ggml_nbytes(t)) throw std::logic_error(std::string(t->name) + ": no snapshot of the vanilla tensor");
        ggml_backend_tensor_set(t, r.bytes.data(), 0, r.bytes.size());
        restore_bytes += r.bytes.size();
    };
    // Only the current layer needs both versions for the vanilla reference.
    std::map<std::string, tensor_ref> layer_ref;
    std::map<std::string, tensor_q> layer_q;
    // the saved rows <dir>/<name>.q of a tensor into the model (their room is checked by set_quant: a resident tensor has room
    // for rows larger than its source, a tensor in place only for what it had)
    auto load_method_rows = [&](const std::string & name, ggml_type type, bool keep_reference, const std::string & dir) {
        auto * tensor = tmap.at(name);
        const int64_t width = (tensor->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
        const size_t bytes = ggml_row_size(type, width) * size_t(ggml_nelements(tensor) / tensor->ne[0]);
        const auto source = std::filesystem::path(dir) / (name + ".q");
        if (!std::filesystem::exists(source) || std::filesystem::file_size(source) != bytes)
            throw std::runtime_error("invalid saved rows: " + source.string());
        optiq_buffer<uint8_t> rows(bytes);
        std::ifstream f(source, std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(rows.data()), std::streamsize(bytes)))
            throw std::runtime_error("cannot read saved rows: " + source.string());
        if (keep_reference) layer_ref[name] = snapshot(tensor);
        const bool padded = set_quant(tensor, type, rows);
        if (keep_reference) layer_q[name] = { type, std::move(rows) };
        const auto destination = std::filesystem::path(out) / source.filename();
        if (!std::filesystem::exists(destination) || !std::filesystem::equivalent(source, destination))
            std::filesystem::copy_file(source, destination, std::filesystem::copy_options::overwrite_existing);
        done_tensors.push_back({name, ggml_type_name(type), "optiq"});
        return padded;
    };
    // The saved rows (--ol-load-rows: the tensors of the layers below --ol-from, and the tensors of method rows on any layer) are
    // the weights of their tensors from the moment the sweep reaches their layer: every one is pending until then. A layer is
    // built with the bf16 tensors of the layers after it, as in the search, and the carry of a layer below --ol-from runs it
    // on its saved rows (and, with the vanilla reference, on its bf16 tensors from the vanilla stream)
    if (!load_rows.empty()) {
        if (from <= 0 && rows_types.empty()) throw std::runtime_error("--ol-load-rows requires --ol-from > 0 or tensors of method rows in the recipe");
        size_t below = 0;
        for (int L = 0; L < from; ++L) for (const auto & stage : A->stages) for (const auto & base : stage.weights) {
            const std::string name = "blk." + std::to_string(L) + "." + base + ".weight";
            if (!tmap.count(name) || !optiq_wanted(name) || g_res.pending.count(name)) continue;
            g_res.pending[name] = { ggml_type(optiq_type_of(name)), load_rows };
            ++below;
        }
        size_t rows = 0;
        for (const auto & kv : rows_types) {
            if (!tmap.count(kv.first)) continue;
            g_res.pending[kv.first] = { ggml_type(kv.second), load_rows };
            ++rows;
        }
        if (below) LOG_INF("saved rows: %zu tensors of layers 0..%d, installed as the sweep carries their layers\n", below, from - 1);
        if (rows) LOG_INF("method rows: %zu tensors taken from %s as they are, installed on entry to their layer\n", rows, load_rows.c_str());
    }
    // the pending rows of the layers [first, last] of a graph whose layer turn has come (layer `upto` itself with its vanilla
    // snapshot when the reference needs it); true when rows had to be padded
    auto install_pending = [&](int first, int last, int upto, bool keep_reference) {
        bool padded = false;
        for (auto it = g_res.pending.begin(); it != g_res.pending.end();) {
            int layer = -1;
            if (sscanf(it->first.c_str(), "blk.%d.", &layer) != 1 || layer < first || layer > last || layer > upto) { ++it; continue; }
            const auto name = it->first;
            const auto rows = it->second;
            it = g_res.pending.erase(it);
            padded = load_method_rows(name, rows.type, keep_reference && layer == upto, rows.dir) || padded;
        }
        return padded;
    };
    LOG_INF("CPU pipeline: %zu copy workers, 2 pinned capture slots, up to 2 prefetched inputs\n", optiq_copies().threads());
    auto save_recipe = [&](int last) {
        const std::string path = out + "/optiq.yaml", temporary = path + ".tmp";
        std::map<std::string, recipe_entry> all;
        int first = load_rows.empty() ? from : 0;
        recipe old; std::string error;
        if (recipe_read(path, old, error)) for (const auto & e : old.tensors) {
            int L = -1;
            if (sscanf(e.name.c_str(), "blk.%d.", &L) == 1 && L < from) { all[e.name] = e; first = std::min(first, L); }
        }
        for (const auto & e : done_tensors) all[e.name] = e;
        try {
            std::ofstream f(temporary);
            f << "# Completed OptiQ layers; raw rows in <name>.q\nversion: 1\ndefault_type: " << ggml_type_name(qtype)
              << "\nlayers: " << first << "-" << last << "\nsequences: " << n_seqs << "\nchunks: " << n_chunks
              << "\nseq_len: " << seq_len << "\nseed: " << seed << "\ntensors:\n";
            for (const auto & kv : all) f << "  - {name: " << kv.second.name << ", type: " << kv.second.type << ", method: " << kv.second.method << "}\n";
            f.close();
            if (!f) throw std::runtime_error("cannot write recipe checkpoint");
            std::filesystem::rename(temporary, path);
        } catch (...) {
            std::error_code ec; std::filesystem::remove(temporary, ec); throw;
        }
    };
    C.n_batches = (chunks.size() + par - 1) / par;

    llama_context * ctx = nullptr;
    // the context of the other state of the layer, only when the quantized rows are wider than the bf16 ones (rows padded to whole blocks: the
    // graph reads the widths): the one built for the bf16 layer is kept while the quantized one is in use, and the other way round
    llama_context * ctx_other = nullptr;
    struct context_cleanup {
        llama_context * & ctx;
        llama_context * & other;
        ~context_cleanup() { if (ctx) llama_free(ctx); if (other) llama_free(other); }
    } context_guard{ctx, ctx_other};
    auto new_ctx = [&](int start, int stop) {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        setenv("QS_START", std::to_string(start).c_str(), 1);
        setenv("QS_STOP", std::to_string(stop).c_str(), 1);
        // the layers the graph builds go to the device (the others leave it), and those of them the sweep has passed get their
        // rows, before the graph is built on their widths
        if (g_res.enabled) {
            std::set<int> layers;
            for (int l = start; l <= stop; ++l) layers.insert(l);
            g_res.place(layers);
        }
        install_pending(start, stop, C.layer - 1, false);
        llama_context_params cp = common_context_params_to_llama(params);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("failed to create a context\n");
            throw std::runtime_error("failed to create layer context");
        }
    };
    // The vanilla reference of the layer being run. The tensors of the layer are swapped into the model stage by stage; `layer_q` holds the rows of
    // those that are quantized now, `layer_ref` how each of them was (taken just before it was swapped, when it was still bf16)
    bool ctx_swapped = false;                             // ctx is the one of the bf16 widths, ctx_other the quantized one
    // the layer to its bf16 self, and back: the tensors that hold quantized rows get their bf16 type, strides and bytes, and the context built for that
    // state is the one in use (the same one unless the rows were padded)
    auto to_vanilla = [&]() {
        for (const auto & kv : layer_q) restore(tmap.at(kv.first), layer_ref.at(kv.first));
        if (ctx_other && !ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = true; }
    };
    auto to_quant = [&]() {
        for (const auto & kv : layer_q) {
            ggml_tensor * t = tmap.at(kv.first);
            if (!g_res.dual(t)) install_bytes += kv.second.bytes.size();
            set_quant(t, kv.second.type, kv.second.bytes, true);
        }
        if (ctx_other && ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = false; }
    };
    // runs the whole sample set through the built layers, `par` sequences per decode; the stream entering them comes
    // from `in` (or the embeddings when null), the stream leaving layer `layer` is stored in `outs` when asked for
    const size_t seq_tokens = (size_t) (per + (add_bos ? 1 : 0));    using streams = optiq_streams;
    // consume_in: `in` is read for the last time (the pass that makes the stream of the next layer): a sequence is freed as soon as its
    // batch has been decoded, so the stream that leaves and the one that enters are not both resident (34 GB each at 1 M tokens)
    // delta: the stream that enters is `in` minus delta (the stream of the vanilla model: `in` is the carried one, delta its distance from it).
    // extra_delta: the same for the further inputs of the layer (`optiq_blk<j>`, the inputs of the block starts): each is injected minus its own distance
    // [first_batch, end_batch): the batches of `par` sequences to run, the rest of `outs` is left as it is (the carry of a group of batches)
    auto run_all = [&](const streams * in, streams * outs, const std::map<std::string, const streams *> * extra = nullptr, bool consume_in = false,
                       const optiq_deltas * delta = nullptr, size_t first_batch = 0, size_t end_batch = SIZE_MAX,
                       const std::map<std::string, const optiq_deltas *> * extra_delta = nullptr) {
        const size_t c_begin = std::min(chunks.size(), first_batch * (size_t) par), c_end = std::min(chunks.size(), end_batch == SIZE_MAX ? chunks.size() : end_batch * (size_t) par);
        if (outs && outs->size() != chunks.size()) {
            outs->assign(chunks.size(), {});
        }
        C.want_out = outs != nullptr;
        const std::string phase = std::string(outs ? "carry" : "capture") +
                                  (C.half || delta ? " / vanilla" : "");
        optiq_progress progress(optiq_log::scope(C.layer, C.stage), phase, int64_t((c_end - c_begin + par - 1) / par), true, "batches");
        optiq_capture_queue writer;
        C.writer = &writer; C.out = outs;
        if (side) {
            // (on a stage capture or on a carry: the carried output stays the primary capture's)
            if (C.export_out || C.measure_exit) throw std::logic_error("a side capture does not ride on the exit of a core");
            side->writer = &writer;
        }
        struct capture_reset {
            ~capture_reset() {
                C.writer = nullptr; C.out = nullptr; C.inject = nullptr; C.extra.clear(); C.want_out = false;
                if (side) side->writer = nullptr;
            }
        } capture_guard;
        struct prepared_input {
            optiq_owned_array<float> inject;
            std::map<std::string, optiq_owned_array<float>> extra;
        };
        auto prepare = [&](size_t index) {
            prepared_input result;
            const size_t first = c_begin + index * par, count = std::min<size_t>(par, c_end - first);
            std::vector<optiq_copy_region> regions;
            auto gather = [&](const streams & source, optiq_owned_array<float> & target) {
                size_t total = 0;
                for (size_t k = 0; k < count; ++k) {
                    if (source[first + k].size() > SIZE_MAX - total) throw std::length_error("carried stream size overflow");
                    total += source[first + k].size();
                }
                target = optiq_owned_array<float>(total);
                size_t offset = 0;
                for (size_t k = 0; k < count; ++k) {
                    const auto & state = source[first + k];
                    if (!state.empty()) regions.push_back({target.data() + offset, state.data(), state.size() * sizeof(float)});
                    offset += state.size();
                }
            };
            if (in) gather(*in, result.inject);
            if (extra) for (const auto & kv : *extra) gather(*kv.second, result.extra[kv.first]);
            optiq_copies().copy(regions);
            if (in && delta) subtract_delta(result.inject, first, count, *in, *delta);
            if (extra && extra_delta) {
                // the same for every further input that has a distance (a block start the layer mixes in: the vanilla model had its own stream there)
                for (const auto & kv : *extra_delta) {
                    const auto e = extra->find(kv.first);
                    if (e != extra->end() && result.extra.count(kv.first)) subtract_delta(result.extra[kv.first], first, count, *e->second, *kv.second);
                }
            }
            return result;
        };
        optiq_prefetch<prepared_input> prepared((c_end - c_begin + par - 1) / par, prepare, in || (extra && !extra->empty()));
        double t_build = 0, t_proc = 0;
        C.t_dump = 0;
        auto clk = [] { return std::chrono::steady_clock::now(); };
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        for (size_t c0 = c_begin; c0 < c_end; c0 += par) {
            const auto tb0 = clk();
            const size_t ns = std::min<size_t>(par, c_end - c0);
            common_batch batch(ctx);
            for (size_t k = 0; k < ns; ++k) {
                int pos = 0;
                if (add_bos) {
                    batch.add(bos, pos++, (llama_seq_id) k, true);
                }
                for (llama_token t : chunks[c0 + k]) {
                    batch.add(t, pos++, (llama_seq_id) k, true);
                }
            }
            optiq_mem::check_exhausted();
            auto input = prepared.next();
            C.inject = in ? &input.inject : nullptr;
            C.extra = std::move(input.extra);
            auto reset_batch = [&]() {
                C.out_first = c0; C.out_count = ns; C.out_tokens = seq_tokens; C.out_seen = false;
                C.seen.clear();
                C.pending.clear(); C.route_rows.clear();
                C.by_ptr.clear();
                C.occ.clear();
                C.error.clear();
            };
            reset_batch();
            if (side) { side_swap s; reset_batch(); }
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tb1 = clk();
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (!C.error.empty()) throw std::runtime_error(C.error);
            if (side && !side->error.empty()) throw std::runtime_error("side capture: " + side->error);
            if (rc != 0 && !(rc == 2 && captures_done())) {
                throw std::runtime_error("capture decode failed: " + std::to_string(rc));
            }
            check_batch();
            if (side) { side_swap s; check_batch(); }
            if (C.measure_exit && C.seen["optiq_export_out"]!=1) throw std::runtime_error("missing coadaptation exit");
            if (C.export_out) for (const auto & kv : C.export_streams) {
                if (C.seen[kv.first] != 1) throw std::runtime_error("missing core export: " + kv.first);
            }
            const auto tb2 = clk();
            t_build += sec(tb0, tb1); t_proc += sec(tb1, tb2);
            C.inject = nullptr;
            C.extra.clear();
            if (outs && !C.out_seen) throw std::runtime_error("capture did not produce the layer output");
            if (consume_in && in) for (size_t k = 0; k < ns; ++k) const_cast<streams &>(*in)[c0 + k].clear();
            progress.advance();
        }
        // Export callbacks own pointers into C.export_streams/deltas until this barrier.
        writer.drain();
        progress.finish();
        C.want_out = false;
        if (getenv("OPTIQ_PROFILE")) LOG_INF("capture profile: batch build and cache clear %.2f s, llama_process %.2f s of which the observer copies %.2f s\n", t_build, t_proc, C.t_dump);
    };

    // A layer that reads the KV cache of an earlier layer (shared KV) needs that layer in its graph: the graph of layer L
    // starts at first_for(L), and the stream entering that layer is kept (`kept`) when the sweep passes it
    const llama_hparams & hp = model->hparams;
    auto first_for = [&](int L) {
        int s = L;
        for (int k = L; k >= s;) {
            const int src = (int) hp.kv_source(k);
            if (src < s) {
                s = src;
                k = L;
            } else {
                --k;
            }
        }
        return s;
    };
    // a looped model (the core layers [start, end) run `count` times, once per pass, with the same weights): the weights of a
    // core layer see the inputs of every pass, which depend on each other through the passes, so the graph is run whole from
    // the embeddings (the layers below are already quantized) and a core weight is dumped on every use
    bool loop_mode = false;
    int loop_start = 0, loop_end = 0, loop_count = 1;
    {
        char b[32];
        const std::string pre = std::string(arch_name_s) + ".loop.";
        if (llama_model_meta_val_str(model, (pre + "start").c_str(), b, sizeof(b)) > 0) {
            loop_start = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "end").c_str(), b, sizeof(b)) > 0) loop_end = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "count").c_str(), b, sizeof(b)) > 0) loop_count = atoi(b);
            loop_mode = loop_end > loop_start && loop_count > 1;
            if (loop_mode && llama_model_meta_val_str(model, (std::string(arch_name_s) + ".block_count").c_str(), b, sizeof(b)) > 0) {
                C.n_phys = atoi(b);
                C.loop_start = loop_start;
                C.loop_end = loop_end;
            }
        }
    }
    // the prefix is replayed from the embeddings only for an architecture that needs its whole state (looped models do not:
    // their prelude and the layers after the core are carried as any layer, and the core is run from the stream that enters it)
    const bool replay_prefix = A->replay_prefix;
    if (loop_mode && from > loop_start) {
        // the core starts from the stream that enters its first layer, which the prelude made: a sweep that begins inside
        // the core has no way to get it (the prelude is not run), so it begins at the core or below
        LOG_ERR("a sweep of a looped model cannot begin after core entry (layer %d, core [%d, %d)): begin at or below layer %d\n", from, loop_start, loop_end, loop_start);
        return 1;
    }
    struct ram_policy_guard {
        bool previous = optiq_storage_detail::require_ram().load();
        ~ram_policy_guard() { optiq_storage_detail::require_ram().store(previous); }
    } ram_policy;
    if (loop_mode && quantize) {
        optiq_storage_detail::require_ram().store(true);
        LOG_INF("looped OptiQ: activation storage is RAM-only; budget exhaustion stops the sweep\n");
    }
    if (loop_mode && use_ref) LOG_INF("OptiQ: local loop reference: original current layer, current weights elsewhere; carried entry distance retained\n");
    if (replay_prefix) LOG_INF("OptiQ: replaying the quantized prefix for every capture to preserve cross-layer state\n");
    const int bs = (A->blocks && !replay_prefix) ? (int) hp.attn_res_block_size : 0;   // attention residuals over blocks: the inputs of the block starts
    std::set<int> retain;
    std::map<int, int> last_use;
    auto graph_start = [&](int L) {
        return replay_prefix ? 0 : loop_mode && L >= loop_start && L < loop_end ? loop_start : first_for(L);
    };
    // A sweep that begins above layer 0 carries the layers below it first, one at a time like any layer (their saved rows, or
    // their bf16 tensors), so no graph ever holds more than the layers a stage of the sweep builds; a prefix replay builds
    // them in every graph instead
    const int sweep_from = from > 0 && !replay_prefix ? 0 : from;
    for (int L = sweep_from; !replay_prefix && L <= to; ++L) {
        const int start = graph_start(L);
        // The core entry is carried separately in stream_in, not in kept.
        if (start < L && !(loop_mode && L >= loop_start && L < loop_end)) {
            retain.insert(start);
            last_use[start] = L;
        }
        for (int j = 1; bs > 0 && j * bs < start; ++j) {
            retain.insert(j * bs);
            last_use[j * bs] = L;
        }
    }
    std::map<int, streams> kept;       // the streams entering the layers of `retain`
    std::map<int, optiq_deltas> kept_delta;   // and the distance of each from the vanilla stream (the vanilla reference: the layers below ran on bf16)
    // a looped model: the state the core starts from (the stream that enters it, the output of the prelude, and its distance),
    // taken once when the sweep reaches the core and kept until it leaves it: every core stage is run from it, and the
    // output of a core layer is not the input of the next one in every pass, so the ordinary carry does not run inside

    streams stream_in, stream_out;
    optiq_deltas delta_in;             // the distance of stream_in from the vanilla reference
    bool have_stream = false;

    if (quantize) {
        optiq_prefetch_layer(from, (int) qtype);          // the weights of the layer and their plain quantization, in the background
    }
    const auto run_start = std::chrono::steady_clock::now();
    std::vector<double> stage_sum(A->stages.size(), 0);
    std::vector<int> stage_count(A->stages.size(), 0);
    double carry_sum = 0;
    int carry_count = 0, stages_done = 0, stages_total = 0;
    int core_exit_captures = 0;     // the exit of a looped core, captured for the carry of the layers after it
    // A PLE layer (the layer of a model that reads a table of tens of GB through the page cache) takes several times as long as the
    // others, and there are few of them. It is left out of the averages of the stages (one such layer would raise the ETA of all
    // the others), and is charged by its own slowdown: the one measured on the PLE layers that are done, 4x before any is.
    // Inside a PLE layer the slowdown is that of the stages already done against the same stages of a normal layer.
    auto is_ple_layer = [&](int L) { return L >= 0 && L < LLAMA_MAX_LAYERS && hp.is_ple((uint32_t) L); };
    const double ple_guess = 4.0;
    double ple_scale_sum = 0;
    int ple_seen = 0;
    double cur_elapsed = 0, cur_normal = 0;               // the layer being run: what its done stages took, and what they take in a normal layer
    bool cur_normal_known = true;
    auto stage_exists = [&](int L, size_t si) {
        for (const auto & w : A->stages[si].weights) {
            const std::string name = "blk." + std::to_string(L) + "." + w + ".weight";
            if (tmap.count(name) && !rows_types.count(name)) return true;       // (a stage of method rows only is not run)
        }
        return false;
    };
    for (int L = from; L <= to; ++L) for (size_t si = 0; si < A->stages.size(); ++si) stages_total += stage_exists(L, si);
    auto ple_pending = [&](int L) { for (int next = L + 1; next <= to; ++next) if (is_ple_layer(next)) return true; return false; };
    auto ple_scale = [&]() { return ple_seen ? ple_scale_sum / ple_seen : ple_guess; };
    // seconds to the end of the run from the point after stage `after` of layer L (the carry of L still to come if carry_left)
    auto estimate = [&](int L, int after, bool carry_left, bool & known) {
        known = replay_prefix || carry_count > 0;
        const double carry = !replay_prefix && carry_count ? carry_sum / carry_count : 0;
        double rest = 0;
        for (size_t k = after + 1; k < A->stages.size(); ++k) if (stage_exists(L, k)) {
            if (!stage_count[k]) known = false; else rest += stage_sum[k] / stage_count[k];
        }
        if (carry_left) rest += carry;
        double total = rest * (is_ple_layer(L) ? (cur_normal_known && cur_normal > 0 ? cur_elapsed / cur_normal : ple_scale()) : 1.0);
        for (int next = L + 1; next <= to; ++next) {
            double layer = carry;
            for (size_t k = 0; k < A->stages.size(); ++k) if (stage_exists(next, k)) {
                if (!stage_count[k]) known = false; else layer += stage_sum[k] / stage_count[k];
            }
            total += layer * (is_ple_layer(next) ? ple_scale() : 1.0);
        }
        return total;
    };
    bool coadapt = false;
    // A successful trial is also the capture of the next writer. A rejected
    // trial cannot supply that capture: its trajectory has been rolled back.
    optiq_dumps next_capture;
    int next_layer = -1, next_stage = -1;
    double next_loss = 0;
    auto stage_weights = [&](int l, size_t k) {
        std::vector<std::string> names;
        const auto prefix = "blk." + std::to_string(l) + ".";
        for (const auto & w : A->stages[k].weights)
            if (tmap.count(prefix + w + ".weight")) names.push_back(w);
        return names;
    };
    auto writer_kind = [&](int l, size_t k, const std::vector<std::string> & names, bool current) {
        if (!loop_mode || !quantize || l < loop_start || l >= loop_end || names.size() != 1) return 0;
        const auto & sd = A->stages[k];
        const auto & w = names.front();
        const auto name = "blk." + std::to_string(l) + "." + w + ".weight";
        const auto * t = tmap.at(name);
        if (!optiq_wanted(name) || !stage_exists(l,k) || !A->hc_weight_node.empty()) return 0;
        if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) return 0;
        if (current) {
            const auto qt = (ggml_type)optiq_type_of(name);
            if (t->type != qt || !ggml_get_type_traits(qt)->to_float || !ggml_is_contiguous(t) ||
                t->ne[1] != hp.n_embd || t->ne[0] % ggml_blck_size(qt)) return 0;
        }
        if (sd.group) {
            if (w != sd.weights.front() || chunks.size() > size_t(INT32_MAX) / seq_tokens) return 0;
            return 2;
        }
        if (t->ne[2] != 1) return 0;
        if (std::find(A->attention_writers.begin(), A->attention_writers.end(), w) != A->attention_writers.end() ||
            std::find(A->feedforward_writers.begin(), A->feedforward_writers.end(), w) != A->feedforward_writers.end()) return 1;
        return 0;
    };
    auto next_writer = [&](int layer, size_t after) {
        for (int l = layer; l < loop_end && l <= to; ++l)
            for (size_t k = l == layer ? after + 1 : 0; k < A->stages.size(); ++k)
                if (writer_kind(l,k,stage_weights(l,k),true)) return std::make_pair(l,int(k));
        return std::make_pair(-1,-1);
    };
    auto configure_fold = [&](int l, size_t k, int kind, optiq_dumps & dumps) {
        C.layer = l; C.stage = int(k)+1; C.visits = loop_count;
        C.prefix = "blk." + std::to_string(l) + ".";
        C.want.clear(); C.only.clear(); C.direct.clear();
        C.mid = C.entry = C.entry_required = C.hcw = false;
        C.fold_dense = kind == 1; C.fold_group = C.want_moe = kind == 2;
        C.route_name = C.prefix + stage_weights(l,k).front() + ".weight";
        C.want.insert(C.route_name); C.only.insert(C.route_name);
        if (C.fold_group) { C.want.insert("moe_weights"); dumps.folded_tokens = chunks.size()*seq_tokens; }
        for (const auto & direct : A->direct_inputs)
            if (C.only.count(C.prefix + direct.weight + ".weight")) C.direct.push_back(direct);
        C.D = &dumps;
    };
    // the side capture `s` of the vanilla inputs of the folded writer at stage k of layer l, into `dumps`: its summed inputs
    // and the base it writes onto at the last visit (the stream after the attention block for the feed-forward group, the
    // attention base for the attention writer; none on a block start)
    auto configure_side = [&](capture & s, int l, size_t k, int kind, optiq_dumps & dumps) {
        s = capture{};
        s.n_phys = C.n_phys; s.loop_start = C.loop_start; s.loop_end = C.loop_end; s.n_batches = C.n_batches;
        side = &s;
        side_swap swap;
        configure_fold(l, k, kind, dumps);
        C.half = true;
        const auto names = stage_weights(l, k);
        auto writes = [&](const std::vector<std::string> & writers) {
            return std::any_of(names.begin(), names.end(), [&](const std::string & w) { return std::find(writers.begin(), writers.end(), w) != writers.end(); });
        };
        C.mid = !A->mid_nodes.empty() && (A->stages[k].group || writes(A->feedforward_writers));
        C.entry = !A->entry_node.empty() && writes(A->attention_writers);
        C.entry_required = C.entry && !(bs > 0 && l % bs == 0);
        if (C.mid && !A->entry_node.empty()) C.want.insert("stream_mid");
        if (C.entry_required) C.want.insert("stream_entry");
    };
    // The capture of stage k of layer l (its quantized run) into `dumps`: the weights it dumps, the nodes it waits for, the
    // residual observers of the writers. The stage itself and the capture of its first stage that rides on the carry of the
    // layer before (below) are configured here alike
    struct stage_capture { bool closes_attn = false, closes_ffn = false, local_fold = false; };
    auto configure_capture = [&](int l, size_t k, int kind, optiq_dumps & dumps) {
        const optiq_stage & sd = A->stages[k];
        const auto present = stage_weights(l, k);
        stage_capture sc;
        C.layer = l;
        C.prefix = "blk." + std::to_string(l) + ".";
        C.D = &dumps;
        C.half = false;
        C.want.clear();
        C.only.clear();
        for (const auto & w : present) {
            C.want.insert(C.prefix + w + ".weight");
            C.only.insert(C.prefix + w + ".weight");
        }
        if (sd.group) {
            C.want.insert("moe_weights");
            if (!A->shexp_gate_node.empty() && present.size() > 1) {
                C.want.insert("shexp_gate");
            }
        }
        C.direct.clear();
        for (const auto & direct : A->direct_inputs)
            if (C.only.count(C.prefix + direct.weight + ".weight")) C.direct.push_back(direct);
        C.want_moe = sd.group;
        // the values of a gated delta product: only a layer that has the convolution of the state (an attention layer takes this stage as a plain one)
        C.gdp = sd.gdp && tmap.count(C.prefix + "ssm_conv1d.weight");
        if (C.gdp) {
            C.want.insert("gdp_gamma");
            C.want.insert("gdp_silu_v");
            // the taps of the convolution, [channels][K] (the tap of the current token last, as ggml_ssm_conv has them): the group search takes the rows of its values
            dumps.gdp = { (int64_t) hp.ssm_n_group, (int64_t) hp.ssm_householder_count, (int64_t) (hp.ssm_d_inner / hp.ssm_n_group),
                          (int64_t) hp.ssm_n_group * hp.ssm_d_state * (1 + hp.ssm_householder_count) };
            const ggml_tensor * cw = tmap.at(C.prefix + "ssm_conv1d.weight");
            auto & geo = dumps.writer_conv["ssm_conv1d"];
            geo.K = cw->ne[0]; geo.channels = cw->ne[1];
            geo.taps.resize(size_t(geo.K * geo.channels));
            if (cw->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(cw, geo.taps.data(), 0, geo.taps.size() * sizeof(float));
            } else {
                const auto * traits = ggml_get_type_traits(cw->type);
                if (!traits || !traits->to_float) throw std::runtime_error("the convolution of the state has a type that does not widen to f32");
                const auto bytes = raw(cw);
                traits->to_float(bytes.data(), geo.taps.data(), (int64_t) geo.taps.size());
            }
        }
        // the tensors that write into the stream are pulled also to the distance the stream already has where they write: the one that closes the
        // attention (convolution) block to the distance it entered the layer with, the one that closes the feed-forward block (the routed and shared
        // experts as a group) to the distance the stream had after the attention block, which the capture takes from the graph
        auto has = [&](const char * w) { return std::find(present.begin(), present.end(), w) != present.end(); };
        sc.closes_attn = std::any_of(A->attention_writers.begin(), A->attention_writers.end(), [&](const auto & w) { return has(w.c_str()); });
        sc.closes_ffn = sd.group || std::any_of(A->feedforward_writers.begin(), A->feedforward_writers.end(), [&](const auto & w) { return has(w.c_str()); });
        C.fold_dense = kind == 1;
        C.fold_group = kind == 2;
        C.route_name = C.prefix + present.front() + ".weight";
        sc.local_fold = kind != 0;
        if (sc.local_fold) configure_fold(l, k, kind, dumps);
        C.mid = use_ref && !coadapt && !A->mid_nodes.empty() && sc.closes_ffn;
        // the attention writer takes back the distance of the base it writes onto, which the graph shows as its own node;
        // on a block start there is no such base (the earlier stream joins the mixed blocks and is not written onto)
        const bool block_start = bs > 0 && l % bs == 0;
        C.entry_required = false;
        C.entry = use_ref && !coadapt && !A->entry_node.empty() && sc.closes_attn;
        if (C.entry) C.entry_required = !block_start;
        // the stage waits for the residual observers it needs: without them the graph would stop at the last weight
        if (C.mid && !A->entry_node.empty()) C.want.insert("stream_mid");
        if (C.entry && C.entry_required) C.want.insert("stream_entry");
        // with hyper-connections the block is written into every stream with its own weight, taken from the quantized model: the weights of the
        // block that this stage closes come after its matmul in the graph, so the stage waits for them
        C.hcw = use_ref && !A->hc_weight_node.empty() && !A->mid_nodes.empty() && (sc.closes_attn || sc.closes_ffn);
        if (C.hcw) {
            C.mid = false; // the paired post-combination base supersedes the layer-entry/midpoint drift
            C.want.erase("stream_mid");
            C.want.insert(sc.closes_attn ? "hc_post_w.0" : "hc_post_w.1");
            C.want.insert(sc.closes_attn ? "hc_residual.0" : "hc_residual.1");
        }
        return sc;
    };
    // the vanilla run of the same capture: the bf16 tensors, the dumps of the reference into `ref`, paired with the quantized ones
    auto configure_reference = [&](const stage_capture & sc, size_t k, optiq_dumps & quantized, optiq_dumps & ref) {
        C.D = &ref; C.half = true;
        C.paired = A->stages[k].group ? nullptr : &quantized;   // groups use the vanilla routing/output, not an elementwise input delta
        C.paired_stream = &quantized;
        if (C.hcw) C.want.insert(sc.closes_attn ? "hc_block_out.0" : "hc_block_out.1");
    };
    // The first stage of layer L + 1 captured on the carry of layer L: the graph of the carry goes on through L + 1, which is still
    // on its bf16 weights, so its quantized run gives the inputs of that stage as its own capture would (the same stream, the
    // same kept block starts), and its vanilla run the vanilla ones (from the vanilla output of L itself rather than from the
    // carried stream minus its bf16 distance). Two decodes of a layer fewer. OPTIQ_FUSE=0: every stage captures for itself
    const bool fuse_carry = !(getenv("OPTIQ_FUSE") && !strcmp(getenv("OPTIQ_FUSE"), "0"));
    int fused_layer = -1;
    size_t fused_stage = 0;
    optiq_dumps fused_D, fused_Dv;
    for (int L = sweep_from; L <= to; ++L) {
        const auto t_layer = std::chrono::steady_clock::now();
        const bool ple_layer = is_ple_layer(L);
        const bool carried_only = L < from;                   // a layer below the sweep: its rows are saved, it is only carried
        cur_elapsed = 0; cur_normal = 0; cur_normal_known = true;
        if (quantize && !coadapt && L + 1 <= to && L + 1 >= from) {
            optiq_prefetch_layer(L + 1, (int) qtype);     // the next layer's while this one runs (the CPU is idle during captures)
        }
        C.layer = L;
        C.prefix = "blk." + std::to_string(L) + ".";
        if (retain.count(L) && (!loop_mode || L < loop_start || L >= loop_end)) {   // inside the core the kept streams come from its exit, not from the prelude
            kept[L] = stream_in;                                // empty at layer 0: the graph starts from the embeddings
            if (use_ref && !delta_in.values.empty()) kept_delta[L] = delta_in.clone();   // the block start keeps its distance too
        }
        C.visits = loop_mode && L >= loop_start && L < loop_end ? loop_count : 1;
        // a looped model: the core layers are run from the stream that enters the core (the output of the prelude, carried
        // as any layer) through every pass, in one decode; the prelude and the layers after the core are ordinary layers
        const bool in_core = loop_mode && L >= loop_start && L < loop_end;
        if (in_core && L == loop_start) snapshot_bytes = restore_bytes = install_bytes = 0;
        const int start = graph_start(L);
        const streams * enter = nullptr;   // the stream the graph of this layer starts from
        if (replay_prefix) {
            enter = nullptr;
        } else if (in_core) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start == L) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start > 0) {
            enter = &kept[start];
        }
        std::map<std::string, const streams *> blocks_in;      // the streams entering the block starts the graph of this layer injects:
        for (int j = 1; bs > 0 && j * bs < start; ++j) {        // those below the first layer it builds (inside the core: none, the core builds its own)
            blocks_in["optiq_blk" + std::to_string(j)] = &kept[j * bs];
        }
        std::map<std::string, const optiq_deltas *> blocks_delta;   // the distance of every block start that has one
        for (int j = 1; bs > 0 && j * bs < start; ++j) {
            const auto d = kept_delta.find(j * bs);
            if (d != kept_delta.end()) blocks_delta["optiq_blk" + std::to_string(j)] = &d->second;
        }
        const int stop = in_core ? loop_end - 1 : L;
        // Local loop reference: only the current physical layer is restored.
        // All other core layers keep their current weights in both replays.
        if (ctx_other) { llama_free(ctx_other); ctx_other = nullptr; }
        ctx_swapped = false;
        layer_ref.clear();
        layer_q.clear();
        new_ctx(start, stop);                                // bf16 widths, before installing this layer's saved rows
        // Save only the original core boundary, before installing any core rows.
        // The method rows of the core are pending until the entry to their layer.
        // The prelude and retained inputs are reconstructed from their carried distances.
        if (in_core && L == loop_start && use_ref && !coadapt && to >= loop_end-1) {
            C.stage = 0;
            C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe = false;
            C.mid = false; C.entry = false; C.entry_required = false; C.hcw = false;
            C.export_out = true; C.export_reference = false; C.export_size = chunks.size();
            C.export_streams.clear(); C.export_deltas.clear();
            C.export_streams["optiq_export_out"].resize(chunks.size());
            for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                if (j * bs > loop_start && retain.count(j * bs)) C.export_streams["optiq_export_blk" + std::to_string(j)].resize(chunks.size());
            }
            run_all(enter, nullptr, &blocks_in, false, &delta_in, 0, SIZE_MAX, &blocks_delta);
            C.export_out = false;
            LOG_INF("core: original exit and retained blocks captured before quantization\n");
        }
        // the saved rows of this layer (a layer below the sweep, a tensor of method rows): its weights from now on, the vanilla
        // tensor kept for the reference
        const bool saved_padded = !coadapt && install_pending(L, L, L, use_ref);
        if (saved_padded) {
            // The reference context has the original widths of L and the
            // current widths of every other layer, including earlier core layers.
            ctx_other = ctx; ctx = nullptr;
            new_ctx(start, stop);
        }
        streams check_v;                    // OPTIQ_CHECK: the vanilla output of the first batch before anything of the layer is swapped
        if (use_ref && !in_core && getenv("OPTIQ_CHECK")) {
            to_vanilla();
            run_all(enter, &check_v, &blocks_in, false, &delta_in, 0, 1, &blocks_delta);
            to_quant();
        }
        // the vanilla capture of the folded writer at stage writer_v_stage, taken in the vanilla decode of the stage before it
        optiq_dumps writer_v;
        size_t writer_v_stage = SIZE_MAX;
        for (size_t si = 0; !carried_only && si < A->stages.size(); ++si) {
            const optiq_stage & sd = A->stages[si];
            const int stage = (int) si + 1;
            const auto present = stage_weights(L, si);
            if (!stage_exists(L, si) || present.empty()) continue;
            const int kind = writer_kind(L, si, present, coadapt);
            if (coadapt && !kind) continue;
            C.stage = stage;
            std::atomic<int> stage_phase{0};
            optiq_progress stage_progress(optiq_log::scope(L, stage), present.front(), 3, true, "", 0, [&] {
                const char * phases[] = {"capture", "search", "install", "complete"};
                return phases[stage_phase.load()];
            });
            // the end of the previous stage: its dumps are freed; hand the allocator's leftovers back and say what the run holds
            optiq_mem::trim_heap();
            if (optiq_log::full()) LOG_INF("layer %d stage %d: %s\n", L, stage, optiq_mem::report().c_str());
            optiq_dumps D;
            const stage_capture sc = configure_capture(L, si, kind, D);
            const bool closes_attn = sc.closes_attn, local_fold = sc.local_fold;
            auto has = [&](const char * w) { return std::find(present.begin(), present.end(), w) != present.end(); };
            // its capture rode on the carry of the layer before: the quantized and the vanilla dumps are made
            const bool fused = fused_layer == L && fused_stage == si && !coadapt;
            // the same nodes on the vanilla stream: the layer on its bf16 weights (the stages before this one swapped back), from the carried
            // stream minus its distance from the vanilla one. At layer 0 before any swap the two are one run, and the reference is the capture
            optiq_dumps Dv;
            const auto t0 = std::chrono::steady_clock::now();
            if (coadapt && next_layer >= 0 && (next_layer != L || next_stage != int(si)))
                throw std::logic_error("next writer capture does not match stage schedule");
            const bool reuse = coadapt && next_layer == L && next_stage == int(si);
            if (reuse) {
                D = std::move(next_capture);
                next_capture = optiq_dumps{};
                C.measured_loss = next_loss;
                C.measured_drift.reset();
                next_layer = next_stage = -1;
            } else if (fused) {
                D = std::move(fused_D);
                fused_D = optiq_dumps{};
                fused_layer = -1;
            } else {
                if (coadapt) { C.measure_exit=true; C.measured_loss=0; C.measured_drift=std::make_shared<optiq_buffer<uint16_t>>(); }
                run_all(enter, nullptr, &blocks_in);
            }
            const double baseline_loss=C.measured_loss;
            if (coadapt) {
                C.measure_exit=false; if (!reuse) D.exit_drift=std::move(C.measured_drift);
                if (!std::isfinite(baseline_loss))
                    throw std::runtime_error("non-finite coadaptation baseline or BF16 exit drift at layer " +
                        std::to_string(L) + " stage " + std::to_string(stage));
                for (const auto & w:present) { const auto name=C.prefix+w+".weight"; D.current_rows[name]=raw(tmap.at(name)); }
            }
            if (C.fold_group) D.folded_tokens=chunks.size()*seq_tokens;
            for (const auto & consumer : A->normalized_outputs) {
                const std::string name = C.prefix + consumer.projection + ".weight";
                const auto dump = D.mem.find(name);
                const auto weight = tmap.find(name);
                if (dump == D.mem.end() || weight == tmap.end()) continue;
                int64_t head = hp.n_embd_head_v(L);
                if (!consumer.norm.empty()) {
                    const auto norm = tmap.find(C.prefix + consumer.norm + ".weight");
                    if (norm == tmap.end()) continue;            // optional norm absent in this layer
                    head = norm->second->ne[0];
                }
                auto geometry = optiq_normalized_geometry(consumer.layout, weight->second->ne[1], head,
                    hp.n_head(L), hp.n_head_kv(L), consumer.epsilon >= 0 ? consumer.epsilon : hp.f_norm_rms_eps);
                if (geometry.head) D.pull[name] = std::move(geometry);
            }
            if (use_ref && !coadapt && !(enter == nullptr && layer_q.empty())) {
                if (fused) {
                    // taken in the vanilla run of the carry of the layer before, on the bf16 weights of this one
                    Dv = std::move(fused_Dv);
                    fused_Dv = optiq_dumps{};
                } else if (local_fold && writer_v_stage == si) {
                    // taken in the vanilla decode of the stage before: the layer was on its bf16 weights there as it would be here
                    Dv = std::move(writer_v);
                    writer_v = optiq_dumps{};
                    writer_v_stage = SIZE_MAX;
                } else {
                    // the next stage of the layer is a folded writer: its vanilla inputs come from this decode
                    capture next_side;
                    struct side_reset { ~side_reset() { side = nullptr; } } side_guard;
                    const size_t next = si + 1;
                    int next_kind = 0;
                    if (!local_fold && next < A->stages.size() && stage_exists(L, next)) {
                        const auto names = stage_weights(L, next);
                        if (!names.empty()) next_kind = writer_kind(L, next, names, false);
                    }
                    if (next_kind) {
                        writer_v = optiq_dumps{};
                        configure_side(next_side, L, next, next_kind, writer_v);
                    }
                    to_vanilla();
                    configure_reference(sc, si, D, Dv);
                    run_all(enter, nullptr, &blocks_in, false, &delta_in, 0, SIZE_MAX, &blocks_delta);
                    if (next_kind) writer_v_stage = next;
                    C.paired = nullptr;
                    C.paired_stream = nullptr;
                    C.half = false; C.D = &D;
                    to_quant();
                }
                if (C.fold_group) Dv.folded_tokens=chunks.size()*seq_tokens;
                if (C.fold_dense || C.fold_group) {
                    // the folded vanilla dumps become their distance from the folded Q ones: the summed inputs (the dense
                    // writer; the experts of a group keep their own vanilla routing) and the base of the last visit
                    std::set<optiq_dump *> converted;
                    for (auto & kv : Dv.mem) {
                        auto & v = *kv.second;
                        if (C.fold_group && kv.first != "stream_mid" && kv.first != "stream_entry") continue;
                        if (!converted.insert(&v).second) continue;
                        auto q = D.mem.find(kv.first);
                        if (q == D.mem.end() || v.C <= 0 || q->second->C < v.C ||
                            v.X.size() % v.C || q->second->X.size() % q->second->C ||
                            v.X.size() / v.C != q->second->X.size() / q->second->C)
                            throw std::runtime_error("invalid folded Q reference: " + kv.first);
                        optiq_buffer<float> sums = std::move(v.X);
                        v.delta_only = true;
                        optiq_reference::append(v, q->second.get(), sums.data(), 0, sums.size(), sums.size(),
                            [](size_t count, auto && fn) { par_range(count, fn); });
                    }
                }
                if (closes_attn && !delta_in.values.empty() && !in_core) {   // inside a looped core the attention takes back the distance of its own base (stream_entry) at the last visit
                    // Share the carried distance with the stage; sequence order already matches the dumps.
                    auto dd = std::make_shared<optiq_dump>();
                    dd->half = true;
                    dd->C = (int64_t) (delta_in.sequence_size / (size_t) seq_len);
                    dd->ne1 = (int64_t) (delta_in.values.size() / (size_t) dd->C);
                    dd->Xh = delta_in.values;
                    Dv.mem["stream_drift"] = dd;
                }
            }
            C.fold_dense = false; C.fold_group = false;
            // the inputs of the weights go to the search in bf16 (OPTIQ_A16=0: fp32): their distance from the vanilla inputs was
            // taken in fp32 above, and what the rounding moves is the error of a tensor by 2^-9 of itself, far below the noise of the
            // sample (the kernels of the model read the inputs no finer). Half the memory, half the bus, half the resident inputs
            static const bool a16 = !(getenv("OPTIQ_A16") && !strcmp(getenv("OPTIQ_A16"), "0"));
            if (a16 && quantize) for (auto & kv : D.mem) {          // (the analysis mode writes the fp32 captures as they are)
                const size_t k = kv.first.size();
                if (kv.second && !kv.second->half && k > 7 && kv.first.compare(k - 7, 7, ".weight") == 0)
                    kv.second->compress([](size_t count, auto && fn) { par_range(count, fn); });
            }
            if (A->residual_scaled && hp.f_residual_scale != 0 && hp.f_residual_scale != 1) {
                for (const auto & w : present) {
                    if (sd.group || std::find(A->attention_writers.begin(), A->attention_writers.end(), w) != A->attention_writers.end() ||
                        std::find(A->feedforward_writers.begin(), A->feedforward_writers.end(), w) != A->feedforward_writers.end())
                        D.writer_gain[C.prefix + w + ".weight"] = hp.f_residual_scale;
                }
            }
            // a writer behind a causal convolution with a residual tap: the taps of every channel of the layer (a preserved native tensor)
            for (const auto & wc : A->writer_conv) {
                if (!has(wc.first.c_str())) continue;
                const auto t = tmap.find(C.prefix + wc.second + ".weight");
                if (t == tmap.end() || t->second->ne[0] <= 0 || t->second->ne[1] <= 0 ||
                    t->second->ne[2] != 1 || t->second->ne[3] != 1 || !ggml_is_contiguous(t->second))
                    throw std::runtime_error("invalid convolution geometry: " + C.prefix + wc.second);
                const auto * traits = ggml_get_type_traits(t->second->type);
                if (t->second->type != GGML_TYPE_F32 && (!traits->to_float || ggml_blck_size(t->second->type) != 1))
                    throw std::runtime_error("unsupported convolution tap type: " + C.prefix + wc.second);
                const int64_t K = t->second->ne[0], Cn = t->second->ne[1];
                optiq_buffer<float> src((size_t) (K * Cn));
                if (t->second->type == GGML_TYPE_F32) ggml_backend_tensor_get(t->second, src.data(), 0, src.size() * sizeof(float));
                else {
                    const auto bytes = raw(t->second);
                    traits->to_float(bytes.data(), src.data(), K * Cn);
                }
                for (float tap : src) if (!std::isfinite(tap)) throw std::runtime_error("nonfinite convolution tap");
                optiq_dumps::conv_geometry conv;
                conv.K = K; conv.channels = Cn;
                conv.taps.resize((size_t) (K * Cn));
                for (int64_t c = 0; c < Cn; ++c) for (int64_t k = 0; k < K; ++k) conv.taps[(size_t) c * K + k] = src[c * K + k];
                D.writer_conv[C.prefix + wc.first + ".weight"] = std::move(conv);
            }
            const auto t1 = std::chrono::steady_clock::now();
            stage_phase = 1;
            stage_progress.set(1); // capture complete; quantization follows
            stage_progress.stop(); // the tensor or group reports search progress
            C.only.clear();
            C.want.clear();
            C.want_moe = false;
            C.direct.clear();
            C.mid = false;
            C.entry = false;
            C.hcw = false;
            if (!quantize) {
                const std::string sdir = dir + "/L" + std::to_string(L) + ".s" + std::to_string(stage);
                std::filesystem::remove_all(sdir);
                std::filesystem::create_directories(sdir);
                save_dumps(D, sdir);
                LOG_INF("layer %d stage %d: captured in %.1f s, dumps in %s\n", L, stage, std::chrono::duration<double>(t1 - t0).count(), sdir.c_str());
                {
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    cur_elapsed += took;
                    if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false;
                    if (!ple_layer) { stage_sum[si] += took; ++stage_count[si]; }
                    ++stages_done;
                }
                stage_progress.finish();
                continue;
            }
            std::map<std::string, optiq_buffer<uint8_t>> q;
            D.consume_group_inputs = Dv.consume_group_inputs = true;
            if (optiq_run_stage_buffered(L, stage, device, D, &q, coadapt ? std::string() : out, (int) qtype, coadapt ? &D : use_ref && !Dv.mem.empty() ? &Dv : nullptr) != 0) {
                LOG_ERR("layer %d stage %d failed\n", L, stage);
                return 1;
            }
            if (coadapt) {
                C.D=nullptr;
                // Verification is an output-only decode: no stale capture callbacks.
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe=false;
                C.mid=false; C.entry=false; C.entry_required=false; C.hcw=false;
                D.mem.clear(); Dv.mem.clear(); D.exit_drift.reset();
                for (auto it=q.begin(); it!=q.end();) {
                    // the search did not move a row of this tensor: nothing to try
                    const auto & cur = D.current_rows.at(it->first);
                    if (it->second.size() == cur.size() && (!it->second.size() || memcmp(it->second.data(), cur.data(), cur.size()) == 0)) it=q.erase(it);
                    else ++it;
                }
                if (q.empty()) { stage_progress.finish(); continue; }
                coadapt_trial trial;
                for (auto & kv : q) trial.add(tmap.at(kv.first), (ggml_type) optiq_type_of(kv.first),
                    D.current_rows.at(kv.first), kv.second, std::filesystem::path(out) / (kv.first + ".q"));
                trial.install();
                const auto next = next_writer(L, si);
                next_capture = optiq_dumps{};
                next_layer = next_stage = -1;
                C.measure_exit=true; C.measured_loss=0; C.measured_drift.reset();
                if (next.first >= 0) {
                    const int nk = writer_kind(next.first, next.second, stage_weights(next.first,next.second),true);
                    configure_fold(next.first, next.second, nk, next_capture);
                    C.measured_drift = std::make_shared<optiq_buffer<uint16_t>>();
                }
                run_all(enter,nullptr,&blocks_in);
                C.measure_exit=false;
                // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
                // Accept a candidate only if its summed squared distance from the
                // original core exit, over the same tokens and channels, is finite
                // and at most the distance of the current rows.
                // END mathematical exposition.
                const bool accept=std::isfinite(C.measured_loss) && C.measured_loss<=baseline_loss;
                if (accept && next.first >= 0) {
                    next_layer = next.first; next_stage = next.second; next_loss = C.measured_loss;
                    next_capture.exit_drift = std::move(C.measured_drift);
                } else { next_capture = optiq_dumps{}; C.measured_drift.reset(); }
                C.D=nullptr; C.layer=L; C.stage=stage; C.prefix="blk."+std::to_string(L)+".";
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe=false;
                C.fold_dense=false; C.fold_group=false;
                if (accept) trial.commit(out);
                LOG_INF("core coadapt L%d S%d: %.9g -> %.9g (%s)\n",L,stage,baseline_loss,C.measured_loss,accept?"accepted":"rejected");
                stage_progress.finish(); continue;
            }
            Dv.mem.clear();
            const auto t2 = std::chrono::steady_clock::now();
            stage_phase = 2;
            stage_progress.set(2); // search complete; install the quantized rows
            bool padded = false;
            for (const auto & w : present) {
                const std::string name = C.prefix + w + ".weight";
                const auto it = q.find(name);
                if (it != q.end()) {
                    const ggml_type tq = (ggml_type) optiq_type_of(name);
                    if (use_ref) {
                        if (!layer_ref.count(name)) layer_ref[name] = snapshot(tmap[name]);       // as the model file has it, before it is swapped

                        layer_q[name] = { tq, it->second };
                    }
                    padded = set_quant(tmap[name], tq, it->second) || padded;
                    done_tensors.push_back({ name, ggml_type_name(tq), "optiq" });
                }
            }
            if (padded) {
                // the graph reads the padded widths; the context of the bf16 widths is kept for the runs on the bf16 layer
                if (use_ref && !ctx_other) { ctx_other = ctx; ctx = nullptr; }
                new_ctx(start, stop);
            }
            optiq_log::write(stderr, optiq_log::scope(L, stage), optiq_log::tone::complete, "capture %7.1fs | search %7.1fs",
                    std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
            C.D = nullptr;
            {
                const double took = std::chrono::duration<double>(t2 - t0).count();
                cur_elapsed += took;
                if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false;
                if (!ple_layer) { stage_sum[si] += took; ++stage_count[si]; }
                ++stages_done;
            }
            stage_phase = 3;
            stage_progress.finish();
            bool known = false;
            const double remaining = estimate(L, (int) si, true, known);
            if (optiq_log::bars_enabled()) optiq_log::write(stderr, "OptiQ", optiq_log::tone::progress,
                    "%s | elapsed %s | ETA %s | layer %*d/%d | stages %*d/%d",
                    optiq_bar(stages_done, stages_total).c_str(),
                    optiq_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count()).c_str(),
                    optiq_duration(known ? remaining : -1, true).c_str(), int(std::to_string(to - from + 1).size()), L - from + 1, to - from + 1,
                    int(std::to_string(stages_total).size()), stages_done, stages_total);
        }
        if (in_core && L == loop_end - 1 && use_ref && quantize && !coadapt) {
            coadapt=true; L=loop_start-1; continue;
        }
        if (in_core && L == loop_end - 1) {
            if (to >= loop_end) {
                const auto t_exit = std::chrono::steady_clock::now();
                C.stage = 0;
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe = false;
                C.mid = false; C.entry = false; C.hcw = false;
                C.export_out = true; C.export_reference = use_ref; C.export_size = chunks.size();
                C.export_deltas.clear();
                if (use_ref) {
                    if (C.export_streams.empty()) throw std::runtime_error("missing original core boundary");
                    for (const auto & kv : C.export_streams) C.export_deltas.emplace(kv.first, optiq_deltas{});
                } else {
                    C.export_streams.clear();
                    C.export_streams["optiq_export_out"].resize(chunks.size());
                    for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                        if (j * bs > loop_start && retain.count(j * bs)) C.export_streams["optiq_export_blk" + std::to_string(j)].resize(chunks.size());
                    }
                }
                // One Q replay. The callback replaces each saved V sequence in place
                // and emits its BF16 Q-V distance. No final weight restoration.
                run_all(enter, nullptr, &blocks_in);
                C.export_out = false; C.export_reference = false;
                if (bs > 0 && loop_start > 0 && loop_start % bs == 0 && retain.count(loop_start)) {
                    kept[loop_start] = stream_in;
                    if (use_ref) kept_delta[loop_start] = delta_in.clone();
                }
                stream_in = std::move(C.export_streams.at("optiq_export_out"));
                if (use_ref) delta_in = std::move(C.export_deltas.at("optiq_export_out"));
                have_stream = true;
                for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                    if (j * bs <= loop_start || !retain.count(j * bs)) continue;
                    const std::string name = "optiq_export_blk" + std::to_string(j);
                    kept[j * bs] = std::move(C.export_streams.at(name));
                    if (use_ref) kept_delta[j * bs] = std::move(C.export_deltas.at(name));
                }
                C.export_streams.clear(); C.export_deltas.clear();
                ++core_exit_captures;
                LOG_INF("layer %d: core exit captured in %.1f s\n", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exit).count());
            }
            coadapt=false;
            next_capture = optiq_dumps{}; next_layer = next_stage = -1;
            C.export_streams.clear(); C.export_deltas.clear();
            LOG_INF("core replay cumulative weight traffic: snapshot D2H %.3f GiB, restore H2D %.3f GiB, reinstall H2D %.3f GiB\n", snapshot_bytes / double(1ull << 30), restore_bytes / double(1ull << 30), install_bytes / double(1ull << 30));
        }
        if (!replay_prefix && !in_core) {                       // replay modes reconstruct all auxiliary state from the prefix; inside a
            C.stage = 0;                                         // looped core the stream that enters the next stage is the prelude again
            const auto carry_start = std::chrono::steady_clock::now();
            // the first stage of layer L + 1 rides on this carry when the graph of the carry, run on through L + 1, is the graph
            // that stage would have: an ordinary layer of the sweep that starts at itself (no cache of an earlier layer), with no
            // saved rows to install on entry, and one context for this layer (no padded rows)
            const int next = L + 1;
            size_t next_si = SIZE_MAX;
            if (fuse_carry && quantize && !coadapt && next <= to && next >= from && !ctx_other && graph_start(next) == next &&
                !(loop_mode && next >= loop_start && next < loop_end)) {
                bool pending_rows = false;
                const std::string pfx = "blk." + std::to_string(next) + ".";
                for (const auto & kv : g_res.pending) pending_rows = pending_rows || kv.first.compare(0, pfx.size(), pfx) == 0;
                for (size_t k = 0; !pending_rows && next_si == SIZE_MAX && k < A->stages.size(); ++k)
                    if (stage_exists(next, k) && !stage_weights(next, k).empty()) next_si = k;
                if (pending_rows || (next_si != SIZE_MAX && writer_kind(next, next_si, stage_weights(next, next_si), false) != 0)) next_si = SIZE_MAX;
            }
            capture fused_q, fused_v;                             // the captures of that stage on the quantized and the vanilla carry
            struct side_reset { ~side_reset() { side = nullptr; } } fused_guard;
            const bool fusing = next_si != SIZE_MAX;
            if (fusing) {
                new_ctx(start, next);                             // the graph of the carry goes on through layer L + 1
                fused_D = optiq_dumps{}; fused_Dv = optiq_dumps{};
                for (capture * s : { &fused_q, &fused_v }) {
                    *s = capture{};
                    s->n_phys = C.n_phys; s->loop_start = C.loop_start; s->loop_end = C.loop_end; s->n_batches = C.n_batches;
                    side = s;
                    side_swap swap;
                    const stage_capture fc = configure_capture(next, next_si, 0, fused_D);
                    C.stage = (int) next_si + 1;
                    if (s == &fused_v) configure_reference(fc, next_si, fused_D, fused_Dv);
                }
                side = nullptr;
                LOG_INF("layer %d: the carry captures stage %zu of layer %d\n", L, next_si + 1, next);
            }
            if (use_ref) {
                // The carry with the reference: over a group of batches the quantized layer, then the bf16 layer from the vanilla stream, and the new
                // distance from the two outputs; replace the group's old distance in place and release its input. Only one group's vanilla
                // output and one contiguous bf16 distance are held. The group is what the memory allows
                const size_t nb = (chunks.size() + par - 1) / par;
                streams v_out;
                size_t group = 1;
                std::vector<optiq_drift::sample> rel;           // token diagnostics; first positions are retained and labelled by sequence offset
                for (size_t gb = 0; gb < nb;) {
                    const size_t ge = std::min(nb, gb + group);
                    side = fusing ? &fused_q : nullptr;
                    run_all(enter, &stream_out, &blocks_in, false, nullptr, gb, ge);
                    to_vanilla();
                    side = fusing ? &fused_v : nullptr;
                    run_all(enter, &v_out, &blocks_in, false, &delta_in, gb, ge, &blocks_delta);
                    side = nullptr;
                    to_quant();
                    const size_t c_lo = gb * par, c_hi = std::min(chunks.size(), ge * par);
                    size_t bytes = 0;
                    for (size_t i = c_lo; i < c_hi; ++i) {
                        const size_t sz = stream_out[i].size();
                        if (v_out[i].size() != sz) throw std::runtime_error("the vanilla layer and the quantized one gave outputs of different sizes");
                        bytes += sz * sizeof(float);
                        if (gb == 0 && i < c_lo + par && !check_v.empty()) {      // OPTIQ_CHECK: the bf16 layer after the swaps is the bf16 layer before them
                            const float * a = check_v[i].data(), * b = v_out[i].data();
                            double worst = 0, scale = 0;
                            for (size_t j = 0; j < sz; ++j) { worst = std::max(worst, (double) std::fabs(a[j] - b[j])); scale = std::max(scale, (double) std::fabs(a[j])); }
                            LOG_INF("OPTIQ_CHECK layer %d sequence %zu: vanilla output before and after the swaps differ by at most %.3e (largest |x| %.3e)\n", L, i, worst, scale);
                        }
                        // This group's vanilla run has consumed its old distance; replace it in place.
                        delta_in.prepare(chunks.size(), sz);
                        uint16_t * d = delta_in.sequence(i);
                        const float * qo = stream_out[i].data(), * vo = v_out[i].data();
                        // the next layer reads a token through its RMS norm: what counts is the distance of a token relative to its own size
                        const size_t width = sz / (size_t) seq_len;
                        const size_t base = rel.size();
                        rel.resize(base + (size_t) seq_len);
                        par_range((size_t) seq_len, [&](size_t b, size_t e) {
                            for (size_t t = b; t < e; ++t) {
                                double sd = 0, sx = 0, sq = 0, dot = 0;
                                for (size_t j = t * width; j < (t + 1) * width; ++j) {
                                    const float diff = qo[j] - vo[j];
                                    d[j] = float_to_bf16(diff);
                                    sd += (double) diff * diff; sx += (double) vo[j] * vo[j];
                                    sq += (double) qo[j] * qo[j]; dot += (double) vo[j] * diff;
                                }
                                rel[base + t] = optiq_drift::measure(sd, sx, sq, dot, width, hp.f_norm_rms_eps);
                            }
                        }, 64);
                        delta_in.ready_sequences = std::max(delta_in.ready_sequences, i + 1);
                        v_out[i].clear();
                        if (enter == &stream_in) stream_in[i].clear();
                    }
                    const size_t per_batch = std::max<size_t>(1, bytes / (ge - gb));
                    gb = ge;
                    const size_t avail = optiq_mem::available(), keep = optiq_mem::reserve();
                    group = std::max<size_t>(1, ((avail > keep ? avail - keep : 0) / 4) / (2 * per_batch));      // two outputs are held for a group
                }
                const auto all = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.relative; });
                const auto normalized = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.normalized; });
                const auto radial = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return std::fabs(x.radial); });
                const auto radial_signed = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.radial; });
                const auto perpendicular = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.perpendicular; });
                optiq_log::write(stderr, optiq_log::scope(L) + " drift", optiq_log::tone::complete,
                    "%-21s %12s %14s\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "First token | p50 %12.5g | p95 %12.5g | max %12.5g | share of top 0.1%% %6.2f%%\n"
                    "Signed radial | mean %12.5g | median %12.5g",
                    "Metric", "p99.9 all", "p99.9 non-BOS",
                    "Stream", all.all999, all.nonfirst999,
                    "Unit-gamma RMS", normalized.all999, normalized.nonfirst999,
                    "  |Radial|", radial.all999, radial.nonfirst999,
                    "  Perpendicular", perpendicular.all999, perpendicular.nonfirst999,
                    all.first50, all.first95, all.firstmax, 100 * optiq_drift::tail_share(all),
                    radial_signed.mean, radial_signed.all50);
                const std::string stats_path = out + "/L" + std::to_string(L) + ".drift.json";
                std::ofstream stats(stats_path);
                if (!stats) throw std::runtime_error("cannot write drift statistics: " + stats_path);
                stats << std::setprecision(9) << "{\"layer\":" << L << ",\"sequence_length\":" << seq_len
                      << ",\"rms_epsilon\":" << hp.f_norm_rms_eps << ",\"normalization\":\"unit_gamma_full_stream_RMS\",\"relative\":";
                optiq_drift::write(stats, all); stats << ",\"normalized\":"; optiq_drift::write(stats, normalized);
                stats << ",\"radial_absolute\":"; optiq_drift::write(stats, radial);
                stats << ",\"radial_signed\":"; optiq_drift::write(stats, radial_signed);
                stats << ",\"perpendicular\":"; optiq_drift::write(stats, perpendicular); stats << "}\n";
                stats.close();
                if (!stats) throw std::runtime_error("cannot finish drift statistics: " + stats_path);
            } else {
                side = fusing ? &fused_q : nullptr;
                run_all(enter, &stream_out, &blocks_in, enter == &stream_in);
                side = nullptr;
            }
            if (fusing) { fused_layer = next; fused_stage = next_si; }
            const double carried = std::chrono::duration<double>(std::chrono::steady_clock::now() - carry_start).count();
            cur_elapsed += carried;
            if (carry_count) cur_normal += carry_sum / carry_count; else cur_normal_known = false;
            if (!ple_layer) { carry_sum += carried; ++carry_count; }
            stream_in = std::move(stream_out);
            have_stream = true;
        }
        for (auto it = kept.begin(); it != kept.end();) {
            if (last_use.at(it->first) <= L && !(in_core && L < loop_end-1 && last_use.at(it->first) >= loop_start)) { kept_delta.erase(it->first); it = kept.erase(it); }
            else ++it;
        }
        layer_ref.clear();
        layer_q.clear();
        for (const auto & base : A->preserve_weights) {
            std::string name = C.prefix + base + ".weight";
            auto tensor = tmap.find(name);
            if (tensor == tmap.end()) { name = C.prefix + base; tensor = tmap.find(name); }
            if (tensor != tmap.end() && !rows_types.count(name)) done_tensors.push_back({name, ggml_type_name(tensor->second->type), "keep"});
        }
        save_recipe(L);
        optiq_mem::shed();
        if (optiq_log::full()) LOG_INF("layer %d: %s\n", L, optiq_mem::report().c_str());
        optiq_log::write(stderr, optiq_log::scope(L), optiq_log::tone::complete, "layer complete | %.1fs",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count());
        if (carried_only) continue;
        if (ple_layer && cur_normal_known && cur_normal > 0) { ple_scale_sum += cur_elapsed / cur_normal; ++ple_seen; }
        bool layer_eta_known = false;
        const double layer_eta = estimate(L, (int) A->stages.size() - 1, false, layer_eta_known);
        if (optiq_log::bars_enabled()) optiq_log::write(stderr, "OptiQ", optiq_log::tone::complete,
                "%s | elapsed %s | ETA %s | layers %*d/%d | stages %*d/%d%s",
                optiq_bar(L - from + 1, to - from + 1, L == to).c_str(),
                optiq_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count()).c_str(),
                optiq_duration(layer_eta_known ? layer_eta : -1, true).c_str(), int(std::to_string(to - from + 1).size()), L - from + 1, to - from + 1,
                int(std::to_string(stages_total).size()), stages_done, stages_total,
                layer_eta_known && !ple_seen && ple_pending(L) ? " (a PLE layer still to come is counted at 4x)" : "");
    }
    save_recipe(to);
    LOG_INF("recipe of the run: %s/optiq.yaml\n", out.c_str());
    return 0;
}

int main(int argc, char ** argv) {
    if (optiq_print_licenses(argc, argv)) {
        return 0;
    }
    int result = 1;
    try { result = main_impl(argc, argv); }
    catch (const std::exception & e) { LOG_ERR("optiq-layer: %s\n", e.what()); }
    catch (...) { LOG_ERR("optiq-layer: unknown failure\n"); }
    optiq_prefetch_clear();
    llama_backend_free();
    return result;
}
