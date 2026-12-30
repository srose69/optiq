// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// What the files of optiq-layer share: the carried streams and their distances, the state of a capture, the residency of the layers on the devices,
// the trial of a co-adaptation, the options of the run. The files: capture.cpp (the state of a capture), dump.cpp (a node of the graph into a dump),
// observer.cpp (the callback of the graph), residency.cpp (the layers on the devices and the quantized rows of a tensor), options.cpp (the command line
// and the recipe), samples.cpp (the sample set), sweep.cpp (the layers, one after the other), main.cpp.

#pragma once

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../stage/util/optiq-env.h"
#include "optiq-stage.h"
#include "imatrix-loader.h"
#include "util/optiq-progress.h"
#include "capture/optiq-capture.h"
#include "capture/optiq-capture-layout.h"
#include "capture/optiq-reference.h"
#include "capture/optiq-drift.h"
#include "geometry/optiq-pull-geometry.h"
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
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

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
    size_t group_batches = 0;      // a capture made by groups of batches: the decodes of a group, which the rows kept only for the group are reserved for; 0: the whole capture
    bool compress_groups = false;  // ... and the float rows of the inputs of the weights are compressed to bf16 when their group is done (so only the group's are held)
    double t_dump = 0;             // seconds spent in the observer copying dumps (profile)
    std::string error;
};

extern capture C;

// A second capture of the same decode, with its own state and dumps: the vanilla inputs of the folded writer that follows a
// stage of the layer, taken in the vanilla decode of that stage (both see the layer on its bf16 weights, from the vanilla
// stream), so the writer needs no vanilla decode of its own. The injection of the streams, the carried output and the exit
// of the core belong to the primary capture alone. While a side_swap lives, C is the side capture.
extern capture * side;
struct side_swap {
    side_swap() { std::swap(C, *side); }
    ~side_swap() { std::swap(C, *side); }
    side_swap(const side_swap &) = delete;
    side_swap & operator=(const side_swap &) = delete;
};

extern const optiq_arch * A;          // the architecture of the loaded model (its stages and graph nodes)

bool stage_done();
bool captures_done();
void check_batch();
optiq_buffer<uint8_t> raw(const ggml_tensor * t);
int tensor_device(const ggml_tensor * t);
void save_dumps(const optiq_dumps & D, const std::string & dir);

// A snapshot of a whole tensor of the graph: on a GPU it is copied on the device and the graph goes on while it reaches the
// host; in host memory it is read as it is
template<class Write> static void snapshot_tensor(const ggml_tensor * t, Write && write) {
    const size_t bytes = ggml_nbytes(t);
    const int device = tensor_device(t);
    if (device >= 0) C.writer->snapshot_device(t->data, device, bytes, std::forward<Write>(write));
    else C.writer->snapshot(bytes, [&](void * dst) { ggml_backend_tensor_get(t, dst, 0, bytes); }, std::forward<Write>(write));
}

void dump_node(const std::string & key, const ggml_tensor * a, bool half = false, int64_t g2 = 1, int64_t g3 = 1, int64_t token_stride = 0, int64_t width = 0);
void fold_route(int visit, const std::string & name);
void dump_ids(const std::string & key, const ggml_tensor * ids);
bool cb_eval(ggml_tensor * t, bool ask, void *);

// the tensor as it is with rows of `type`, padded to whole blocks (the shape the quantized rows of a tensor have)
void quant_shape(ggml_tensor & t, ggml_type type);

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
extern optiq_residency g_res;
extern optiq_progress * g_outer_progress;  // the one bar of a capture made by groups of batches (null: every run of batches has its own)

// True when the graph has to be rebuilt for the new width or backend placement. For `reinstall`, the
// rows are the ones the tensor got last (the way back from the vanilla tensor), a quant room that holds them is only pointed at
bool set_quant(ggml_tensor * t, ggml_type type, const optiq_buffer<uint8_t> & q, bool reinstall = false);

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
#ifdef _WIN32
        FILE * f = _wfopen(path.c_str(), L"wb");
        if (!f) throw std::system_error(errno, std::generic_category(), path.string());
        const bool ok = fwrite(rows.data(), 1, rows.size(), f) == rows.size() &&
                        fflush(f) == 0 && _commit(_fileno(f)) == 0;
#else
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) throw std::system_error(errno, std::generic_category(), path.string());
        const bool ok = fwrite(rows.data(), 1, rows.size(), f) == rows.size() &&
                        fflush(f) == 0 && fsync(fileno(f)) == 0;
#endif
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
#ifdef _WIN32
        static std::atomic<uint64_t> seq{0};
        const int pid = _getpid();
        std::filesystem::path created;
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto candidate = std::filesystem::path(out) / (".coadapt-" + std::to_string(pid) + "-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) { created = candidate; break; }
            if (ec) throw std::system_error(ec, candidate.string());
        }
        if (created.empty()) throw std::runtime_error("create coadaptation staging directory failed");
        dir = std::move(created);
#else
        auto pattern = (std::filesystem::path(out) / ".coadapt-XXXXXX").string();
        if (!mkdtemp(pattern.data())) throw std::system_error(errno, std::generic_category(), pattern);
        try { dir = pattern; }
        catch (...) { rmdir(pattern.c_str()); throw; }
#endif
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

// the command line: what a run was asked for (a negative return of parse_options: go on, otherwise the exit code)
struct options {
    int from = 0, to = -1, n_seqs = 0, n_chunks = 100, seed = 1, device = -1, par = 4;   // device -1: all devices
    bool quantize = true;
    bool vanilla_ref = true;       // fit every tensor also to the bf16 tensor on the stream the bf16 model would have (--ol-no-vanilla: as before)
    std::string dir = "/dev/shm/ol", out = "rows", qtype_name = "q4_K", recipe_path, load_rows, imatrix_file;
    std::vector<char *> args;      // what is left for the common parser of llama
    ggml_type qtype = GGML_TYPE_Q4_K;
    std::map<std::string, int> recipe_types;
    std::set<std::string> recipe_skip;
    std::map<std::string, int> rows_types;                  // method: rows, the rows come from --ol-load-rows as they are
};
int parse_options(int argc, char ** argv, options & o);
bool searchable(int t);        // the types the search does: K, legacy, IQ, MXFP4 and ternary blocks

// the sample set: sequences cut from random permutations of the vocabulary, then chunks of the text of the prompt
std::vector<std::vector<llama_token>> make_chunks(const llama_vocab * vocab, const common_params & params, int per, int seed, int & n_seqs, int n_chunks);

// the layers on the devices: the GPUs, the tensors of every layer and the tensors that may get quantized rows (0: done, otherwise the exit code)
int setup_residency(llama_model * model, const std::map<std::string, ggml_tensor *> & tmap, const std::map<std::string, int> & rows_types, const std::string & out);

int layer_main(int argc, char ** argv);
