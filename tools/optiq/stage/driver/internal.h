// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// What the files of the stage driver share: the types of the tensors, dumps, inputs and results, the settings of the run and the functions that cross the files.
// The files: config.cpp (settings and the type map), weights.cpp (the weights of the model files), dumps.cpp (the inputs of a stage), prefetch.cpp (what is made
// ahead), drift.cpp (the vanilla reference and the pull of the writers), quantize.cpp (starts of ggml, the ternary start, the output rows), slice.cpp (one slice
// on the devices), plain.cpp / group.cpp / gdp.cpp (the stages), stage.cpp (one stage of a layer and the tool).

#pragma once

#include "ggml.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "imatrix-loader.h"
#include "../optiq-engine.h"
#include "../../arch/arch.h"
#include "../util/optiq-env.h"
#include "../format/optiq-fmt.h"
#include "../optiq-stage.h"
#include "../util/optiq-progress.h"
#include "../geometry/optiq-residual.h"
#include "../geometry/optiq-conv-fold.h"
#include "../capture/optiq-reference.h"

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
#ifndef _WIN32
#include <unistd.h>
#endif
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

extern std::vector<std::string> g_models;
extern int g_seq_len;
extern int g_block_size;
extern int g_device;
extern const common_imatrix * g_imatrix;       // the importance matrix of the calibration text (config.cpp)
extern const optiq_arch * g_arch;              // the architecture of the model: its stages and graph nodes
extern float g_relu_clamp;
extern int g_qtype;                           // the quantization type of the tensors the recipe does not name
extern const optiq_dumps * g_current;         // the dumps of the stage being run (the current rows are the expansion point of a co-adaptation trial)
extern const optiq_dumps * g_ref;             // the vanilla reference of the stage being run (null without)

// config.cpp
bool must_have(const std::string & name);
int type_for(const std::string & name);
bool wanted(const std::string & name);
int oq_type_of(int ggml_type);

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

// weights.cpp
struct weight_location { std::string path; size_t offset = 0; ggml_type type = GGML_TYPE_F32; int64_t ne[4] = { 1, 1, 1, 1 }; };
bool read_par(const std::string & path, size_t off, void * dst, size_t n);        // pread of a whole range on all threads
const weight_location * locate_weight(const std::string & name);
bool load_weight(const std::string & name, wtensor & w);

// dumps.cpp
using dumpf = optiq_dump;
void pad_dump(optiq_dump & d, int64_t n);
std::shared_ptr<dumpf> get_dump(optiq_dumps & D, const std::string & name);

// prefetch.cpp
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
void put_tensor(const std::string & name, std::shared_ptr<prepared> p);
std::shared_ptr<prepared> take_tensor(const std::string & name);

// quantize.cpp: where the quantized rows go: memory for the caller, files when asked
struct sink {
    std::map<std::string, optiq_buffer<uint8_t>> * mem = nullptr;
    std::string dir;
};
struct result {
    optiq_buffer<uint8_t> blocks;
    optiq_report rep{};
    std::vector<float> row_dmax;
};

void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, optiq_buffer<uint8_t> & out, int qt);
void dequant(const uint8_t * q, int64_t nrow, int64_t n, optiq_buffer<float> & out, int qt);
void write_file(const std::string & path, const void * p, size_t n);
void emit(sink & k, const std::string & name, optiq_buffer<uint8_t> && q);

// drift.cpp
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

std::shared_ptr<optiq_dump> ref_find(const std::string & name);
std::shared_ptr<optiq_dump> ref_dump(const std::string & name, int64_t width);
std::shared_ptr<const optiq_buffer<uint16_t>> make_delta(const optiq_dump & dq, const std::string & name);
std::shared_ptr<const optiq_buffer<uint16_t>> drift_mid(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name);
void require_finite_exit_drift(const optiq_buffer<uint16_t> & drift);
std::shared_ptr<const optiq_buffer<uint16_t>> writer_units(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                           const optiq_dumps & D, const std::string & name, int64_t R, int64_t T);
std::shared_ptr<const optiq_buffer<uint16_t>> make_drift(const optiq_dumps & D, const std::string & name, int64_t R, int64_t T);
std::shared_ptr<const optiq_buffer<uint8_t>> first_tokens(int64_t T, const std::vector<int64_t> * rows = nullptr, int sequence_length = 0);

// slice.cpp
// the activations of a slice and their diagonal second moment; id names them to the engine (equal id: equal inputs)
struct inputs {
    std::shared_ptr<const optiq_buffer<float>> A;
    std::shared_ptr<const optiq_buffer<uint16_t>> A16;  // or the same in bf16 (A null), as the capture keeps it
    std::shared_ptr<const optiq_buffer<uint16_t>> Ad;   // A minus the same input on the vanilla stream, bf16 (null: no reference)
    std::shared_ptr<const optiq_buffer<uint8_t>> first;  // 1 on the first token of a sequence, never pulled (null: not known)
    std::shared_ptr<const optiq_buffer<uint16_t>> S;    // the distance of the stream where the tensor writes into it, [T][R] bf16 (null: none)
    std::shared_ptr<const optiq_buffer<uint16_t>> U;    // the offset of the pull of the co-fit with the router (router.cpp), [T][R] bf16, added after the clip (null: none)
    std::vector<float> m2;
    int64_t T = 0;
    uint64_t id = 0;
    int pull_head = 0;
    float pull_rms_eps = 0;
    std::vector<uint8_t> pull_groups;
};

// Slice starts: imatrix weights from the inputs and precomputed plain rows.
// IQ searches use only the imatrix start; other formats compare both.
struct starts_t {
    const uint8_t * plain = nullptr;      // the plain quantization of the rows (prepared ahead)
    optiq_buffer<uint8_t> s_mse;
    const uint8_t * mse() const { return s_mse.empty() ? plain : s_mse.data(); }
};

double median_peak(std::vector<float> & peaks);
std::vector<float> diag_m2(const float * A, int64_t T, int n, const optiq_activation_source * source = nullptr, const uint16_t * A16 = nullptr);
std::vector<int> devices_for(int device);
std::shared_ptr<inputs> make_inputs(std::shared_ptr<const optiq_buffer<float>> A, int n);
std::shared_ptr<inputs> make_inputs16(std::shared_ptr<const optiq_buffer<uint16_t>> A16, int n);
std::shared_ptr<inputs> dump_inputs(const std::shared_ptr<dumpf> & d, int n);
std::vector<float> imatrix_columns(const std::string & name, int64_t expert, int64_t width, int n);
starts_t make_starts(const std::string & name, int64_t expert, int64_t width, const float * x, int64_t R, int n, inputs & in,
                     const uint8_t * plain, int qt);
void merge_report(optiq_report & tot, const optiq_report & r);
bool is_iquant(int qt);
bool run_slice(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, int device, int qt,
               const optiq_factor * factor = nullptr);
bool run_split(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, const std::vector<int> & devs, int qt,
               const optiq_factor * factor = nullptr);
std::string quality_counts(int64_t rows, int64_t broken, int64_t start_broken = -1);
std::string quality_metrics(double k2, double peak, double median);
void report(const std::string & name, const char * what, const optiq_report & r, double median, int64_t rows, double secs);

// router.cpp: the router that reads the stream after a writer (the matrix, with the norm weight and the gain of the writer folded in), the router fitted to its input
// (method fit) and the offsets of the pull of the writer for what the fitted router leaves (the co-fit)
std::string router_of_writer(const std::string & writer);
bool is_router_tensor(const std::string & name);
bool router_source_f32(const std::string & name);
bool router_matrix(const std::string & writer, const optiq_dumps & D, int64_t R, std::vector<float> & Rt, int & Ne);
bool router_metric(const std::vector<float> & Rt, int64_t R, int Ne, std::vector<float> & Minv);
std::shared_ptr<const optiq_buffer<uint16_t>> router_offsets(const inputs & in, const wtensor & w, const uint8_t * blocks, int qt, const std::vector<float> & Rt, int Ne,
                                                           const std::vector<float> & Minv, const std::shared_ptr<const optiq_buffer<uint16_t>> & S, int device,
                                                           const optiq_buffer<float> * drift = nullptr, const optiq_buffer<float> * left = nullptr);
struct router_fit_report {
    double before = 0, after = 0;                 // the router-visible energy, as the fit weighs the tokens
    double plain_before = 0, plain_after = 0;     // the same, every token alike
    int64_t tokens = 0, flips_before = 0, flips_after = 0;    // the tokens, and those whose top-K set of experts is not the vanilla one, as the router is and fitted
    int top = 0;                                  // K (0: not counted)
};
bool router_fit(const wtensor & w, const inputs & in, int n, int K, int device, optiq_buffer<float> & dW, router_fit_report & rep,
                optiq_buffer<float> * drift = nullptr, optiq_buffer<float> * left = nullptr);

// the stages
int run_plain_stage(const std::vector<std::string> & bases, const std::string & L, const std::vector<int> & devs, optiq_dumps & D, sink & out);
int run_group_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out);
int run_gdp_value_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out);
