// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// layer-wise quantization sweep with a carried residual stream, llama's own quantizers
//
// usage: llama-layer-sweep -m model-bf16.gguf -f text.txt -c 512 -ngl 99 --gbfit 14 --ls-out sweep
//
//   --gbfit G   fit the picks to G GiB for the tensors of the layers swept: the size price (lambda) is found by itself,
//               layer by layer, from the curves of error against size; the log says what G is in bits per weight
//   (without --gbfit the price is given: --ls-lambda-a 3e-5 --ls-lambda-b 1.5e-5)
//   --ls-from / --ls-to   the layers (default: all), --ls-chunks the text (8 chunks of -c tokens), --ls-imat an imatrix,
//   --ls-refine the passes of the joint refinement (2); --ls-help prints this
//
// For registry architectures whose inter-layer state is a carried stream, the boundary nodes, the
// staged tensors and the stream width come from tools/optiq/arch. Block-input and prefix-replay architectures are rejected.
//
// needs the QS_START / QS_STOP cut in the graph (src/models/optiq-cut.h): only the layers from QS_START to QS_STOP are built and
// the stream that enters the first built layer is written over the inject node of the architecture by the eval callback
//
// three streams go through the model layer by layer:
//   ref  bf16 all along
//   A    picks made with the size price lambda_a
//   B    picks made with lambda_b (a lower price favours accuracy over size)
// for every layer and every tensor of it:
//   the stream entering the layer runs through the layer with that tensor quantized (the rest stays bf16)
//   and is compared with the same input through the bf16 layer, so the error is the one this tensor adds
//   on top of the drift the earlier layers already built up
// every type of the ladder runs with the imatrix and without it and is scored on the whole ladder, plus the
// option to keep the tensor in bf16; the first choice per tensor is the minimum of d^2 + lambda * MiB with one
// lambda per stream, or an adaptive per-layer price with --gbfit (errors add in quadrature; a small tensor is cheap to keep
// precise and gets the bits by itself), d being the rms of the per token relative error per hc stream
// a background thread quantizes the candidates ahead (tensors and layers, the weights do not depend on the stream),
// the main thread scores them, several contexts run the chunks in parallel
// the picks of the layer are then applied together and refined on the real combined layer error: one tensor at
// a time moves one or two rungs with all the others in place, so a coarse producer that a precise consumer
// cleans up is found; then the stream moves on, the full model is never run
#include "arg.h"
#include "common.h"
#include "imatrix-loader.h"
#include "log.h"
#include "llama.h"
#include "../arch/arch.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#ifdef _WIN32
#include "../stage/util/optiq-env.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct opts {
    int         from       = 0;
    int         to         = -1;                 // < 0: the last layer of the model
    int         chunks     = 8;
    std::string imat;
    std::string out        = "lsweep";
    std::string only;
    bool        exhaustive = false;
    bool        hc         = false;
    double      lambda_a   = 3e-5;
    double      lambda_b   = 1.5e-5;
    double      gbfit      = 0.0;                // GiB for the swept tensors; 0: the price of a byte is given (lambda_a, lambda_b)
    int         refine     = 2;
    int         nthread    = 0;
    int         workers    = 4;
    double      queue_gib  = 8.0;
};

static void parallel_for(int64_t n, int nthread, const std::function<void(int64_t, int64_t, int)> & fn) {
    if (nthread <= 1 || n <= 1) {
        fn(0, n, 0);
        return;
    }
    std::vector<std::thread> th;
    const int64_t per = (n + nthread - 1) / nthread;
    for (int t = 0; t < nthread; ++t) {
        const int64_t b = t * per;
        const int64_t e = std::min(n, b + per);
        if (b >= e) {
            break;
        }
        th.emplace_back(fn, b, e, t);
    }
    for (auto & x : th) {
        x.join();
    }
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (v.size() - 1) + 0.5))];
}

struct tens {
    std::vector<float> d;
    bool ok = false;
};

static tens fetch(const ggml_tensor * t) {
    tens r;
    r.d.resize(ggml_nelements(t));
    std::vector<uint8_t> buf;
    const uint8_t * base = (const uint8_t *) t->data;
    if (!ggml_backend_buffer_is_host(t->buffer)) {
        buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        base = buf.data();
    }
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        memcpy(r.d.data(), base, r.d.size() * sizeof(float));
        r.ok = true;
        return r;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t * row = base + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                if (t->type == GGML_TYPE_F32) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                        r.d[k + i0] = *(const float *) (row + i0 * t->nb[0]);
                    }
                } else if (tr && tr->to_float && t->nb[0] == ggml_type_size(t->type)) {
                    tr->to_float(row, &r.d[k], t->ne[0]);
                } else {
                    return r;
                }
                k += t->ne[0];
            }
        }
    }
    r.ok = true;
    return r;
}

using stream = std::vector<std::vector<float>>;

struct worker {
    llama_context * ctx = nullptr;
    const std::vector<float> * inject = nullptr;
    std::string in_node, out_node;                // the nodes of the architecture
    int  stop     = -1;
    bool cap_init = false;
    std::vector<float> out;
    std::vector<float> init;
};

struct state {
    llama_model *   model  = nullptr;
    common_params * params = nullptr;
    int  n_ctx   = 512;
    int  d       = 0;                         // the width of a stream vector
    int  hc      = 1;                         // the stream vectors of a token (hyper-connections: several, otherwise one)
    const optiq_arch * arch = nullptr;
    int  nthread = 1;
    int  nworker = 4;
    bool add_bos = true;
    llama_token bos = 0;
    std::vector<std::vector<llama_token>> chunks;
    std::vector<std::unique_ptr<worker>> W;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    worker & w = *(worker *) ud;
    if (t->name == w.in_node) {
        if (ask) {
            return w.inject != nullptr || w.cap_init;
        }
        if (w.inject && (size_t) ggml_nbytes(t) == w.inject->size() * sizeof(float)) {
            ggml_backend_tensor_set(t, w.inject->data(), 0, ggml_nbytes(t));
        }
        if (w.cap_init) {
            w.init = fetch(t).d;
        }
        return true;
    }
    const char * dash = strrchr(t->name, '-');
    if (!dash || (size_t) (dash - t->name) != w.out_node.size() || strncmp(t->name, w.out_node.c_str(), w.out_node.size()) != 0) {
        return false;
    }
    char * end = nullptr;
    const long il = strtol(dash + 1, &end, 10);
    if (*end != '\0' || il != w.stop) {
        return false;
    }
    if (ask) {
        return true;
    }
    w.out = fetch(t).d;
    return false;
}

static void new_ctxs(state & S, int start, int stop) {
    for (auto & w : S.W) {
        if (w->ctx) {
            llama_free(w->ctx);
            w->ctx = nullptr;
        }
    }
    S.W.clear();
    setenv("QS_START", std::to_string(start).c_str(), 1);
    setenv("QS_STOP", std::to_string(stop).c_str(), 1);
    for (int i = 0; i < S.nworker; ++i) {
        auto w = std::make_unique<worker>();
        w->stop = stop;
        w->in_node  = S.arch->inject_node;
        w->out_node = S.arch->out_node;
        llama_context_params cp = common_context_params_to_llama(*S.params);
        cp.cb_eval_user_data = w.get();
        w->ctx = llama_init_from_model(S.model, cp);
        if (!w->ctx) {
            LOG_ERR("failed to create context %d\n", i);
            exit(1);
        }
        S.W.push_back(std::move(w));
    }
}

static bool run_chunk(state & S, worker & w, int c, const std::vector<float> * in, std::vector<float> & out) {
    std::vector<llama_token> chunk;
    if (S.add_bos) {
        chunk.push_back(S.bos);
    }
    chunk.insert(chunk.end(), S.chunks[c].begin(), S.chunks[c].end());
    w.inject = in;
    w.out.clear();
    llama_memory_clear(llama_get_memory(w.ctx), true);
    common_batch batch = common_batch_get_one(w.ctx, chunk);
    for (int i = 0; i < batch.size(); ++i) {
        batch.set_output(i, true);
    }
    llama_process(w.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    w.inject = nullptr;
    if (w.out.empty()) {
        return false;
    }
    out = std::move(w.out);
    w.out.clear();
    return true;
}

static void run_all(state & S, const stream * in, stream & out) {
    const int n = (int) S.chunks.size();
    out.assign(n, {});
    std::atomic<int> next{0};
    std::atomic<bool> fail{false};
    std::vector<std::thread> th;
    for (int w = 0; w < (int) S.W.size(); ++w) {
        th.emplace_back([&, w]() {
            for (;;) {
                const int c = next++;
                if (c >= n) {
                    break;
                }
                if (!run_chunk(S, *S.W[w], c, in ? &(*in)[c] : nullptr, out[c])) {
                    fail = true;
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }
    if (fail) {
        LOG_ERR("a chunk produced no output\n");
        exit(1);
    }
}

struct dres {
    double rms = NAN, mean = NAN, p99 = NAN;
};

// per token and per hc stream relative error, the first token of a chunk is skipped
static dres rel_error(const state & S, const stream & q, const stream & b) {
    const int64_t d = S.d, hc = S.hc;
    std::vector<std::vector<float>> per(q.size());
    parallel_for((int64_t) q.size(), (int) q.size(), [&](int64_t c0, int64_t c1, int) {
        for (int64_t c = c0; c < c1; ++c) {
            const int64_t nt = (int64_t) b[c].size() / (d * hc);
            per[c].reserve((nt - 1) * hc);
            for (int64_t t = 1; t < nt; ++t) {
                for (int64_t s = 0; s < hc; ++s) {
                    const float * xq = &q[c][(t * hc + s) * d];
                    const float * xb = &b[c][(t * hc + s) * d];
                    float e2 = 0.f, n2 = 0.f;
                    for (int64_t i = 0; i < d; ++i) {
                        const float df = xb[i] - xq[i];
                        e2 += df * df;
                        n2 += xb[i] * xb[i];
                    }
                    per[c].push_back(std::sqrt(e2 / (n2 + 1e-30f)));
                }
            }
        }
    });
    std::vector<double> rels;
    for (auto & v : per) {
        rels.insert(rels.end(), v.begin(), v.end());
    }
    dres r;
    double m = 0, m2 = 0;
    for (double x : rels) {
        m += x;
        m2 += x * x;
    }
    r.mean = m / rels.size();
    r.rms  = std::sqrt(m2 / rels.size());
    r.p99  = pct(rels, 0.99);
    return r;
}

static void quantize_tensor(const float * f32, const ggml_tensor * t, ggml_type type, const float * imat, int nthread, std::vector<uint8_t> & dst) {
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], nex = t->ne[2] * t->ne[3];
    const size_t rsz = ggml_row_size(type, ne0);
    dst.resize(rsz * ne1 * nex);
    ggml_quantize_init(type);
    const int64_t chunk_rows = std::max<int64_t>(1, (1 << 18) / ne0);
    const int64_t per_slice  = (ne1 + chunk_rows - 1) / chunk_rows;
    const int64_t n_tasks    = per_slice * nex;
    std::atomic<int64_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const int64_t k = next++;
            if (k >= n_tasks) {
                break;
            }
            const int64_t e   = k / per_slice;
            const int64_t r0  = (k % per_slice) * chunk_rows;
            const int64_t nr  = std::min(chunk_rows, ne1 - r0);
            const int64_t row = e * ne1 + r0;
            ggml_quantize_chunk(type, f32 + row * ne0, dst.data() + row * rsz, 0, nr, ne0, imat ? imat + e * ne0 : nullptr);
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nthread; ++i) {
        th.emplace_back(worker);
    }
    for (auto & x : th) {
        x.join();
    }
}

static double weight_error(const float * f32, const ggml_tensor * t, ggml_type type, const std::vector<uint8_t> & q, int nthread) {
    const int64_t ne0 = t->ne[0], nrows = t->ne[1] * t->ne[2] * t->ne[3];
    const size_t rsz = ggml_row_size(type, ne0);
    const auto * tr = ggml_get_type_traits(type);
    std::vector<std::pair<double, double>> acc(nthread, {0.0, 0.0});
    parallel_for(nrows, nthread, [&](int64_t b, int64_t e, int tid) {
        std::vector<float> tmp(ne0);
        for (int64_t row = b; row < e; ++row) {
            tr->to_float(q.data() + row * rsz, tmp.data(), ne0);
            const float * w = f32 + row * ne0;
            for (int64_t i = 0; i < ne0; ++i) {
                const double dd = (double) w[i] - tmp[i];
                acc[tid].first += dd * dd;
                acc[tid].second += (double) w[i] * w[i];
            }
        }
    });
    double a = 0, b = 0;
    for (auto & p : acc) {
        a += p.first;
        b += p.second;
    }
    return std::sqrt(a / (b + 1e-30));
}

static double bpw_of(ggml_type t) {
    return (double) ggml_type_size(t) * 8.0 / ggml_blck_size(t);
}

static int golden(int n, const std::function<double(int)> & J) {
    const double phi = (std::sqrt(5.0) - 1.0) / 2.0;
    int a = 0, b = n - 1;
    while (b - a > 3) {
        const int d = (int) std::lround(phi * (b - a));
        const int c1 = b - d, c2 = a + d;
        if (J(c1) <= J(c2)) {
            b = c2;
        } else {
            a = c1;
        }
    }
    int best = a;
    double bj = J(a);
    for (int i = a + 1; i <= b; ++i) {
        const double j = J(i);
        if (j < bj) {
            bj = j;
            best = i;
        }
    }
    return best;
}

struct pick {
    ggml_tensor *        t = nullptr;
    std::string          kind;
    ggml_type            type = GGML_TYPE_COUNT;
    bool                 imat = false;
    double               bytes = 0;
    double               d = NAN;
    std::vector<uint8_t> q;
};

static void set_quant(ggml_tensor * t, ggml_type type, const std::vector<uint8_t> & q) {
    t->type  = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

struct orig_state {
    ggml_type type;
    size_t nb[4];
    std::vector<uint8_t> raw;
};

static void restore(ggml_tensor * t, const orig_state & o) {
    t->type = o.type;
    for (int i = 0; i < 4; ++i) {
        t->nb[i] = o.nb[i];
    }
    ggml_backend_tensor_set(t, o.raw.data(), 0, o.raw.size());
}

static void usage() {
    fprintf(stderr,
        "llama-layer-sweep: which type every tensor of every layer should have, with the stream carried through the quantized layers\n"
        "\n"
        "  llama-layer-sweep -m model-bf16.gguf -f text.txt -c 512 -ngl 99 --gbfit 14 --ls-out sweep\n"
        "\n"
        "  --gbfit G           fit the picks to G GiB (the tensors of the layers swept); the log says how many bits per weight that is\n"
        "  --ls-lambda-a P     without --gbfit: the price of a MiB in the picks of stream A (3e-5), --ls-lambda-b P of stream B (1.5e-5)\n"
        "  --ls-from N --ls-to N   the layers swept (default all)\n"
        "  --ls-chunks N       chunks of the text, -c tokens each (8)\n"
        "  --ls-imat FILE      imatrix to quantize with (every type also runs without it)\n"
        "  --ls-refine N       passes of the joint refinement of the picks (2)\n"
        "  --ls-hc             also the hyper-connection mixers (hc_*)\n"
        "  --ls-only STR       only the tensors whose name contains STR\n"
        "  --ls-out NAME       NAME.csv (all the curves), NAME.recipe_a/_b.txt (the types), NAME.plain_a/_b.txt\n"
        "\n"
        "the other options (-m, -f, -c, -ngl ...) are those of llama.cpp. The streams: ref is bf16, A is the stream with the picks of\n"
        "the price (or of --gbfit), B the same with half the price (a bigger, more accurate file)\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    opts O;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ls-from" && i + 1 < argc) {
            O.from = atoi(argv[++i]);
        } else if (a == "--ls-to" && i + 1 < argc) {
            O.to = atoi(argv[++i]);
        } else if (a == "--ls-chunks" && i + 1 < argc) {
            O.chunks = atoi(argv[++i]);
        } else if (a == "--ls-imat" && i + 1 < argc) {
            O.imat = argv[++i];
        } else if (a == "--ls-out" && i + 1 < argc) {
            O.out = argv[++i];
        } else if (a == "--ls-only" && i + 1 < argc) {
            O.only = argv[++i];
        } else if (a == "--ls-lambda-a" && i + 1 < argc) {
            O.lambda_a = atof(argv[++i]);
        } else if (a == "--ls-lambda-b" && i + 1 < argc) {
            O.lambda_b = atof(argv[++i]);
        } else if (a == "--ls-refine" && i + 1 < argc) {
            O.refine = atoi(argv[++i]);
        } else if (a == "--ls-threads" && i + 1 < argc) {
            O.nthread = atoi(argv[++i]);
        } else if (a == "--ls-workers" && i + 1 < argc) {
            O.workers = atoi(argv[++i]);
        } else if (a == "--ls-queue-gib" && i + 1 < argc) {
            O.queue_gib = atof(argv[++i]);
        } else if (a == "--ls-exhaustive") {
            O.exhaustive = true;
        } else if (a == "--ls-hc") {
            O.hc = true;
        } else if ((a == "--gbfit" || a == "--ls-gbfit") && i + 1 < argc) {
            O.gbfit = atof(argv[++i]);
            if (!(O.gbfit > 0)) {
                fprintf(stderr, "--gbfit takes a size in GiB above 0\n");
                return 1;
            }
        } else if (a == "--ls-help") {
            usage();
            return 0;
        } else {
            args.push_back(argv[i]);
        }
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 512;
    }
    if (params.prompt.empty()) {
        fprintf(stderr, "layer-sweep needs a text to run the model on: -f text.txt\n\n");
        usage();
        return 1;
    }
    params.n_batch = params.n_ubatch = params.n_ctx;

    state S;
    S.params  = &params;
    S.n_ctx   = params.n_ctx;
    S.nworker = std::max(1, O.workers);
    S.nthread = O.nthread > 0 ? O.nthread : (int) std::max(1u, std::thread::hardware_concurrency());
    params.warmup = false;

    setenv("QS_START", "0", 1);
    setenv("QS_STOP", "-1", 1);
    llama_backend_init();
    // the model comes from the common loader, its own context is freed at once, the workers make theirs
    worker w0;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &w0;
    auto init = common_init_from_params(params);
    S.model = init->model();
    if (!S.model || !init->context()) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    char arch_name[64] = { 0 };
    llama_model_meta_val_str(S.model, "general.architecture", arch_name, sizeof(arch_name));
    S.arch = optiq_arch_find(arch_name);
    if (!S.arch) {
        LOG_ERR("the architecture '%s' is not known to OptiQ (tools/optiq/arch)\n", arch_name);
        return 1;
    }
    if (S.arch->blocks) {
        LOG_ERR("the architecture '%s' keeps the inputs of blocks between layers (attention residuals): the sweep carries one stream\n", arch_name);
        return 1;
    }
    if (S.arch->replay_prefix) {
        LOG_ERR("the architecture '%s' requires replay of the prefix state; layer-sweep carries only a residual stream\n", arch_name);
        return 1;
    }
    {
        const int n_layer = (int) llama_model_n_layer(S.model);
        if (O.to < 0 || O.to >= n_layer) {
            O.to = n_layer - 1;
        }
        if (O.from < 0 || O.from > O.to) {
            LOG_ERR("--ls-from %d --ls-to %d: the model has the layers 0..%d\n", O.from, O.to, n_layer - 1);
            return 1;
        }
    }
    S.d = llama_model_n_embd(S.model);
    const llama_vocab * vocab = llama_model_get_vocab(S.model);
    S.add_bos = llama_vocab_get_add_bos(vocab);
    S.bos     = llama_vocab_bos(vocab);

    std::vector<llama_token> tokens = common_tokenize(init->context(), params.prompt, false, true);
    const int per = S.n_ctx - (S.add_bos ? 1 : 0);
    const int n_chunk = std::min(O.chunks, (int) (tokens.size() / per));
    for (int c = 0; c < n_chunk; ++c) {
        S.chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
    }
    LOG_INF("%d chunks of %d, layers %d..%d, %d threads, %d workers\n", n_chunk, S.n_ctx, O.from, O.to, S.nthread, S.nworker);

    common_imatrix imx;
    const bool have_imat = !O.imat.empty() && common_imatrix_load(O.imat, imx);

    std::map<std::string, ggml_tensor *> tmap;
    for (const auto & kv : llama_internal_get_tensor_map(S.model)) {
        tmap[kv.first] = kv.second;
    }

    // the tensors of a layer: the weights of the stages of the architecture (a layer skips what it does not have); the
    // hyper-connection mixers (hc_*) only with --ls-hc
    std::vector<std::string> kinds;
    for (const optiq_stage & st : S.arch->stages) {
        for (const std::string & k : st.weights) {
            if (!O.hc && k.compare(0, 3, "hc_") == 0) {
                continue;
            }
            if (std::find(kinds.begin(), kinds.end(), k) == kinds.end()) {
                kinds.push_back(k);
            }
        }
    }
    // what the sweep covers: the tensors of the layers it runs through, in bf16 (the size that --gbfit is a part of)
    double swept_bytes = 0, swept_params = 0;
    for (int L = O.from; L <= O.to; ++L) {
        for (const std::string & kind : kinds) {
            const std::string name = "blk." + std::to_string(L) + "." + kind + ".weight";
            if (!O.only.empty() && name.find(O.only) == std::string::npos) {
                continue;
            }
            auto it = tmap.find(name);
            if (it == tmap.end() || (it->second->type != GGML_TYPE_BF16 && it->second->type != GGML_TYPE_F16 && it->second->type != GGML_TYPE_F32)) {
                continue;
            }
            swept_bytes  += (double) ggml_nbytes(it->second);
            swept_params += (double) ggml_nelements(it->second);
        }
    }
    if (swept_params <= 0) {
        LOG_ERR("no tensor to sweep in the layers %d..%d (is the model bf16, f16 or f32?)\n", O.from, O.to);
        return 1;
    }
    LOG_INF("sweep covers %.2f B weights in %d layers: %.2f GiB as the model has them\n", swept_params / 1e9, O.to - O.from + 1, swept_bytes / 1073741824.0);
    struct fit_state {
        double target = 0, bf16_total = 0, bf16_done = 0, picked = 0, lam = 0;
    } fit;
    if (O.gbfit > 0) {
        fit.target = O.gbfit * 1073741824.0;
        fit.bf16_total = swept_bytes;
        const double bpw = 8.0 * fit.target / swept_params;
        LOG_INF("--gbfit %.2f GiB: %.2f bits per weight on average over the sweep (the ladder is 2.06 to 16)\n", O.gbfit, bpw);
        if (bpw < 2.1) {
            LOG_ERR("--gbfit %.2f GiB is below the smallest type of the ladder (IQ2_XXS, 2.06 bits per weight = %.2f GiB)\n", O.gbfit, 2.0625 * swept_params / 8.0 / 1073741824.0);
            return 1;
        }
        if (fit.target >= swept_bytes) {
            LOG_WRN("--gbfit %.2f GiB is not below the size of the tensors as they are (%.2f GiB): nothing to fit\n", O.gbfit, swept_bytes / 1073741824.0);
        }
    }
    const ggml_type ladder_all[] = {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q2_K,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};

    // ---- the quantizing side: one candidate at a time, all threads, as far ahead as the queue allows
    struct tjob {
        std::string kind;
        ggml_tensor * t = nullptr;
        orig_state o;
    };
    struct cand {
        std::shared_ptr<tjob> job;
        int variant = 0;
        ggml_type type = GGML_TYPE_COUNT;
        std::vector<uint8_t> q;
        double werr = NAN, qsecs = 0, bytes = 0, bpw = 0;
        bool last = false;
        bool layer_end = false;
    };
    std::mutex mu;
    std::condition_variable cv_push, cv_pop;
    std::deque<cand> queue;
    size_t queue_bytes = 0;
    const size_t queue_cap = (size_t) (O.queue_gib * 1073741824.0);

    auto push = [&](cand && c) {
        std::unique_lock<std::mutex> lk(mu);
        cv_push.wait(lk, [&] { return queue.empty() || queue_bytes + c.q.size() <= queue_cap; });
        queue_bytes += c.q.size();
        queue.push_back(std::move(c));
        cv_pop.notify_one();
    };
    auto pop = [&]() {
        std::unique_lock<std::mutex> lk(mu);
        cv_pop.wait(lk, [&] { return !queue.empty(); });
        cand c = std::move(queue.front());
        queue.pop_front();
        queue_bytes -= c.q.size();
        cv_push.notify_one();
        return c;
    };

    std::thread producer([&]() {
        for (int L = O.from; L <= O.to; ++L) {
            for (const std::string & kind : kinds) {
                const std::string name = "blk." + std::to_string(L) + "." + kind + ".weight";
                if (!O.only.empty() && name.find(O.only) == std::string::npos) {
                    continue;
                }
                auto it = tmap.find(name);
                if (it == tmap.end()) {
                    continue;
                }
                ggml_tensor * t = it->second;
                if (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) {
                    continue;
                }
                auto job = std::make_shared<tjob>();
                job->kind = kind;
                job->t    = t;
                job->o.type = t->type;
                for (int i = 0; i < 4; ++i) {
                    job->o.nb[i] = t->nb[i];
                }
                job->o.raw.resize(ggml_nbytes(t));
                ggml_backend_tensor_get(t, job->o.raw.data(), 0, job->o.raw.size());
                tens f = fetch(t);
                if (!f.ok) {
                    continue;
                }
                std::vector<float> imat_vals;
                const float * imat = nullptr;
                if (have_imat && imx.entries.count(name)) {
                    const auto & en = imx.entries[name];
                    const int64_t ne0 = t->ne[0];
                    if (!en.counts.empty() && (int64_t) en.sums.size() == ne0 * (int64_t) en.counts.size() &&
                            (int64_t) en.sums.size() == ne0 * t->ne[2] * t->ne[3]) {
                        imat_vals.resize(en.sums.size());
                        for (size_t j = 0; j < en.counts.size(); ++j) {
                            for (int64_t i = 0; i < ne0; ++i) {
                                imat_vals[j * ne0 + i] = en.counts[j] > 0 ? en.sums[j * ne0 + i] / (float) en.counts[j] : 1.0f;
                            }
                        }
                        imat = imat_vals.data();
                    }
                }
                std::vector<std::pair<int, ggml_type>> list;
                for (int variant = 0; variant < 2; ++variant) {
                    if ((variant == 0) != (imat != nullptr)) {
                        continue;
                    }
                    for (ggml_type ty : ladder_all) {
                        if (t->ne[0] % ggml_blck_size(ty) != 0) {
                            continue;
                        }
                        if (variant == 1 && ggml_quantize_requires_imatrix(ty)) {
                            continue;
                        }
                        list.push_back({variant, ty});
                    }
                }
                for (size_t k = 0; k < list.size(); ++k) {
                    cand c;
                    c.job     = job;
                    c.variant = list[k].first;
                    c.type    = list[k].second;
                    c.bpw     = bpw_of(c.type);
                    c.bytes   = (double) ggml_row_size(c.type, t->ne[0]) * (double) (ggml_nelements(t) / t->ne[0]);
                    const auto t0 = std::chrono::steady_clock::now();
                    quantize_tensor(f.d.data(), t, c.type, c.variant == 0 ? imat : nullptr, S.nthread, c.q);
                    c.qsecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    c.werr  = weight_error(f.d.data(), t, c.type, c.q, S.nthread);
                    c.last  = false;
                    push(std::move(c));
                }
                // variant 2: the tensor stays as it is
                cand kc;
                kc.job     = job;
                kc.variant = 2;
                kc.type    = job->o.type;
                kc.bpw     = bpw_of(job->o.type);
                kc.bytes   = (double) job->o.raw.size();
                kc.werr    = 0.0;
                kc.last    = true;
                push(std::move(kc));
            }
            cand e;
            e.layer_end = true;
            e.bytes = L;
            push(std::move(e));
        }
    });

    // ---- the streams
    const size_t n = S.chunks.size();
    stream Xref, XA, XB;
    if (O.from == 0) {
        new_ctxs(S, 0, 0);
        S.W[0]->cap_init = true;
        Xref.assign(n, {});
        std::vector<float> dummy;
        for (size_t c = 0; c < n; ++c) {
            run_chunk(S, *S.W[0], (int) c, nullptr, dummy);
            Xref[c] = S.W[0]->init;
        }
    } else {
        new_ctxs(S, 0, O.from - 1);
        run_all(S, nullptr, Xref);
    }
    // the stream vectors of a token: the stream of a chunk has n_ctx tokens of hc vectors of d floats
    if (n == 0 || Xref[0].empty() || Xref[0].size() % ((size_t) S.n_ctx * S.d) != 0) {
        LOG_ERR("the stream entering the first layer has %zu floats: not a whole number of vectors of %d for %d tokens\n", n ? Xref[0].size() : 0, S.d, S.n_ctx);
        return 1;
    }
    S.hc = (int) (Xref[0].size() / ((size_t) S.n_ctx * S.d));
    LOG_INF("architecture %s: %d vector(s) of %d per token in the stream, %zu kinds of tensors per layer\n", arch_name, S.hc, S.d, kinds.size());
    XA = Xref;
    XB = Xref;

    FILE * fcsv = fopen((O.out + ".csv").c_str(), "w");
    fprintf(fcsv, "layer,tensor,stream,variant,type,bpw,bytes,d_rms,d_mean,d_p99,werr,quant_s,additive_pick,final\n");
    FILE * fr[2] = {fopen((O.out + ".recipe_a.txt").c_str(), "w"), fopen((O.out + ".recipe_b.txt").c_str(), "w")};
    FILE * fp[2] = {fopen((O.out + ".plain_a.txt").c_str(), "w"), fopen((O.out + ".plain_b.txt").c_str(), "w")};
    double tot_bf16 = 0, tot[2] = {0, 0};

    struct entry {
        int variant = 0;
        ggml_type type = GGML_TYPE_COUNT;
        double bytes = 0, bpw = 0, werr = NAN, qsecs = 0;
        dres r[2];
        std::vector<uint8_t> q;
    };

    for (int L = O.from; L <= O.to; ++L) {
        const auto tl0 = std::chrono::steady_clock::now();
        new_ctxs(S, L, L);

        stream Xref_out, ybA, ybB;
        run_all(S, &Xref, Xref_out);
        run_all(S, &XA, ybA);
        run_all(S, &XB, ybB);
        {
            const dres dA = rel_error(S, ybA, Xref_out), dB = rel_error(S, ybB, Xref_out);
            LOG_INF("layer %d: drift entering, bf16 layer on the A/B stream vs ref: A %.4f  B %.4f\n", L, dA.rms, dB.rms);
        }
        stream * in[2] = {&XA, &XB};
        stream * yb[2] = {&ybA, &ybB};
        double lambda[2] = {O.lambda_a, O.lambda_b};

        std::map<std::string, std::vector<entry>> curves;
        std::map<std::string, std::shared_ptr<tjob>> jobs;
        double wait_s = 0, eval_s = 0;
        for (;;) {
            const auto tw = std::chrono::steady_clock::now();
            cand c = pop();
            wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
            if (c.layer_end) {
                break;
            }
            const auto te = std::chrono::steady_clock::now();
            ggml_tensor * t = c.job->t;
            if (c.variant != 2) {
                set_quant(t, c.type, c.q);
            }
            entry e;
            e.variant = c.variant;
            e.type    = c.type;
            e.bytes   = c.bytes;
            e.bpw     = c.bpw;
            e.werr    = c.werr;
            e.qsecs   = c.qsecs;
            for (int si = 0; si < 2; ++si) {
                if (c.variant == 2) {
                    e.r[si].rms = e.r[si].mean = e.r[si].p99 = 0.0;
                    continue;
                }
                stream yq;
                run_all(S, in[si], yq);
                e.r[si] = rel_error(S, yq, *yb[si]);
            }
            e.q = std::move(c.q);
            curves[c.job->kind].push_back(std::move(e));
            jobs[c.job->kind] = c.job;
            if (c.last) {
                restore(t, c.job->o);
            }
            eval_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
        }

        // ---- --gbfit: the price of a MiB for this layer. The curves (error against size of every type) do not depend on it, so the
        // price is found on them: the first layer gets its share of the target; after that one price goes from layer to layer and is
        // moved by what the running size misses of the running target (a sensitive layer takes more at the same price and the
        // next ones less); the last two layers take what is left of the target
        double layer_bf16 = 0;
        for (auto & kv : curves) {
            layer_bf16 += (double) jobs[kv.first]->o.raw.size();
        }
        if (O.gbfit > 0) {
            std::vector<std::vector<int>> ords;
            for (auto & kv : curves) {
                std::vector<int> o(kv.second.size());
                for (size_t i = 0; i < o.size(); ++i) {
                    o[i] = (int) i;
                }
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return kv.second[a].bytes < kv.second[b].bytes; });
                ords.push_back(std::move(o));
            }
            auto bytes_at = [&](double lam) {          // the additive picks of stream A at the price lam, in bytes
                double b = 0;
                size_t k = 0;
                for (auto & kv : curves) {
                    const std::vector<int> & o = ords[k++];
                    double bj = 1e30;
                    int best = o[0];
                    for (int pos : o) {
                        const entry & x = kv.second[pos];
                        const double j = x.r[0].rms * x.r[0].rms + lam * x.bytes / 1048576.0;
                        if (j < bj) {
                            bj = j;
                            best = pos;
                        }
                    }
                    b += kv.second[best].bytes;
                }
                return b;
            };
            auto price_for = [&](double want) {        // the lowest price at which the layer is not above `want` bytes
                double lo = 1e-12, hi = 1e4;
                for (int i = 0; i < 80; ++i) {
                    const double mid = std::sqrt(lo * hi);
                    (bytes_at(mid) > want ? lo : hi) = mid;
                }
                return hi;
            };
            double lam;
            if (fit.lam <= 0 || O.to - L < 2) {
                const double want = std::max(0.0, fit.target - fit.picked) * layer_bf16 / std::max(1.0, fit.bf16_total - fit.bf16_done);
                lam = price_for(want);
            } else {
                const double running = fit.target * fit.bf16_done / fit.bf16_total;
                const double over = std::log(std::max(fit.picked, 1.0) / std::max(running, 1.0));
                const double slope = std::max(0.05, std::min(5.0, std::log(bytes_at(fit.lam / 1.4) / std::max(bytes_at(fit.lam * 1.4), 1.0)) / std::log(1.96)));
                lam = fit.lam * std::exp(std::max(-1.0, std::min(1.0, 0.5 * over / slope)));
            }
            lambda[0] = lam;
            lambda[1] = lam * O.lambda_b / O.lambda_a;
            LOG_INF("fit: layer %d at the price %.3g per MiB: %.1f MiB (its share of the target %.1f MiB; running %.2f of %.2f GiB)%s\n", L, lam,
                    bytes_at(lam) / 1048576.0, fit.target * layer_bf16 / fit.bf16_total / 1048576.0, (fit.picked + bytes_at(lam)) / 1073741824.0,
                    fit.target * (fit.bf16_done + layer_bf16) / fit.bf16_total / 1073741824.0,
                    lam >= 9e3 ? "  [the smallest types: the target is below what the ladder can do]" : "");
        }

        // ---- first picks from the additive model, then a joint refinement on the real layer error
        struct tsel {
            std::string kind;
            ggml_tensor * t = nullptr;
            std::vector<entry> * es = nullptr;
            std::vector<int> ord;
            int cur = 0, cur0 = 0;
        };
        std::vector<tsel> sel[2];
        stream Xout[2];
        double layer_a_bytes = 0;
        tot_bf16 += layer_bf16;
        for (int si = 0; si < 2; ++si) {
            for (auto & kv : curves) {
                tsel ts;
                ts.kind = kv.first;
                ts.t    = jobs[kv.first]->t;
                ts.es   = &kv.second;
                for (int i = 0; i < (int) kv.second.size(); ++i) {
                    ts.ord.push_back(i);
                }
                std::stable_sort(ts.ord.begin(), ts.ord.end(), [&](int a, int b) { return kv.second[a].bytes < kv.second[b].bytes; });
                double bj = 1e30;
                for (int pos = 0; pos < (int) ts.ord.size(); ++pos) {
                    const entry & x = kv.second[ts.ord[pos]];
                    const double j = x.r[si].rms * x.r[si].rms + lambda[si] * x.bytes / 1048576.0;
                    if (j < bj) {
                        bj = j;
                        ts.cur = pos;
                    }
                }
                ts.cur0 = ts.cur;
                sel[si].push_back(std::move(ts));
            }

            auto setsel = [&](tsel & ts, int pos) {
                const entry & x = (*ts.es)[ts.ord[pos]];
                if (x.variant == 2) {
                    restore(ts.t, jobs[ts.kind]->o);
                } else {
                    set_quant(ts.t, x.type, x.q);
                }
            };
            auto total_mib = [&]() {
                double b = 0;
                for (auto & ts : sel[si]) {
                    b += (*ts.es)[ts.ord[ts.cur]].bytes;
                }
                return b / 1048576.0;
            };

            for (auto & ts : sel[si]) {
                setsel(ts, ts.cur);
            }
            stream out;
            run_all(S, in[si], out);
            dres dc = rel_error(S, out, *yb[si]);
            double Jcur = dc.rms * dc.rms + lambda[si] * total_mib();
            const double J0 = Jcur, d0 = dc.rms, mib0 = total_mib();
            int n_trials = 0, n_moves = 0;
            for (int pass = 0; pass < O.refine; ++pass) {
                bool improved = false;
                std::vector<int> idx(sel[si].size());
                for (size_t i = 0; i < idx.size(); ++i) {
                    idx[i] = (int) i;
                }
                std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                    return (*sel[si][a].es)[sel[si][a].ord[sel[si][a].cur]].bytes > (*sel[si][b].es)[sel[si][b].ord[sel[si][b].cur]].bytes;
                });
                for (int ti : idx) {
                    tsel & ts = sel[si][ti];
                    for (int dpos : {-2, -1, 1, 2}) {
                        const int np = ts.cur + dpos;
                        if (np < 0 || np >= (int) ts.ord.size()) {
                            continue;
                        }
                        const int prev = ts.cur;
                        setsel(ts, np);
                        ts.cur = np;
                        stream o2;
                        run_all(S, in[si], o2);
                        const dres d2 = rel_error(S, o2, *yb[si]);
                        const double Jt = d2.rms * d2.rms + lambda[si] * total_mib();
                        ++n_trials;
                        if (Jt < Jcur - 1e-12) {
                            Jcur = Jt;
                            dc   = d2;
                            out  = std::move(o2);
                            improved = true;
                            ++n_moves;
                            break;
                        }
                        ts.cur = prev;
                        setsel(ts, prev);
                    }
                }
                if (!improved) {
                    break;
                }
            }
            for (auto & ts : sel[si]) {
                restore(ts.t, jobs[ts.kind]->o);
            }

            double bytes = 0;
            for (auto & ts : sel[si]) {
                const entry & x = (*ts.es)[ts.ord[ts.cur]];
                bytes += x.bytes;
                fprintf(fr[si], "blk\\.%d\\.%s=%s\n", L, ts.kind.c_str(), ggml_type_name(x.type));
                if (x.variant == 1) {
                    fprintf(fp[si], "blk.%d.%s.weight\n", L, ts.kind.c_str());
                }
                const entry & x0 = (*ts.es)[ts.ord[ts.cur0]];
                LOG_INF("  %c  L%-2d %-14s -> %-8s %-5s %7.1f MiB  d %.4f%s\n", si == 0 ? 'A' : 'B', L, ts.kind.c_str(), ggml_type_name(x.type),
                        x.variant == 0 ? "imat" : (x.variant == 1 ? "plain" : "keep"), x.bytes / 1048576.0, x.r[si].rms,
                        ts.cur != ts.cur0 ? (std::string("   (additive pick was ") + ggml_type_name(x0.type) + (x0.variant == 0 ? " imat" : (x0.variant == 1 ? " plain" : " keep")) + ")").c_str() : "");
            }
            for (auto & ts : sel[si]) {
                for (int pos = 0; pos < (int) ts.ord.size(); ++pos) {
                    const entry & x = (*ts.es)[ts.ord[pos]];
                    fprintf(fcsv, "%d,%s,%c,%s,%s,%.4f,%.0f,%.6g,%.6g,%.6g,%.6g,%.2f,%d,%d\n", L, ts.kind.c_str(), si == 0 ? 'A' : 'B',
                            x.variant == 0 ? "imat" : (x.variant == 1 ? "plain" : "keep"), ggml_type_name(x.type), x.bpw, x.bytes, x.r[si].rms,
                            x.r[si].mean, x.r[si].p99, x.werr, x.qsecs, pos == ts.cur0, pos == ts.cur);
                }
            }
            fflush(fcsv);
            fflush(fr[si]);
            fflush(fp[si]);
            tot[si] += bytes;
            if (si == 0) {
                layer_a_bytes = bytes;
            }
            const dres drift = rel_error(S, out, Xref_out);
            printf("layer %d stream %c: %.1f MiB, combined local error %.4f (additive picks %.4f at %.1f MiB), drift vs ref %.4f, refinement %d moves in %d trials, J %.5f -> %.5f\n",
                    L, si == 0 ? 'A' : 'B', bytes / 1048576.0, dc.rms, d0, mib0, drift.rms, n_moves, n_trials, J0, Jcur);
            fflush(stdout);
            Xout[si] = std::move(out);
        }
        fit.picked    += layer_a_bytes;
        fit.bf16_done += layer_bf16;
        fit.lam        = lambda[0];
        XA = std::move(Xout[0]);
        XB = std::move(Xout[1]);
        Xref = std::move(Xref_out);
        printf("layer %d done in %.1f s (waiting for the quantizer %.1f s, scoring %.1f s)\n", L,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count(), wait_s, eval_s);
        fflush(stdout);
    }
    producer.join();
    fclose(fcsv);
    for (int si = 0; si < 2; ++si) {
        fclose(fr[si]);
        fclose(fp[si]);
    }
    printf("\ntensors covered: bf16 %.1f MiB, stream A %.1f MiB (x%.3f), stream B %.1f MiB (x%.3f)\n", tot_bf16 / 1048576.0,
            tot[0] / 1048576.0, tot[0] / (tot_bf16 + 1e-30), tot[1] / 1048576.0, tot[1] / (tot_bf16 + 1e-30));
    if (O.gbfit > 0) {
        printf("gbfit %.2f GiB: stream A %.2f GiB (%+.2f %%), stream B %.2f GiB; %.2f bits per weight on stream A\n", O.gbfit, tot[0] / 1073741824.0,
                100.0 * (tot[0] / fit.target - 1.0), tot[1] / 1073741824.0, 8.0 * tot[0] / swept_params);
    }
    printf("wrote %s.csv, .recipe_a/.recipe_b (tensor-type file lines), .plain_a/.plain_b (tensors to quantize without the imatrix)\n", O.out.c_str());
    llama_backend_free();
    return 0;
}
