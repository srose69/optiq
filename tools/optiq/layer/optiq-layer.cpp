// OptiQ over layers in one process: the model is loaded once, the quantized residual stream is carried from layer to
// layer, the inputs of every stage are captured in memory (nothing goes through files), several sequences are decoded
// in one batch, and the quantized tensors are swapped into the loaded model, so nothing is reloaded between stages and layers
//
// usage: optiq-layer -m shard1.gguf -f wiki.test.raw -c 512 -ngl 99 --ol-model shard1 [--ol-model shard2 ...]
//            --ol-from 0 --ol-to 39 --ol-seqs 400 --ol-chunks 100 --ol-out q [--ol-seed 1] [--ol-par 4]
//            [--ol-type q2_K|q3_K|q4_K|q5_K|q6_K]   the quantization type (q4_K)
//            [--ol-no-quant --ol-dir dir]   only capture: the inputs of every stage are written to <dir>/L<layer>.s<stage>/
//
// the sample set is ol-seqs sequences of tokens drawn uniformly from the vocabulary (control tokens excluded, BOS in
// front) and ol-chunks chunks of the text file; every position of every sequence is one sample of the state the
// layer sees. ol-par sequences are decoded together (one batch of ol-par * c tokens, a sequence id each). For every
// layer the stages of optiq_run_stage run in graph order; before a stage the layer is run over the whole sample set with
// the earlier stages already swapped in, which captures the inputs of the stage, and the graph is stopped as soon as the
// stage has them. <ol-out>/<tensor>.q keeps the quantized tensors
// needs the QS_START / QS_STOP graph cut of the qwen4exp graph
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "optiq-stage.h"

#include <algorithm>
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


struct capture {
    int layer = 0;
    std::string prefix;
    optiq_dumps * D = nullptr;
    std::vector<std::string> only;
    bool want_moe = false;
    bool want_out = false;
    const std::vector<float> * inject = nullptr;
    std::vector<float> out;
    std::set<std::string> seen;
    // weights fed by the same graph node (and the same routing) share one dump object; by_ptr is per batch (the graph
    // nodes are rebuilt)
    struct first { std::string name; const ggml_tensor * ids; };
    std::map<const ggml_tensor *, first> by_ptr;
    // the dumps a stage needs; when all of them were seen in a batch the graph is stopped there (the observer returns
    // false, ggml aborts the rest of the layer); not while the layer output is wanted
    std::set<std::string> want;
    size_t n_batches = 1;          // decodes of a capture, to reserve the dumps
    double t_dump = 0;             // seconds spent in the observer copying dumps (profile)
};

static capture C;

// true when the stage has everything it needs from this batch: the graph can stop
static bool stage_done() {
    if (C.want_out || C.want.empty()) {
        return false;
    }
    for (const auto & k : C.want) {
        if (!C.seen.count(k)) {
            return false;
        }
    }
    return true;
}

static std::vector<uint8_t> raw(const ggml_tensor * t) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// the node a is appended to the dump `key` (created on the first batch)
static void dump_node(const std::string & key, const ggml_tensor * a) {
    if (C.seen.count(key)) {
        return;
    }
    C.seen.insert(key);
    auto & d = C.D->mem[key];
    if (!d) {
        d = std::make_shared<optiq_dump>();
        d->C = a->ne[0];
        d->ne1 = a->ne[1];
        d->X.reserve((size_t) ggml_nelements(a) * C.n_batches);
    }
    const size_t old = d->X.size();
    d->X.resize(old + (size_t) ggml_nelements(a));
    ggml_backend_tensor_get(a, d->X.data() + old, 0, ggml_nbytes(a));
}

// the router's choice of every token of the batch, compact [tokens][n_used]
static void dump_ids(const std::string & key, const ggml_tensor * ids) {
    auto & d = C.D->mem[key];
    const std::vector<uint8_t> b = raw(ids);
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

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    if (!strcmp(t->name, "hc_init")) {
        if (ask) {
            return C.inject != nullptr;
        }
        if (C.inject && ggml_nbytes(t) == C.inject->size() * sizeof(float)) {
            ggml_backend_tensor_set(t, C.inject->data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const std::string sfx = "-" + std::to_string(C.layer);
    if (C.want_out && t->name == "l_last" + sfx) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            C.out.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, C.out.data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    if (C.want_moe && (t->name == "ffn_moe_weighted" + sfx || t->name == "shared_expert_gate_sigmoid" + sfx)) {
        if (ask) {
            return true;
        }
        const bool weighted = t->name == "ffn_moe_weighted" + sfx;
        const ggml_tensor * a = weighted ? t->src[1] : t;
        if (a->type == GGML_TYPE_F32 && ggml_is_contiguous(a)) {
            dump_node(weighted ? "moe_weights" : "shexp_gate", a);
        }
        return !stage_done();
    }
    if (C.only.empty() || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    if (!w || strncmp(w->name, C.prefix.c_str(), C.prefix.size()) != 0) {
        return false;
    }
    bool hit = false;
    for (const auto & o : C.only) {
        hit = hit || strstr(w->name, o.c_str()) != nullptr;
    }
    if (!hit) {
        return false;
    }
    if (ask) {
        return true;
    }
    const std::string name = w->name;
    if (C.seen.count(name)) {
        return true;
    }
    const ggml_tensor * a = t->src[1];
    if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) {
        LOG_WRN("%s: input not contiguous f32, skipped\n", name.c_str());
        C.seen.insert(name);
        return true;
    }
    const ggml_tensor * ids_t = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    const auto same = C.by_ptr.find(a);
    if (same != C.by_ptr.end() && same->second.ids == ids_t) {
        C.D->mem[name] = C.D->mem[same->second.name];      // the same node: one dump
        C.seen.insert(name);
        return !stage_done();
    }
    C.by_ptr[a] = { name, ids_t };
    const auto td = std::chrono::steady_clock::now();
    dump_node(name, a);
    if (ids_t) {
        dump_ids(name, ids_t);
    }
    C.t_dump += std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    return !stage_done();
}

static void set_quant(ggml_tensor * t, ggml_type type, const std::vector<uint8_t> & q) {
    t->type  = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

struct stage_def {
    int stage;
    std::vector<std::string> weights;
    std::vector<std::string> only;
    bool moe;
};

// analysis mode: the dumps of a stage as files <dir>/ad.<name>.f32 / .shape / .ids / .idshape, a shared dump once and
// the others as <name>.alias
static void save_dumps(const optiq_dumps & D, const std::string & dir) {
    std::map<const optiq_dump *, std::string> first;
    auto put = [](const std::string & path, const void * p, size_t n, const char * mode) {
        FILE * f = fopen(path.c_str(), mode);
        fwrite(p, 1, n, f);
        fclose(f);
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
        if (d.nu > 0) {
            put(pfx + ".ids", d.ids.data(), d.ids.size() * 4, "wb");
            const std::string is = std::to_string(d.nu) + " " + std::to_string(d.ids.size() / d.nu) + "\n";
            put(pfx + ".idshape", is.data(), is.size(), "w");
        }
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    int from = 0, to = 39, n_seqs = 400, n_chunks = 100, seed = 1, device = -1, par = 4;   // device -1: all devices
    bool quantize = true;
    std::string dir = "/dev/shm/ol", out = "q", qtype_name = "q4_K";
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ol-from" && i + 1 < argc) from = atoi(argv[++i]);
        else if (a == "--ol-to" && i + 1 < argc) to = atoi(argv[++i]);
        else if (a == "--ol-seqs" && i + 1 < argc) n_seqs = atoi(argv[++i]);
        else if (a == "--ol-chunks" && i + 1 < argc) n_chunks = atoi(argv[++i]);
        else if (a == "--ol-seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--ol-device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--ol-par" && i + 1 < argc) par = std::max(1, atoi(argv[++i]));
        else if (a == "--ol-type" && i + 1 < argc) qtype_name = argv[++i];
        else if (a == "--ol-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ol-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--ol-model" && i + 1 < argc) g_models.push_back(argv[++i]);
        else if (a == "--ol-no-quant") quantize = false;
        else args.push_back(argv[i]);
    }
    const std::map<std::string, ggml_type> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                      {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K} };
    if (!types.count(qtype_name)) {
        fprintf(stderr, "unknown --ol-type %s (q2_K q3_K q4_K q5_K q6_K)\n", qtype_name.c_str());
        return 1;
    }
    const ggml_type qtype = types.at(qtype_name);

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 512;
    }
    const int seq_len = params.n_ctx;                  // tokens of a sequence, BOS included
    // `par` sequences per decode: one unified cache, a sequence id each, the whole batch in one ubatch
    params.n_parallel = par;
    params.kv_unified = true;
    params.n_ctx = seq_len * par;
    params.n_batch = params.n_ubatch = params.n_ctx;
    params.warmup = false;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = nullptr;

    setenv("QS_START", "0", 1);
    setenv("QS_STOP", "-1", 1);
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    if (!model || !init->context()) {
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
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<size_t> pick(0, usable.size() - 1);
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<llama_token> c(per);
            for (auto & t : c) {
                t = usable[pick(rng)];
            }
            chunks.push_back(std::move(c));
        }
        if (!params.prompt.empty() && n_chunks > 0) {
            const std::vector<llama_token> tokens = common_tokenize(init->context(), params.prompt, false, true);
            const int nc = std::min(n_chunks, (int) (tokens.size() / per));
            for (int c = 0; c < nc; ++c) {
                chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
            }
        }
    }
    LOG_INF("%zu sequences of %d tokens (%d random, rest text), %d per decode, layers %d..%d, %s\n", chunks.size(), seq_len, n_seqs, par, from, to, qtype_name.c_str());

    std::map<std::string, ggml_tensor *> tmap;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        tmap[kv.first] = kv.second;
    }
    std::filesystem::create_directories(out);
    C.n_batches = (chunks.size() + par - 1) / par;

    llama_context * ctx = nullptr;
    auto new_ctx = [&](int start, int stop) {
        if (ctx) {
            llama_free(ctx);
        }
        setenv("QS_START", std::to_string(start).c_str(), 1);
        setenv("QS_STOP", std::to_string(stop).c_str(), 1);
        llama_context_params cp = common_context_params_to_llama(params);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("failed to create a context\n");
            exit(1);
        }
    };
    // runs the whole sample set through the built layers, `par` sequences per decode; the stream entering them comes
    // from `in` (or the embeddings when null), the stream leaving layer `layer` is stored in `outs` when asked for
    const size_t seq_tokens = (size_t) (per + (add_bos ? 1 : 0));
    auto run_all = [&](const std::vector<std::vector<float>> * in, std::vector<std::vector<float>> * outs) {
        if (outs) {
            outs->assign(chunks.size(), {});
        }
        C.want_out = outs != nullptr;
        std::vector<float> inject;
        double t_build = 0, t_proc = 0;
        C.t_dump = 0;
        auto clk = [] { return std::chrono::steady_clock::now(); };
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        for (size_t c0 = 0; c0 < chunks.size(); c0 += par) {
            const auto tb0 = clk();
            const size_t ns = std::min<size_t>(par, chunks.size() - c0);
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
            inject.clear();
            if (in) {
                for (size_t k = 0; k < ns; ++k) {
                    inject.insert(inject.end(), (*in)[c0 + k].begin(), (*in)[c0 + k].end());
                }
            }
            C.inject = in ? &inject : nullptr;
            C.seen.clear();
            C.by_ptr.clear();
            C.out.clear();
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tb1 = clk();
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());   // a stopped graph answers 2: the stage has what it needs
            const auto tb2 = clk();
            t_build += sec(tb0, tb1); t_proc += sec(tb1, tb2);
            C.inject = nullptr;
            if (outs) {
                if (C.out.empty() || C.out.size() % (ns * seq_tokens) != 0) {
                    LOG_ERR("batch at %zu produced no layer output of the expected size\n", c0);
                    exit(1);
                }
                const size_t per_seq = C.out.size() / ns;
                for (size_t k = 0; k < ns; ++k) {
                    (*outs)[c0 + k].assign(C.out.begin() + k * per_seq, C.out.begin() + (k + 1) * per_seq);
                }
                C.out.clear();
            }
        }
        C.want_out = false;
        if (getenv("OPTIQ_PROFILE")) LOG_INF("capture profile: batch build and cache clear %.2f s, llama_process %.2f s of which the observer copies %.2f s\n", t_build, t_proc, C.t_dump);
    };

    std::vector<std::vector<float>> stream_in, stream_out;
    bool have_stream = false;
    if (from > 0) {
        C.layer = from - 1;
        new_ctx(0, from - 1);
        run_all(nullptr, &stream_out);
        stream_in = std::move(stream_out);
        have_stream = true;
    }

    const std::vector<stage_def> stages = {
        {1, {"hc_attn_down_inject"}, {"hc_attn_down_inject"}, false},
        {2, {"hc_attn_up"}, {"hc_attn_up"}, false},
        {3, {"attn_qkv_gate", "ssm_beta_alpha"}, {"attn_qkv_gate", "ssm_beta_alpha"}, false},
        {4, {"ssm_out"}, {"ssm_out"}, false},
        {5, {"hc_ffn_down_inject"}, {"hc_ffn_down_inject"}, false},
        {6, {"hc_ffn_up"}, {"hc_ffn_up"}, false},
        {7, {"ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp"}, {"ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp"}, false},
        {8, {"ffn_down_exps", "ffn_down_shexp"}, {"ffn_down_exps", "ffn_down_shexp"}, true},
    };

    if (quantize) {
        optiq_prefetch_layer(from, (int) qtype);          // the weights of the layer and their plain quantization, in the background
    }
    for (int L = from; L <= to; ++L) {
        const auto t_layer = std::chrono::steady_clock::now();
        if (quantize && L + 1 <= to) {
            optiq_prefetch_layer(L + 1, (int) qtype);     // the next layer's while this one runs (the CPU is idle during captures)
        }
        C.layer = L;
        C.prefix = "blk." + std::to_string(L) + ".";
        new_ctx(L, L);
        for (const stage_def & sd : stages) {
            bool all_there = true;
            for (const auto & w : sd.weights) {
                all_there = all_there && tmap.count(C.prefix + w + ".weight");
            }
            if (!all_there) {
                LOG_WRN("layer %d stage %d: tensors missing, the stage stays as loaded\n", L, sd.stage);
                continue;
            }
            optiq_dumps D;
            C.D = &D;
            C.want.clear();
            for (const auto & w : sd.weights) {
                C.want.insert(C.prefix + w + ".weight");
            }
            if (sd.moe) {
                C.want.insert("moe_weights");
                C.want.insert("shexp_gate");
            }
            C.only = sd.only;
            C.want_moe = sd.moe;
            const auto t0 = std::chrono::steady_clock::now();
            run_all(have_stream ? &stream_in : nullptr, nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            C.only.clear();
            C.want.clear();
            C.want_moe = false;
            if (!quantize) {
                const std::string sdir = dir + "/L" + std::to_string(L) + ".s" + std::to_string(sd.stage);
                std::filesystem::remove_all(sdir);
                std::filesystem::create_directories(sdir);
                save_dumps(D, sdir);
                LOG_INF("layer %d stage %d: captured in %.1f s, dumps in %s\n", L, sd.stage, std::chrono::duration<double>(t1 - t0).count(), sdir.c_str());
                continue;
            }
            std::map<std::string, std::vector<uint8_t>> q;
            if (optiq_run_stage(L, sd.stage, device, D, &q, out, (int) qtype) != 0) {
                LOG_ERR("layer %d stage %d failed\n", L, sd.stage);
                return 1;
            }
            const auto t2 = std::chrono::steady_clock::now();
            for (const auto & w : sd.weights) {
                const std::string name = C.prefix + w + ".weight";
                set_quant(tmap[name], qtype, q.at(name));
            }
            LOG_INF("layer %d stage %d: capture %.1f s, quantize %.1f s\n", L, sd.stage,
                    std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
            C.D = nullptr;
        }
        run_all(have_stream ? &stream_in : nullptr, &stream_out);
        stream_in = std::move(stream_out);
        have_stream = true;
        LOG_INF("layer %d done in %.1f s\n", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count());
    }
    llama_backend_free();
    return 0;
}
