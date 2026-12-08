// OptiQ over layers in one process: the model is loaded once, the quantized residual stream is carried from layer to
// layer, the inputs of every stage are captured in memory (nothing goes through files), several sequences are decoded
// in one batch, and the quantized tensors are swapped into the loaded model, so nothing is reloaded between stages and layers
//
// usage: optiq-layer -m shard1.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model shard1 [--ol-model shard2 ...]
//            [--ol-from 0] [--ol-to <last layer>] [--ol-seqs <the whole vocabulary>] [--ol-chunks 100] [--ol-out rows] [--ol-seed 1] [--ol-par 4]
//            [--ol-type q2_K|q3_K|q4_K|q5_K|q6_K|q4_0|q4_1|q5_0|q5_1|q8_0]   the quantization type (q4_K)
//            [--ol-recipe recipe.yaml]   the type and method of every tensor (llama-quantize --recipe-out writes one)
//            [--ol-no-quant --ol-dir dir]   only capture: the inputs of every stage are written to <dir>/L<layer>.s<stage>/
//
// the sample set is sequences of tokens cut from random permutations of the vocabulary (control tokens excluded, BOS in
// front; by default enough of them for every token to appear once, ol-seqs for a number of your own) and ol-chunks chunks of the text file; every position of every sequence is one sample of the state the
// layer sees. ol-par sequences are decoded together (one batch of ol-par * c tokens, a sequence id each). For every
// layer the stages of optiq_run_stage run in graph order; before a stage the layer is run over the whole sample set with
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
#include "../arch/arch.h"
#include "../recipe/recipe-yaml.h"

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
    std::set<std::string> only;    // the weights of the stage (full tensor names)
    bool want_moe = false;
    bool want_out = false;
    const std::vector<float> * inject = nullptr;
    std::map<std::string, std::vector<float>> extra;      // the streams of the further injection nodes of the batch (optiq_blk<j>)
    std::vector<float> out;
    // how many times a dump was taken in this batch; a weight a graph uses `visits` times (the core layers of a looped model run
    // once per pass, with the same weights) is dumped on every use
    std::map<std::string, int> seen;
    int visits = 1;
    // a looped model: the nodes of the later passes are named after the cache slot (n_phys and up), not the layer
    int n_phys = 0, loop_start = 0, loop_end = 0;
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

static const optiq_arch * A = nullptr;          // the architecture of the loaded model (its stages and graph nodes)

// true when the stage has everything it needs from this batch: the graph can stop
static bool stage_done() {
    if (C.want_out || C.want.empty()) {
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

static std::vector<uint8_t> raw(const ggml_tensor * t) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// the node a is appended to the dump `key` (created on the first batch)
static void dump_node(const std::string & key, const ggml_tensor * a) {
    int & n_seen = C.seen[key];
    if (n_seen >= C.visits) {
        return;
    }
    ++n_seen;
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

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    if (!C.extra.empty() && !strncmp(t->name, "optiq_blk", 9)) {
        const auto it = C.extra.find(t->name);
        if (it != C.extra.end()) {
            if (ask) {
                return true;
            }
            if (ggml_nbytes(t) != it->second.size() * sizeof(float)) {
                LOG_ERR("the kept stream has %zu floats, the node %s of the graph %zu\n", it->second.size(), t->name, (size_t) ggml_nelements(t));
                exit(1);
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
                exit(1);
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
            C.out.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, C.out.data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const bool is_weights = C.want_moe && node_of_layer(t->name, A->moe_weights_node);
    if (is_weights || (C.want_moe && !A->shexp_gate_node.empty() && node_of_layer(t->name, A->shexp_gate_node))) {
        if (ask) {
            return true;
        }
        const bool weighted = is_weights;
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
    if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) {
        LOG_WRN("%s: input not contiguous f32, skipped\n", name.c_str());
        C.seen[name] = C.visits;
        return true;
    }
    const ggml_tensor * ids_t = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    const auto same = C.by_ptr.find(a);
    if (same != C.by_ptr.end() && same->second.ids == ids_t) {
        C.D->mem[name] = C.D->mem[same->second.name];      // the same node: one dump
        ++C.seen[name];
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

// true when the rows of the tensor had to be padded (the graph of the loaded context has to be built again)
static bool set_quant(ggml_tensor * t, ggml_type type, const std::vector<uint8_t> & q) {
    const int64_t ne0_before = t->ne[0];
    t->type  = type;
    t->ne[0] = (t->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);   // rows padded to whole blocks
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    return t->ne[0] != ne0_before;
}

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

    int from = 0, to = -1, n_seqs = 0, n_chunks = 100, seed = 1, device = -1, par = 4;   // device -1: all devices
    bool quantize = true;
    std::string dir = "/dev/shm/ol", out = "rows", qtype_name = "q4_K", recipe_path;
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
        else if (a == "--ol-recipe" && i + 1 < argc) recipe_path = argv[++i];
        else if (a == "--ol-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ol-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--ol-model" && i + 1 < argc) g_models.push_back(argv[++i]);
        else if (a == "--ol-no-quant") quantize = false;
        else args.push_back(argv[i]);
    }
    const std::map<std::string, ggml_type> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                      {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
                                                      {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q8_0", GGML_TYPE_Q8_0} };
    if (!types.count(qtype_name)) {
        fprintf(stderr, "unknown --ol-type %s (q2_K q3_K q4_K q5_K q6_K q4_0 q4_1 q5_0 q5_1 q8_0)\n", qtype_name.c_str());
        return 1;
    }
    ggml_type qtype = types.at(qtype_name);

    // the recipe (YAML): the type of every tensor it names; a tensor whose type is not a K type, or whose method is plain or keep,
    // is left to the vanilla quantizer (llama-quantize --optiq-dir), the others are searched by OptiQ with that type
    std::map<std::string, int> recipe_types;
    std::set<std::string> recipe_skip;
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
        auto is_k = [](int t) {          // the types the search does: the K types and the legacy blocks of 32
            return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
                   t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0;
        };
        if (!rc.default_type.empty()) {
            const int t = type_by_name(rc.default_type);
            if (t >= 0 && is_k(t)) qtype = (ggml_type) t;
        }
        for (const recipe_entry & e : rc.tensors) {
            const int t = type_by_name(e.type);
            if (t < 0) {
                fprintf(stderr, "recipe: unknown type '%s' for %s\n", e.type.c_str(), e.name.c_str());
                return 1;
            }
            const std::string method = e.method.empty() ? (is_k(t) ? "optiq" : "plain") : e.method;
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
            const std::vector<llama_token> tokens = common_tokenize(init->context(), params.prompt, false, true);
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
    using streams = std::vector<std::vector<float>>;
    auto run_all = [&](const streams * in, streams * outs, const std::map<std::string, const streams *> * extra = nullptr) {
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
            C.extra.clear();
            if (extra) {
                for (const auto & kv : *extra) {
                    std::vector<float> & v = C.extra[kv.first];
                    for (size_t k = 0; k < ns; ++k) {
                        v.insert(v.end(), (*kv.second)[c0 + k].begin(), (*kv.second)[c0 + k].end());
                    }
                }
            }
            C.seen.clear();
            C.by_ptr.clear();
            C.out.clear();
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tb1 = clk();
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());   // a stopped graph answers 2: the stage has what it needs
            const auto tb2 = clk();
            t_build += sec(tb0, tb1); t_proc += sec(tb1, tb2);
            C.inject = nullptr;
            C.extra.clear();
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
    const int bs = (A->blocks && !loop_mode) ? (int) hp.attn_res_block_size : 0;   // attention residuals over blocks: the inputs of the block starts
    std::set<int> retain;
    for (int L = from; L <= to; ++L) {
        if (first_for(L) < L) {
            retain.insert(first_for(L));
        }
        for (int j = 1; bs > 0 && j * bs < L; ++j) {
            retain.insert(j * bs);
        }
    }
    std::map<int, std::vector<std::vector<float>>> kept;       // the streams entering the layers of `retain`
    std::vector<std::vector<float>> stream_in, stream_out;
    bool have_stream = false;
    for (int s : retain) {
        if (s < from && s > 0) {                                // before the first layer of the run: from the bf16 model
            C.layer = s - 1;
            new_ctx(0, s - 1);
            run_all(nullptr, &kept[s]);
        }
    }
    if (from > 0 && !loop_mode) {
        C.layer = from - 1;
        new_ctx(0, from - 1);
        run_all(nullptr, &stream_out);
        stream_in = std::move(stream_out);
        have_stream = true;
    }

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
        if (retain.count(L)) {
            kept[L] = stream_in;                                // empty at layer 0: the graph starts from the embeddings
        }
        C.visits = loop_mode && L >= loop_start && L < loop_end ? loop_count : 1;
        const int start = loop_mode ? 0 : first_for(L);
        const std::vector<std::vector<float>> * enter = nullptr;   // the stream the graph of this layer starts from
        if (loop_mode) {
            enter = nullptr;
        } else if (start == L) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start > 0) {
            enter = &kept[start];
        }
        std::map<std::string, const streams *> blocks_in;      // the streams entering the block starts below this layer
        for (int j = 1; bs > 0 && j * bs < L; ++j) {
            blocks_in["optiq_blk" + std::to_string(j)] = &kept[j * bs];
        }
        const int stop = loop_mode ? -1 : L;                    // a looped graph is not cut: it ends when the stage has what it needs
        new_ctx(start, stop);
        for (size_t si = 0; si < A->stages.size(); ++si) {
            const optiq_stage & sd = A->stages[si];
            const int stage = (int) si + 1;
            std::vector<std::string> present;                      // the weights of the stage this layer has
            for (const auto & w : sd.weights) {
                if (tmap.count(C.prefix + w + ".weight")) {
                    present.push_back(w);
                }
            }
            if (present.empty()) {
                continue;
            }
            optiq_dumps D;
            C.D = &D;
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
            C.want_moe = sd.group;
            const auto t0 = std::chrono::steady_clock::now();
            run_all(enter, nullptr, &blocks_in);
            const auto t1 = std::chrono::steady_clock::now();
            C.only.clear();
            C.want.clear();
            C.want_moe = false;
            if (!quantize) {
                const std::string sdir = dir + "/L" + std::to_string(L) + ".s" + std::to_string(stage);
                std::filesystem::remove_all(sdir);
                std::filesystem::create_directories(sdir);
                save_dumps(D, sdir);
                LOG_INF("layer %d stage %d: captured in %.1f s, dumps in %s\n", L, stage, std::chrono::duration<double>(t1 - t0).count(), sdir.c_str());
                continue;
            }
            std::map<std::string, std::vector<uint8_t>> q;
            if (optiq_run_stage(L, stage, device, D, &q, out, (int) qtype) != 0) {
                LOG_ERR("layer %d stage %d failed\n", L, stage);
                return 1;
            }
            const auto t2 = std::chrono::steady_clock::now();
            bool padded = false;
            for (const auto & w : present) {
                const std::string name = C.prefix + w + ".weight";
                const auto it = q.find(name);
                if (it != q.end()) {
                    const ggml_type tq = (ggml_type) optiq_type_of(name);
                    padded = set_quant(tmap[name], tq, it->second) || padded;
                    done_tensors.push_back({ name, ggml_type_name(tq), "optiq" });
                }
            }
            if (padded) {
                new_ctx(start, stop);                           // the graph reads the padded widths
            }
            LOG_INF("layer %d stage %d: capture %.1f s, quantize %.1f s\n", L, stage,
                    std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
            C.D = nullptr;
        }
        if (!loop_mode) {                                      // (a looped model runs from the embeddings every time)
            run_all(enter, &stream_out, &blocks_in);
            stream_in = std::move(stream_out);
            have_stream = true;
        }
        LOG_INF("layer %d done in %.1f s\n", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count());
    }
    // the recipe of the run, in the form llama-quantize reads (--recipe): the tensors OptiQ quantized with their types, merged
    // with what an earlier run into the same directory wrote (the export takes the rows of all of them)
    {
        const std::string path = out + "/optiq.yaml";
        recipe old;
        std::string err;
        std::map<std::string, recipe_entry> all;
        int l0 = from, l1 = to;
        if (recipe_read(path, old, err)) {
            for (const recipe_entry & e : old.tensors) all[e.name] = e;
            const auto it = old.meta.find("layers");
            int a = 0, b = 0;
            if (it != old.meta.end() && sscanf(it->second.c_str(), "%d-%d", &a, &b) == 2) { l0 = std::min(l0, a); l1 = std::max(l1, b); }
        }
        for (const recipe_entry & e : done_tensors) all[e.name] = e;
        std::ofstream f(path);
        f << "# OptiQ recipe: the tensors the search quantized, rows in <name>.q (llama-quantize --optiq-dir)\n"
          << "version: 1\ndefault_type: " << ggml_type_name(qtype) << "\nlayers: " << l0 << "-" << l1 << "\n"
          << "sequences: " << n_seqs << "\nchunks: " << n_chunks << "\nseq_len: " << seq_len << "\nseed: " << seed << "\ntensors:\n";
        for (const auto & kv : all) {
            f << "  - {name: " << kv.second.name << ", type: " << kv.second.type << ", method: " << kv.second.method << "}\n";
        }
        LOG_INF("recipe of the run: %s (%zu tensors)\n", path.c_str(), all.size());
    }
    llama_backend_free();
    return 0;
}
