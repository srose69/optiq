// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// optiq-quality: how far quantized models are from the reference, position by position. See docs/optiq-quality.md.
//
//   optiq-quality --ref-model model-bf16.gguf -m model-Q4_K_M.gguf [-m model-Q8_0.gguf ...] [-f corpus.txt | --prompts file]
//
// The reference model continues each prefix greedily for `gen` tokens (the built-in chat prompts, the prompts of a file, or n-seq windows of
// `prefix` tokens of a corpus) and stops at its end token; what it puts out at those positions (the state before the vocabulary and the room of
// the state, from which the logits follow) is kept in a file (--ref names it) that a later run uses without the reference model. Every model
// given with -m is run on the same tokens and compared with it at every position. One model: the full output of the run. Several: the tables.
//
// TV     the probability that the model picks another token than the reference at a position: 0.5 * sum |p - q|.
// CVaR   the mean of the worst 10 % and 1 % of the TV over the positions.
// LDD    logit distance delta: the move of the state before the vocabulary over its room to the nearest decision boundary,
//        |h' - h| / rho with rho = min_j (z_a - z_j) / |u_a - u_j|, as the geometric mean over the positions.
// Answer nats and the geometric means of TV and CVaR (x): -ln(1 - TV) per position, summed over an answer or averaged.
// Every prompt weighs one, whatever the length of its answer.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "default-prompts.h"
#include "quality-stats.h"
#include "../optiq-license.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <functional>
#include <numeric>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char ** environ;
#endif

static const char MAGIC[8] = { 'Q', 'L', 'T', 'Y', 'R', 'E', 'F', '8' };
static const char SIZE_MAGIC[8] = { 'Q', 'R', 'E', 'F', 'S', 'I', 'Z', 'E' };

struct reference_size {
    uint64_t bytes = 0, parameters = 0;
};

// Optional footer: old QLTYREF8 readers stop after the sequences and ignore it.
static bool read_reference_size(const std::string & path, reference_size & size) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() < std::streamoff(24)) { return false; }
    f.seekg(-24, std::ios::end);
    char magic[8];
    reference_size found;
    if (!f.read(magic, 8) || memcmp(magic, SIZE_MAGIC, 8) ||
        !f.read((char *) &found.bytes, sizeof found.bytes) ||
        !f.read((char *) &found.parameters, sizeof found.parameters) || !found.bytes || !found.parameters) { return false; }
    size = found;
    return true;
}

static void write_reference_size(std::ostream & f, const reference_size & size) {
    f.write(SIZE_MAGIC, 8);
    f.write((const char *) &size.bytes, sizeof size.bytes);
    f.write((const char *) &size.parameters, sizeof size.parameters);
}

struct options {
    std::string ref_model, ref, out, prompts;
    bool n_seq_given = false;    // --n-seq was named: without it the prompts are all taken
    bool chat_explicit = false;  // the user named --prompts or -f
    bool chat = false;          // the prefixes are chat prompts (--prompts, or the built-in ones when there is no text)
    std::vector<std::string> models;
    int prefix = 256, gen = 256, n_seq = 64;
    double ref_tail = 1e-4;     // the mass of the reference that a position may leave out of what it keeps
};

// the options of this tool are taken out of argv, the rest goes to the common parser (-m is ours: there may be several)
static void take_options(int & argc, char ** argv, options & o) {
    std::vector<char *> rest;
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if      (a == "-m" || a == "--model") { o.models.push_back(val()); }
        else if (a == "--ref-model")          { o.ref_model = val(); }
        else if (a == "--ref")                { o.ref = val(); }
        else if (a == "--out")                { o.out = val(); }
        else if (a == "--prompts")            { o.prompts = val(); }
        else if (a == "--ref-tail")           { o.ref_tail = atof(val()); }
        else if (a == "--prefix")             { o.prefix = atoi(val()); }
        else if (a == "--gen")                { o.gen = atoi(val()); }
        else if (a == "--n-seq")              { o.n_seq = atoi(val()); o.n_seq_given = true; }
        else                                  { rest.push_back(argv[i]); }
    }
    for (size_t i = 0; i < rest.size(); ++i) { argv[i] = rest[i]; }
    argc = (int) rest.size();
}

static std::string base_name(const std::string & path) {
    std::string b = path.substr(path.find_last_of('/') == std::string::npos ? 0 : path.find_last_of('/') + 1);
    if (b.size() > 5 && b.substr(b.size() - 5) == ".gguf") { b.resize(b.size() - 5); }
    return b;
}

// "1 h 12 m", "5 m 20 s": the time left of a loop that has done `done` of `total` in `elapsed` seconds
static std::string eta_text(double elapsed, int done, int total) {
    const long left = done > 0 ? (long) (elapsed / done * (total - done)) : 0;
    char buf[64];
    if (left >= 3600) { snprintf(buf, sizeof buf, "%ld h %02ld m", left / 3600, left % 3600 / 60); }
    else              { snprintf(buf, sizeof buf, "%ld m %02ld s", left / 60, left % 60); }
    return buf;
}

static double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The state that the last layer hands to the output matrix is the node result_norm of the graph. It is taken from there (an eval
// callback) and not from llama_get_embeddings: for a model whose graph carries a wider state than the one the output matrix reads
// (the hyper-connections of qwen4exp, n_embd_out = 4 n_embd) the embeddings of the context are not that vector. One row for every
// token the graph computed the norm of.
struct state_capture {
    std::vector<float> data;
    int width = 0, rows = 0;
    void reset() { data.clear(); width = 0; rows = 0; }
    // the state of the i-th output of the last decode, or of its batch position `pos` when the norm was computed for every token
    const float * of(int output, int pos, int n_tokens) const {
        const int row = rows == n_tokens ? pos : output;
        return row >= 0 && row < rows ? &data[(size_t) row * width] : nullptr;
    }
    const float * last() const { return rows > 0 ? &data[(size_t) (rows - 1) * width] : nullptr; }
};

static bool state_callback(struct ggml_tensor * t, bool ask, void * user) {
    if (strcmp(t->name, "result_norm") != 0) { return ask ? false : true; }
    if (ask) { return true; }
    auto * c = static_cast<state_capture *>(user);
    const size_t n = (size_t) ggml_nelements(t);
    const size_t at = c->data.size();
    c->data.resize(at + n);
    ggml_backend_tensor_get(t, c->data.data() + at, 0, n * sizeof(float));
    c->width = (int) t->ne[0];
    c->rows += (int) t->ne[1];
    return true;
}

static state_capture g_state;

static void clear_cache(llama_context * ctx) { llama_memory_clear(llama_get_memory(ctx), true); }

// ---------------------------------------------------------------- who quantized the file

// An export made with --optiq-dir carries general.quantized_by, quantize.optiq.version, quantize.optiq.tensors (the tensors whose
// rows came from the OptiQ search) and quantize.optiq.types (the types of those tensors); a stock file has none of them.
struct quantizer_info {
    bool optiq = false;
    long tensors = 0;
    std::string by, repo, version, types;
};

static quantizer_info read_quantizer(const llama_model * model) {
    quantizer_info q;
    auto get = [&](const char * key) {
        char buf[1024];
        const int n = llama_model_meta_val_str(model, key, buf, sizeof buf);
        return n >= 0 ? std::string(buf) : std::string();
    };
    q.by      = get("general.quantized_by");
    q.repo    = get("quantize.optiq.repo_url");
    q.version = get("quantize.optiq.version");
    q.types   = get("quantize.optiq.types");
    q.tensors = atol(get("quantize.optiq.tensors").c_str());
    q.optiq   = q.tensors > 0 || !q.version.empty();
    return q;
}

// ---------------------------------------------------------------- the output matrix of the reference, on the host

struct output_matrix {
    std::vector<float> w;     // V x D
    std::vector<float> norm;  // |u_j|
    std::vector<uint8_t> raw; // the tensor as it is in the model
    ggml_type type = GGML_TYPE_F32;
    int V = 0, D = 0;
};

static bool load_output_matrix(const llama_model * model, output_matrix & u) {
    const ggml_tensor * t = nullptr;
    for (const char * name : { "output.weight", "token_embd.weight" }) {   // the matrix of the vocabulary, tied or not
        for (const auto & kv : llama_internal_get_tensor_map(model)) {
            if (kv.first == name) { t = kv.second; break; }
        }
        if (t) { break; }
    }
    if (!t) { LOG_ERR("no output matrix in the model\n"); return false; }
    u.D = (int) t->ne[0];
    u.V = (int) t->ne[1];
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    u.w.resize((size_t) u.V * u.D);
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    const size_t row = ggml_row_size(t->type, u.D);
    if (t->type == GGML_TYPE_F32) {
        memcpy(u.w.data(), raw.data(), raw.size());
    } else {
        for (int j = 0; j < u.V; ++j) { tr->to_float(raw.data() + (size_t) j * row, &u.w[(size_t) j * u.D], u.D); }
    }
    u.type = t->type;
    u.raw = std::move(raw);
    u.norm.resize(u.V);
    for (int j = 0; j < u.V; ++j) {
        double n2 = 0;
        for (int k = 0; k < u.D; ++k) { const double x = u.w[(size_t) j * u.D + k]; n2 += x * x; }
        u.norm[j] = (float) std::sqrt(n2);
    }
    return true;
}

// rho of one position: the distance of the state to the nearest boundary of the cell of the top token, over every other token.
// A token far from the top in logits can still be the nearest boundary (its row may lie close to the row of the top token), so
// none is left out; one is skipped only when its bound cannot beat the best so far: |u_a - u_j| <= |u_a| + |u_j|, so its rho is
// at least margin / (|u_a| + |u_j|).
static double room(const float * z, int V, const output_matrix & u, int * top_out) {
    int a = 0;
    for (int i = 1; i < V; ++i) { if (z[i] > z[a]) { a = i; } }
    *top_out = a;
    const float * ua = &u.w[(size_t) a * u.D];
    double best = INFINITY;
    auto try_token = [&](int j) {
        const float * uj = &u.w[(size_t) j * u.D];
        float d2 = 0;
        for (int k = 0; k < u.D; ++k) { const float d = ua[k] - uj[k]; d2 += d * d; }
        const double rho = ((double) z[a] - z[j]) / std::sqrt((double) d2 + 1e-30);
        if (rho < best) { best = rho; }
    };
    // the strongest competitors first, so that the bound has something to cut with
    std::vector<int> top(64);
    {
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top.size() + 1, idx.end(), [&](int x, int y) { return z[x] > z[y]; });
        for (size_t i = 0; i < top.size(); ++i) { top[i] = idx[i + 1]; }
    }
    for (int j : top) { try_token(j); }
    for (int j = 0; j < V; ++j) {
        if (j == a) { continue; }
        const double margin = (double) z[a] - z[j];
        if (margin >= best * ((double) u.norm[a] + u.norm[j])) { continue; }
        try_token(j);
    }
    return best;
}

// ---------------------------------------------------------------- the logits of the reference from its states

// z = U h for a batch of positions: the output matrix times the states, on the best backend that has the operation. The logits of a
// model are U h (plus whatever the model adds after it, see the probe in make_reference), so the reference file keeps the states
// and the matrix once, not the logits of every position.
struct projector {
    ggml_backend_t be = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * U = nullptr, * H = nullptr, * Z = nullptr;
    ggml_cgraph * gf = nullptr;

    bool init(ggml_type type, const uint8_t * raw, size_t nbytes, int D, int V, int n) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        U = ggml_new_tensor_2d(ctx, type, D, V);
        H = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n);
        Z = ggml_mul_mat(ctx, U, H);                      // V x n
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, Z);
        for (enum ggml_backend_dev_type t : { GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_CPU }) {
            be = ggml_backend_init_by_type(t, nullptr);
            if (be && ggml_backend_dev_supports_op(ggml_backend_get_device(be), Z)) { break; }
            if (be) { ggml_backend_free(be); be = nullptr; }
        }
        if (!be) { return false; }
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) { return false; }
        ggml_backend_tensor_set(U, raw, 0, nbytes);
        return true;
    }
    void run(const float * h, float * z) {
        ggml_backend_tensor_set(H, h, 0, ggml_nbytes(H));
        ggml_backend_graph_compute(be, gf);
        ggml_backend_tensor_get(Z, z, 0, ggml_nbytes(Z));
    }
    ~projector() {
        if (buf) { ggml_backend_buffer_free(buf); }
        if (ctx) { ggml_free(ctx); }
        if (be)  { ggml_backend_free(be); }
    }
};

// ---------------------------------------------------------------- the reference: greedy continuation, its state and its room

// what makes a reference file valid for a run: the corpus, the shape of the windows and the model it was made with
static uint64_t reference_key(const std::string & text, const options & o, const std::string & model_path) {
    uint64_t h = std::hash<std::string>()(text);
    h = h * 1000003u ^ (uint64_t) o.prefix;
    h = h * 1000003u ^ (uint64_t) o.gen;
    h = h * 1000003u ^ (uint64_t) o.n_seq;
    h = h * 1000003u ^ std::hash<double>()(o.ref_tail);
    h = h * 1000003u ^ std::hash<std::string>()(base_name(model_path));
    return h;
}

static bool reference_valid(const std::string & path, uint64_t key, const options & o) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    int32_t hdr[6];
    double eps = 0;
    uint64_t k = 0;
    if (!f || !f.read(magic, 8) || memcmp(magic, MAGIC, 8) || !f.read((char *) hdr, sizeof hdr) || !f.read((char *) &eps, sizeof eps) || !f.read((char *) &k, sizeof k)) { return false; }
    return (key == 0 || k == key) && hdr[1] == o.prefix && hdr[2] == o.gen && (hdr[3] == o.n_seq || o.chat) && (hdr[5] == 1 || eps == o.ref_tail);     // key 0: no corpus given, the file is taken as it is
}

static void softmax(const float * z, int V, std::vector<double> & p) {
    double mx = z[0];
    for (int i = 1; i < V; ++i) { mx = std::max<double>(mx, z[i]); }
    double sum = 0;
    p.resize(V);
    for (int i = 0; i < V; ++i) { p[i] = std::exp(z[i] - mx); sum += p[i]; }
    for (int i = 0; i < V; ++i) { p[i] /= sum; }
}

static int make_reference(llama_context * ctx, const llama_model * model, const std::string & text, uint64_t key, const options & o) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    output_matrix u;
    if (!load_output_matrix(model, u)) { return 1; }
    const int D = u.D;                      // the state is as wide as the rows of the output matrix
    if (u.V != V) { LOG_ERR("the output matrix has %d rows, the model %d tokens\n", u.V, V); return 1; }

    // what the reference continues: windows of the corpus, all of --prefix tokens, or chat prompts (one a line), each as the model's
    // template renders it up to the start of the answer, of any length up to --prefix
    std::vector<std::vector<llama_token>> prefixes;
    if (o.chat) {
        std::ifstream pfile;
        std::istringstream pbuiltin(DEFAULT_PROMPTS);
        if (!o.prompts.empty()) {
            pfile.open(o.prompts);
            if (!pfile) { LOG_ERR("cannot read %s\n", o.prompts.c_str()); return 1; }
        }
        std::istream & pf = o.prompts.empty() ? static_cast<std::istream &>(pbuiltin) : static_cast<std::istream &>(pfile);
        auto tmpls = common_chat_templates_init(model, "");
        std::string line;
        int skipped = 0;
        const int most = o.n_seq_given ? o.n_seq : INT32_MAX;
        while ((int) prefixes.size() < most && std::getline(pf, line)) {
            if (line.empty()) { continue; }
            for (size_t at; (at = line.find("\\n")) != std::string::npos; ) { line.replace(at, 2, "\n"); }     // \n in a line is a new line
            common_chat_templates_inputs in;
            common_chat_msg m;
            m.role = "user";
            m.content = line;
            in.messages.push_back(m);
            in.add_generation_prompt = true;
            in.add_bos = add_bos;
            const common_chat_params r = common_chat_templates_apply(tmpls.get(), in);
            std::vector<llama_token> t = common_tokenize(ctx, r.prompt.str(), false, true);
            if ((int) t.size() > o.prefix) { ++skipped; continue; }
            prefixes.push_back(t);
        }
        if (skipped) { LOG_WRN("%d prompts are longer than --prefix %d tokens and are left out\n", skipped, o.prefix); }
        if (prefixes.empty()) { LOG_ERR("no prompt fits in %d tokens\n", o.prefix); return 1; }
    } else {
        std::vector<llama_token> corpus = common_tokenize(ctx, text, false);
        const int need = o.prefix - (add_bos ? 1 : 0);
        if ((int) corpus.size() < need * o.n_seq) {
            LOG_ERR("the corpus has %zu tokens, %d sequences of %d need %d (lower --n-seq or give a longer text)\n", corpus.size(), o.n_seq, o.prefix, need * o.n_seq);
            return 1;
        }
        const size_t stride = (corpus.size() - need) / o.n_seq;
        for (int s = 0; s < o.n_seq; ++s) {
            std::vector<llama_token> w;
            if (add_bos) { w.push_back(llama_vocab_bos(vocab)); }
            for (int k = 0; k < need; ++k) { w.push_back(corpus[s * stride + k]); }
            prefixes.push_back(w);
        }
    }
    const int n_seq = (int) prefixes.size();
    LOG_INF("%d sequences, %s\n", n_seq, o.chat ? (o.prompts.empty() ? "the built-in chat prompts" : "chat prompts of the file") : "windows of the text");
    common_batch batch(ctx);

    // the probe: are the logits of this model U h? (a model that scales them, adds a bias or caps them with a tanh is not, and then the
    // logits themselves have to be kept)
    bool projected = false;
    {
        clear_cache(ctx);
        batch.clear();
        const std::vector<llama_token> & w = prefixes[0];
        for (int k = 0; k < (int) w.size(); ++k) { batch.add(w[k], k, 0, k == (int) w.size() - 1); }
        g_state.reset();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
        const float * z = llama_get_logits_ith(ctx, -1);
        const float * h = g_state.last();
        if (!h || g_state.width != D) { LOG_ERR("no state of %d numbers in the graph (the node result_norm has %d)\n", D, g_state.width); return 1; }
        std::vector<float> zp(V);
        double worst = 0;
        for (int i = 0; i < V; ++i) {
            double t = 0;
            for (int k = 0; k < D; ++k) { t += (double) u.w[(size_t) i * D + k] * h[k]; }
            zp[i] = (float) t;
            worst = std::max(worst, std::fabs(t - z[i]));
        }
        // what matters is the distribution: the TV between softmax(z) and softmax(U h). The logits come out of a half precision product on
        // some backends, which is noise of the order of 1e-3 of a logit on the tokens that do not matter
        std::vector<double> pa, pb;
        softmax(z, V, pa);
        softmax(zp.data(), V, pb);
        double tv = 0;
        for (int i = 0; i < V; ++i) { tv += std::fabs(pa[i] - pb[i]); }
        tv *= 0.5;
        projected = tv <= 2e-4;
        LOG_INF("probe: TV between the logits and U h is %g (the largest |logit - U h| %g): %s\n", tv, worst,
                projected ? "the logits are projected from the states" : "the logits are kept (top tokens up to --ref-tail)");
    }
    std::ofstream f(o.ref, std::ios::binary);
    if (!f) { LOG_ERR("cannot write %s\n", o.ref.c_str()); return 1; }
    const int32_t hdr[6] = { V, o.prefix, o.gen, n_seq, D, projected ? 1 : 0 };
    f.write(MAGIC, 8);
    f.write((const char *) hdr, sizeof hdr);
    f.write((const char *) &o.ref_tail, sizeof o.ref_tail);
    f.write((const char *) &key, sizeof key);
    if (projected) {
        const int32_t type = (int32_t) u.type;
        const uint64_t nbytes = u.raw.size();
        f.write((const char *) &type, sizeof type);
        f.write((const char *) &nbytes, sizeof nbytes);
        f.write((const char *) u.raw.data(), u.raw.size());
    }

    // a position keeps its largest logits (their tokens and values) until the mass of the rest is at most ref_tail, and the log of the
    // sum of exp over the whole vocabulary: that gives p of every token kept and the mass of the rest, which is what TV and the flip need.
    // A confident position keeps a few tokens, a flat one thousands. (Only when the logits are not projected.)
    std::vector<int32_t> count(o.gen), idx, order(V);
    std::vector<float> val, lse(o.gen), hidden((size_t) o.gen * D), rho(o.gen);
    const auto t_ref = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seq; ++s) {
        const std::vector<llama_token> & prefix = prefixes[s];
        const int plen = (int) prefix.size();
        std::vector<llama_token> gen(o.gen, 0);
        std::fill(count.begin(), count.end(), 0);
        std::fill(lse.begin(), lse.end(), 0.0f);
        std::fill(hidden.begin(), hidden.end(), 0.0f);
        std::fill(rho.begin(), rho.end(), 0.0f);
        clear_cache(ctx);
        batch.clear();
        for (int k = 0; k < plen; ++k) { batch.add(prefix[k], k, 0, k == plen - 1); }
        g_state.reset();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
        for (int j = 0; j < o.gen; ++j) {
            const float * z = llama_get_logits_ith(ctx, -1);
            const float * h = g_state.last();
            if (!h || g_state.width != D) { LOG_ERR("no state of %d numbers in the graph\n", D); return 1; }
            memcpy(&hidden[(size_t) j * D], h, sizeof(float) * D);
            int a = 0;
            for (int i = 1; i < V; ++i) { if (z[i] > z[a]) { a = i; } }
            if (!projected) {
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int x, int y) { return z[x] > z[y]; });
                double sum = 0;
                for (int i = 0; i < V; ++i) { sum += std::exp((double) z[i] - z[order[0]]); }
                lse[j] = (float) (z[order[0]] + std::log(sum));
                double kept = 0;
                int n = 0;
                while (n < V && (n < 2 || 1.0 - kept > o.ref_tail)) {
                    kept += std::exp((double) z[order[n]] - z[order[0]]) / sum;
                    idx.push_back(order[n]);
                    val.push_back(z[order[n]]);
                    ++n;
                }
                count[j] = n;
            }
            rho[j] = (float) room(z, V, u, &a);
            gen[j] = (llama_token) a;
            if (j + 1 == o.gen || llama_vocab_is_eog(vocab, (llama_token) a)) { break; }     // the answer ends with its end token; what is after it is not measured
            batch.clear();
            batch.add(gen[j], plen + j, 0, true);
            g_state.reset();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
        }
        const int32_t pl = plen;
        f.write((const char *) &pl, sizeof pl);
        f.write((const char *) prefix.data(), sizeof(llama_token) * plen);
        f.write((const char *) gen.data(), sizeof(llama_token) * o.gen);
        if (!projected) {
            f.write((const char *) count.data(), sizeof(int32_t) * count.size());
            f.write((const char *) idx.data(), sizeof(int32_t) * idx.size());
            f.write((const char *) val.data(), sizeof(float) * val.size());
            f.write((const char *) lse.data(), sizeof(float) * lse.size());
        }
        f.write((const char *) hidden.data(), sizeof(float) * hidden.size());
        f.write((const char *) rho.data(), sizeof(float) * rho.size());
        idx.clear();
        val.clear();
        LOG_INF("reference sequence %d / %d, %.1f s each, left %s\n", s + 1, n_seq, seconds_since(t_ref) / (s + 1), eta_text(seconds_since(t_ref), s + 1, n_seq).c_str());
    }
    write_reference_size(f, { llama_model_size(model), llama_model_n_params(model) });
    if (!f) { LOG_ERR("cannot finish reference %s\n", o.ref.c_str()); return 1; }
    return 0;
}

// ---------------------------------------------------------------- one position

// the reference gives the K largest logits (tokens, values) and the log of the sum of exp over the vocabulary; the model under test
// gives all its logits. TV is summed over the K tokens, and the rest of the vocabulary counts by its mass: |q_rest - p_rest|, which is
// the sum over the rest when both put their mass on the same tokens, and p_rest (at most --ref-tail) is what it can be off by
static position compare_truncated(const int32_t * idx, const float * val, float lse, int K, const float * zq, int V, const float * h, const float * hq, int D,
                        double rho, std::vector<double> & q) {
    position r{};
    softmax(zq, V, q);
    int aq = 0;
    for (int i = 1; i < V; ++i) { if (zq[i] > zq[aq]) { aq = i; } }
    double tv = 0, psum = 0, qsum = 0;
    for (int i = 0; i < K; ++i) {
        const double p = std::exp((double) val[i] - lse);
        tv += std::fabs(p - q[idx[i]]);
        psum += p;
        qsum += q[idx[i]];
    }
    const double p_rest = std::max(0.0, 1.0 - psum), q_rest = std::max(0.0, 1.0 - qsum);
    tv += std::fabs(q_rest - p_rest);
    double dd = 0;
    for (int i = 0; i < D; ++i) { const double d = (double) hq[i] - h[i]; dd += d * d; }
    const int a = idx[0];
    r.tv = 0.5 * tv;
    r.flip = aq != a;
    r.move = std::sqrt(dd);
    r.rho = rho;
    r.ldd = r.move / std::max(rho, 1e-12);
    r.margin = (double) val[0] - val[1];
    r.dp = q[a] - std::exp((double) val[0] - lse);    // what the model gives to the reference's token more (or less) than the reference
    r.p_rest = p_rest;
    return r;
}

// the reference's logits are all there (projected from its states): TV over the whole vocabulary
static position compare_projected(const float * z, const float * zq, int V, const float * h, const float * hq, int D, double rho,
                             std::vector<double> & p, std::vector<double> & q) {
    position r{};
    softmax(z, V, p);
    softmax(zq, V, q);
    double tv = 0;
    int a = 0, a2 = -1, aq = 0;
    for (int i = 0; i < V; ++i) {
        tv += std::fabs(p[i] - q[i]);
        if (z[i] > z[a]) { a = i; }
        if (zq[i] > zq[aq]) { aq = i; }
    }
    for (int i = 0; i < V; ++i) { if (i != a && (a2 < 0 || z[i] > z[a2])) { a2 = i; } }
    double dd = 0;
    for (int i = 0; i < D; ++i) { const double d = (double) hq[i] - h[i]; dd += d * d; }
    r.tv = 0.5 * tv;
    r.flip = aq != a;
    r.move = std::sqrt(dd);
    r.rho = rho;
    r.ldd = r.move / std::max(rho, 1e-12);
    r.margin = (double) z[a] - z[a2];
    r.dp = q[a] - p[a];
    return r;
}

// ---------------------------------------------------------------- the statistics

// the error of a statistic over the sequences (the positions of a sequence are not independent)
template <class F>
static double bootstrap_sd(const std::vector<position> & P, int n_seq, F f) {
    std::vector<std::vector<const position *>> by(n_seq);
    for (const auto & p : P) { by[p.seq].push_back(&p); }
    std::mt19937 rng(1);
    std::vector<double> est;
    for (int b = 0; b < 200; ++b) {
        std::vector<position> sample;
        for (int k = 0; k < n_seq; ++k) {
            for (const position * p : by[rng() % n_seq]) { sample.push_back(*p); }
        }
        est.push_back(f(sample));
    }
    const double m = std::accumulate(est.begin(), est.end(), 0.0) / est.size();
    double v = 0;
    for (double e : est) { v += (e - m) * (e - m); }
    return std::sqrt(v / (est.size() - 1));
}

// everything the tables need from one model
struct result {
    std::string label;
    double gib = 0, bpw = 0;
    size_t n = 0, flips = 0, hard = 0, hard_n = 0;
    double tv = 0, tv_sd = 0, cvar = 0, cvar_sd = 0, cvar10 = 0, cvar10_sd = 0, ldd = 0, ldd_sd = 0, same = 0, same_sd = 0, dp = 0, dp_sd = 0, dp_c1 = 0;
    double tv_geo = 0, tv_geo_sd = 0, cvar10_geo = 0, cvar10_geo_sd = 0, cvar1_geo = 0, cvar1_geo_sd = 0, answer = 0, answer_sd = 0;      // the same TV as the geometric mean of the overlap, in x
    long optiq = 0;
    int n_seq = 0, preserved = 0;
};

// ---------------------------------------------------------------- one model against the reference

static int evaluate(llama_context * ctx, const llama_model * model, const std::string & label, const options & o, bool detail, result & res) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ifstream f(o.ref, std::ios::binary);
    char magic[8];
    int32_t hdr[6];
    double eps;
    uint64_t key;
    if (!f || !f.read(magic, 8) || memcmp(magic, MAGIC, 8) || !f.read((char *) hdr, sizeof hdr) || !f.read((char *) &eps, sizeof eps) || !f.read((char *) &key, sizeof key)) {
        LOG_ERR("not a reference file: %s\n", o.ref.c_str());
        return 1;
    }
    const int V = hdr[0], prefix = hdr[1], gen = hdr[2], n_seq = hdr[3], D = hdr[4];
    const bool projected = hdr[5] == 1;
    if (V != llama_vocab_n_tokens(vocab)) {
        LOG_ERR("%s has %d tokens, the reference %d\n", label.c_str(), llama_vocab_n_tokens(vocab), V);
        return 1;
    }
    std::ofstream out;
    if (!o.out.empty()) {
        out.open(o.out + "." + label + ".tsv");
        out << "seq\tpos\tflip\ttv\tldd\tmove\trho\tmargin\tdp\n";
    }
    common_batch batch(ctx);
    std::vector<position> P;
    std::vector<llama_token> prefix_tok, gen_tok(gen);
    std::vector<int32_t> count(gen), idx;
    std::vector<float> val, lse(gen), href((size_t) gen * D), rho(gen), zref;
    std::vector<double> p, q;
    const auto t_eval = std::chrono::steady_clock::now();
    projector proj;
    if (projected) {
        int32_t type;
        uint64_t nbytes;
        std::vector<uint8_t> raw;
        if (!f.read((char *) &type, sizeof type) || !f.read((char *) &nbytes, sizeof nbytes)) { LOG_ERR("the reference file is short\n"); return 1; }
        raw.resize(nbytes);
        if (!f.read((char *) raw.data(), nbytes)) { LOG_ERR("the reference file is short\n"); return 1; }
        if (!proj.init((ggml_type) type, raw.data(), nbytes, D, V, gen)) { LOG_ERR("cannot project the states on the vocabulary\n"); return 1; }
        zref.resize((size_t) gen * V);
    }
    for (int s = 0; s < n_seq; ++s) {
        int32_t plen = 0;
        f.read((char *) &plen, sizeof plen);
        if (!f || plen <= 0 || plen > prefix) { LOG_ERR("the reference file is damaged\n"); return 1; }
        prefix_tok.resize(plen);
        f.read((char *) prefix_tok.data(), sizeof(llama_token) * plen);
        f.read((char *) gen_tok.data(), sizeof(llama_token) * gen);
        if (!projected) {
            f.read((char *) count.data(), sizeof(int32_t) * count.size());
            const size_t total = std::accumulate(count.begin(), count.end(), (size_t) 0);
            idx.resize(total);
            val.resize(total);
            f.read((char *) idx.data(), sizeof(int32_t) * idx.size());
            f.read((char *) val.data(), sizeof(float) * val.size());
            f.read((char *) lse.data(), sizeof(float) * lse.size());
        }
        f.read((char *) href.data(), sizeof(float) * href.size());
        f.read((char *) rho.data(), sizeof(float) * rho.size());
        if (!f) { LOG_ERR("the reference file is short\n"); return 1; }
        // the answer of the reference ends at its first end token (included: the position that predicts it is measured); a file made
        // before the reference stopped there has tokens after it, which are not part of the answer
        int valid = gen;
        for (int j = 0; j < gen; ++j) { if (llama_vocab_is_eog(vocab, gen_tok[j])) { valid = j + 1; break; } }
        if (projected) { proj.run(href.data(), zref.data()); }       // the reference's logits: its states through the output matrix, in one batch
        clear_cache(ctx);
        // the prefix and the reference's own continuation, up to the token that predicts its last position
        batch.clear();
        const int n_tok = plen + valid - 1;
        for (int k = 0; k < n_tok; ++k) {
            batch.add(k < plen ? prefix_tok[k] : gen_tok[k - plen], k, 0, k >= plen - 1);
        }
        g_state.reset();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
        if (g_state.width != D) { LOG_ERR("%s: the state in the graph has %d numbers, the reference %d\n", label.c_str(), g_state.width, D); return 1; }
        size_t at = 0;
        for (int j = 0; j < valid; ++j) {
            const float * zq = llama_get_logits_ith(ctx, plen - 1 + j);
            const float * hq = g_state.of(j, plen - 1 + j, n_tok);
            if (!hq) { LOG_ERR("no state for the position %d\n", j); return 1; }
            position r = projected ? compare_projected(&zref[(size_t) j * V], zq, V, &href[(size_t) j * D], hq, D, rho[j], p, q)
                                   : compare_truncated(&idx[at], &val[at], lse[j], count[j], zq, V, &href[(size_t) j * D], hq, D, rho[j], q);
            if (!projected) { at += count[j]; }
            r.seq = s; r.pos = j;
            r.weight = 1.0 / valid;                         // every prompt weighs one, whatever the length of its answer
            r.lost = std::max(-r.dp, 0.0);
            r.nll = overlap_nll(r.tv);
            P.push_back(r);
            if (out.is_open()) {
                char line[256];
                snprintf(line, sizeof line, "%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n", s, j, r.flip, r.tv, r.ldd, r.move, r.rho, r.margin, r.dp);
                out << line;
            }
        }
        LOG_INF("%s: sequence %d / %d, %.1f s each, left %s\n", label.c_str(), s + 1, n_seq, seconds_since(t_eval) / (s + 1), eta_text(seconds_since(t_eval), s + 1, n_seq).c_str());
    }

    auto tv_mean = [](const std::vector<position> & v) { return 100 * weighted_mean(v, &position::tv); };
    auto tv_cvar1   = [](const std::vector<position> & v) { return 100 * weighted_cvar(v, &position::tv, 0.01); };
    auto tv_cvar01  = [](const std::vector<position> & v) { return 100 * weighted_cvar(v, &position::tv, 0.001); };
    auto tv_cvar10  = [](const std::vector<position> & v) { return 100 * weighted_cvar(v, &position::tv, 0.10); };
    auto geo_tv    = [](const std::vector<position> & v) { return std::exp(weighted_mean(v, &position::nll)); };
    auto geo_cvar10 = [](const std::vector<position> & v) { return std::exp(weighted_cvar(v, &position::nll, 0.10)); };
    auto answer_cost = [](const std::vector<position> & v) { return answer_nats(v); };
    auto geo_cvar1  = [](const std::vector<position> & v) { return std::exp(weighted_cvar(v, &position::nll, 0.01)); };
    auto ldd_geo = [](const std::vector<position> & v) { return weighted_geomean(v, &position::ldd); };
    auto ldd_cvar1  = [](const std::vector<position> & v) { return weighted_cvar(v, &position::ldd, 0.01); };
    auto same_top    = [](const std::vector<position> & v) { return 100 - flip_percent(v); };
    auto sd = [&](auto fn) { return bootstrap_sd(P, n_seq, fn); };
    auto qt = [&](double position::*fld, double x) { return weighted_quantile(P, fld, x); };

    size_t flips = 0, hard = 0, hard_n = 0, flips_below = 0;
    std::vector<bool> confident_flip(n_seq, false);
    for (const auto & r : P) {
        flips += r.flip;
        if (r.margin >= 1.0) {
            ++hard_n; hard += r.flip;
            if (r.flip) { confident_flip[r.seq] = true; }
        }
        flips_below += r.ldd < 1 && r.flip;
    }
    const quantizer_info qi = read_quantizer(model);

    res.label = label;
    res.gib = (double) llama_model_size(model) / (1024.0 * 1024.0 * 1024.0);
    res.bpw = 8.0 * (double) llama_model_size(model) / (double) llama_model_n_params(model);
    res.n = P.size(); res.flips = flips; res.hard = hard; res.hard_n = hard_n;
    res.n_seq = n_seq;
    res.preserved = (int) std::count(confident_flip.begin(), confident_flip.end(), false);
    res.tv = tv_mean(P);   res.tv_sd = sd(tv_mean);
    res.cvar = tv_cvar1(P);   res.cvar_sd = sd(tv_cvar1);
    res.cvar10 = tv_cvar10(P); res.cvar10_sd = sd(tv_cvar10);
    res.tv_geo = geo_tv(P);     res.tv_geo_sd = sd(geo_tv);
    res.cvar10_geo = geo_cvar10(P); res.cvar10_geo_sd = sd(geo_cvar10);
    res.cvar1_geo = geo_cvar1(P);   res.cvar1_geo_sd = sd(geo_cvar1);
    res.answer = answer_cost(P); res.answer_sd = sd(answer_cost);
    res.ldd = ldd_geo(P);  res.ldd_sd = sd(ldd_geo);
    res.same = same_top(P);    res.same_sd = sd(same_top);
    res.dp = mean_abs_dp(P);   res.dp_sd = sd(mean_abs_dp); res.dp_c1 = worst_lost_dp(P);
    res.optiq = qi.optiq ? qi.tensors : 0L;

    if (!detail) { return 0; }
    printf("\n====== optiq-quality: %s against %d sequences, up to %d positions each (the answer ends at its end token) = %zu positions, prefix %d tokens ======\n", label.c_str(), n_seq, gen, P.size(), prefix);
    if (qi.optiq) {
        printf("Quantizer     : OptiQ (version %s), %ld tensors with searched rows [%s]%s%s\n", qi.version.c_str(), qi.tensors, qi.types.c_str(),
               qi.repo.empty() ? "" : ", ", qi.repo.c_str());
    } else {
        printf("Quantizer     : stock ggml%s%s (no OptiQ metadata in the file)\n", qi.by.empty() ? "" : ", quantized_by ", qi.by.c_str());
    }
    printf("Mean    TV    : %9.4f \xc2\xb1 %8.4f %%\n", res.tv, res.tv_sd);
    printf("CVaR 10%% TV   : %9.4f \xc2\xb1 %8.4f %%\n", res.cvar10, res.cvar10_sd);
    printf("CVaR 1%% TV    : %9.4f \xc2\xb1 %8.4f %%\n", res.cvar, res.cvar_sd);
    printf("Geomean LDD   : %9.4f \xc2\xb1 %8.4f x\n", res.ldd, res.ldd_sd);
    printf("TV x          : %9.4f \xc2\xb1 %8.4f x\n", res.tv_geo, res.tv_geo_sd);
    printf("CVaR 10%% TV x : %9.4f \xc2\xb1 %8.4f x\n", res.cvar10_geo, res.cvar10_geo_sd);
    printf("CVaR 1%% TV x  : %9.4f \xc2\xb1 %8.4f x\n", res.cvar1_geo, res.cvar1_geo_sd);
    printf("Answer nats   : %9.4f \xc2\xb1 %8.4f   (e^-x is the chance that an answer stays on the reference's path)\n", res.answer, res.answer_sd);
    if (projected) {
        printf("Reference     : the logits are its states through the output matrix, all of them\n");
    } else {
        printf("Reference tail: what the reference left out of a position is at most %.6f of its mass (mean %.6f); that bounds the error of TV\n", weighted_quantile(P, &position::p_rest, 1.0), weighted_mean(P, &position::p_rest));
    }

    printf("\n====== TV, the chance of another token (%%) ======\n");
    printf("Mean    TV    : %9.4f \xc2\xb1 %8.4f\n", res.tv, res.tv_sd);
    printf("CVaR 10%% TV   : %9.4f \xc2\xb1 %8.4f\n", res.cvar10, res.cvar10_sd);
    printf("CVaR 1%% TV    : %9.4f \xc2\xb1 %8.4f\n", res.cvar, res.cvar_sd);
    printf("CVaR 0.1%% TV  : %9.4f \xc2\xb1 %8.4f\n", tv_cvar01(P), sd(tv_cvar01));
    printf("Maximum TV    : %9.4f\n", 100 * qt(&position::tv, 1.0));
    printf("99.9%%   TV    : %9.4f\n", 100 * qt(&position::tv, 0.999));
    printf("99.0%%   TV    : %9.4f\n", 100 * qt(&position::tv, 0.99));
    printf("90.0%%   TV    : %9.4f\n", 100 * qt(&position::tv, 0.90));
    printf("Median  TV    : %9.4f\n", 100 * qt(&position::tv, 0.5));

    printf("\n====== LDD, the move of the state over its room (x) ======\n");
    printf("Geomean LDD   : %9.4f \xc2\xb1 %8.4f\n", res.ldd, res.ldd_sd);
    printf("CVaR 1%% LDD   : %9.4f \xc2\xb1 %8.4f\n", ldd_cvar1(P), sd(ldd_cvar1));
    printf("Maximum LDD   : %9.4f\n", qt(&position::ldd, 1.0));
    printf("99.9%%   LDD   : %9.4f\n", qt(&position::ldd, 0.999));
    printf("99.0%%   LDD   : %9.4f\n", qt(&position::ldd, 0.99));
    printf("90.0%%   LDD   : %9.4f\n", qt(&position::ldd, 0.90));
    printf("Median  LDD   : %9.4f\n", qt(&position::ldd, 0.5));
    printf("LDD below 1   : %9.4f \xc2\xb1 %8.4f %%   (changed the token: %zu)\n", share_inside_room(P), sd(share_inside_room), flips_below);

    printf("\n====== Token statistics ======\n");
    printf("Same top token: %9.4f \xc2\xb1 %8.4f %%\n", res.same, res.same_sd);
    printf("Flipped tokens: %zu of %zu\n", flips, P.size());
    printf("  with a reference margin of 1 nat or more: %zu of %zu\n", hard, hard_n);
    printf("\n====== \xce\x94p of the reference's token, every position of the answer (percentage points; the CVaR is the worst 1 %% of the probability lost) ======\n");
    printf("Mean   |\xce\x94p|   : %9.4f \xc2\xb1 %8.4f\n", res.dp, res.dp_sd);
    printf("RMS     \xce\x94p    : %9.4f \xc2\xb1 %8.4f\n", rms_dp(P), sd(rms_dp));
    printf("CVaR 1%% \xce\x94p    : %9.4f \xc2\xb1 %8.4f   (the worst 1%% losses)\n", res.dp_c1, sd(worst_lost_dp));
    printf("preserved continuations: %s %d / %d\n", res.label.c_str(), res.preserved, res.n_seq);
    return 0;
}

// ---------------------------------------------------------------- the tables

static void print_tables(const std::vector<result> & rows, FILE * out = stdout) {
    size_t w = 5;
    for (const auto & r : rows) { w = std::max(w, r.label.size()); }
    fprintf(out, "\n====== optiq-quality: %zu positions per model, TV and CVaR in %%, LDD in x, lower is better ======\n", rows[0].n);
    fprintf(out, "%-*s %-12s %8s %7s  %17s  %17s  %17s  %19s  %15s\n", (int) w, "model", "quantizer", "GiB", "bpw", "Mean TV", "CVaR 10% TV", "CVaR 1% TV", "Geomean LDD", "Same top %");
    for (const auto & r : rows) {
        char qz[32];
        if (r.optiq > 0) { snprintf(qz, sizeof qz, "OptiQ (%ld)", r.optiq); } else { snprintf(qz, sizeof qz, "stock"); }
        fprintf(out, "%-*s %-12s %8.3f %7.3f  %8.4f \xc2\xb1 %6.4f  %8.4f \xc2\xb1 %6.4f  %8.4f \xc2\xb1 %6.4f  %9.4f \xc2\xb1 %7.4f  %7.3f \xc2\xb1 %5.3f\n", (int) w, r.label.c_str(), qz, r.gib, r.bpw,
               r.tv, r.tv_sd, r.cvar10, r.cvar10_sd, r.cvar, r.cvar_sd, r.ldd, r.ldd_sd, r.same, r.same_sd);
    }
    fprintf(out, "\n====== optiq-quality: TV as the geometric mean of the overlap 1 - TV, 1 is the reference, in x, lower is better ======\n");
    fprintf(out, "%-*s  %17s  %17s  %17s  %17s\n", (int) w, "model", "TV x", "CVaR 10% TV x", "CVaR 1% TV x", "Answer nats");
    for (const auto & r : rows) {
        fprintf(out, "%-*s  %8.4f \xc2\xb1 %6.4f  %8.4f \xc2\xb1 %6.4f  %8.4f \xc2\xb1 %6.4f  %8.4f \xc2\xb1 %6.4f\n", (int) w, r.label.c_str(), r.tv_geo, r.tv_geo_sd, r.cvar10_geo, r.cvar10_geo_sd, r.cvar1_geo, r.cvar1_geo_sd, r.answer, r.answer_sd);
    }
    fprintf(out, "\n====== optiq-quality: flipped tokens, and how far the tokens that were not flipped moved (percentage points of probability) ======\n");
    fprintf(out, "%-*s  %20s  %17s  %19s  %14s\n", (int) w, "model", "Flipped", "of them margin>=1", "Mean |\xce\x94p|", "CVaR 1% \xce\x94p");
    for (const auto & r : rows) {
        char f1[64], f2[64];
        snprintf(f1, sizeof f1, "%zu / %zu (%.2f %%)", r.flips, r.n, 100.0 * r.flips / r.n);
        snprintf(f2, sizeof f2, "%zu / %zu", r.hard, r.hard_n);
        fprintf(out, "%-*s  %20s  %17s  %8.4f \xc2\xb1 %7.4f  %14.4f\n", (int) w, r.label.c_str(), f1, f2, r.dp, r.dp_sd, r.dp_c1);
    }
    for (const auto & r : rows) {
        fprintf(out, "preserved continuations: %s %d / %d\n", r.label.c_str(), r.preserved, r.n_seq);
    }
}

// The numbers of the image, for the terminal: the six charts and the table of sizes and token changes against the reference (row 00).
// The chance of a whole answer is tiny, so it is counted per a thousand, a million, ... answers: the first of them that makes the best one 1 or more.
static void print_image_tables(const std::vector<result> & rows, const reference_size & ref) {
    size_t w = 5;
    for (const auto & r : rows) { w = std::max(w, r.label.size()); }
    double best = 0;
    for (const auto & r : rows) { best = std::max(best, std::exp(-r.answer)); }
    double per = 1e3;
    const char * per_name = "thousand";
    static const std::pair<double, const char *> units[] = { { 1e6, "million" }, { 1e9, "billion" }, { 1e12, "trillion" }, { 1e15, "quadrillion" } };
    for (const auto & u : units) { if (best * per >= 1) { break; } per = u.first; per_name = u.second; }
    char on_path[48];
    snprintf(on_path, sizeof on_path, "On path per %s", per_name);
    printf("\n====== the charts of the image ======\n");
    printf("%-*s  %17s  %19s  %12s  %12s  %9s  %16s\n", (int) w, "model", "Preserved %", on_path, "CVaR 10% TV", "CVaR 1% TV", "LDD", "Confident flips %");
    for (const auto & r : rows) {
        char kept[48];
        snprintf(kept, sizeof kept, "%.2f (%d/%d)", 100.0 * r.preserved / r.n_seq, r.preserved, r.n_seq);
        fprintf(stdout, "%-*s  %17s  %19.3g  %12.2f  %12.2f  %9.2f  %16.2f\n", (int) w, r.label.c_str(), kept, std::exp(-r.answer) * per, r.cvar10, r.cvar, r.ldd, r.hard_n ? 100.0 * r.hard / r.hard_n : 0.0);
    }
    printf("\n====== the table of the image: size and token changes against the reference ======\n");
    printf("%-*s  %8s  %7s  %24s  %22s  %17s  %20s\n", (int) w, "model", "GiB", "bpw", "Flipped / all", "Flipped / margin>=1", "Preserved", "Worst 1% lost p (pp)");
    if (ref.bytes) {
        char kept[48];
        snprintf(kept, sizeof kept, "100.00 (%d/%d)", rows[0].n_seq, rows[0].n_seq);
        printf("%-*s  %8.2f  %7.2f  %24s  %22s  %17s  %20s\n", (int) w, "BF16", (double) ref.bytes / (1024.0 * 1024.0 * 1024.0), 8.0 * ref.bytes / ref.parameters, "0.00 % (0)", "0.00 % (0)", kept, "0.00");
    }
    for (const auto & r : rows) {
        char all[64], conf[64], kept[48];
        snprintf(all, sizeof all, "%.2f %% (%zu)", 100.0 * r.flips / r.n, r.flips);
        snprintf(conf, sizeof conf, "%.2f %% (%zu)", r.hard_n ? 100.0 * r.hard / r.hard_n : 0.0, r.hard);
        snprintf(kept, sizeof kept, "%.2f (%d/%d)", 100.0 * r.preserved / r.n_seq, r.preserved, r.n_seq);
        printf("%-*s  %8.2f  %7.2f  %24s  %22s  %17s  %20.2f\n", (int) w, r.label.c_str(), r.gib, r.bpw, all, conf, kept, -r.dp_c1);
    }
}

// The renderer reads the same tables that are printed to the terminal.
static bool plot_results(const std::vector<result> & rows, const options & o) {
    const std::string prefix = o.out.empty() ? "optiq-quality" : o.out;
    const std::string summary = prefix + ".summary.log";
    const std::string png = prefix + ".png";
    FILE * f = fopen(summary.c_str(), "w");
    if (!f) { LOG_ERR("cannot write %s: %s\n", summary.c_str(), strerror(errno)); return false; }
    reference_size size;
    if (read_reference_size(o.ref, size)) {
        fprintf(f, "reference size: %llu bytes, %llu parameters\n", (unsigned long long) size.bytes, (unsigned long long) size.parameters);
    }
    print_tables(rows, f);
    const bool written = !ferror(f);
    const int closed = fclose(f);
    if (!written || closed) { LOG_ERR("cannot finish %s\n", summary.c_str()); return false; }

    const char * script = OPTIQ_QUALITY_PLOT_SOURCE;
    if (!std::ifstream(script).good()) { script = OPTIQ_QUALITY_PLOT_INSTALLED; }
    const char * command[] = { "python3", script, summary.c_str(), "-o", png.c_str(), nullptr };
    fflush(stdout);
#ifdef _WIN32
    const intptr_t status = _spawnvp(_P_WAIT, command[0], command);
    const bool ok = status == 0;
#else
    pid_t pid;
    const int error = posix_spawnp(&pid, command[0], nullptr, nullptr, const_cast<char **>(command), environ);
    if (error) { LOG_ERR("cannot start Python renderer: %s; results: %s\n", strerror(error), summary.c_str()); return false; }
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    const bool ok = waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
    if (!ok) { LOG_ERR("evaluation completed, but PNG generation failed; results: %s\n", summary.c_str()); }
    return ok;
}

int main(int argc, char ** argv) {
    if (optiq_print_licenses(argc, argv)) {
        return 0;
    }
    std::setlocale(LC_NUMERIC, "C");
    options o;
    take_options(argc, argv, o);
    if (o.models.empty() || (o.ref_model.empty() && o.ref.empty())) {
        fprintf(stderr, "usage: optiq-quality --ref-model reference.gguf -m quantized.gguf [-m another.gguf ...] -f corpus.txt\n"
                        "  the reference is made for the run and dropped; --ref file keeps it, and the next run on the same text uses it\n"
                        "  --n-seq 64 --prefix 256 --gen 256   the windows;  --out prefix   TSV files, prefix.summary.log and prefix.png\n"
                        "  after evaluation Python renders the PNG (default optiq-quality.png)\n"
                        "  --prompts file   chat prompts, one a line, in place of windows of the corpus (the model's template, the answer is continued)\n"
                        "  --ref-tail 1e-4   the mass of the reference that a position may leave out of what it keeps (bounds the error of TV)\n");
        return 1;
    }
    common_params params;
    if (!o.out.empty()) {
        std::error_code error;
        const auto parent = std::filesystem::path(o.out).parent_path();
        if (!parent.empty()) { std::filesystem::create_directories(parent, error); }
        if (error) { LOG_ERR("cannot create output directory: %s\n", error.message().c_str()); return 1; }
    }
    params.escape = false;
    common_init();
    // the common parser wants a model; the real ones are loaded one after the other below
    std::vector<std::string> args(argv, argv + argc);
    args.push_back("-m");
    args.push_back(o.ref_model.empty() ? o.models[0] : o.ref_model);
    std::vector<char *> cargs;
    for (auto & a : args) { cargs.push_back(a.data()); }
    int cargc = (int) cargs.size();
    if (!common_params_parse(cargc, cargs.data(), params, LLAMA_EXAMPLE_PERPLEXITY)) { return 1; }
    const int n_tok = o.prefix + o.gen;
    params.n_ctx = n_tok;
    params.n_batch = std::max(params.n_batch, n_tok);
    params.n_ubatch = std::max(params.n_ubatch, n_tok);
    params.n_ubatch = params.n_batch = std::max(params.n_batch, params.n_ubatch);
    params.n_parallel = 1;
    params.cb_eval = state_callback;               // the state before the vocabulary is taken from the graph
    params.cb_eval_user_data = &g_state;
    llama_backend_init();
    llama_numa_init(params.numa);

    // the reference: made for the run. Without --ref it goes to a temporary file that is removed at the end; with --ref the file stays,
    // and a later run on the same text uses it (no corpus, and the reference model is not loaded)
    struct temp_file {
        std::string path;
        ~temp_file() { if (!path.empty()) { std::remove(path.c_str()); } }
    } temp;
    if (!o.ref_model.empty()) {
        const bool keep = !o.ref.empty();
        if (!keep) { o.ref = "optiq-quality-" + std::to_string((long) getpid()) + ".qref"; temp.path = o.ref; }
        o.chat_explicit = !o.prompts.empty() || !params.prompt.empty();
        o.chat = !o.prompts.empty() || params.prompt.empty();      // no text to cut windows from: chat prompts, the built-in ones unless --prompts
        std::string source = params.prompt;
        if (!o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            source = "prompts:" + std::string(std::istreambuf_iterator<char>(pf), std::istreambuf_iterator<char>());
        } else if (params.prompt.empty()) {
            source = std::string("prompts:") + DEFAULT_PROMPTS;
        }
        const uint64_t key = (source.empty() || (o.ref_model.empty())) ? 0 : reference_key(source, o, o.ref_model);
        if (keep && reference_valid(o.ref, (params.prompt.empty() && o.prompts.empty() && !o.chat_explicit) ? 0 : key, o)) {
            LOG_INF("the reference %s is there, used as it is\n", o.ref.c_str());
        } else {
            params.model.path = o.ref_model;
            auto init = common_init_from_params(params);
            if (!init->model() || !init->context()) { LOG_ERR("unable to load %s\n", o.ref_model.c_str()); return 1; }
            LOG_INF("making the reference with %s\n", o.ref_model.c_str());
            if (make_reference(init->context(), init->model(), params.prompt, key, o)) { return 1; }
        }
    }

    std::vector<result> rows;
    for (const auto & path : o.models) {
        params.model.path = path;
        auto init = common_init_from_params(params);
        if (!init->model() || !init->context()) { LOG_ERR("unable to load %s\n", path.c_str()); return 1; }
        result res;
        if (evaluate(init->context(), init->model(), base_name(path), o, o.models.size() == 1, res)) { return 1; }
        rows.push_back(res);
    }
    reference_size size;
    if (rows.size() > 1) {
        if (read_reference_size(o.ref, size)) { printf("reference size: %llu bytes, %llu parameters\n", (unsigned long long) size.bytes, (unsigned long long) size.parameters); }
        print_tables(rows);
        print_image_tables(rows, size);
    }
    return plot_results(rows, o) ? 0 : 1;
}
