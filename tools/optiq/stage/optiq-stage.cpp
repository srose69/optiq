// OptiQ for one stage of one layer: quantize the weights of the stage to q4_K with optiq-engine against the inputs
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
#include "gguf.h"
#include "imatrix-loader.h"
#include "optiq-engine.h"
#include "../arch/arch.h"
#include "optiq-fmt.h"
#include "optiq-stage.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct wtensor {
    std::string name;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;     // ne0 is padded with zero channels to whole blocks of its type (ne0_orig before)
    int64_t ne0_orig = 0;
    std::vector<float> data;          // ne2 x ne1 x ne0
};

std::vector<std::string> g_models;

static const optiq_arch * g_arch = nullptr;     // the architecture of the model: its stages and graph nodes

void optiq_set_arch(const optiq_arch * a) { g_arch = a; }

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
        default:             return OQ_Q4_K;
    }
}

// fn(begin, end) over contiguous ranges of [0, n) on all hardware threads
template <class F>
static void par_for(int64_t n, F fn, int64_t min_chunk = 1) {
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), n / std::max<int64_t>(min_chunk, 1)));
    if (nt <= 1) {
        fn((int64_t) 0, n);
        return;
    }
    std::vector<std::thread> th;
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

static bool load_weight(const std::string & name, wtensor & w) {
    for (const std::string & path : g_models) {
        ggml_context * ctx = nullptr;
        gguf_init_params ip = { true, &ctx };
        gguf_context * g = gguf_init_from_file(path.c_str(), ip);
        if (!g) continue;
        const int64_t id = gguf_find_tensor(g, name.c_str());
        if (id < 0) { gguf_free(g); ggml_free(ctx); continue; }
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        w.name = name; w.ne0 = t->ne[0]; w.ne1 = t->ne[1]; w.ne2 = t->ne[2];
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        const size_t ne = (size_t) ggml_nelements(t);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (!read_par(path, off, raw.data(), raw.size())) { gguf_free(g); ggml_free(ctx); return false; }
        w.data.resize(ne);
        const auto * tr = ggml_get_type_traits(t->type);
        if (t->type == GGML_TYPE_F32) memcpy(w.data.data(), raw.data(), ne * 4);
        else {
            // whole rows per task so that block types convert on block boundaries
            const int64_t row = t->ne[0], nrow = (int64_t) ne / row, tsz = ggml_row_size(t->type, row);
            par_for(nrow, [&](int64_t b, int64_t e) { tr->to_float(raw.data() + b * tsz, w.data.data() + b * row, (e - b) * row); });
        }
        gguf_free(g); ggml_free(ctx);
        w.ne0_orig = w.ne0;
        const int64_t blck = ggml_blck_size((ggml_type) type_for(name));      // 256 for the K types, 32 for the legacy ones
        if (w.ne0 % blck != 0) {
            // the K-quants store whole super-blocks: the rows are padded with zero channels (the inputs get the same zero
            // channels, so the padded weights change neither the output error nor its Gram matrix)
            const int64_t n0 = (w.ne0 + blck - 1) / blck * blck, rows = w.ne1 * w.ne2;
            std::vector<float> padded((size_t) rows * n0, 0.0f);
            par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(padded.data() + r * n0, w.data.data() + r * w.ne0, (size_t) w.ne0 * 4); });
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
    const int64_t rows = (int64_t) d.X.size() / d.C;
    std::vector<float> padded((size_t) rows * n, 0.0f);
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
    std::vector<uint8_t> plain;           // quantize_chunk without an imatrix of all rows of w (experts one after the other)
};
static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, std::vector<uint8_t> & out, int qt);
static std::mutex g_prep_mu;
static std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> g_prep;
static std::vector<std::future<void>> g_prep_threads;

static std::shared_ptr<prepared> prepare_tensor(const std::string & name) {
    auto p = std::make_shared<prepared>();
    if (!load_weight(name, p->w)) return nullptr;
    p->qt = type_for(name);
    quantize_rows(p->w.data.data(), p->w.ne1 * p->w.ne2, p->w.ne0, nullptr, p->plain, p->qt);
    return p;
}

static void put_tensor(const std::string & name, std::shared_ptr<prepared> p) {
    std::promise<std::shared_ptr<prepared>> pr;
    pr.set_value(std::move(p));
    std::lock_guard<std::mutex> lk(g_prep_mu);
    g_prep[name] = pr.get_future().share();
}

static std::shared_ptr<prepared> take_tensor(const std::string & name) {
    std::shared_future<std::shared_ptr<prepared>> f;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        auto it = g_prep.find(name);
        if (it != g_prep.end()) { f = it->second; g_prep.erase(it); }
    }
    return f.valid() ? f.get() : prepare_tensor(name);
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
        d.X.resize(bytes / 4);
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
        const int64_t stride = (per - d.nu) / (nt - 1);
        d.ids.resize(ish.size() * nt * d.nu);
        par_for((int64_t) ish.size(), [&](int64_t b0, int64_t b1) {
            for (int64_t bch = b0; bch < b1; ++bch)
                for (int64_t t = 0; t < nt; ++t)
                    for (int64_t k = 0; k < d.nu; ++k) d.ids[(bch * nt + t) * d.nu + k] = raw[bch * per + t * stride + k];
        });
    }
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

// where the quantized rows go: memory for the caller, files when asked
struct sink {
    std::map<std::string, std::vector<uint8_t>> * mem = nullptr;
    std::string dir;
};

static void write_file(const std::string & path, const void * p, size_t n);

static void emit(sink & k, const std::string & name, std::vector<uint8_t> && q) {
    if (!k.dir.empty()) write_file(k.dir + "/" + name + ".q", q.data(), q.size());
    if (k.mem) (*k.mem)[name] = std::move(q);
}

static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, std::vector<uint8_t> & out, int qt) {
    const size_t rs = ggml_row_size((ggml_type) qt, n);
    out.resize(rs * nrow);
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    const int64_t chunks = (nrow + 63) / 64;                 // no more threads than there are chunks of rows
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), chunks));
    auto work = [&]() {
        for (int64_t r; (r = next.fetch_add(64)) < nrow; ) {
            const int64_t m = std::min<int64_t>(64, nrow - r);
            ggml_quantize_chunk((ggml_type) qt, x + r * n, out.data() + r * rs, 0, m, n, imat);
        }
    };
    for (int64_t i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto & t : th) t.join();
}

static void dequant(const uint8_t * q, int64_t nrow, int64_t n, std::vector<float> & out, int qt) {
    out.resize(nrow * n);
    ggml_get_type_traits((ggml_type) qt)->to_float(q, out.data(), nrow * n);
}

static void write_file(const std::string & path, const void * p, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(p, 1, n, f);
    fclose(f);
}

struct result {
    std::vector<uint8_t> blocks;
    optiq_report rep{};
};

static std::vector<float> diag_m2(const float * A, int64_t T, int n);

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
    std::shared_ptr<const std::vector<float>> A;
    std::vector<float> m2;
    int64_t T = 0;
    uint64_t id = 0;
};

static std::atomic<uint64_t> g_share_id{0};

static std::shared_ptr<inputs> make_inputs(std::shared_ptr<const std::vector<float>> A, int n) {
    auto p = std::make_shared<inputs>();
    p->A = std::move(A);
    p->T = (int64_t) p->A->size() / n;
    p->id = ++g_share_id;
    if (p->T > 0) p->m2 = diag_m2(p->A->data(), p->T, n);
    return p;
}

// the two q4_K starting points of a slice
struct starts_t {
    const uint8_t * plain = nullptr;      // the plain quantization of the rows (prepared ahead)
    std::vector<uint8_t> s_mse;
};

static starts_t make_starts(const float * x, int64_t R, int n, const inputs & in, const uint8_t * plain, int qt) {
    starts_t st;
    st.plain = plain;
    if (in.T > 0) quantize_rows(x, R, n, in.m2.data(), st.s_mse, qt);
    return st;
}

static std::vector<float> diag_m2(const float * A, int64_t T, int n) {
    std::vector<double> s(n, 0);
    std::mutex mu;
    par_for(T, [&](int64_t b, int64_t e) {
        std::vector<double> loc(n, 0);
        for (int64_t t = b; t < e; ++t) for (int l = 0; l < n; ++l) loc[l] += (double) A[t * n + l] * A[t * n + l];
        std::lock_guard<std::mutex> lk(mu);
        for (int l = 0; l < n; ++l) s[l] += loc[l];
    }, 256);
    std::vector<float> d(n);
    for (int l = 0; l < n; ++l) d[l] = (float) (s[l] / std::max<int64_t>(T, 1));
    return d;
}

static void merge_report(optiq_report & tot, const optiq_report & r) {
    tot.start_broken += r.start_broken; tot.end_broken += r.end_broken; tot.k2 += r.k2;
    tot.dmax = std::max(tot.dmax, r.dmax); tot.passes = std::max(tot.passes, r.passes); tot.j_iters += r.j_iters;
}

// one slice against its own output on one device
static bool run_slice(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, int device, int qt) {
    const void * starts[2] = { st.s_mse.data(), st.plain };
    optiq_slice sl{};
    sl.x = x; sl.nrow = R; sl.n = n; sl.A = in.A->data(); sl.T = in.T;
    sl.starts = starts; sl.n_starts = 2; sl.device = device; sl.share_id = in.id; sl.type = oq_type_of(qt);
    res.blocks.resize(ggml_row_size((ggml_type) qt, n) * R);
    auto t0 = std::chrono::steady_clock::now();
    const int rc = optiq_engine_run(&sl, res.blocks.data(), &res.rep);
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc == 0;
}

// a big tensor: its rows are independent, every device takes a share of them
static bool run_split(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, const std::vector<int> & devs, int qt) {
    const int64_t nd = (int64_t) devs.size();
    if (nd < 2 || R < 256) return run_slice(x, R, n, in, st, res, secs, devs[0], qt);
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    res.blocks.resize(rb * R);
    std::vector<optiq_report> reps(nd);
    std::vector<int> rcs(nd, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int64_t d = 0; d < nd; ++d) th.emplace_back([&, d]() {
        const int64_t r0 = R * d / nd, r1 = R * (d + 1) / nd;
        const void * starts[2] = { st.s_mse.data() + r0 * rb, st.plain + r0 * rb };
        optiq_slice sl{};
        sl.x = x + (size_t) r0 * n; sl.nrow = r1 - r0; sl.n = n; sl.A = in.A->data(); sl.T = in.T;
        sl.starts = starts; sl.n_starts = 2; sl.device = devs[d]; sl.type = oq_type_of(qt);
        rcs[d] = optiq_engine_run(&sl, res.blocks.data() + r0 * rb, &reps[d]);
    });
    for (auto & t : th) t.join();
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.rep = {};
    for (int64_t d = 0; d < nd; ++d) { if (rcs[d]) return false; merge_report(res.rep, reps[d]); }
    return true;
}

static void report(const std::string & name, const char * what, const optiq_report & r, int64_t rows, double secs) {
    printf("%-34s %-10s rows %6lld  broken rows %5lld -> %5lld  mean kappa2 %.4e  max|D|/t %.3f  passes %d  J batches %d  %.1f s\n",
           name.c_str(), what, (long long) rows, (long long) r.start_broken, (long long) r.end_broken, r.k2 / std::max<int64_t>(rows, 1),
           r.dmax, r.passes, r.j_iters, secs);
    fflush(stdout);
}

struct item {
    std::shared_ptr<prepared> pw;
    wtensor w;
    int qt = 0;
    std::shared_ptr<dumpf> d;
    std::vector<uint8_t> all_q;
};

// stages 1 to 7: every tensor against its own output; the experts of a tensor are independent slices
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
            emit(out, it.pw->w.name, std::vector<uint8_t>(it.pw->plain));
            continue;
        }
        it.qt = it.pw->qt;
        it.w = std::move(it.pw->w);
        pad_dump(*it.d, it.w.ne0);
        if (it.w.ne2 == 1 && getenv("OPTIQ_ROWS")) it.w.ne1 = std::min<int64_t>(it.w.ne1, atoll(getenv("OPTIQ_ROWS")));
        items.push_back(std::move(it));
    }
    if (items.empty()) return 0;
    // single tensors; the ones fed by the same dump (gate and up of the shared expert) share inputs, A and its Gram matrix
    std::map<const dumpf *, std::shared_ptr<inputs>> shared;
    for (item & it : items) {
        if (it.w.ne2 != 1) continue;
        const int n = (int) it.w.ne0;
        auto & inp = shared[it.d.get()];
        if (!inp) inp = make_inputs(std::shared_ptr<const std::vector<float>>(it.d, &it.d->X), n);
        const starts_t st = make_starts(it.w.data.data(), it.w.ne1, n, *inp, it.pw->plain.data(), it.qt);
        result res;
        double secs;
        if (!run_split(it.w.data.data(), it.w.ne1, n, *inp, st, res, secs, devs, it.qt)) { fprintf(stderr, "engine failed on %s\n", it.w.name.c_str()); return 1; }
        report(it.w.name, "", res.rep, it.w.ne1, secs);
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
            const int64_t ntok = (int64_t) dp->X.size() / n;
            for (int64_t t = 0; t < ntok; ++t) {
                for (int64_t k = 0; k < dp->nu; ++k) {
                    const int32_t e = dp->ids[t * dp->nu + k];
                    if (er[e].empty() || er[e].back() != t) er[e].push_back(t);
                }
            }
        }
        for (int i : ex) items[i].all_q.resize((size_t) E * items[i].w.ne1 * ggml_row_size((ggml_type) items[i].qt, n));
        std::vector<optiq_report> tot(items.size());
        std::vector<double> esecs(items.size(), 0.0);
        // seconds the workers spend per phase, all workers added (OPTIQ_PROFILE)
        std::atomic<long long> ph_gather{0}, ph_inputs{0}, ph_starts{0}, ph_engine{0};
        auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return (long long) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
        std::mutex mu;
        std::atomic<int64_t> next{0}, done{0};
        std::atomic<bool> failed{false};
        const auto t_all = std::chrono::steady_clock::now();
        auto work = [&](int widx) {
            const int dev = devs[widx % devs.size()];
            while (!failed) {
                const int64_t e = next.fetch_add(1);
                if (e >= E) break;
                std::map<const dumpf *, std::shared_ptr<inputs>> mine;
                for (int i : ex) {
                    item & it = items[i];
                    const int64_t R = it.w.ne1;
                    const float * x = it.w.data.data() + (size_t) e * R * n;
                    auto & inp = mine[it.d.get()];
                    if (!inp) {
                        const auto tg0 = std::chrono::steady_clock::now();
                        const auto & rows = erm[it.d.get()][e];
                        auto A = std::make_shared<std::vector<float>>();
                        A->reserve(rows.size() * n);
                        for (int64_t t : rows) A->insert(A->end(), it.d->X.begin() + t * n, it.d->X.begin() + (t + 1) * n);
                        const auto tg1 = std::chrono::steady_clock::now();
                        inp = make_inputs(A, n);
                        ph_gather += us(tg0, tg1); ph_inputs += us(tg1, std::chrono::steady_clock::now());
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    const size_t rbytes = (size_t) R * ggml_row_size((ggml_type) it.qt, n);
                    const starts_t st = make_starts(x, R, n, *inp, it.pw->plain.data() + (size_t) e * rbytes, it.qt);
                    ph_starts += us(ts0, std::chrono::steady_clock::now());
                    const auto te0 = std::chrono::steady_clock::now();
                    result res;
                    double secs = 0;
                    if (inp->T == 0) {
                        res.blocks.assign(st.plain, st.plain + rbytes);   // an expert the sample set never reached
                    } else if (!run_slice(x, R, n, *inp, st, res, secs, dev, it.qt)) {
                        fprintf(stderr, "engine failed on %s expert %lld\n", it.w.name.c_str(), (long long) e);
                        failed = true;
                        break;
                    }
                    ph_engine += us(te0, std::chrono::steady_clock::now());
                    memcpy(it.all_q.data() + (size_t) e * R * ggml_row_size((ggml_type) it.qt, n), res.blocks.data(), res.blocks.size());
                    std::lock_guard<std::mutex> lk(mu);
                    if (inp->T > 0) merge_report(tot[i], res.rep);
                    esecs[i] += secs;
                }
                const int64_t dn = ++done;
                if (dn % 32 == 0) { fprintf(stderr, "%s: expert %lld/%lld  %.1f s\n", items[ex[0]].w.name.c_str(), (long long) dn, (long long) E,
                                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count()); fflush(stderr); }
            }
            optiq_engine_release();
        };
        std::vector<std::thread> th;
        // CPU (starts) and GPU (descent) were both about half busy with two workers per device: four keep both fed
        const size_t per_dev = getenv("OPTIQ_WORKERS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_WORKERS"))) : 4;
        for (size_t w = 0; w < per_dev * devs.size(); ++w) th.emplace_back(work, (int) w);
        for (auto & t : th) t.join();
        if (failed) return 1;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        if (getenv("OPTIQ_PROFILE"))
            fprintf(stderr, "experts: wall %.1f s; worker seconds: gather %.1f, moments %.1f, starts %.1f, engine call %.1f (%zu workers)\n", wall,
                    ph_gather / 1e6, ph_inputs / 1e6, ph_starts / 1e6, ph_engine / 1e6, th.size());
        for (int i : ex) report(items[i].w.name, "experts", tot[i], items[i].w.ne1 * items[i].w.ne2, wall);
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
        put_tensor(name_sh, pws);
        pws = nullptr;
    }
    wd = std::move(pwd->w);
    if (has_sh) ws = std::move(pws->w);
    auto dd = get_dump(D, wd.name), ds = has_sh ? get_dump(D, ws.name) : nullptr;
    auto dw = get_dump(D, "moe_weights"), dg = has_sh ? get_dump(D, "shexp_gate") : nullptr;
    if (!dd || !dw || (has_sh && !ds)) { fprintf(stderr, "missing group dumps\n"); return 1; }
    pad_dump(*dd, wd.ne0);
    if (has_sh) pad_dump(*ds, ws.ne0);
    if (has_sh && !dg) {                                         // an ungated shared expert: factor 1
        dg = std::make_shared<optiq_dump>();
        dg->C = 1;
        dg->X.assign(ds->X.size() / ds->C, 1.0f);
    }
    const int n = (int) wd.ne0;
    const int64_t R = wd.ne1;                    // output channels
    const int64_t E = wd.ne2, NU = dd->nu;
    const int64_t M = E + (has_sh ? 1 : 0);                            // members: the routed experts, then the shared expert
    const int64_t TA = (int64_t) dw->X.size() / NU;                    // all tokens
    if ((int64_t) dd->X.size() / n != TA * NU || (has_sh && (int64_t) dg->X.size() != TA)) {
        fprintf(stderr, "group dump sizes do not match: rows %lld tokens %lld weights %lld gate %lld\n", (long long) (dd->X.size() / n),
                (long long) TA, (long long) dw->X.size(), (long long) (dg ? dg->X.size() : 0));
        return 1;
    }
    if (getenv("OPTIQ_VERBOSE")) {
        auto nf = [](const std::vector<float> & v) { int64_t c = 0; for (float x : v) c += !std::isfinite(x); return c; };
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
    for (int64_t t = 0; t < TA; ++t) for (int64_t k = 0; k < NU; ++k) erows[dd->ids[t * NU + k]].push_back(t * NU + k);
    auto member_x = [&](int64_t m) { return m < E ? wd.data.data() + (size_t) m * R * n : ws.data.data(); };

    const size_t per_dev = getenv("OPTIQ_SHARDS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_SHARDS"))) : 2;
    const int64_t S = std::max<int64_t>(1, std::min<int64_t>((int64_t) (per_dev * devs.size()), R / 64));
    struct sweep_stat { double k2 = 0, dmax = 0, secs = 0; int64_t brk = 0, sb = 0, eb = 0; };
    std::vector<std::vector<std::vector<uint8_t>>> qshard(S, std::vector<std::vector<uint8_t>>(M));
    std::vector<std::array<sweep_stat, 2>> stat(S);
    std::atomic<bool> failed{false};
    const auto t_all = std::chrono::steady_clock::now();
    const double t_load = std::chrono::duration<double>(t_all - t_enter).count();

    auto shard = [&](int64_t si) {
        const int device = devs[si % devs.size()];
        const int64_t r0 = R * si / S, r1 = R * (si + 1) / S, Rs = r1 - r0;
        auto & qcur = qshard[si];
        // the members differ in the width of their inputs (the routed experts and the shared expert have their own hidden widths)
        auto nm = [&](int64_t m) { return m < E ? (int) wd.ne0 : (int) ws.ne0; };
        auto qm = [&](int64_t m) { return m < E ? pwd->qt : pws->qt; };                    // and the type of its quantization
        auto xs = [&](int64_t m) { return member_x(m) + (size_t) r0 * nm(m); };        // the rows of this shard
        // what a member needs on the host; built by a task that runs while the device works on the member before
        struct memb {
            std::vector<float> Aown, c, err;
            std::vector<int32_t> tok;
            const float * A = nullptr;
            int64_t T = 0;
        };
        auto make_memb = [&](int64_t m, bool init) {
            const int n = nm(m);
            memb mb;
            if (m < E) {
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.Aown.resize((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                for (int64_t i = 0; i < mb.T; ++i) {
                    memcpy(mb.Aown.data() + (size_t) i * n, dd->X.data() + (size_t) rows[i] * n, (size_t) n * 4);
                    mb.c[i] = dw->X[rows[i]];
                    mb.tok[i] = (int32_t) (rows[i] / NU);
                }
                mb.A = mb.Aown.data();
            } else {
                mb.T = TA;
                mb.A = ds->X.data();
                mb.c = dg->X;
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            }
            if (mb.T == 0) {
                if (qcur[m].empty()) quantize_rows(xs(m), Rs, n, nullptr, qcur[m], qm(m));
                return mb;
            }
            if (init) {
                // start of the member: the imatrix path with E a^2 of its inputs, and its error
                const std::vector<float> m2 = diag_m2(mb.A, mb.T, n);
                quantize_rows(xs(m), Rs, n, m2.data(), qcur[m], qm(m));
                std::vector<float> xq;
                dequant(qcur[m].data(), Rs, n, xq, qm(m));
                mb.err.resize((size_t) Rs * n);
                const float * x = xs(m);
                par_for((int64_t) mb.err.size(), [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) mb.err[i] = xq[i] - x[i]; }, 1 << 16);
            }
            return mb;
        };

        optiq_group * gY = optiq_group_create(device, Rs, TA);       // the bf16 output of the group, for t_r
        optiq_group * gD = optiq_group_create(device, Rs, TA);       // the error of the group
        if (!gY || !gD) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) Rs, (long long) TA); failed = true; return; }
        {
            // the host side of the members (gather, imatrix start, its error) runs a few members ahead of the device
            std::deque<std::future<memb>> ahead;
            int64_t issued = 0;
            auto fill = [&]() { while (ahead.size() < 6 && issued < M) ahead.push_back(std::async(std::launch::async, make_memb, issued++, true)); };
            fill();
            for (int64_t m = 0; m < M && !failed; ++m) {
                memb mb = ahead.front().get();
                ahead.pop_front();
                fill();
                if (mb.T == 0) continue;
                const int n = nm(m);
                if (optiq_group_add(gY, mb.A, mb.T, n, xs(m), Rs, mb.c.data(), mb.tok.data(), 1.0f) ||
                    optiq_group_add(gD, mb.A, mb.T, n, mb.err.data(), Rs, mb.c.data(), mb.tok.data(), 1.0f)) { failed = true; break; }
            }
        }
        if (failed) return;
        if (si == 0) fprintf(stderr, "group: load %.1f s, built at %.1f s\n", t_load, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
        std::vector<float> tsig(Rs);
        {
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gY, s2.data(), mx.data())) { failed = true; return; }
            for (int64_t r = 0; r < Rs; ++r) tsig[r] = (float) sqrt(s2[r] / (double) TA);
            optiq_group_free(gY);
        }
        for (int sweep = 0; sweep < 2 && !failed; ++sweep) {
            optiq_report tot{};
            double secs_tot = 0;
            std::future<memb> next = std::async(std::launch::async, make_memb, M - 1, false);
            for (int64_t m = M - 1; m >= 0 && !failed; --m) {              // the shared expert first, then the experts
                memb mb = next.get();
                if (m > 0) next = std::async(std::launch::async, make_memb, m - 1, false);
                if (mb.T == 0) continue;
                const int n = nm(m);
                const size_t rb = ggml_row_size((ggml_type) qm(m), n);
                const uint8_t * plain = (m < E ? pwd->plain.data() + (size_t) m * R * rb : pws->plain.data()) + (size_t) r0 * rb;
                const void * starts[2] = { qcur[m].data(), plain };
                optiq_slice sl{};
                sl.group = gD; sl.tok = mb.tok.data();
                sl.x = xs(m); sl.nrow = Rs; sl.n = n; sl.A = mb.A; sl.T = mb.T; sl.c = mb.c.data(); sl.t = tsig.data();
                sl.starts = starts; sl.n_starts = 2; sl.device = device; sl.type = oq_type_of(qm(m));
                result res;
                res.blocks.resize(ggml_row_size((ggml_type) qm(m), n) * Rs);
                auto t0 = std::chrono::steady_clock::now();
                if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) { fprintf(stderr, "engine failed on member %lld\n", (long long) m); failed = true; break; }
                secs_tot += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tot.start_broken += res.rep.start_broken; tot.end_broken += res.rep.end_broken;
                qcur[m] = std::move(res.blocks);
            }
            if (failed) break;
            // the group after the sweep: kappa2 and broken rows of the MoE output
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gD, s2.data(), mx.data())) { failed = true; break; }
            sweep_stat & st = stat[si][sweep];
            for (int64_t r = 0; r < Rs; ++r) {
                st.k2 += s2[r] / (double) TA;
                st.brk += mx[r] > tsig[r];
                st.dmax = std::max(st.dmax, mx[r] / tsig[r]);
            }
            st.sb = tot.start_broken; st.eb = tot.end_broken; st.secs = secs_tot;
        }
        optiq_group_free(gD);
        optiq_engine_release();
    };
    std::vector<std::thread> th;
    for (int64_t si = 0; si < S; ++si) th.emplace_back(shard, si);
    for (auto & t : th) t.join();
    if (failed) return 1;
    for (int sweep = 0; sweep < 2; ++sweep) {
        double k2 = 0, dmax = 0, secs = 0;
        int64_t brk = 0, sb = 0, eb = 0;
        for (int64_t si = 0; si < S; ++si) {
            const sweep_stat & st = stat[si][sweep];
            k2 += st.k2; brk += st.brk; sb += st.sb; eb += st.eb; dmax = std::max(dmax, st.dmax); secs = std::max(secs, st.secs);
        }
        printf("group sweep %d: MoE output rows %lld  mean kappa2 %.4e  rows with a broken token %lld  max|D|/t %.3f  member broken rows %lld -> %lld  %.1f s (%lld shards)\n",
               sweep, (long long) R, k2 / R, (long long) brk, dmax, (long long) sb, (long long) eb, secs, (long long) S);
    }
    printf("group: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    fflush(stdout);
    // the rows of a member: the shards one after the other
    std::vector<uint8_t> all_q;
    for (int64_t m = 0; m < E; ++m) for (int64_t si = 0; si < S; ++si) all_q.insert(all_q.end(), qshard[si][m].begin(), qshard[si][m].end());
    emit(out, wd.name, std::move(all_q));
    if (has_sh) {
        std::vector<uint8_t> sh;
        for (int64_t si = 0; si < S; ++si) sh.insert(sh.end(), qshard[si][E].begin(), qshard[si][E].end());
        emit(out, ws.name, std::move(sh));
    } else if (!name_sh.empty()) {
        if (run_plain_stage({ st.weights[1] }, L, devs, D, out)) return 1;
    }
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
    g_prep_threads.push_back(std::async(std::launch::async, [jobs = std::move(jobs)]() mutable {
        for (auto & j : jobs) {
            try { j.second.set_value(prepare_tensor(j.first)); } catch (...) { j.second.set_value(nullptr); }
        }
    }));
}

int optiq_run_stage(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, std::vector<uint8_t>> * qout,
                    const std::string & out_dir, int qtype) {
    g_qtype = qtype;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    if (!g_arch || stage < 1 || stage > (int) g_arch->stages.size()) { fprintf(stderr, "bad stage %d\n", stage); return 1; }
    const optiq_stage & st = g_arch->stages[stage - 1];
    const std::vector<int> devs = devices_for(device);
    sink out;
    out.mem = qout;
    out.dir = out_dir;
    const int rc = st.group ? run_group_stage(L, st, devs, dumps, out) : run_plain_stage(st.weights, L, devs, dumps, out);
    optiq_engine_trim();                    // the pools keep what the stage allocated (the sizes differ from stage to stage): give it back
    return rc;
}

#ifndef OPTIQ_STAGE_NO_MAIN
int main(int argc, char ** argv) {
    int layer = 0, stage = 0, device = -1;
    std::string dump, out, baseline, imat_path, qtype = "q4_K";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") g_models.push_back(argv[++i]);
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
            std::vector<uint8_t> q, all_q;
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
                quantize_rows(w.data.data() + (size_t) e * w.ne1 * w.ne0, w.ne1, w.ne0, im, q, g_qtype);
                all_q.insert(all_q.end(), q.begin(), q.end());
            }
            write_file(out + "/" + w.name + ".q", all_q.data(), all_q.size());
            printf("%-34s %s %lld x %lld x %lld\n", w.name.c_str(), baseline.c_str(), (long long) w.ne2, (long long) w.ne1, (long long) w.ne0);
        }
        return 0;
    }

    optiq_dumps D;
    D.dir = dump;
    return optiq_run_stage(layer, stage, device, D, nullptr, out, g_qtype);
}
#endif
