// layer sensitivity by noise injection: how much KL divergence at the logits one unit of relative error at the
// output of layer l costs, w_l in KLD(l, eps) ~ w_l * eps^2
//
// usage: llama-layer-sens -m model-bf16.gguf -f text.txt -c 512 -ngl 99 --qs-chunks 8 --qs-eps 0.02,0.05,0.1 --qs-out sens
//
// the full model runs; the eval callback adds gaussian noise to the l_last node of one layer, per token and per hc
// stream with the std of eps times the rms of that vector, the first token of a chunk included
// the rows go to <out>.csv: layer, eps, kld, kld_se, top1
#include "arg.h"
#include "common.h"
#include "imatrix-loader.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

struct opts {
    std::vector<int> layers = {3, 36};
    int         chunks     = 6;
    std::string imat;
    std::string out        = "qsweep";
    std::string only;
    bool        exhaustive = false;
    bool        hc         = false;
    double      alpha      = 1.0;
    int         metric     = 0;
    int         nthread    = 0;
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

struct state {
    llama_context * ctx = nullptr;
    int n_ctx   = 512;
    int n_vocab = 0;
    int first   = 0;
    int n_eval  = 0;
    int nthread = 1;
    bool add_bos = true;
    llama_token bos = 0;

    std::vector<std::vector<llama_token>> chunks;
    std::set<int> cap;
    int noise_layer = -1;
    double noise_eps = 0.0;
    uint64_t noise_calls = 0;
    std::map<int, std::vector<float>> last;

    std::vector<std::vector<float>> base_lp;
    std::vector<std::vector<int>>   base_top;
    std::vector<std::map<int, std::vector<float>>> base_last;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    state & S = *(state *) ud;
    const char * dash = strrchr(t->name, '-');
    if (!dash || dash[1] < '0' || dash[1] > '9') {
        return false;
    }
    char * end = nullptr;
    const long il = strtol(dash + 1, &end, 10);
    if (*end != '\0' || dash - t->name != 6 || strncmp(t->name, "l_last", 6) != 0 || il != S.noise_layer) {
        return false;
    }
    if (ask) {
        return true;
    }
    tens v = fetch(t);
    if (!v.ok || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return true;
    }
    const int64_t d = t->ne[0] * t->ne[1] / 4;
    (void) d;
    const int64_t n_vec = t->ne[1] * t->ne[2];
    const int64_t dim   = t->ne[0];
    std::mt19937_64 rng(1469598103934665603ull ^ ((uint64_t) il << 32) ^ S.noise_calls++);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t k = 0; k < n_vec; ++k) {
        float * x = &v.d[k * dim];
        double n2 = 0;
        for (int64_t i = 0; i < dim; ++i) {
            n2 += (double) x[i] * x[i];
        }
        const float sd = (float) (S.noise_eps * std::sqrt(n2 / dim));
        for (int64_t i = 0; i < dim; ++i) {
            x[i] += sd * nd(rng);
        }
    }
    ggml_backend_tensor_set(t, v.d.data(), 0, ggml_nbytes(t));
    return true;
}

static bool decode_chunk(state & S, int c) {
    std::vector<llama_token> chunk;
    if (S.add_bos) {
        chunk.push_back(S.bos);
    }
    chunk.insert(chunk.end(), S.chunks[c].begin(), S.chunks[c].end());
    S.last.clear();
    llama_memory_clear(llama_get_memory(S.ctx), true);
    common_batch batch = common_batch_get_one(S.ctx, chunk);
    for (int i = 0; i < batch.size(); ++i) {
        batch.set_output(i, true);
    }
    return llama_process(S.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static void build_baseline(state & S) {
    const int n = (int) S.chunks.size();
    S.base_lp.assign(n, {});
    S.base_top.assign(n, {});
    S.base_last.assign(n, {});
    for (int c = 0; c < n; ++c) {
        if (!decode_chunk(S, c)) {
            LOG_ERR("baseline chunk %d failed\n", c);
            exit(1);
        }
        auto & lp  = S.base_lp[c];
        auto & top = S.base_top[c];
        lp.resize((size_t) S.n_eval * S.n_vocab);
        top.resize(S.n_eval);
        parallel_for(S.n_eval, S.nthread, [&](int64_t b, int64_t e, int) {
            for (int64_t p = b; p < e; ++p) {
                const float * lg = llama_get_logits_ith(S.ctx, S.first + (int) p);
                float mx = lg[0];
                int am = 0;
                for (int v = 1; v < S.n_vocab; ++v) {
                    if (lg[v] > mx) {
                        mx = lg[v];
                        am = v;
                    }
                }
                double s = 0.0;
                for (int v = 0; v < S.n_vocab; ++v) {
                    s += std::exp((double) lg[v] - mx);
                }
                const double lse = std::log(s) + mx;
                float * o = &lp[(size_t) p * S.n_vocab];
                for (int v = 0; v < S.n_vocab; ++v) {
                    o[v] = (float) (lg[v] - lse);
                }
                top[p] = am;
            }
        });
        S.base_last[c] = S.last;
        LOG_INF("baseline chunk %d/%d\n", c + 1, n);
    }
}

struct res {
    double kld = NAN, kld_se = NAN, kld_p99 = NAN, top1 = NAN, lr = NAN, lr_p99 = NAN;
};

static res evaluate(state & S, int layer) {
    std::vector<double> klds;
    std::vector<double> lrs;
    long same = 0, tot = 0;
    for (int c = 0; c < (int) S.chunks.size(); ++c) {
        if (!decode_chunk(S, c)) {
            LOG_ERR("chunk %d failed\n", c);
            exit(1);
        }
        std::vector<double> kl(S.n_eval);
        std::vector<char> st(S.n_eval);
        parallel_for(S.n_eval, S.nthread, [&](int64_t b, int64_t e, int) {
            for (int64_t p = b; p < e; ++p) {
                const float * lg = llama_get_logits_ith(S.ctx, S.first + (int) p);
                const float * lb = &S.base_lp[c][(size_t) p * S.n_vocab];
                float mx = lg[0];
                int am = 0;
                for (int v = 1; v < S.n_vocab; ++v) {
                    if (lg[v] > mx) {
                        mx = lg[v];
                        am = v;
                    }
                }
                double s = 0.0;
                for (int v = 0; v < S.n_vocab; ++v) {
                    s += std::exp((double) lg[v] - mx);
                }
                const double lse = std::log(s) + mx;
                double k = 0.0;
                for (int v = 0; v < S.n_vocab; ++v) {
                    k += std::exp((double) lb[v]) * ((double) lb[v] - ((double) lg[v] - lse));
                }
                kl[p] = k;
                st[p] = am == S.base_top[c][p];
            }
        });
        for (int p = 0; p < S.n_eval; ++p) {
            klds.push_back(kl[p]);
            same += st[p];
            ++tot;
        }
        if (layer >= 0 && S.last.count(layer) && S.base_last[c].count(layer)) {
            const auto & xq = S.last[layer];
            const auto & xb = S.base_last[c][layer];
            const int64_t d = 2048, hc = 4;
            const int64_t nt = (int64_t) xb.size() / (d * hc);
            if (xq.size() == xb.size()) {
                for (int64_t t = 1; t < nt; ++t) {
                    for (int64_t s = 0; s < hc; ++s) {
                        double e2 = 0, n2 = 0;
                        for (int64_t i = 0; i < d; ++i) {
                            const double a = xb[(t * hc + s) * d + i];
                            const double b = xq[(t * hc + s) * d + i];
                            e2 += (a - b) * (a - b);
                            n2 += a * a;
                        }
                        lrs.push_back(std::sqrt(e2 / (n2 + 1e-30)));
                    }
                }
            }
        }
    }
    res r;
    double s = 0;
    for (double k : klds) {
        s += k;
    }
    r.kld     = s / klds.size();
    {
        double v = 0;
        for (double k : klds) {
            v += (k - r.kld) * (k - r.kld);
        }
        r.kld_se = std::sqrt(v / std::max<size_t>(1, klds.size() - 1) / klds.size());
    }
    r.kld_p99 = pct(klds, 0.99);
    r.top1    = tot ? (double) same / tot : NAN;
    if (!lrs.empty()) {
        double m = 0;
        for (double x : lrs) {
            m += x;
        }
        r.lr     = m / lrs.size();
        r.lr_p99 = pct(lrs, 0.99);
    }
    return r;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    int n_chunks_arg = 8;
    std::vector<double> eps = {0.02, 0.05, 0.1};
    std::string out = "sens";
    int l_from = 0, l_to = 39, nthread = 0;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--qs-chunks" && i + 1 < argc) {
            n_chunks_arg = atoi(argv[++i]);
        } else if (a == "--qs-eps" && i + 1 < argc) {
            eps.clear();
            std::string v = argv[++i];
            size_t p = 0;
            while (p < v.size()) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) {
                    q = v.size();
                }
                eps.push_back(atof(v.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (a == "--qs-out" && i + 1 < argc) {
            out = argv[++i];
        } else if (a == "--qs-from" && i + 1 < argc) {
            l_from = atoi(argv[++i]);
        } else if (a == "--qs-to" && i + 1 < argc) {
            l_to = atoi(argv[++i]);
        } else if (a == "--qs-threads" && i + 1 < argc) {
            nthread = atoi(argv[++i]);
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
    params.n_batch = params.n_ubatch = params.n_ctx;

    state S;
    S.n_ctx   = params.n_ctx;
    S.nthread = nthread > 0 ? nthread : (int) std::max(1u, std::thread::hardware_concurrency());
    for (int l = l_from; l <= l_to; ++l) {
        S.cap.insert(l);
    }
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &S;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model();
    S.ctx = init->context();
    if (!model || !S.ctx) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    S.n_vocab = llama_vocab_n_tokens(vocab);
    S.add_bos = llama_vocab_get_add_bos(vocab);
    S.bos     = llama_vocab_bos(vocab);
    S.first   = S.n_ctx / 2;
    S.n_eval  = S.n_ctx - 1 - S.first;

    std::vector<llama_token> tokens = common_tokenize(S.ctx, params.prompt, false, true);
    const int per = S.n_ctx - (S.add_bos ? 1 : 0);
    const int n_chunk = std::min(n_chunks_arg, (int) (tokens.size() / per));
    for (int c = 0; c < n_chunk; ++c) {
        S.chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
    }
    LOG_INF("%d chunks of %d, %d scored tokens per chunk, layers %d..%d, eps", n_chunk, S.n_ctx, S.n_eval, l_from, l_to);
    for (double e : eps) {
        LOG_INF(" %g", e);
    }
    LOG_INF("\n");

    S.cap.clear();
    build_baseline(S);
    {
        const res nf = evaluate(S, -1);
        LOG_INF("noise floor (baseline vs baseline): kld %.3g top1 %.4f\n", nf.kld, nf.top1);
    }

    FILE * fcsv = fopen((out + ".csv").c_str(), "w");
    fprintf(fcsv, "layer,eps,kld,kld_se,kld_p99,top1\n");
    for (int L = l_from; L <= l_to; ++L) {
        std::string line;
        for (double e : eps) {
            S.noise_layer = L;
            S.noise_eps   = e;
            S.noise_calls = 0;
            const res r = evaluate(S, -1);
            fprintf(fcsv, "%d,%g,%.6g,%.6g,%.6g,%.5f\n", L, e, r.kld, r.kld_se, r.kld_p99, r.top1);
            fflush(fcsv);
            char buf[96];
            snprintf(buf, sizeof(buf), "  eps %.3f kld %.5f (w %.2f)", e, r.kld, r.kld / (e * e));
            line += buf;
        }
        S.noise_layer = -1;
        LOG_INF("layer %2d:%s\n", L, line.c_str());
    }
    fclose(fcsv);
    llama_backend_free();
    return 0;
}
