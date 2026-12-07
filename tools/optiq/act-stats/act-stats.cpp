// per-layer activation statistics for qwen4exp: residual vs block deltas, expert sums, router usage
//
// usage: llama-act-stats -m model.gguf -f text.txt -c 512 -ngl 99 --act-chunks 16 --act-out act
//
// all ratios are taken per token and per hc stream, against the norm of that stream:
// the next grouped RMSNorm divides by exactly this norm, so only this ratio is scale free
//
// output:
//   <out>.layers.csv   means per layer (first --act-skip tokens of each chunk excluded)
//   <out>.experts.csv  router usage per layer and expert
//   <out>.res.bin      raw float32 rows [chunk layer token stream rms0 rms1 rms2 attn_rel ffn_rel bi_attn bi_ffn bi_layer maxabs0 top1share0]
//   <out>.moe.bin      raw float32 rows [chunk layer token down_rms out_rms shexp_rms coh eff top1 id0..7 w0..7 dn0..7]
//   <out>.inj.bin      raw float32 rows [chunk layer token attn_w0..3 ffn_w0..3]
// the raw files hold every token, including the first one
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

constexpr int K_MAX = 8;

struct acc {
    double s = 0.0;
    double n = 0.0;
    void add(double v) { s += v; n += 1.0; }
    double mean() const { return n > 0.0 ? s / n : NAN; }
};

struct tens {
    std::vector<float> d;
    int64_t ne[4] = {1, 1, 1, 1};
    bool ok = false;
};

static tens fetch(const ggml_tensor * t) {
    tens r;
    for (int i = 0; i < 4; ++i) {
        r.ne[i] = t->ne[i];
    }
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
                } else if (t->type == GGML_TYPE_I32) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                        r.d[k + i0] = (float) *(const int32_t *) (row + i0 * t->nb[0]);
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
    int hc    = 4;
    int skip  = 1;
    int chunk = 0;

    FILE * f_res = nullptr;
    FILE * f_moe = nullptr;
    FILE * f_inj = nullptr;

    std::map<std::string, int> occ;
    tens init;
    std::map<int, tens> x[2];
    std::map<int, tens> inj[2];
    std::map<int, tens> mdown, mwt, mout, msh, mtop;

    std::vector<std::map<std::string, acc>> L;
    std::vector<std::vector<double>> usage;
    std::vector<int> n_expert;
    std::vector<char> kind;

    void grow(int il) {
        if ((int) L.size() <= il) {
            L.resize(il + 1);
            usage.resize(il + 1);
            n_expert.resize(il + 1, 0);
            kind.resize(il + 1, '?');
        }
    }
};

static void put(FILE * f, const std::vector<float> & row) {
    fwrite(row.data(), sizeof(float), row.size(), f);
}

static void do_residual(state & S, int il) {
    const tens * x0 = il == 0 ? &S.init : (S.x[1].count(il - 1) ? &S.x[1][il - 1] : nullptr);
    if (!x0 || !x0->ok || !S.x[0].count(il) || !S.x[1].count(il)) {
        return;
    }
    const tens & x1 = S.x[0][il];
    const tens & x2 = S.x[1][il];
    const int64_t d  = x0->ne[0];
    const int64_t hc = x0->ne[1];
    const int64_t nt = x0->ne[2];
    if (!x1.ok || !x2.ok || x1.d.size() != x0->d.size() || x2.d.size() != x0->d.size() || hc != S.hc) {
        return;
    }
    auto & M = S.L[il];

    for (int64_t t = 0; t < nt; ++t) {
        const bool agg = t >= S.skip;
        double rms_sum = 0.0;
        for (int64_t s = 0; s < hc; ++s) {
            const float * a = &x0->d[(t * hc + s) * d];
            const float * b = &x1.d[(t * hc + s) * d];
            const float * c = &x2.d[(t * hc + s) * d];
            double n0 = 0, n1 = 0, n2 = 0, d01 = 0, d12 = 0, p01 = 0, p12 = 0, p02 = 0, mx = 0, mxa = 0;
            for (int64_t i = 0; i < d; ++i) {
                n0 += (double) a[i] * a[i];
                n1 += (double) b[i] * b[i];
                n2 += (double) c[i] * c[i];
                p01 += (double) a[i] * b[i];
                p12 += (double) b[i] * c[i];
                p02 += (double) a[i] * c[i];
                d01 += (double) (b[i] - a[i]) * (b[i] - a[i]);
                d12 += (double) (c[i] - b[i]) * (c[i] - b[i]);
                mx = std::max(mx, (double) a[i] * a[i]);
                mxa = std::max(mxa, (double) std::fabs(a[i]));
            }
            const double e = 1e-30;
            const double attn_rel = std::sqrt(d01 / (n0 + e));
            const double ffn_rel  = std::sqrt(d12 / (n1 + e));
            const double bi_attn  = 1.0 - p01 / std::sqrt((n0 + e) * (n1 + e));
            const double bi_ffn   = 1.0 - p12 / std::sqrt((n1 + e) * (n2 + e));
            const double bi_layer = 1.0 - p02 / std::sqrt((n0 + e) * (n2 + e));

            put(S.f_res, {(float) S.chunk, (float) il, (float) t, (float) s,
                    (float) std::sqrt(n0 / d), (float) std::sqrt(n1 / d), (float) std::sqrt(n2 / d),
                    (float) attn_rel, (float) ffn_rel, (float) bi_attn, (float) bi_ffn, (float) bi_layer,
                    (float) mxa, (float) (mx / (n0 + e))});

            if (agg) {
                const std::string ss = std::to_string(s);
                M["rms_in_s" + ss].add(std::sqrt(n0 / d));
                M["attn_rel_s" + ss].add(attn_rel);
                M["ffn_rel_s" + ss].add(ffn_rel);
                M["bi_attn"].add(bi_attn);
                M["bi_ffn"].add(bi_ffn);
                M["bi_layer"].add(bi_layer);
                M["outlier_in"].add(std::sqrt(mx / (n0 / d + e)));
                M["top1_share_in"].add(mx / (n0 + e));
                M["rms_out"].add(std::sqrt(n2 / d));
                M["attn_rel"].add(attn_rel);
                M["ffn_rel"].add(ffn_rel);
                rms_sum += std::sqrt(n0 / d);
            }
        }
        if (agg) {
            M["rms_in"].add(rms_sum / hc);
        }
    }

    if (il > 0) {
        S.x[1].erase(il - 1);
    } else {
        S.init = tens();
    }
}

static void do_moe(state & S, int il) {
    if (!S.mdown.count(il) || !S.mwt.count(il) || !S.mout.count(il) || !S.msh.count(il) || !S.mtop.count(il)) {
        return;
    }
    const tens & dn = S.mdown[il];
    const tens & wt = S.mwt[il];
    const tens & ou = S.mout[il];
    const tens & sh = S.msh[il];
    const tens & tp = S.mtop[il];
    if (dn.ok && wt.ok && ou.ok && sh.ok && tp.ok && dn.ne[1] <= K_MAX) {
        const int64_t d  = dn.ne[0];
        const int64_t k  = dn.ne[1];
        const int64_t nt = dn.ne[2];
        auto & M = S.L[il];
        for (int64_t t = 0; t < nt; ++t) {
            std::vector<double> w(k), dd(k);
            double ss = 0.0, sw = 0.0, dsum = 0.0;
            for (int64_t j = 0; j < k; ++j) {
                const float * a = &dn.d[(t * k + j) * d];
                const float * b = &wt.d[(t * k + j) * d];
                double na = 0, nb = 0;
                for (int64_t i = 0; i < d; ++i) {
                    na += (double) a[i] * a[i];
                    nb += (double) b[i] * b[i];
                }
                w[j] = std::sqrt(nb) / (std::sqrt(na) + 1e-30);
                dd[j] = std::sqrt(na / d);
                sw += w[j];
                ss += nb;
                dsum += dd[j];
            }
            double eff = 0.0, top = 0.0;
            for (int64_t j = 0; j < k; ++j) {
                const double p = w[j] / (sw + 1e-30);
                eff += p * p;
                top = std::max(top, p);
            }
            double no = 0.0, nh = 0.0;
            for (int64_t i = 0; i < d; ++i) {
                no += (double) ou.d[t * d + i] * ou.d[t * d + i];
                nh += (double) sh.d[t * d + i] * sh.d[t * d + i];
            }
            const double coh = std::sqrt(no / (ss + 1e-30));

            std::vector<float> row = {(float) S.chunk, (float) il, (float) t, (float) (dsum / k),
                    (float) std::sqrt(no / d), (float) std::sqrt(nh / d), (float) coh, (float) (1.0 / (eff + 1e-30)), (float) top};
            for (int j = 0; j < K_MAX; ++j) {
                row.push_back(j < k ? tp.d[t * tp.ne[0] + j] : -1.0f);
            }
            for (int j = 0; j < K_MAX; ++j) {
                row.push_back(j < k ? (float) (w[j] / (sw + 1e-30)) : 0.0f);
            }
            for (int j = 0; j < K_MAX; ++j) {
                row.push_back(j < k ? (float) dd[j] : 0.0f);
            }
            put(S.f_moe, row);

            if (t >= S.skip) {
                M["moe_down_rms"].add(dsum / k);
                M["moe_out_rms"].add(std::sqrt(no / d));
                M["moe_w_top1"].add(top);
                M["moe_eff_exp"].add(1.0 / (eff + 1e-30));
                M["moe_coh"].add(coh);
                M["shexp_rms"].add(std::sqrt(nh / d));
                M["shexp_share"].add(nh / (nh + no + 1e-30));
            }
        }
    }
    S.mdown.erase(il);
    S.mwt.erase(il);
    S.mout.erase(il);
    S.msh.erase(il);
    S.mtop.erase(il);
}

static void do_inject(state & S) {
    for (auto & kv : S.inj[0]) {
        const int il = kv.first;
        if (!S.inj[1].count(il)) {
            continue;
        }
        const tens & va = kv.second;
        const tens & vf = S.inj[1][il];
        if (!va.ok || !vf.ok || va.ne[0] != vf.ne[0] || va.ne[0] > 4) {
            continue;
        }
        for (int64_t t = 0; t < va.ne[1]; ++t) {
            std::vector<float> row = {(float) S.chunk, (float) il, (float) t, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t s = 0; s < va.ne[0]; ++s) {
                const double wa = 2.0 / (1.0 + std::exp(-(double) va.d[t * va.ne[0] + s]));
                const double wf = 2.0 / (1.0 + std::exp(-(double) vf.d[t * va.ne[0] + s]));
                row[3 + s] = (float) wa;
                row[7 + s] = (float) wf;
                if (t >= S.skip) {
                    S.L[il]["scat_attn_s" + std::to_string(s)].add(wa);
                    S.L[il]["scat_ffn_s" + std::to_string(s)].add(wf);
                }
            }
            put(S.f_inj, row);
        }
    }
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    state & S = *(state *) ud;

    // names look like "hc_combine-12"; " (view)" nodes must not match
    std::string base = t->name;
    int il = -1;
    const char * dash = strrchr(t->name, '-');
    if (dash && dash[1] >= '0' && dash[1] <= '9') {
        char * end = nullptr;
        const long v = strtol(dash + 1, &end, 10);
        if (*end == '\0') {
            il = (int) v;
            base.assign(t->name, dash - t->name);
        }
    }

    if (ask) {
        if (il >= 0) {
            S.grow(il);
            if (base == "kqv_out" || base == "Qcur_full" || base == "attn_gated") {
                S.kind[il] = 'F';
            } else if (base == "linear_attn_out") {
                S.kind[il] = 'L';
            } else if (base == "ffn_moe_probs") {
                S.n_expert[il] = (int) t->ne[0];
            }
        }
        return base == "hc_init" || base == "hc_combine" || base == "l_last" || base == "hc_inject" || base == "ffn_moe_down" ||
               base == "ffn_moe_weighted" || base == "ffn_moe_out" || base == "ffn_shexp_gated" || base == "ffn_moe_topk";
    }

    if (il >= 0) {
        S.grow(il);
    }
    const int k = S.occ[t->name]++;
    tens v = fetch(t);

    if (base == "hc_init") {
        S.init = std::move(v);
    } else if ((base == "hc_combine" || base == "l_last") && k < 2 && il >= 0) {
        // the residual after the ffn block is renamed l_last by the graph
        S.x[base == "l_last" ? 1 : k][il] = std::move(v);
        do_residual(S, il);
        if (il + 1 < (int) S.L.size()) {
            do_residual(S, il + 1);
        }
    } else if (base == "hc_inject" && k < 2 && il >= 0) {
        S.inj[k][il] = std::move(v);
    } else if (base == "ffn_moe_topk" && il >= 0 && v.ok) {
        auto & u = S.usage[il];
        if (u.size() < 1024) {
            u.resize(1024, 0.0);
        }
        for (int64_t tt = S.skip; tt < v.ne[1]; ++tt) {
            for (int64_t j = 0; j < v.ne[0]; ++j) {
                const int e = (int) v.d[tt * v.ne[0] + j];
                if (e >= 0 && e < 1024) {
                    u[e] += 1.0;
                }
            }
        }
        S.mtop[il] = std::move(v);
        do_moe(S, il);
    } else if (il >= 0 && (base == "ffn_moe_down" || base == "ffn_moe_weighted" || base == "ffn_moe_out" || base == "ffn_shexp_gated")) {
        auto & dst = base == "ffn_moe_down" ? S.mdown : base == "ffn_moe_weighted" ? S.mwt : base == "ffn_moe_out" ? S.mout : S.msh;
        dst[il] = std::move(v);
        do_moe(S, il);
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    int n_chunks = 16;
    int skip = 1;
    std::string out = "act";
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--act-chunks") && i + 1 < argc) {
            n_chunks = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--act-skip") && i + 1 < argc) {
            skip = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--act-out") && i + 1 < argc) {
            out = argv[++i];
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
    S.skip = skip;
    S.f_res = fopen((out + ".res.bin").c_str(), "wb");
    S.f_moe = fopen((out + ".moe.bin").c_str(), "wb");
    S.f_inj = fopen((out + ".inj.bin").c_str(), "wb");
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &S;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx   = init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to init\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, false, true);
    const int per = params.n_ctx - (add_bos ? 1 : 0);
    const int avail = (int) (tokens.size() / per);
    n_chunks = std::min(n_chunks, avail);
    LOG_INF("%zu tokens, %d chunks of %d\n", tokens.size(), n_chunks, params.n_ctx);

    for (int c = 0; c < n_chunks; ++c) {
        S.chunk = c;
        S.occ.clear();
        S.init = tens();
        for (int k = 0; k < 2; ++k) {
            S.x[k].clear();
            S.inj[k].clear();
        }
        std::vector<llama_token> chunk;
        if (add_bos) {
            chunk.push_back(llama_vocab_bos(vocab));
        }
        chunk.insert(chunk.end(), tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);

        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, chunk);
        // all outputs on, or the last layer is cropped to one token
        for (int i = 0; i < batch.size(); ++i) {
            batch.set_output(i, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("chunk %d failed\n", c);
            return 1;
        }
        do_inject(S);
        LOG_INF("chunk %d/%d\n", c + 1, n_chunks);
    }
    fclose(S.f_res);
    fclose(S.f_moe);
    fclose(S.f_inj);

    const char * hdr[] = {
        "rms_in", "rms_in_s0", "rms_in_s1", "rms_in_s2", "rms_in_s3", "rms_out",
        "attn_rel", "attn_rel_s0", "attn_rel_s1", "attn_rel_s2", "attn_rel_s3",
        "ffn_rel", "ffn_rel_s0", "ffn_rel_s1", "ffn_rel_s2", "ffn_rel_s3",
        "bi_attn", "bi_ffn", "bi_layer", "outlier_in", "top1_share_in",
        "scat_attn_s0", "scat_attn_s1", "scat_attn_s2", "scat_attn_s3",
        "scat_ffn_s0", "scat_ffn_s1", "scat_ffn_s2", "scat_ffn_s3",
        "moe_down_rms", "moe_out_rms", "moe_w_top1", "moe_eff_exp", "moe_coh", "shexp_rms", "shexp_share",
    };

    FILE * f = fopen((out + ".layers.csv").c_str(), "w");
    fprintf(f, "layer,kind");
    for (const char * h : hdr) {
        fprintf(f, ",%s", h);
    }
    fprintf(f, "\n");
    for (size_t il = 0; il < S.L.size(); ++il) {
        fprintf(f, "%zu,%c", il, S.kind[il]);
        for (const char * h : hdr) {
            fprintf(f, ",%.6g", S.L[il].count(h) ? S.L[il][h].mean() : NAN);
        }
        fprintf(f, "\n");
    }
    fclose(f);

    f = fopen((out + ".experts.csv").c_str(), "w");
    fprintf(f, "layer,expert,count\n");
    for (size_t il = 0; il < S.usage.size(); ++il) {
        const int ne = S.n_expert[il] > 0 ? S.n_expert[il] : (int) S.usage[il].size();
        for (int e = 0; e < ne && e < (int) S.usage[il].size(); ++e) {
            fprintf(f, "%zu,%d,%.0f\n", il, e, S.usage[il][e]);
        }
    }
    fclose(f);

    printf("\nlayer k  rms_in  attn_rel ffn_rel  bi_attn  bi_ffn  bi_layer outlier top1sh | moe_coh eff_exp shexp_share\n");
    for (size_t il = 0; il < S.L.size(); ++il) {
        auto g = [&](const char * h) { return S.L[il].count(h) ? S.L[il][h].mean() : NAN; };
        printf("%4zu  %c %7.3f %8.4f %7.4f %8.4f %7.4f %8.4f %7.1f %6.3f | %7.3f %7.2f %9.4f\n", il, S.kind[il],
                g("rms_in"), g("attn_rel"), g("ffn_rel"), g("bi_attn"), g("bi_ffn"), g("bi_layer"),
                g("outlier_in"), g("top1_share_in"), g("moe_coh"), g("moe_eff_exp"), g("shexp_share"));
    }
    printf("\nwrote %s.{layers.csv,experts.csv,res.bin,moe.bin,inj.bin}\n", out.c_str());

    llama_backend_free();
    return 0;
}
