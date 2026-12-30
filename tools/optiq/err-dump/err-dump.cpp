// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// dump element-wise quantization errors of one layer of qwen4exp, for checking error distribution models
//
// usage: llama-err-dump -m model-bf16.gguf -f text.txt -c 512 -ngl 99 --ed-imat imatrix.gguf --ed-chunks 4 \
//            --ed-spec 3:ffn_down_exps:iq3_xxs --ed-spec 4:attn_qkv_gate:iq3_xxs --ed-out ed
//
// Uses qwen4exp's QS_START / QS_STOP graph cut; the stream entering the layer is the bf16 one.
// for every spec, the layer runs on the same input in bf16 and with the one tensor quantized (imatrix), and for
// each node below the reference and the difference are written as float32: <out>.L<l>.<tensor>.<type>.<node>.{ref,err}
//   l_last         residual after the layer  [n_embd, hc, tokens]
//   ffn_moe_out    sum of the routed experts [n_embd, tokens]
//   ffn_moe_down   each routed expert        [n_embd, k, tokens]
//   attn_block     attention or gdn output   [n_embd, tokens]
#include "arg.h"
#include "common.h"
#include "imatrix-loader.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#ifdef _WIN32
#include "../stage/util/optiq-env.h"
#endif

#include <algorithm>
#include <atomic>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
#include <map>
#include <string>
#include <thread>
#include <vector>

static std::vector<float> fetch(const ggml_tensor * t) {
    std::vector<float> d(ggml_nelements(t));
    std::vector<uint8_t> buf;
    const uint8_t * base = (const uint8_t *) t->data;
    if (!ggml_backend_buffer_is_host(t->buffer)) {
        buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        base = buf.data();
    }
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        memcpy(d.data(), base, d.size() * sizeof(float));
        return d;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t * row = base + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                if (t->type == GGML_TYPE_F32) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                        d[k + i0] = *(const float *) (row + i0 * t->nb[0]);
                    }
                } else {
                    tr->to_float(row, &d[k], t->ne[0]);
                }
                k += t->ne[0];
            }
        }
    }
    return d;
}

struct state {
    const std::vector<float> * inject = nullptr;
    int stop = -1;
    std::map<std::string, std::vector<float>> got;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    state & S = *(state *) ud;
    if (!strcmp(t->name, "hc_init")) {
        if (ask) {
            return S.inject != nullptr;
        }
        if (S.inject && (size_t) ggml_nbytes(t) == S.inject->size() * sizeof(float)) {
            ggml_backend_tensor_set(t, S.inject->data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const char * dash = strrchr(t->name, '-');
    if (!dash || dash[1] < '0' || dash[1] > '9') {
        return false;
    }
    char * end = nullptr;
    const long il = strtol(dash + 1, &end, 10);
    if (*end != '\0' || il != S.stop) {
        return false;
    }
    const std::string base(t->name, dash - t->name);
    std::string key;
    if (base == "l_last") {
        key = "l_last";
    } else if (base == "ffn_moe_out") {
        key = "ffn_moe_out";
    } else if (base == "ffn_moe_down") {
        key = "ffn_moe_down";
    } else if (base == "linear_attn_out" || base == "attn_output") {
        key = "attn_block";
    } else {
        return false;
    }
    if (ask) {
        return true;
    }
    S.got[key] = fetch(t);
    return key != "l_last";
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

static void write_f32(const std::string & path, const std::vector<float> & v) {
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(v.data(), sizeof(float), v.size(), f);
    fclose(f);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    int n_chunks = 4;
    std::string imat_path, out = "ed";
    std::vector<std::string> specs;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ed-chunks" && i + 1 < argc) {
            n_chunks = atoi(argv[++i]);
        } else if (a == "--ed-imat" && i + 1 < argc) {
            imat_path = argv[++i];
        } else if (a == "--ed-out" && i + 1 < argc) {
            out = argv[++i];
        } else if (a == "--ed-spec" && i + 1 < argc) {
            specs.push_back(argv[++i]);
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
    params.warmup = false;

    state S;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &S;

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
    std::vector<llama_token> tokens = common_tokenize(init->context(), params.prompt, false, true);
    const int per = params.n_ctx - (add_bos ? 1 : 0);
    n_chunks = std::min(n_chunks, (int) (tokens.size() / per));

    common_imatrix imx;
    const bool have_imat = !imat_path.empty() && common_imatrix_load(imat_path, imx);
    std::map<std::string, ggml_tensor *> tmap;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        tmap[kv.first] = kv.second;
    }
    const int nthread = (int) std::max(1u, std::thread::hardware_concurrency());

    llama_context * ctx = nullptr;
    auto make_ctx = [&](int start, int stop) {
        if (ctx) {
            llama_free(ctx);
        }
        setenv("QS_START", std::to_string(start).c_str(), 1);
        setenv("QS_STOP", std::to_string(stop).c_str(), 1);
        S.stop = stop;
        ctx = llama_init_from_model(model, common_context_params_to_llama(params));
    };
    // run every chunk, inject the stream when given, collect the captured nodes per chunk
    auto run = [&](const std::vector<std::vector<float>> * in) {
        std::vector<std::map<std::string, std::vector<float>>> res(n_chunks);
        for (int c = 0; c < n_chunks; ++c) {
            std::vector<llama_token> chunk;
            if (add_bos) {
                chunk.push_back(llama_vocab_bos(vocab));
            }
            chunk.insert(chunk.end(), tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
            S.inject = in ? &(*in)[c] : nullptr;
            S.got.clear();
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch = common_batch_get_one(ctx, chunk);
            for (int i = 0; i < batch.size(); ++i) {
                batch.set_output(i, true);
            }
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            S.inject = nullptr;
            res[c] = S.got;
        }
        return res;
    };

    for (const std::string & spec : specs) {
        const size_t p1 = spec.find(':'), p2 = spec.rfind(':');
        const int L = atoi(spec.substr(0, p1).c_str());
        const std::string kind = spec.substr(p1 + 1, p2 - p1 - 1);
        const std::string tname = spec.substr(p2 + 1);
        ggml_type type = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            if (ggml_type_name((ggml_type) i) && !strcasecmp(ggml_type_name((ggml_type) i), tname.c_str())) {
                type = (ggml_type) i;
            }
        }
        const std::string name = "blk." + std::to_string(L) + "." + kind + ".weight";
        if (type == GGML_TYPE_COUNT || !tmap.count(name)) {
            LOG_ERR("bad spec %s\n", spec.c_str());
            continue;
        }
        ggml_tensor * t = tmap[name];

        // the bf16 stream entering layer L
        std::vector<std::vector<float>> xin(n_chunks);
        if (L > 0) {
            make_ctx(0, L - 1);
            auto r = run(nullptr);
            for (int c = 0; c < n_chunks; ++c) {
                xin[c] = r[c]["l_last"];
            }
        }
        make_ctx(L, L);
        auto ref = run(L > 0 ? &xin : nullptr);

        // quantize the tensor in place, run again, restore
        std::vector<uint8_t> orig(ggml_nbytes(t));
        ggml_backend_tensor_get(t, orig.data(), 0, orig.size());
        const ggml_type otype = t->type;
        size_t onb[4];
        for (int i = 0; i < 4; ++i) {
            onb[i] = t->nb[i];
        }
        std::vector<float> f32 = fetch(t);
        std::vector<float> iv;
        const float * imat = nullptr;
        if (have_imat && imx.entries.count(name)) {
            const auto & en = imx.entries[name];
            const int64_t ne0 = t->ne[0];
            if ((int64_t) en.sums.size() == ne0 * (int64_t) en.counts.size() && (int64_t) en.sums.size() == ne0 * t->ne[2] * t->ne[3]) {
                iv.resize(en.sums.size());
                for (size_t j = 0; j < en.counts.size(); ++j) {
                    for (int64_t i = 0; i < ne0; ++i) {
                        iv[j * ne0 + i] = en.counts[j] > 0 ? en.sums[j * ne0 + i] / (float) en.counts[j] : 1.0f;
                    }
                }
                imat = iv.data();
            }
        }
        std::vector<uint8_t> q;
        quantize_tensor(f32.data(), t, type, imat, nthread, q);
        t->type  = type;
        t->nb[0] = ggml_type_size(type);
        t->nb[1] = ggml_row_size(type, t->ne[0]);
        t->nb[2] = t->nb[1] * t->ne[1];
        t->nb[3] = t->nb[2] * t->ne[2];
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
        auto qnt = run(L > 0 ? &xin : nullptr);
        t->type = otype;
        for (int i = 0; i < 4; ++i) {
            t->nb[i] = onb[i];
        }
        ggml_backend_tensor_set(t, orig.data(), 0, orig.size());

        for (const char * node : {"l_last", "ffn_moe_out", "ffn_moe_down", "attn_block"}) {
            std::vector<float> r_all, e_all;
            for (int c = 0; c < n_chunks; ++c) {
                if (!ref[c].count(node) || !qnt[c].count(node) || ref[c][node].size() != qnt[c][node].size()) {
                    continue;
                }
                const auto & a = ref[c][node];
                const auto & b = qnt[c][node];
                for (size_t i = 0; i < a.size(); ++i) {
                    r_all.push_back(a[i]);
                    e_all.push_back(b[i] - a[i]);
                }
            }
            if (r_all.empty()) {
                continue;
            }
            const std::string pfx = out + ".L" + std::to_string(L) + "." + kind + "." + tname + "." + node;
            write_f32(pfx + ".ref", r_all);
            write_f32(pfx + ".err", e_all);
            printf("wrote %s.{ref,err}  (%zu values)\n", pfx.c_str(), r_all.size());
        }
        fflush(stdout);
    }
    if (ctx) {
        llama_free(ctx);
    }
    llama_backend_free();
    return 0;
}
