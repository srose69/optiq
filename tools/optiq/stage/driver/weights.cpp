// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The weights of the model files: where every tensor is, and its rows as floats (a bank of experts stays as the file has it).
#include "internal.h"

// pread of a whole range on all threads
bool read_par(const std::string & path, size_t off, void * dst, size_t n) {
#ifdef _WIN32
    const auto wpath = std::filesystem::u8path(path);
    if (n == 0) {
        FILE * probe = _wfopen(wpath.c_str(), L"rb");
        if (!probe) return false;
        fclose(probe);
        return true;
    }
    std::atomic<bool> ok{true};
    par_for((int64_t) n, [&](int64_t b, int64_t e) {
        FILE * f = _wfopen(wpath.c_str(), L"rb");
        if (!f) { ok = false; return; }
        if (_fseeki64(f, (int64_t) (off + (size_t) b), SEEK_SET) != 0) { fclose(f); ok = false; return; }
        size_t done = 0;
        const size_t want = (size_t) (e - b);
        while (done < want) {
            const size_t r = fread((char *) dst + b + done, 1, want - done, f);
            if (r == 0) { ok = false; break; }
            done += r;
        }
        fclose(f);
    }, 1 << 22);
    return ok;
#else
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
#endif
}

// Where every tensor of the weight files is: the file, the offset of its bytes, its type and shape. The headers of the files
// are read once (a header holds the whole metadata, the vocabulary too: reading it again for every tensor of every shard
// took seconds per layer on a model of many shards)
const weight_location * locate_weight(const std::string & name) {
    static std::mutex mu;
    static std::map<std::string, weight_location> index;
    static size_t indexed = 0;                              // the files of g_models already in the index
    std::lock_guard<std::mutex> lk(mu);
    for (; indexed < g_models.size(); ++indexed) {
        const std::string & path = g_models[indexed];
        ggml_context * ctx = nullptr;
        gguf_init_params ip = { true, &ctx };
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), ip), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ctx, ggml_free);
        if (!g) throw std::runtime_error("cannot read the weight file " + path);
        for (int64_t id = 0; id < gguf_get_n_tensors(g.get()); ++id) {
            const char * tn = gguf_get_tensor_name(g.get(), id);
            const ggml_tensor * t = ggml_get_tensor(tensors.get(), tn);
            if (!t || index.count(tn)) continue;            // the first file that has a tensor is the one it is read from
            weight_location & l = index[tn];
            l.path = path;
            l.offset = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), id);
            l.type = t->type;
            for (int i = 0; i < 4; ++i) l.ne[i] = t->ne[i];
        }
    }
    const auto it = index.find(name);
    return it == index.end() ? nullptr : &it->second;
}

bool load_weight(const std::string & name, wtensor & w) {
    if (const weight_location * l = locate_weight(name)) {
        w.name = name; w.ne0 = l->ne[0]; w.ne1 = l->ne[1]; w.ne2 = l->ne[2] * l->ne[3];
        const size_t ne = size_t(l->ne[0] * l->ne[1] * l->ne[2] * l->ne[3]);
        optiq_buffer<uint8_t> raw(ggml_row_size(l->type, l->ne[0]) * (ne / size_t(l->ne[0])));
        if (!read_par(l->path, l->offset, raw.data(), raw.size())) return false;
        const auto * tr = ggml_get_type_traits(l->type);
        if (l->type != GGML_TYPE_F32 && !tr->to_float) throw std::runtime_error(name + ": no conversion from " + ggml_type_name(l->type));
        if (w.ne2 > 1) {
            // a bank of experts: as the file has it, the rows of an expert are made floats when it is worked on
            w.ne0_orig = w.ne0_src = w.ne0;
            const int64_t blck = ggml_blck_size((ggml_type) type_for(name));
            w.ne0 = (w.ne0 + blck - 1) / blck * blck;
            w.raw = std::move(raw);
            w.type = l->type;
            return true;
        }
        w.data.resize(ne);
        if (l->type == GGML_TYPE_F32) memcpy(w.data.data(), raw.data(), ne * 4);
        else {
            // whole rows per task so that block types (q8_0, mxfp4 sources too) convert on block boundaries
            const int64_t row = l->ne[0], nrow = (int64_t) ne / row, tsz = ggml_row_size(l->type, row);
            const uint8_t * src = raw.data();
            float * dst = w.data.data();
            par_for(nrow, [&](int64_t b, int64_t e) { tr->to_float(src + b * tsz, dst + b * row, (e - b) * row); });
        }
        w.ne0_orig = w.ne0;
        const int64_t blck = ggml_blck_size((ggml_type) type_for(name));      // 256 for the K types, 32 for the legacy ones
        if (w.ne0 % blck != 0) {
            // the K-quants store whole super-blocks: the rows are padded with zero channels (the inputs get the same zero
            // channels, so the padded weights change neither the output error nor its Gram matrix)
            const int64_t n0 = (w.ne0 + blck - 1) / blck * blck, rows = w.ne1 * w.ne2;
            optiq_buffer<float> padded((size_t) rows * n0, 0.0f);
            float * dst = padded.data();
            const float * src = static_cast<const wtensor &>(w).data.data();
            par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(dst + r * n0, src + r * w.ne0, (size_t) w.ne0 * 4); });
            w.data = std::move(padded);
            w.ne0 = n0;
        }
        return true;
    }
    return false;
}
