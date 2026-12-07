#pragma once

// The quantization recipe: the type and the method of every tensor, as YAML.
//
//     # OptiQ recipe
//     version: 1
//     default_type: q4_K
//     tensors:
//       - {name: blk.0.attn_q.weight, type: q5_K, method: optiq}
//       - name: blk.0.ffn_down.weight
//         type: q6_K
//
// `type` is a ggml type name (q2_K .. q6_K, q8_0, iq3_xxs, ...); `method` is optiq (the OptiQ search; K types only), plain (ggml
// quantization, with the imatrix if there is one) or keep (the tensor stays as it is). Without a method a K type is optiq and
// any other type plain. Only this subset of YAML is read: `key: value` lines at the top, a list under `tensors:` whose items
// are flow maps `{a: b, c: d}` or block maps, `#` comments. The file llama-quantize writes with --recipe-out is in this form.

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct recipe_entry {
    std::string name;
    std::string type;
    std::string method;
};

struct recipe {
    std::string default_type;
    std::map<std::string, std::string> meta;       // the other `key: value` lines at the top (version, calibration, ...)
    std::vector<recipe_entry> tensors;
};

static inline std::string recipe_trim(const std::string & s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    std::string r = s.substr(b, e - b);
    if (r.size() >= 2 && ((r.front() == '\'' && r.back() == '\'') || (r.front() == '"' && r.back() == '"'))) {
        r = r.substr(1, r.size() - 2);
    }
    return r;
}

static inline void recipe_set(recipe_entry & e, const std::string & key, const std::string & val) {
    if (key == "name" || key == "tensor") e.name = val;
    else if (key == "type") e.type = val;
    else if (key == "method") e.method = val;
}

static inline bool recipe_read(const std::string & path, recipe & out, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    bool in_tensors = false;
    bool open = false;                       // a block-map item is being filled
    recipe_entry cur;
    auto flush = [&]() {
        if (open && !cur.name.empty()) out.tensors.push_back(cur);
        cur = recipe_entry();
        open = false;
    };
    while (std::getline(f, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        const std::string t = recipe_trim(line);
        if (t.empty()) continue;
        const size_t indent = line.find_first_not_of(" \t");
        if (t == "tensors:") { flush(); in_tensors = true; continue; }
        if (!in_tensors || indent == 0) {
            const size_t c = t.find(':');
            if (c == std::string::npos) continue;
            flush();
            const std::string key = recipe_trim(t.substr(0, c)), val = recipe_trim(t.substr(c + 1));
            if (key == "default_type") out.default_type = val;
            else if (!key.empty()) out.meta[key] = val;
            in_tensors = in_tensors && indent != 0;
            continue;
        }
        std::string body = t;
        if (body[0] == '-') {
            flush();
            open = true;
            body = recipe_trim(body.substr(1));
        }
        if (!body.empty() && body[0] == '{' && body.back() == '}') {          // flow map
            body = body.substr(1, body.size() - 2);
            size_t p = 0;
            while (p < body.size()) {
                size_t q = body.find(',', p);
                if (q == std::string::npos) q = body.size();
                const std::string kv = body.substr(p, q - p);
                const size_t c = kv.find(':');
                if (c != std::string::npos) recipe_set(cur, recipe_trim(kv.substr(0, c)), recipe_trim(kv.substr(c + 1)));
                p = q + 1;
            }
        } else if (!body.empty()) {                                           // block map line
            const size_t c = body.find(':');
            if (c != std::string::npos) recipe_set(cur, recipe_trim(body.substr(0, c)), recipe_trim(body.substr(c + 1)));
        }
    }
    flush();
    return true;
}
