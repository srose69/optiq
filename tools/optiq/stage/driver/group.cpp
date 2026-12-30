// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The group stage (the MoE down projections): the routed experts and the shared expert scored at the MoE output.
#include "internal.h"

// group stage: the MoE output D = sum_k w_k D_k + g D_shexp over all tokens of the sample set, kept on the device; the
// members (the shared expert first, then the experts) are optimised in turn against the rest of the group. The rows (the
// output channels) of the group do not interact at all, every one has its own D, sigma and objective, so the rows are cut
// into shards that run independently, one thread, stream and piece of the group each, two per device: the same arithmetic
// as one pass over all rows, the devices and the tails of the slow rows keep each other busy
int run_group_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out) {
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
        if (!pws->current) put_tensor(name_sh, pws);
        pws = nullptr;
    }
    wd = std::move(pwd->w);
    if (has_sh) ws = std::move(pws->w);
    auto dd = get_dump(D, wd.name), ds = has_sh ? get_dump(D, ws.name) : nullptr;
    const bool sparse = D.folded_tokens != 0;
    auto dw = sparse ? nullptr : get_dump(D, "moe_weights"), dg = has_sh ? get_dump(D, "shexp_gate") : nullptr;
    if (!dd || (!sparse && !dw) || (has_sh && !ds)) { fprintf(stderr, "missing group dumps\n"); return 1; }
    if (!sparse) pad_dump(*dd, wd.ne0);
    if (has_sh) pad_dump(*ds, ws.ne0);
    if (has_sh && !dg) {                                         // an ungated shared expert: factor 1
        dg = std::make_shared<optiq_dump>();
        dg->C = 1;
        dg->X.assign(ds->rows_values() / ds->C, 1.0f);
    }
    const int n = (int) wd.ne0;
    const int64_t R = wd.ne1;                    // output channels
    const int64_t E = wd.ne2, NU = dd->nu;
    const int64_t M = E + (has_sh ? 1 : 0);                            // members: the routed experts, then the shared expert
    int64_t TA = 0, GT = 0;
    bool folded = sparse;
    auto valid_experts = [&](const optiq_dump & dump) {
        if (dump.C <= 0 || dump.C > n || dump.experts.empty()) return false;
        for (const auto & kv : dump.experts) {
            if (kv.first < 0 || kv.first >= E || kv.second.tokens.empty()) return false;
            for (int32_t t : kv.second.tokens) if (t < 0 || size_t(t) >= D.folded_tokens) return false;
        }
        return true;
    };
    if (sparse) {
        if (has_sh || NU != 1 || n <= 0 || D.folded_tokens > INT32_MAX || !valid_experts(*dd)) {
            fprintf(stderr, "%s: invalid folded group dump (shared expert %d, slots %lld, width %d, tokens %zu, experts %zu)\n", wd.name.c_str(),
                    has_sh ? 1 : 0, (long long) NU, n, D.folded_tokens, dd->experts.size());
            return 1;
        }
        GT = TA = D.folded_tokens;
    } else {
        if (NU <= 0 || dw->X.size() % NU || dd->ids.size() != dw->X.size() ||
            std::any_of(dd->ids.begin(), dd->ids.end(), [&](int32_t id) { return id < 0 || id >= E; })) {
            fprintf(stderr, "invalid group routing\n"); return 1;
        }
        TA = (int64_t) dw->X.size() / NU;                    // all tokens
        if (n <= 0 || dd->rows_values() % n || (int64_t) dd->rows_values() / n != TA * NU ||
            (has_sh && (ds->C != ws.ne0 || ds->rows_values() != size_t(TA) * ws.ne0 || (int64_t) dg->X.size() != TA))) {
            fprintf(stderr, "group dump sizes do not match: rows %lld tokens %lld weights %lld gate %lld\n", (long long) (dd->rows_values() / n),
                    (long long) TA, (long long) dw->X.size(), (long long) (dg ? dg->X.size() : 0));
            return 1;
        }
        folded = !D.loop_tokens.empty();
        if (folded && (D.loop_tokens.size() != size_t(TA) ||
            *std::min_element(D.loop_tokens.begin(), D.loop_tokens.end()) != 0)) {
            fprintf(stderr, "unsupported loop group layout\n"); return 1;
        }
        GT = folded ? int64_t(*std::max_element(D.loop_tokens.begin(), D.loop_tokens.end())) + 1 : TA;
        if (folded && (GT <= 0 || (!sparse && GT > TA) ||
            std::any_of(D.loop_tokens.begin(), D.loop_tokens.end(), [&](int32_t t){ return t < 0 || t >= GT; }))) {
            fprintf(stderr, "%s: invalid loop group tokens (%lld physical, %lld visit rows)\n", wd.name.c_str(), (long long) GT, (long long) TA);
            return 1;
        }
        // the visit rows of a legacy loop dump are summed per token in fp32 over the dump itself (the compaction below works in
        // place): that layout takes them as floats (the folded capture of a looped core does not come this way)
        if (folded) {
            dd->expand([](size_t count, auto && fn) { par_for((int64_t) count, [&](int64_t b, int64_t e) { fn(size_t(b), size_t(e)); }, 1 << 16); });
            if (has_sh) ds->expand([](size_t count, auto && fn) { par_for((int64_t) count, [&](int64_t b, int64_t e) { fn(size_t(b), size_t(e)); }, 1 << 16); });
        }
    }
    auto token_of = [&](int64_t t) -> int64_t { return folded ? D.loop_tokens[t] : t; };
    if (!sparse && optiq_log::verbose()) {
        auto nf = [](const auto & v) { int64_t c = 0; for (float x : v) c += !std::isfinite(x); return c; };
        if (!dd->Xb.empty() || (has_sh && !ds->Xb.empty())) {     // bf16 captures: an exponent of all ones is an inf or a nan
            auto nf16 = [](const optiq_buffer<uint16_t> & v) { int64_t c = 0; for (uint16_t h : v) c += (h & 0x7f80u) == 0x7f80u; return c; };
            fprintf(stderr, "group non-finite (bf16 captures): expert inputs %lld, shexp inputs %lld\n",
                    (long long) nf16(dd->Xb), (long long) (has_sh ? nf16(ds->Xb) : 0));
        }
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
    std::vector<std::vector<int64_t>> first_rows(M);     // local positions in each member's gathered inputs, shared by all output shards
    if (!sparse) for (int64_t t = 0; t < TA; ++t) {
        const bool first = g_seq_len > 0 && token_of(t) % g_seq_len == 0;
        for (int64_t k = 0; k < NU; ++k) {
            const int64_t m = dd->ids[t * NU + k];
            if (first) first_rows[m].push_back((int64_t) erows[m].size());
            erows[m].push_back(t * NU + k);
        }
        if (first && has_sh) first_rows[E].push_back(t);
    }
    // The pull to the vanilla output: the same MoE output made by the bf16 experts from the inputs of the vanilla stream, with the routing the
    // vanilla model made there. The pull of the group is what the bf16 members make of the quantized inputs, with the quantized routing, minus that
    // output, plus the distance of the stream; the group holds the error of the rounding of the members next to it, and every member is searched
    // with the tail of that error and the energy of the error and the pull together (the pull clipped, as for a single tensor)
    const std::shared_ptr<optiq_dump> rdd = sparse ? ref_find(wd.name) : ref_dump(wd.name, wd.ne0), rdw = ref_find("moe_weights");
    const std::shared_ptr<optiq_dump> rds = has_sh ? ref_dump(ws.name, ws.ne0) : nullptr, rdg = has_sh ? ref_find("shexp_gate") : nullptr;
    const bool ref_ok = sparse ? (rdd && g_ref && g_ref->folded_tokens == D.folded_tokens && valid_experts(*rdd)) : rdd && rdw && rdd->ids.size() == rdw->X.size() &&
                        std::none_of(rdd->ids.begin(), rdd->ids.end(), [&](int32_t id) { return id < 0 || id >= E; }) && rdd->nu == NU && rdd->C == wd.ne0 && (int64_t) rdw->X.size() == TA * NU && rdd->reference_size() == (size_t) (TA * NU) * n &&
                        (!has_sh || (rds && rds->C == ws.ne0 && rds->Xh.size() == (size_t) TA * ws.ne0 && (!rdg || (int64_t) rdg->X.size() == TA)));
    if (g_ref && !ref_ok) fprintf(stderr, "%s: the vanilla reference of the group does not match the dumps: the group is fitted without the pull\n", wd.name.c_str());
    if (folded && g_ref && (!ref_ok || (!sparse && g_ref->loop_tokens != D.loop_tokens))) {
        fprintf(stderr, "invalid loop group reference\n"); return 1;
    }
    std::vector<std::vector<int64_t>> erows_v;            // the vanilla routing: row index into rdd (token * NU + slot)
    if (ref_ok && !sparse) {
        erows_v.resize(E);
        for (int64_t t = 0; t < TA; ++t) for (int64_t k = 0; k < NU; ++k) erows_v[rdd->ids[t * NU + k]].push_back(t * NU + k);
    }

    // The group closes the feed-forward block: it writes into the stream, which already is some distance from the vanilla one after the attention
    // block; that distance is part of what the output of the group is pulled to take back (null: the graph did not give it)
    std::shared_ptr<const optiq_buffer<uint16_t>> drift = D.exit_drift ? writer_units(D.exit_drift,D,wd.name,R,GT) : ref_ok ? writer_units(drift_mid(D, R, sparse ? GT : TA, wd.name), D, wd.name, R, sparse ? GT : TA) : nullptr;
    if (folded && !sparse && drift && !D.exit_drift) {
        if (drift->size() != size_t(TA) * R) throw std::runtime_error("visit drift geometry mismatch");
        auto sum = std::make_shared<optiq_buffer<uint16_t>>();
        sum->resize_uninitialized(size_t(GT) * R);
        uint16_t * const sum_ptr = sum->data();
        std::vector<std::vector<int64_t>> rows(GT);
        for (int64_t t = 0; t < TA; ++t) rows[token_of(t)].push_back(t);
        par_for(GT, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) for (int64_t r = 0; r < R; ++r) {
                float v = 0;
                for (auto j : rows[t]) v += bf16_to_float((*drift)[j * R + r]);
                sum_ptr[t * R + r] = float_to_bf16(v);
            }
        }, 64);
        require_finite_exit_drift(*sum);
        drift = std::move(sum);
    }
    if (drift && drift->size() != size_t(GT) * R) throw std::runtime_error("group drift geometry mismatch");
    std::vector<size_t> counts(E), counts_v(E);
    auto count_runs = [&](const std::vector<int64_t> & rows) {
        size_t count = 0;
        int64_t last = -1;
        for (auto row : rows) {
            const int64_t t = token_of(row / NU);
            if (t != last) { ++count; last = t; }
        }
        return count;
    };
    if (folded && !sparse) {
        // A member must have unique output tokens: CUDA scatter is not atomic.
        for (int64_t m = 0; m < E; ++m) {
            auto order = [&](int64_t a, int64_t b) { return token_of(a / NU) < token_of(b / NU); };
            std::stable_sort(erows[m].begin(), erows[m].end(), order);
            if (ref_ok) std::stable_sort(erows_v[m].begin(), erows_v[m].end(), order);
            first_rows[m].clear();
            int64_t last = -1, pos = -1;
            for (auto row : erows[m]) {
                const auto t = token_of(row / NU);
                if (t == last) continue;
                last = t; ++pos;
                if (g_seq_len > 0 && t % g_seq_len == 0) first_rows[m].push_back(pos);
            }
        }
    }
    if (!sparse) for (int64_t m = 0; m < E; ++m) {
        counts[m] = folded ? count_runs(erows[m]) : erows[m].size();
        if (ref_ok) counts_v[m] = folded ? count_runs(erows_v[m]) : erows_v[m].size();
    }
    // Shared expert: fold its gated visit rows once, independently for Q and
    // reference, then share the immutable result across all output shards.
    optiq_buffer<float> shared_q, shared_v;
    std::vector<int32_t> shared_tokens;
    if (folded && has_sh) {
        const size_t width = ws.ne0;
        std::vector<int32_t> positions(GT, -1);
        for (auto t : D.loop_tokens) positions[t] = 0;
        first_rows[E].clear();
        for (int64_t t = 0; t < GT; ++t) if (positions[t] == 0) {
            positions[t] = (int32_t) shared_tokens.size();
            if (g_seq_len > 0 && t % g_seq_len == 0) first_rows[E].push_back(positions[t]);
            shared_tokens.push_back((int32_t) t);
        }
        shared_q.assign(shared_tokens.size() * width, 0.0f);
        if (ref_ok) shared_v.assign(shared_tokens.size() * width, 0.0f);
        const auto & qx = static_cast<const optiq_dump &>(*ds).X;
        const auto & qg = static_cast<const optiq_dump &>(*dg).X;
        // Stable counting scatter: each destination owns its visits in original order.
        optiq_buffer<size_t> offsets(shared_tokens.size() + 1, 0);
        optiq_buffer<size_t> visits(TA);
        auto * const off = offsets.data();
        auto * const visit = visits.data();
        for (int64_t row = 0; row < TA; ++row)
            ++off[size_t(positions[token_of(row)]) + 1];
        for (size_t i = 1; i < offsets.size(); ++i) off[i] += off[i - 1];
        // Scatter backwards using end offsets, then restore run boundaries.
        for (int64_t row = TA; row > 0; --row)
            visit[--off[size_t(positions[token_of(row - 1)]) + 1]] = size_t(row - 1);
        for (size_t i = 0; i < shared_tokens.size(); ++i) off[i] = off[i + 1];
        off[shared_tokens.size()] = size_t(TA);
        float * const sq = shared_q.data();
        float * const sv = ref_ok ? shared_v.data() : nullptr;
        const float * const x = qx.data();
        const float * const g = qg.data();
        const float * const vg = ref_ok && rdg ? static_cast<const optiq_dump &>(*rdg).X.data() : nullptr;
        const uint16_t * const vx = ref_ok ? static_cast<const optiq_dump &>(*rds).Xh.data() : nullptr;
        par_for(shared_tokens.size(), [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const size_t dst = size_t(i) * width;
                for (size_t j = off[i]; j < off[i + 1]; ++j) {
                    const size_t row = visit[j], src = row * width;
                    const float gq = g[row], gv = vg ? vg[row] : 1.0f;
                    for (size_t k = 0; k < width; ++k) {
                        sq[dst + k] += gq * x[src + k];
                        if (ref_ok) sv[dst + k] += gv * optiq_reference::within_reference_precision(
                            x[src + k], vx[src + k]);
                    }
                }
            }
        }, 64);
    }
    if (folded && has_sh) {
        if (D.consume_group_inputs) ds->X.clear();
        if (ref_ok && g_ref->consume_group_inputs) rds->Xh.clear();
    }
    // Legacy visit rows are reduced once per stage, in stable token-run order.
    // The reference must be prepared first: precision matching reads Q rows.
    optiq_buffer<float> legacy_q_backing;
    std::vector<optiq_expert_rows> legacy_q, legacy_v;
    if (folded && !sparse) {
        legacy_q.resize(E);
        if (ref_ok) legacy_v.resize(E);
        const float * actual = static_cast<const optiq_dump &>(*dd).X.data();
        auto prepare_legacy = [&](bool vanilla) {
            auto & cache = vanilla ? legacy_v : legacy_q;
            const auto & routing = static_cast<const optiq_dump &>(*(vanilla ? rdw : dw)).X;

            const bool inplace = !vanilla && D.consume_group_inputs;
            float * backing = inplace ? legacy_q_backing.data() : nullptr;
            if (inplace) actual = backing;
            for (int64_t m = 0; m < E; ++m) {
                const auto & rows = vanilla ? erows_v[m] : erows[m];
                auto & dst = cache[m];
                std::vector<size_t> runs;
                for (size_t i = 0; i < rows.size(); ++i) {
                    const int32_t t = (int32_t) token_of(rows[i] / NU);
                    if (dst.tokens.empty() || dst.tokens.back() != t) {
                        dst.tokens.push_back(t);
                        runs.push_back(i);
                    }
                }
                runs.push_back(rows.size());
                if (dst.tokens.size() > SIZE_MAX / size_t(n)) throw std::length_error("folded member extent");
                if (inplace) {
                    dst.stored_width = n;
                    dst.borrowed_rows = backing;
                    dst.order.resize_uninitialized(dst.tokens.size());
                    for (size_t i = 0; i < dst.tokens.size(); ++i) dst.order[i] = rows[runs[i]];
                } else dst.contiguous.resize_uninitialized(dst.tokens.size() * size_t(n));
                float * const out = inplace ? backing : dst.contiguous.data();
                par_for(dst.tokens.size(), [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        float * d = out + (inplace ? size_t(rows[runs[i]]) : size_t(i)) * n;
                        for (size_t j = runs[i]; j < runs[i+1]; ++j) {
                            const int64_t row = rows[j];
                            const float c = routing[row];
                            const float * matched = nullptr;
                            if (vanilla) for (int64_t slot = 0; slot < NU; ++slot) {
                                const int64_t r = row / NU * NU + slot;
                                if (dd->ids[r] == m) { matched = actual + size_t(r) * n; break; }
                            }
                            for (int k = 0; k < n; ++k) {
                                const size_t pos = size_t(row) * n + k;
                                const float v = c * (vanilla ? (matched ? optiq_reference::within_reference_precision(matched[k], rdd->reference_row(size_t(row))[k]) : bf16_to_float(rdd->reference_row(size_t(row))[k])) : actual[pos]);
                                if (j == runs[i]) d[k] = v; else d[k] += v;
                            }
                        }
                    }
                }, 64);
            }
        };
        if (ref_ok && rdd->segmented_reference) {
            // Visit order is the stable tie-breaker in erows_v. Process each
            // source segment once, allocating accumulators only on first use.
            struct accumulator_index { size_t row, segment, task; };
            std::vector<std::unordered_map<int32_t, accumulator_index>> index(E);
            const auto & routing = static_cast<const optiq_dump &>(*rdw).X;
            const size_t total = size_t(TA) * NU;
            constexpr size_t S = optiq_dump::reference_segment_rows;
            struct visit { const uint16_t * ref; const float * matched; float coeff; size_t next; };
            struct task { float * out; size_t first, last; bool fresh; };
            std::array<visit, S> visits;
            std::array<task, S> tasks;
            for (size_t b = 0; b < total; b += S) {
                const size_t end = std::min(total, b + S), segment = b / S;
                size_t ntasks = 0;
                // Resolve allocations and mutable accessors before workers start.
                // A task owns one destination row and its stable visit chain.
                for (size_t row = b; row < end; ++row) {
                    const int32_t m = rdd->ids[row], token = int32_t(token_of(row / NU));
                    auto & dst = legacy_v[m];
                    auto inserted = index[m].try_emplace(token, accumulator_index{dst.tokens.size(), segment, ntasks});
                    auto & entry = inserted.first->second;
                    const size_t j = row - b;
                    const uint16_t * vr = rdd->reference_row(row);
                    const float * matched = nullptr;
                    for (int64_t slot = 0; slot < NU; ++slot) {
                        const size_t r = row / NU * NU + slot;
                        if (dd->ids[r] == m) { matched = actual + r * n; break; }
                    }
                    visits[j] = {vr, matched, routing[row], S};
                    if (inserted.second || entry.segment != segment) {
                        float * out = inserted.second ? dst.append(token, n) : dst.row(entry.row, n);
                        entry.segment = segment;
                        entry.task = ntasks;
                        tasks[ntasks++] = {out, j, j, inserted.second};
                    } else {
                        auto & t = tasks[entry.task];
                        visits[t.last].next = j;
                        t.last = j;
                    }
                }
                par_for(ntasks, [&](int64_t first, int64_t last) {
                    for (int64_t i = first; i < last; ++i) {
                        const auto & t = tasks[i];
                        bool fresh = t.fresh;
                        for (size_t j = t.first; j != S; j = visits[j].next) {
                            const auto & v = visits[j];
                            for (int k = 0; k < n; ++k) {
                                const float value = v.coeff * (v.matched ? optiq_reference::within_reference_precision(v.matched[k], v.ref[k]) : bf16_to_float(v.ref[k]));
                                if (fresh) t.out[k] = value; else t.out[k] += value;
                            }
                            fresh = false;
                        }
                    }
                }, 16);
                // All readers have joined before releasing the BF16 segment.
                if (g_ref->consume_group_inputs) rdd->reference_segments[segment].clear();
            }
            for (auto & dst : legacy_v) dst.prepare(n, n);
        } else if (ref_ok) prepare_legacy(true);
        if (ref_ok && g_ref->consume_group_inputs) rdd->clear_reference();
        if (D.consume_group_inputs) legacy_q_backing = std::move(dd->X);
        prepare_legacy(false);
        if (D.consume_group_inputs && !legacy_q_backing.empty()) {
            // Compact in ascending physical-row order: destination <= source,
            // so no unread folded row can be overwritten.
            struct folded_row { size_t physical, target; };
            size_t count = 0;
            for (const auto & dst : legacy_q) count += dst.tokens.size();
            optiq_buffer<folded_row> index;
            index.resize_uninitialized(count);
            auto * entries = index.data();
            size_t j = 0;
            for (const auto & dst : legacy_q) {
                for (size_t i = 0; i < dst.tokens.size(); ++i) {
                    entries[j] = {dst.order[i], j};
                    ++j;
                }
            }
            if (count) std::sort(entries, entries + count, [](const folded_row & a, const folded_row & b) {
                return a.physical < b.physical;
            });
            float * backing = legacy_q_backing.data();
            for (size_t i = 0; i < count; ++i) {
                const auto & row = entries[i];
                if (row.physical != i)
                    std::memmove(backing + i * size_t(n), backing + row.physical * size_t(n), size_t(n) * sizeof(float));
            }
            // Each target is unique and denotes expert-major logical order.
            // Resolve permutation cycles within the compact prefix only.
            for (size_t i = 0; i < count; ++i) {
                while (entries[i].target != i) {
                    const size_t target = entries[i].target;
                    std::swap_ranges(backing + i * size_t(n), backing + (i + 1) * size_t(n),
                                     backing + target * size_t(n));
                    std::swap(entries[i].target, entries[target].target);
                }
            }
            index.clear();
            legacy_q_backing.trim_tail(count * size_t(n));
            size_t offset = 0;
            for (auto & dst : legacy_q) {
                dst.borrowed_rows = backing + offset * size_t(n);
                offset += dst.tokens.size();
                dst.order.clear();
            }
        }
        if (D.consume_group_inputs) {
            dd->X.clear();
            if (has_sh) ds->X.clear();
        }
        if (ref_ok && g_ref->consume_group_inputs && has_sh) rds->Xh.clear();
        erows.clear(); erows_v.clear();
    }
    if (sparse) {
        auto prepare = [&](optiq_dump & dump) {
            for (auto & kv : dump.experts) kv.second.prepare(dump.C, n);

        };
        prepare(*dd);
        if (ref_ok && rdd != dd) prepare(*rdd);
        for (const auto & kv : dd->experts) {
            const auto & tokens = kv.second.tokens;
            for (size_t i = 0; i < tokens.size(); ++i)
                if (g_seq_len > 0 && tokens[i] % g_seq_len == 0) first_rows[kv.first].push_back(i);
        }
    }
    if (ref_ok && !drift && g_ref) fprintf(stderr, "%s: the distance of the stream after the attention block is not known: the group is pulled to the vanilla output only\n", wd.name.c_str());

    // Rows of the group are split over the devices. Every shard keeps its error group (rows x tokens floats) resident while the
    // members go through it, so a member's input rows cross the PCIe bus once per device and pass. With one shard per device
    // that is 4 uploads of a member (Y, D, two sweeps); many small shards uploaded it 4 times each. When the devices cannot
    // hold their share, the rows are cut into more shards (a multiple of the number of devices) that run one after another.
    const int64_t nd = (int64_t) devs.size();
    // Shared expert activations and prepared weights are already resident. Only
    // incremental per-shard allocations belong in the concurrency calculation.
    const int max_width = std::max(n, has_sh ? (int) ws.ne0 : n);
    int64_t max_tokens = 1;
    size_t max_gather = 0, max_metadata = 0;
    for (int64_t m = 0; m < M; ++m) {
        const size_t width = m < E ? wd.ne0 : ws.ne0;
        size_t tq = 0, tv = 0;
        if (sparse) {
            auto q = dd->experts.find(m);
            if (q != dd->experts.end()) tq = q->second.tokens.size();
            if (ref_ok) { auto v = rdd->experts.find(m); if (v != rdd->experts.end()) tv = v->second.tokens.size(); }
        } else {
            tq = m < E ? counts[m] : folded ? shared_tokens.size() : TA;
            tv = ref_ok ? (m < E ? counts_v[m] : folded ? shared_tokens.size() : TA) : 0;
            if (!folded) max_gather = std::max(max_gather, std::max(m < E ? tq : size_t(0), folded && m == E ? size_t(0) : tv) * width * sizeof(float));
            if (!folded) max_metadata = std::max(max_metadata, std::max(tq, tv) * (sizeof(float) + sizeof(int32_t)));
        }
        max_tokens = std::max<int64_t>(max_tokens, std::max(tq, tv));
    }
    int workers = (int) optiq_env_int("OPTIQ_GROUP_WORKERS", 2, 1, 16);
    size_t kAhead = (size_t) optiq_env_int("OPTIQ_AHEAD", 4, 1, 1 << 16);
    kAhead = std::min<size_t>(kAhead, M);
    const size_t requested_shards = (size_t) optiq_env_int("OPTIQ_SHARDS", 1, 1, 1 << 16);
    std::vector<int64_t> bound;
    int64_t S = 0, nthreads = 0;
    std::vector<std::vector<int64_t>> lane_shards;
    std::vector<int> shard_devices;
    optiq_buffer<uint8_t> all_q(pwd->plain_rows().size());
    optiq_buffer<uint8_t> sh(has_sh ? pws->plain_rows().size() : 0);
    optiq_mem::shed();
    const size_t host_room = optiq_storage_detail::incremental_room();
    const size_t tile_mb = (size_t) optiq_env_int("OPTIQ_TILE_MB", 32, 1, 1 << 20);
    const long double tile = std::min<long double>((long double) tile_mb * (1 << 20), (long double) max_tokens * max_width * 4);
    const long double shared_moments = D.exit_drift ? 0 : (long double) M * max_width * sizeof(float);
    // Cached pinned tiles can be up to twice the requested size plus 8 MiB each.
    const long double pinned = 4 * tile + (size_t(16) << 20);
    const long double member_fixed = max_gather + (long double) max_metadata;
    for (; workers >= 1; --workers) {
        struct lane { int device; int64_t cap; };
        std::vector<lane> candidates;
        for (int64_t i = 0; i < nd; ++i) {
            const int64_t cap = optiq_group_row_capacity(devs[i], GT, R, workers, max_width, max_tokens, ref_ok ? 1 : 0);
            if (cap > 0) for (int j = 0; j < workers; ++j) candidates.push_back({devs[i], cap});
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](const lane & a, const lane & b) { return a.cap > b.cap; });
        if (candidates.size() > size_t(R)) candidates.resize(R);
        const long double moment_scratch = D.exit_drift ? 0 : 8.L * max_width * (1 + std::max(1u, std::thread::hardware_concurrency()));
        for (size_t ahead = kAhead; ahead >= 1 && bound.empty(); --ahead) {
            const long double fixed = pinned + 4.L * max_tokens + M + (ahead + 1) * (member_fixed + moment_scratch);
            const long double per_row = 4.L * max_width + 1024.L + (ahead + 1) * 12.L * max_width;
            for (int64_t lanes = candidates.size(); lanes >= 1; --lanes) {
                const long double room = host_room - shared_moments - lanes * fixed;
                if (room < lanes * per_row) continue;
                const int64_t host_rows = (int64_t) std::min<long double>(R, std::floor(room / per_row));
                // Allocate the shared host row budget proportionally to each lane's GPU capacity.
                // Each lane keeps its own maximum for its entire lifetime, including cached tiles.
                std::vector<int64_t> caps(lanes, 1);
                long double total = 0;
                for (int64_t j = 0; j < lanes; ++j) total += candidates[j].cap - 1;
                int64_t left = host_rows - lanes;
                const int64_t extra = (int64_t) std::min<long double>(left, total);
                for (int64_t j = 0; j < lanes; ++j) {
                    const int64_t add = total ? (int64_t) std::floor(extra * (long double)(candidates[j].cap - 1) / total) : 0;
                    caps[j] += add; left -= add;
                }
                for (int64_t j = 0; j < lanes && left > 0; ++j) {
                    const int64_t add = std::min(left, candidates[j].cap - caps[j]);
                    caps[j] += add; left -= add;
                }
                int64_t wave_cap = 0;
                for (auto c : caps) wave_cap += c;
                const int64_t wanted = std::min<int64_t>(R, requested_shards);
                const int64_t waves = std::max(1 + (R - 1) / wave_cap, 1 + (wanted - 1) / lanes);
                // Divide each wave proportionally, then split existing shards if the requested minimum needs it.
                std::vector<std::pair<int64_t, int64_t>> pieces;
                int64_t remaining = R;
                for (int64_t w = 0; w < waves && remaining; ++w) {
                    const int64_t count = 1 + (remaining - 1) / (waves - w);
                    int64_t assigned = 0, cumulative = 0;
                    for (int64_t j = 0; j < lanes; ++j) {
                        cumulative += caps[j];
                        const int64_t end = (int64_t)((long double)count * cumulative / wave_cap);
                        const int64_t rows = (j + 1 == lanes ? count : end) - assigned;
                        if (rows) pieces.emplace_back(j, rows);
                        assigned += rows;
                    }
                    remaining -= count;
                }
                for (size_t j = 0; pieces.size() < size_t(wanted) && j < pieces.size(); ++j) {
                    while (pieces[j].second > 1 && pieces.size() < size_t(wanted)) {
                        const auto lane_id = pieces[j].first;
                        const auto half = pieces[j].second / 2;
                        pieces[j].second -= half;
                        pieces.emplace_back(lane_id, half);
                    }
                }
                bound.push_back(0);
                lane_shards.resize(lanes);
                for (const auto & piece : pieces) {
                    const auto j = piece.first, rows = piece.second;
                    if (rows <= 0 || rows > caps[j]) throw std::runtime_error("invalid group shard capacity");
                    lane_shards[j].push_back(shard_devices.size());
                    shard_devices.push_back(candidates[j].device);
                    bound.push_back(bound.back() + rows);
                }
                if (bound.back() != R) throw std::runtime_error("invalid group shard coverage");
                S = shard_devices.size(); nthreads = lanes; kAhead = ahead;
                break;
            }
        }
        if (!bound.empty()) break;
    }
    if (bound.empty()) { fprintf(stderr, "no workspace for one MoE output row\n"); return 1; }
    const bool can_repair = ref_ok && !oq_fmt_of(oq_type_of(pwd->qt)).grid &&
                            (!has_sh || !oq_fmt_of(oq_type_of(pws->qt)).grid);
    const int tail_sweeps = (int) optiq_env_int("OPTIQ_GROUP_TAIL_SWEEPS", 0, 0, 4);
    if (tail_sweeps && !can_repair) optiq_env_ignored("OPTIQ_GROUP_TAIL_SWEEPS", ref_ok ? "the repair sweeps do not take the grid I-quants" : "the group has no vanilla reference to repair against");
    const int nrepair = can_repair ? tail_sweeps : 0;
    const int nsweeps = 2 + nrepair;
    const std::string group_scope = "L" + L.substr(4, L.size() - 5) + "/MoE";
    optiq_log::write(stderr, group_scope, optiq_log::tone::label,
        "%lld routed experts + %d shared | %lld output-row shards | %lld GPUs | build %d passes + search 2 sweeps",
        (long long) E, has_sh ? 1 : 0, (long long) S, (long long) nd, ref_ok ? 4 : 2);
    struct sweep_stat { double k2 = 0, dmax = 0, secs = 0; int64_t brk = 0, sb = 0, eb = 0; };
    std::vector<std::vector<sweep_stat>> stat(S, std::vector<sweep_stat>(nsweeps));
    std::vector<std::vector<float>> peaks(nsweeps, std::vector<float>(R));
    std::atomic<bool> failed{false};
    const auto t_all = std::chrono::steady_clock::now();
    const double t_load = std::chrono::duration<double>(t_all - t_enter).count();
    // Every expert is visited once per shard in each phase: the passes that build the group (with a reference four: the vanilla output, the
    // pull, the linear terms of the pull, the starts) and the two sweeps. These are work visits, not neurons or distinct experts; build/search
    // costs differ. (The passes that make the output against the vanilla one for the log after a sweep are not counted.)
    const int nbuild = ref_ok ? 4 : 2;
    std::vector<std::atomic<int64_t>> phase_done(nbuild + nsweeps);
    for (auto & phase : phase_done) phase.store(0);
    optiq_progress group_progress(group_scope, "", S * M * (nbuild + nsweeps), true, "", 0, [&] {
        const char * with_ref[] = {"reference", "pull", "adjoint", "starts", "search 1/2", "search 2/2"};
        const char * without[] = {"signal", "starts", "search 1/2", "search 2/2"};
        const char * const * names = ref_ok ? with_ref : without;
        std::string text;
        for (int i = 0; i < nbuild + nsweeps; ++i) {
            char percent[32];
            std::snprintf(percent, sizeof(percent), " %3.0f%%", 100.0 * double(phase_done[i].load()) / double(S * M));
            if (i) text += " | ";
            text += i < nbuild + 2 ? names[i] : "repair " + std::to_string(i - nbuild - 1); text += percent;
        }
        return text;
    });
    auto visit_done = [&](int phase) { ++phase_done[phase]; group_progress.advance(); };

    // Moments depend on member inputs, not on the output rows of a shard.
    struct member_moments { std::once_flag once; std::vector<float> values; };
    std::vector<member_moments> moments(D.exit_drift ? 0 : M);
    uint8_t * const all_q_ptr = all_q.data();
    uint8_t * const sh_ptr = sh.data();
    enum member_pass { pass_vanilla, pass_signal, pass_pull, pass_adjoint, pass_starts, pass_output, pass_search };
    auto shard = [&](int64_t si) {
        const int device = shard_devices[si];
        const int64_t r0 = bound[si], r1 = bound[si + 1], Rs = r1 - r0;
        optiq_buffer<uint8_t> ready_owner(M, 0);
        uint8_t * const ready = ready_owner.data();
        // the members differ in the width of their inputs (the routed experts and the shared expert have their own hidden widths)
        auto nm = [&](int64_t m) { return m < E ? (int) wd.ne0 : (int) ws.ne0; };
        auto qm = [&](int64_t m) { return m < E ? pwd->qt : pws->qt; };                    // and the type of its quantization
        // the rows of this shard of member m as floats: in place for a matrix, made into `own` for a bank kept as the file has it
        auto shard_rows = [&](int64_t m, optiq_buffer<float> & own) -> const float * {
            const wtensor & w = m < E ? wd : ws;
            if (!w.data.empty()) return static_cast<const optiq_buffer<float> &>(w.data).data() + ((size_t) (m < E ? m : 0) * R + r0) * nm(m);
            own.resize_uninitialized((size_t) Rs * nm(m));
            w.rows(m < E ? m : 0, r0, Rs, own.data());
            return static_cast<const optiq_buffer<float> &>(own).data();
        };
        auto plain_at = [&](int64_t m) -> const uint8_t * {
            const size_t rb = ggml_row_size((ggml_type) qm(m), nm(m));
            return (m < E ? pwd->plain_rows().data() + (size_t) m * R * rb : pws->plain_rows().data()) + (size_t) r0 * rb;
        };
        auto candidate_at = [&](int64_t m) -> uint8_t * {
            const size_t rb = ggml_row_size((ggml_type) qm(m), nm(m));
            return (m < E ? all_q_ptr + (size_t) m * R * rb : sh_ptr) + (size_t) r0 * rb;
        };
        auto current_at = [&](int64_t m) -> const uint8_t * {
            return ready[m] ? candidate_at(m) : plain_at(m);
        };
        // what a member needs on the host; built by a task that runs while the device works on the member before
        struct memb {
            optiq_owned_array<float> Aown;      // short-lived gather target: plain memory, never a scratch file
            optiq_buffer<float> c, rows;        // rounding error for the starts, dequantized weights for the output report
            std::vector<int32_t> tok;
            const std::vector<int32_t> * shared_tokens = nullptr;
            const int32_t * token_data() const { return shared_tokens ? shared_tokens->data() : tok.data(); }
            const float * coefficients() const { return shared_tokens ? nullptr : c.data(); }
            const float * A = nullptr;
            optiq_owned_array<uint16_t> A16own;  // the gather of a member whose capture is bf16
            const uint16_t * A16 = nullptr;      // its inputs in bf16 (A null): the engine widens them on the device
            optiq_activation_source source{};
            const optiq_activation_source * input_source() const { return source.row ? &source : nullptr; }
            int64_t T = 0;
            optiq_mem::gate hold;                 // the memory of Aown, from the issue of the member to its use
            optiq_buffer<float> xown;             // the rows of the shard of an expert of a bank kept as the file has it, as floats
            const float * x = nullptr;            // the rows of the shard of the member as floats
            std::vector<double> dot;              // with the pull of the group, in a sweep: TA e . v of every row of its current state
        };
        // Legacy loop dumps contain one row per visit. Count the sorted token runs
        // before allocating the member, so no unfused activation array is needed.
        // (an input in bf16 is 2 bytes; the rows of the shard of an expert of a bank kept as the file has it are made floats too)
        const size_t in_q = !dd->Xb.empty() ? 2 : sizeof(float), in_v = !dd->Xb.empty() ? 2 : sizeof(float);
        auto shard_bytes = [&](int64_t m) -> size_t { return m < E && wd.data.empty() ? (size_t) Rs * nm(m) * sizeof(float) : 0; };
        auto member_bytes = [&](int64_t m) -> size_t { return shard_bytes(m) + (folded ? 0 : m < E ? counts[m] * (size_t) nm(m) * in_q : 0); };
        auto member_bytes_v = [&](int64_t m) -> size_t {
            return shard_bytes(m) + (folded ? 0 : m < E ? counts_v[m] * (size_t) nm(m) * in_v : (has_sh && !ds->Xb.empty()) ? 0 : (size_t) TA * nm(m) * sizeof(float));
        };
        auto make_memb = [&](int64_t m, member_pass kind) {
            const bool vanilla = kind == pass_vanilla;
            const int n = nm(m);
            memb mb;
            mb.x = shard_rows(m, mb.xown);              // (the buffer moves with the member, its data stays where it is)
            if (folded && m == E) {
                mb.T = shared_tokens.size();
                mb.A = vanilla ? static_cast<const optiq_buffer<float> &>(shared_v).data() : static_cast<const optiq_buffer<float> &>(shared_q).data();
                mb.shared_tokens = &shared_tokens;
                if (vanilla) return mb;
            } else if (folded && !sparse) {
                const auto & prepared = (vanilla ? legacy_v : legacy_q)[m];
                mb.T = prepared.tokens.size();
                if (prepared.borrowed_rows || !prepared.segments.empty()) mb.source = prepared.source();
                else mb.A = prepared.contiguous.data();
                mb.shared_tokens = &prepared.tokens;
                if (vanilla) return mb;
            } else if (sparse) {
                const auto & experts = static_cast<const optiq_dump &>(*(vanilla ? rdd : dd)).experts;
                auto it = experts.find(m);
                if (it != experts.end()) {
                    mb.T = it->second.tokens.size();
                    mb.source = it->second.source();
                    mb.shared_tokens = &it->second.tokens;
                }
                if (vanilla) return mb;
            } else if (vanilla) {
                // the member on the vanilla stream: the inputs of the bf16 expert there, the router weights of the vanilla routing
                const uint16_t * src = m < E ? nullptr : static_cast<const optiq_dump &>(*rds).Xh.data();
                // a bf16 capture: the quantized input is a bf16 value too, so where it is in the rounding cell of the reference it
                // is the reference: the vanilla inputs are the reference rows as they are
                if (!(m < E ? dd : ds)->Xb.empty()) {
                    if (m < E) {
                        const auto & rows = erows_v[m];
                        mb.T = (int64_t) rows.size();
                        mb.c.resize(mb.T); mb.tok.resize(mb.T);
                        float * const coeff = mb.c.data();
                        if (mb.T) mb.A16own = optiq_owned_array<uint16_t>((size_t) mb.T * n);
                        uint16_t * dst = mb.T ? mb.A16own.data() : nullptr;
                        par_for(mb.T, [&](int64_t b, int64_t e) {
                            for (int64_t i = b; i < e; ++i) {
                                memcpy(dst + (size_t) i * n, rdd->reference_row(size_t(rows[i])), (size_t) n * 2);
                                coeff[i] = static_cast<const optiq_dump &>(*rdw).X[rows[i]];
                                mb.tok[i] = (int32_t) (rows[i] / NU);
                            }
                        }, 256);
                        mb.A16 = mb.T ? mb.A16own.data() : nullptr;
                    } else {
                        mb.T = TA;
                        mb.A16 = src;
                        if (rdg) { const auto & gate = static_cast<const optiq_dump &>(*rdg).X; mb.c.assign(gate.begin(), gate.end()); } else mb.c.assign((size_t) TA, 1.0f);
                        mb.tok.resize(TA);
                        for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
                    }
                    return mb;
                }
                if (m < E) {
                    const auto & rows = erows_v[m];
                    mb.T = (int64_t) rows.size();
                    mb.c.resize(mb.T); mb.tok.resize(mb.T);
                    float * const coeff = mb.c.data();
                    if (mb.T) mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                    float * dst = mb.T ? mb.Aown.data() : nullptr;
                    par_for(mb.T, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) {
                            const uint16_t * s = rdd->reference_row(size_t(rows[i]));
                            float * d = dst + (size_t) i * n;
                            // Routes may differ (or be reordered): only compare
                            // the same expert on the same output token.
                            const int64_t token = rows[i] / NU;
                            const float * actual = nullptr;
                            for (int64_t slot = 0; slot < NU; ++slot) {
                                const int64_t row = token * NU + slot;
                                if (dd->ids[row] == m) { actual = static_cast<const optiq_dump &>(*dd).X.data() + size_t(row) * n; break; }
                            }
                            for (int l = 0; l < n; ++l) d[l] = actual
                                ? optiq_reference::within_reference_precision(actual[l], s[l]) : bf16_to_float(s[l]);
                            coeff[i] = static_cast<const optiq_dump &>(*rdw).X[rows[i]];
                            mb.tok[i] = (int32_t) (rows[i] / NU);
                        }
                    }, 256);
                } else {
                    mb.T = TA;
                    mb.Aown = optiq_owned_array<float>((size_t) TA * n);
                    float * dst = mb.Aown.data();
                    par_for(TA, [&](int64_t b, int64_t e) {
                        for (int64_t t = b; t < e; ++t) {
                            const uint16_t * s = src + (size_t) t * n;
                            float * d = dst + (size_t) t * n;
                            const float * actual = static_cast<const optiq_dump &>(*ds).X.data() + size_t(t) * n;
                            for (int l = 0; l < n; ++l)
                                d[l] = optiq_reference::within_reference_precision(actual[l], s[l]);
                        }
                    }, 256);
                    if (rdg) { const auto & gate = static_cast<const optiq_dump &>(*rdg).X; mb.c.assign(gate.begin(), gate.end()); } else mb.c.assign((size_t) TA, 1.0f);
                    mb.tok.resize(TA);
                    for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
                }
                mb.A = mb.T ? mb.Aown.data() : nullptr;
                return mb;
            }
            if (folded) { /* immutable expert input already bound */ }
            else if (m < E && !dd->Xb.empty()) {
                // the rows of one expert, bf16 as the capture keeps them, gathered on all cores
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.A16own = optiq_owned_array<uint16_t>((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                float * const coeff = mb.c.data();
                const uint16_t * src = static_cast<const optiq_dump &>(*dd).Xb.data();
                const auto & weights_x = static_cast<const optiq_dump &>(*dw).X;
                uint16_t * dst = mb.A16own.data();
                par_for(mb.T, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        memcpy(dst + (size_t) i * n, src + (size_t) rows[i] * n, (size_t) n * 2);
                        coeff[i] = weights_x[rows[i]];
                        mb.tok[i] = (int32_t) (rows[i] / NU);
                    }
                }, 1024);
                mb.A16 = mb.A16own.data();
            } else if (m == E && !ds->Xb.empty()) {
                mb.T = TA;
                mb.A16 = static_cast<const optiq_dump &>(*ds).Xb.data();
                const auto & gate = static_cast<const optiq_dump &>(*dg).X;
                mb.c.assign(gate.begin(), gate.end());
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            } else if (m < E) {
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                float * const coeff = mb.c.data();
                // the rows of one expert are scattered over the whole dump: gather them on all cores
                const optiq_buffer<float> & rows_x = dd->X, & weights_x = dw->X;
                const float * src = rows_x.data();
                float * dst = mb.Aown.data();
                par_for(mb.T, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        memcpy(dst + (size_t) i * n, src + (size_t) rows[i] * n, (size_t) n * 4);
                        coeff[i] = weights_x[rows[i]];
                        mb.tok[i] = (int32_t) (rows[i] / NU);
                    }
                }, 1024);
                mb.A = mb.Aown.data();
            } else {
                mb.T = TA;
                mb.A = static_cast<const optiq_dump &>(*ds).X.data();
                const auto & gate = static_cast<const optiq_dump &>(*dg).X;
                mb.c.assign(gate.begin(), gate.end());
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            }
            if (mb.T == 0 || kind == pass_starts || kind == pass_output) {
                const size_t bytes = (size_t) Rs * ggml_row_size((ggml_type) qm(m), n);
                if (!D.exit_drift && !ready[m]) {
                    optiq_buffer<uint8_t> initial;
                    // with the imatrix of the calibration text, the stock quantizer's start of the member (its slice of in_sum2)
                    const std::vector<float> imat = mb.T == 0 ? std::vector<float>()
                        : imatrix_columns(m < E ? wd.name : ws.name, m < E ? m : 0, m < E ? wd.ne0_orig : ws.ne0_orig, n);
                    if (mb.T == 0) quantize_rows(mb.x, Rs, n, nullptr, initial, qm(m));
                    else if (!imat.empty()) quantize_rows(mb.x, Rs, n, imat.data(), initial, qm(m));
                    else {
                        auto & mm = moments[m];
                        std::call_once(mm.once, [&] { mm.values = diag_m2(mb.A, mb.T, n, mb.input_source(), mb.A16); });
                        quantize_rows(mb.x, Rs, n, mm.values.data(), initial, qm(m));
                    }
                    memcpy(candidate_at(m), initial.data(), bytes);
                    ready[m] = 1;
                }
                if (mb.T == 0) {
                    if (!ready[m]) { memcpy(candidate_at(m), plain_at(m), bytes); ready[m] = 1; }
                    return mb;
                }
                dequant(current_at(m), Rs, n, mb.rows, qm(m));
                if (kind == pass_starts) {
                    const float * x = mb.x;
                    float * const err = mb.rows.data();
                    par_for((int64_t) mb.rows.size(), [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) err[i] -= x[i]; }, 1 << 16);
                }
            }
            return mb;
        };

        // The members are gathered on the host ahead of the device (OPTIQ_AHEAD of them). The passes over the members build the group in one buffer for the
        // shard (two would not fit next to the model): vanilla (-V, its RMS per row is t_r), signal (the bf16 output, no reference), pull (the bf16 members on the
        // quantized inputs and the drift, the first tokens taken back out: P, clipped at t_r in place), adjoint (the v of every member from what the buffer
        // holds), starts (the error of the rounding D), output (the quantized members whole, on -V and the drift: the output against the vanilla one, for the log after a sweep)
        // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
        // The pull P is what the output is from the vanilla one before the members are rounded (the upstream and the routing), P~ = P clipped at t_r. The tail of the
        // search is the one of D, the error of the rounding, and the pull is in kappa2 only:
        //     TA kappa2_r = sum_t (D + P~)^2 = sum_t D^2 + 2 sum_t D P~ + sum_t P~^2,   sum_t D P~ = sum over the members of TA e . v,   v = (c A)' P~ / TA
        // so the engine needs v, sum P~^2 and sum_t (D - the member) P~, and P is not kept (optiq-engine.h).
        // END mathematical exposition.
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> gD_owner(optiq_group_create(device, Rs, GT), optiq_group_free);
        if (!gD_owner) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) Rs, (long long) TA); failed = true; return; }
        optiq_group * const gD = gD_owner.get();
        std::vector<float> tsig(Rs);
        std::vector<optiq_buffer<float>> pull_v(ref_ok ? M : 0);
        std::vector<double> pull_sq(Rs), pull_dot(Rs);
        std::vector<double> repair_k2(nrepair > 1 ? Rs : 0);
        // out[r] = TA e_r . v_r for the error e [Rs][n] of member m (0 for a member without tokens: it puts nothing on the output)
        auto pull_dots = [&](int64_t m, const float * e, double * out) {
            const int n = nm(m);
            if (pull_v[m].empty()) { std::fill(out, out + Rs, 0.0); return; }
            const float * v = pull_v[m].data();
            par_for(Rs, [&](int64_t b, int64_t end) {
                for (int64_t r = b; r < end; ++r) {
                    double s = 0;
                    for (int l = 0; l < n; ++l) s += double(e[(size_t) r * n + l]) * v[(size_t) r * n + l];
                    out[r] = s * (double) GT;
                }
            }, 64);
        };
        // phase: the progress phase the visits count to (-1: none)
        auto run_pass = [&](member_pass kind, int phase) -> bool {
            const bool vanilla = kind == pass_vanilla;
            std::deque<std::future<memb>> ahead;
            int64_t issued = 0;
            auto fill = [&]() {
                while (ahead.size() < kAhead && issued < M) {
                    optiq_mem::gate g(vanilla ? member_bytes_v(issued) : member_bytes(issued), "MoE member", ahead.empty());
                    if (!g.ok()) break;               // not enough memory for one more ahead: the device gets on with what it has
                    const int64_t m = issued++;
#ifdef _WIN32
                    auto gp = std::make_shared<optiq_mem::gate>(std::move(g));
                    ahead.push_back(std::async(std::launch::async, [&make_memb, m, kind, gp]() mutable {
                        memb mb = make_memb(m, kind);
                        mb.hold = std::move(*gp);
                        return mb;
                    }));
#else
                    ahead.push_back(std::async(std::launch::async, [&make_memb, m, kind, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, kind);
                        mb.hold = std::move(g);
                        return mb;
                    }));
#endif
                }
            };
            fill();
            if (kind == pass_starts) std::fill(pull_dot.begin(), pull_dot.end(), 0.0);
            for (int64_t m = 0; m < M; ++m) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); return false; }
                memb mb = ahead.front().get();
                ahead.pop_front();
                fill();
                if (mb.T == 0) { if (phase >= 0) visit_done(phase); continue; }
                const int n = nm(m);
                if (kind == pass_adjoint) {
                    optiq_mem::gate g((size_t) Rs * n * sizeof(float), "MoE pull");
                    pull_v[m].resize_uninitialized((size_t) Rs * n);
                    if (optiq_group_adjoint_source(gD, mb.A, mb.input_source(), mb.A16, mb.T, n, mb.coefficients(), mb.token_data(), pull_v[m].data())) return false;
                } else {
                    const auto & first = first_rows[m];
                    // (the first token of a sequence is not pulled: there the bf16 weights of the member are taken back out)
                    const bool bos = (kind == pass_pull || kind == pass_output) && !first.empty();
                    const float * const E = kind == pass_starts || kind == pass_output ? mb.rows.data() : mb.x;
                    if (optiq_group_add_source(gD, mb.A, mb.input_source(), mb.A16, mb.T, n, E, Rs, mb.coefficients(), mb.token_data(),
                                               vanilla ? -1.0f : 1.0f, bos ? mb.x : nullptr, bos ? first.data() : nullptr, bos ? int64_t(first.size()) : 0)) return false;
                    if (kind == pass_starts && ref_ok) {
                        std::vector<double> d(Rs);
                        pull_dots(m, mb.rows.data(), d.data());
                        for (int64_t r = 0; r < Rs; ++r) pull_dot[r] += d[r];
                    }
                }
                if (phase >= 0) visit_done(phase);
            }
            return true;
        };
        // -V, nothing on the first token of a sequence (tsig includes every vanilla token, and there only the error of the rounding is fitted), the drift
        auto vanilla_side = [&](int phase, bool sizes) -> bool {
            if (!run_pass(pass_vanilla, phase)) return false;
            if (sizes) {
                std::vector<double> s2(Rs), mx(Rs);
                if (optiq_group_row_stats(gD, s2.data(), mx.data())) return false;
                for (int64_t r = 0; r < Rs; ++r) tsig[r] = (float) sqrt(s2[r] / (double) GT);
            }
            if (g_seq_len > 0 && optiq_group_clear_first(gD, g_seq_len)) return false;
            return !drift || optiq_group_add_drift(gD, drift->data(), R, r0, g_seq_len) == 0;
        };
        if (ref_ok) {
            if (!vanilla_side(0, true) || !run_pass(pass_pull, 1) || optiq_group_clip(gD, tsig.data(), pull_sq.data()) ||
                !run_pass(pass_adjoint, 2) || optiq_group_clear(gD) || !run_pass(pass_starts, 3)) { failed = true; return; }
        } else {
            if (!run_pass(pass_signal, 0)) { failed = true; return; }
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gD, s2.data(), mx.data())) { failed = true; return; }
            for (int64_t r = 0; r < Rs; ++r) tsig[r] = (float) sqrt(s2[r] / (double) GT);
            if (optiq_group_clear(gD) || !run_pass(pass_starts, 1)) { failed = true; return; }
        }
        // out[r] = TA e_r . v_r for the state `blocks` of member m (e = its weights less the bf16 ones x)
        auto state_dots = [&](int64_t m, const uint8_t * blocks, const float * x, double * out) {
            const int n = nm(m);
            optiq_buffer<float> xq;
            dequant(blocks, Rs, n, xq, qm(m));
            float * const e = xq.data();
            par_for((int64_t) Rs * n, [&](int64_t b, int64_t end) { for (int64_t i = b; i < end; ++i) e[i] -= x[i]; }, 1 << 16);
            pull_dots(m, e, out);
        };
        for (int sweep = 0; sweep < nsweeps && !failed; ++sweep) {
            const bool repair = sweep >= 2;
            if (repair && stat[si][sweep - 1].brk == 0) {
                stat[si][sweep] = stat[si][sweep - 1];
                stat[si][sweep].secs = 0;
                stat[si][sweep].sb = stat[si][sweep].eb = 0;
                std::copy_n(peaks[sweep - 1].data() + r0, Rs, peaks[sweep].data() + r0);
                for (int64_t m = 0; m < M; ++m) visit_done(nbuild + sweep);
                continue;
            }
            optiq_report tot{};
            double secs_tot = 0;
            std::deque<std::future<memb>> sweep_ahead;
            int64_t sweep_issued = M - 1;
            auto sweep_fill = [&]() {
                while (sweep_ahead.size() < kAhead && sweep_issued >= 0) {
                    optiq_mem::gate g(member_bytes(sweep_issued), "MoE member", sweep_ahead.empty());
                    if (!g.ok()) break;
                    const int64_t m = sweep_issued--;
#ifdef _WIN32
                    auto gp = std::make_shared<optiq_mem::gate>(std::move(g));
                    sweep_ahead.push_back(std::async(std::launch::async, [&make_memb, &state_dots, &current_at, &ref_ok, &Rs, repair, m, gp]() mutable {
                        memb mb = make_memb(m, pass_search);
                        if (ref_ok && !repair && mb.T) { mb.dot.resize(Rs); state_dots(m, current_at(m), mb.x, mb.dot.data()); }
                        mb.hold = std::move(*gp);
                        return mb;
                    }));
#else
                    sweep_ahead.push_back(std::async(std::launch::async, [&make_memb, &state_dots, &current_at, &ref_ok, &Rs, repair, m, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, pass_search);
                        // with the pull: the share of the member's start in sum_t D P~ (its state changes only in its own turn, after this)
                        if (ref_ok && !repair && mb.T) { mb.dot.resize(Rs); state_dots(m, current_at(m), mb.x, mb.dot.data()); }
                        mb.hold = std::move(g);
                        return mb;
                    }));
#endif
                }
            };
            sweep_fill();
            for (int64_t m = M - 1; m >= 0 && !failed; --m) {              // the shared expert first, then the experts
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                memb mb = sweep_ahead.front().get();
                sweep_ahead.pop_front();
                sweep_fill();
                if (mb.T == 0) { visit_done(nbuild + sweep); continue; }
                const int n = nm(m);
                const size_t rb = ggml_row_size((ggml_type) qm(m), n);
                const uint8_t * plain = (m < E ? pwd->plain_rows().data() + (size_t) m * R * rb : pws->plain_rows().data()) + (size_t) r0 * rb;
                const void * starts[2] = { current_at(m), plain };
                optiq_slice sl{};
                sl.group = gD; sl.tok = mb.token_data();
                sl.x = mb.x; sl.nrow = Rs; sl.n = n; sl.A = mb.A; sl.A16 = mb.A16; sl.source = mb.input_source(); sl.T = mb.T; sl.c = mb.coefficients(); sl.t = tsig.data();
                sl.starts = starts; sl.n_starts = (repair || is_iquant(qm(m)) || starts[0] == starts[1]) ? 1 : 2;
                sl.device = device; sl.type = oq_type_of(qm(m)); sl.repair_tail = repair;
                if (sweep > 2) sl.repair_k2 = repair_k2.data();
                // the pull of the group for this member: its v, and sum P~^2 + 2 sum_t (D less the member's start) P~ of every row
                std::vector<double> pull_c;
                if (ref_ok && !repair) {
                    pull_c.resize(Rs);
                    for (int64_t r = 0; r < Rs; ++r) pull_c[r] = pull_sq[r] + 2.0 * (pull_dot[r] - mb.dot[r]);
                    sl.pull_v = pull_v[m].data(); sl.pull_c = pull_c.data();
                }
                result res;
                res.blocks.resize(ggml_row_size((ggml_type) qm(m), n) * Rs);
                auto t0 = std::chrono::steady_clock::now();
                if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) { fprintf(stderr, "engine failed on member %lld\n", (long long) m); failed = true; break; }
                visit_done(nbuild + sweep);
                secs_tot += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tot.start_broken += res.rep.start_broken; tot.end_broken += res.rep.end_broken;
                if (ref_ok && !repair) {                            // sum_t D P~ with the member's new state
                    std::vector<double> d(Rs);
                    state_dots(m, res.blocks.data(), mb.x, d.data());
                    for (int64_t r = 0; r < Rs; ++r) pull_dot[r] += d[r] - mb.dot[r];
                }
                memcpy(candidate_at(m), res.blocks.data(), res.blocks.size());
                ready[m] = 1;
            }
            if (failed) break;
            // the group after the sweep: kappa2 and broken rows of the MoE output against the vanilla one. With the pull that output is made in the
            // buffer for this (the vanilla side, then the quantized members whole), and after the first sweep the error of the rounding again
            if (ref_ok && !repair && (optiq_group_clear(gD) || !vanilla_side(-1, false) || !run_pass(pass_output, -1))) { failed = true; break; }
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gD, s2.data(), mx.data())) { failed = true; break; }
            sweep_stat & st = stat[si][sweep];
            for (int64_t r = 0; r < Rs; ++r) {
                st.k2 += s2[r] / (double) GT;
                if (sweep == 1 && !repair_k2.empty()) repair_k2[r] = s2[r] / (double) GT;
                st.brk += mx[r] > tsig[r];
                const double peak = mx[r] / std::max<double>(tsig[r], 1e-30);
                peaks[sweep][r0 + r] = float(peak);
                st.dmax = std::max(st.dmax, peak);
            }
            st.sb = tot.start_broken; st.eb = tot.end_broken; st.secs = secs_tot;
            if (ref_ok && sweep == 0 && (optiq_group_clear(gD) || !run_pass(pass_starts, -1))) { failed = true; break; }
        }
        gD_owner.reset();
        optiq_engine_release();
    };
    // Each lane executes only shards admitted for its own device.
    optiq_engine_set_device_workers(workers);
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    for (int64_t j = 0; j < nthreads; ++j) th.emplace_back([&, j] {
        try {
            for (int64_t si : lane_shards[j]) { if (failed) break; shard(si); }
        } catch (const std::exception & e) {
            fprintf(stderr, "group worker: %s\n", e.what()); failed = true;
        } catch (...) { fprintf(stderr, "group worker failed\n"); failed = true; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    optiq_engine_set_device_workers(1);
    if (failed) return 1;
    group_progress.finish();
    for (int sweep = 0; sweep < nsweeps; ++sweep) {
        double k2 = 0, dmax = 0, secs = 0;
        int64_t brk = 0, sb = 0, eb = 0;
        for (int64_t si = 0; si < S; ++si) {
            const sweep_stat & st = stat[si][sweep];
            k2 += st.k2; brk += st.brk; sb += st.sb; eb += st.eb; dmax = std::max(dmax, st.dmax); secs = std::max(secs, st.secs);
        }
        const auto counts = quality_counts(R, brk);
        const auto metrics = quality_metrics(k2 / R, dmax, median_peak(peaks[sweep]));
        const std::string label = sweep < 2 ? "search " + std::to_string(sweep + 1) + "/2"
                                            : "repair " + std::to_string(sweep - 1) + "/" + std::to_string(nrepair);
        optiq_log::write(stdout, group_scope, optiq_log::tone::complete,
            "%-36s | %s\n%s | %6.1fs\nexpert rows broken %lld -> %lld",
            label.c_str(), counts.c_str(), metrics.c_str(), secs, (long long) sb, (long long) eb);
    }
    optiq_log::write(stdout, group_scope, optiq_log::tone::complete, "done | load %.1fs | build + search %.1fs", t_load,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    emit(out, wd.name, std::move(all_q));
    if (has_sh) {
        emit(out, ws.name, std::move(sh));
    } else if (!name_sh.empty()) {
        if (run_plain_stage({ st.weights[1] }, L, devs, D, out)) return 1;
    }
    return 0;
}
