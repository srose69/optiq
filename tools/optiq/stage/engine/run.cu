// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// One call of the engine: the slice, the starts, the tail J, the block descent and the retry on a short device.

#include "common.cuh"
#include "kernels.cuh"

namespace oqe {

// The Ledoit-Wolf numerator is sum_t ||offdiag(b_t b_t')||² - T ||offdiag(S)||²,
// divided by T*(T-1). Compute ||S||² in token space when it is cheaper; otherwise
// accumulate feature panels and discard each after its squared norm is reduced.
template<class Each>
static int block_shrink_intensity(const float * resident_weighted, int64_t T, int n, int64_t TO, const float * diagonal,
                                  Each && each, float & rho) {
    rho = 1;
    if (T < 2) return 0;
    constexpr int panel = 128;
    const bool token_space = resident_weighted && T <= n;
    const int width = token_space ? int(T) : n;
    float * tile;
    double * sums;
    DA(tile, size_t(std::min(panel, width)) * width * sizeof(float));
    DA(sums, 3 * sizeof(double));
    CK(cudaMemset(sums, 0, 3 * sizeof(double)));
    k_squared_norm<<<std::min(256u, nblk(n)), 256>>>(diagonal, n, sums + 1);
    if (each([&](const float * B, int64_t, int64_t count) -> int {
        k_lw_offdiag_energy<<<(unsigned) count, OQ_LW_NT>>>(B, n, sums + 2);
        return 0;
    })) return -1;
    const float inv = 1.0f / float(T), zero = 0, one = 1;
    for (int first = 0; first < width;) {
        const int count = std::min(panel, width - first);
        if (token_space) {
            CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, width, count, n, &inv, resident_weighted, n,
                           resident_weighted + size_t(first) * n, n, &zero, tile, width));
        } else if (each([&](const float * B, int64_t token, int64_t tokens) -> int {
            const float beta = token ? one : zero;
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, count, (int) tokens, &inv, B, n, B + first, n, &beta, tile, n));
            return 0;
        })) return -1;
        k_squared_norm<<<std::min(256u, nblk(int64_t(count) * width)), 256>>>(tile, int64_t(count) * width, sums);
        first += count;
    }
    double stats[3];
    CK(cudaMemcpy(stats, sums, sizeof(stats), cudaMemcpyDeviceToHost));
    dfree(tile); dfree(sums);
    const double norm = double(TO) / T;
    const double offdiag = stats[0] - norm * norm * stats[1];
    if (offdiag > 0) rho = float(std::clamp((stats[2] / T / offdiag - 1.0) / (T - 1), 0.0, 1.0));
    return 0;
}

// ---------------------------------------------------------------- engine

// device copy of A and its Gram matrix kept between two calls of a thread (gate and up of one expert)
struct shared_a {
    uint64_t id = 0;
    int      dev = -1;
    int64_t  T = 0;
    int      n = 0;
    float *  dA = nullptr;
    float *  dGs = nullptr, * dGb = nullptr;
    int      sb = 0, qk = 0;
    bool streamed = false;
    bool shrink = false;
    float rho = 0;
    int      pairs = 1, K = 0, tap_mode = 0;      // the stack of Gram matrices of the taps: its matrices, taps and layout (K 0: no taps)
    int64_t  seq = 0;
};
static thread_local shared_a g_sh;

extern "C" void optiq_engine_set_device_workers(int workers) { oq_device_workers() = std::max(1, std::min(workers, 16)); }

extern "C" void optiq_engine_release(void) {
    if (g_sh.dev >= 0) cudaSetDevice(g_sh.dev);
    dfree(g_sh.dA); dfree(g_sh.dGs); dfree(g_sh.dGb);
    cudaStreamSynchronize(cudaStreamPerThread);
    g_sh = shared_a();
    oq_tiles_cached.release();
}

static int engine_run_once(const optiq_slice * sl, void * blocks, optiq_report * rep) {
    if (!sl || !blocks || !rep || (!sl->A && !sl->A16 && !sl->source) || !sl->x || sl->n <= 0 || sl->T <= 0 || sl->nrow <= 0 || sl->nrow > INT_MAX || sl->T > INT_MAX) return -2;
    oq_device_guard lock(sl->device);
    oq_cuda_allocations allocations;
    struct shared_cleanup {
        bool success = false;
        ~shared_cleanup() { if (!success) optiq_engine_release(); }
    } shared_guard;
    optiq_group * grp = sl->group;
    const int64_t R = sl->nrow, T = sl->T;
    const int64_t TO = grp ? grp->TA : T;
    const int n = sl->n;
    const oq_fmt F = oq_fmt_of(sl->type);
    const int QK = F.qk;
    const int nb = n / QK, nsb = n >> F.sbs;
    if (n % QK || F.SB > OQ_SB_MAX) return -2;
    if (grp && (!sl->tok || grp->R != R)) return -2;
    CK(cudaSetDevice(sl->device));
    if (F.grid) CK(oq_upload_grids());
    pool_setup(sl->device);
    if (!blas()) return -1;
    const bool verbose = optiq_log::verbose();
    const bool show_progress = !grp && (optiq_log::full() || T >= 100000);
    const std::string progress_scope = "GPU" + std::to_string(sl->device);
    auto clk = [] { return std::chrono::steady_clock::now(); };
    auto t_start = clk();
    auto since = [&](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(clk() - a).count(); };
    const size_t nel = (size_t) R * n;
    const float one = 1.0f, zero = 0.0f;

    const optiq_taps * taps = sl->taps;
    // What the Gram of a row is made of (OPTIQ_TAP_GRAM): full, the stack of one matrix per pair of taps (exact, the default; the descent makes only its diagonal
    // blocks, a few ms); lag, one per lag d = tau - tau' (the token factor taken as stationary): S_d = X_0 X_d' + X_d X_0'
    int tap_mode = 0;
    if (taps) {
        const char * m = getenv("OPTIQ_TAP_GRAM");
        if (m && !strcmp(m, "full")) tap_mode = 0;
        else if (m && !strcmp(m, "lag")) tap_mode = 4;
        else if (m) { fprintf(stderr, "OPTIQ_TAP_GRAM must be full or lag\n"); return -2; }
        if (taps->K < 1 || taps->K > OQ_TAP_MAX) return -2;
    }
    // the factor of the rows after the activation, made here from the pre-activations (a table of the caller is the rowc of the taps)
    const optiq_factor * fac = sl->factor;
    if (fac && (taps || sl->S || sl->U || sl->pull_head > 0 || fac->act <= OQ_ACT_NONE || fac->act > OQ_ACT_GELU_ERF ||
                fac->role < OQ_ROLE_ALONE || fac->role > OQ_ROLE_UP || (fac->role != OQ_ROLE_ALONE && !fac->sib))) return -2;
    const bool has_pair = fac && fac->role != OQ_ROLE_ALONE;
    const int tap_pairs = !taps ? 1 : tap_mode == 0 ? optiq_tap_stack::pair_count(taps->K) : taps->K;      // the matrices of the stack
    const int shrink_setting = optiq_env_choice("OPTIQ_SHRINK", {"always", "never"});
    const bool do_shrink = !taps && !fac && (shrink_setting >= 0 ? shrink_setting == 0 : T < n);
    const size_t sub_stride = size_t(nsb) * F.SB * F.SB, super_stride = size_t(nb) * QK * QK;
    const size_t gram_bytes = (sub_stride + super_stride) * sizeof(float) * tap_pairs;
    float * dGs = nullptr, * dGb = nullptr;
    float * dDiagonal = nullptr;
    float rho = 0;
    // what the cached A and Gram matrix were made for: the same inputs and token factor (the caller's share_id), and the same taps layout. The members of a
    // group with taps all read the same tokens, so they may share
    auto cache_fits = [&]() {
        const bool geometry = g_sh.dGs && g_sh.dGb && g_sh.sb == F.SB && g_sh.qk == QK;
        return sl->share_id && (!grp || taps) && g_sh.id == sl->share_id && g_sh.dev == sl->device && g_sh.T == T && g_sh.n == n && geometry &&
               g_sh.pairs == tap_pairs && g_sh.K == (taps ? taps->K : 0) && g_sh.seq == (taps ? taps->seq : 0) &&
               g_sh.tap_mode == tap_mode && g_sh.shrink == do_shrink;
    };
    const bool matching_cache = cache_fits();
    if (!matching_cache && g_sh.id) { optiq_engine_release(); CK(cudaSetDevice(sl->device)); }
    const size_t cached_bytes = matching_cache ? gram_bytes + (g_sh.dA ? size_t(T) * n * 4 : 0) : 0;
    const size_t budget = workspace_bytes(cached_bytes);
    const size_t requested_tile = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    if (!budget || !requested_tile) return -2;
    const size_t tile_bytes = std::min(requested_tile, std::max<size_t>(size_t(n) * 4, budget / 16));
    const char * mode = getenv("OPTIQ_STREAM");
    if (mode && strcmp(mode, "0") && strcmp(mode, "1")) { fprintf(stderr, "OPTIQ_STREAM must be 0 or 1\n"); return -2; }
    const size_t activation_bytes = size_t(T) * n * 4;
    // the pull to the vanilla output: the difference of the inputs, the same shape as A, is read the same way as A
    const bool has_delta = sl->Ad != nullptr;
    if (has_delta && grp) return -2;
    if ((sl->pull_groups && sl->pull_head <= 0) || sl->pull_head < 0 || (sl->pull_head > 0 &&
        (R % sl->pull_head || !has_delta || grp || sl->S || sl->U || !(sl->pull_rms_eps >= 0) || !std::isfinite(sl->pull_rms_eps)))) return -2;
    if (taps && (!taps->w || taps->K < 1 || taps->K > OQ_TAP_MAX || has_delta || sl->S || sl->U || sl->first)) return -2;
    if (sl->U && (grp || !has_delta)) return -2;
    // the pull of a group (its linear term and constant from the stage) is made without taps, and it is the only pull of the slice
    if (sl->pull_v && (!grp || !sl->pull_c || taps || sl->S)) return -2;
    const bool repair = sl->repair_tail;
    if (repair && (!grp || F.grid || taps || sl->pull_v || sl->n_starts != 1)) return -2;
    const size_t delta_bytes = has_delta ? activation_bytes : 0;
    const bool folded_on = optiq_env_bool("OPTIQ_FOLDED", true);
    // The folded search takes a member of a group too: its anchor gradient holds the rest of the group, its curvature is that of the member's own inputs, and the
    // output check at the end is on the group. (OPTIQ_FOLDED_MIN: the fewest tokens, default 16384)
    const int64_t folded_min = optiq_env_int("OPTIQ_FOLDED_MIN", 16384, 1);
    // (OPTIQ_FOLDED_GROUP=0: not for a group member)
    const bool group_folded = optiq_env_bool("OPTIQ_FOLDED_GROUP", true);
    const bool folded_search = !taps && !fac && !mode && T >= folded_min && (!grp || group_folded) && folded_on;
    // Keep repeatedly-read inputs resident when A, A squared/scaled and a useful
    // output tile fit. Otherwise stream. Never choose residency from tile size alone.
    // the types without a grid take the diagonal of the J Hessian from the squared inputs (dA2): one tile of them, made again for
    // every batch of rows, resident A or not (a full copy of a resident A was not counted, and the rows of D take what the base
    // leaves: a member whose A was between a sixth and a quarter of the budget ran out of room in the J tail)
    const bool diag_j = !F.grid;
    const bool streamed = mode ? std::strcmp(mode, "0") != 0 : activation_bytes + delta_bytes > budget / 4;
    // A forced residency comparison should change storage, not the floating-point
    // accumulation order. Automatic residency can still use the larger GEMMs.
    const bool match_tiles = mode;
    const int64_t comparison_tile = std::max<int64_t>(1, tile_bytes / (size_t(n) * sizeof(float)));
    allocations.limit = budget;
    allocations.external = streamed ? (has_delta ? 4 : 2) * std::min(tile_bytes, activation_bytes) : 0;
    const size_t base_bytes = gram_bytes + (taps ? size_t(taps->K) * 2 * std::min(tile_bytes, activation_bytes) + (taps->rowc ? size_t(R) * T * 4 : 0) : 0) + (fac ? size_t(R) * T * 2 + (has_pair ? nel * 4 : 0) + size_t(R) * nsb * (F.SB * (F.SB + 1) / 2) * 4 + (size_t(64) << 20) : 0) + nel * 64 +
                              (streamed ? tile_bytes * (has_delta ? 6 : 4) : activation_bytes * 2 + delta_bytes) +
                              (diag_j ? std::min(tile_bytes, activation_bytes) : 0) +
                              (do_shrink ? size_t(129) * n * sizeof(float) : 0) +
                              size_t(T) * 16 + size_t(TO) + (size_t(32) << 20);
    if ((!mode || strcmp(mode, "0")) && (base_bytes > budget || size_t(T) * 4 > budget - base_bytes)) {
        fprintf(stderr, "optiq-engine: workspace budget insufficient: %zu MiB free for %lld rows x %d and %lld tokens\n", budget >> 20, (long long) R, n, (long long) T);
        return -4;                                  // the rows of a dense slice are independent: the caller may run fewer of them at a time
    }
    // a big A is read by the DMA engine in place: it is scanned many times, and the staging copy on the CPU was the slower half.
    // Declared before the tiles: they drain their copies when they go, and only then may the range be unregistered
    oq_pinned_range pinned, pinned_S;
    oq_activation_tiles tiles;
    std::unique_ptr<oq_activation_tiles> tiles_delta;
    const bool in_place = sl->A && !sl->source && streamed && activation_bytes >= (size_t(4) << 30) && !optiq_env_flag("OPTIQ_NO_PIN") && pinned.acquire(sl->A, activation_bytes);
    if (streamed) CK(sl->A16 && !sl->A && !sl->source ? tiles.init16(sl->A16, T, n, tile_bytes) : tiles.init(sl->A, T, n, tile_bytes, in_place, sl->source));
    if (streamed && has_delta) {
        tiles_delta = std::make_unique<oq_activation_tiles>();
        CK(tiles_delta->init16(sl->Ad, T, n, tile_bytes));
    }
    const int64_t TC = streamed ? tiles.capacity() : T;
    float *dX, *dE, *dD, *dt, *dc = nullptr, *dV = nullptr, *dA = nullptr, *dAd = nullptr, *dAc_own = nullptr, *dA2 = nullptr, *dEg = nullptr;
    double * dU2 = nullptr;           // with the pull: the sum of u^2 of every row (u = the part of the output error that comes from the input)
    float * dVp = nullptr;            // the pull of a group: the linear term of kappa2 (sl->pull_v; dU2 is then sl->pull_c). dV of a group is the rest for the shrinkage
    uint16_t * dS = nullptr;          // at most 16 MiB of BF16 residual drift, packed as [token tile][row chunk]
    uint8_t * dFirst = nullptr;       // with the pull: the first tokens of the sequences
    uint8_t * dMask = nullptr;        // with the pull: the tokens of a row (a chunk of rows) that the tail did not bring inside its bound
    unsigned long long * dCount = nullptr;   // and how many (row, token) pairs are left out of the pull, by each rule
    DA(dX, nel * 4); DA(dE, nel * 4); DA(dt, R * 4);
    CK(cudaMemcpy(dX, sl->x, nel * 4, cudaMemcpyHostToDevice));
    if (sl->t) CK(cudaMemcpy(dt, sl->t, R * 4, cudaMemcpyHostToDevice));
    else if (grp) return -2;
    if (sl->c) { DA(dc, T * 4); CK(cudaMemcpy(dc, sl->c, T * 4, cudaMemcpyHostToDevice)); }

    const bool keepA = (!grp || taps) && sl->share_id != 0;
    const bool reuseA = keepA && cache_fits() && g_sh.streamed == streamed;
    if (reuseA) {
        allocations.external += gram_bytes + (streamed ? 0 : size_t(T) * n * 4);
        dA = g_sh.dA; dGs = g_sh.dGs; dGb = g_sh.dGb; rho = g_sh.rho;
    }
    else {
        if (g_sh.id) optiq_engine_release();
        CK(cudaSetDevice(sl->device));
        if (!streamed) {
            DA(dA, size_t(T) * n * 4);
            if (sl->source) {
                // Upload directly to resident device storage, without a host compaction.
                const auto & src = *sl->source;
                if (!src.row || src.width <= 0 || src.width > n) return -2;
                if (src.width < n) CK(cudaMemsetAsync(dA, 0, activation_bytes, cudaStreamPerThread));
                for (int64_t t = 0; t < T;) {
                    const int64_t run = src.span ? src.span(src.context, t, T - t) : 1;
                    if (run <= 0 || run > T - t) return -2;
                    const float * from = src.row(src.context, t);
                    if (src.width == n) {
                        CK(cudaMemcpyAsync(dA + size_t(t) * n, from, size_t(run) * n * 4, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    } else {
                        CK(cudaMemcpy2DAsync(dA + size_t(t) * n, size_t(n) * 4, from, size_t(src.width) * 4,
                            size_t(src.width) * 4, run, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    }
                    t += run;
                }
                CK(cudaStreamSynchronize(cudaStreamPerThread));
            } else if (!sl->A) {
                // bf16 inputs cross the bus at half the size and are widened on the device, a piece at a time (as the difference)
                const size_t total = size_t(T) * n, piece = std::min<size_t>(total, size_t(8) << 20);
                uint16_t * dpiece;
                DA(dpiece, piece * 2);
                for (size_t off = 0; off < total; off += piece) {
                    const size_t m = std::min(piece, total - off);
                    CK(cudaMemcpy(dpiece, sl->A16 + off, m * 2, cudaMemcpyHostToDevice));
                    oq_k_bf16_to_f32<<<(unsigned) ((m + 255) / 256), 256>>>(dpiece, dA + off, (int64_t) m);
                }
                CK(cudaGetLastError());
                dfree(dpiece);
            } else CK(cudaMemcpy(dA, sl->A, size_t(T) * n * 4, cudaMemcpyHostToDevice));
        }
        DA(dGs, sub_stride * sizeof(float) * tap_pairs);
        DA(dGb, super_stride * sizeof(float) * tap_pairs);
    }
    if (has_delta && !streamed) {
        // the difference crosses the bus in bf16 and is widened on the device, a piece at a time
        DA(dAd, size_t(T) * n * 4);
        const size_t total = size_t(T) * n, piece = std::min<size_t>(total, size_t(8) << 20);
        uint16_t * dpiece;
        DA(dpiece, piece * 2);
        for (size_t off = 0; off < total; off += piece) {
            const size_t m = std::min(piece, total - off);
            CK(cudaMemcpy(dpiece, sl->Ad + off, m * 2, cudaMemcpyHostToDevice));
            oq_k_bf16_to_f32<<<(unsigned) ((m + 255) / 256), 256>>>(dpiece, dAd + off, (int64_t) m);
        }
        CK(cudaGetLastError());
        dfree(dpiece);
    }
    float * phase2_A = nullptr;
    auto each_A = [&](auto && f) -> int {
        if (phase2_A) return f(phase2_A, int64_t(0), T);
        if (streamed) return tiles.each(f);
        if (match_tiles) {
            for (int64_t first = 0; first < T;) {
                const int64_t count = std::min(comparison_tile, T - first);
                if (f(dA + size_t(first) * n, first, count)) return -1;
                first += count;
            }
            return 0;
        }
        return f(dA, int64_t(0), T);
    };
    if (dc) DA(dAc_own, size_t(TC) * n * 4);
    auto each_weighted_A = [&](auto && f) -> int {
        return each_A([&](const float * a, int64_t first, int64_t count) -> int {
            if (!dc) return f(a, first, count);
            k_scale_copy<<<nblk(count * n), 256>>>(dAc_own, a, count, n, dc + first);
            return f(dAc_own, first, count);
        });
    };
    // The stack of Gram matrices of the taps (optiq-tap-stack.h): G_{tau,tau'} = (1 / TO) sum_t c_t^2 a_{t - tau} a_{t - tau'}', the pairs tau < tau' summed
    // with their transpose, of which the descent keeps the diagonal blocks only: the sub-blocks (SB x SB, n / SB of them) into dGs and the super-blocks (QK x QK)
    // into dGb, [matrix][block][size][size], made by batched products from the shifted tiles (every pair of taps, or the lags X_0 X_d'). The inputs go through in
    // pieces; a piece is made of the K - 1 tokens before it and its own, and the K shifted and scaled copies that the products read are made from that, so no
    // copy of A is held and a streamed A needs no more than its tiles
    auto build_tap_stack = [&](float a) -> int {
        const int K = taps->K, halo = K - 1;
        const int64_t sub_max = std::max<int64_t>(1, std::min<int64_t>(T, int64_t(tile_bytes / (size_t(n) * 4))));
        float * dComb, * dShift, * dHalo = nullptr;
        DA(dComb, size_t(halo + sub_max) * n * 4); DA(dShift, size_t(K) * sub_max * n * 4);
        if (halo) { DA(dHalo, size_t(halo) * n * 4); CK(cudaMemset(dHalo, 0, size_t(halo) * n * 4)); }
        optiq_progress progress(progress_scope, "Gram of the taps", T, show_progress, "tokens");
        const int rc = each_A([&](const float * A, int64_t first, int64_t count) -> int {
            for (int64_t off = 0; off < count; off += sub_max) {
                const int64_t m = std::min(sub_max, count - off), t0 = first + off;
                if (halo) CK(cudaMemcpyAsync(dComb, dHalo, size_t(halo) * n * 4, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                CK(cudaMemcpyAsync(dComb + size_t(halo) * n, A + size_t(off) * n, size_t(m) * n * 4, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                for (int tau = 0; tau < K; ++tau)
                    k_shift_scale<<<nblk(m * n), 256>>>(dShift + size_t(tau) * sub_max * n, dComb, halo, n, m, tau, t0, taps->seq, dc);
                const float beta = t0 ? 1.0f : 0.0f;
                auto blocks = [&](int tau, int tau2, int idx) -> int {
                    CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_T, F.SB, F.SB, (int) m, &a, dShift + size_t(tau) * sub_max * n, n, F.SB,
                                                 dShift + size_t(tau2) * sub_max * n, n, F.SB, &beta, dGs + size_t(idx) * nsb * F.SB * F.SB, F.SB, (long long) F.SB * F.SB, nsb));
                    CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_T, QK, QK, (int) m, &a, dShift + size_t(tau) * sub_max * n, n, QK,
                                                 dShift + size_t(tau2) * sub_max * n, n, QK, &beta, dGb + size_t(idx) * nb * QK * QK, QK, (long long) QK * QK, nb));
                    return 0;
                };
                if (tap_mode == 4) { for (int d = 0; d < K; ++d) if (blocks(0, d, d)) return -1; }
                else for (int tau = 0; tau < K; ++tau) for (int tau2 = tau; tau2 < K; ++tau2) if (blocks(tau, tau2, optiq_tap_stack::pair_index(K, tau, tau2))) return -1;
                // the last K - 1 tokens of what the piece read go before the next one
                if (halo) CK(cudaMemcpyAsync(dHalo, dComb + size_t(m) * n, size_t(halo) * n * 4, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                progress.advance(m);
            }
            return 0;
        });
        if (rc) return -1;
        // the pairs of two different shifts are the sum of the product and its transpose
        auto sym = [&](int idx) {
            k_symmetrize_blocks<<<nblk((int64_t) nsb * F.SB * F.SB), 256>>>(dGs + size_t(idx) * nsb * F.SB * F.SB, nsb, F.SB);
            k_symmetrize_blocks<<<nblk((int64_t) nb * QK * QK), 256>>>(dGb + size_t(idx) * nb * QK * QK, nb, QK);
        };
        if (tap_mode == 4) { for (int d = 1; d < K; ++d) sym(d); }
        else for (int tau = 0; tau < K; ++tau) for (int tau2 = tau + 1; tau2 < K; ++tau2) sym(optiq_tap_stack::pair_index(K, tau, tau2));
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        dfree(dComb); dfree(dShift); dfree(dHalo);
        progress.finish();
        return 0;
    };
    if (!reuseA) {
        optiq_progress progress(progress_scope, "local curvature", T, show_progress && !taps, "tokens");
        const float a = 1.0f / (float) TO;
        if (taps && build_tap_stack(a)) return -1;
        if (!taps && each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
            const float beta = first ? 1.0f : 0.0f;
            CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_T, F.SB, F.SB, (int) count, &a,
                    A, n, F.SB, A, n, F.SB, &beta, dGs, F.SB, F.SB * F.SB, nsb));
            CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_T, QK, QK, (int) count, &a,
                    A, n, QK, A, n, QK, &beta, dGb, QK, QK * QK, nb));
            progress.advance(count);
            return 0;
        })) return -1;
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        progress.finish();
    }
    if (do_shrink && (!reuseA || rho > 0)) {
        DA(dDiagonal, size_t(n) * sizeof(float));
        k_block_diagonal<<<nblk(n), 256>>>(dGb, dDiagonal, n, QK);
        if (!reuseA) {
            const float * weighted = streamed || match_tiles ? nullptr : dc ? dAc_own : dA;
            if (block_shrink_intensity(weighted, T, n, TO, dDiagonal, each_weighted_A, rho)) return -1;
            if (rho > 0) {
                k_shrink_blocks<<<nblk(sub_stride), 256>>>(dGs, F.SB, sub_stride, 1 - rho);
                k_shrink_blocks<<<nblk(super_stride), 256>>>(dGb, QK, super_stride, 1 - rho);
            }
            if (verbose) fprintf(stderr, "optiq-engine: local curvature from %lld tokens, shrinkage to the diagonal %.4f\n", (long long) T, rho);
        }
        if (rho == 0) { dfree(dDiagonal); dDiagonal = nullptr; }
    }
    const int fold_buckets = std::clamp(n, 256, 512);
    const bool fold_sketch = folded_search && optiq_env_flag("OPTIQ_FOLD_SKETCH");
    const bool gram_mode = folded_search && rho == 0 && size_t(n) * n * 4 <= budget / 6 && !fold_sketch;
    const size_t folded_fixed = !folded_search ? 0 :
        nel * 8 + size_t(n) * 4 + (gram_mode ? size_t(n) * n * 4 : size_t(fold_buckets) * n * 4);
    const size_t grid_j_row = F.grid ? size_t(n >> F.sbs) * ((size_t(1) << F.sbs) * ((size_t(1) << F.sbs) + 1) / 2) * 4 : 0;
    // D retains every token so the existing global tail objective is unchanged.
    // D covers all T tokens; account for the per-row Phase 1 (tilted weights, pull mask,
    // grid sub-block Hessians, dEg) and Phase 2 (dEg/dGt, sketch proxy) buffers beside it,
    // and reserve folded_fixed (anchor + full Gram or sketch) before sizing RC.
    // Keep the 256 MiB cap only when A is resident; when A is streamed over PCIe, capping
    // RC forces extra full host-to-device scans of A on every Phase 1 and reference pass.
    const size_t phase1_row = size_t(TC + OQ_TAP_MAX) * 8 + size_t(n) * 4 +
        (!grp && (has_delta || sl->S || sl->U) && !sl->pull_head ? size_t(T) : 0) +
        (has_pair ? size_t(T) * 4 : 0) + grid_j_row;
    const size_t phase2_row = size_t(n) * 8 + (folded_search && !gram_mode ? size_t(fold_buckets) * 4 : 0) +
        (folded_search ? sizeof(double) : 0);
    const size_t row_bytes = size_t(T) * 4 + std::max(phase1_row, phase2_row);
    const size_t reserved = base_bytes + folded_fixed;
    const size_t available_output = budget > reserved ? (budget - reserved) / 4 * 3 : 0;
    const size_t output_budget = folded_search && !streamed ? std::min(available_output, size_t(256) << 20) : available_output;
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, output_budget / row_bytes));
    DA(dD, size_t(RC) * T * 4);
    struct vjp_timing {
        struct event_pair { cudaEvent_t begin = nullptr, end = nullptr; };
        std::vector<event_pair> forward, adjoint;
        size_t nf = 0, na = 0;
        int64_t forward_calls = 0, adjoint_calls = 0;
        double forward_ms = 0, adjoint_ms = 0;
        cudaError_t start(std::vector<event_pair> & events, size_t & used) {
            if (used == events.size()) events.emplace_back();
            auto & e = events[used++];
            cudaError_t status;
            if (!e.begin && (status = cudaEventCreate(&e.begin)) != cudaSuccess) return status;
            if (!e.end && (status = cudaEventCreate(&e.end)) != cudaSuccess) return status;
            return cudaEventRecord(e.begin, cudaStreamPerThread);
        }
        cudaError_t stop(std::vector<event_pair> & events, size_t used) {
            return cudaEventRecord(events[used - 1].end, cudaStreamPerThread);
        }
        cudaError_t collect(std::vector<event_pair> & events, size_t & used, double & total, int64_t & calls) {
            if (!used) return cudaSuccess;
            cudaError_t status = cudaEventSynchronize(events[used - 1].end);
            if (status != cudaSuccess) return status;
            for (size_t i = 0; i < used; ++i) {
                float ms = 0;
                status = cudaEventElapsedTime(&ms, events[i].begin, events[i].end);
                if (status != cudaSuccess) return status;
                total += ms;
            }
            calls += used;
            used = 0;
            return cudaSuccess;
        }
        ~vjp_timing() {
            for (auto * events : {&forward, &adjoint}) for (auto & e : *events) {
                if (e.begin) cudaEventDestroy(e.begin);
                if (e.end) cudaEventDestroy(e.end);
            }
        }
    };
    auto compute_D = [&](const float * E, int64_t rows, float * D, int64_t stride, vjp_timing * timing = nullptr) {
        if (timing) {
            auto product = [&](const float * a, int64_t first, int64_t count) -> int {
                CK(timing->start(timing->forward, timing->nf));
                if (gemm_D(a, count, n, E, rows, D + first, stride)) return -1;
                CK(timing->stop(timing->forward, timing->nf));
                return 0;
            };
            if (phase2_A) return product(phase2_A, 0, T);
            if (streamed) return tiles.each(product);
            if (match_tiles) return each_A(product);
            return product(dA, 0, T);
        }
        if (phase2_A) return gemm_D(phase2_A, T, n, E, rows, D, stride);
        if (!streamed && match_tiles) {
            return each_A([&](const float * a, int64_t first, int64_t count) {
                return gemm_D(a, count, n, E, rows, D + first, stride);
            });
        }
        return gemm_source(streamed ? &tiles : nullptr, dA, T, n, E, rows, D, stride);
    };
    // the convolution of the rows (taps of the slice): D [rows][T] is the projected error, it becomes the error after the convolution
    float * dTapW = nullptr, * dTapEnergy = nullptr;
    oq_factor_ptr dRowc;                  // the factor of the rows and the tokens after the convolution or the activation: the table of the taps, or made below
    if (taps) {
        DA(dTapW, size_t(R) * taps->K * 4);
        CK(cudaMemcpy(dTapW, taps->w, size_t(R) * taps->K * 4, cudaMemcpyHostToDevice));
        if (taps->rowc) {
            float * table;
            DA(table, size_t(R) * T * 4);
            CK(cudaMemcpy(table, taps->rowc, size_t(R) * T * 4, cudaMemcpyHostToDevice));
            dRowc.f = table;
        }
        // sum w^2 of every row: the factor of the curvature of the tail (the shifted inputs of a row taken as uncorrelated: the model of the tail only
        // ranks the moves, the exact error, with the taps in D, accepts or refuses them)
        std::vector<float> en(R);
        for (int64_t r = 0; r < R; ++r) { float s = 0; for (int k = 0; k < taps->K; ++k) s += taps->w[size_t(r) * taps->K + k] * taps->w[size_t(r) * taps->K + k]; en[r] = s; }
        DA(dTapEnergy, size_t(R) * 4);
        CK(cudaMemcpy(dTapEnergy, en.data(), size_t(R) * 4, cudaMemcpyHostToDevice));
    }
    // D [rows][T] of the projected error -> the output error of the rows: the convolution, then the factor of the row and the token
    auto apply_taps = [&](float * D, int64_t rows, const int * rowmap, int64_t r0) {
        if (taps) k_tap_fir<<<(unsigned) rows, 256>>>(D, T, T, 0, taps->seq, dTapW, taps->K, rowmap, r0, nullptr);
        if (dRowc) k_row_factor<<<nblk(rows * T), 256>>>(D, T, T, rows, dRowc, T, rowmap, r0, 0);
    };
    // D += alpha W Ad' for the weight rows W (the tensor on the vanilla input is W a_v = W a - W (a - a_v)): the part of the output error that
    // the quantization of the layers before this one put on the input, and that no weight of this tensor made. The same tiles, the same GEMM
    auto delta_gemm = [&](const float * W, int64_t rows, float * D, float alpha) {
        return gemm_source(tiles_delta.get(), dAd, T, n, W, rows, D, T, alpha, 1.0f);
    };
    // D += W Ad' for the rows [r0, r0 + rc) of the slice
    auto add_offset = [&](int64_t r0, int64_t rc, float * D) -> int {
        return delta_gemm(dX + (size_t) r0 * n, rc, D, 1.0f);
    };
    if (optiq_log::full()) fprintf(stderr, "optiq-engine: %s A, tile %lld tokens, D rows %lld/%lld (%zu MiB), A scans/eval %lld, budget %zu MiB\n",
        streamed ? "double-buffered" : "resident", (long long) TC, (long long) RC, (long long) R, (size_t(RC) * T * 4) >> 20,
        (long long) (streamed ? (R + RC - 1) / RC : 0), budget >> 20);
    // The factor of the rows after the activation (optiq_factor), made once for all the rows, half precision [R][T]: kappa at the vanilla input, so the
    // pre-activations are W A' - W Ad', of the slice and (a gated pair) of its sibling. The up of a pair reads only the gate.
    if (fac) {
        optiq_progress progress(progress_scope, "activation factor", R, show_progress, "rows");
        __half * made;
        DA(made, size_t(R) * T * 2);
        float * dXs = nullptr, * dZs = nullptr;
        if (has_pair) {
            DA(dXs, nel * 4); DA(dZs, size_t(RC) * T * 4);
            CK(cudaMemcpy(dXs, fac->sib, nel * 4, cudaMemcpyHostToDevice));
        }
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            auto preactivation = [&](const float * W, float * Z) -> int {
                if (compute_D(W + size_t(r0) * n, rc, Z, T)) return -1;
                if (has_delta && delta_gemm(W + size_t(r0) * n, rc, Z, -1.0f)) return -1;
                return 0;
            };
            if (fac->role != OQ_ROLE_UP && preactivation(dX, dD)) return -1;
            if (has_pair && preactivation(dXs, dZs)) return -1;
            k_factor_gen<<<nblk(rc * T), 256>>>(made, dD, dZs, fac->act, fac->role, fac->limit, rc, T, r0);
            progress.advance(rc);
        }
        CK(cudaGetLastError());
        dRowc.h = made;
        dfree(dXs); dfree(dZs);
        progress.finish();
    }
    if (!sl->t) {
        // J measures local quantization error on A, but its bound is the vanilla signal RMS(c W Av).
        // Reconstruct W Av = W A - W Ad; upstream drift must not redefine the reference signal. The factor of the rows is kappa at this vanilla input,
        // so it comes after the difference.
        optiq_progress progress(progress_scope, "BF16 reference", R, show_progress, "rows");
        double * dS; DA(dS, size_t(R) * 8);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (compute_D(dX + size_t(r0) * n, rc, dD, T)) return -1;
            if (has_delta && delta_gemm(dX + size_t(r0) * n, rc, dD, -1.0f)) return -1;
            apply_taps(dD, rc, nullptr, r0);
            if (dc) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, nullptr, nullptr, 0, nullptr, 0);
            k_row_sumsq<256><<<(unsigned) rc, 256>>>(dD, T, dS + r0);
            progress.advance(rc);
        }
        k_sigma<<<nblk(R), 256>>>(dS, dt, R, double(T));
        float * dl1; DA(dl1, T * 4);
        if (each_A([&](const float * a, int64_t first, int64_t count) -> int {
            k_l1<<<nblk(count), 256>>>(a, count, n, dc ? dc + first : nullptr, dl1 + first);
            return 0;
        })) return -1;
        optiq_buffer<float> l1(size_t(T), 0.0f);
        CK(cudaMemcpy(l1.data(), dl1, size_t(T) * 4, cudaMemcpyDeviceToHost));
        double acc = 0; for (float v : l1) acc += double(v) * v;
        k_floor<<<nblk(R), 256>>>(dt, R, float(ldexp(1.0, -24) * sqrt(acc / double(T))));
        dfree(dl1); dfree(dS);
        progress.finish();
    }

    // state: the current one (what the kernels work on) and the best one of every row
    uint8_t *dq, *dls, *dlm, *bq, *bls, *blm;
    __half *dd, *ddm, *bd, *bdm;
    uint8_t * dB;
    robj * dO;
    uint8_t * dmask;
    int * drows;
    unsigned * dmaxg;
    float * dthr;
    DA(dq, nel); DA(dls, (size_t) R * nsb); DA(dlm, (size_t) R * nsb); DA(dd, (size_t) R * nb * 2); DA(ddm, (size_t) R * nb * 2);
    DA(bq, nel); DA(bls, (size_t) R * nsb); DA(blm, (size_t) R * nsb); DA(bd, (size_t) R * nb * 2); DA(bdm, (size_t) R * nb * 2);
    DA(dB, (size_t) R * nb * F.blk_bytes); DA(dO, R * sizeof(robj));
    DA(dmask, R); DA(drows, R * 4); DA(dmaxg, R * 4); DA(dthr, R * 4);
    // the saddle points of the two sides of every row where the objective found them last (k_objective starts its Newton there; 0: none yet)
    float * dseed;
    DA(dseed, (size_t) R * 2 * 4);
    CK(cudaMemset(dseed, 0, (size_t) R * 2 * 4));
    const stp cur = { dq, dls, dlm, dd, ddm }, best = { bq, bls, blm, bd, bdm };
    std::vector<robj> hO(R), hB(R);

    // output group: the slice tokens, what the group holds outside of them, the slice taken out of the group
    int32_t * dtok = nullptr;
    uint8_t * dinm = nullptr;
    float *omaxp = nullptr, *omaxn = nullptr;
    double * osq = nullptr, * osum = nullptr, * ocount = nullptr;
    float * Gd = grp ? grp->D : nullptr;
    auto unpack_start = [&](int si) -> int {
        CK(cudaMemcpy(dB, sl->starts[si], (size_t) R * nb * F.blk_bytes, cudaMemcpyHostToDevice));
        k_unpack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
        return 0;
    };
    // G[rows][tok] += alpha c (A E') for the error E of the current state
    auto group_add_state = [&](float alpha) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (compute_D(dE + (size_t) r0 * n, rc, dD, T)) return -1;
            apply_taps(dD, rc, nullptr, r0);
            k_scatter_add<<<nblk(rc * T), 256>>>(Gd, TO, dtok, dD, T, rc, r0, dc, alpha);
        }
        return 0;
    };
    // The slice leaves the group before the search, and the search allocates more (the tail, the J moves). When one of those
    // allocations fails for want of memory, the slice is put back from its start state (the same error, added with the opposite
    // sign; (g - s) + s is g only up to the rounding of the fp32 adds, as after any member) before the buffers go, and the member is not "touched"
    // any more: optiq_engine_run repeats it with a smaller workspace. Declared after the buffers it uses, so it runs before they are freed
    struct group_undo {
        std::function<int()> undo;
        bool armed = false;
        ~group_undo() {
            if (!armed || !oq_oom) return;
            if (undo() == 0) oq_group_touched = false;
        }
    } group_guard;
    if (grp) {
        DA(dtok, T * 4); DA(dinm, TO); DA(omaxp, R * 4); DA(omaxn, R * 4); DA(osq, R * 8); DA(osum, R * 8); DA(ocount, R * 8);
        if (rho > 0) DA(dV, nel * 4);
        if (sl->pull_v) {
            DA(dVp, nel * 4); DA(dU2, (size_t) R * 8);
            CK(cudaMemcpy(dVp, sl->pull_v, nel * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dU2, sl->pull_c, (size_t) R * 8, cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(dtok, sl->tok, T * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dinm, 0, TO));
        k_mark<<<nblk(T), 256>>>(dinm, dtok, T);
        if (unpack_start(0)) return -1;
        oq_group_touched = true;                           // from here on the member is not repeated: the group changes
        if (group_add_state(-1.0f)) return -1;            // the slice leaves the group
        group_guard.undo = [&]() -> int { if (unpack_start(0)) return -1; return group_add_state(1.0f); };
        group_guard.armed = true;
        k_out_stats<256><<<(unsigned) R, 256>>>(Gd, TO, dinm, omaxp, omaxn, osq, osum, ocount);
        // v = (c o A)' rest / TO, rest = what the group holds on the slice tokens
        const float a = 1.0f / (float) TO;
        for (int64_t r0 = 0; dV && r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            k_gather_grp<<<nblk(rc * T), 256>>>(dD, Gd, TO, dtok, T, rc, r0);
            if (taps) {
                // the rest reaches the inputs through the adjoint of what the inputs reach the output by: the token factor, then the taps
                if (dc) k_scale_rows_by<<<nblk(rc * T), 256>>>(dD, T, rc, dc);
                if (dRowc) k_row_factor<<<nblk(rc * T), 256>>>(dD, T, T, rc, dRowc, T, nullptr, r0, 0);
                k_tap_fir_adj<<<(unsigned) rc, 256>>>(dD, T, T, 0, taps->seq, dTapW, taps->K, nullptr, r0);
            }
            auto each_V = [&](auto && f) -> int { return taps ? each_A(f) : each_weighted_A(f); };
            if (each_V([&](const float * A, int64_t first, int64_t count) -> int {
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) count, &a, A, n, dD + first, (int) T, &beta, dV + size_t(r0) * n, n));
                return 0;
            })) return -1;
        }
        CK(cudaGetLastError());
    } else if (has_delta || sl->S || sl->U) {
        // what the pull to the vanilla output needs (build_pull fills it: the linear term of kappa2, the sum of squares of the pull, the mask of the
        // tokens that are not pulled, and the counts for the log); dAc_own stays for it, the scaled copy of A that the weighted GEMMs read
        DA(dV, nel * 4); DA(dU2, (size_t) R * 8); DA(dCount, 4 * sizeof(unsigned long long));
        if (!sl->pull_head) DA(dMask, (size_t) RC * T);
        if (sl->S || sl->U) DA(dS, size_t(16) << 20);    // one tile of the distance of the stream, read from the host as the rows of a chunk need it
        // the distance is read again for every chunk of rows, twice a call, as strided rows: from pinned pages the DMA engine
        // reads it directly (from pageable ones the driver stages every piece); a range another slice holds stays as it is
        const size_t s_bytes = sl->S ? (size_t(T - 1) * sl->S_ld + R) * 2 : 0;
        if (s_bytes >= (size_t(64) << 20) && !optiq_env_flag("OPTIQ_NO_PIN")) pinned_S.acquire(sl->S, s_bytes);
        if (sl->first) { DA(dFirst, (size_t) T); CK(cudaMemcpy(dFirst, sl->first, (size_t) T, cudaMemcpyHostToDevice)); }
    }

    // E: the error rows of the launch (the ones D was built from); with the pull their energy gets the rest of the output error of the upstream.
    // write_seed: no row is twice in the launch (the probes of the line search, which are, only read the saddle points of their rows)
    auto objective = [&](int64_t r0, int64_t rc, const int * rowmap, robj * out, const float * tv, const float * E, bool write_seed = true) {
        if (repair) {
            k_repair_objective<<<(unsigned) rc, 256>>>(dD, T, TO, tv, out, omaxp, omaxn, osq, rowmap, r0);
            return;
        }
        k_objective<256><<<(unsigned) rc, 256>>>(dD, T, TO, tv, out, Gd, TO, dinm, omaxp, omaxn, osq, osum, ocount,
                                                 dseed, write_seed ? 1 : 0, rowmap, r0);
        if (dU2) k_pull_k2<<<(unsigned) rc, 128>>>(E, n, grp ? dVp : dV, rowmap, r0, dU2, TO, out);
    };
    // D of rows [r0, r0 + rc) of the current error (dE) into dD, or of the rows rowmap[0, rc) (device list)
    auto build_D = [&](int64_t r0, int64_t rc, const int * rowmap, bool from_cur = false, vjp_timing * timing = nullptr) -> int {
        const float * src = dE + (size_t) r0 * n;
        if (rowmap) {
            if (!dEg) DA(dEg, (size_t) RC * n * 4);
            if (from_cur) k_err<<<nblk(rc * n), 256>>>(dX, n, F, rc * n, cur, dEg, rowmap);
            else k_gather_rows<<<nblk(rc * n), 256>>>(dEg, dE, rowmap, rc, n);
            src = dEg;
        }
        if (compute_D(src, rc, dD, T, timing)) return -1;
        apply_taps(dD, rc, rowmap, r0);
        if (dc || grp) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, Gd, dtok, TO, rowmap, r0);
        return 0;
    };
    optiq_progress * eval_progress = nullptr;
    auto eval = [&]() -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (build_D(r0, rc, nullptr)) return -1;
            objective(r0, rc, nullptr, dO + r0, dt, dE + (size_t) r0 * n);
            if (eval_progress) eval_progress->advance(rc);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(hO.data(), dO, R * sizeof(robj), cudaMemcpyDeviceToHost));
        return 0;
    };
    // the objective of the rows rl (their device list is drows[b0 ...] when the caller uploaded it there), into hO
    robj * dOl = nullptr;
    DA(dOl, RC * sizeof(robj));
    auto eval_rows = [&](const std::vector<int> & rl) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (size_t b0 = 0; b0 < rl.size(); b0 += RC) {
            const int64_t bc = std::min<int64_t>(RC, (int64_t) (rl.size() - b0));
            if (build_D(0, bc, drows + b0)) return -1;
            objective(0, bc, drows + b0, dOl, dt, dEg);                // (the error rows of the batch were gathered into dEg by build_D)
            std::vector<robj> ol(bc);
            CK(cudaMemcpy(ol.data(), dOl, bc * sizeof(robj), cudaMemcpyDeviceToHost));
            for (int64_t k = 0; k < bc; ++k) hO[rl[b0 + k]] = ol[k];
        }
        CK(cudaGetLastError());
        return 0;
    };
    // Keep only tile-sized workspaces. A head may span several ordinary row chunks;
    // its mask and projection must nevertheless be solved together, again after the tail.
    auto build_ray_pull = [&](bool after_tail) -> int {
        // Account for the caller's live buffers, and release these workspaces
        // before descent allocates its own row/tail state.
        oq_cuda_allocations temporary;
        temporary.limit = budget;
        temporary.external = allocations.external + allocations.allocated;
        float * dRayQ = nullptr, * dRayU = nullptr, * dRayTail = nullptr, * dRayAd = nullptr;
        uint16_t * dRayHalf = nullptr;
        uint8_t * dRayActive = nullptr, * dRayKeep = nullptr;
        const int head = sl->pull_head;
        const int64_t max_rows = std::max<int64_t>(head, RC);
        const int64_t rayRows = max_rows / head * head;
        const size_t available = temporary.external < budget ? budget - temporary.external : 0;
        const size_t bytes_per_token = size_t(rayRows) * 13 + (streamed ? size_t(n) * 6 : 0);
        const size_t capacity = std::min(size_t(8) << 20, available / 2) / bytes_per_token;
        if (!capacity) {
            fprintf(stderr, "optiq-engine: workspace budget insufficient for one masked-ray head tile\n");
            return -1;
        }
        const int64_t rayTC = std::min<int64_t>(TC, std::min(capacity, tile_bytes / (size_t(n) * 4)));
        DA(dRayQ, size_t(rayRows) * rayTC * 4);
        DA(dRayU, size_t(rayRows) * rayTC * 4);
        DA(dRayTail, size_t(rayRows) * rayTC * 4);
        DA(dRayKeep, size_t(rayRows) * rayTC);
        if (sl->pull_groups) {
            DA(dRayActive, size_t(R / head));
            CK(cudaMemcpy(dRayActive, sl->pull_groups, size_t(R / head), cudaMemcpyHostToDevice));
        }
        if (streamed) { DA(dRayAd, size_t(rayTC) * n * 4); DA(dRayHalf, size_t(rayTC) * n * 2); }
        const float a = 1.0f / (float) TO;
        CK(cudaMemset(dU2, 0, size_t(R) * sizeof(double)));
        return each_A([&](const float * A, int64_t first, int64_t count) -> int {
            for (int64_t off = 0; off < count; off += rayTC) {
                const int64_t tt = std::min(rayTC, count - off), t0 = first + off;
                const float * Ad = dAd ? dAd + size_t(t0) * n : dRayAd;
                if (streamed) {
                    CK(cudaMemcpy(dRayHalf, sl->Ad + size_t(t0) * n, size_t(tt) * n * 2, cudaMemcpyHostToDevice));
                    oq_k_bf16_to_f32<<<nblk(tt * n), 256>>>(dRayHalf, dRayAd, tt * n);
                }
                for (int64_t r0 = 0; r0 < R; r0 += rayRows) {
                    const int64_t rows = std::min(rayRows, R - r0);
                    const float * W = dX + size_t(r0) * n;
                    if (gemm_D(A + size_t(off) * n, tt, n, W, rows, dRayQ, tt)) return -1;
                    if (gemm_D(Ad, tt, n, W, rows, dRayU, tt)) return -1;
                    if (after_tail && gemm_D(A + size_t(off) * n, tt, n, dE + size_t(r0) * n, rows, dRayTail, tt)) return -1;
                    k_pull_ray_masked<<<dim3((unsigned) tt, (unsigned) (rows / head)), OQ_RAY_NT>>>(
                        dRayQ, dRayU, after_tail ? dRayTail : nullptr, dRayKeep,
                        tt, head, sl->pull_rms_eps, t0, r0, dt, dc, dFirst,
                        dRayActive ? dRayActive + r0 / head : nullptr, dCount);
                    k_pull_ray_stats<<<(unsigned) rows, OQ_RAY_STATS_NT>>>(dRayU, tt, t0, dc, dU2 + r0);
                    const float beta = t0 ? 1.0f : 0.0f;
                    CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rows, (int) tt,
                        &a, A + size_t(off) * n, n, dRayU, (int) tt, &beta, dV + size_t(r0) * n, n));
                }
            }
            return 0;
        });
    };

    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // The pull to the vanilla output of every row, u = c W Ad' ([row][token]): its sum of squares (dU2) and the linear term of kappa2 it adds,
    // v = (c A)' u / TO (dV), built as for a member of a group (there the rest of the group is that part). A token is left out of the pull of a row when
    //  - the pull alone puts it beyond t_r, the bound of the tail of the row (the size of its bf16 output): no weight of this tensor takes back an
    //    offset as large as the signal, the tail calls such a token an outlier, and the tail is what protects it; and, when the tail has been
    //    searched (after_tail),
    //  - its own error is still beyond t_r: the tail could not bring it inside, and the energy will not.
    // Both are the bound the search already has: no constant. The error of the state in dE is the one the second rule looks at
    // END mathematical exposition.
    auto build_pull = [&](bool after_tail) -> int {
        if (!has_delta && !sl->S && !sl->U) return 0;
        const float a = 1.0f / (float) TO;
        CK(cudaMemset(dCount, 0, 4 * sizeof(unsigned long long)));
        if (sl->pull_head > 0) {
            if (build_ray_pull(after_tail)) return -1;
        } else for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            const uint8_t * mask = nullptr;
            if (after_tail) {
                if (build_D(r0, rc, nullptr)) return -1;
                k_mask_over<<<(unsigned) rc, 256>>>(dD, T, dt, r0, dMask);
                mask = dMask;
            }
            CK(cudaMemset(dD, 0, (size_t) rc * T * 4));
            if (has_delta && add_offset(r0, rc, dD)) return -1;
            if (dRowc) k_row_factor<<<nblk(rc * T), 256>>>(dD, T, T, rc, dRowc, T, nullptr, r0, 0);       // (the drift reaches the output through the activation too)
            if (dc) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, nullptr, nullptr, 0, nullptr, 0);
            // the distance of the stream (S), then the clip; then the offset of the co-fit (U), which the clip does not take (and which is not on the tokens the clip leaves out)
            auto add_tiles = [&](const uint16_t * src, bool offset) -> int {
                const int64_t tt_max = std::max<int64_t>(1, std::min<int64_t>(T, (size_t(16) << 20) / ((size_t) rc * 2)));
                for (int64_t t0 = 0; t0 < T; t0 += tt_max) {
                    const int64_t tt = std::min(tt_max, T - t0);
                    CK(cudaMemcpy2D(dS, (size_t) rc * 2, src + t0 * sl->S_ld + r0, (size_t) sl->S_ld * 2, (size_t) rc * 2, (size_t) tt, cudaMemcpyHostToDevice));
                    if (offset) k_add_offset<<<nblk(rc * tt), 256>>>(dD, dS, T, rc, t0, tt, mask, dFirst);
                    else k_add_drift<<<nblk(rc * tt), 256>>>(dD, dS, T, rc, t0, tt);
                }
                return 0;
            };
            if (sl->S && add_tiles(sl->S, false)) return -1;
            k_pull_clip<<<(unsigned) rc, 256>>>(dD, T, dt, r0, mask, dFirst, dCount);
            if (sl->U && add_tiles(sl->U, true)) return -1;
            k_row_sumsq<256><<<(unsigned) rc, 256>>>(dD, T, dU2 + r0);
            // v = (c A)' (kappa u) / TO: the error of the row meets the pull through the same factor (D = c kappa A e)
            if (dRowc) k_row_factor<<<nblk(rc * T), 256>>>(dD, T, T, rc, dRowc, T, nullptr, r0, 0);
            if (each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) count, &a, A, n, dD + first, (int) T, &beta, dV + size_t(r0) * n, n));
                return 0;
            })) return -1;
        }
        CK(cudaGetLastError());
        if (verbose) {
            unsigned long long c[4];
            CK(cudaMemcpy(c, dCount, sizeof(c), cudaMemcpyDeviceToHost));
            fprintf(stderr, "optiq-engine: pull %s: left out of %lld (row, token) pairs: %llu by the pull beyond the bound, %llu more by the error the tail left; "
                            "first tokens of the sequences (always left out): %llu, of them the bound alone would have left out %llu\n",
                    after_tail ? "after the tail" : "at the start", (long long) R * (long long) T, c[0], c[1], c[2] + c[3], c[2]);
        }
        return 0;
    };
    auto better = [&](const robj & a, const robj & b, int64_t row) {  // lexicographic: J, then kappa2
        if (repair && !(a.k2 <= (sl->repair_k2 ? sl->repair_k2[row] : b.k2) && a.dmax <= b.dmax)) return false;
        const bool ia = std::isinf(a.J) && a.J < 0, ib = std::isinf(b.J) && b.J < 0;
        if (ia != ib) return ia;
        if (!ia && a.J != b.J) return a.J < b.J - 1e-9 * fabs(b.J);
        return a.k2 < b.k2 * (1 - 1e-7);
    };
    auto copy_to_best = [&](const std::vector<int> & rows) -> int {     // rows of the current state become their best
        if (rows.empty()) return 0;
        std::vector<uint8_t> m(R, 0);
        for (int r : rows) m[r] = 1;
        CK(cudaMemcpy(dmask, m.data(), R, cudaMemcpyHostToDevice));
        k_copy_rows<<<(unsigned) R, 256>>>(dmask, n, nsb, QK, best, cur);
        return 0;
    };
    auto load_best = [&]() -> int {
        CK(cudaMemcpy(dq, bq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dls, bls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dlm, blm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dd, bd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(ddm, bdm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };
    auto store_best_all = [&]() -> int {
        CK(cudaMemcpy(bq, dq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bls, dls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(blm, dlm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bd, dd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bdm, ddm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };

    if (build_pull(false)) return -1;

    // ---- starts: per row the better of the given quantizations
    optiq_progress start_progress(progress_scope, "evaluate starts", R * sl->n_starts, show_progress, "rows");
    eval_progress = &start_progress;
    for (int si = 0; si < sl->n_starts; ++si) {
        if (unpack_start(si)) return -1;
        if (eval()) return -1;
        if (si == 0) {
            hB = hO;
            if (store_best_all()) return -1;
            continue;
        }
        std::vector<int> take;
        for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r], r)) { hB[r] = hO[r]; take.push_back((int) r); }
        if (verbose) fprintf(stderr, "optiq-engine: start %d better than the first one on %zu of %lld rows\n", si, take.size(), (long long) R);
        if (copy_to_best(take)) return -1;
    }
    eval_progress = nullptr;
    start_progress.finish();
    auto broken = [&](const robj & o) { return !(std::isinf(o.J) && o.J < 0); };
    rep->start_broken = 0;
    for (int64_t r = 0; r < R; ++r) rep->start_broken += broken(hB[r]);
    if (verbose) fprintf(stderr, "optiq-engine: %lld rows x %d, %lld tokens (%lld of the output): starts %.3f s, broken rows %lld\n",
                         (long long) R, n, (long long) T, (long long) TO, since(t_start), (long long) rep->start_broken);
    auto t_p1 = clk();

    // ---- phase 1: rows with broken tokens descend on J (codes, second order on the exact tilted distribution,
    //      batches verified on the exact J with a line search over the share of moves)
    rep->j_iters = 0;
    rep->j_probe_rows = rep->j_probe_rows_full = 0;
    rep->j_model_rows = rep->j_retired_rows = 0;
    optiq_progress tail_progress(progress_scope, "tail J", 64, show_progress && rep->start_broken > 0, "iterations", 0, {}, true);
    // OPTIQ_SEQ_SEARCH evaluates probes individually; otherwise a packet of probes shares a pass over A.
    const bool seq_search = optiq_env_flag("OPTIQ_SEQ_SEARCH");
    const bool j_exact = optiq_env_flag("OPTIQ_J_EXACT");
    if (j_exact && !F.grid) optiq_env_ignored("OPTIQ_J_EXACT", "only the grid I-quants have units whose candidates it evaluates on the tokens");
    const bool need_diag_j = diag_j;
    std::vector<uint8_t> j_retired(R, 0);                  // local to this call; a later expert sweep has a different rest
    auto restore_j = [&](const int * rows, int count) -> int {
        k_restore_j_rows<<<(unsigned) count, 256>>>(rows, n, nsb, F.grid, cur, best);
        CK(cudaGetLastError());
        return 0;
    };
    // Stop after OPTIQ_J_STALL iterations without a new minimum broken-row count (0 disables this limit).
    const int j_stall = repair ? 0 : (int) optiq_env_int("OPTIQ_J_STALL", 4, 0, 1 << 20);
    const int tail_steps = repair ? 12 : 64;
    size_t best_count = SIZE_MAX;
    int stall = 0;
    // the grid types: with the moves of the units, every iteration also proposes the joint move of every sub-block (ls and entries together), from
    // the same pass over A; a sub-block takes the one of the two that the model rates higher (k_grid_j_arbiter)
    const bool joint_on = F.grid;
    for (int it = 0; it < tail_steps; ++it) {
        std::vector<int> brk;
        size_t broken_count = 0;
        for (int64_t r = 0; r < R; ++r) if (broken(hB[r])) {
            ++broken_count;
            if (!j_retired[r]) brk.push_back((int) r);
        }
        if (!broken_count) break;
        // Retirement is not progress: stall counts all broken rows, including
        // retired rows with no positive model proposal.
        if (broken_count < best_count) { best_count = broken_count; stall = 0; }
        else if (j_stall > 0 && ++stall >= j_stall) break;
        if (brk.empty()) break;
        if (grp) {
            // A member changes the error only on the tokens of its slice, while a row of the group is broken by its worst token of
            // the whole group. A broken row with no violating token in the slice cannot be mended by any move here: the member
            // whose slice holds the violator does it. Only the rows with a violator in the slice are searched.
            if (load_best()) return -1;
            k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
            CK(cudaMemcpy(drows, brk.data(), brk.size() * 4, cudaMemcpyHostToDevice));
            uint8_t * dflag; DA(dflag, RC);
            std::vector<int> mine;
            optiq_buffer<uint8_t> fl(RC);
            for (size_t b0 = 0; b0 < brk.size(); b0 += (size_t) RC) {
                const int64_t bc = std::min<int64_t>(RC, (int64_t) (brk.size() - b0));
                if (build_D(0, bc, drows + b0)) return -1;
                k_slice_violators<<<(unsigned) bc, 256>>>(dD, T, drows + b0, dt, dflag);
                CK(cudaMemcpy(fl.data(), dflag, bc, cudaMemcpyDeviceToHost));
                for (int64_t k = 0; k < bc; ++k) if (fl[k]) mine.push_back(brk[b0 + k]);
            }
            dfree(dflag);
            if (verbose && it == 0) fprintf(stderr, "optiq-engine: broken rows %zu, with a violator in the slice %zu\n", brk.size(), mine.size());
            brk.swap(mine);
            if (brk.empty()) break;
        }
        tail_progress.set(it + 1);
        if (load_best()) return -1;
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        const int nr = (int) brk.size();
        rep->j_model_rows += nr;
        CK(cudaMemcpy(drows, brk.data(), nr * 4, cudaMemcpyHostToDevice));
        float *dGJ, *dHJ = nullptr, *dW1, *dW2;
        robj * dlo;
        DA(dGJ, (size_t) nr * n * 4);
        if (need_diag_j) DA(dHJ, (size_t) nr * n * 4);
        const int nunit_j = n / 8;
        // Grid types: tilted curvature on units [nr][unit][36], and in exact mode the shortlist of each unit (the
        // codes of its OQ_J_SHORT best candidates by the model), the sums of the exact bound over the tokens (2 sides each) and the move that a unit
        // takes with its gain (the best candidate by the exact bound)
        float *dHB = nullptr, *dacc = nullptr, *dug = nullptr;
        float *dJHalo = nullptr, *dJNext = nullptr;
        int *dsc = nullptr, *duc = nullptr;
        // the joint moves of the sub-blocks: the blocks of the Hessian of the batch [row][sub-block][SB (SB + 1) / 2], the pairs of a sub-block
        // for the tokens of a tile, the entries of the groups of every sub-block (the gains and the new ls go to dug and duc, one per sub-block)
        float *dHS = nullptr, *dPS = nullptr, *dugs = nullptr;
        int * duls = nullptr;
        uint16_t * dje = nullptr;
        const int sb_j = 1 << F.sbs, np_j = sb_j * (sb_j + 1) / 2, nsb_j = n >> F.sbs;
        if (F.grid) {
            DA(dHB, (size_t) nr * nunit_j * 36 * 4);
            if (j_exact) {
                DA(dsc, (size_t) nr * nunit_j * OQ_J_SHORT * 4);
                DA(dacc, (size_t) nr * nunit_j * OQ_J_SHORT * 2 * 4);
                if (streamed && taps && taps->K > 1) {
                    DA(dJHalo, size_t(taps->K - 1) * n * sizeof(float));
                    DA(dJNext, size_t(taps->K - 1) * n * sizeof(float));
                }
            }
            DA(dug, (size_t) nr * nunit_j * 4); DA(duc, (size_t) nr * nunit_j * 4);
        }
        if (joint_on) {
            DA(dHS, (size_t) RC * nsb_j * np_j * 4); DA(dPS, (size_t) TC * np_j * 4);
            DA(dje, (size_t) nr * nsb_j * (sb_j / F.gw) * 2);
            DA(dugs, (size_t) nr * nsb_j * 4); DA(duls, (size_t) nr * nsb_j * 4);
        }
        const size_t ngrid_j = F.type == OQ_IQ2_XXS ? 256 : F.type == OQ_IQ2_XS ? 512 : F.type == OQ_IQ2_S ? 1024 : F.type == OQ_IQ3_XXS ? 256 : 512;
        // Rank units by the tilted model; exact mode refines their shortlist scores with a second pass over A.
        auto grid_prepare = [&](int b0, int bc) -> int {
            #define OQ_JS_N(T_, S_) k_grid_j_short<T_, 128, S_><<<(unsigned) bc, 128, ngrid_j * 8>>>(drows, b0, n, F, dHB, dGJ, dq, dls, dd, dsc, dug, duc)
            #define OQ_JS(T_) do { if (j_exact) { OQ_JS_N(T_, OQ_J_SHORT); } else { OQ_JS_N(T_, 1); } } while (0)
            switch (F.type) {
                case OQ_IQ2_XXS: OQ_JS(OQ_IQ2_XXS); break;
                case OQ_IQ2_XS:  OQ_JS(OQ_IQ2_XS);  break;
                case OQ_IQ2_S:   OQ_JS(OQ_IQ2_S);   break;
                case OQ_IQ3_XXS: OQ_JS(OQ_IQ3_XXS); break;
                default:         OQ_JS(OQ_IQ3_S);   break;
            }
            #undef OQ_JS
            #undef OQ_JS_N
            CK(cudaGetLastError());
            // Optional exact shortlist scoring needs one additional input scan per row batch.
            if (!j_exact) return 0;
            CK(cudaMemset(dacc + (size_t) b0 * nunit_j * OQ_J_SHORT * 2, 0, (size_t) bc * nunit_j * OQ_J_SHORT * 2 * 4));
            const int halo = dJHalo ? taps->K - 1 : 0;
            if (halo) CK(cudaMemset(dJHalo, 0, size_t(halo) * n * sizeof(float)));
            if (each_A([&](const float * A, int64_t first, int64_t count) -> int {
                const dim3 grid((unsigned) nunit_j, (unsigned) bc);
                #define OQ_JX(T_) k_grid_j_exact<T_, 128><<<grid, 128>>>(A, count, first, n, F, b0, drows, dsc, dq, dls, dd, dD, T, TO, dc, dlo, dacc, \
                    dTapW, taps ? taps->K : 0, taps ? taps->seq : 0, dRowc, dJHalo)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JX(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JX(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JX(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JX(OQ_IQ3_XXS); break;
                    default:         OQ_JX(OQ_IQ3_S);   break;
                }
                #undef OQ_JX
                if (halo && first + count < T) {
                    k_j_next_halo<<<nblk(int64_t(halo) * n), 256>>>(dJHalo, A, dJNext, n, halo, count);
                    std::swap(dJHalo, dJNext);
                }
                return 0;
            })) return -1;
            k_grid_j_fin<<<(unsigned) bc, 128>>>(dsc, dacc, dlo, b0, nunit_j, dug, duc);
            CK(cudaGetLastError());
            return 0;
        };
        // (with taps the weights of a tile reach K - 1 tokens beyond it: the gradient of the tokens of the tile takes the adjoint of the taps)
        DA(dW1, size_t(RC) * (TC + OQ_TAP_MAX) * 4); DA(dW2, size_t(RC) * (TC + OQ_TAP_MAX) * 4); DA(dlo, RC * sizeof(robj));
        // a resident A is cut into pieces of a tile for this pass: the squares are made one piece at a time
        const int64_t j_tokens = std::max<int64_t>(1, std::min<int64_t>(T, int64_t(tile_bytes / (size_t(n) * 4))));
        if (need_diag_j && !dA2) DA(dA2, size_t(streamed ? TC : j_tokens) * n * 4);
        auto each_A_j = [&](auto && f) -> int {
            if (streamed || !need_diag_j) return each_A(f);
            for (int64_t off = 0; off < T; off += j_tokens) {
                if (f(dA + size_t(off) * n, off, std::min(j_tokens, T - off))) return -1;
            }
            return 0;
        };
        for (int b0 = 0; b0 < nr; b0 += (int) RC) {
            const int bc = int(std::min<int64_t>(RC, nr - b0));
            if (build_D(0, bc, drows + b0)) return -1;
            std::vector<robj> lo(bc);
            for (int k = 0; k < bc; ++k) lo[k] = hB[brk[b0 + k]];
            CK(cudaMemcpy(dlo, lo.data(), bc * sizeof(robj), cudaMemcpyHostToDevice));
            if (each_A_j([&](const float * A, int64_t first, int64_t count) -> int {
                if (need_diag_j) k_square<<<nblk(count * n), 256>>>(A, dA2, count * n);
                // with taps the output at a token reads the K - 1 tokens before it: the weights of the tokens of the tile are made for the K - 1
                // after it as well (D holds all the tokens), and the gradient on the inputs of the tile is the adjoint of the taps applied to them
                const int64_t ext = taps ? std::min<int64_t>(count + taps->K - 1, T - first) : count;
                dim3 grid(unsigned(std::min<int64_t>((ext + 255) / 256, 2048)), unsigned(bc));
                if (repair) k_repair_weights<<<grid, 256>>>(dD, ext, TO, dt, drows + b0, dW1, dW2, T, first, sl->repair_k2 ? 0.0f : 1.0f);
                else k_tilt_weights<<<grid, 256>>>(dD, ext, TO, dlo, dW1, dW2, T, first);
                if (dc) {
                    k_scale_rows_by<<<nblk(int64_t(bc) * ext), 256>>>(dW1, ext, bc, dc + first);
                    k_scale_rows_by<<<nblk(int64_t(bc) * ext), 256>>>(dW2, ext, bc, dc + first);
                    k_scale_rows_by<<<nblk(int64_t(bc) * ext), 256>>>(dW2, ext, bc, dc + first);
                }
                if (dRowc) {                           // the factor of the row and the token after the convolution or the activation: on the gradient once, on the curvature squared
                    k_row_factor<<<nblk(int64_t(bc) * ext), 256>>>(dW1, ext, ext, bc, dRowc + first, T, drows + b0, 0, 0);
                    k_row_factor<<<nblk(int64_t(bc) * ext), 256>>>(dW2, ext, ext, bc, dRowc + first, T, drows + b0, 0, 1);
                }
                if (taps) {
                    k_tap_fir_adj<<<(unsigned) bc, 256>>>(dW1, ext, ext, first, taps->seq, dTapW, taps->K, drows + b0, 0);
                    k_scale_rows_by_row<<<nblk(int64_t(bc) * ext), 256>>>(dW2, ext, bc, dTapEnergy, drows + b0);
                }
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) count, &one, A, n, dW1, (int) ext, &beta, dGJ + size_t(b0) * n, n));
                if (need_diag_j) CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) count, &one, dA2, n, dW2, (int) ext, &beta, dHJ + size_t(b0) * n, n));
                if (joint_on) {                     // the block of the Hessian of every sub-block, over all its weights (the batch only: it is used up by the batch)
                    for (int sj = 0; sj < nsb_j; ++sj) {
                        k_sub_pairs<<<nblk(count), 256>>>(A, count, n, sj * sb_j, sb_j, dPS);
                        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, np_j, bc, (int) count, &one, dPS, np_j, dW2, (int) ext, &beta,
                                       dHS + (size_t) sj * np_j, nsb_j * np_j));
                    }
                }
                return 0;
            })) return -1;
            if (F.grid) {
                k_unit_hessian<<<dim3((unsigned) nunit_j, (unsigned) bc), 64>>>(dHS, b0, nunit_j, sb_j, dHB);
                CK(cudaGetLastError());
            }
            if (F.grid && grid_prepare(b0, bc)) return -1;
            if (joint_on) {
                #define OQ_JP(T_) k_grid_j_joint_prep<T_, 128><<<dim3((unsigned) nsb_j, (unsigned) bc), 128, ngrid_j * 8>>>(dX, drows, b0, n, F, dHS, dGJ, dq, dls, dd, dugs, duls, dje)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JP(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JP(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JP(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JP(OQ_IQ3_XXS); break;
                    default:         OQ_JP(OQ_IQ3_S);   break;
                }
                #undef OQ_JP
                CK(cudaGetLastError());
            }
        }
        if (joint_on) {                             // every sub-block takes the moves of its units or its joint move, by the model
            k_grid_j_arbiter<<<(unsigned) nr, 128>>>(nr, nunit_j, nsb_j, sb_j / 8, dug, duc, dugs, duls);
            CK(cudaGetLastError());
        }
        CK(cudaMemset(dmaxg, 0, nr * 4));
        dim3 gm((n + 255) / 256, nr);
        // the codes move one element at a time; the grid types move units of 8 weights (the best move of every unit is in dug / duc)
        auto j_gain_launch = [&]() {
            if (!F.grid) { k_j_maxgain<<<gm, 256>>>(drows, nr, n, F, dGJ, dHJ, dq, dls, dd, dmaxg, repair); return; }
            k_grid_j_maxgain<<<(unsigned) nr, 128>>>(nr, nunit_j, dug, dmaxg);
            if (joint_on) k_grid_j_maxgain<<<(unsigned) nr, 128>>>(nr, nsb_j, dugs, dmaxg);
        };
        // active contains indices into brk and its fixed model arrays, NOT global row IDs.
        // Keep those arrays in place: rebuilding them would change the proposed moves.
        auto j_moves_launch = [&](const int * active = nullptr, int count = 0) {
            const int launch_rows = active ? count : nr;
            if (!F.grid) { k_j_moves<<<dim3((n + 255) / 256, launch_rows), 256>>>(drows, nr, n, F, dGJ, dHJ, dthr, dmaxg, dq, dls, dd, repair, active); return; }
            if (joint_on) {
                #define OQ_JJ(T_) k_grid_j_jmoves<T_, 128><<<(unsigned) launch_rows, 128>>>(drows, nr, n, F, dthr, dmaxg, dq, dls, dugs, duls, dje, active)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JJ(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JJ(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JJ(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JJ(OQ_IQ3_XXS); break;
                    default:         OQ_JJ(OQ_IQ3_S);   break;
                }
                #undef OQ_JJ
            }
            #define OQ_JM(T_) k_grid_j_moves<T_, 128><<<(unsigned) launch_rows, 128>>>(drows, nr, n, F, dthr, dmaxg, dq, dug, duc, active)
            switch (F.type) {
                case OQ_IQ2_XXS: OQ_JM(OQ_IQ2_XXS); break;
                case OQ_IQ2_XS:  OQ_JM(OQ_IQ2_XS);  break;
                case OQ_IQ2_S:   OQ_JM(OQ_IQ2_S);   break;
                case OQ_IQ3_XXS: OQ_JM(OQ_IQ3_XXS); break;
                default:         OQ_JM(OQ_IQ3_S);   break;
            }
            #undef OQ_JM
        };
        j_gain_launch();
        // Exhausting the finite threshold grid is not a no-move certificate.
        // Keep rows with positive proposals eligible for the next model/search.
        // Only a row for which the move kernels cannot change anything may retire.
        std::vector<unsigned> j_maxgain(nr);
        CK(cudaMemcpy(j_maxgain.data(), dmaxg, size_t(nr) * sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::vector<float> thr(nr, 0.0f);
        std::vector<char> done(nr, 0);
        bool any = false;
        if (seq_search) {
            for (int tr = 0; tr < 16; ++tr) {
                if (restore_j(drows, nr)) return -1;
                CK(cudaMemcpy(dthr, thr.data(), nr * 4, cudaMemcpyHostToDevice));
                j_moves_launch();
                if (eval_rows(brk)) return -1;
                std::vector<int> keep;
                bool pending = false;
                for (int k = 0; k < nr; ++k) {
                    if (done[k]) continue;
                    const int r = brk[k];
                    if (better(hO[r], hB[r], r)) { hB[r] = hO[r]; keep.push_back(r); done[k] = 1; any = true; }
                    else { thr[k] = 1.0f - 0.5f * (1.0f - thr[k]); pending = pending || thr[k] < 1.0f - 1.0f / 4096; }
                }
                if (copy_to_best(keep)) return -1;
                ++rep->j_iters;
                rep->j_probe_rows += nr;
                rep->j_probe_rows_full += nr;
                if (!pending) break;
            }
            for (int k = 0; k < nr; ++k) if (!done[k] && j_maxgain[k] == 0) {
                j_retired[brk[k]] = 1;
                ++rep->j_retired_rows;
            }
        } else {
            // The probes of the line search depend only on the best state and on their own threshold (0, 1/2, 3/4, ... up to
            // 1 - 1/4096: twelve of them), never on the other probes, so a group of them is made one after the other (the
            // moves are cheap), their errors are stacked, and one pass over A gives the objective of all of them: the old
            // way read A once per probe to evaluate a few rows. The first probe that is better wins, as before.
            constexpr int NCMAX = 12;
            float thr_c[NCMAX + 1];
            thr_c[0] = 0.0f;
            for (int c = 0; c < NCMAX; ++c) thr_c[c + 1] = 1.0f - 0.5f * (1.0f - thr_c[c]);
            // the room that is left in the budget now, not a share of the whole of it: what the rows of D and the J buffers hold is live
            const size_t live_now = allocations.external + allocations.allocated;
            const size_t left_now = allocations.limit > live_now ? allocations.limit - live_now : 0;
            const size_t e_cap = std::min<size_t>(size_t(512) << 20, left_now / 2);
            const int ncg = int(std::min<size_t>(6, std::max<size_t>(1, e_cap / (size_t(nr) * n * 4))));
            float * dEc = nullptr; int * dmapc = nullptr, * dactive = nullptr;
            DA(dEc, size_t(ncg) * nr * n * 4); DA(dmapc, size_t(ncg) * nr * 4);
            DA(dactive, size_t(nr) * 4);
            std::vector<int> active, mp(size_t(ncg) * nr);
            active.reserve(nr);
            optiq_buffer<robj> hOc(size_t(ncg) * nr);
            std::vector<int> chosen(nr, -1), keep;
            auto pending = [&]() { for (int k = 0; k < nr; ++k) if (chosen[k] < 0) return true; return false; };
            for (int c0 = 0; c0 < NCMAX && pending(); c0 += ncg) {
                const int cn = std::min(ncg, NCMAX - c0);
                active.clear();
                for (int k = 0; k < nr; ++k) if (chosen[k] < 0) active.push_back(k);
                const int na = (int) active.size();
                // Stable compaction preserves probe order per row. The first map indexes
                // the fixed model; the repeated global map serves errors, group rest and t.
                const int * model_rows = na < nr ? dactive : nullptr;
                if (model_rows) CK(cudaMemcpy(dactive, active.data(), size_t(na) * 4, cudaMemcpyHostToDevice));
                for (int cc = 0; cc < cn; ++cc) for (int a = 0; a < na; ++a) mp[size_t(cc) * na + a] = brk[active[a]];
                CK(cudaMemcpy(dmapc, mp.data(), size_t(cn) * na * 4, cudaMemcpyHostToDevice));
                for (int cc = 0; cc < cn; ++cc) {
                    if (restore_j(dmapc, na)) return -1;
                    std::vector<float> uni(nr, thr_c[c0 + cc]);
                    CK(cudaMemcpy(dthr, uni.data(), nr * 4, cudaMemcpyHostToDevice));
                    j_moves_launch(model_rows, na);
                    k_err<<<nblk(int64_t(na) * n), 256>>>(dX, n, F, int64_t(na) * n, cur, dEc + size_t(cc) * na * n, dmapc);
                }
                const int64_t total_rows = int64_t(cn) * na;
                for (int64_t s0 = 0; s0 < total_rows; s0 += RC) {
                    const int64_t rc = std::min<int64_t>(RC, total_rows - s0);
                    if (compute_D(dEc + size_t(s0) * n, rc, dD, T)) return -1;
                    apply_taps(dD, rc, dmapc + s0, 0);
                    if (dc || grp) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, Gd, dtok, TO, dmapc + s0, 0);
                    objective(0, rc, dmapc + s0, dOl, dt, dEc + size_t(s0) * n, false);
                    std::vector<robj> ol(rc);
                    CK(cudaMemcpy(ol.data(), dOl, rc * sizeof(robj), cudaMemcpyDeviceToHost));
                    for (int64_t k = 0; k < rc; ++k) hOc[size_t(s0 + k)] = ol[k];
                }
                CK(cudaGetLastError());
                for (int a = 0; a < na; ++a) {
                    const int k = active[a];
                    if (chosen[k] >= 0) continue;
                    const int r = brk[k];
                    for (int cc = 0; cc < cn; ++cc) {
                        const robj & o = hOc[size_t(cc) * na + a];
                        if (better(o, hB[r], r)) { hB[r] = o; chosen[k] = c0 + cc; keep.push_back(r); any = true; break; }
                    }
                }
                rep->j_iters += cn;
                rep->j_probe_rows += int64_t(cn) * na;
                rep->j_probe_rows_full += int64_t(cn) * nr;
            }
            if (!keep.empty()) {                     // the state of the winning probes: the same moves with their thresholds
                std::vector<float> fin(nr, 0.0f);
                for (int k = 0; k < nr; ++k) if (chosen[k] >= 0) fin[k] = thr_c[chosen[k]];
                if (load_best()) return -1;
                CK(cudaMemcpy(dthr, fin.data(), nr * 4, cudaMemcpyHostToDevice));
                j_moves_launch();
                if (copy_to_best(keep)) return -1;
            }
            // Rejected proposals are not convergence: preserve their retries.
            // Retire only rows with no positive proposal at all.
            for (int k = 0; k < nr; ++k) if (chosen[k] < 0 && j_maxgain[k] == 0) {
                j_retired[brk[k]] = 1;
                ++rep->j_retired_rows;
            }
            dfree(dEc); dfree(dmapc); dfree(dactive);
        }
        dfree(dGJ); dfree(dHJ); dfree(dW1); dfree(dW2); dfree(dlo);
        if (dug) dfree(dug);
        if (duc) dfree(duc);
        if (dHB) dfree(dHB);
        dfree(dJHalo); dfree(dJNext);
        if (dsc) dfree(dsc);
        if (dacc) dfree(dacc);
        if (dHS) dfree(dHS);
        if (dPS) dfree(dPS);
        if (dje) dfree(dje);
        if (dugs) dfree(dugs);
        if (duls) dfree(duls);
        if (!any) break;
    }

    tail_progress.finish();
    if (verbose) {
        int64_t b = 0;
        for (int64_t r = 0; r < R; ++r) b += broken(hB[r]);
        fprintf(stderr, "optiq-engine: phase 1 %.3f s, %d batches, broken rows %lld\n", since(t_p1), rep->j_iters, (long long) b);
        fprintf(stderr, "optiq-engine: J probe rows %lld / %lld without compaction\n", (long long) rep->j_probe_rows, (long long) rep->j_probe_rows_full);
        fprintf(stderr, "optiq-engine: J model rows %lld, retired unchanged rows %lld\n", (long long) rep->j_model_rows, (long long) rep->j_retired_rows);
    }
    auto t_p2 = clk();

    // The tail has been searched: the tokens it left beyond its bound leave the pull too, and the energy of every row is taken again with it
    if (has_delta || sl->S || sl->U) {
        if (load_best()) return -1;
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        if (build_pull(true)) return -1;
        if (eval()) return -1;
        hB = hO;

        // The final pull is now encoded in dV and dU2. Its inputs and clipping workspace
        // are no longer read by eval or kappa2 descent; release them before phase 2 allocates.
        dfree(dAd); dfree(dMask); dfree(dFirst); dfree(dS); dfree(dCount);
        dAd = nullptr; dMask = nullptr; dFirst = nullptr; dS = nullptr; dCount = nullptr;
        if (tiles_delta) {
            tiles_delta.reset();                         // drains copies and frees the bf16 slots and widening buffer
            allocations.external -= 2 * std::min(tile_bytes, activation_bytes);
        }
    }

    // The tail and the pull may require streaming both Aq and Ad. Once Ad is
    // released, keep Aq resident if it fits beside the search buffers, instead
    // of restaging the same input for every exact test and accepted adjoint.
    if (streamed && !mode && !folded_search) {
        const size_t live = allocations.allocated + allocations.external;
        const size_t reserve = nel * 32 + (size_t(64) << 20);
        if (live < budget && reserve < budget - live && activation_bytes <= budget - live - reserve) {
            const cudaError_t alloc = dalloc(&phase2_A, activation_bytes);
            if (alloc == cudaSuccess) {
                if (tiles.each([&](const float * a, int64_t first, int64_t count) -> int {
                    CK(cudaMemcpyAsync(phase2_A + size_t(first) * n, a, size_t(count) * n * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                    return 0;
                })) return -1;
                if (optiq_log::full()) fprintf(stderr, "optiq-engine: VJP inputs resident after the tail (%zu MiB)\n", activation_bytes >> 20);
            } else if (alloc == cudaErrorMemoryAllocation) {
                phase2_A = nullptr;
                cudaGetLastError();
            } else CK(alloc);
        }
    }

    // ---- phase 2: rows are independent and G, V and the group rest stay fixed.
    // A rejected row keeps its old state: retrying that same descent cannot help.
    // Only accepted rows can have a new candidate on the next pass.
    std::vector<int> active(R);
    for (int64_t r = 0; r < R; ++r) active[r] = (int) r;
    float * dG0;
    DA(dG0, nel * 4);
    // the taps: the weights of the mix of the stack of every row (w_tau w_tau' for the pair, w_tau^2 for tau = tau'), and the product of one matrix of the stack
    float * dWmix = nullptr;
    if (taps || fac) {
        const int K = taps ? taps->K : 1;
        std::vector<float> wm(size_t(R) * tap_pairs);
        // the model of the descent has the token factor c_t of the slice for all its rows; a row that has a factor of its own (rowc) has it as its mean square
        // over the tokens, weighted by c_t^2: the Gram of the row is that scalar times the shared one
        std::vector<float> rs2(size_t(R), 1.0f);
        if (fac) {                                         // (made on the device: the sums over its tokens are taken there)
            double * dEnergy;
            DA(dEnergy, size_t(R) * 8);
            k_factor_energy<256><<<(unsigned) R, 256>>>(dRowc, dc, T, dEnergy);
            std::vector<double> energy((size_t) R);
            CK(cudaMemcpy(energy.data(), dEnergy, size_t(R) * 8, cudaMemcpyDeviceToHost));
            double csum = 0;
            for (int64_t t = 0; t < T; ++t) csum += sl->c ? double(sl->c[t]) * sl->c[t] : 1.0;
            for (int64_t r = 0; r < R; ++r) rs2[size_t(r)] = csum > 0 ? float(energy[size_t(r)] / csum) : 1.0f;
            dfree(dEnergy);
        } else if (taps->rowc) {
            double csum = 0;
            for (int64_t t = 0; t < T; ++t) csum += sl->c ? double(sl->c[t]) * sl->c[t] : 1.0;
            for (int64_t r = 0; r < R; ++r) {
                double s = 0;
                const float * f = taps->rowc + size_t(r) * T;
                for (int64_t t = 0; t < T; ++t) s += (sl->c ? double(sl->c[t]) * sl->c[t] : 1.0) * double(f[t]) * f[t];
                rs2[size_t(r)] = csum > 0 ? float(s / csum) : 1.0f;
            }
        }
        for (int64_t r = 0; r < R; ++r) {
            const float * w = taps ? taps->w + size_t(r) * K : nullptr;
            float * out = wm.data() + size_t(r) * tap_pairs;
            if (!taps) out[0] = 1.0f;                       // (the factor alone: the Gram of the row is its mean square times the shared one)
            else if (tap_mode == 0) { for (int tau = 0; tau < K; ++tau) for (int tau2 = tau; tau2 < K; ++tau2) out[optiq_tap_stack::pair_index(K, tau, tau2)] = w[tau] * w[tau2]; }
            else if (tap_mode == 1) { for (int tau = 0; tau < K; ++tau) out[tau] = w[tau] * w[tau]; }
            else if (tap_mode == 4) { for (int d = 0; d < K; ++d) { float s = 0; for (int tau = 0; tau + d < K; ++tau) s += w[tau] * w[tau + d]; out[d] = s; } }
            else {
                float sum = 0, sq = 0;
                for (int tau = 0; tau < K; ++tau) { sum += w[tau]; sq += w[tau] * w[tau]; }
                out[0] = tap_mode == 2 ? sum * sum : sq;
            }
            for (int p = 0; p < tap_pairs; ++p) out[p] *= rs2[size_t(r)];
        }
        DA(dWmix, wm.size() * 4);
        CK(cudaMemcpy(dWmix, wm.data(), wm.size() * 4, cudaMemcpyHostToDevice));
    }
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // The curvature of a row with a factor of its tokens is its own: sum_t c_t^2 kappa_r(t)^2 a_t a_t' / TO, where kappa_r closes the activation on the tokens the row
    // is not read on and the shared curvature counts all of them. A shared one times a scalar (the mean square of kappa_r) proposes steps that the exact output error
    // refuses, and the search stalls. The blocks of
    // the sub-blocks (where the code and multiplier moves are made and g is brought up to date) are made exactly, as the blocks of the Hessian of the tail are: the
    // products of the pairs of inputs of a sub-block (k_sub_pairs) and one GEMM with the weights of the tokens of the rows. The super-blocks (the line search of the fp16
    // scale and min) keep the shared curvature times the mean square: with exact ones the search found the same.
    // END mathematical exposition.
    float * dGrow = nullptr;
    if (fac) {
        const int SBn = F.SB, NPn = SBn * (SBn + 1) / 2;
        float * dPair;
        const int64_t piece_cap = optiq_env_int("OPTIQ_PAIR_TOKENS", INT64_MAX, 1);       // (tests: a small piece, many of them)
        const int64_t piece = std::max<int64_t>(1, std::min<int64_t>(std::min<int64_t>(T, piece_cap), (size_t(64) << 20) / (size_t(NPn) * 4)));
        DA(dGrow, size_t(R) * nsb * NPn * 4); DA(dPair, size_t(piece) * NPn * 4);
        const float inv = 1.0f / (float) TO;
        optiq_progress progress(progress_scope, "curvature of the rows", R, show_progress, "rows");
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            k_factor_weights<<<nblk(rc * T), 256>>>(dD, dRowc, dc, rc, T, r0, inv);
            if (each_A([&](const float * A, int64_t first, int64_t count) -> int {
                for (int64_t off = 0; off < count; off += piece) {
                    const int64_t m = std::min(piece, count - off);
                    const float beta = first + off ? 1.0f : 0.0f;
                    for (int j = 0; j < nsb; ++j) {
                        k_sub_pairs_t<<<nblk(m), 256>>>(A + size_t(off) * n, m, n, j * SBn, SBn, dPair);
                        CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, NPn, (int) rc, (int) m, &one, dPair, (int) m, dD + first + off, (int) T, &beta,
                                       dGrow + (size_t(r0) * nsb + j) * NPn, nsb * NPn));
                    }
                }
                return 0;
            })) return -1;
            progress.advance(rc);
        }
        CK(cudaGetLastError());
        dfree(dPair);
        progress.finish();
        if (verbose) { CK(cudaStreamSynchronize(cudaStreamPerThread)); fprintf(stderr, "optiq-engine: curvature of the rows with a factor of their tokens: %.3f s since the start\n", since(t_start)); }
    }
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // The gradient of the output energy without any Gram matrix: g = (1 / TO) A' F'(c o rowc o D), D the output of the row (the group rest included) from the
    // current error E, F' the adjoint of the taps. One product A E (the one that makes D) and one A' (.) per chunk of rows: exact for the taps, the token and row
    // factors and the rest of the group, and it needs the inputs only (eval_vjp, in the block descent below).
    // END mathematical exposition.
    rep->passes = 0;
    const int max_moves = (int) optiq_env_int("OPTIQ_MAXMOVES", 1 << 22, 0, INT_MAX);
    const int max_block_iters = (int) optiq_env_int("OPTIQ_BD_ITERS", 600, 0, 1 << 20);
    const int pass_limit = std::max(1, max_block_iters);
    optiq_progress descent_progress(progress_scope, "kappa2", pass_limit, show_progress, "passes", 0, {}, true);
    // Every iteration proposes independent moves from the accepted gradient. The exact output
    // error decides which rows keep a batch. Rejected rows reuse the same proposals with stronger damping.
    auto batched_descent = [&]() -> int {
        if (max_moves <= 0 || max_block_iters <= 0) return 0;
        float * dGt = nullptr, * dtol = nullptr, * dfloor = nullptr, * dtheta = nullptr;
        float * dgain[2] = {};
        int * dmoves = nullptr, * drefresh = nullptr, * daccepted = nullptr, * dsource = nullptr;
        bd_packet * dpackets = nullptr;
        uint8_t * dmask_b = nullptr;
        DA(dGt, size_t(RC) * n * 4); DA(dtol, R * 4); DA(dfloor, R * 4); DA(dtheta, R * 4); DA(dmoves, R * 4); DA(dmask_b, R);
        DA(dgain[0], size_t(R) * nsb * sizeof(float)); DA(dgain[1], size_t(R) * nb * sizeof(float));
        DA(dpackets, R * sizeof(bd_packet)); DA(drefresh, R * sizeof(int));
        DA(daccepted, RC * sizeof(int)); DA(dsource, RC * sizeof(int));
        int * dcand = nullptr;
        DA(dcand, size_t(R) * nb * 4);
        const int directions = 1 + F.has_min;
        const int scale_rows = int(std::min<int64_t>(R, std::min<size_t>(65535, (size_t(16) << 20) / (size_t(n) * directions * 2 * sizeof(float)))));
        const bool batch_scales = !dWmix && QK >= 128 && scale_rows >= 16;
        float * dScaleU = nullptr, * dScaleGu = nullptr;
        if (batch_scales) {
            DA(dScaleU, size_t(scale_rows) * directions * n * sizeof(float));
            DA(dScaleGu, size_t(scale_rows) * directions * n * sizeof(float));
        }
        stp sub_trial = cur;
        float * grid_gradient = nullptr;
        DA(sub_trial.q, nel);
        DA(sub_trial.ls, size_t(R) * nsb);
        DA(sub_trial.lm, size_t(R) * nsb);
        if (F.grid) DA(grid_gradient, nel * sizeof(float));
        const int max_it = folded_search ? std::min(max_block_iters, 48) : max_block_iters;
        const int maxm = (int) optiq_env_int("OPTIQ_BD_LOCAL", 48, 1, 4096);
        if (F.grid) optiq_env_ignored("OPTIQ_BD_LOCAL", "the grid I-quants move whole units, not codes of a sub-block");
        std::vector<int> moves(R), act, changed, acc, rej, refresh, keep;
        changed.reserve(R);
        std::array<std::vector<float>, 2> theta{std::vector<float>(R), std::vector<float>(R)};
        std::vector<int64_t> accepted_moves(R);
        std::vector<double> window_gain(R, 0.0), window_prev(R, 0.0);        // what a row gained in the last window of 8 iterations (a cycle of the tiers) and in the one before
        int64_t retired_early = 0;
        std::vector<uint8_t> exhausted(R, 0), cached(R, 0), mk(R);
        std::vector<bd_packet> packets(R);
        std::vector<float> tol(R);
        k_bd_energy_floor<<<(unsigned) R, 128>>>(n, QK, dX, dGb, super_stride, dWmix, tap_pairs, dfloor);
        auto update_tolerance = [&](const int * rows, unsigned count) -> int {
            k_bd_tolerance<<<count, 128>>>(n, F, dX, dG0, dVp ? dVp : dV, dfloor, rows, cur, dtol);
            CK(cudaMemcpy(tol.data(), dtol, R * sizeof(float), cudaMemcpyDeviceToHost));
            return 0;
        };
        std::vector<robj> hK = hB, ol(RC);
        std::vector<int> accepted_rows, source_rows;
        accepted_rows.reserve(RC);
        source_rows.reserve(RC);
        int64_t forward_rows = 0, adjoint_rows = 0, proxy_rows = 0;
        auto k2_better = [&](int row) { return hK[row].k2 - hO[row].k2 > tol[row]; };
        const float inv = 1.0f / (float) TO;
        vjp_timing vjp_time;
        vjp_timing * timing = verbose && !folded_search ? &vjp_time : nullptr;
        // The exact forward test uses every proposed row. Only accepted rows need
        // a new gradient, and reuse the D already made by the test.
        auto eval_vjp = [&](const std::vector<int> & rl, bool initial) -> int {
            for (size_t b0 = 0; b0 < rl.size(); b0 += (size_t) RC) {
                const int64_t bc = std::min<int64_t>(RC, (int64_t) (rl.size() - b0));
                const int * rows = drows + b0;
                if (build_D(0, bc, rows, true, timing)) return -1;
                forward_rows += bc;
                int64_t count_rows = bc;
                if (!initial) {
                    objective(0, bc, rows, dOl, dt, dEg);
                    CK(cudaMemcpy(ol.data(), dOl, bc * sizeof(robj), cudaMemcpyDeviceToHost));
                    accepted_rows.clear();
                    source_rows.clear();
                    for (int k = 0; k < bc; ++k) {
                        const int row = rl[b0 + k];
                        hO[row] = ol[k];
                        if (k2_better(row)) { accepted_rows.push_back(row); source_rows.push_back(k); }
                    }
                    count_rows = (int64_t) accepted_rows.size();
                    if (!count_rows) continue;
                    if (count_rows != bc) {
                        CK(cudaMemcpy(daccepted, accepted_rows.data(), count_rows * sizeof(int), cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(dsource, source_rows.data(), count_rows * sizeof(int), cudaMemcpyHostToDevice));
                        k_bd_compact_output<<<nblk(T), 256>>>(dD, T, dsource, (int) count_rows);
                        rows = daccepted;
                        if (dDiagonal) k_err<<<nblk(count_rows * n), 256>>>(dX, n, F, count_rows * n, cur, dEg, rows);
                    }
                }
                adjoint_rows += count_rows;
                if (dc) k_scale_rows_by<<<nblk(count_rows * T), 256>>>(dD, T, count_rows, dc);
                if (dRowc) k_row_factor<<<nblk(count_rows * T), 256>>>(dD, T, T, count_rows, dRowc, T, rows, 0, 0);
                if (taps) k_tap_fir_adj<<<(unsigned) count_rows, 256>>>(dD, T, T, 0, taps->seq, dTapW, taps->K, rows, 0);
                if (each_A([&](const float * A, int64_t first, int64_t count) -> int {
                    const float beta = first ? 1.0f : 0.0f;                // the first tile starts the sum
                    if (timing) CK(timing->start(timing->adjoint, timing->na));
                    CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) count_rows, (int) count, &inv, A, n, dD + first, (int) T, &beta, dGt, n));
                    if (timing) CK(timing->stop(timing->adjoint, timing->na));
                    return 0;
                })) return -1;
                if (dDiagonal) k_regularize_vjp<<<nblk(count_rows * n), 256>>>(dGt, dEg, rows, count_rows * n, n, dDiagonal, grp ? dV : nullptr, rho);
                // The pull adds a fixed linear term after clipping: the dense one (dV), or the clipped pull of the group (dVp; the rest of the group is in D)
                k_scatter_rows<<<nblk(count_rows * n), 256>>>(dG0, dGt, rows, count_rows, n, dU2 ? (grp ? dVp : dV) : nullptr);
            }
            CK(cudaGetLastError());
            if (timing) {
                CK(timing->collect(timing->forward, timing->nf, timing->forward_ms, timing->forward_calls));
                CK(timing->collect(timing->adjoint, timing->na, timing->adjoint_ms, timing->adjoint_calls));
            }
            return 0;
        };
        auto set_mask = [&](const std::vector<int> & rl) {
            std::fill(mk.begin(), mk.end(), 0);
            for (int r : rl) mk[r] = 1;
            CK(cudaMemcpy(dmask_b, mk.data(), R, cudaMemcpyHostToDevice));
            return 0;
        };
        // Traverse by kappa2 but retain the best visited state under the complete objective.
        // The tail J of a broken row can otherwise turn down nearly every small step.
        uint8_t * kq, * kls, * klm; __half * kd, * kdm;
        DA(kq, nel); DA(kls, (size_t) R * nsb); DA(klm, (size_t) R * nsb); DA(kd, (size_t) R * nb * 2); DA(kdm, (size_t) R * nb * 2);
        const stp kbest = { kq, kls, klm, kd, kdm };
        if (load_best()) return -1;
        std::fill(mk.begin(), mk.end(), 1);
        CK(cudaMemcpy(dmask_b, mk.data(), R, cudaMemcpyHostToDevice));
        k_copy_rows<<<(unsigned) R, 256>>>(dmask_b, n, nsb, QK, kbest, cur);
        act.resize(R);
        for (int64_t r = 0; r < R; ++r) act[r] = (int) r;
        CK(cudaMemcpy(drows, act.data(), size_t(R) * 4, cudaMemcpyHostToDevice));
        if (eval_vjp(act, true)) return -1;
        const int buckets = fold_buckets;
        float * dAnchor = nullptr, * dAnchorGrad = nullptr, * dSketch = nullptr, * dProxy = nullptr, * dProxyDiag = nullptr;
        double * dProxyValue = nullptr;
        std::vector<double> proxy_value;
        const float proxy_mix = (1 - rho) * 0.5f;
        // The model of a batch of moves is the exact quadratic of the objective, f(e + d) - f(e) = 2 d'g + d'Gd, with the Gram matrix G of the inputs (n x n, made once in a
        // pass over the tokens) wherever it fits the workspace: a batch costs a product with G, R n^2, and not the R n T of a pass over the tokens, and the model is not a
        // random sketch of rank 512 (which loses the directions of a wide row). Without the room, or with the shrinkage of a short sample, the sketch.
        if (!folded_search) optiq_env_ignored("OPTIQ_FOLD_SKETCH", "this slice is not searched in the folded form");
        float * dGfull = nullptr;
        if (folded_search) {
            DA(dAnchor, nel * sizeof(float)); DA(dAnchorGrad, nel * sizeof(float));
            DA(dProxyValue, size_t(RC) * sizeof(double));
            proxy_value.resize(RC);
            k_err<<<nblk(nel), 256>>>(dX, n, F, nel, cur, dAnchor);
            CK(cudaMemcpyAsync(dAnchorGrad, dG0, nel * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if (gram_mode) {
                DA(dGfull, size_t(n) * n * 4);
                DA(dProxyDiag, size_t(n) * sizeof(float)); CK(cudaMemset(dProxyDiag, 0, size_t(n) * sizeof(float)));       // (the gradient kernel multiplies it by 1 - mix = 0)
                const float a = 1.0f / (float) TO;
                if (each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
                    const float beta = first ? 1.0f : 0.0f;
                    CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, n, (int) count, &a, A, n, A, n, &beta, dGfull, n));
                    return 0;
                })) return -1;
                if (optiq_log::full()) fprintf(stderr, "optiq-engine: exact Gram local search, exact anchor and exact output check on %lld tokens\n", (long long) T);
            } else {
                DA(dSketch, size_t(buckets) * n * sizeof(float)); DA(dProxy, size_t(RC) * buckets * sizeof(float));
                DA(dProxyDiag, size_t(n) * sizeof(float));
                k_block_diagonal<<<nblk(n), 256>>>(dGb, dProxyDiag, n, QK);
                const float probe_scale = 1.0f / std::sqrt(float(TO));
                if (each_A([&](const float * a, int64_t first, int64_t count) -> int {
                    k_bd_fold_inputs<<<nblk(int64_t(n) * buckets), 256>>>(dSketch, a, dc, n, buckets, first, count, probe_scale);
                    CK(cudaGetLastError());
                    return 0;
                })) return -1;
                k_bd_normalize_fold<<<nblk(n), 256>>>(dSketch, dProxyDiag, n, buckets);
                if (optiq_log::full()) fprintf(stderr, "optiq-engine: %d-way folded local search, exact anchor and exact output check on %lld tokens\n", buckets, (long long) T);
            }
            for (auto & row : hK) row.k2 = 0;
        }
        auto eval_proxy = [&](const std::vector<int> & rl) -> int {
            for (size_t b0 = 0; b0 < rl.size(); b0 += (size_t) RC) {
                const int bc = int(std::min<size_t>(RC, rl.size() - b0));
                const int * rows = drows + b0;
                k_bd_displacement<<<nblk(int64_t(bc) * n), 256>>>(dX, dAnchor, cur, F, n, int64_t(bc) * n, rows, dEg);
                if (gram_mode) {
                    CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, n, &one, dGfull, n, dEg, n, &zero, dGt, n));                      // G d (a dense product beats the
                    k_bd_gram_objective<<<(unsigned) bc, 128>>>(dEg, dGt, dAnchorGrad, rows, n, dProxyValue);                                  // nonzero entries only: 11 against 18 ms)
                } else {
                    CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, buckets, bc, n, &one, dSketch, n, dEg, n, &zero, dProxy, buckets));
                    k_bd_proxy_objective<<<(unsigned) bc, 128>>>(dEg, dProxy, dAnchorGrad, dProxyDiag, rows, n, buckets, proxy_mix, dProxyValue);
                }
                CK(cudaMemcpy(proxy_value.data(), dProxyValue, size_t(bc) * sizeof(double), cudaMemcpyDeviceToHost));
                accepted_rows.clear();
                source_rows.clear();
                for (int k = 0; k < bc; ++k) {
                    const int row = rl[b0 + k];
                    hO[row].k2 = proxy_value[k];
                    if (k2_better(row)) { accepted_rows.push_back(row); source_rows.push_back(k); }
                }
                const int accepted = int(accepted_rows.size());
                proxy_rows += bc;
                if (!accepted) continue;
                if (accepted != bc) {
                    CK(cudaMemcpy(daccepted, accepted_rows.data(), size_t(accepted) * sizeof(int), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dsource, source_rows.data(), size_t(accepted) * sizeof(int), cudaMemcpyHostToDevice));
                    if (gram_mode) k_bd_compact_output<<<nblk(n), 256>>>(dGt, n, dsource, accepted);                  // (the products G d of the accepted rows)
                    else k_bd_compact_output<<<nblk(buckets), 256>>>(dProxy, buckets, dsource, accepted);
                    rows = daccepted;
                    k_bd_displacement<<<nblk(int64_t(accepted) * n), 256>>>(dX, dAnchor, cur, F, n, int64_t(accepted) * n, rows, dEg);
                }
                // the gradient of the new state: the anchor's plus G d (exact), or its sketch (the rest of the regularizer diagonal)
                if (!gram_mode) CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, accepted, buckets, &one, dSketch, n, dProxy, buckets, &zero, dGt, n));
                k_bd_proxy_gradient<<<nblk(int64_t(accepted) * n), 256>>>(dG0, dGt, dEg, dAnchorGrad, dProxyDiag, rows, n, int64_t(accepted) * n, gram_mode ? 1.0f : proxy_mix);
            }
            CK(cudaGetLastError());
            return 0;
        };
        if (update_tolerance(drows, (unsigned) R)) return -1;
        int it = 0;
        int64_t n_acc = 0, n_rej = 0, sub_steps = 0, sb_steps = 0, sub_blocks = 0, sb_blocks = 0;
        cudaEvent_t ev[3] = { nullptr, nullptr, nullptr };
        double ms_sub = 0, ms_sb = 0, ms_eval = 0;
        int it_sub = 0, it_sb = 0;
        if (verbose) for (auto & e : ev) CK(cudaEventCreate(&e));
        // the iterations of the descent: `fold` takes the folded sketch for the check of a batch, else the exact output; it_end is the iteration count to stop at
        auto run_loop = [&](bool fold, int it_end) -> int {
        for (; it < it_end; ++it) {
            auto select_rows = [&](int tier) {
                act.clear();
                for (int64_t r = 0; r < R; ++r) if (!(exhausted[r] & (1 << tier))) act.push_back((int) r);
            };
            // Revisit both tiers after an accepted move. A tier that has no improving move
            // at the current state does not keep submitting the same proposal.
            int tier = (it % 8) == 7;
            select_rows(tier);
            if (act.empty()) { tier = 1 - tier; select_rows(tier); }
            if (act.empty()) break;
            descent_progress.set(it + 1);
            const int na = (int) act.size();
            const bool tier3 = tier == 1;
            auto & damping = theta[tier];
            float * const gains = dgain[tier];
            CK(cudaMemcpy(dtheta, damping.data(), size_t(R) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drows, act.data(), size_t(na) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(dmoves, 0, size_t(R) * 4));
            // a trial run of every block (its predicted gain), the best of the row, then the blocks within theta of it move
            const int blocks = tier3 ? nb : nsb;
            if (verbose) CK(cudaEventRecord(ev[0], cudaStreamPerThread));
            refresh.clear();
            for (int r : act) if (!(cached[r] & (1 << tier))) {
                refresh.push_back(r);
                cached[r] |= 1 << tier;
            }
            if (!refresh.empty()) CK(cudaMemcpy(drefresh, refresh.data(), refresh.size() * sizeof(int), cudaMemcpyHostToDevice));
            for (int apply = 0; apply < 2; ++apply) {
                const int count_rows = apply ? na : (int) refresh.size();
                for (int first = 0; first < count_rows;) {
                    const bool scale_gemm = tier3 && !apply && batch_scales && count_rows - first >= 16;
                    const int count = std::min(count_rows - first, scale_gemm ? scale_rows : 65535);
                    const dim3 grid((unsigned) blocks, (unsigned) count);
                    const int * rows = (apply ? drows : drefresh) + first;
                    if (scale_gemm) {
                        const int columns = count * directions;
                        k_bd_scale_directions<<<nblk(int64_t(columns) * n), 256>>>(n, F, rows, directions, int64_t(columns) * n, cur, dScaleU);
                        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, QK, columns, QK, &one,
                                dGb, QK, QK * QK, dScaleU, n, QK, &zero, dScaleGu, n, QK, nb));
                        k_bd_scale_scores<<<grid, 128>>>(n, F, rows, directions, cur, dG0, dScaleU, dScaleGu, dtol, gains, dcand);
                    } else if (tier3) k_bd_sb<256><<<grid, 256>>>(n, F, dGb, super_stride, dWmix, tap_pairs, dG0, rows, cur, dtheta, dpackets, gains, dcand, apply, dtol, dmoves);
                    else if (apply) k_bd_apply_sub<<<grid, 32>>>(n, F.SB, rows, cur, sub_trial, dtheta, dpackets, gains, dmoves);
                    else if (F.grid) {
                        k_bd_start_grid<<<(unsigned) count, 128>>>(n, nsb, rows, cur, sub_trial);
                            #define OQ_LOCAL(T_) \
                                k_grid_sweep<T_, 128, true><<<grid, 128, oq_grid<T_>::NGRID * 8 + F.SB * 4>>>( \
                                    dX, n, F, dGs, dG0, nullptr, rows, sub_trial, 1, nullptr, dWmix, tap_pairs, grid_gradient, dGrow); \
                                k_grid_joint<T_, 128, true><<<grid, 128, oq_grid<T_>::NGRID * 8 + F.SB * 4>>>( \
                                    dX, n, F, dGs, grid_gradient, nullptr, rows, sub_trial, nullptr, dWmix, tap_pairs, dGrow)
                            switch (F.type) {
                                case OQ_IQ2_XXS: OQ_LOCAL(OQ_IQ2_XXS); break;
                                case OQ_IQ2_XS:  OQ_LOCAL(OQ_IQ2_XS); break;
                                case OQ_IQ2_S:   OQ_LOCAL(OQ_IQ2_S); break;
                                case OQ_IQ3_XXS: OQ_LOCAL(OQ_IQ3_XXS); break;
                                default:         OQ_LOCAL(OQ_IQ3_S); break;
                            }
                            #undef OQ_LOCAL
                        k_bd_grid<<<grid, 32>>>(n, F, dGs, dWmix, tap_pairs, dG0, rows, cur, sub_trial, gains, dtol, dGrow);
                    } else {
                        const dim3 gsub((unsigned) ((blocks + OQ_BD_WPB - 1) / OQ_BD_WPB), (unsigned) count);
                        if (tap_pairs == 1 && !dGrow) k_bd_sub<true><<<gsub, 32 * OQ_BD_WPB>>>(n, F, dGs, sub_stride, dWmix, tap_pairs, dG0, rows, cur, sub_trial, gains, dtol, maxm, nullptr);
                        else k_bd_sub<false><<<gsub, 32 * OQ_BD_WPB>>>(n, F, dGs, sub_stride, dWmix, tap_pairs, dG0, rows, cur, sub_trial, gains, dtol, maxm, dGrow);
                    }
                    first += count;
                }
                if (!apply) k_bd_packet<<<(unsigned) na, 256>>>(gains, blocks, drows, dtheta, dpackets);
            }
            CK(cudaGetLastError());
            if (verbose) CK(cudaEventRecord(ev[1], cudaStreamPerThread));
            // Rows without a move still have their accepted objective and gradient.
            CK(cudaMemcpy(moves.data(), dmoves, size_t(R) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(packets.data(), dpackets, size_t(R) * sizeof(bd_packet), cudaMemcpyDeviceToHost));
            changed.clear();
            for (int r : act) if (moves[r]) changed.push_back(r);
            if (!changed.empty()) {
                if (changed.size() != act.size()) {
                    CK(cudaMemcpy(drows, changed.data(), changed.size() * sizeof(int), cudaMemcpyHostToDevice));
                }
                if (fold ? eval_proxy(changed) : eval_vjp(changed, false)) return -1;
            }
            if (verbose) {
                CK(cudaEventRecord(ev[2], cudaStreamPerThread));
                CK(cudaEventSynchronize(ev[2]));
                float t_blocks = 0, t_eval = 0;
                CK(cudaEventElapsedTime(&t_blocks, ev[0], ev[1])); CK(cudaEventElapsedTime(&t_eval, ev[1], ev[2]));
                (tier3 ? ms_sb : ms_sub) += t_blocks; ms_eval += t_eval; (tier3 ? it_sb : it_sub) += 1;
            }
            acc.clear(); rej.clear(); keep.clear();
            for (int r : act) {
                if (!moves[r]) { exhausted[r] |= 1 << tier; continue; }
                if (!fold && better(hO[r], hB[r], r)) { hB[r] = hO[r]; keep.push_back(r); }
                if (k2_better(r)) {
                    const double gain = hK[r].k2 - hO[r].k2;
                    window_gain[r] += gain;
                    hK[r] = hO[r];                    acc.push_back(r);
                    cached[r] = 0;
                    accepted_moves[r] += moves[r];
                    if (verbose) {
                        if (tier3) { ++sb_steps; sb_blocks += moves[r]; }
                        else { ++sub_steps; sub_blocks += moves[r]; }
                    }
                    exhausted[r] = accepted_moves[r] >= max_moves ? 3 : 0;
                    // Relax the cutoff only when the batch's predicted gain is reliable.
                    if (gain >= packets[r].predicted_gain) damping[r] *= 0.5f;
                } else {
                    rej.push_back(r);
                    if (moves[r] == 1) exhausted[r] |= 1 << tier;
                    else damping[r] = packets[r].next_cut;
                }
            }
            n_acc += (int64_t) acc.size(); n_rej += (int64_t) rej.size();
            if (!acc.empty()) {
                if (set_mask(acc)) return -1;
                k_copy_rows<<<(unsigned) R, 256>>>(dmask_b, n, nsb, QK, kbest, cur);                // cur -> kbest
                CK(cudaMemcpy(drefresh, acc.data(), acc.size() * sizeof(int), cudaMemcpyHostToDevice));
                if (update_tolerance(drefresh, (unsigned) acc.size())) return -1;
            }
            if (!keep.empty()) {
                if (set_mask(keep)) return -1;
                k_copy_rows<<<(unsigned) R, 256>>>(dmask_b, n, nsb, QK, best, cur);
            }
            if (!rej.empty()) {
                if (set_mask(rej)) return -1;
                k_copy_rows<<<(unsigned) R, 256>>>(dmask_b, n, nsb, QK, cur, kbest);                // kbest -> cur
            }
            // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
            // The early exit of a row. The descent only goes down, and f is a quadratic of the sample mean of D^2 over TO tokens, so what a row can still gain
            // is R = f - f* = (e - e*)' G (e - e*), the energy m of the rest of its way to the minimum (m = (1 / TO) sum_t dD_t^2 for the change dD of the
            // output). A gain of the sample is f(e) - f(e + de) = (1 / TO) sum_t (2 D_t dD_t + dD_t^2); with the kurtosis of D over the tokens about 4
            // (3 for a Gaussian) its standard error is about 2 sqrt(f m / TO): a rest R = m below it,
            // R <= 4 f / TO, cannot be told from the noise of the sample. R itself is estimated from the gains of the windows (the tiers go round every
            // 8 iterations): with the ratio rho = G_k / G_(k-1) < 1 of the last two, the geometric tail G_k rho / (1 - rho). It is an estimate, not a bound:
            // the gains of a quadratic decay ever more slowly (rho grows toward the rate of its slowest mode), so the true rest is larger.
            // A row whose gains do not decay (rho >= 1) is never stopped
            // END mathematical exposition.
            if ((it & 7) == 7) for (int64_t r = 0; r < R; ++r) {
                const double g = window_gain[r], p = window_prev[r];
                window_gain[r] = 0.0;
                if (exhausted[r] == 3) continue;
                window_prev[r] = g;
                const double level = fold ? hB[r].k2 + hK[r].k2 : hK[r].k2;         // (the folded model counts from the start state: its objective is the change)
                if (!(g > 0 && p > 0 && g < p && level > 0)) continue;
                const double rho = g / p;
                if (g * rho / (1.0 - rho) <= 4.0 * level / (double) TO) { exhausted[r] = 3; ++retired_early; }
            }
            CK(cudaGetLastError());
        }
        return 0;
        };
        if (verbose) { CK(cudaStreamSynchronize(cudaStreamPerThread)); fprintf(stderr, "optiq-engine: descent starts %.3f s after the start of the call\n", since(t_start)); }
        if (run_loop(folded_search, gram_mode ? max_block_iters : max_it)) return -1;       // (an iteration of the exact Gram model costs a product with G: the cap of the sketch is for the sketch)
        if (verbose) { CK(cudaStreamSynchronize(cudaStreamPerThread)); fprintf(stderr, "optiq-engine: descent loop done %.3f s after the start of the call\n", since(t_start)); }
        if (folded_search) {
            if (eval()) return -1;
            keep.clear();
            for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r], r)) {
                hB[r] = hO[r];
                keep.push_back((int) r);
            }
            if (copy_to_best(keep)) return -1;
            if (optiq_log::full()) fprintf(stderr, "optiq-engine: full output check kept %zu/%lld rows after %lld folded row proposals\n",
                                           keep.size(), (long long) R, (long long) proxy_rows);
            // The exact polish: the folded model ranks the moves of a batch and misses what the sketch leaves out, so from the best state a few steps are
            // taken on the exact output, as the long search does (OPTIQ_BD_POLISH iterations, 0: none). Every row starts again with its exact objective and gradient.
            // (none with the exact Gram: its model is the objective itself, up to the fixed linear term of a clipped pull and the tail of broken tokens)
            const int polish = (int) optiq_env_int("OPTIQ_BD_POLISH", gram_mode ? 0 : 16, 0, 1 << 20);
            if (polish > 0) {
                if (load_best()) return -1;
                std::fill(mk.begin(), mk.end(), 1);
                CK(cudaMemcpy(dmask_b, mk.data(), R, cudaMemcpyHostToDevice));
                k_copy_rows<<<(unsigned) R, 256>>>(dmask_b, n, nsb, QK, kbest, cur);                  // cur -> kbest
                hK = hB;
                std::fill(exhausted.begin(), exhausted.end(), 0); std::fill(cached.begin(), cached.end(), 0);
                std::fill(accepted_moves.begin(), accepted_moves.end(), 0);
                for (auto & t : theta) std::fill(t.begin(), t.end(), 0.0f);
                act.resize(R);
                for (int64_t r = 0; r < R; ++r) act[r] = (int) r;
                CK(cudaMemcpy(drows, act.data(), size_t(R) * 4, cudaMemcpyHostToDevice));
                if (eval_vjp(act, true)) return -1;
                if (update_tolerance(drows, (unsigned) R)) return -1;
                if (run_loop(false, it + polish)) return -1;
            }
        }
        rep->passes = it;
        if (verbose) {
            fprintf(stderr, "optiq-engine: block descent time: sub-block iterations %d x %.2f ms, super-block iterations %d x %.2f ms, exact objective + gradient %.2f ms per iteration\n",
                    it_sub, it_sub ? ms_sub / it_sub : 0.0, it_sb, it_sb ? ms_sb / it_sb : 0.0, it ? ms_eval / it : 0.0);
            if (timing) fprintf(stderr, "optiq-engine: VJP GEMM time: forward %.3f ms (%lld calls), adjoint %.3f ms (%lld calls); block proposals %.3f ms\n",
                                vjp_time.forward_ms, (long long) vjp_time.forward_calls,
                                vjp_time.adjoint_ms, (long long) vjp_time.adjoint_calls, ms_sub + ms_sb);
            if (timing) fprintf(stderr, "optiq-engine: accepted blocks per row step: %.3f overall (%lld blocks / %lld steps), sub %.3f (%lld / %lld), super %.3f (%lld / %lld); widths %d/%d\n",
                                n_acc ? double(sub_blocks + sb_blocks) / n_acc : 0.0, (long long) (sub_blocks + sb_blocks), (long long) n_acc,
                                sub_steps ? double(sub_blocks) / sub_steps : 0.0, (long long) sub_blocks, (long long) sub_steps,
                                sb_steps ? double(sb_blocks) / sb_steps : 0.0, (long long) sb_blocks, (long long) sb_steps, F.SB, QK);
            for (auto & e : ev) cudaEventDestroy(e);
        }
        dfree(kq); dfree(kls); dfree(klm); dfree(kd); dfree(kdm);
        if (verbose) fprintf(stderr, "optiq-engine: block descent: %d iterations, row steps accepted %lld, rejected %lld, rows done %lld of %lld (%lld of them stopped early), forward/adjoint row evaluations %lld/%lld\n", it,
                             (long long) n_acc, (long long) n_rej, (long long) std::count(exhausted.begin(), exhausted.end(), (uint8_t) 3),
                             (long long) R, (long long) retired_early, (long long) forward_rows, (long long) adjoint_rows);
        dfree(sub_trial.q); dfree(sub_trial.ls); dfree(sub_trial.lm); dfree(grid_gradient);
        dfree(dScaleU); dfree(dScaleGu);
        dfree(dGt); dfree(dtol); dfree(dfloor); dfree(dtheta); dfree(dgain[0]); dfree(dgain[1]); dfree(dcand);
        dfree(dpackets); dfree(dmoves); dfree(dmask_b); dfree(drefresh); dfree(daccepted); dfree(dsource);
        dfree(dAnchor); dfree(dAnchorGrad); dfree(dSketch); dfree(dProxy); dfree(dProxyDiag); dfree(dProxyValue); dfree(dGfull);
        return 0;
    };
    if (!repair && batched_descent()) return -1;
    descent_progress.finish();
    if (verbose) fprintf(stderr, "optiq-engine: phase 2 %.3f s, %d passes\n", since(t_p2), rep->passes);

    if (load_best()) return -1;
    const int hc_requested = (int) optiq_env_int("OPTIQ_TQ_HC", 16, 0, 256);
    const bool hc_type = F.type == OQ_TQ1_0 || F.type == OQ_TQ2_0;
    if (hc_requested && (!hc_type || repair)) optiq_env_ignored("OPTIQ_TQ_HC", hc_type ? "a repair sweep does not refit the trits" : "only the ternary types TQ1_0 and TQ2_0 have a gate on a trit");
    const int hc_steps = !repair && hc_type ? hc_requested : 0;
    if (hc_steps) {
        const auto t_hc = clk();
        const size_t live = allocations.external + allocations.allocated;
        const size_t left = live < budget ? budget - live : 0;
        const size_t bytes_per_row = size_t(n) * (2 * sizeof(float) + sizeof(float2));
        const int64_t hc_rows = std::min<int64_t>(RC, left / bytes_per_row);
        if (hc_rows > 0) {
            float * logits, * gradient;
            float2 * moments;
            DA(logits, size_t(hc_rows) * n * sizeof(float));
            DA(gradient, size_t(hc_rows) * n * sizeof(float));
            DA(moments, size_t(hc_rows) * n * sizeof(float2));
            const float inv = 1.0f / (float) TO;
            const float * pull = dU2 ? (grp ? dVp : dV) : nullptr;
            for (int64_t r0 = 0; r0 < R; r0 += hc_rows) {
                const int64_t rc = std::min(hc_rows, R - r0);
                const int64_t count = rc * n;
                const size_t offset = size_t(r0) * n;
                const uint64_t draw_offset = uint64_t(offset);
                const __half * scales = dd + r0 * nb;
                for (int step = 0; step < hc_steps; ++step) {
                    k_tq_hc_sample<<<nblk(count), 256>>>(dX + offset, dq + offset, scales, count, draw_offset, step, logits, dE + offset);
                    if (build_D(r0, rc, nullptr)) return -1;
                    // The gradient of half the output energy, with the same linear
                    // operators and clipped pull as the discrete objective.
                    if (dc) k_scale_rows_by<<<nblk(rc * T), 256>>>(dD, T, rc, dc);
                    if (dRowc) k_row_factor<<<nblk(rc * T), 256>>>(dD, T, T, rc, dRowc, T, nullptr, r0, 0);
                    if (taps) k_tap_fir_adj<<<(unsigned) rc, 256>>>(dD, T, T, 0, taps->seq, dTapW, taps->K, nullptr, r0);
                    if (each_A([&](const float * A, int64_t first, int64_t tokens) -> int {
                        const float beta = first ? 1.0f : 0.0f;
                        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) tokens, &inv, A, n,
                                       dD + first, (int) T, &beta, gradient, n));
                        return 0;
                    })) return -1;
                    k_tq_hc_update<<<nblk(count), 256>>>(dX + offset, dq + offset, scales, count, draw_offset, step,
                                                        gradient, pull ? pull + offset : nullptr, logits, moments);
                }
                k_tq_hc_harden<<<nblk(count), 256>>>(dX + offset, scales, count, logits, dq + offset);
            }
            CK(cudaGetLastError());
            dfree(logits); dfree(gradient); dfree(moments);
            if (eval()) return -1;
            std::vector<int> accepted;
            for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r], r)) {
                hB[r] = hO[r];
                accepted.push_back((int) r);
            }
            if (copy_to_best(accepted) || load_best()) return -1;
            if (verbose) fprintf(stderr, "optiq-engine: TQ Hard-Concrete %d steps, kept %zu/%lld rows in %.3f s\n",
                                 hc_steps, accepted.size(), (long long) R, since(t_hc));
        } else if (verbose) {
            fprintf(stderr, "optiq-engine: TQ Hard-Concrete skipped: workspace has no room for one row\n");
        }
    }
    k_pack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
    CK(cudaMemcpy(blocks, dB, (size_t) R * nb * F.blk_bytes, cudaMemcpyDeviceToHost));
    if (grp) {
        group_guard.armed = false;                        // from here the group is changed by the final state: no way back
        if (group_add_state(1.0f)) return -1;             // the slice goes back into the group
        if (optiq_env_flag("OPTIQ_CHECK")) {
            // the group must hold exactly what the engine thinks the output is: kappa2 of the rows against the group
            double * ds;
            float * dm;
            DA(ds, (size_t) R * 8); DA(dm, (size_t) R * 4);
            k_group_stats<256><<<(unsigned) R, 256>>>(Gd, TO, ds, dm);
            std::vector<double> s2(R);
            CK(cudaMemcpy(s2.data(), ds, (size_t) R * 8, cudaMemcpyDeviceToHost));
            std::vector<robj> hc(R);
            for (int64_t r = 0; r < R; ++r) hc[r].k2 = s2[r] / (double) TO;
            if (dVp) {                                    // with the pull of the group: its part, from the final error (dE, made by group_add_state)
                robj * dc2;
                DA(dc2, R * sizeof(robj));
                CK(cudaMemcpy(dc2, hc.data(), R * sizeof(robj), cudaMemcpyHostToDevice));
                k_pull_k2<<<(unsigned) R, 128>>>(dE, n, dVp, nullptr, 0, dU2, TO, dc2);
                CK(cudaMemcpy(hc.data(), dc2, R * sizeof(robj), cudaMemcpyDeviceToHost));
                dfree(dc2);
            }
            double worst = 0;
            for (int64_t r = 0; r < R; ++r) worst = std::max(worst, fabs(hc[r].k2 - hB[r].k2) / std::max(hB[r].k2, 1e-30));
            fprintf(stderr, "optiq-engine: group check, largest relative difference of kappa2 between the group and the engine %.3e\n", worst);
            dfree(ds); dfree(dm);
        }
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    rep->end_broken = 0; rep->k2 = 0; rep->dmax = 0;
    for (int64_t r = 0; r < R; ++r) {
        rep->end_broken += broken(hB[r]);
        rep->k2 += hB[r].k2;
        rep->dmax = std::max(rep->dmax, (double) hB[r].dmax);
        if (sl->row_dmax) sl->row_dmax[r] = hB[r].dmax;
    }
    dfree(dX); dfree(dE); dfree(dD); dfree(dt); dfree(dc); dfree(dV); dfree(dVp); dfree(dA2); dfree(dEg); dfree(dOl); dfree(dU2); dfree(dAc_own);
    if (!keepA) dfree(dA);
    else {
        g_sh.id = sl->share_id; g_sh.dev = sl->device; g_sh.T = T; g_sh.n = n;
        g_sh.dA = dA; g_sh.streamed = streamed;
        g_sh.pairs = tap_pairs; g_sh.K = taps ? taps->K : 0; g_sh.seq = taps ? taps->seq : 0; g_sh.tap_mode = tap_mode;
        g_sh.shrink = do_shrink; g_sh.rho = rho;
        allocations.forget(dA);
    }
    dfree(dq); dfree(dls); dfree(dlm); dfree(dd); dfree(ddm);
    dfree(bq); dfree(bls); dfree(blm); dfree(bd); dfree(bdm);
    dfree(dB); dfree(dO); dfree(dmask); dfree(drows); dfree(dmaxg); dfree(dthr);
    dfree(dtok); dfree(dinm); dfree(omaxp); dfree(omaxn); dfree(osq); dfree(osum); dfree(ocount); dfree(dseed);
    if (keepA) {
        g_sh.dGs = dGs; g_sh.dGb = dGb; g_sh.sb = F.SB; g_sh.qk = QK;
        allocations.forget(dGs); allocations.forget(dGb);
    } else { dfree(dGs); dfree(dGb); }
    dfree(phase2_A); dfree(dDiagonal); dfree(dG0);
    shared_guard.success = true;
    return 0;
}

// The free memory of a device is measured before a call and can be gone by the time the call asks for it (another worker took
// it, the driver keeps some). A call that fails for that reason runs again with half of the workspace, up to three times:
// the matrix then streams in tiles and the output rows are batched finer, which is slower, but the run goes on.
// A member of an output group is repeated only while it has not touched the group: the allocations are made before the
// member's error goes into the group, and a failure there leaves the group as it was.
extern "C" int optiq_engine_run(const optiq_slice * sl, void * blocks, optiq_report * rep) {
    oq_group_touched = false;
    const int attempts = sl && sl->group ? 3 : 4;
    const int fake_attempts = (int) optiq_env_int("OPTIQ_TEST_OOM_ATTEMPTS", 0, 0, 8);      // tests: the first attempts fail as if the device had no memory
    double scale = 1.0;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        oq_oom = false;
        oq_vram_scale = scale;
        int rc;
        if (attempt < fake_attempts && attempts > 1) { oq_oom = true; rc = -1; }
        else rc = engine_run_once(sl, blocks, rep);
        oq_vram_scale = 1.0;
        if (rc == 0 || !oq_oom || attempt + 1 == attempts || (sl && sl->group && oq_group_touched)) { oq_oom = false; return rc; }
        scale *= 0.5;
        fprintf(stderr, "optiq-engine: out of device memory, again with %d%% of the workspace\n", int(scale * 100));
        optiq_engine_release();                          // the shared A of this thread
        oq_trim_device(sl->device);
        std::this_thread::sleep_for(std::chrono::milliseconds(200 * (attempt + 1)));
    }
    return -1;
}

}  // namespace oqe
