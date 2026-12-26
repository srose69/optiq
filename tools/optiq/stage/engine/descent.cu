// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The block descent of kappa2: one warp per sub-block, one block per super-block, the packets of moves, the folded search and the tolerances.

#include "common.cuh"

namespace oqe {

// ---------------------------------------------------------------- kappa2 descent: one block per row
//
// f(e) = e' G e + 2 v' e up to a constant, g = G e + v; a code move of element l by dq changes e_l by
// delta = d_eff dq and f by 2 delta g_l + delta^2 G_ll; a multiplier move of sub-block j changes its 32 errors by
// d_blk q_l (ls) or -dmin_blk (lm); a fp16 step of the super-block scale or min changes its 256 errors.
// Moves are taken steepest first (the best of all candidates of the row) until none improves f.


// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// Block coordinate descent of f(e) = e'Ge + 2v'e on a gradient that is given, not maintained: g = Ge + v at the state the iteration starts from comes from the
// adjoint products (vjp_g), so no Gram matrix is read per move. The sub-blocks (SB weights, one multiplier) of a row are then independent problems as soon
// as their coupling is left to the next iteration: inside a sub-block the moves are those of k_k2_descent (a code step, a multiplier line) and g stays exact for
// the weights of the block through the diagonal block Gs of the Gram matrix (the mix of the lag matrices of the taps of the row, or the Gram matrix itself);
// the sub-blocks of all rows run at once, one warp each. The caller verifies every iteration on the exact output error and halves the share of blocks
// that move (rowP: only the blocks with (j + iteration) % P == 0) for the rows that got worse.
// END mathematical exposition.

template <bool DIRECT>
__global__ void __launch_bounds__(32 * OQ_BD_WPB)
k_bd_sub(int n, oq_fmt F, const float * Gs, size_t psGs, const float * wmix, int np, const float * g0, const int * rows, stp S,
         stp trial, float * gain, const float * tolrow, int maxm, const float * gpack) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, j = blockIdx.x * OQ_BD_WPB + warp, row = rows[blockIdx.y];
    const int SB = F.SB, SB2 = SB * SB, sbs = F.sbs, QK = F.qk;
    const int nsb = n >> sbs, nsp = n / QK;
    if (j >= nsb) return;                           // (a whole warp: the barriers below are the warp's own)
    const int SBP = SB + 1;                         // the rows of the block in shared memory are SB + 1 apart: the lanes read a column of it without a bank conflict
    __shared__ float sm_[OQ_BD_WPB][DIRECT ? 1 : 32 * 33], g_[OQ_BD_WPB][32], da_[OQ_BD_WPB][32], mix_[OQ_BD_WPB][OQ_NP_MAX];
    __shared__ uint8_t sq_[OQ_BD_WPB][32];          // the codes of the block: a trial run works on this copy, only an applied block writes them back
    float * sm = sm_[warp], * g = g_[warp], * da = da_[warp], * mix = mix_[warp];
    uint8_t * sq = sq_[warp];
    for (int p = lane; p < np; p += 32) mix[p] = wmix ? wmix[(size_t) row * np + p] : 1.0f;
    __syncwarp();
    const float * gt = Gs + (size_t) j * SB2;       // DIRECT: the block, row-major, symmetric
    const float mix0 = mix[0];
    // Gs entry (a, b) of the block: the lanes of a warp read consecutive b
#define OQ_GSM(a, b) (DIRECT ? mix0 * gt[(a) * SB + (b)] : sm[(a) * SBP + (b)])
    if (!DIRECT) for (int i = lane; i < SB2; i += 32) {
        float v = 0;
        if (gpack) {                                // the block of this row alone (the factor of its tokens): the upper triangle, row by row
            const int a = i / SB, b = i % SB, lo = min(a, b), hi = max(a, b);
            v = gpack[((size_t) row * nsb + j) * (SB * (SB + 1) / 2) + lo * SB - lo * (lo - 1) / 2 + (hi - lo)];
        } else for (int p = 0; p < np; ++p) v += mix[p] * Gs[(size_t) p * psGs + (size_t) j * SB2 + i];
        sm[(i / SB) * SBP + i % SB] = v;
    }
    if (lane < SB) g[lane] = g0[(size_t) row * n + (size_t) j * SB + lane];
    __syncwarp();
    uint8_t * q = sq;
    const uint8_t * qg = S.q + (size_t) row * n + (size_t) j * SB;
    if (lane < SB) sq[lane] = qg[lane];
    __syncwarp();
    int ls = S.ls[(size_t) row * nsb + j], lm = S.lm[(size_t) row * nsb + j];
    float total = 0.0f;                              // the predicted gain of the block: minus the sum of the changes of f of its moves
    const int sp = (j * SB) / QK;
    const float db = __half2float(S.d[(size_t) row * nsp + sp]), dmb = __half2float(S.dm[(size_t) row * nsp + sp]);
    const float tol = tolrow[row];
    const int nlm = F.has_min ? 2 : 1;
    int moves = 0;
    for (int m = 0; m < maxm; ++m) {
        // tier 1: the best code step of the block
        float best = 0.0f; int bi = -1;
        if (lane < SB) {
            const int qa = q[lane];
            const float deff = db * (float) (ls - F.offs);
            for (int dq = -1; dq <= 1; dq += 2) {
                const int nq = qa + dq;
                if (nq < 0 || nq > F.nmax) continue;
                const float del = deff * oq_dv(F, qa, dq);
                const float df = 2.0f * del * g[lane] + del * del * OQ_GSM(lane, lane);
                if (df < best) { best = df; bi = lane * 2 + (dq > 0); }
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov < best || (ov == best && oi >= 0 && (bi < 0 || oi < bi))) { best = ov; bi = oi; }
        }
        if (bi >= 0 && best < -tol) {
            const int a = bi >> 1, dq = (bi & 1) ? 1 : -1;
            float del = 0.0f;
            if (lane == a) { const int qa = q[a]; del = db * (float) (ls - F.offs) * oq_dv(F, qa, dq); q[a] = (uint8_t) (qa + dq); }
            del = __shfl_sync(0xffffffffu, del, a);
            __syncwarp();
            if (lane < SB) g[lane] += del * OQ_GSM(a, lane);
            __syncwarp();
            total -= best;
            ++moves;
            continue;
        }
        if (F.nols) break;
        // tier 2: the line of a multiplier (ls) or of the min (lm) of the block, the best integer step in one evaluation
        float bdf = 0.0f; int bc = -1, bs = 0;
        for (int c = 0; c < nlm; ++c) {
            const bool isls = c == 0;
            if (lane < SB) da[lane] = isls ? db * oq_v(F, q[lane]) : -dmb;
            __syncwarp();
            float lin = lane < SB ? da[lane] * g[lane] : 0.0f, quad = 0.0f;
            if (lane < SB) { float ra = 0.0f; for (int b = 0; b < SB; ++b) ra += OQ_GSM(b, lane) * da[b]; quad = da[lane] * ra; }       // (symmetric: row b, the lanes consecutive)
            lin = warp_sum32(lin); quad = warp_sum32(quad);
            __syncwarp();
            if (!(quad > 0)) continue;
            const int cur = isls ? ls : lm, hi = isls ? F.lsmax : F.lmmax;
            int s = (int) lrintf(-lin / quad);
            s = max(-cur, min(hi - cur, s));
            if (s == 0) continue;
            const float df = 2.0f * s * lin + (float) s * s * quad;
            if (df < bdf) { bdf = df; bc = c; bs = s; }
        }
        if (bc >= 0 && bdf < -tol) {
            const bool isls = bc == 0;
            if (lane < SB) da[lane] = (isls ? db * oq_v(F, q[lane]) : -dmb) * (float) bs;
            __syncwarp();
            if (isls) ls += bs; else lm += bs;
            if (lane < SB) { float acc = 0.0f; for (int a = 0; a < SB; ++a) acc += da[a] * OQ_GSM(a, lane); g[lane] += acc; }
            __syncwarp();
            total -= bdf;
            ++moves;
            continue;
        }
        break;
    }
    if (lane < SB) trial.q[(size_t) row * n + j * SB + lane] = sq[lane];
    if (lane == 0) {
        const size_t block = size_t(row) * nsb + j;
        trial.ls[block] = (uint8_t) ls;
        trial.lm[block] = (uint8_t) lm;
        gain[block] = moves ? total : 0.0f;
    }
}
#undef OQ_GSM

__device__ __forceinline__ bool bd_selected(float gain, int block, float cutoff, const bd_packet & packet) {
    if (!(gain > 0)) return false;
    return cutoff >= 1 ? block == packet.winner : gain / packet.strongest >= cutoff;
}

__global__ void k_bd_apply_sub(int n, int SB, const int * rows, stp cur, stp trial,
                                const float * theta, const bd_packet * packets, const float * gain, int * moves) {
    const int row = rows[blockIdx.y], sub = blockIdx.x;
    const size_t j = size_t(row) * (n / SB) + sub, offset = j * SB;
    if (!bd_selected(gain[j], sub, theta[row], packets[row])) return;
    if (threadIdx.x < SB) cur.q[offset + threadIdx.x] = trial.q[offset + threadIdx.x];
    if (threadIdx.x == 0) {
        cur.ls[j] = trial.ls[j];
        cur.lm[j] = trial.lm[j];
        atomicAdd(moves + row, 1);
    }
}

// the fp16 scale and min of a super-block, one line search each on the gradient at the state the iteration starts from (the sub-block moves are not in it:
// this kernel runs in an iteration of its own), the quadratic term from the diagonal block Gb of the Gram matrix of the super-block
__device__ __forceinline__ void bd_scale_candidate(oq_fmt F, float old, float lin, float quad, int direction, float & best, int & code) {
    if (!(quad > 0)) return;
    float target = old - lin / quad;
    if ((F.has_min && F.qk == 256) || F.grid) target = fmaxf(target, 0.0f);
    const __half next = oq_scale_to(F, target, old, lin, quad);
    const float delta = __half2float(next) - old;
    if (delta == 0.0f || !isfinite(delta)) return;
    const float change = 2 * delta * lin + delta * delta * quad;
    if (change < best) { best = change; code = (direction << 16) | int(__half_as_ushort(next)); }
}

template <int NT>
__global__ void k_bd_sb(int n, oq_fmt F, const float * Gb, size_t psGb, const float * wmix, int np, const float * g0, const int * rows, stp S,
                        const float * theta, const bd_packet * packets, float * gain, int * cand, int apply, const float * tolrow, int * rowmoves) {
    const int sp = blockIdx.x, row = rows[blockIdx.y];
    const int QK = F.qk, sbs = F.sbs, nsb = n >> sbs, nsp = n / QK;
    if (apply) {                                    // the trial run kept its candidate (bc * 65536 + the fp16 bits, -1: none) and its gain: applying reads them
        if (threadIdx.x != 0) return;
        const int c = cand[(size_t) row * nsp + sp];
        if (c >= 0 && bd_selected(gain[(size_t) row * nsp + sp], sp, theta[row], packets[row])) {
            const unsigned short bits = (unsigned short) (c & 0xFFFF);
            if ((c >> 16) == 0) S.d[(size_t) row * nsp + sp] = __ushort_as_half(bits); else S.dm[(size_t) row * nsp + sp] = __ushort_as_half(bits);
            atomicAdd(&rowmoves[row], 1);
        }
        return;
    }
    __shared__ float u[QKMAX], mix[OQ_NP_MAX], shv[2 * (NT / 32)];
    for (int p = threadIdx.x; p < np; p += NT) mix[p] = wmix ? wmix[(size_t) row * np + p] : 1.0f;
    __syncthreads();
    const uint8_t * q = S.q + (size_t) row * n + (size_t) sp * QK;
    const float * g = g0 + (size_t) row * n + (size_t) sp * QK;
    const int nlm = F.has_min ? 2 : 1;
    float best = 0.0f;
    int code = -1;
    for (int c = 0; c < nlm; ++c) {
        const bool isd = c == 0;
        for (int a = threadIdx.x; a < QK; a += NT) {
            const int j = (sp * QK + a) >> sbs;
            u[a] = isd ? (float) ((int) S.ls[(size_t) row * nsb + j] - F.offs) * oq_v(F, q[a]) : -(float) S.lm[(size_t) row * nsb + j];
        }
        __syncthreads();
        float plin = 0.0f, pquad = 0.0f;
        for (int a = threadIdx.x; a < QK; a += NT) plin += u[a] * g[a];
        // G u row by row, a warp to a row and its lanes along the row: the loads of the lanes are consecutive (one per row per lane would be QK floats apart)
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int a = warp; a < QK; a += NT / 32) {
            float acc = 0.0f;
            for (int b = lane; b < QK; b += 32) {
                float v = 0.0f;
                for (int p = 0; p < np; ++p) v += mix[p] * Gb[(size_t) p * psGb + (size_t) sp * QK * QK + (size_t) a * QK + b];
                acc += v * u[b];
            }
            acc = warp_sum32(acc);
            if (lane == 0) pquad += u[a] * acc;
        }
        const float lin = sum_block<NT>(plin, shv), quad = sum_block<NT>(pquad, shv);
        __syncthreads();
        const __half h = isd ? S.d[(size_t) row * nsp + sp] : S.dm[(size_t) row * nsp + sp];
        bd_scale_candidate(F, __half2float(h), lin, quad, c, best, code);
    }
    if (threadIdx.x != 0) return;
    const bool has = best < -tolrow[row];
    gain[(size_t) row * nsp + sp] = has ? -best : 0.0f;
    cand[(size_t) row * nsp + sp] = has ? code : -1;
}

// Pack scale and min directions as adjacent columns. Every row with shared
// curvature can use the same block matrix in a batched GEMM.
__global__ void k_bd_scale_directions(int n, oq_fmt F, const int * rows, int directions, int64_t total, stp S, float * U) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = rows[i / n / directions], l = i % n;
    const size_t sub = size_t(row) * (n >> F.sbs) + (l >> F.sbs);
    U[i] = (i / n) % directions == 0 ? (int(S.ls[sub]) - F.offs) * oq_v(F, S.q[row * n + l]) : -float(S.lm[sub]);
}

__global__ void k_bd_scale_scores(int n, oq_fmt F, const int * rows, int directions, stp S, const float * g,
                                  const float * U, const float * GU, const float * tol, float * gains, int * candidates) {
    constexpr int NT = 128;
    __shared__ float scratch[NT / 32];
    const int sp = blockIdx.x, row = rows[blockIdx.y], qk = F.qk;
    const size_t column = size_t(blockIdx.y) * directions * n + sp * qk;
    const size_t base = size_t(row) * n + sp * qk;
    const size_t slot = base / qk;
    float best = 0;
    int code = -1;
    for (int direction = 0; direction < directions; ++direction) {
        const float * u = U + column + direction * n, * gu = GU + column + direction * n;
        float linear = 0, quadratic = 0;
        for (int i = threadIdx.x; i < qk; i += NT) {
            linear += u[i] * g[base + i];
            quadratic += u[i] * gu[i];
        }
        const float lin = sum_block<NT>(linear, scratch), quad = sum_block<NT>(quadratic, scratch);
        const float old = __half2float(direction == 0 ? S.d[slot] : S.dm[slot]);
        bd_scale_candidate(F, old, lin, quad, direction, best, code);
    }
    if (threadIdx.x == 0) {
        gains[slot] = best < -tol[row] ? -best : 0;
        candidates[slot] = best < -tol[row] ? code : -1;
    }
}

// Rejection advances past the weakest included block. At cutoff 1, ties
// select a single deterministic block, so the last retry is an isolated move.
__global__ void k_bd_packet(const float * gain, int blocks, const int * rows, const float * theta, bd_packet * packets) {
    constexpr int NT = 256;
    __shared__ float shv[NT / 32];
    __shared__ int shi[NT / 32];
    const int row = rows[blockIdx.x];
    const float * values = gain + size_t(row) * blocks;
    float max_gain = 0;
    int best = INT_MAX;
    for (int i = threadIdx.x; i < blocks; i += NT) {
        const float v = values[i];
        if (v > max_gain || (v == max_gain && i < best)) { max_gain = v; best = i; }
    }
    const float2 pick = argmin_block<NT>(-max_gain, best, shv, shi, 0);
    __syncthreads();
    bd_packet packet{-pick.x, 1, 0, __float_as_int(pick.y)};
    const float cutoff = theta[row];
    float weakest = 1, predicted = 0;
    for (int i = threadIdx.x; i < blocks; i += NT) {
        const float v = values[i];
        if (!bd_selected(v, i, cutoff, packet)) continue;
        weakest = fminf(weakest, v / packet.strongest);
        predicted += v;
    }
    weakest = -block_max<NT>(-weakest, shv);
    predicted = sum_block<NT>(predicted, shv);
    if (threadIdx.x == 0) {
        packet.next_cut = fminf(1.0f, fmaxf(nextafterf(weakest, 1.0f), 0.5f * (1.0f + cutoff)));
        packet.predicted_gain = predicted;
        packets[row] = packet;
    }
}

// dst[rowmap[r]][.] = src[r][.] for r < rows (rows of length n)
__global__ void k_scatter_rows(float * dst, const float * src, const int * rowmap, int64_t rows, int n, const float * offset) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const size_t j = (size_t) rowmap[i / n] * n + i % n;
    dst[j] = src[i] + (offset ? offset[j] : 0.0f);
}
// Each lane owns one token, and source rows are ascending with source >= destination.
// This permits stable in-place compaction without a second residual buffer.
__global__ void k_bd_compact_output(float * D, int64_t tokens, const int * source, int count) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    for (int i = 0; i < count; ++i) {
        const int from = source[i];
        if (from != i) D[size_t(i) * tokens + t] = D[size_t(from) * tokens + t];
    }
}

// A signed, disjoint projection of all weighted tokens. Tile boundaries
// only change where the same bucket sums resume, never the sampled data.
__global__ void k_bd_fold_inputs(float * sketch, const float * A, const float * c, int n, int buckets,
                                 int64_t first, int64_t count, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= int64_t(n) * buckets) return;
    const int64_t start = (i / n + buckets - first % buckets) % buckets;
    float sum = 0;
    for (int64_t t = start; t < count; t += buckets) {
        uint32_t hash = uint32_t(first + t) + 0x9e3779b9u;
        hash = (hash ^ (hash >> 16)) * 0x7feb352du;
        hash = (hash ^ (hash >> 15)) * 0x846ca68bu;
        const float factor = (hash >> 31 ? -1.0f : 1.0f) * (c ? c[first + t] : 1.0f);
        sum += factor * A[t * n + i % n];
    }
    sketch[i] = (first ? sketch[i] : 0.0f) + scale * sum;
}

__global__ void k_bd_normalize_fold(float * sketch, const float * diagonal, int n, int buckets) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    float energy = 0;
    for (int b = 0; b < buckets; ++b) {
        const float v = sketch[size_t(b) * n + col];
        energy += v * v;
    }
    // The ridge below keeps directions with a zero projected column well defined.
    const float scale = energy > 0 ? sqrtf(fmaxf(diagonal[col], 0) / energy) : 0;
    for (int b = 0; b < buckets; ++b) sketch[size_t(b) * n + col] *= scale;
}

// delta = the error of the state now minus the error of the anchor (anchor holds the anchor's error, recon - x, from k_err): the displacement of the weights
__global__ void k_bd_displacement(const float * X, const float * anchor, stp cur, oq_fmt F, int n, int64_t total, const int * rows, float * delta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t row = rows[i / n];
    const int l = i % n;
    const size_t base = row * n, sub = row * (n >> F.sbs), block = row * (n / F.qk);
    delta[i] = recon(F, cur.q + base, cur.ls + sub, cur.lm + sub, cur.d + block, cur.dm + block, l) - X[base + l] - anchor[base + l];
}

// Model only the displacement from the full-data anchor. Its first
// derivative there is exact, and half of the regularizer is diagonal
// so the compressed operator cannot introduce unpenalized directions.
__global__ void k_bd_proxy_objective(const float * delta, const float * image, const float * anchor_g, const float * diagonal,
                                     const int * rows, int n, int buckets, float mix, double * values) {
    constexpr int NT = 128;
    __shared__ float scratch[NT / 32];
    const int packed = blockIdx.x, row = rows[packed];
    const float * de = delta + size_t(packed) * n, * y = image + size_t(packed) * buckets;
    const float * g = anchor_g + size_t(row) * n;
    float value = 0;
    for (int i = threadIdx.x; i < n; i += NT) value += de[i] * (2 * g[i] + (1 - mix) * diagonal[i] * de[i]);
    for (int i = threadIdx.x; i < buckets; i += NT) value += mix * y[i] * y[i];
    value = sum_block<NT>(value, scratch);
    if (threadIdx.x == 0) values[packed] = value;
}

// The change of the objective along the displacement d from the anchor, with the exact Gram product G d: d'(2 g + G d)
__global__ void k_bd_gram_objective(const float * delta, const float * product, const float * anchor_g, const int * rows, int n, double * values) {
    constexpr int NT = 128;
    __shared__ float scratch[NT / 32];
    const int packed = blockIdx.x, row = rows[packed];
    const float * de = delta + size_t(packed) * n, * pr = product + size_t(packed) * n, * g = anchor_g + size_t(row) * n;
    float value = 0;
    for (int i = threadIdx.x; i < n; i += NT) value += de[i] * (2 * g[i] + pr[i]);
    value = sum_block<NT>(value, scratch);
    if (threadIdx.x == 0) values[packed] = value;
}

__global__ void k_bd_proxy_gradient(float * dst, const float * product, const float * delta, const float * anchor_g,
                                    const float * diagonal, const int * rows, int n, int64_t total, float mix) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int col = i % n;
    const size_t j = size_t(rows[i / n]) * n + col;
    dst[j] = anchor_g[j] + mix * product[i] + (1 - mix) * diagonal[col] * delta[i];
}

// The reference-energy term of the legacy descent's numerical tolerance.
__global__ void k_bd_energy_floor(int n, int qk, const float * X, const float * Gb, size_t stride, const float * wmix,
                                  int pairs, float * floor) {
    constexpr int NT = 128;
    __shared__ float scratch[NT / 32];
    const int row = blockIdx.x;
    float energy = 0;
    for (int i = threadIdx.x; i < n; i += NT) {
        const size_t index = size_t(i / qk) * qk * qk + (i % qk) * (qk + 1);
        float diagonal = Gb[index];
        if (wmix) {
            diagonal = 0;
            for (int p = 0; p < pairs; ++p) diagonal += wmix[size_t(row) * pairs + p] * Gb[size_t(p) * stride + index];
        }
        const float x = X[size_t(row) * n + i];
        energy += fmaxf(diagonal, 0) * x * x;
    }
    energy = sum_block<NT>(energy, scratch);
    if (threadIdx.x == 0) floor[row] = 1e-9f * energy;
}

// Restore the uncancelled energy term used by the sequential tolerance.
// With a strong pull, the net kappa2 can be small relative to its two terms.
__global__ void k_bd_tolerance(int n, oq_fmt F, const float * X, const float * grad, const float * offset,
                                const float * floor, const int * rows, stp S, float * tol) {
    constexpr int NT = 128;
    __shared__ float scratch[NT / 32];
    const int row = rows[blockIdx.x], nsb = n >> F.sbs, nb = n / F.qk;
    const size_t base = size_t(row) * n, sub = size_t(row) * nsb, block = size_t(row) * nb;
    float scale = 0;
    for (int i = threadIdx.x; i < n; i += NT) {
        const float e = recon(F, S.q + base, S.ls + sub, S.lm + sub, S.d + block, S.dm + block, i) - X[base + i];
        const float v = offset ? offset[base + i] : 0.0f;
        scale += fabsf(e * (grad[base + i] - v)) + 2 * fabsf(e * v);
    }
    scale = sum_block<NT>(scale, scratch);
    if (threadIdx.x == 0) tol[row] = 1e-7f * scale + floor[row] + 1e-30f;
}

// The kernels with template arguments are launched from run.cu, which sees only their declarations: taking their addresses here makes
// the compiler instantiate them in this file, where they are defined (the same in the other kernel files).
void oq_instantiate_descent() {
    static const void * const kernels[] = { (const void *) k_bd_sub<true>, (const void *) k_bd_sub<false>, (const void *) k_bd_sb<256> };
    (void) kernels;
}

}  // namespace oqe
