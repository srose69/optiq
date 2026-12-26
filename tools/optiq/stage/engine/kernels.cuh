// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// The declarations of the kernels that are launched from another file (kernel files define them and do not include this header: their default
// arguments are declared here). The kernels with template arguments are instantiated at the end of the file that defines them.

#include "common.cuh"

namespace oqe {

// ---- util.cu
__global__ void k_err(const float * X, int n, oq_fmt F, int64_t total, stp s, float * E, const int * rowmap = nullptr);
__global__ void k_copy_rows(const uint8_t * mask, int n, int nsb, int QK, stp dst, stp src);
__global__ void k_finish(float * D, int64_t T, int64_t rc, const float * c, const float * G, const int32_t * tok, int64_t TA,
                         const int * rowmap, int64_t row0);
__global__ void k_scatter_add(float * G, int64_t TA, const int32_t * tok, const float * B, int64_t T, int64_t rc, int64_t row0,
                              const float * c, float alpha);
__global__ void k_gather_grp(float * dst, const float * G, int64_t TA, const int32_t * tok, int64_t T, int64_t rc, int64_t row0);
__global__ void k_mark(uint8_t * mask, const int32_t * tok, int64_t T);
__global__ void k_gather_rows(float * dst, const float * src, const int * rows, int64_t rc, int n);
__global__ void k_scale_rows_by(float * W, int64_t T, int64_t R, const float * c);
__global__ void k_slice_violators(const float * D, int64_t T, const int * rowmap, const float * tvec, uint8_t * flag);
__global__ void k_square(const float * a, float * b, int64_t n);
__global__ void k_scale_copy(float * dst, const float * src, int64_t T, int n, const float * c);

// ---- objective.cu
template <int NT>
__global__ void k_objective(const float * D, int64_t T, int64_t TO, const float * tvec, robj * out, const float * G, int64_t TA,
                            const uint8_t * mask, const float * omaxp, const float * omaxn, const double * osq,
                            const int * rowmap, int64_t row0);
__global__ void k_tilt_weights(const float * D, int64_t T, int64_t TO, const robj * O, float * W1, float * W2, int64_t stride, int64_t first);
template <int NT>
__global__ void k_out_stats(const float * G, int64_t TA, const uint8_t * mask, float * omaxp, float * omaxn, double * osq);
template <int NT>
__global__ void k_row_sumsq(const float * D, int64_t T, double * out);
__global__ void k_sigma(const double * s2, float * t, int64_t R, double T);
__global__ void k_l1(const float * A, int64_t T, int n, const float * c, float * l1);
__global__ void k_floor(float * t, int64_t R, float floor_t);

// ---- taps.cu
__global__ void k_shift_scale(float * out, const float * comb, int halo, int n, int64_t count, int tau, int64_t first, int64_t seq, const float * c);
__global__ void k_symmetrize_blocks(float * M, int count, int bs);
__global__ void k_scale_rows_by_row(float * M, int64_t len, int64_t rows, const float * f, const int * rowmap);
__global__ void k_tap_fir(float * D, int64_t ld, int64_t count, int64_t first, int64_t seq, const float * w, int K,
                          const int * rowmap, int64_t row0, float * carry);
__global__ void k_tap_fir_adj(float * X, int64_t ld, int64_t count, int64_t first, int64_t seq, const float * w, int K, const int * rowmap, int64_t row0);
__global__ void k_row_factor(float * D, int64_t ld, int64_t count, int64_t rows, oq_factor_ptr rowc, int64_t stride, const int * rowmap, int64_t row0, int square);
__global__ void k_first_taps(float * D, int64_t count, int64_t rc, int64_t row0, const float * w, int K, oq_factor_ptr rowc, int64_t T, const int64_t * rows);

// ---- descent.cu
template <bool DIRECT>
__global__ void __launch_bounds__(32 * OQ_BD_WPB)
k_bd_sub(int n, oq_fmt F, const float * Gs, size_t psGs, const float * wmix, int np, const float * g0, const int * rows, stp S,
         stp trial, float * gain, const float * tolrow, int maxm, const float * gpack);
__global__ void k_bd_apply_sub(int n, int SB, const int * rows, stp cur, stp trial,
                                const float * theta, const bd_packet * packets, const float * gain, int * moves);
template <int NT>
__global__ void k_bd_sb(int n, oq_fmt F, const float * Gb, size_t psGb, const float * wmix, int np, const float * g0, const int * rows, stp S,
                        const float * theta, const bd_packet * packets, float * gain, int * cand, int apply, const float * tolrow, int * rowmoves);
__global__ void k_bd_scale_directions(int n, oq_fmt F, const int * rows, int directions, int64_t total, stp S, float * U);
__global__ void k_bd_scale_scores(int n, oq_fmt F, const int * rows, int directions, stp S, const float * g,
                                  const float * U, const float * GU, const float * tol, float * gains, int * candidates);
__global__ void k_bd_packet(const float * gain, int blocks, const int * rows, const float * theta, bd_packet * packets);
__global__ void k_scatter_rows(float * dst, const float * src, const int * rowmap, int64_t rows, int n, const float * offset);
__global__ void k_bd_compact_output(float * D, int64_t tokens, const int * source, int count);
__global__ void k_bd_fold_inputs(float * sketch, const float * A, const float * c, int n, int buckets,
                                 int64_t first, int64_t count, float scale);
__global__ void k_bd_normalize_fold(float * sketch, const float * diagonal, int n, int buckets);
__global__ void k_bd_displacement(const float * X, const float * anchor, stp cur, oq_fmt F, int n, int64_t total, const int * rows, float * delta);
__global__ void k_bd_proxy_objective(const float * delta, const float * image, const float * anchor_g, const float * diagonal,
                                     const int * rows, int n, int buckets, float mix, double * values);
__global__ void k_bd_gram_objective(const float * delta, const float * product, const float * anchor_g, const int * rows, int n, double * values);
__global__ void k_bd_proxy_gradient(float * dst, const float * product, const float * delta, const float * anchor_g,
                                    const float * diagonal, const int * rows, int n, int64_t total, float mix);
__global__ void k_bd_energy_floor(int n, int qk, const float * X, const float * Gb, size_t stride, const float * wmix,
                                  int pairs, float * floor);
__global__ void k_bd_tolerance(int n, oq_fmt F, const float * X, const float * grad, const float * offset,
                                const float * floor, const int * rows, stp S, float * tol);

// ---- grid.cu
__global__ void k_unpack(const uint8_t * B, oq_fmt F, int64_t nblk_total, stp s);
__global__ void k_pack(uint8_t * B, oq_fmt F, int64_t nblk_total, stp s);
template <int T, int NT, bool Local = false>
__global__ void k_grid_sweep(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             int sweeps, unsigned long long * stats, const float * wmix = nullptr, int pairs = 1, float * next_g = nullptr,
                             const float * gpack = nullptr);
template <int T, int NT, bool Local = false>
__global__ void k_grid_joint(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             unsigned long long * stats, const float * wmix = nullptr, int pairs = 1, const float * gpack = nullptr);
__global__ void k_bd_grid(int n, oq_fmt F, const float * Gs, const float * wmix, int pairs, const float * g, const int * rows,
                          stp cur, stp trial, float * gain, const float * tol, const float * gpack);
__global__ void k_bd_start_grid(int n, int nsb, const int * rows, stp cur, stp trial);
__global__ void k_build_u(int n, oq_fmt F, int64_t total, stp s, float * Ud, float * Um);
template <int T, int NT, int S = OQ_J_SHORT>
__global__ void k_grid_j_short(const int * rows, int b0, int n, oq_fmt F, const float * HB, const float * GJ, const uint8_t * Q, const uint8_t * LS,
                               const __half * Dh, int * scode, float * ugain, int * ucode);
template <int T, int NT>
__global__ void k_grid_j_exact(const float * A, int64_t count, int64_t first, int n, oq_fmt F, int b0, const int * rows, const int * scode, const uint8_t * Q,
                               const uint8_t * LS, const __half * Dh, const float * D, int64_t stride, int64_t TO, const float * c, const robj * O, float * acc,
                               const float * taps, int K, int64_t seq, oq_factor_ptr row_factor, const float * halo);
__global__ void k_j_next_halo(const float * prev, const float * A, float * next, int n, int halo, int64_t count);
__global__ void k_grid_j_fin(const int * scode, const float * acc, const robj * O, int b0, int nunit, float * ugain, int * ucode);
__global__ void k_grid_j_maxgain(int nr, int nunit, const float * ugain, unsigned * maxgain);
__global__ void k_unit_hessian(const float * HS, int b0, int nunit, int SB, float * HB);
template <int T, int NT>
__global__ void k_grid_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, const float * ugain, const int * ucode, const int * active = nullptr);
__global__ void k_sub_pairs(const float * A, int64_t count, int n, int l0, int SB, float * P);
template <int T, int NT>
__global__ void k_grid_j_joint_prep(const float * X, const int * rows, int b0, int n, oq_fmt F, const float * HS, const float * GJ, const uint8_t * Q,
                                    const uint8_t * LS, const __half * Dh, float * ugain, int * uls, uint16_t * uent);
__global__ void k_grid_j_arbiter(int nr, int nunit, int nsb, int upsb, float * ugain, int * ucode, float * sgain, int * sls);
template <int T, int NT>
__global__ void k_grid_j_jmoves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, uint8_t * LS,
                                const float * ugain, const int * uls, const uint16_t * uent, const int * active = nullptr);

// ---- tail.cu
__global__ void k_j_maxgain(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const uint8_t * Q,
                            const uint8_t * LS, const __half * Dh, unsigned * maxgain);
__global__ void k_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const float * thr,
                          const unsigned * maxgain, uint8_t * Q, const uint8_t * LS, const __half * Dh, const int * active = nullptr);
__global__ void k_restore_j_rows(const int * rows, int n, int nsb, bool grid, stp dst, stp src);

// ---- pull.cu
__global__ void k_mask_over(const float * D, int64_t T, const float * tvec, int64_t row0, uint8_t * mask);
__global__ void k_pull_ray_masked(const float * Q, float * U, const float * tail, uint8_t * keep,
        int64_t count, int head, float eps, int64_t first, int64_t row0,
        const float * tvec, const float * coeff, const uint8_t * starts,
        const uint8_t * active, unsigned long long * counts);
__global__ void k_pull_ray_stats(float * U, int64_t count, int64_t first, const float * coeff, double * sum);
__global__ void k_pull_clip(float * U, int64_t T, const float * tvec, int64_t row0, const uint8_t * mask, const uint8_t * first, unsigned long long * count);
__global__ void k_add_drift(float * D, const uint16_t * S, int64_t T, int64_t rc, int64_t t0, int64_t tt);
__global__ void k_pull_k2(const float * E, int n, const float * V, const int * rowmap, int64_t row0, const double * u2, int64_t TO, robj * out);

// ---- factor.cu
__global__ void k_factor_gen(__half * out, const float * zo, const float * zs, int act, int role, float limit, int64_t rc, int64_t T, int64_t row0);
__global__ void k_sub_pairs_t(const float * A, int64_t count, int n, int l0, int SB, float * P);
__global__ void k_factor_weights(float * out, oq_factor_ptr f, const float * c, int64_t rc, int64_t T, int64_t row0, float inv);template <int NT>
__global__ void k_factor_energy(oq_factor_ptr f, const float * c, int64_t T, double * out);

// ---- group.cu (launched from run.cu as well)
template <int NT>
__global__ void k_group_stats(const float * G, int64_t TA, double * sum2, float * maxabs);

// ---- curvature.cu
__global__ void k_shrink_blocks(float * G, int size, int64_t elements, float keep);
__global__ void k_block_diagonal(const float * blocks, float * diagonal, int n, int size);
__global__ void k_squared_norm(const float * x, int64_t count, double * sum);
__global__ void k_lw_offdiag_energy(const float * B, int n, double * sum);
__global__ void k_regularize_vjp(float * grad, const float * error, const int * rows, int64_t count, int n,
                                 const float * diagonal, const float * offset, float rho);

}  // namespace oqe
