// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed immutable row source. Logical rows are in token order; only
// width floats are stored per row, the remaining channels are zero.
typedef struct {
    const void * context;
    const float * (*row)(const void *, int64_t);
    int width;
    int64_t (*span)(const void *, int64_t, int64_t); // consecutive physical rows, bounded by a segment
} optiq_activation_source;

// the error of an output group (the MoE output: all experts and the shared expert) kept on the device, [R][TA]:
// D contains member quantization errors and, with a reference, upstream/routing
// drift plus the residual correction. The engine removes only the current
// member's quantization error, searches against the fixed rest, then adds it back.
typedef struct optiq_group optiq_group;
optiq_group * optiq_group_create(int device, int64_t R, int64_t TA);
void optiq_group_free(optiq_group * g);
// The depthwise causal convolution between a projection and what reads it (the slice tokens are consecutive, in sequences of `seq`
// tokens, the state is zero at the start of each): the error of row r at the token t reaches the output as
//     c_t sum_{tau < K, tau <= position of t in its sequence} w[r][tau] (A_{t - tau} . E_r)
// w [R][K], K <= 8, w[r][0] on the current token. The tokens of a slice with taps are the tokens of the group in order (tok NULL).
// rowc [R][T] or NULL: a factor of the row and the token after the convolution (the derivative of the activation after it), times c_t. The descent
// models the Gram of the row with c_t alone (the factor of the token, as the mean of rowc over the rows of the output); what is kept is decided on D
typedef struct {
    int           K;
    const float * w;
    int64_t       seq;
    const float * rowc;
} optiq_taps;
// The factor of a row and a token after a nonlinearity. The output of a layer reads a projection through an activation, and an error of the row r on the
// token t reaches the output multiplied by the derivative of the activation there: the output error of the row is
//     D_r(t) = c_t kappa_r(t) (A_t . e_r),    kappa_r(t) = d h_r / d z_r (t),   z = W A' the pre-activation (the pair of a gated FFN: h = act(g) u)
// so a row that the activation closes on a token is not asked to be right on it, and one that it opens is asked more. This is the factor of the rows
// of taps (below) without the convolution, and it is also generated here: act and role say what h is, the engine makes kappa from the pre-activation of
// the slice (on the vanilla input when the slice has a reference, A - Ad), and of its sibling (the other weights of a gated pair), in half precision
// [R][T] on the device. The same slice, the same descent: the exact output error has it in D, the gradient has it in the adjoint.
enum { OQ_ACT_NONE = 0, OQ_ACT_RELU, OQ_ACT_RELU_SQR, OQ_ACT_SILU, OQ_ACT_GELU, OQ_ACT_GELU_ERF };
enum { OQ_ROLE_ALONE = 0, OQ_ROLE_GATE, OQ_ROLE_UP };   // h = act(z) | h = act(z) u (the slice is the gate) | h = act(g) z (the slice is the up)
typedef struct {
    int           act;        // OQ_ACT_*
    int           role;       // OQ_ROLE_*
    const float * sib;        // [nrow][n]: the same rows of the other tensor of a gated pair (the up for the gate, the gate for the up); NULL when alone
    float         limit;      // OQ_ACT_RELU_SQR: the soft clamp of the input of the model, relu(L tanh(z / L))^2 (hparams.relu_clamp); 0: none
} optiq_factor;

// D[r][tok[i]] += alpha c_i (A_i . E_r) for i < T (tok NULL: identity), A [T][n], E [R][n], c [T] or NULL
int optiq_group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, const int32_t * tok, float alpha);
// Adds the initial quantized output E, subtracting the original weights W on first_rows only.
// first_rows[nfirst] are sorted local row indices into A (BOS positions of this member).
int optiq_group_add_start(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                          const int32_t * tok, const float * W, const int64_t * first_rows, int64_t nfirst);
int optiq_group_add_source(optiq_group * g, const float * A, const optiq_activation_source * source, const uint16_t * A16,
    int64_t T, int n, const float * E, int64_t R, const float * c, const int32_t * tok,
    float alpha, const float * W, const int64_t * first_rows, int64_t nfirst);
// the same for a member whose rows go through the convolution of `taps` (the tokens are the tokens of the group in order). The first rows
// (W, first_rows, nfirst as above) are tokens that start a sequence: there the member adds its error on the current token only
int optiq_group_add_source_taps(optiq_group * g, const float * A, const optiq_activation_source * source, const uint16_t * A16,
    int64_t T, int n, const float * E, int64_t R, const float * c, float alpha, const optiq_taps * taps,
    const float * W, const int64_t * first_rows, int64_t nfirst);
// Subtract the vanilla member: recover Av from Aq and the paired BF16(Aq - Av)
// one tile at a time, then project and apply the vanilla convolution and token factors.
int optiq_group_subtract_reference_taps(optiq_group * g, const float * A, const uint16_t * A16, const uint16_t * Ad,
    int64_t T, int n, const float * W, int64_t R, const float * c, const optiq_taps * taps);
// Clears the first position of each sequence after the vanilla row statistics have been computed.
int optiq_group_clear_first(optiq_group * g, int seq);
// adds to the group the distance of the stream from the vanilla one where the group writes into it: S [TA][ld] bf16, the group rows are the channels
// col0 .. of it; the first token of every `seq` tokens is left out (seq = 0: none)
int optiq_group_add_drift(optiq_group * g, const uint16_t * S, int64_t ld, int64_t col0, int seq);
// per row sum of D^2 and max |D| over the TA tokens
int optiq_group_row_stats(optiq_group * g, double * sum2, double * max_abs);

// one slice (a tensor, or one expert of a tensor) and its output. Without a group the output error of row r on slice
// token t is D = c_t (A_t . e_r). With a group the output has TA tokens, the slice reaches the T tokens tok[], and
// D = c_t (A_t . e_r) + (what the other members of the group put on the token); the group is updated in place
typedef struct {
    optiq_group * group;      // output group or NULL
    const int32_t * tok;      // [T] output token of every slice token (group mode)
    const float * x;          // [nrow][n] bf16 weights as float
    int64_t       nrow;
    int           n;
    const float * A;          // [T][n] the real inputs of the slice
    const uint16_t * A16;     // or the same in bf16 (A NULL): it crosses the bus at half the size and is widened on the device
    const uint16_t * Ad;      // [T][n] BF16(Aq-Av), subtracted in FP32 before compression; NULL without reference.
                              // Dense J uses c Aq e; only kappa2 includes the clipped pull c W Ad + S.
                              // NULL in group mode: the group buffer already contains the reference correction.
    const uint16_t * S;       // [T][S_ld] bf16 or NULL: the distance of the stream from the vanilla one where this tensor writes into it (it closes a block);
                              // the first nrow channels are the rows of the slice. The tensor is pulled also to take it back: the pull of a row is
                              // c W Ad' + S, and the energy of D + pull is the distance of the stream after the block
    int64_t       S_ld;
    int           pull_head; // >0: normalized group width (attention head or full output); slices contain complete groups
    const uint8_t * pull_groups; // [nrow/pull_head] or NULL: flags for normalized groups (gates/V may be unnormalized)
    float         pull_rms_eps; // small-reference-norm fallback threshold; J's bound uses the vanilla signal, not the projected ray
    const uint8_t * first;    // [T] or NULL: sequence starts keep local quantization protection but no upstream pull.
    int64_t       T;
    const float * c;          // [T] or NULL
    const float * t;          // [nrow] reference output RMS, without mean subtraction; required for groups. NULL: the engine
                              // uses RMS(c W (A - Ad)) over the slice tokens (no group), or RMS(c W A) without Ad.
                              // Ad reconstructs the vanilla input; S and ray projection do not change this reference.
    const void * const * starts;   // quantizations (of `type`) to start from, nrow * n / oq_fmt.qk blocks each; in group mode
                                   // starts[0] must be the quantization whose contribution the group holds
    int           n_starts;
    int           device;
    int           type;       // OQ_* identifier from optiq-fmt.h (0 defaults to Q4_K)
    const optiq_activation_source * source; // optional segmented A instead of A
    uint64_t      share_id;   // != 0: A, c, T and n are unchanged for this id. Reuse the Gram matrix and, on the
                              // resident path, the device copy of A (gate and up of one expert).
    const optiq_taps * taps;  // NULL: none. Not with a pull (Ad, S), whose tokens are not the output tokens
    const optiq_factor * factor; // NULL: none. The factor of the rows after the activation (above), made by the engine. Not with taps, a group, S or a ray pull;
                              // with Ad the pull is the pull of the output of the activation (kappa taken at the vanilla input), t NULL: the RMS of kappa W A
    float * row_dmax;         // optional output [nrow]: max over tokens of |D[r,t]| / t[r]
} optiq_slice;

typedef struct {
    int64_t start_broken;     // rows with a token beyond t at the start
    int64_t end_broken;       // at the end
    double  k2;               // sum over rows of kappa2 at the end
    double  dmax;             // largest max |D| / t
    int     passes;
    int     j_iters;
    int64_t j_probe_rows;      // row/probe objectives evaluated by phase 1 line search (not starts/model preparation)
    int64_t j_probe_rows_full; // same probe batches without retiring rows that already chose a winner
    int64_t j_model_rows;      // row/iteration models prepared by phase 1
    int64_t j_retired_rows;    // rows with no positive model proposal; rejected positive proposals remain eligible
} optiq_report;

// 0: done; OPTIQ_ENGINE_SHORT (-4): the workspace of the device is too small for this many rows, nothing was done and the same slice
// may be run in parts (the rows are independent); other values: failure
#define OPTIQ_ENGINE_SHORT (-4)
int optiq_engine_run(const optiq_slice * slice, void * blocks, optiq_report * rep);

// how many calls may run on one device at once (default 1: one at a time). A stage whose workers do not depend on each other
// raises it while no call is in flight; each call then takes that share of the free device memory as its workspace
void optiq_engine_set_device_workers(int workers);

// frees the per-thread device state kept for share_id; call when a worker thread is done
void optiq_engine_release(void);

// gives the memory that the stream ordered pools of all devices keep after the frees back to the driver; call between stages
void optiq_engine_trim(void);

int optiq_device_count(void);

// Admission limit for a single group shard (two output buffers plus engine workspace).
int64_t optiq_group_row_capacity(int device, int64_t tokens, int64_t rows, int workers, int width, int64_t member_tokens);

// D [R][T] = c o (E A') on the GPU
int optiq_gemm_D(const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, float * D, int device);

// dst += src over n floats of device memory, on `stream` (a cudaStream_t on the current device): the sums of a capture
int optiq_device_accumulate(float * dst, const float * src, int64_t n, void * stream);

#ifdef __cplusplus
}
#endif
