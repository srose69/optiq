#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// the error of an output group (the MoE output: all experts and the shared expert) kept on the device, [R][TA]:
// D[r][t] is the sum of the contributions c_t (A_t . e_r) of all members that have token t. A member being optimised
// is taken out of the group by the engine, searched against the rest, and put back, nothing goes through the host
typedef struct optiq_group optiq_group;
optiq_group * optiq_group_create(int device, int64_t R, int64_t TA);
void optiq_group_free(optiq_group * g);
// D[r][tok[i]] += alpha c_i (A_i . E_r) for i < T (tok NULL: identity), A [T][n], E [R][n], c [T] or NULL
int optiq_group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, const int32_t * tok, float alpha);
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
    int64_t       T;
    const float * c;          // [T] or NULL
    const float * t;          // [nrow] sigma of the bf16 output of every row over the output tokens; NULL: the engine
                              // takes it over the slice tokens (no group)
    const void * const * starts;   // quantizations (of `type`) to start from, nrow * n / 256 blocks each; in group mode
                                   // starts[0] must be the quantization whose contribution the group holds
    int           n_starts;
    int           device;
    int           type;       // OQ_Q2_K .. OQ_Q6_K of optiq-fmt.h (0: Q4_K)
    uint64_t      share_id;   // != 0: A, c, T and n are the same as in the last call of this thread with this id, the
                              // device copy of A and its Gram matrix are reused (gate and up of one expert)
} optiq_slice;

typedef struct {
    int64_t start_broken;     // rows with a token beyond t at the start
    int64_t end_broken;       // at the end
    double  k2;               // sum over rows of kappa2 at the end
    double  dmax;             // largest max |D| / t
    int     passes;
    int     j_iters;
} optiq_report;

int optiq_engine_run(const optiq_slice * slice, void * blocks, optiq_report * rep);

// frees the per-thread device state kept for share_id; call when a worker thread is done
void optiq_engine_release(void);

// gives the memory that the stream ordered pools of all devices keep after the frees back to the driver; call between stages
void optiq_engine_trim(void);

int optiq_device_count(void);

// D [R][T] = c o (E A') on the GPU
int optiq_gemm_D(const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, float * D, int device);

#ifdef __cplusplus
}
#endif
