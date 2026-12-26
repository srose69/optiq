// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// The activations of the feed-forward blocks and their derivatives (OQ_ACT_*, optiq-engine.h), for the factor of the rows (factor.cu).

#include "common.cuh"

namespace oqe {

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The output of a feed-forward block reads the channel r of its hidden state h_r(t) = act(z_r(t)) (one projection, z = W a) or h_r(t) = act(g_r(t)) u_r(t)
// (a gated pair, g = W_g a, u = W_u a). An error e of the row r of a projection changes z_r(t) by a_t . e, and the output by
//     delta h_r(t) = kappa_r(t) (a_t . e),   kappa = act'(z)         (alone)
//                                            kappa = act'(g) u       (the gate of a pair)
//                                            kappa = act(g)          (the up of a pair)
// to first order, at the point where the activation is read (the vanilla input: z = W (a - Ad)). The row-and-token weight is the same one that the
// convolution of a gated delta product puts on its channels (the derivative of the silu after it), and the engine takes it into D, the gradient and the pull.
// END mathematical exposition.
__device__ __forceinline__ float act_value(int act, float z, float limit) {
    switch (act) {
        case OQ_ACT_RELU:     return fmaxf(z, 0.0f);
        case OQ_ACT_RELU_SQR: { const float r = fmaxf(limit > 0.0f ? limit * tanhf(z / limit) : z, 0.0f); return r * r; }
        case OQ_ACT_SILU:     return z / (1.0f + __expf(-z));
        case OQ_ACT_GELU: {                                    // the tanh form of ggml_gelu
            const float u = 0.79788456080286535588f * (z + 0.044715f * z * z * z);
            return 0.5f * z * (1.0f + tanhf(u));
        }
        case OQ_ACT_GELU_ERF: return 0.5f * z * (1.0f + erff(z * 0.70710678118654752440f));
        default:              return z;
    }
}

__device__ __forceinline__ float act_grad(int act, float z, float limit) {
    switch (act) {
        case OQ_ACT_RELU:     return z > 0.0f ? 1.0f : 0.0f;
        case OQ_ACT_RELU_SQR: {
            if (!(limit > 0.0f)) return 2.0f * fmaxf(z, 0.0f);
            const float th = tanhf(z / limit);                          // d/dz (relu(L tanh(z / L)))^2 = 2 relu(L tanh(z / L)) (1 - tanh^2(z / L))
            return 2.0f * fmaxf(limit * th, 0.0f) * (1.0f - th * th);
        }
        case OQ_ACT_SILU: {
            const float s = 1.0f / (1.0f + __expf(-z));
            return s * (1.0f + z * (1.0f - s));
        }
        case OQ_ACT_GELU: {
            const float u = 0.79788456080286535588f * (z + 0.044715f * z * z * z), th = tanhf(u);
            return 0.5f * (1.0f + th) + 0.5f * z * (1.0f - th * th) * 0.79788456080286535588f * (1.0f + 3.0f * 0.044715f * z * z);
        }
        case OQ_ACT_GELU_ERF: {
            const float pdf = 0.39894228040143267794f * __expf(-0.5f * z * z);
            return 0.5f * (1.0f + erff(z * 0.70710678118654752440f)) + z * pdf;
        }
        default:              return 1.0f;
    }
}

}  // namespace oqe
