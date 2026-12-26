// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// gemma4 (Gemma 4: dense, MoE and the small models with per-layer embeddings): attention with optional shared KV, a dense
// feed-forward and, in the MoE models, routed experts next to it (no shared expert: the dense feed-forward is a separate
// branch). The routed experts are a group of their own scored at the MoE output before its post norm.
//
// a layer that reads the KV cache of an earlier layer is captured with that layer in the graph (tools/optiq/layer)
static const optiq_arch optiq_arch_gemma4 = {
    { "gemma4" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps" } },
        { { "ffn_down" } },
        { { "ffn_down_exps" }, true },
        // per-layer embeddings of the small models: the gate reads the layer output, the projection the gated embedding
        { { "inp_gate" } },
        { { "proj" } },
    },
    false,
    {},
    "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
        { "attn_v", "", optiq_norm_layout::value }, // the graph applies unweighted per-head RMSNorm
        { "attn_qkv", "attn_q_norm", optiq_norm_layout::qkv_all },
        { "proj", "post_norm", optiq_norm_layout::channels }, // PLE projection -> full-channel RMSNorm -> residual
        { "attn_output", "attn_post_norm", optiq_norm_layout::channels },
    },
    // Both branches pass through post-norms before addition; residual-space
    // drift is not an additive offset of their raw writer outputs.
    false, {}, {}, {},
    {}, false, false, {}, "",
    { { "ffn_gate", "ffn_up", optiq_act::gelu }, { "ffn_gate_exps", "ffn_up_exps", optiq_act::gelu } },
};
