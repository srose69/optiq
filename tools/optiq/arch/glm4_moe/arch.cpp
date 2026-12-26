// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// GLM4 MoE: optional per-head Q/K norms, dense leading layers and routed+shared
// experts. attn_post_norm consumes the attention residual; it is not a norm of wo.
static const optiq_arch optiq_arch_glm4_moe = {
    { "glm4moe" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "ffn_inp" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
    },
    false, {}, { "attn_output", "ssm_out", "shortconv.out_proj" }, { "ffn_down" }, {}, false, false, {}, "",
    { { "ffn_gate", "ffn_up", optiq_act::silu }, { "ffn_gate_exps", "ffn_up_exps", optiq_act::silu }, { "ffn_gate_shexp", "ffn_up_shexp", optiq_act::silu } },
};
