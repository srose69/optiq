// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// qwen3 (dense, full attention only), qwen35, qwen35moe (Qwen3.5, Qwen3.6): gated delta net layers and full attention layers,
// dense FFN or MoE with a gated shared expert. One table serves all: a layer skips what it does not have (fused or separate projections, dense or
// MoE feed-forward)
static const optiq_arch optiq_arch_qwen35 = {
    { "qwen3", "qwen35", "qwen35moe" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "shared_expert_gate_sigmoid",
    {
        // the first projections of the block: gated delta net (qkv + z, beta + alpha) or attention (q, k, v)
        { { "attn_qkv_gate", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v", "ssm_ba", "ssm_beta_alpha", "ssm_beta", "ssm_alpha" } },
        { { "ssm_out", "attn_output" } },
        { { "ffn_gate_inp", "ffn_gate_inp_shexp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false,
    { "attn_residual", "ffn_inp" },      // qwen35 / qwen35moe, and the graph of qwen3
    "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query_gate },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
    },
    false, {}, { "attn_output", "ssm_out" }, { "ffn_down" }, { "ssm_conv1d", "ssm_a" },
    false, false, {}, "",
    { { "ffn_gate", "ffn_up", optiq_act::silu }, { "ffn_gate_exps", "ffn_up_exps", optiq_act::silu }, { "ffn_gate_shexp", "ffn_up_shexp", optiq_act::silu } },
};
