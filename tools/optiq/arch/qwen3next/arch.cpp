// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Qwen3Next: packed or split GDN inputs, recurrent conv/state, gated full
// attention, fused or split expert gate/up, and a learned scalar shared gate.
static const optiq_arch optiq_arch_qwen3next = {
    { "qwen3next" }, "l_out", "optiq_in", "ffn_moe_weighted", "shared_expert_gate_sigmoid",
    {
        { { "ssm_in", "attn_qkv", "attn_gate", "ssm_ba", "attn_q", "attn_k", "attn_v" } },
        { { "ssm_out", "attn_output" } },
        { { "ffn_gate_inp", "ffn_gate_inp_shexp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "attn_residual" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query_gate },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
    },
    false, {}, { "attn_output", "ssm_out" }, { "ffn_down" }, { "ssm_conv1d", "ssm_a" },
    false, false, {}, "",
    { { "ffn_gate", "ffn_up", optiq_act::silu }, { "ffn_gate_exps", "ffn_up_exps", optiq_act::silu }, { "ffn_gate_shexp", "ffn_up_shexp", optiq_act::silu } },
};
