// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// lfm2, lfm2moe, lfm3 (Liquid LFM): a layer is a short convolution (in_proj, depthwise conv, out_proj) or attention (lfm3 also
// gates the heads, attn_gate, from the same input as q, k, v), then a
// dense or MoE feed-forward (the MoE has no shared expert). One table serves all three: a layer skips what it does not have
static const optiq_arch optiq_arch_lfm = {
    { "lfm2", "lfm2moe", "lfm3" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "",
    {
        { { "shortconv.in_proj", "attn_q", "attn_k", "attn_v", "attn_gate" } },
        { { "shortconv.out_proj", "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps" } },
        { { "ffn_down" } },
        { { "ffn_down_exps" }, true },
    },
    false,
    { "attn_residual" },
    "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
    },
    false, {}, { "attn_output", "shortconv.out_proj" }, { "ffn_down" }, { "shortconv.conv" },
    false, false, {}, "",
    { { "ffn_gate", "ffn_up", optiq_act::silu }, { "ffn_gate_exps", "ffn_up_exps", optiq_act::silu } },
};
