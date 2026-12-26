// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Mistral NemoChonk: multi-stream hyper-connections (the state between layers is the streams, a block reads them with a learned
// combination and is written back into every one with a weight of its own after a fixed mix), gated delta product layers
// (recurrent, r Householder updates per token) and full attention layers with a DSA top-k indexer, a latent MoE (relu^2
// experts in a narrower space, brought back by ffn_latent_up, beside an ungated shared expert) or a dense relu^2 FFN.
// The router and ffn_latent_down read the streams the layer entered with, not the stream after its attention.
// The writes of the streams are observed as the mHC of DeepSeek V4 (hc_post, hc_block_out, hc_residual). The shared expert
// and ffn_latent_up write one update: only ffn_latent_up takes back the distance of the streams.
static const optiq_arch optiq_arch_nemochonk = {
    { "nemochonk" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_q", "attn_k", "attn_gate", "ssm_alpha", "ssm_beta", "indexer.attn_k", "indexer.attn_q_b", "indexer.proj" } },
        // the values of the r updates: after the keys and betas (the weight of a value is made from them), as groups by head
        { { "attn_v" }, false, true },
        { { "attn_output" } },
        { { "ffn_up", "ffn_gate_inp", "ffn_latent_down", "ffn_up_shexp" } },
        { { "ffn_down", "ffn_up_exps" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
        { { "ffn_latent_up" } },
    },
    false, { "hc_attn_post" }, "hc_post", {}, false, {},
    { "attn_output" }, { "ffn_down", "ffn_latent_up" },
    { "ssm_conv1d", "ssm_a", "ssm_norm", "hc_attn_read", "hc_attn_write", "hc_attn_mix", "hc_ffn_read", "hc_ffn_write", "hc_ffn_mix",
      "hc_moe_read" },
    false, false, {}, "",
    // relu^2 with no gate (the dense FFN, the routed experts and the shared expert)
    { { "", "ffn_up", optiq_act::relu_sqr }, { "", "ffn_up_exps", optiq_act::relu_sqr }, { "", "ffn_up_shexp", optiq_act::relu_sqr } },
};
