// qwen35, qwen35moe (Qwen3.5, Qwen3.6): gated delta net layers and full attention layers, dense FFN or MoE with a gated
// shared expert. One table serves both: a layer skips what it does not have (fused or separate projections, dense or
// MoE feed-forward)
static const optiq_arch optiq_arch_qwen35 = {
    { "qwen35", "qwen35moe" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "shared_expert_gate_sigmoid",
    {
        // the first projections of the block: gated delta net (qkv + z, beta + alpha) or attention (q, k, v)
        { { "attn_qkv_gate", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v", "ssm_beta_alpha", "ssm_beta", "ssm_alpha" } },
        { { "ssm_out", "attn_output" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
};
