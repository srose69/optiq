// nemotron_h, nemotron_h_moe (Nemotron 3 Nano, Nemotron 3.5): a layer is one block, Mamba-2, attention or a feed-forward
// (dense or MoE with a shared expert and optionally a latent projection around the routed experts)
static const optiq_arch optiq_arch_nemotron_h = {
    { "nemotron_h", "nemotron_h_moe" },
    "nemotron_h_block_out",
    "optiq_in",
    "ffn_moe_weighted",
    "",
    {
        { { "ssm_in", "attn_qkv", "attn_q", "attn_k", "attn_v", "ffn_up", "ffn_latent_down", "ffn_up_shexp" } },
        { { "ssm_out", "attn_output", "ffn_down", "ffn_up_exps" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
        { { "ffn_latent_up" } },
    },
};
