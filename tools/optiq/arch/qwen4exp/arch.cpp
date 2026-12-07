// qwen4exp (Qwen3.8 / Qwen4 series): hyper-connection hybrid of gated delta net and attention with a gated shared expert
//
// the residual stream is hc streams wide and enters through hc_init; the hc_* weights are the mixers around each block
// (hc_*_down_inject is one fused weight whose output feeds hc_*_up, so they are two stages)
static const optiq_arch optiq_arch_qwen4exp = {
    { "qwen4exp" },
    "l_last",
    "hc_init",
    "ffn_moe_weighted",
    "shared_expert_gate_sigmoid",
    {
        { { "hc_attn_down_inject" } },
        { { "hc_attn_up" } },
        { { "attn_qkv_gate", "ssm_beta_alpha" } },
        { { "ssm_out" } },
        { { "hc_ffn_down_inject" } },
        { { "hc_ffn_up" } },
        { { "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
};
