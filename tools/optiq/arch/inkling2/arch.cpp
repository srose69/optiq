// inkling2 (Inkling 2): short-convolved attention, MoE feed-forward without a shared expert, and attention residuals over
// blocks: a layer reads a learned mix of the inputs of the earlier block starts and of its own stream, so the state between
// layers is the stream plus those inputs (`blocks`)
static const optiq_arch optiq_arch_inkling2 = {
    { "inkling2", "inkling2_loop" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "",
    {
        // everything that reads the attention input: q, k, v, the relative-position and sink projections, the gate, and the
        // projections that make the dynamic taps of the K and V convolutions (full-attention layers)
        { { "attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj", "attn_gate", "attn_k_conv_proj", "attn_v_conv_proj" } },
        { { "attn_output" } },
        { { "ffn_gate_up_exps" } },
        { { "ffn_down_exps" }, true },
    },
    true,
};
