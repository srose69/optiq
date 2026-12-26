// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// What the OptiQ drivers need to know about a model architecture. Every architecture lives in its own folder
// (arch/<name>/arch.cpp) and is listed in arch/registry.cpp, the only place that knows them all.
//
// The graph side of an architecture (the layer range QS_START / QS_STOP and the injection of the carried stream) is in
// its graph builder in src/models, see src/models/optiq-cut.h; this file names the nodes it exposes.

#include <string>
#include <vector>

// weights that can be quantized together because none of them reads the output of another; a layer is quantized as a
// sequence of stages, in the order the graph computes them (a stage is captured with the earlier ones already swapped in)
struct optiq_stage {
    // tensor names without "blk.<L>." and ".weight"; the ones a layer does not have are skipped
    std::vector<std::string> weights;
    // MoE output group: weights = { routed down experts, shared down expert (optional) }, scored at the MoE output with the
    // router weights and the shared expert gate; a shared expert whose output width differs from the routed one (latent
    // MoE) is scored at its own output instead
    bool group = false;
    // the values of a gated delta product (weights = { the value projection }): the r updates of a token write into the state of a head, so
    // the values of the updates of one head and channel add up on the output (optiq-gdp.h) like the experts of a MoE: an output group per
    // head, a member per update, scored through the convolution of the channel (its taps and the derivative of its activation)
    bool gdp = false;
};

// Direct normalization consumers of a projection's output. Convolutions, gates,
// residual sums and norms of an input are different consumers and do not qualify.
enum class optiq_norm_layout { query, query_gate, key, value, qkv_qk, qkv_all, channels, headwise };
struct optiq_norm_projection {
    std::string projection;              // tensor basename without layer or .weight
    std::string norm;                    // optional RMSNorm weight basename; empty means unweighted RMSNorm
    optiq_norm_layout layout;
    float epsilon = -1;                 // <0: model RMS epsilon; otherwise the consumer uses its own value
};

struct optiq_direct_input {
    std::string weight, node;            // explicitly exposed pre-operation input, no layer prefix
    int group_axis = 0;                 // 1: [n, group, token] -> independent one-row matrices
};

// The nonlinearity between the projections of a feed-forward block (dense, routed experts, shared expert) and its down projection:
// h = act(gate x) * (up x), or, with no gate, h = act(up x). The error of a row of the gate or of the up reaches the output multiplied by the derivative
// of this (the factor of the row and the token, optiq_factor of the engine), so the stage that quantizes them needs to know it. Weights are
// tensor basenames; the entry applies to the layers that have them (the gate and the up are one entry, or one of them for a gated pair is missing: no entry).
enum class optiq_act { silu, gelu, gelu_erf, relu, relu_sqr };
struct optiq_activation {
    std::string gate;                  // empty: no gate
    std::string up;
    optiq_act act = optiq_act::silu;
};

struct optiq_arch {
    std::vector<std::string> names;   // general.architecture values this entry serves
    std::string out_node;             // graph node of the stream that leaves layer L is <out_node>-<L>
    std::string inject_node;          // node that is overwritten with the carried stream when the graph starts above layer 0
    std::string moe_weights_node;     // node containing selected-expert routing weights [slots, tokens]
    std::string shexp_gate_node;      // node with the shared expert gate of every token; empty: the shared expert is not gated
    std::vector<optiq_stage> stages;
    // the state between layers is the stream plus the inputs of the layers j * attn_res_block_size (attention residuals
    // over blocks): the graph takes them in nodes optiq_blk<j>, the driver keeps those streams
    bool blocks = false;
    // graph nodes (<name>-<L>) of the stream between the attention (or convolution) block of a layer and its feed-forward block, the first that a
    // graph has. The distance of the carried stream from the vanilla one there is what the feed-forward block closes. Empty disables midpoint
    // correction; attention/entry correction is independently controlled by attention_writers.
    std::vector<std::string> mid_nodes;
    // hyper-connections: the node <name>-<L> with the weight [hc, tokens] a block output is written into each of the hc streams with, twice per layer
    // (after the attention block, after the feed-forward block). Requires hc_block_out (raw block output) and hc_residual (the actual additive
    // residual base, after comb/PLE) observer nodes, twice per layer. Paired base drift is folded into raw writer units.
    std::string hc_weight_node;
    std::vector<optiq_norm_projection> normalized_outputs; // explicit graph semantics, independent of model family
    bool replay_prefix = false;          // replay from embeddings; residual-only vanilla reference and layer-sweep are disabled
    std::vector<optiq_direct_input> direct_inputs;
    std::vector<std::string> attention_writers = {"attn_output", "ssm_out", "shortconv.out_proj"};
    std::vector<std::string> feedforward_writers = {"ffn_down"};
    std::vector<std::string> preserve_weights; // lookup/control tensors consumed outside matmul: retain their native representation
    bool residual_scaled = false;        // writer output is multiplied by hparams.f_residual_scale before residual addition
    bool ffn_at_entry = false;           // one-block layers: MoE/FFN writes directly into the layer input
    // writers whose output reaches the residual through a causal convolution with a residual tap, y = (x + conv(h, x)) / sqrt(K + 1):
    // the writer basename and the tensor basename of the taps (native width, preserved). The distance of the stream is
    // folded into the writer's units with the diagonal of H^T H (optiq_conv::causal_writer)
    std::vector<std::pair<std::string, std::string>> writer_conv;
    // graph node (<name>-<L>) of the additive base the attention output is written onto, when that is not the stream that
    // enters the layer (inkling2: the stream before its depth mix and loop controls). Its distance from the vanilla stream is
    // what the attention writer takes back (in a looped core, where the writer is fitted on its inputs summed over the
    // visits, the distance at the last visit); a layer without the node writes onto nothing (a block start) and takes back
    // nothing. Empty: the attention writer takes back the distance the layer entered with
    std::string entry_node;
    // the activations of the feed-forward blocks (above); empty: the rows of the projections are scored at their own output
    std::vector<optiq_activation> activations;
};

const optiq_arch * optiq_arch_find(const std::string & name);
const std::vector<const optiq_arch *> & optiq_arch_all();
