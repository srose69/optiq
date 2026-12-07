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
};

struct optiq_arch {
    std::vector<std::string> names;   // general.architecture values this entry serves
    std::string out_node;             // graph node of the stream that leaves layer L is <out_node>-<L>
    std::string inject_node;          // node that is overwritten with the carried stream when the graph starts above layer 0
    std::string moe_weights_node;     // node whose src[1] holds the router weights of the selected experts
    std::string shexp_gate_node;      // node with the shared expert gate of every token; empty: the shared expert is not gated
    std::vector<optiq_stage> stages;
    // the state between layers is the stream plus the inputs of the layers j * attn_res_block_size (attention residuals
    // over blocks): the graph takes them in nodes optiq_blk<j>, the driver keeps those streams
    bool blocks = false;
};

const optiq_arch * optiq_arch_find(const std::string & name);
