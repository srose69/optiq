#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

// the inputs of the matmuls of one stage over the sample set, X [rows][C]; for expert weights ids [tokens][nu] is the
// router's choice of every token (rows of X are token major, slot minor when the input is per slot)
struct optiq_dump {
    int64_t C = 0, ne1 = 0;
    std::vector<float> X;
    std::vector<int32_t> ids;
    int64_t nu = 0;
};

// the dumps of a stage by name: in memory (filled by the capture) or, for what is not there, read from files
// <dir><name>.f32 / .shape / .ids / .idshape (<dir><name>.alias names the dump to take instead)
struct optiq_dumps {
    std::map<std::string, std::shared_ptr<optiq_dump>> mem;
    std::string dir;
};

extern std::vector<std::string> g_models;

// quantizes the weights of one stage of one layer to ggml_type (Q2_K .. Q6_K); the rows come back in qout by tensor name
// and, when out_dir is not empty, are also written to <out_dir>/<name>.q
int optiq_run_stage(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, std::vector<uint8_t>> * qout,
                    const std::string & out_dir, int qtype);

// starts reading the weights of the layer's stages in the background (bf16 to float and the plain quantization), in the order
// of the stages; a stage takes what is ready. Call it as early as the layer is known (the next layer's while this one runs)
void optiq_prefetch_layer(int layer, int qtype);
