// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// the architectures OptiQ knows: one folder each, listed here
#include "arch.h"

#include "deepseek41/arch.cpp"
#include "deepseek4/arch.cpp"
#include "phi3/arch.cpp"
#include "phimoe/arch.cpp"
#include "muse_glimmer/arch.cpp"
#include "mistral_large4/arch.cpp"
#include "minimax_m2/arch.cpp"
#include "minimax_m3/arch.cpp"
#include "mistral4/arch.cpp"
#include "laguna/arch.cpp"
#include "hy_v4_flash/arch.cpp"
#include "granite_moe/arch.cpp"
#include "glm4_moe/arch.cpp"
#include "glm5_next/arch.cpp"
#include "rwkv7_base/arch.cpp"
#include "rwkv7/arch.cpp"
#include "arwkv7/arch.cpp"
#include "gemma4/arch.cpp"
#include "inkling2/arch.cpp"
#include "lfm/arch.cpp"
#include "nemotron/arch.cpp"
#include "nemotron_h/arch.cpp"
#include "nemotron_h_moe/arch.cpp"
#include "nemochonk/arch.cpp"
#include "qwen3moe/arch.cpp"
#include "qwen3next/arch.cpp"
#include "qwen35/arch.cpp"
#include "qwen4exp/arch.cpp"

const std::vector<const optiq_arch *> & optiq_arch_all() {
    static const std::vector<const optiq_arch *> all = { &optiq_arch_deepseek41, &optiq_arch_deepseek4, &optiq_arch_glm5_next, &optiq_arch_glm4_moe, &optiq_arch_granite_moe, &optiq_arch_hy_v4_flash, &optiq_arch_laguna, &optiq_arch_mistral4, &optiq_arch_minimax_m3, &optiq_arch_minimax_m2, &optiq_arch_mistral_large4, &optiq_arch_muse_glimmer, &optiq_arch_phi3, &optiq_arch_phimoe, &optiq_arch_gemma4, &optiq_arch_rwkv7, &optiq_arch_arwkv7, &optiq_arch_inkling2, &optiq_arch_lfm, &optiq_arch_nemotron, &optiq_arch_nemotron_h, &optiq_arch_nemotron_h_moe, &optiq_arch_nemochonk, &optiq_arch_qwen35, &optiq_arch_qwen3next, &optiq_arch_qwen3moe, &optiq_arch_qwen4exp };
    return all;
}

const optiq_arch * optiq_arch_find(const std::string & name) {
    for (const optiq_arch * a : optiq_arch_all()) {
        for (const std::string & n : a->names) {
            if (n == name) {
                return a;
            }
        }
    }
    return nullptr;
}
