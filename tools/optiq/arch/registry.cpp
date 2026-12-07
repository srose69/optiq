// the architectures OptiQ knows: one folder each, listed here
#include "arch.h"

#include "gemma4/arch.cpp"
#include "inkling2/arch.cpp"
#include "lfm/arch.cpp"
#include "nemotron_h/arch.cpp"
#include "qwen35/arch.cpp"
#include "qwen4exp/arch.cpp"

const optiq_arch * optiq_arch_find(const std::string & name) {
    const optiq_arch * all[] = { &optiq_arch_gemma4, &optiq_arch_inkling2, &optiq_arch_lfm, &optiq_arch_nemotron_h, &optiq_arch_qwen35, &optiq_arch_qwen4exp };
    for (const optiq_arch * a : all) {
        for (const std::string & n : a->names) {
            if (n == name) {
                return a;
            }
        }
    }
    return nullptr;
}
