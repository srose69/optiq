// checks optiq-fmt.h against ggml: for every K type, quantize random rows with ggml, unpack and pack again (the bytes must
// come back unchanged) and rebuild the weights from the unpacked fields with the engine's formula (they must equal
// ggml's dequantization)
#include "ggml.h"
#include "optiq-fmt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float h2f(uint16_t h) { return ggml_fp16_to_fp32((ggml_fp16_t) h); }

int main() {
    const int n = 2048, R = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) R * n);
    for (auto & v : x) { const float g = nd(rng); v = g * (std::fabs(g) > 2.5f ? 6.f : 1.f); }     // some outliers
    int bad = 0;
    const struct { ggml_type g; int oq; const char * name; } T[] = {
        { GGML_TYPE_Q2_K, OQ_Q2_K, "q2_K" }, { GGML_TYPE_Q3_K, OQ_Q3_K, "q3_K" }, { GGML_TYPE_Q4_K, OQ_Q4_K, "q4_K" },
        { GGML_TYPE_Q5_K, OQ_Q5_K, "q5_K" }, { GGML_TYPE_Q6_K, OQ_Q6_K, "q6_K" },
        { GGML_TYPE_Q4_0, OQ_Q4_0, "q4_0" }, { GGML_TYPE_Q4_1, OQ_Q4_1, "q4_1" }, { GGML_TYPE_Q5_0, OQ_Q5_0, "q5_0" },
        { GGML_TYPE_Q5_1, OQ_Q5_1, "q5_1" }, { GGML_TYPE_Q8_0, OQ_Q8_0, "q8_0" } };
    for (const auto & t : T) {
        const oq_fmt F = oq_fmt_of(t.oq);
        ggml_quantize_init(t.g);
        const size_t rs = ggml_row_size(t.g, n);
        if ((int) (rs / (n / F.qk)) != F.blk_bytes) { printf("%s: block bytes %d, ggml %zu\n", t.name, F.blk_bytes, rs / (n / F.qk)); ++bad; continue; }
        std::vector<uint8_t> q(rs * R), q2(rs * R);
        ggml_quantize_chunk(t.g, x.data(), q.data(), 0, R, n, nullptr);
        std::vector<float> ref((size_t) R * n);
        ggml_get_type_traits(t.g)->to_float(q.data(), ref.data(), (int64_t) R * n);
        size_t mism = 0;
        double worst = 0;
        const int64_t nblk = (int64_t) R * n / F.qk;
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t cq[256], ls[16], lm[16];
            uint16_t d, dm;
            oq_unpack(F.type, q.data() + b * F.blk_bytes, cq, ls, lm, &d, &dm);
            oq_pack(F.type, q2.data() + b * F.blk_bytes, cq, ls, lm, d, dm);
            for (int i = 0; i < F.blk_bytes; ++i) mism += q[b * F.blk_bytes + i] != q2[b * F.blk_bytes + i];
            for (int e = 0; e < F.qk; ++e) {
                const int j = e >> F.sbs;
                const float w = h2f(d) * (float) ((int) ls[j] - F.offs) * (float) ((int) cq[e] - F.offq) - h2f(dm) * (float) lm[j];
                const float r = ref[b * F.qk + e];
                worst = std::fmax(worst, std::fabs(w - r) / (std::fabs(r) + 1e-6));
                if (cq[e] > F.nmax || ls[j] > F.lsmax || (F.has_min && lm[j] > F.lmmax)) ++mism;
            }
        }
        printf("%s: %lld blocks, bytes differing after unpack/pack %zu, largest relative error of the rebuilt weights %.2e  %s\n",
               t.name, (long long) nblk, mism, worst, (mism == 0 && worst < 1e-5) ? "ok" : "BAD");
        bad += !(mism == 0 && worst < 1e-5);
    }
    return bad ? 1 : 0;
}
