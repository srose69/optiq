#pragma once

// The K-quant family as the engine sees it: every block of 256 weights has sub-blocks of SB weights, a multiplier ls
// (and for the affine types a multiplier lm) per sub-block, an fp16 scale d (and dmin) per block and a code q per weight:
//
//     w_hat = d (ls - offs) (q - offq) - dmin lm
//
//   type   SB  q range  offq  ls range (offs)   lm range   dmin
//   Q2_K   16  0..3     0     0..15  (0)        0..15      yes
//   Q3_K   16  0..7     4     0..63  (32)       -          no
//   Q4_K   32  0..15    0     0..63  (0)        0..63      yes
//   Q5_K   32  0..31    0     0..63  (0)        0..63      yes
//   Q6_K   16  0..63    32    0..255 (128)      -          no
//
// oq_unpack / oq_pack convert one block of ggml (block_q2_K ... block_q6_K, bit for bit) to and from that form; the
// layouts follow dequantize_row_* of ggml-quants.c. d and dmin are the fp16 bit patterns.

#include <stdint.h>

#ifdef __CUDACC__
#define OQ_HD __host__ __device__
#else
#define OQ_HD
#endif

enum { OQ_Q2_K = 2, OQ_Q3_K = 3, OQ_Q4_K = 4, OQ_Q5_K = 5, OQ_Q6_K = 6, OQ_Q4_0 = 10, OQ_Q4_1 = 11, OQ_Q5_0 = 12, OQ_Q5_1 = 13, OQ_Q8_0 = 14 };

typedef struct {
    int type, SB, sbs, nsbb, nmax, offq, offs, lsmax, lmmax, has_min, blk_bytes;
    int qk;      // weights per block of the fp16 scale: 256 (K types), 32 (the legacy types)
    int nols;    // 1: no multipliers to move (the legacy types have one scale per block of 32 and nothing between scale and code)
} oq_fmt;

static inline oq_fmt oq_fmt_of(int type) {
    switch (type) {
        case OQ_Q2_K: return { OQ_Q2_K, 16, 4, 16, 3,  0, 0,   15, 15, 1, 84,  256, 0 };
        case OQ_Q3_K: return { OQ_Q3_K, 16, 4, 16, 7,  4, 32,  63, 0,  0, 110, 256, 0 };
        case OQ_Q5_K: return { OQ_Q5_K, 32, 5, 8,  31, 0, 0,   63, 63, 1, 176, 256, 0 };
        case OQ_Q6_K: return { OQ_Q6_K, 16, 4, 16, 63, 32, 128, 255, 0, 0, 210, 256, 0 };
        // w = d (q - offq) [- dmin lm with lm = 1] per block of 32: the multiplier ls is the constant 1
        case OQ_Q4_0: return { OQ_Q4_0, 32, 5, 1,  15, 8,  0,   1, 0, 0, 18,  32, 1 };
        case OQ_Q4_1: return { OQ_Q4_1, 32, 5, 1,  15, 0,  0,   1, 1, 1, 20,  32, 1 };
        case OQ_Q5_0: return { OQ_Q5_0, 32, 5, 1,  31, 16, 0,   1, 0, 0, 22,  32, 1 };
        case OQ_Q5_1: return { OQ_Q5_1, 32, 5, 1,  31, 0,  0,   1, 1, 1, 24,  32, 1 };
        case OQ_Q8_0: return { OQ_Q8_0, 32, 5, 1,  255, 128, 0, 1, 0, 0, 34,  32, 1 };      // the int8 code stored as q + 128
        default:      return { OQ_Q4_K, 32, 5, 8,  15, 0, 0,   63, 63, 1, 144, 256, 0 };
    }
}

// scales and mins of q4_K / q5_K (get_scale_min_k4)
OQ_HD static inline void oq_k4_unpack(const uint8_t * sc, uint8_t * ls, uint8_t * lm) {
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { ls[j] = sc[j] & 63; lm[j] = sc[j + 4] & 63; }
        else {
            ls[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            lm[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    }
}

OQ_HD static inline void oq_k4_pack(uint8_t * q, const uint8_t * ls, const uint8_t * lm) {
    for (int k = 0; k < 12; ++k) q[k] = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { q[j] = ls[j]; q[j + 4] = lm[j]; }
        else {
            q[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            q[j - 4] |= ((ls[j] >> 4) << 6);
            q[j - 0] |= ((lm[j] >> 4) << 6);
        }
    }
}

OQ_HD static inline uint16_t oq_u16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
OQ_HD static inline void oq_put16(uint8_t * p, uint16_t v) { p[0] = (uint8_t) (v & 0xFF); p[1] = (uint8_t) (v >> 8); }

OQ_HD static inline void oq_unpack(int type, const uint8_t * b, uint8_t * q, uint8_t * ls, uint8_t * lm, uint16_t * d, uint16_t * dm) {
    switch (type) {
        case OQ_Q4_0: case OQ_Q4_1: case OQ_Q5_0: case OQ_Q5_1: case OQ_Q8_0: {
            const bool has_m = type == OQ_Q4_1 || type == OQ_Q5_1;
            const bool five  = type == OQ_Q5_0 || type == OQ_Q5_1;
            *d = oq_u16(b);
            // ggml keeps m (the value of code 0); the engine's min is dmin with lm = 1 and w = d q - dmin lm, so dmin = -m
            *dm = has_m ? (uint16_t) (oq_u16(b + 2) ^ 0x8000) : 0;
            ls[0] = 1; lm[0] = has_m ? 1 : 0;
            if (type == OQ_Q8_0) {
                for (int e = 0; e < 32; ++e) q[e] = (uint8_t) ((int) (int8_t) b[2 + e] + 128);
                break;
            }
            const uint8_t * qh = b + 2 + (has_m ? 2 : 0);
            const uint8_t * qs = qh + (five ? 4 : 0);
            const uint32_t hb = five ? (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) | ((uint32_t) qh[3] << 24) : 0;
            for (int j = 0; j < 16; ++j) {
                q[j]      = (uint8_t) ((qs[j] & 0xF) | (five ? (((hb >> j) & 1) << 4) : 0));
                q[j + 16] = (uint8_t) ((qs[j] >> 4)  | (five ? (((hb >> (j + 16)) & 1) << 4) : 0));
            }
        } break;
        case OQ_Q2_K: {
            for (int j = 0; j < 16; ++j) { ls[j] = b[j] & 15; lm[j] = b[j] >> 4; }
            const uint8_t * qs = b + 16;
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                q[e] = (qs[32 * n + l] >> (2 * j)) & 3;
            }
            *d = oq_u16(b + 80); *dm = oq_u16(b + 82);
        } break;
        case OQ_Q3_K: {
            const uint8_t * hm = b, * qs = b + 32, * sc = b + 96;
            for (int i = 0; i < 16; ++i) {
                const int g = i / 4, k = i % 4;
                ls[i] = (uint8_t) (((sc[(g & 1) * 4 + k] >> (4 * (g >> 1))) & 0xF) | (((sc[8 + k] >> (2 * g)) & 3) << 4));
                lm[i] = 0;
            }
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                q[e] = (uint8_t) (((qs[32 * n + l] >> (2 * j)) & 3) | (((hm[l] >> (4 * n + j)) & 1) << 2));
            }
            *d = oq_u16(b + 108); *dm = 0;
        } break;
        case OQ_Q5_K: {
            oq_k4_unpack(b + 4, ls, lm);
            const uint8_t * qh = b + 16, * qs = b + 48;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                const uint8_t by = qs[32 * g + l];
                q[64 * g + l]      = (uint8_t) ((by & 0xF) | (((qh[l] >> (2 * g)) & 1) << 4));
                q[64 * g + 32 + l] = (uint8_t) ((by >> 4)  | (((qh[l] >> (2 * g + 1)) & 1) << 4));
            }
            *d = oq_u16(b); *dm = oq_u16(b + 2);
        } break;
        case OQ_Q6_K: {
            const uint8_t * ql = b, * qh = b + 128;
            for (int i = 0; i < 16; ++i) { ls[i] = (uint8_t) ((int) (int8_t) b[192 + i] + 128); lm[i] = 0; }
            for (int n = 0; n < 2; ++n) for (int l = 0; l < 32; ++l) {
                const uint8_t h = qh[32 * n + l];
                q[128 * n + l]      = (uint8_t) ((ql[64 * n + l] & 0xF)      | (((h >> 0) & 3) << 4));
                q[128 * n + 32 + l] = (uint8_t) ((ql[64 * n + 32 + l] & 0xF) | (((h >> 2) & 3) << 4));
                q[128 * n + 64 + l] = (uint8_t) ((ql[64 * n + l] >> 4)       | (((h >> 4) & 3) << 4));
                q[128 * n + 96 + l] = (uint8_t) ((ql[64 * n + 32 + l] >> 4)  | (((h >> 6) & 3) << 4));
            }
            *d = oq_u16(b + 208); *dm = 0;
        } break;
        default: {                                         // Q4_K
            oq_k4_unpack(b + 4, ls, lm);
            const uint8_t * qs = b + 16;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                q[64 * g + l]      = qs[32 * g + l] & 0xF;
                q[64 * g + 32 + l] = qs[32 * g + l] >> 4;
            }
            *d = oq_u16(b); *dm = oq_u16(b + 2);
        }
    }
}

OQ_HD static inline void oq_pack(int type, uint8_t * b, const uint8_t * q, const uint8_t * ls, const uint8_t * lm, uint16_t d, uint16_t dm) {
    switch (type) {
        case OQ_Q4_0: case OQ_Q4_1: case OQ_Q5_0: case OQ_Q5_1: case OQ_Q8_0: {
            const bool has_m = type == OQ_Q4_1 || type == OQ_Q5_1;
            const bool five  = type == OQ_Q5_0 || type == OQ_Q5_1;
            oq_put16(b, d);
            if (has_m) oq_put16(b + 2, (uint16_t) (dm ^ 0x8000));
            if (type == OQ_Q8_0) {
                for (int e = 0; e < 32; ++e) b[2 + e] = (uint8_t) (int8_t) ((int) q[e] - 128);
                break;
            }
            uint8_t * qh = b + 2 + (has_m ? 2 : 0);
            uint8_t * qs = qh + (five ? 4 : 0);
            uint32_t hb = 0;
            for (int j = 0; j < 16; ++j) {
                qs[j] = (uint8_t) ((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
                if (five) hb |= (uint32_t) ((q[j] >> 4) & 1) << j | (uint32_t) ((q[j + 16] >> 4) & 1) << (j + 16);
            }
            if (five) { qh[0] = hb & 0xFF; qh[1] = (hb >> 8) & 0xFF; qh[2] = (hb >> 16) & 0xFF; qh[3] = (hb >> 24) & 0xFF; }
        } break;
        case OQ_Q2_K: {
            for (int j = 0; j < 16; ++j) b[j] = (uint8_t) ((ls[j] & 15) | ((lm[j] & 15) << 4));
            uint8_t * qs = b + 16;
            for (int i = 0; i < 64; ++i) qs[i] = 0;
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                qs[32 * n + l] |= (uint8_t) ((q[e] & 3) << (2 * j));
            }
            oq_put16(b + 80, d); oq_put16(b + 82, dm);
        } break;
        case OQ_Q3_K: {
            uint8_t * hm = b, * qs = b + 32, * sc = b + 96;
            for (int i = 0; i < 32; ++i) hm[i] = 0;
            for (int i = 0; i < 64; ++i) qs[i] = 0;
            for (int i = 0; i < 12; ++i) sc[i] = 0;
            for (int i = 0; i < 16; ++i) {
                const int g = i / 4, k = i % 4;
                sc[(g & 1) * 4 + k] |= (uint8_t) ((ls[i] & 0xF) << (4 * (g >> 1)));
                sc[8 + k] |= (uint8_t) (((ls[i] >> 4) & 3) << (2 * g));
            }
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                qs[32 * n + l] |= (uint8_t) ((q[e] & 3) << (2 * j));
                hm[l] |= (uint8_t) (((q[e] >> 2) & 1) << (4 * n + j));
            }
            oq_put16(b + 108, d);
        } break;
        case OQ_Q5_K: {
            oq_k4_pack(b + 4, ls, lm);
            uint8_t * qh = b + 16, * qs = b + 48;
            for (int i = 0; i < 32; ++i) qh[i] = 0;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                const uint8_t a = q[64 * g + l], c = q[64 * g + 32 + l];
                qs[32 * g + l] = (uint8_t) ((a & 0xF) | ((c & 0xF) << 4));
                qh[l] |= (uint8_t) ((((a >> 4) & 1) << (2 * g)) | (((c >> 4) & 1) << (2 * g + 1)));
            }
            oq_put16(b, d); oq_put16(b + 2, dm);
        } break;
        case OQ_Q6_K: {
            uint8_t * ql = b, * qh = b + 128;
            for (int i = 0; i < 16; ++i) b[192 + i] = (uint8_t) (int8_t) ((int) ls[i] - 128);
            for (int n = 0; n < 2; ++n) for (int l = 0; l < 32; ++l) {
                const uint8_t a = q[128 * n + l], c = q[128 * n + 32 + l], e = q[128 * n + 64 + l], f = q[128 * n + 96 + l];
                ql[64 * n + l]      = (uint8_t) ((a & 0xF) | ((e & 0xF) << 4));
                ql[64 * n + 32 + l] = (uint8_t) ((c & 0xF) | ((f & 0xF) << 4));
                qh[32 * n + l] = (uint8_t) (((a >> 4) & 3) | (((c >> 4) & 3) << 2) | (((e >> 4) & 3) << 4) | (((f >> 4) & 3) << 6));
            }
            oq_put16(b + 208, d);
        } break;
        default: {                                         // Q4_K
            oq_k4_pack(b + 4, ls, lm);
            uint8_t * qs = b + 16;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l)
                qs[32 * g + l] = (uint8_t) ((q[64 * g + l] & 0xF) | (q[64 * g + 32 + l] << 4));
            oq_put16(b, d); oq_put16(b + 2, dm);
        }
    }
}
