#pragma once

#include "hix2_common.h"

__device__ __forceinline__ uint32_t hix2_decode_i3_pair(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t n = hix2_v_perm_u32(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                           ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return hix2_v_perm_u32(n, p, s_sel);
}

__device__ __forceinline__ uint32_t hix2_decode_i3_pair_sym(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t sign_xor = ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    return p ^ sign_xor;
}

__device__ __forceinline__ void hix2_decode8_i3(
    const uint32_t w,
    const uint32_t s16,
    const bool sym,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    uint32_t (&d)[8]) {
    if (sym) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hix2_decode_i3_pair_sym(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hix2_decode_i3_pair(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi, neg_lo, neg_hi);
        }
    }
}

__device__ __forceinline__ float hix2_dot8_decoded(
    const uint32_t (&d)[8],
    const uint4 xa,
    const uint4 xb,
    float acc) {
    acc = hix2_dot2_u32(d[0], xa.x, acc);
    acc = hix2_dot2_u32(d[1], xa.y, acc);
    acc = hix2_dot2_u32(d[2], xa.z, acc);
    acc = hix2_dot2_u32(d[3], xa.w, acc);
    acc = hix2_dot2_u32(d[4], xb.x, acc);
    acc = hix2_dot2_u32(d[5], xb.y, acc);
    acc = hix2_dot2_u32(d[6], xb.z, acc);
    acc = hix2_dot2_u32(d[7], xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hix2_dot8_i3_perm(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    float acc) {
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi), xa.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi), xa.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi), xa.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi), xa.w, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi), xb.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 20, s16 >> 10, pos_lo, pos_hi, neg_lo, neg_hi), xb.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 24, s16 >> 12, pos_lo, pos_hi, neg_lo, neg_hi), xb.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 28, s16 >> 14, pos_lo, pos_hi, neg_lo, neg_hi), xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hix2_dot8_i3_perm_sym(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    float acc) {
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w, s16, pos_lo, pos_hi), xa.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 4, s16 >> 2, pos_lo, pos_hi), xa.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 8, s16 >> 4, pos_lo, pos_hi), xa.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 12, s16 >> 6, pos_lo, pos_hi), xa.w, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 16, s16 >> 8, pos_lo, pos_hi), xb.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 20, s16 >> 10, pos_lo, pos_hi), xb.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 24, s16 >> 12, pos_lo, pos_hi), xb.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 28, s16 >> 14, pos_lo, pos_hi), xb.w, acc);
    return acc;
}
