// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Shared rotated KV-cache (HI2-KV / HI4-KV) helpers for GQA/MQA
// attention readers (Muse-Glimmer-1.5, LFM3, Qwen4 QSA).
// Mirrors kernels/hip/common/hix2_kir_rkv_gqa.h for Apple Silicon SIMD32 / Metal 3.2 & 4.0.
// Supports all 5 modes: hi2-8b, hi2-6b, hi2-5b (K6/V4), hi2-4b, hi4-kv (exact Q8xK4).
#pragma once

#include "hix2_metal_rkv.h"

namespace hix2_metal {

constant constexpr float kRkvGqaLn2 = 0.6931471805599453f;
constant constexpr uint32_t kRkvGqaPfBC = 16u;
constant constexpr uint32_t kRkvGqaPfRows = 32u;

static inline uint32_t rkv_gqa_pack_h2(float a, float b) {
    return as_type<uint32_t>(half2(half(a), half(b)));
}

static inline uint32_t rkv_gqa_pack_i8x4(int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    return (uint32_t(k0) & 0xFFu) |
           ((uint32_t(k1) & 0xFFu) << 8) |
           ((uint32_t(k2) & 0xFFu) << 16) |
           ((uint32_t(k3) & 0xFFu) << 24);
}

static inline uint32_t rkv_gqa_pack_i8x4_from_f(float a, float b, float c, float d, float inv) {
    const int32_t q0 = metal::clamp(int32_t(metal::rint(a * inv)), -127, 127);
    const int32_t q1 = metal::clamp(int32_t(metal::rint(b * inv)), -127, 127);
    const int32_t q2 = metal::clamp(int32_t(metal::rint(c * inv)), -127, 127);
    const int32_t q3 = metal::clamp(int32_t(metal::rint(d * inv)), -127, 127);
    return rkv_gqa_pack_i8x4(q0, q1, q2, q3);
}

static inline float rkv_gqa_group8_absmax_f32(float v0, float v1, float v2, float v3) {
    float am = metal::max(metal::max(metal::abs(v0), metal::abs(v1)),
                          metal::max(metal::abs(v2), metal::abs(v3)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(1u)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(2u)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(4u)));
    return am;
}

static inline bool rkv_gqa_valid_mode(uint32_t kv_mode) {
    return kv_mode == kRkvModeHi2_8b ||
           kv_mode == kRkvModeHi2_6b ||
           kv_mode == kRkvModeHi2_5b ||
           kv_mode == kRkvModeHi2_4b ||
           kv_mode == kRkvModeHi4Kv;
}

static inline uint32_t rkv_gqa_k_mode(uint32_t kv_mode) {
    return (kv_mode == kRkvModeHi2_5b) ? kRkvModeHi2_6b : kv_mode;
}

static inline uint32_t rkv_gqa_v_mode(uint32_t kv_mode) {
    return (kv_mode == kRkvModeHi2_5b) ? kRkvModeHi2_4b : kv_mode;
}

template <uint32_t Bits, uint32_t Dim>
static inline constexpr uint32_t rkv_gqa_rec_bytes() {
    constexpr uint32_t n_groups = Dim >> 5;
    if constexpr (Bits == 8u) return Dim + 2u * n_groups;
    else if constexpr (Bits == 6u) return (Dim >> 1) + (Dim >> 2) + 2u * n_groups;
    else if constexpr (Bits == 5u) return (Dim >> 1) + (Dim >> 3) + 2u * n_groups;
    else return (Dim >> 1) + 2u * n_groups;
}

template <uint32_t HeadDim>
static inline uint64_t rkv_gqa_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * HeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

// Bit-identical FWHT-32 for 4 contiguous elements/lane (8 lanes/group, 3 shuffles).
static inline void rkv_fwht32_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t lane) {
    const float a0 = x0 + x1, a1 = x0 - x1;
    const float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3;
    x2 = a0 - a2; x3 = a1 - a3;

    float p0 = metal::simd_shuffle_xor(x0, ushort(1u));
    float p1 = metal::simd_shuffle_xor(x1, ushort(1u));
    float p2 = metal::simd_shuffle_xor(x2, ushort(1u));
    float p3 = metal::simd_shuffle_xor(x3, ushort(1u));
    const bool s4 = (lane & 1u) != 0u;
    x0 = s4 ? (p0 - x0) : (x0 + p0); x1 = s4 ? (p1 - x1) : (x1 + p1);
    x2 = s4 ? (p2 - x2) : (x2 + p2); x3 = s4 ? (p3 - x3) : (x3 + p3);

    p0 = metal::simd_shuffle_xor(x0, ushort(2u));
    p1 = metal::simd_shuffle_xor(x1, ushort(2u));
    p2 = metal::simd_shuffle_xor(x2, ushort(2u));
    p3 = metal::simd_shuffle_xor(x3, ushort(2u));
    const bool s8 = (lane & 2u) != 0u;
    x0 = s8 ? (p0 - x0) : (x0 + p0); x1 = s8 ? (p1 - x1) : (x1 + p1);
    x2 = s8 ? (p2 - x2) : (x2 + p2); x3 = s8 ? (p3 - x3) : (x3 + p3);

    p0 = metal::simd_shuffle_xor(x0, ushort(4u));
    p1 = metal::simd_shuffle_xor(x1, ushort(4u));
    p2 = metal::simd_shuffle_xor(x2, ushort(4u));
    p3 = metal::simd_shuffle_xor(x3, ushort(4u));
    const bool s16 = (lane & 4u) != 0u;
    x0 = (s16 ? (p0 - x0) : (x0 + p0)) * kRkvInvSqrt32;
    x1 = (s16 ? (p1 - x1) : (x1 + p1)) * kRkvInvSqrt32;
    x2 = (s16 ? (p2 - x2) : (x2 + p2)) * kRkvInvSqrt32;
    x3 = (s16 ? (p3 - x3) : (x3 + p3)) * kRkvInvSqrt32;
}

static inline void rkv_flip_signs_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    const uint32_t w = rkv_sign_word(g) >> ((lane & 7u) * 4u);
    x0 = as_type<float>(as_type<uint32_t>(x0) ^ (((w >> 0) & 1u) << 31));
    x1 = as_type<float>(as_type<uint32_t>(x1) ^ (((w >> 1) & 1u) << 31));
    x2 = as_type<float>(as_type<uint32_t>(x2) ^ (((w >> 2) & 1u) << 31));
    x3 = as_type<float>(as_type<uint32_t>(x3) ^ (((w >> 3) & 1u) << 31));
}

static inline void rkv_fwht32_fwd_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
}

static inline void rkv_fwht32_inv_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_decode_x4_i8_tg(
    threadgroup const uint8_t* rec, uint32_t g, uint32_t t,
    thread uint32_t& out_i8x4, thread float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<threadgroup const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<threadgroup const uint16_t*>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<threadgroup const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<threadgroup const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (int32_t(u0) - 64) : int32_t(u0);
        q1 = (u1 >= 32u) ? (int32_t(u1) - 64) : int32_t(u1);
        q2 = (u2 >= 32u) ? (int32_t(u2) - 64) : int32_t(u2);
        q3 = (u3 >= 32u) ? (int32_t(u3) - 64) : int32_t(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<threadgroup const uint32_t*>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (int32_t(u0) - 32) : int32_t(u0);
        q1 = (u1 >= 16u) ? (int32_t(u1) - 32) : int32_t(u1);
        q2 = (u2 >= 16u) ? (int32_t(u2) - 32) : int32_t(u2);
        q3 = (u3 >= 16u) ? (int32_t(u3) - 32) : int32_t(u3);
    } else {
        q0 = (u0 >= 8u) ? (int32_t(u0) - 16) : int32_t(u0);
        q1 = (u1 >= 8u) ? (int32_t(u1) - 16) : int32_t(u1);
        q2 = (u2 >= 8u) ? (int32_t(u2) - 16) : int32_t(u2);
        q3 = (u3 >= 8u) ? (int32_t(u3) - 16) : int32_t(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<threadgroup const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_decode_x4_i8_dev(
    device const uint8_t* rec, uint32_t g, uint32_t t,
    thread uint32_t& out_i8x4, thread float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<device const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<device const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<device const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (int32_t(u0) - 64) : int32_t(u0);
        q1 = (u1 >= 32u) ? (int32_t(u1) - 64) : int32_t(u1);
        q2 = (u2 >= 32u) ? (int32_t(u2) - 64) : int32_t(u2);
        q3 = (u3 >= 32u) ? (int32_t(u3) - 64) : int32_t(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<device const uint32_t*>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (int32_t(u0) - 32) : int32_t(u0);
        q1 = (u1 >= 16u) ? (int32_t(u1) - 32) : int32_t(u1);
        q2 = (u2 >= 16u) ? (int32_t(u2) - 32) : int32_t(u2);
        q3 = (u3 >= 16u) ? (int32_t(u3) - 32) : int32_t(u3);
    } else {
        q0 = (u0 >= 8u) ? (int32_t(u0) - 16) : int32_t(u0);
        q1 = (u1 >= 8u) ? (int32_t(u1) - 16) : int32_t(u1);
        q2 = (u2 >= 8u) ? (int32_t(u2) - 16) : int32_t(u2);
        q3 = (u3 >= 8u) ? (int32_t(u3) - 16) : int32_t(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits>
static inline uint2 rkv_i8x4_to_h2_pair(uint32_t kw, float sc) {
    constexpr float kBias = (Bits == 8u) ? 0.0f : 0.5f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = kBias - 128.0f;
    const float v0 = (float(kwu & 0xFFu) + b_off) * sc;
    const float v1 = (float((kwu >> 8) & 0xFFu) + b_off) * sc;
    const float v2 = (float((kwu >> 16) & 0xFFu) + b_off) * sc;
    const float v3 = (float(kwu >> 24) + b_off) * sc;
    return uint2(rkv_gqa_pack_h2(v0, v1), rkv_gqa_pack_h2(v2, v3));
}

template <uint32_t Bits>
static inline float4 rkv_i8x4_to_f4(uint32_t kw, float sc) {
    constexpr float kBias = (Bits == 8u) ? 0.0f : 0.5f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = kBias - 128.0f;
    return float4(
        (float(kwu & 0xFFu) + b_off) * sc,
        (float((kwu >> 8) & 0xFFu) + b_off) * sc,
        (float((kwu >> 16) & 0xFFu) + b_off) * sc,
        (float(kwu >> 24) + b_off) * sc);
}

static inline float4 rkv_unpack_u2_f4(uint2 v) {
    float f0, f1, f2, f3;
    hix2_unpack_h2_word(v.x, f0, f1);
    hix2_unpack_h2_word(v.y, f2, f3);
    return float4(f0, f1, f2, f3);
}

// Pure predicate for self-verifying S4+W32 exact-FP16 side-slot tags (tag == kp + 1u).
static inline bool rkv_prot_slot(
    uint32_t kp,
    device const uint32_t* tags_kh,
    uint32_t sink_rows,
    uint32_t win_cap,
    thread uint32_t& out_slot) {
    if (tags_kh == nullptr) return false;
    const uint32_t want = kp + 1u;
    if (kp < sink_rows) {
        if (tags_kh[kp] == want) {
            out_slot = kp;
            return true;
        }
        return false;
    }
    if (win_cap > 0u) {
        const uint32_t slot = sink_rows + (kp % win_cap);
        if (tags_kh[slot] == want) {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

template <uint32_t Bits, uint32_t Dim>
static inline float rkv_gqa_dot_k_rec_tg(
    threadgroup const uint8_t* k_rec, uint32_t g, uint32_t tl,
    uint2 qp, uint32_t q_i8, float q_sc, float q_bias, bool use_hi4) {
    uint32_t kw = 0u;
    float ksc = 0.0f;
    rkv_decode_x4_i8_tg<Bits, Dim>(k_rec, g, tl, kw, ksc);
    if (use_hi4) {
        const int32_t gd = hix2_dot_i8x4_s16(q_i8, kw, 0);
        return ksc * metal::fma(q_sc, float(gd), q_bias);
    }
    const uint2 kh2 = rkv_i8x4_to_h2_pair<Bits>(kw, ksc);
    float dot = 0.0f;
    dot = hix2_dot2_u32(qp.x, kh2.x, dot);
    return hix2_dot2_u32(qp.y, kh2.y, dot);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_gqa_acc_v_rec_tg(
    threadgroup const uint8_t* v_rec, uint32_t g, uint32_t tl,
    float w, bool use_hi4, thread float (&acc)[4], thread float& zp_acc) {
    uint32_t vw = 0u;
    float vsc = 0.0f;
    rkv_decode_x4_i8_tg<Bits, Dim>(v_rec, g, tl, vw, vsc);
    if (use_hi4) {
        const float w_sc = w * vsc;
        zp_acc = metal::fma(w_sc, -127.5f, zp_acc);
        const uint32_t vwu = vw ^ 0x80808080u;
        acc[0] = metal::fma(w_sc, float(vwu & 0xFFu), acc[0]);
        acc[1] = metal::fma(w_sc, float((vwu >> 8) & 0xFFu), acc[1]);
        acc[2] = metal::fma(w_sc, float((vwu >> 16) & 0xFFu), acc[2]);
        acc[3] = metal::fma(w_sc, float(vwu >> 24), acc[3]);
    } else {
        const float4 vf = rkv_i8x4_to_f4<Bits>(vw, vsc);
        acc[0] = metal::fma(w, vf.x, acc[0]);
        acc[1] = metal::fma(w, vf.y, acc[1]);
        acc[2] = metal::fma(w, vf.z, acc[2]);
        acc[3] = metal::fma(w, vf.w, acc[3]);
    }
}

template <uint32_t KBits, uint32_t VBits, uint32_t Dim>
static inline float rkv_gqa_prot_or_fallback_b4(
    bool hit_prot,
    uint32_t pslot,
    device const uint16_t* side_k,
    device const uint16_t* side_v,
    device const uint8_t* k_rec_fb,
    device const uint8_t* v_rec_fb,
    uint32_t qp_u0,
    uint32_t qp_u1,
    thread const float (&qf)[4],
    uint32_t g,
    uint32_t tl,
    uint32_t lane,
    float attn_scale_l2,
    thread float (&vf_out)[4]) {
    if (hit_prot) {
        const uint64_t soff = uint64_t(pslot) * Dim + lane * 4u;
        const uint2 kp2 = *reinterpret_cast<device const uint2*>(side_k + soff);
        const uint2 vp2 = *reinterpret_cast<device const uint2*>(side_v + soff);
        float dot = 0.0f;
        dot = hix2_dot2_u32(qp_u0, kp2.x, dot);
        dot = hix2_dot2_u32(qp_u1, kp2.y, dot);
        const float4 vf = rkv_unpack_u2_f4(vp2);
        vf_out[0] = vf.x; vf_out[1] = vf.y; vf_out[2] = vf.z; vf_out[3] = vf.w;
        return rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
    }
    uint32_t kw = 0u, vw = 0u;
    float ksc = 0.0f, vsc = 0.0f;
    rkv_decode_x4_i8_dev<KBits, Dim>(k_rec_fb, g, tl, kw, ksc);
    rkv_decode_x4_i8_dev<VBits, Dim>(v_rec_fb, g, tl, vw, vsc);
    const uint2 kh2 = rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
    float qr0 = qf[0], qr1 = qf[1], qr2 = qf[2], qr3 = qf[3];
    rkv_fwht32_fwd_b4(qr0, qr1, qr2, qr3, g, lane);
    float dot = 0.0f;
    dot = hix2_dot2_u32(rkv_gqa_pack_h2(qr0, qr1), kh2.x, dot);
    dot = hix2_dot2_u32(rkv_gqa_pack_h2(qr2, qr3), kh2.y, dot);
    const float4 vf = rkv_i8x4_to_f4<VBits>(vw, vsc);
    vf_out[0] = vf.x; vf_out[1] = vf.y; vf_out[2] = vf.z; vf_out[3] = vf.w;
    rkv_fwht32_inv_b4(vf_out[0], vf_out[1], vf_out[2], vf_out[3], g, lane);
    return rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
}

static inline float rkv_gqa_online_softmax_step(
    float sc_l2,
    thread float& m_l2,
    thread float& l_sum,
    thread float (&acc)[4],
    thread float& zp_acc,
    bool use_hi4) {
    if (sc_l2 > m_l2) {
        const float alpha = (m_l2 > -1.0e29f) ? metal::exp2(m_l2 - sc_l2) : 0.0f;
        l_sum *= alpha;
        acc[0] *= alpha; acc[1] *= alpha; acc[2] *= alpha; acc[3] *= alpha;
        if (use_hi4) zp_acc *= alpha;
        m_l2 = sc_l2;
        return 1.0f;
    }
    return metal::exp2(sc_l2 - m_l2);
}

// Cooperative D=128 split-KV attention core (shared by Muse-Glimmer-1.5 and LFM3).
// - Glimmer: QPerCta=8 (256t, 1 key/wave load)
// - LFM3:    QPerCta=4 (128t, 2 keys/wave load)
// Both write exact (m_nat, l_sum, acc[128]) partials matching *_attn_combine_f16,
// and LFM3 also supports direct_out = (n_splits == 1 && partial_va == 0) with sigmoid(gate).
template <uint32_t KBits, uint32_t VBits, bool UseHi4, uint32_t QPerCta, uint32_t TileK>
struct RkvGqaD128Lds {
    enum : uint32_t {
        kKBytes = rkv_gqa_rec_bytes<KBits, 128u>(),
        kVBytes = rkv_gqa_rec_bytes<VBits, 128u>(),
        kKStride = (kKBytes + 15u) & ~15u,
        kVStride = (kVBytes + 15u) & ~15u,
    };
    uint8_t s_k[2][TileK][kKStride];
    uint8_t s_v[2][TileK][kVStride];
};

// Generic cooperative D=128 tiled prefill (BR=32/gqa, BC=32, 128t = 4 Wave32s).
// Shared by Muse-Glimmer-1.5 and LFM3 — uses vectorized FP32 FMA over rotated KV
// (avoids Apple Silicon's slow i8 dot while staying bit-faithful to quantized KV).
template <uint32_t KBits, uint32_t VBits, bool IsSplit>
struct RkvGqaPfD128Lds {
    float s_k[kRkvGqaPfBC][132];
    float s_v[kRkvGqaPfBC][132];
};

template <uint32_t KBits, uint32_t VBits, bool IsSplit, typename ResolveKvFn, typename StoreOutFn>
static inline void rkv_gqa_prefill_d128_impl(
    device const uint16_t* q_base,
    uint32_t t0,
    uint32_t m_tokens,
    uint32_t n_q,
    uint32_t kv_h,
    uint32_t gqa,
    uint32_t pos_start,
    uint32_t window,
    uint32_t sp,
    uint32_t num_splits,
    float attn_scale_l2,
    uint32_t tid,
    threadgroup RkvGqaPfD128Lds<KBits, VBits, IsSplit>& lds,
    ResolveKvFn resolve_kv_fn,
    StoreOutFn store_out_fn) {
    if (gqa == 0u || gqa > 16u || t0 >= m_tokens) return;
    const uint32_t chunk_br = kRkvGqaPfRows / gqa;
    const uint32_t ntok = (m_tokens - t0 < chunk_br) ? (m_tokens - t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t tl = lane & 7u;

    // Each wave handles 1 active row at a time; iterate waves across active_rows (stride 4).
    const uint32_t p_first = pos_start + t0;
    const uint32_t lo_all = (window > 0u && p_first >= window) ? (p_first - window + 1u) : 0u;
    const uint32_t hi_all = pos_start + t0 + ntok;
    const uint32_t n_tiles = (hi_all > lo_all) ? ((hi_all - lo_all + kRkvGqaPfBC - 1u) / kRkvGqaPfBC) : 0u;
    const uint32_t tile_lo = IsSplit ? uint32_t((uint64_t(sp) * n_tiles) / num_splits) : 0u;
    const uint32_t tile_hi = IsSplit ? uint32_t((uint64_t(sp + 1u) * n_tiles) / num_splits) : n_tiles;

    // Max 8 rows per wave (active_rows <= 32, 4 waves).
    float q_rot[8][4];
    float m_r[8];
    float l_r[8];
    float o_acc[8][4];
    const uint32_t n_iters = (active_rows + 3u) >> 2;
    for (uint32_t ri = 0u; ri < n_iters; ++ri) {
        const uint32_t rr = ri * 4u + wave;
        m_r[ri] = -INFINITY;
        l_r[ri] = 0.0f;
        o_acc[ri][0] = 0.0f; o_acc[ri][1] = 0.0f; o_acc[ri][2] = 0.0f; o_acc[ri][3] = 0.0f;
        if (rr < active_rows) {
            const uint32_t tq = rr / gqa;
            const uint32_t qg = rr - tq * gqa;
            const uint32_t q_h = kv_h * gqa + qg;
            const uint2 qv2 = *reinterpret_cast<device const uint2*>(
                q_base + (uint64_t(t0 + tq) * n_q + q_h) * 128u + lane * 4u);
            const float4 qf = rkv_unpack_u2_f4(qv2);
            q_rot[ri][0] = qf.x; q_rot[ri][1] = qf.y; q_rot[ri][2] = qf.z; q_rot[ri][3] = qf.w;
            rkv_fwht32_fwd_b4(q_rot[ri][0], q_rot[ri][1], q_rot[ri][2], q_rot[ri][3], g, lane);
        } else {
            q_rot[ri][0] = 0.0f; q_rot[ri][1] = 0.0f; q_rot[ri][2] = 0.0f; q_rot[ri][3] = 0.0f;
        }
    }

    for (uint32_t ti = tile_lo; ti < tile_hi; ++ti) {
        const uint32_t n0 = lo_all + ti * kRkvGqaPfBC;
        const uint32_t rem = hi_all - n0;
        const uint32_t tile_n = (rem < kRkvGqaPfBC) ? rem : kRkvGqaPfBC;

        // Cooperative load+dequant of up to 32 K/V records (128 threads -> 8 keys per loop? 4 waves -> 8 keys/wave, 32 lanes = 4 elems/lane).
        for (uint32_t key = wave; key < tile_n; key += 4u) {
            device const uint8_t* k_rec = nullptr;
            device const uint8_t* v_rec = nullptr;
            resolve_kv_fn(n0 + key, k_rec, v_rec);
            uint32_t kw = 0u, vw = 0u;
            float ksc = 0.0f, vsc = 0.0f;
            rkv_decode_x4_i8_dev<KBits, 128u>(k_rec, g, tl, kw, ksc);
            rkv_decode_x4_i8_dev<VBits, 128u>(v_rec, g, tl, vw, vsc);
            const float4 kf = rkv_i8x4_to_f4<KBits>(kw, ksc);
            const float4 vf = rkv_i8x4_to_f4<VBits>(vw, vsc);
            const uint32_t base_d = lane * 4u;
            lds.s_k[key][base_d + 0u] = kf.x;
            lds.s_k[key][base_d + 1u] = kf.y;
            lds.s_k[key][base_d + 2u] = kf.z;
            lds.s_k[key][base_d + 3u] = kf.w;
            lds.s_v[key][base_d + 0u] = vf.x;
            lds.s_v[key][base_d + 1u] = vf.y;
            lds.s_v[key][base_d + 2u] = vf.z;
            lds.s_v[key][base_d + 3u] = vf.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t ri = 0u; ri < n_iters; ++ri) {
            const uint32_t rr = ri * 4u + wave;
            if (rr >= active_rows) continue;
            const uint32_t tq = rr / gqa;
            const uint32_t pos_tq = pos_start + t0 + tq;
            const float q0 = q_rot[ri][0], q1 = q_rot[ri][1], q2 = q_rot[ri][2], q3 = q_rot[ri][3];
            float m_cur = m_r[ri];
            float l_cur = l_r[ri];
            float a0 = o_acc[ri][0], a1 = o_acc[ri][1], a2 = o_acc[ri][2], a3 = o_acc[ri][3];
            const uint32_t base_d = lane * 4u;

            for (uint32_t key = 0u; key < tile_n; ++key) {
                const uint32_t kp = n0 + key;
                if (kp > pos_tq) break;
                if (window != 0u && kp + window <= pos_tq) continue;
                const float4 kv = *reinterpret_cast<threadgroup const float4*>(&lds.s_k[key][base_d]);
                const float dot = metal::fma(q0, kv.x, metal::fma(q1, kv.y, metal::fma(q2, kv.z, q3 * kv.w)));
                const float sc_l2 = rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
                float w;
                if (sc_l2 > m_cur) {
                    const float alpha = (m_cur == -INFINITY) ? 0.0f : metal::exp2(m_cur - sc_l2);
                    l_cur *= alpha;
                    a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
                    m_cur = sc_l2;
                    w = 1.0f;
                } else {
                    w = metal::exp2(sc_l2 - m_cur);
                }
                l_cur += w;
                const float4 vv = *reinterpret_cast<threadgroup const float4*>(&lds.s_v[key][base_d]);
                a0 = metal::fma(w, vv.x, a0);
                a1 = metal::fma(w, vv.y, a1);
                a2 = metal::fma(w, vv.z, a2);
                a3 = metal::fma(w, vv.w, a3);
            }
            m_r[ri] = m_cur;
            l_r[ri] = l_cur;
            o_acc[ri][0] = a0; o_acc[ri][1] = a1; o_acc[ri][2] = a2; o_acc[ri][3] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t ri = 0u; ri < n_iters; ++ri) {
        const uint32_t rr = ri * 4u + wave;
        if (rr >= active_rows) continue;
        rkv_fwht32_inv_b4(o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3], g, lane);
        const uint32_t tq = rr / gqa;
        const uint32_t qg = rr - tq * gqa;
        store_out_fn(t0 + tq, kv_h * gqa + qg, lane, m_r[ri], l_r[ri], o_acc[ri]);
    }
}

} // namespace hix2_metal
