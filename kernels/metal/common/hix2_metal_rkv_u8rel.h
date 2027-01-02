#pragma once
// HIX2-KIR-METAL: Next-Gen HI2-KV g16 + linear u8rel microscale primitives (`hi2-8b+`, `hi2-6b+`).
// Bit-identical mirror of kernels/hip/common/hix2_kir_rkv_u8rel.h for Apple Silicon SIMD32 / Metal 3.2 & 4.0.

#include "hix2_metal_rkv.h"

namespace hix2_metal {

constant constexpr float kRkvInvSqrt16 = 0.25f;
constant constexpr uint32_t kRkv6bU8RelChunkBytes = 26u;
constant constexpr uint32_t kRkvModeHi2_8bU8Rel = 10u;
constant constexpr uint32_t kRkvModeHi2_6bU8Rel = 11u;

// Strictly monotonic relative IEEE-754 uE4M4 in [0, 1.0]:
//   0x00 -> 0.0f, 0x01 -> 2^-15 * (1 + 1/16) = 3.24e-5, 0xF0 -> 1.0f.
// Bit-identical mirror of kernels/hip/common/hix2_kir_rkv_u8rel.h.
static inline uint32_t rkv_ue4m4_encode_ceil(float sf, float inv_head) {
    if (!(sf > 0.0f) || !(inv_head > 0.0f)) return 0u;
    const float rel = sf * inv_head;
    const uint32_t bits = as_type<uint32_t>(rel);
    const int be = int((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (be < 112) return 1u;
    if (be >= 127) return 0xF0u;
    int e4 = be - 112;
    uint32_t m4 = (mant + 0x7FFFFu) >> 19;
    if (m4 >= 16u) { e4 += 1; m4 = 0u; }
    const uint32_t u = uint32_t((e4 << 4) | m4);
    return (u < 1u) ? 1u : ((u > 0xF0u) ? 0xF0u : u);
}

static inline float rkv_ue4m4_decode(uint32_t u) {
    return (u == 0u) ? 0.0f : as_type<float>(((112u + (u >> 4)) << 23) | ((u & 15u) << 19));
}

static inline float rkv_halfwave_max_f32(float v) {
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(1u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(2u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(4u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(8u)));
    return v;
}

static inline float rkv_fwht16_butterfly(float x, uint32_t lane) {
    float p = metal::simd_shuffle_xor(x, ushort(1u));
    x = ((lane & 1u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(2u));
    x = ((lane & 2u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(4u));
    x = ((lane & 4u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(8u));
    x = ((lane & 8u) != 0u) ? (p - x) : (x + p);
    return x * kRkvInvSqrt16;
}

static inline float rkv_fwht16_fwd(float x, uint32_t lane, uint32_t chunk_idx) {
    return rkv_fwht16_butterfly(rkv_flip_sign(x, rkv_sign_word(chunk_idx), lane), lane);
}

static inline float rkv_fwht16_inv(float y, uint32_t lane, uint32_t chunk_idx) {
    return rkv_flip_sign(rkv_fwht16_butterfly(y, lane), rkv_sign_word(chunk_idx), lane);
}

static inline uint32_t rkv_u8rel_mode_bits(uint32_t kv_mode) {
    if (kv_mode == kRkvModeHi2_8bU8Rel) return 8u;
    if (kv_mode == kRkvModeHi2_6bU8Rel) return 6u;
    return 0u;
}

static inline uint32_t rkv_u8rel_record_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t bits = rkv_u8rel_mode_bits(kv_mode);
    if (bits == 8u) return head_dim + (head_dim >> 4) + 2u;
    if (bits == 6u) return (head_dim >> 5) * kRkv6bU8RelChunkBytes + 2u;
    return 0u;
}

static inline uint32_t rkv_u8rel_row_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t b = rkv_u8rel_record_bytes(kv_mode, head_dim);
    return (b + 15u) & ~15u;
}

// Branchless unpack of 4 contiguous 6-bit signed values [-32..31] into packed i8x4.
static inline uint32_t rkv_u8rel_6b_unpack_i8x4(uint16_t pk, uint8_t h) {
    const uint32_t p = uint32_t(pk);
    const uint32_t hv = uint32_t(h);
    const uint32_t lo_b = (p & 0x000Fu) | ((p & 0x00F0u) << 4) |
                          ((p & 0x0F00u) << 8) | ((p & 0xF000u) << 12);
    const uint32_t hi_b = ((hv & 0x03u) << 4) | ((hv & 0x0Cu) << 10) |
                          ((hv & 0x30u) << 16) | ((hv & 0xC0u) << 22);
    const uint32_t u6 = lo_b | hi_b;
    return u6 | ((u6 & 0x20202020u) * 6u);
}

static inline int32_t rkv_u8rel_dot4_i8(uint32_t a, uint32_t b, int32_t acc) {
    const int8_t a0 = int8_t(a & 0xFFu);
    const int8_t a1 = int8_t((a >> 8) & 0xFFu);
    const int8_t a2 = int8_t((a >> 16) & 0xFFu);
    const int8_t a3 = int8_t((a >> 24) & 0xFFu);
    const int8_t b0 = int8_t(b & 0xFFu);
    const int8_t b1 = int8_t((b >> 8) & 0xFFu);
    const int8_t b2 = int8_t((b >> 16) & 0xFFu);
    const int8_t b3 = int8_t((b >> 24) & 0xFFu);
    return acc + int32_t(a0) * int32_t(b0) + int32_t(a1) * int32_t(b1) +
           int32_t(a2) * int32_t(b2) + int32_t(a3) * int32_t(b3);
}

template <uint32_t Bits, uint32_t RotWidth>
static inline float rkv_u8rel_rot_fwd(float x, uint32_t lane, uint32_t chunk_idx) {
    return (RotWidth == 16u) ? rkv_fwht16_fwd(x, lane, chunk_idx) : rkv_fwht32_fwd(x, lane, chunk_idx);
}

template <uint32_t Bits, uint32_t RotWidth>
static inline float rkv_u8rel_rot_inv(float y, uint32_t lane, uint32_t chunk_idx) {
    return (RotWidth == 16u) ? rkv_fwht16_inv(y, lane, chunk_idx) : rkv_fwht32_inv(y, lane, chunk_idx);
}

template <uint32_t Bits, uint32_t RotWidth>
static inline void rkv_u8rel_encode_head(
    device const float* in_row, uint32_t head_dim, uint32_t lane, device uint8_t* row_ptr) {
    const float kDiv = (Bits == 8u) ? (1.0f / 127.0f) : (1.0f / 31.5f);
    const float kSmax = (Bits == 8u) ? (65504.0f / 127.0f) : (65504.0f / 31.5f);
    const uint32_t n_chunks = head_dim >> 5;

    float head_s_raw = 0.0f;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const float y = rkv_u8rel_rot_fwd<Bits, RotWidth>(in_row[c * 32u + lane], lane, c);
        const float am_g = rkv_halfwave_max_f32(metal::abs(y));
        const float sf = (Bits == 8u)
            ? metal::min(metal::max(am_g * kDiv, (am_g > 0.0f) ? 1.0e-8f : 0.0f), kSmax)
            : metal::min(am_g * kDiv, kSmax);
        head_s_raw = metal::max(head_s_raw, sf);
    }
    head_s_raw = rkv_wave_max_f32(head_s_raw);
    const half head_h = half(head_s_raw);
    const uint16_t head_sh = as_type<uint16_t>(head_h);
    const float head_s = float(head_h);
    const float inv_head = (head_s > 0.0f) ? (1.0f / head_s) : 0.0f;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const float y = rkv_u8rel_rot_fwd<Bits, RotWidth>(in_row[c * 32u + lane], lane, c);
        const float am_g = rkv_halfwave_max_f32(metal::abs(y));
        uint32_t u8rel = 0u;
        float inv_g = 0.0f;
        if (head_s > 0.0f && am_g > 0.0f) {
            const float sf = (Bits == 8u)
                ? metal::min(metal::max(am_g * kDiv, 1.0e-8f), kSmax)
                : metal::min(am_g * kDiv, kSmax);
            u8rel = rkv_ue4m4_encode_ceil(sf, inv_head);
            const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
            inv_g = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        }
        if (Bits == 8u) {
            const int q = (inv_g > 0.0f) ? metal::clamp(int(metal::rint(y * inv_g)), -127, 127) : 0;
            row_ptr[c * 32u + lane] = uint8_t(int8_t(q));
            if (lane == 0u) row_ptr[head_dim + c * 2u] = uint8_t(u8rel);
            if (lane == 16u) row_ptr[head_dim + c * 2u + 1u] = uint8_t(u8rel);
        } else {
            const int q = (inv_g > 0.0f) ? int(metal::clamp(metal::floor(y * inv_g), -32.0f, 31.0f)) : 0;
            const uint32_t uq = uint32_t(q);
            device uint8_t* cp = row_ptr + c * kRkv6bU8RelChunkBytes;
            const uint32_t even_n = metal::simd_shuffle(uq & 15u, ushort((lane & 15u) * 2u));
            const uint32_t odd_n = metal::simd_shuffle(uq & 15u, ushort((lane & 15u) * 2u + 1u));
            if (lane < 16u) cp[lane] = uint8_t(even_n | (odd_n << 4));
            uint32_t hp = (uq >> 4) & 3u;
            hp |= metal::simd_shuffle_xor(hp, ushort(1u)) << 2;
            hp |= metal::simd_shuffle_xor(hp, ushort(2u)) << 4;
            if ((lane & 3u) == 0u) cp[16u + (lane >> 2)] = uint8_t(hp & 0xFFu);
            if (lane == 0u) cp[24u] = uint8_t(u8rel);
            if (lane == 16u) cp[25u] = uint8_t(u8rel);
        }
    }
    if (lane == 0u) {
        const uint32_t tail_off = (Bits == 8u)
            ? (head_dim + (head_dim >> 4))
            : (n_chunks * kRkv6bU8RelChunkBytes);
        reinterpret_cast<device uint16_t*>(row_ptr + tail_off)[0] = head_sh;
    }
}

template <uint32_t Bits, uint32_t RotWidth>
static inline float rkv_u8rel_decode_chunk32(
    device const uint8_t* row_ptr, uint32_t chunk_idx, uint32_t head_dim, uint32_t lane) {
    const uint32_t n_chunks = head_dim >> 5;
    const uint32_t tail_off = (Bits == 8u)
        ? (head_dim + (head_dim >> 4))
        : (n_chunks * kRkv6bU8RelChunkBytes);
    const float head_s = float(as_type<half>(reinterpret_cast<device const uint16_t*>(row_ptr + tail_off)[0]));
    const uint32_t half_idx = lane >> 4;
    if (Bits == 8u) {
        const uint32_t u8rel = uint32_t(row_ptr[head_dim + chunk_idx * 2u + half_idx]);
        const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
        const int q = int(int8_t(row_ptr[chunk_idx * 32u + lane]));
        return float(q) * s_eff;
    }
    device const uint8_t* cp = row_ptr + chunk_idx * kRkv6bU8RelChunkBytes;
    const uint32_t u8rel = uint32_t(cp[24u + half_idx]);
    const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
    const uint32_t pk = uint32_t(cp[lane >> 1]);
    const uint32_t lo = ((lane & 1u) != 0u) ? (pk >> 4) : (pk & 15u);
    const uint32_t hi = (uint32_t(cp[16u + (lane >> 2)]) >> ((lane & 3u) * 2u)) & 3u;
    const uint32_t u = lo | (hi << 4);
    const int q = (u >= 32u) ? (int(u) - 64) : int(u);
    return (float(q) + 0.5f) * s_eff;
}

static inline float rkv_u8rel_6b_q8_dot_chunk32(
    device const uint8_t* chunk_ptr, float head_s,
    thread const uint32_t (&q_i8x4)[8], float s_q, float bias_q0, float bias_q1) {
    device const uint16_t* lo_u16 = reinterpret_cast<device const uint16_t*>(chunk_ptr);
    device const uint8_t* hi_u8 = chunk_ptr + 16u;
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    for (int t = 0; t < 4; ++t) {
        acc0 = rkv_u8rel_dot4_i8(q_i8x4[t], rkv_u8rel_6b_unpack_i8x4(lo_u16[t], hi_u8[t]), acc0);
    }
    for (int t = 4; t < 8; ++t) {
        acc1 = rkv_u8rel_dot4_i8(q_i8x4[t], rkv_u8rel_6b_unpack_i8x4(lo_u16[t], hi_u8[t]), acc1);
    }
    const float s0 = rkv_ue4m4_decode(uint32_t(chunk_ptr[24u]));
    const float s1 = rkv_ue4m4_decode(uint32_t(chunk_ptr[25u]));
    const float d0 = metal::fma(float(acc0), s_q, bias_q0);
    const float d1 = metal::fma(float(acc1), s_q, bias_q1);
    return head_s * metal::fma(s0, d0, s1 * d1);
}

} // namespace hix2_metal
