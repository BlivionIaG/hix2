#pragma once
// HIX2-KIR Next-Gen HI2-KV g16 + linear u8rel microscale primitives (`hi2-8b+`, `hi2-6b+`).
//
// Layouts (1x f16 tail `head_scale` so every chunk stays aligned; zero extra bytes on
// MLA c_kv=448+64 and GQA D=128 under pad16):
//   - `hi2-8b+` (mode 10): `[i8 (D B) | u8rel (D/16 B) | head_scale_f16 (2 B)]`
//   - `hi2-6b+` (mode 11): `[chunks (D/32 * 26 B) | head_scale_f16 (2 B)]`
//       chunk32 (26 B, 2B-aligned): `[lo4 (16 B) | hi2 (8 B) | u8rel (2 B)]`
//       lo4[e>>1] nibble (e&1)*4 = q[e]&15; hi2[e>>2] bits (e&3)*2 = (q[e]>>4)&3.
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// zero LDS, zero scratch. Bit-identical to kernels/metal/common/hix2_metal_rkv_u8rel.h
// and `rkv_u8rel_oracle` in src/mem/kv_pager.zig.

#include "hix2_kir_rkv.h"

namespace hix2_kir {

inline constexpr float kRkvInvSqrt16 = 0.25f;
inline constexpr uint32_t kRkv6bU8RelChunkBytes = 26u;

// Strictly monotonic relative IEEE-754 uE4M4 in [0, 1.0]:
//   0x00 -> 0.0f, 0x01 -> 2^-15 * (1 + 1/16) = 3.24e-5, 0xF0 -> 1.0f.
// Ceiling rounding guarantees s_eff >= sf (zero peak clipping across ~90 dB intra-row range).
__device__ __forceinline__ uint32_t rkv_ue4m4_encode_ceil(float sf, float inv_head) {
    if (!(sf > 0.0f) || !(inv_head > 0.0f)) return 0u;
    const float rel = sf * inv_head;
    const uint32_t bits = __float_as_uint(rel);
    const int be = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (be < 112) return 1u;
    if (be >= 127) return 0xF0u;
    int e4 = be - 112;
    uint32_t m4 = (mant + 0x7FFFFu) >> 19;
    if (m4 >= 16u) { e4 += 1; m4 = 0u; }
    const uint32_t u = static_cast<uint32_t>((e4 << 4) | m4);
    return (u < 1u) ? 1u : ((u > 0xF0u) ? 0xF0u : u);
}

__device__ __forceinline__ float rkv_ue4m4_decode(uint32_t u) {
    return (u == 0u) ? 0.0f : __uint_as_float(((112u + (u >> 4)) << 23) | ((u & 15u) << 19));
}

__device__ __forceinline__ float rkv_halfwave_max_f32(float v) {
    v = fmaxf(v, shfl_xor_f32<1>(v));
    v = fmaxf(v, shfl_xor_f32<2>(v));
    v = fmaxf(v, shfl_xor_f32<4>(v));
    v = fmaxf(v, shfl_xor_f32<8>(v));
    return v;
}

__device__ __forceinline__ float rkv_fwht16_butterfly(float x, uint32_t lane) {
    float p = shfl_xor_f32<1>(x);
    x = ((lane & 1u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<2>(x);
    x = ((lane & 2u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<4>(x);
    x = ((lane & 4u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<8>(x);
    x = ((lane & 8u) != 0u) ? (p - x) : (x + p);
    return x * kRkvInvSqrt16;
}

// Half-wave FWHT-16 sharing rkv_sign_word(chunk_idx): lanes 0..15 & 16..31 rotate independently.
__device__ __forceinline__ float rkv_fwht16_fwd(float x, uint32_t lane, uint32_t chunk_idx) {
    x = rkv_flip_sign(x, rkv_sign_word(chunk_idx), lane);
    return rkv_fwht16_butterfly(x, lane);
}

__device__ __forceinline__ float rkv_fwht16_inv(float y, uint32_t lane, uint32_t chunk_idx) {
    y = rkv_fwht16_butterfly(y, lane);
    return rkv_flip_sign(y, rkv_sign_word(chunk_idx), lane);
}

__device__ __forceinline__ uint32_t rkv_u8rel_mode_bits(uint32_t kv_mode) {
    if (kv_mode == HIX2_KV_MODE_HI2_8B_U8REL) return 8u;
    if (kv_mode == HIX2_KV_MODE_HI2_6B_U8REL) return 6u;
    return 0u;
}

__device__ __forceinline__ uint32_t rkv_u8rel_record_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t bits = rkv_u8rel_mode_bits(kv_mode);
    if (bits == 8u) return head_dim + (head_dim >> 4) + 2u;
    if (bits == 6u) return (head_dim >> 5) * kRkv6bU8RelChunkBytes + 2u;
    return 0u;
}

__device__ __forceinline__ uint32_t rkv_u8rel_row_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t b = rkv_u8rel_record_bytes(kv_mode, head_dim);
    return (b + 15u) & ~15u;
}

// Branchless unpack of 4 contiguous 6-bit signed values [-32..31] into packed i8x4.
// `pk`: 4 contiguous lo4 nibbles from lo4[2*t..2*t+1]; `h`: 4 contiguous hi2 bits from hi2[t].
__device__ __forceinline__ uint32_t rkv_u8rel_6b_unpack_i8x4(uint16_t pk, uint8_t h) {
    const uint32_t p = static_cast<uint32_t>(pk);
    const uint32_t hv = static_cast<uint32_t>(h);
    const uint32_t lo_b = (p & 0x000Fu) | ((p & 0x00F0u) << 4) |
                          ((p & 0x0F00u) << 8) | ((p & 0xF000u) << 12);
    const uint32_t hi_b = ((hv & 0x03u) << 4) | ((hv & 0x0Cu) << 10) |
                          ((hv & 0x30u) << 16) | ((hv & 0xC0u) << 22);
    const uint32_t u6 = lo_b | hi_b;
    return u6 | ((u6 & 0x20202020u) * 6u);
}

// Compute the 4 contiguous q_i8x4 words + exact midrise bias_q = 0.5 * s_q * sum(q) for a g16 sub-group
// or read one 26 B hi2-6b+ chunk directly into 8x sdot4.
__device__ __forceinline__ float rkv_u8rel_6b_q8_dot_chunk32(
    G_CPTR(uint8_t) chunk_ptr, float head_s,
    const uint32_t (&q_i8x4)[8], float s_q, float bias_q0, float bias_q1) {
    G_CPTR(uint16_t) lo_u16 = reinterpret_cast<G_CPTR(uint16_t)>(chunk_ptr);
    G_CPTR(uint8_t) hi_u8 = chunk_ptr + 16u;
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t k_w = rkv_u8rel_6b_unpack_i8x4(lo_u16[t], hi_u8[t]);
        acc0 = kir_dot4_i8(q_i8x4[t], k_w, acc0);
    }
    #pragma unroll
    for (int t = 4; t < 8; ++t) {
        const uint32_t k_w = rkv_u8rel_6b_unpack_i8x4(lo_u16[t], hi_u8[t]);
        acc1 = kir_dot4_i8(q_i8x4[t], k_w, acc1);
    }
    const float s0 = rkv_ue4m4_decode(static_cast<uint32_t>(chunk_ptr[24u]));
    const float s1 = rkv_ue4m4_decode(static_cast<uint32_t>(chunk_ptr[25u]));
    const float d0 = fmaf(static_cast<float>(acc0), s_q, bias_q0);
    const float d1 = fmaf(static_cast<float>(acc1), s_q, bias_q1);
    return head_s * fmaf(s0, d0, s1 * d1);
}

__device__ __forceinline__ float rkv_u8rel_8b_q8_dot_chunk32(
    G_CPTR(uint8_t) row_ptr, uint32_t chunk_idx, uint32_t head_dim, float head_s,
    const uint32_t (&q_i8x4)[8], float s_q) {
    G_CPTR(uint32_t) k_u32 = reinterpret_cast<G_CPTR(uint32_t)>(row_ptr + chunk_idx * 32u);
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        acc0 = kir_dot4_i8(q_i8x4[t], k_u32[t], acc0);
    }
    #pragma unroll
    for (int t = 4; t < 8; ++t) {
        acc1 = kir_dot4_i8(q_i8x4[t], k_u32[t], acc1);
    }
    G_CPTR(uint8_t) rel_ptr = row_ptr + head_dim + chunk_idx * 2u;
    const float s0 = rkv_ue4m4_decode(static_cast<uint32_t>(rel_ptr[0]));
    const float s1 = rkv_ue4m4_decode(static_cast<uint32_t>(rel_ptr[1]));
    return (head_s * s_q) * fmaf(s0, static_cast<float>(acc0), s1 * static_cast<float>(acc1));
}

template <uint32_t Bits, uint32_t RotWidth>
__device__ __forceinline__ float rkv_u8rel_rot_fwd(float x, uint32_t lane, uint32_t chunk_idx) {
    static_assert(RotWidth == 16u || RotWidth == 32u, "RotWidth must be 16 or 32");
    if constexpr (RotWidth == 16u) {
        return rkv_fwht16_fwd(x, lane, chunk_idx);
    } else {
        return rkv_fwht32_fwd(x, lane, chunk_idx);
    }
}

template <uint32_t Bits, uint32_t RotWidth>
__device__ __forceinline__ float rkv_u8rel_rot_inv(float y, uint32_t lane, uint32_t chunk_idx) {
    static_assert(RotWidth == 16u || RotWidth == 32u, "RotWidth must be 16 or 32");
    if constexpr (RotWidth == 16u) {
        return rkv_fwht16_inv(y, lane, chunk_idx);
    } else {
        return rkv_fwht32_inv(y, lane, chunk_idx);
    }
}

// Two-pass O(1)-VGPR Wave32 encoder for one full head (`head_dim` positive multiple of 32).
template <uint32_t Bits, uint32_t RotWidth>
__device__ __forceinline__ void rkv_u8rel_encode_head(
    G_CPTR(float) in_row, uint32_t head_dim, uint32_t lane, G_PTR(uint8_t) row_ptr) {
    static_assert(Bits == 6u || Bits == 8u, "u8rel supports 6b and 8b");
    constexpr float kDiv = (Bits == 8u) ? (1.0f / 127.0f) : (1.0f / 31.5f);
    constexpr float kSmax = (Bits == 8u) ? (65504.0f / 127.0f) : (65504.0f / 31.5f);
    const uint32_t n_chunks = head_dim >> 5;

    // Pass 1: head-wide max g16 scale (1-pass analytic amax per g16, zero MSE search).
    float head_s_raw = 0.0f;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const float y = rkv_u8rel_rot_fwd<Bits, RotWidth>(in_row[c * 32u + lane], lane, c);
        const float am_g = rkv_halfwave_max_f32(fabsf(y));
        const float sf = (Bits == 8u)
            ? fminf(fmaxf(am_g * kDiv, (am_g > 0.0f) ? 1.0e-8f : 0.0f), kSmax)
            : fminf(am_g * kDiv, kSmax);
        head_s_raw = fmaxf(head_s_raw, sf);
    }
    head_s_raw = rkv_wave_max_f32(head_s_raw);
    const uint16_t head_sh = hix2_f2h_bits(head_s_raw);
    const float head_s = hix2_h_bits2f(head_sh);
    const float inv_head = (head_s > 0.0f) ? (1.0f / head_s) : 0.0f;

    // Pass 2: quantize and pack every 32-element chunk directly into aligned storage.
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const float y = rkv_u8rel_rot_fwd<Bits, RotWidth>(in_row[c * 32u + lane], lane, c);
        const float am_g = rkv_halfwave_max_f32(fabsf(y));
        uint32_t u8rel = 0u;
        float inv_g = 0.0f;
        if (head_s > 0.0f && am_g > 0.0f) {
            const float sf = (Bits == 8u)
                ? fminf(fmaxf(am_g * kDiv, 1.0e-8f), kSmax)
                : fminf(am_g * kDiv, kSmax);
            u8rel = rkv_ue4m4_encode_ceil(sf, inv_head);
            const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
            inv_g = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        }
        if constexpr (Bits == 8u) {
            const int q = (inv_g > 0.0f) ? min(127, max(-127, static_cast<int>(rintf(y * inv_g)))) : 0;
            row_ptr[c * 32u + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
            if (lane == 0u) row_ptr[head_dim + c * 2u] = static_cast<uint8_t>(u8rel);
            if (lane == 16u) row_ptr[head_dim + c * 2u + 1u] = static_cast<uint8_t>(u8rel);
        } else {
            const int q = (inv_g > 0.0f)
                ? static_cast<int>(fminf(fmaxf(floorf(y * inv_g), -32.0f), 31.0f))
                : 0;
            const uint32_t uq = static_cast<uint32_t>(q);
            G_PTR(uint8_t) cp = row_ptr + c * kRkv6bU8RelChunkBytes;
            const uint32_t even_n = __shfl(uq & 15u, static_cast<int>((lane & 15u) * 2u), 32);
            const uint32_t odd_n = __shfl(uq & 15u, static_cast<int>((lane & 15u) * 2u + 1u), 32);
            if (lane < 16u) cp[lane] = static_cast<uint8_t>(even_n | (odd_n << 4));
            uint32_t hp = (uq >> 4) & 3u;
            hp |= shfl_xor_u32<1>(hp) << 2;
            hp |= shfl_xor_u32<2>(hp) << 4;
            if ((lane & 3u) == 0u) cp[16u + (lane >> 2)] = static_cast<uint8_t>(hp & 0xFFu);
            if (lane == 0u) cp[24u] = static_cast<uint8_t>(u8rel);
            if (lane == 16u) cp[25u] = static_cast<uint8_t>(u8rel);
        }
    }
    if (lane == 0u) {
        const uint32_t tail_off = (Bits == 8u)
            ? (head_dim + (head_dim >> 4))
            : (n_chunks * kRkv6bU8RelChunkBytes);
        reinterpret_cast<G_PTR(uint16_t)>(row_ptr + tail_off)[0] = head_sh;
    }
}

template <uint32_t Bits, uint32_t RotWidth>
__device__ __forceinline__ float rkv_u8rel_decode_chunk32(
    G_CPTR(uint8_t) row_ptr, uint32_t chunk_idx, uint32_t head_dim, uint32_t lane) {
    const uint32_t n_chunks = head_dim >> 5;
    const uint32_t tail_off = (Bits == 8u)
        ? (head_dim + (head_dim >> 4))
        : (n_chunks * kRkv6bU8RelChunkBytes);
    const float head_s = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(row_ptr + tail_off)[0]);
    const uint32_t half = lane >> 4;
    if constexpr (Bits == 8u) {
        const uint32_t u8rel = static_cast<uint32_t>(row_ptr[head_dim + chunk_idx * 2u + half]);
        const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
        const int q = static_cast<int>(static_cast<int8_t>(row_ptr[chunk_idx * 32u + lane]));
        return static_cast<float>(q) * s_eff;
    } else {
        G_CPTR(uint8_t) cp = row_ptr + chunk_idx * kRkv6bU8RelChunkBytes;
        const uint32_t u8rel = static_cast<uint32_t>(cp[24u + half]);
        const float s_eff = head_s * rkv_ue4m4_decode(u8rel);
        const uint32_t pk = static_cast<uint32_t>(cp[lane >> 1]);
        const uint32_t lo = ((lane & 1u) != 0u) ? (pk >> 4) : (pk & 15u);
        const uint32_t hi = (static_cast<uint32_t>(cp[16u + (lane >> 2)]) >> ((lane & 3u) * 2u)) & 3u;
        const uint32_t u = lo | (hi << 4);
        const int q = (u >= 32u) ? (static_cast<int>(u) - 64) : static_cast<int>(u);
        return (static_cast<float>(q) + 0.5f) * s_eff;
    }
}

// Standalone round-trip body (r32 g16 uE4M4-ceil): 1 Wave32 per head, grid = ceil(n_heads / 4), block = 128.
__device__ __forceinline__ void rkv_u8rel_encode_roundtrip_body(const Hix2RkvRoundtripArgs& a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (head >= a.n_heads || a.head_dim == 0u || (a.head_dim & 31u) != 0u) return;
    const uint32_t row_bytes = rkv_u8rel_row_bytes(a.kv_mode, a.head_dim);
    if (row_bytes == 0u) return;
    G_CPTR(float) in_row = reinterpret_cast<G_CPTR(float)>(a.in_va) + static_cast<uint64_t>(head) * a.head_dim;
    G_PTR(uint8_t) row_ptr = reinterpret_cast<G_PTR(uint8_t)>(a.packed_va) + static_cast<uint64_t>(head) * row_bytes;
    G_PTR(float) out_row = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(head) * a.head_dim;
    const uint32_t n_chunks = a.head_dim >> 5;
    if (a.kv_mode == HIX2_KV_MODE_HI2_8B_U8REL) {
        rkv_u8rel_encode_head<8u, 32u>(in_row, a.head_dim, lane, row_ptr);
        __threadfence_block();
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const float yh = rkv_u8rel_decode_chunk32<8u, 32u>(row_ptr, c, a.head_dim, lane);
            out_row[c * 32u + lane] = rkv_u8rel_rot_inv<8u, 32u>(yh, lane, c);
        }
    } else {
        rkv_u8rel_encode_head<6u, 32u>(in_row, a.head_dim, lane, row_ptr);
        __threadfence_block();
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const float yh = rkv_u8rel_decode_chunk32<6u, 32u>(row_ptr, c, a.head_dim, lane);
            out_row[c * 32u + lane] = rkv_u8rel_rot_inv<6u, 32u>(yh, lane, c);
        }
    }
}

// Standalone direct-sdot4 dot body: 1 Wave32 per head (8 lanes/chunk32 -> 4 chunks/iter).
__device__ __forceinline__ void rkv_u8rel_q8_dot_body(const Hix2RkvU8RelDotArgs& a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (head >= a.n_heads || a.head_dim == 0u || (a.head_dim & 31u) != 0u) return;
    const uint32_t bits = rkv_u8rel_mode_bits(a.kv_mode);
    if (bits == 0u) return;
    const uint32_t row_bytes = rkv_u8rel_row_bytes(a.kv_mode, a.head_dim);
    const uint32_t n_chunks = a.head_dim >> 5;
    const uint32_t n_g16 = a.head_dim >> 4;
    G_CPTR(uint8_t) row_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.packed_va) + static_cast<uint64_t>(head) * row_bytes;
    G_CPTR(uint8_t) q_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.q_i8_va) + static_cast<uint64_t>(head) * a.head_dim;
    G_CPTR(float) qs_ptr = reinterpret_cast<G_CPTR(float)>(a.q_scale_va) + static_cast<uint64_t>(head) * n_g16;
    const uint32_t tail_off = (bits == 8u)
        ? (a.head_dim + n_g16)
        : (n_chunks * kRkv6bU8RelChunkBytes);
    const float head_s = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(row_ptr + tail_off)[0]);

    const uint32_t t = lane & 7u;
    const uint32_t c_sub = lane >> 3;
    float acc_f = 0.0f;
    for (uint32_t c = c_sub; c < n_chunks; c += 4u) {
        const uint32_t g16 = c * 2u + (t >> 2);
        const float s_q = qs_ptr[g16];
        const uint32_t q_w = reinterpret_cast<G_CPTR(uint32_t)>(q_ptr + c * 32u)[t];
        uint32_t k_w = 0u;
        float rel_s = 0.0f;
        int32_t sum_q = 0;
        if (bits == 8u) {
            k_w = reinterpret_cast<G_CPTR(uint32_t)>(row_ptr + c * 32u)[t];
            rel_s = rkv_ue4m4_decode(static_cast<uint32_t>(row_ptr[a.head_dim + g16]));
        } else {
            G_CPTR(uint8_t) cp = row_ptr + c * kRkv6bU8RelChunkBytes;
            const uint16_t pk = reinterpret_cast<G_CPTR(uint16_t)>(cp)[t];
            k_w = rkv_u8rel_6b_unpack_i8x4(pk, cp[16u + t]);
            rel_s = rkv_ue4m4_decode(static_cast<uint32_t>(cp[24u + (t >> 2)]));
            sum_q = static_cast<int32_t>(static_cast<int8_t>(q_w & 0xFFu)) +
                    static_cast<int32_t>(static_cast<int8_t>((q_w >> 8) & 0xFFu)) +
                    static_cast<int32_t>(static_cast<int8_t>((q_w >> 16) & 0xFFu)) +
                    static_cast<int32_t>(static_cast<int8_t>((q_w >> 24) & 0xFFu));
        }
        const int32_t dot4 = kir_dot4_i8(q_w, k_w, 0);
        const float q_term = (bits == 6u)
            ? (fmaf(static_cast<float>(dot4), s_q, 0.5f * s_q * static_cast<float>(sum_q)))
            : (static_cast<float>(dot4) * s_q);
        acc_f = fmaf(rel_s, q_term, acc_f);
    }
    const float total = rkv_wave_sum_asc_f32(acc_f) * head_s;
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.out_va)[head] = total;
    }
}

} // namespace hix2_kir
