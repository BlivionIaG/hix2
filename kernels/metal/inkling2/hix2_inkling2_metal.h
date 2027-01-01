// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Shared Inkling-2 helpers for Metal 4 / SIMD32 kernels.
// Mirrors kernels/hip/inkling2/hix2_inkling2_attn.h & hix2_common.h (sconv4, KV quant/dequant).
#pragma once

#include "hix2_metal_common.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16 0u
#endif
#ifndef HIX2_KV_INT8_HEAD_BYTES
#define HIX2_KV_INT8_HEAD_BYTES 144u
#endif

static inline float ink2_sconv4_eval(
    float x0,
    float h1,
    float h2,
    float h3,
    uint32_t pos,
    device const float* w_ptr,
    device const float* dyn_ptr,
    uint64_t d_off,
    uint32_t channels,
    uint32_t ch,
    uint32_t is_dynamic) {
    const float t1 = (pos >= 1u) ? h1 : 0.0f;
    const float t2 = (pos >= 2u) ? h2 : 0.0f;
    const float t3 = (pos >= 3u) ? h3 : 0.0f;
    if (is_dynamic == 0u) {
        return (x0 * w_ptr[ch * 4u + 3u] + t1 * w_ptr[ch * 4u + 2u] +
                t2 * w_ptr[ch * 4u + 1u] + t3 * w_ptr[ch * 4u + 0u] + x0) * rsqrt(5.0f);
    }
    return (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
            t1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
            t2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
            t3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
}

static inline void ink2_kv_quant_group32_write(
    float val,
    uint32_t grp,
    uint32_t lane,
    uint32_t meta_byte_off,
    device uint8_t* rec) {
    const float lo = simd_min(val);
    const float hi = simd_max(val);
    const float zero = 0.5f * (lo + hi);
    const float scale = fmax((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
    const uint32_t meta_word = hix2_pack_h2_bits(scale, zero);
    float s_q = 0.0f, z_q = 0.0f;
    hix2_unpack_h2_word(meta_word, s_q, z_q);
    int qi = int(rint((val - z_q) / s_q));
    qi = clamp(qi, -127, 127);
    const uint32_t qb = uint32_t(uint8_t(int8_t(qi)));
    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        simd_shuffle(qb, ushort(base_l + 0u)) |
        (simd_shuffle(qb, ushort(base_l + 1u)) << 8) |
        (simd_shuffle(qb, ushort(base_l + 2u)) << 16) |
        (simd_shuffle(qb, ushort(base_l + 3u)) << 24);
    if (lane < 8u) {
        reinterpret_cast<device uint32_t*>(rec + grp * 32u)[lane] = packed4;
    }
    if (lane == 0u) {
        *reinterpret_cast<device uint32_t*>(rec + meta_byte_off + grp * 4u) = meta_word;
    }
}

static inline float ink2_load_kv_elem_f32(
    device const uint8_t* kv_pool,
    uint64_t head_slot,
    uint32_t d,
    bool is_fp16) {
    if (is_fp16) {
        return hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(kv_pool)[head_slot * 128u + d]);
    }
    device const uint8_t* rec = kv_pool + head_slot * HIX2_KV_INT8_HEAD_BYTES;
    const int8_t qi = reinterpret_cast<device const int8_t*>(rec)[d];
    const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + (d >> 5) * 4u);
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    return fma(float(qi), sc, zp);
}

static inline void ink2_unpack_kv_i8_u8(
    device const uint8_t* rec,
    uint32_t grp,
    uint32_t oct_in_grp,
    thread float (&out)[8]) {
    const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    device const int8_t* qp = reinterpret_cast<device const int8_t*>(rec + grp * 32u + oct_in_grp * 8u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = fma(float(qp[i]), sc, zp);
    }
}

static inline float ink2_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Shared Inkling-2 relative position bias (d_rel == 16) in log2 domain.
static inline float ink2_rel_bias_l2(
    threadgroup const half* tg_rel,
    device const uint16_t* rel_proj,
    uint32_t r,
    uint32_t sub_t0,
    uint32_t start_pos,
    uint32_t kp_l,
    uint32_t rel_extent,
    float log2e) {
    const uint32_t pq = start_pos + sub_t0 + (r / 3u);
    if (pq < kp_l) return 0.0f;
    const uint32_t dist = pq - kp_l;
    if (dist >= rel_extent) return 0.0f;
    threadgroup const half* rr = tg_rel + r * 16u;
    device const uint4* rp = reinterpret_cast<device const uint4*>(rel_proj + uint64_t(dist) * 16u);
    float rb = 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint4 pv = rp[c];
        const half2 p0 = as_type<half2>(pv.x), p1 = as_type<half2>(pv.y);
        const half2 p2 = as_type<half2>(pv.z), p3 = as_type<half2>(pv.w);
        const float4 r0 = float4(*reinterpret_cast<threadgroup const half4*>(rr + c * 8u));
        const float4 r1 = float4(*reinterpret_cast<threadgroup const half4*>(rr + c * 8u + 4u));
        rb = fma(r0.x, float(p0.x), rb); rb = fma(r0.y, float(p0.y), rb);
        rb = fma(r0.z, float(p1.x), rb); rb = fma(r0.w, float(p1.y), rb);
        rb = fma(r1.x, float(p2.x), rb); rb = fma(r1.y, float(p2.y), rb);
        rb = fma(r1.z, float(p3.x), rb); rb = fma(r1.w, float(p3.y), rb);
    }
    return rb * log2e;
}

static inline void ink2_prefill_store_row_out(
    bool is_split,
    uint32_t split_idx,
    uint32_t m_tokens,
    uint32_t tg,
    uint32_t nh,
    uint32_t hq,
    uint32_t lane,
    float m_l2,
    float l_s,
    thread const float (&o4)[4],
    uint64_t split_m_va,
    uint64_t split_l_va,
    uint64_t split_o_va,
    uint64_t sinks_va,
    uint64_t gate_raw_va,
    uint64_t out_va,
    uint32_t out_stride) {
    constexpr float kNegInf = -1.0e30f;
    constexpr float kLn2 = 0.6931471805599453f;
    const uint64_t q_slot = uint64_t(tg) * nh + hq;
    const float m_nat = (l_s > 0.0f) ? (m_l2 * kLn2) : kNegInf;
    if (is_split) {
        const uint64_t ml_idx = uint64_t(split_idx) * (uint64_t(m_tokens) * nh) + q_slot;
        if (lane == 0u) {
            reinterpret_cast<device float*>(split_m_va)[ml_idx] = m_nat;
            reinterpret_cast<device float*>(split_l_va)[ml_idx] = l_s;
        }
        device float4* dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(split_o_va) + ml_idx * 128u);
        dst[lane] = float4(o4[0], o4[1], o4[2], o4[3]);
    } else {
        const float sink = reinterpret_cast<device const float*>(sinks_va)[q_slot];
        const float mg = fmax(m_nat, sink);
        const float w = (l_s > 0.0f) ? exp(m_nat - mg) : 0.0f;
        const float inv = w / (l_s * w + exp(sink - mg));
        const uint64_t goff = q_slot * 128u + lane * 4u;
        const uint64_t ooff = uint64_t(tg) * out_stride + uint64_t(hq) * 128u + lane * 4u;
        device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(gate_raw_va);
        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(out_va);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float gv = hix2_h_bits2f(gate_base[goff + c]);
            out_base[ooff + c] = hix2_f2h_bits((o4[c] * inv) * ink2_sigmoid_f32(gv));
        }
    }
}

#if HIX2_METAL_HAS_NAX
// Shared 23,936 B (< 32 KiB) TG arena for Inkling-2 NAX 32x32x128 FlashAttention.
struct alignas(16) Ink2NaxFaSmem {
    hix2_metal::NaxFa32x32D128Smem fa; // 22,912 B
    half tg_rel[32u * 16u];            //  1,024 B
};
static_assert(sizeof(Ink2NaxFaSmem) <= hix2_metal::kNaxMaxThreadgroupBytes, "Ink2NaxFaSmem TG budget");

struct Ink2RelBiasFn {
    threadgroup const half* tg_rel;
    device const uint16_t* rel_proj;
    uint32_t sub_t0;
    uint32_t start_pos;
    uint32_t rel_extent;
    float log2e;
    inline float operator()(uint32_t r, uint32_t kp_l) const {
        return ink2_rel_bias_l2(tg_rel, rel_proj, r, sub_t0, start_pos, kp_l, rel_extent, log2e);
    }
};
#endif
