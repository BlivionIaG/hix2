#pragma once
// HIX2-KIR QSA Indexer Decode Scorer & Fast Radix Top-K Selection (D=128).
//
// Model-agnostic Wave32 helpers shared by qwen4_qsa.hip (and future QSA models):
//   - kir_qsa_idx_score_decode_d128: half-wave uint4 (16B/lane, 16 rows/CTA)
//     grid-stride scorer; M==1 stays pure-register (zero LDS/barriers), while
//     2<=M<=8 stages q_idx in 8 KiB LDS and tiles 2 k_comp rows per q LDS load
//     with hoisted causal bounds so k_comp is read ONCE across all M verify
//     tokens instead of M times.
//   - kir_qsa_idx_topk_select_d128: 11-bit MSB radix select with direct LDS
//     histogram atomics (no ballot/readfirst serialization loop on diverse
//     scores) and single-barrier atomic scatter in Fast Paths A & B.

#include "hix2_common.h"
#include "hix2_kir_math.h"

namespace hix2_kir {

__device__ __forceinline__ float kir_half_wave_sum_f32(float v) {
#if defined(HIX2_RDNA)
    float t;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
#else
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
#endif
}

__device__ __forceinline__ float kir_dot4_h2_u4(uint4 qv, uint4 kv) {
    float d = hix2_dot2_u32(qv.x, kv.x, 0.0f);
    d = hix2_dot2_u32(qv.y, kv.y, d);
    d = hix2_dot2_u32(qv.z, kv.z, d);
    return hix2_dot2_u32(qv.w, kv.w, d);
}

__device__ __forceinline__ uint16_t kir_nonneg_f32_to_u16(float v) {
    const float c = (v > 0.0f) ? ((v > 65504.0f) ? 65504.0f : v) : 0.0f;
    return hix2_f2h_bits(c);
}

__device__ __forceinline__ uint32_t kir_qsa_u16_scratch_stride(
    uint32_t seq_len_total,
    uint32_t R) {
    return ((seq_len_total / R) + 7u) & ~7u;
}

__device__ __forceinline__ void kir_qsa_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <typename ArgsT, uint32_t BidirBit, bool UseSlc = false>
__device__ __forceinline__ void kir_qsa_idx_score_decode_d128(ArgsT args) {
    const uint32_t m_tokens = args.m_tokens;
    if (m_tokens == 0u || args.idx_head_dim != 128u || args.compress_ratio == 0u ||
        args.idx_n_heads == 0u || args.idx_n_heads > 8u) return;

    const bool bidir = (args.max_sel_blocks & BidirBit) != 0u;
    const uint32_t max_sel = args.max_sel_blocks & ~BidirBit;
    const uint32_t R = args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / R;
    const uint32_t p_max = (bidir && args.seq_len_total > 0u)
        ? (args.seq_len_total - 1u)
        : (args.pos_start + m_tokens - 1u);
    const uint32_t n_vis_max_q = (p_max + 1u) / R;
    const uint32_t n_vis_max = (n_vis_max_q < n_vis_tot) ? n_vis_max_q : n_vis_tot;
    if (n_vis_max <= max_sel) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t h_lane = tid & 15u;
    const uint32_t h_id = tid >> 4;  // 0..15 rows per 256-thread CTA
    const uint32_t stride_b = static_cast<uint32_t>(gridDim.x) * 16u;
    const uint32_t scratch_stride = kir_qsa_u16_scratch_stride(args.seq_len_total, R);
    const float idx_sc = args.idx_scale;

    G_CPTR(uint4) __restrict__ q_u4 = reinterpret_cast<G_CPTR(uint4)>(args.q_idx_va);
    G_CPTR(uint4) __restrict__ k_u4 = reinterpret_cast<G_CPTR(uint4)>(args.k_comp_va);
    G_PTR(uint16_t) __restrict__ scores_base = reinterpret_cast<G_PTR(uint16_t)>(args.scores_scratch_va);

    // Pure-register fast path for M=1, H=4 (zero LDS, zero barriers).
    if (m_tokens == 1u && args.idx_n_heads == 4u) {
        const uint4 q0 = q_u4[0u * 16u + h_lane];
        const uint4 q1 = q_u4[1u * 16u + h_lane];
        const uint4 q2 = q_u4[2u * 16u + h_lane];
        const uint4 q3 = q_u4[3u * 16u + h_lane];
        uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
        for (; b + stride_b < n_vis_max; b += stride_b * 2u) {
            const uint4 ka = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            const uint4 kb = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b + stride_b) * 16u + h_lane);
            float da0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, ka));
            float da1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, ka));
            float da2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, ka));
            float da3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, ka));
            float db0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kb));
            float db1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kb));
            float db2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kb));
            float db3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kb));
            if (h_lane == 0u) {
                const float sa = ((da0 > 0.0f) ? da0 : 0.0f) + ((da1 > 0.0f) ? da1 : 0.0f) +
                                 ((da2 > 0.0f) ? da2 : 0.0f) + ((da3 > 0.0f) ? da3 : 0.0f);
                const float sb = ((db0 > 0.0f) ? db0 : 0.0f) + ((db1 > 0.0f) ? db1 : 0.0f) +
                                 ((db2 > 0.0f) ? db2 : 0.0f) + ((db3 > 0.0f) ? db3 : 0.0f);
                scores_base[b] = kir_nonneg_f32_to_u16(sa * idx_sc);
                scores_base[b + stride_b] = kir_nonneg_f32_to_u16(sb * idx_sc);
            }
        }
        for (; b < n_vis_max; b += stride_b) {
            const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            float d0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kv));
            float d1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kv));
            float d2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kv));
            float d3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kv));
            if (h_lane == 0u) {
                const float s = ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f) +
                                ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
                scores_base[b] = kir_nonneg_f32_to_u16(s * idx_sc);
            }
        }
        return;
    }

    // Shared-k_comp fast path for 2<=M<=8, H=4 (MTP verify):
    // stages q_idx in 8 KiB LDS, reads 2 k_comp rows per q LDS load (2x less
    // LDS traffic, 2x dot2 ILP), and hoists causal bounds out of the t loop.
    if (m_tokens <= 8u && args.idx_n_heads == 4u) {
        __shared__ uint4 s_q[8][4][16];
        const uint32_t total_q4 = m_tokens * 64u;
        uint4* s_q_flat = &s_q[0][0][0];
        for (uint32_t i = tid; i < total_q4; i += 256u) {
            s_q_flat[i] = q_u4[i];
        }
        kir_qsa_lds_barrier();

        const uint32_t p_first = (bidir && args.seq_len_total > 0u)
            ? (args.seq_len_total - 1u)
            : args.pos_start;
        const uint32_t n_vis_first_q = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_first_q < n_vis_tot) ? n_vis_first_q : n_vis_tot;

        uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
        for (; b + stride_b < n_vis_first; b += stride_b * 2u) {
            const uint4 ka = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            const uint4 kb = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b + stride_b) * 16u + h_lane);
            uint32_t out_ab[8];
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                const uint4 q0 = s_q[t][0][h_lane];
                const uint4 q1 = s_q[t][1][h_lane];
                const uint4 q2 = s_q[t][2][h_lane];
                const uint4 q3 = s_q[t][3][h_lane];
                float da0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, ka));
                float da1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, ka));
                float da2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, ka));
                float da3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, ka));
                float db0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kb));
                float db1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kb));
                float db2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kb));
                float db3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kb));
                if (h_lane == 0u) {
                    const float sa = ((da0 > 0.0f) ? da0 : 0.0f) + ((da1 > 0.0f) ? da1 : 0.0f) +
                                     ((da2 > 0.0f) ? da2 : 0.0f) + ((da3 > 0.0f) ? da3 : 0.0f);
                    const float sb = ((db0 > 0.0f) ? db0 : 0.0f) + ((db1 > 0.0f) ? db1 : 0.0f) +
                                     ((db2 > 0.0f) ? db2 : 0.0f) + ((db3 > 0.0f) ? db3 : 0.0f);
                    out_ab[t] = static_cast<uint32_t>(kir_nonneg_f32_to_u16(sa * idx_sc)) |
                                (static_cast<uint32_t>(kir_nonneg_f32_to_u16(sb * idx_sc)) << 16);
                }
            }
            if (h_lane == 0u) {
                for (uint32_t t = 0u; t < m_tokens; ++t) {
                    G_PTR(uint16_t) row = scores_base + static_cast<uint64_t>(t) * scratch_stride;
                    row[b] = static_cast<uint16_t>(out_ab[t] & 0xFFFFu);
                    row[b + stride_b] = static_cast<uint16_t>(out_ab[t] >> 16);
                }
            }
        }
        for (; b < n_vis_max; b += stride_b) {
            const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                const uint4 q0 = s_q[t][0][h_lane];
                const uint4 q1 = s_q[t][1][h_lane];
                const uint4 q2 = s_q[t][2][h_lane];
                const uint4 q3 = s_q[t][3][h_lane];
                float d0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kv));
                float d1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kv));
                float d2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kv));
                float d3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kv));
                if (h_lane == 0u) {
                    const uint32_t pt = bidir ? (args.seq_len_total - 1u) : (args.pos_start + t);
                    const uint32_t nvt_q = (pt + 1u) / R;
                    const uint32_t nvt = (nvt_q < n_vis_tot) ? nvt_q : n_vis_tot;
                    if (b < nvt) {
                        const float s = ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f) +
                                        ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
                        scores_base[static_cast<uint64_t>(t) * scratch_stride + b] =
                            kir_nonneg_f32_to_u16(s * idx_sc);
                    }
                }
            }
        }
        return;
    }

    // Generic fallback for any idx_n_heads != 4 or m_tokens > 8.
    for (uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
         b < n_vis_max;
         b += stride_b) {
        const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            const uint32_t pt = bidir ? (args.seq_len_total - 1u) : (args.pos_start + t);
            const uint32_t nvt_q = (pt + 1u) / R;
            const uint32_t nvt = (nvt_q < n_vis_tot) ? nvt_q : n_vis_tot;
            G_CPTR(uint4) qt = q_u4 + static_cast<uint64_t>(t) * args.idx_n_heads * 16u;
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
                const uint4 qh = qt[static_cast<uint64_t>(h) * 16u + h_lane];
                float d = kir_half_wave_sum_f32(kir_dot4_h2_u4(qh, kv));
                if (d > 0.0f) sum_relu += d;
            }
            if (h_lane == 0u && b < nvt) {
                scores_base[static_cast<uint64_t>(t) * scratch_stride + b] =
                    kir_nonneg_f32_to_u16(sum_relu * idx_sc);
            }
        }
    }
}

} // namespace hix2_kir
