#pragma once

#include "hix2_common.h"

__device__ __forceinline__ void hix2_apply_partial_neox_rope_128(
    uint32_t tid,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta,
    float& x0,
    float& x1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const float freq = exp2f((-2.0f * static_cast<float>(tid) / static_cast<float>(rotary_dim)) * log2f(rope_theta));
        const float ang = static_cast<float>(pos) * freq;
        float sn = 0.0f;
        float cs = 0.0f;
        sincosf(ang, &sn, &cs);
        const float a = x0;
        const float b = x1;
        x0 = a * cs - b * sn;
        x1 = a * sn + b * cs;
    }
}

__device__ __forceinline__ uint32_t hix2_qwen4_mrope_pos(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta) {
    if (mrope_pos_va != 0ull && abs_pos < mrope_len) {
        const uint32_t mod3 = tid % 3u;
        const uint32_t axis = (mod3 == 1u && tid < 33u) ? 1u : ((mod3 == 2u && tid < 30u) ? 2u : 0u);
        return reinterpret_cast<G_CPTR(uint32_t)>(mrope_pos_va)[static_cast<uint64_t>(abs_pos) * 3ull + axis];
    }
    return static_cast<uint32_t>(static_cast<int32_t>(abs_pos) + rope_delta);
}

__device__ __forceinline__ void hix2_apply_partial_neox_mrope_128(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta,
    uint32_t rotary_dim,
    float rope_theta,
    float& x0,
    float& x1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const uint32_t rope_pos = hix2_qwen4_mrope_pos(tid, abs_pos, mrope_pos_va, mrope_len, rope_delta);
        hix2_apply_partial_neox_rope_128(tid, rope_pos, rotary_dim, rope_theta, x0, x1);
    }
}

__device__ __forceinline__ uint32_t hix2_nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float hix2_qwen4_qsa_qk_fp16_score_l2_w32(
    uint4 q4,
    uint4 k4,
    float attn_scale) {
    float dot = hix2_dot2_u32(q4.x, k4.x, 0.0f);
    dot = hix2_dot2_u32(q4.y, k4.y, dot);
    dot = hix2_dot2_u32(q4.z, k4.z, dot);
    dot = hix2_dot2_u32(q4.w, k4.w, dot);
    return (hix2_wave_sum_f32(dot) * attn_scale) * HIX2_LOG2E;
}

__device__ __forceinline__ void hix2_qwen4_qsa_online_accum_fp16_w32(
    float score_l2,
    uint4 v4,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8]) {
    const float new_m = fmaxf(m_i_log2, score_l2);
    const float alpha = hw_exp2_f32(m_i_log2 - new_m);
    const float w = hw_exp2_f32(score_l2 - new_m);
    const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float v0, v1;
        hix2_unpack_h2_word(vw[p], v0, v1);
        acc[2 * p + 0] = acc[2 * p + 0] * alpha + w * v0;
        acc[2 * p + 1] = acc[2 * p + 1] * alpha + w * v1;
    }
    l_i = l_i * alpha + w;
    m_i_log2 = new_m;
}

__device__ __forceinline__ float hix2_qwen4_qsa_qk_i8_score_l2_w32(
    uint4 q4,
    uint2 k8,
    uint32_t k_meta,
    float attn_scale) {
    float k_sc = 0.0f, k_zp = 0.0f;
    hix2_unpack_h2_word(k_meta, k_sc, k_zp);

    const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
    const uint32_t kw[2] = { k8.x, k8.y };
    float qk_raw = 0.0f;
    float q_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float q0, q1;
        hix2_unpack_h2_word(qw[p], q0, q1);
        const uint32_t kb = (kw[p >> 1] >> ((p & 1) * 16)) & 0xFFFFu;
        const float k0 = static_cast<float>(static_cast<int8_t>(kb & 0xFFu));
        const float k1 = static_cast<float>(static_cast<int8_t>((kb >> 8) & 0xFFu));
        qk_raw += q0 * k0 + q1 * k1;
        q_sum += q0 + q1;
    }
    return (hix2_wave_sum_f32(k_sc * qk_raw + k_zp * q_sum) * attn_scale) * HIX2_LOG2E;
}

__device__ __forceinline__ void hix2_qwen4_qsa_online_accum_i8_w32(
    float score_l2,
    uint2 v8,
    uint32_t v_meta,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8]) {
    float v_sc = 0.0f, v_zp = 0.0f;
    hix2_unpack_h2_word(v_meta, v_sc, v_zp);

    const float new_m = fmaxf(m_i_log2, score_l2);
    const float alpha = hw_exp2_f32(m_i_log2 - new_m);
    const float w = hw_exp2_f32(score_l2 - new_m);
    const float w_sc = w * v_sc;
    const float w_zp = w * v_zp;
    const uint32_t vw[2] = { v8.x, v8.y };
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t vb = (vw[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
        const float vi = static_cast<float>(static_cast<int8_t>(vb));
        acc[p] = fmaf(acc[p], alpha, fmaf(vi, w_sc, w_zp));
    }
    l_i = l_i * alpha + w;
    m_i_log2 = new_m;
}

template <bool SupportInt8 = true>
__device__ __forceinline__ void hix2_qwen4_qsa_attend_pos_w32(
    uint32_t kp,
    uint32_t kh,
    int lane,
    uint32_t block_size,
    bool blk16,
    bool is_fp16,
    float attn_scale,
    uint4 q4,
    uint64_t pool_recs,
    G_CPTR(uint32_t) blk_tbl,
    G_CPTR(uint8_t) kv_pool_bytes,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8]) {
    const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                             static_cast<uint64_t>(kh) * block_size + ps;
    if (!SupportInt8 || is_fp16) {
        G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(kv_pool_bytes) + rec_idx * 256u;
        G_CPTR(uint16_t) v_src = k_src + pool_recs * 256u;
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
        const float score_l2 = hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, k4, attn_scale);
        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
        hix2_qwen4_qsa_online_accum_fp16_w32(score_l2, v4, m_i_log2, l_i, acc);
    } else {
        constexpr uint64_t rec_bytes = 288ull; // 256B int8 + 8 * half2(scale, zero)
        const uint32_t grp = static_cast<uint32_t>(lane >> 2);
        G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * rec_bytes;
        G_CPTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
        const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(k_rec)[lane];
        const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
        const float score_l2 = hix2_qwen4_qsa_qk_i8_score_l2_w32(q4, k8, k_meta, attn_scale);
        const uint2 v8 = reinterpret_cast<G_CPTR(uint2)>(v_rec)[lane];
        const uint32_t v_meta = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + grp * 4u);
        hix2_qwen4_qsa_online_accum_i8_w32(score_l2, v8, v_meta, m_i_log2, l_i, acc);
    }
}

__device__ __forceinline__ void hix2_qwen4_qsa_gate_store_w32(
    uint64_t gate_va,
    uint64_t out_va,
    uint64_t q_elem_off,
    int lane,
    float inv_l,
    const float (&acc)[8]) {
    const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(gate_va) + q_elem_off)[lane];
    const uint32_t gw[4] = { g4.x, g4.y, g4.z, g4.w };
    uint32_t ow[4];
    #pragma unroll
    for (int p_i = 0; p_i < 4; ++p_i) {
        float g0, g1;
        hix2_unpack_h2_word(gw[p_i], g0, g1);
        const float sig0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
        const float sig1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
        ow[p_i] = hix2_pack_h2_bits((acc[2 * p_i + 0] * inv_l) * sig0, (acc[2 * p_i + 1] * inv_l) * sig1);
    }
    reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(out_va) + q_elem_off)[lane] =
        make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

constexpr uint32_t kQsaTileT = 8u;

union alignas(16) QsaKvTileLds {
    struct {
        uint4 k[kQsaTileT][32]; // 4096 B
        uint4 v[kQsaTileT][32]; // 4096 B
    } fp16;
    struct {
        uint2 k_i8[kQsaTileT][32];     // 2048 B
        uint2 v_i8[kQsaTileT][32];     // 2048 B
        uint32_t k_meta[kQsaTileT][8]; // 256 B
        uint32_t v_meta[kQsaTileT][8]; // 256 B
    } i8;
};

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_core_impl(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    QsaKvTileLds& s_kv,
    uint8_t (&s_valid)[kQsaTileT]) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = pos_start + t;
    const uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const uint64_t pool_recs = static_cast<uint64_t>(num_kv_heads) * block_size;
    const bool blk16 = (block_size == 16u);

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(block_table_va);
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va);

    const uint32_t causal_end = (p + 1u < seq_len_total) ? (p + 1u) : seq_len_total;
    const uint32_t R = compress_ratio;
    const bool r_pow2 = (R != 0u) && ((R & (R - 1u)) == 0u);
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const bool is_sp = (use_sparse != 0u);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t] : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) + static_cast<uint64_t>(t) * max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (r_pow2 ? ((p + 1u) >> r_shift) : ((p + 1u) / R)) * R;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;

    uint32_t start = 0u;
    uint32_t end = total_items;
    if constexpr (IsSplit) {
        const uint32_t chunk = (total_items + num_splits - 1u) / num_splits;
        start = sp * chunk;
        end = (start + chunk < total_items) ? (start + chunk) : total_items;
    }

    constexpr float kLn2 = 0.6931471805599453f;
    for (uint32_t g_base = 0u; g_base < gqa_ratio; g_base += kQsaTileT) {
        const uint32_t g = g_base + wave;
        const uint32_t h = kh * gqa_ratio + g;
        const bool active = (g < gqa_ratio) && (h < num_q_heads);

        uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint64_t q_off = (static_cast<uint64_t>(t) * num_q_heads + h) * 256u;
            q4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(q_va) + q_off)[lane];
        }
        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t base = start; base < end; base += kQsaTileT) {
            const uint32_t idx = base + wave;
            bool tok_ok = (idx < end);
            uint32_t kp = 0u;
            if (tok_ok) {
                if (!is_sp) {
                    kp = idx;
                } else if (idx < sel_items) {
                    const uint32_t s_i = r_pow2 ? (idx >> r_shift) : (idx / R);
                    const uint32_t u = r_pow2 ? (idx & (R - 1u)) : (idx - s_i * R);
                    kp = sb[s_i] * R + u;
                    tok_ok = (kp <= p) && (kp < seq_len_total);
                } else {
                    kp = tail_start + (idx - sel_items);
                }
            }
            if (lane == 0) s_valid[wave] = tok_ok ? 1u : 0u;
            if (tok_ok) {
                const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
                const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
                const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                                         static_cast<uint64_t>(kh) * block_size + ps;
                if constexpr (IsFp16) {
                    G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(kv_pool_bytes) + rec_idx * 256u;
                    G_CPTR(uint16_t) v_src = k_src + pool_recs * 256u;
                    s_kv.fp16.k[wave][lane] = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
                    s_kv.fp16.v[wave][lane] = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
                } else {
                    constexpr uint64_t rec_bytes = 288ull;
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * rec_bytes;
                    G_CPTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
                    s_kv.i8.k_i8[wave][lane] = reinterpret_cast<G_CPTR(uint2)>(k_rec)[lane];
                    s_kv.i8.v_i8[wave][lane] = reinterpret_cast<G_CPTR(uint2)>(v_rec)[lane];
                    if (lane < 8) {
                        s_kv.i8.k_meta[wave][lane] = reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u)[lane];
                        s_kv.i8.v_meta[wave][lane] = reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u)[lane];
                    }
                }
            }
            __syncthreads();

            const uint32_t rem = end - base;
            const uint32_t tile_n = (rem < kQsaTileT) ? rem : kQsaTileT;
            if (active) {
                if constexpr (IsFp16) {
                    for (uint32_t ti = 0u; ti < tile_n; ++ti) {
                        if (s_valid[ti] == 0u) continue;
                        const float score_l2 = hix2_qwen4_qsa_qk_fp16_score_l2_w32(
                            q4, s_kv.fp16.k[ti][lane], attn_scale);
                        __builtin_amdgcn_sched_barrier(0);
                        hix2_qwen4_qsa_online_accum_fp16_w32(
                            score_l2, s_kv.fp16.v[ti][lane], m_i_log2, l_i, acc);
                    }
                } else {
                    const uint32_t grp = static_cast<uint32_t>(lane >> 2);
                    for (uint32_t ti = 0u; ti < tile_n; ++ti) {
                        if (s_valid[ti] == 0u) continue;
                        const float score_l2 = hix2_qwen4_qsa_qk_i8_score_l2_w32(
                            q4, s_kv.i8.k_i8[ti][lane], s_kv.i8.k_meta[ti][grp], attn_scale);
                        __builtin_amdgcn_sched_barrier(0);
                        hix2_qwen4_qsa_online_accum_i8_w32(
                            score_l2, s_kv.i8.v_i8[ti][lane], s_kv.i8.v_meta[ti][grp], m_i_log2, l_i, acc);
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            if constexpr (!IsSplit) {
                const uint64_t q_off = (static_cast<uint64_t>(t) * num_q_heads + h) * 256u;
                const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                hix2_qwen4_qsa_gate_store_w32(gate_va, out_va, q_off, lane, inv_l, acc);
            } else {
                const uint64_t hs_idx = (static_cast<uint64_t>(t) * num_q_heads + h) * num_splits + sp;
                if (lane == 0) {
                    G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(partial_ml_va) + hs_idx * 2u;
                    ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                    ml[1] = l_i;
                }
                G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(
                    partial_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
            }
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_core(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint32_t kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va) {
    __shared__ QsaKvTileLds s_kv;
    __shared__ uint8_t s_valid[kQsaTileT];

    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qwen4_qsa_attn_core_impl<IsSplit, true>(
            t, kh, sp, num_splits, pos_start, seq_len_total, num_q_heads, num_kv_heads,
            block_size, compress_ratio, max_sel_blocks, use_sparse, attn_scale,
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va, s_kv, s_valid);
    } else {
        hix2_qwen4_qsa_attn_core_impl<IsSplit, false>(
            t, kh, sp, num_splits, pos_start, seq_len_total, num_q_heads, num_kv_heads,
            block_size, compress_ratio, max_sel_blocks, use_sparse, attn_scale,
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va, s_kv, s_valid);
    }
}

__device__ __forceinline__ void hix2_qwen4_idx_score_blocks_256(
    G_CPTR(uint16_t) q_idx,
    G_CPTR(uint16_t) k_comp,
    G_PTR(uint32_t) scores_u32,
    uint32_t n_vis,
    uint32_t idx_n_heads,
    float idx_scale,
    uint32_t tid,
    uint4* s_q) {
    if (idx_n_heads <= 4u) {
        const uint32_t total_q4 = idx_n_heads * 16u;
        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(q_idx);
        for (uint32_t idx = tid; idx < total_q4; idx += 256u) {
            s_q[idx] = q4_src[idx];
        }
        __syncthreads();

        const uint32_t sub = tid >> 4;
        const uint32_t slane = tid & 15u;
        for (uint32_t b = sub; b < n_vis; b += 16u) {
            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                const uint4 qv = s_q[h * 16u + slane];
                float dot = hix2_dot2_u32(qv.x, kv.x, 0.0f);
                dot = hix2_dot2_u32(qv.y, kv.y, dot);
                dot = hix2_dot2_u32(qv.z, kv.z, dot);
                dot = hix2_dot2_u32(qv.w, kv.w, dot);
                dot += hix2_shfl_xor_f32<8>(dot);
                dot += hix2_shfl_xor_f32<4>(dot);
                dot += hix2_shfl_xor_f32<2>(dot);
                dot += hix2_shfl_xor_f32<1>(dot);
                if (dot > 0.0f) sum_relu += dot;
            }
            if (slane == 0u) {
                scores_u32[b] = hix2_nonneg_f32_to_u32(sum_relu * idx_scale);
            }
        }
    } else {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            G_CPTR(uint4) kb4 = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u);
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                G_CPTR(uint4) qh4 = reinterpret_cast<G_CPTR(uint4)>(q_idx + static_cast<uint64_t>(h) * 128u);
                float dot = 0.0f;
                #pragma unroll 2
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const uint4 qv = qh4[d];
                    const uint4 kv = kb4[d];
                    dot = hix2_dot2_u32(qv.x, kv.x, dot);
                    dot = hix2_dot2_u32(qv.y, kv.y, dot);
                    dot = hix2_dot2_u32(qv.z, kv.z, dot);
                    dot = hix2_dot2_u32(qv.w, kv.w, dot);
                }
                if (dot > 0.0f) sum_relu += dot;
            }
            scores_u32[b] = hix2_nonneg_f32_to_u32(sum_relu * idx_scale);
        }
    }
    __syncthreads();
}

template <bool UseRegFastPath = true, typename IdPtr, typename WtPtr>
__device__ __forceinline__ void hix2_qwen4_router_select_wave0_ptrs(
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    float* s_logits) {
    if constexpr (UseRegFastPath) {
        if (ne <= 256u) {
            const uint32_t n_chunks = (ne + 31u) >> 5;
            float p_reg[8];
            float max_v = -1.0e30f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                const float v = (j < n_chunks && e < ne) ? s_logits[e] : -1.0e30f;
                p_reg[j] = v;
                max_v = fmaxf(max_v, v);
            }
            max_v = hix2_wave_max_f32(max_v);

            float sum_exp = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                const float ex = (j < n_chunks && e < ne) ? expf(p_reg[j] - max_v) : 0.0f;
                p_reg[j] = ex;
                sum_exp += ex;
            }
            sum_exp = hix2_wave_sum_f32(sum_exp);
            const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                p_reg[j] *= inv_exp;
            }

            uint32_t used_mask = 0u;
            float sum_w = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float bv = -1.0e30f;
                uint32_t be = 0xFFFFFFFFu;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t e = j * 32u + lane;
                    if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                        const float p = p_reg[j];
                        if (p > bv || (p == bv && e < be)) {
                            bv = p;
                            be = e;
                        }
                    }
                }
                hix2_argmax_step<16>(bv, be);
                hix2_argmax_step<8>(bv, be);
                hix2_argmax_step<4>(bv, be);
                hix2_argmax_step<2>(bv, be);
                hix2_argmax_step<1>(bv, be);
                if ((be & 31u) == lane && (be >> 5) < 16u) {
                    used_mask |= (1u << (be >> 5));
                }
                if (lane == 0u) {
                    out_ids[k] = be;
                    out_wts[k] = bv;
                    sum_w += bv;
                }
            }
            if (lane == 0u && norm_topk_prob != 0u) {
                const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    out_wts[k] *= inv;
                }
            }
            return;
        }
    }

    const uint32_t n_chunks = (ne + 31u) >> 5;
    float max_v = -1.0e30f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) {
            const float ex = expf(s_logits[e] - max_v);
            s_logits[e] = ex;
            sum_exp += ex;
        }
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_logits[e] *= inv_exp;
    }

    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float p = s_logits[e];
                if (p > bv || (p == bv && e < be)) {
                    bv = p;
                    be = e;
                }
            }
        }
        hix2_argmax_step<16>(bv, be);
        hix2_argmax_step<8>(bv, be);
        hix2_argmax_step<4>(bv, be);
        hix2_argmax_step<2>(bv, be);
        hix2_argmax_step<1>(bv, be);
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            const float w_sel = s_logits[be];
            out_wts[k] = w_sel;
            sum_w += w_sel;
        }
    }
    if (lane == 0u && norm_topk_prob != 0u) {
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts[k] *= inv;
        }
    }
}

template <bool UseRegFastPath = true>
__device__ __forceinline__ void hix2_qwen4_router_select_wave0(
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    float* s_logits) {
    hix2_qwen4_router_select_wave0_ptrs<UseRegFastPath>(
        reinterpret_cast<G_PTR(uint32_t)>(out_ids_va),
        reinterpret_cast<G_PTR(float)>(out_wts_va),
        ne, top_k, norm_topk_prob, lane, s_logits);
}

__device__ __forceinline__ uint16_t hix2_qwen4_gdn_norm_gate_elem(
    float yv,
    float inv_rms_y,
    float nw,
    float zv,
    uint32_t output_gate_type) {
    // CRITICAL: GDN RMSNormGated uses plain weight (NO +1), gated by output_gate_type.
    const float normed = (yv * inv_rms_y) * nw;
    const float sig_z = 1.0f / (1.0f + expf(-zv));
    const float gate = (output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
    return hix2_f2h_bits(normed * gate);
}

__device__ __forceinline__ void hix2_qwen4_ple_gate_stream(
    G_CPTR(uint16_t) h_in,
    G_CPTR(uint16_t) key,
    G_CPTR(uint16_t) val,
    G_CPTR(uint16_t) wk,
    G_CPTR(uint16_t) wq,
    G_CPTR(uint16_t) wc,
    G_PTR(uint16_t) gated_out,
    G_PTR(uint16_t) conv_in_out,
    uint32_t H,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const uint64_t align_mask =
        reinterpret_cast<uint64_t>(h_in) | reinterpret_cast<uint64_t>(key) |
        reinterpret_cast<uint64_t>(val) | reinterpret_cast<uint64_t>(wk) |
        reinterpret_cast<uint64_t>(wq) | reinterpret_cast<uint64_t>(wc) |
        reinterpret_cast<uint64_t>(gated_out) | reinterpret_cast<uint64_t>(conv_in_out);
    if (H <= 2048u && (H & 7u) == 0u && (align_mask & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        float kv[8], qv[8];
        float sq_k = 0.0f, sq_q = 0.0f;
        if (active) {
            const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(key)[tid];
            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(h_in)[tid];
            const uint32_t kw[4] = { k4.x, k4.y, k4.z, k4.w };
            const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                hix2_unpack_h2_word(kw[i], kv[2 * i], kv[2 * i + 1]);
                hix2_unpack_h2_word(qw[i], qv[2 * i], qv[2 * i + 1]);
                sq_k += kv[2 * i] * kv[2 * i] + kv[2 * i + 1] * kv[2 * i + 1];
                sq_q += qv[2 * i] * qv[2 * i] + qv[2 * i + 1] * qv[2 * i + 1];
            }
        }
        const float inv_H = 1.0f / static_cast<float>(H);
        const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) * inv_H + eps);
        const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) * inv_H + eps);

        float dot_kq = 0.0f;
        if (active) {
            const uint4 wk4 = reinterpret_cast<G_CPTR(uint4)>(wk)[tid];
            const uint4 wq4 = reinterpret_cast<G_CPTR(uint4)>(wq)[tid];
            const uint32_t wkw[4] = { wk4.x, wk4.y, wk4.z, wk4.w };
            const uint32_t wqw[4] = { wq4.x, wq4.y, wq4.z, wq4.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float wk0, wk1, wq0, wq1;
                hix2_unpack_h2_word(wkw[i], wk0, wk1);
                hix2_unpack_h2_word(wqw[i], wq0, wq1);
                const float kn0 = hix2_round_f16_f((kv[2 * i] * inv_k) * (1.0f + wk0));
                const float kn1 = hix2_round_f16_f((kv[2 * i + 1] * inv_k) * (1.0f + wk1));
                const float qn0 = hix2_round_f16_f((qv[2 * i] * inv_q) * (1.0f + wq0));
                const float qn1 = hix2_round_f16_f((qv[2 * i + 1] * inv_q) * (1.0f + wq1));
                dot_kq += kn0 * qn0 + kn1 * qn1;
            }
        }
        const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
        const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(d), 1.0e-6f));
        const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * mag) * HIX2_LOG2E));

        float gf[8];
        float sq_c = 0.0f;
        if (active) {
            const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(val)[tid];
            const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
            uint32_t gw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v0, v1;
                hix2_unpack_h2_word(vw[i], v0, v1);
                gw[i] = hix2_pack_h2_bits(g * v0, g * v1);
                hix2_unpack_h2_word(gw[i], gf[2 * i], gf[2 * i + 1]);
                sq_c += gf[2 * i] * gf[2 * i] + gf[2 * i + 1] * gf[2 * i + 1];
            }
            reinterpret_cast<G_PTR(uint4)>(gated_out)[tid] = make_uint4(gw[0], gw[1], gw[2], gw[3]);
        }
        const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) * inv_H + eps);
        if (active) {
            const uint4 wc4 = reinterpret_cast<G_CPTR(uint4)>(wc)[tid];
            const uint32_t wcw[4] = { wc4.x, wc4.y, wc4.z, wc4.w };
            uint32_t cw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float w0, w1;
                hix2_unpack_h2_word(wcw[i], w0, w1);
                cw[i] = hix2_pack_h2_bits(
                    (gf[2 * i] * inv_c) * (1.0f + w0),
                    (gf[2 * i + 1] * inv_c) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(conv_in_out)[tid] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
        }
        return;
    }

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float kv = hix2_h_bits2f(key[i]);
        const float qv = hix2_h_bits2f(h_in[i]);
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) / static_cast<float>(H) + eps);
    const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) / static_cast<float>(H) + eps);

    float dot_kq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float kn = hix2_round_f16_f((hix2_h_bits2f(key[i]) * inv_k) * (1.0f + hix2_h_bits2f(wk[i])));
        const float qn = hix2_round_f16_f((hix2_h_bits2f(h_in[i]) * inv_q) * (1.0f + hix2_h_bits2f(wq[i])));
        dot_kq += kn * qn;
    }
    const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * sqrtf(fmaxf(fabsf(d), 1.0e-6f))) * HIX2_LOG2E));

    float sq_c = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const uint16_t gb = hix2_f2h_bits(g * hix2_h_bits2f(val[i]));
        gated_out[i] = gb;
        const float gf = hix2_h_bits2f(gb);
        sq_c += gf * gf;
    }
    const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) / static_cast<float>(H) + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float gf = hix2_h_bits2f(gated_out[i]);
        conv_in_out[i] = hix2_f2h_bits((gf * inv_c) * (1.0f + hix2_h_bits2f(wc[i])));
    }
}

__device__ __forceinline__ void hix2_qwen4_ple_gate_conv_add_stream(
    G_PTR(uint16_t) __restrict__ h_io,
    G_CPTR(uint16_t) __restrict__ key,
    G_CPTR(uint16_t) __restrict__ val,
    G_CPTR(uint16_t) __restrict__ wk,
    G_CPTR(uint16_t) __restrict__ wq,
    G_CPTR(uint16_t) __restrict__ wc,
    G_CPTR(uint16_t) __restrict__ conv_w_base,
    G_PTR(uint16_t) __restrict__ conv_st_base,
    uint16_t* s_gated,
    uint16_t* s_conv_in,
    uint32_t H,
    uint32_t K,
    uint32_t dil,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const uint32_t nv4 = H >> 3;
    const bool active = tid < nv4;
    float kv[8], qv[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    if (active) {
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(key)[tid];
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(h_io)[tid];
        const uint32_t kw[4] = { k4.x, k4.y, k4.z, k4.w };
        const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            hix2_unpack_h2_word(kw[i], kv[2 * i], kv[2 * i + 1]);
            hix2_unpack_h2_word(qw[i], qv[2 * i], qv[2 * i + 1]);
            sq_k += kv[2 * i] * kv[2 * i] + kv[2 * i + 1] * kv[2 * i + 1];
            sq_q += qv[2 * i] * qv[2 * i] + qv[2 * i + 1] * qv[2 * i + 1];
        }
    }
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) * inv_H + eps);
    const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) * inv_H + eps);

    float dot_kq = 0.0f;
    if (active) {
        const uint4 wk4 = reinterpret_cast<G_CPTR(uint4)>(wk)[tid];
        const uint4 wq4 = reinterpret_cast<G_CPTR(uint4)>(wq)[tid];
        const uint32_t wkw[4] = { wk4.x, wk4.y, wk4.z, wk4.w };
        const uint32_t wqw[4] = { wq4.x, wq4.y, wq4.z, wq4.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wk0, wk1, wq0, wq1;
            hix2_unpack_h2_word(wkw[i], wk0, wk1);
            hix2_unpack_h2_word(wqw[i], wq0, wq1);
            const float kn0 = hix2_round_f16_f((kv[2 * i] * inv_k) * (1.0f + wk0));
            const float kn1 = hix2_round_f16_f((kv[2 * i + 1] * inv_k) * (1.0f + wk1));
            const float qn0 = hix2_round_f16_f((qv[2 * i] * inv_q) * (1.0f + wq0));
            const float qn1 = hix2_round_f16_f((qv[2 * i + 1] * inv_q) * (1.0f + wq1));
            dot_kq += kn0 * qn0 + kn1 * qn1;
        }
    }
    const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(d), 1.0e-6f));
    const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * mag) * HIX2_LOG2E));

    float gf[8];
    float sq_c = 0.0f;
    if (active) {
        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(val)[tid];
        const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
        uint32_t gw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0, v1;
            hix2_unpack_h2_word(vw[i], v0, v1);
            gw[i] = hix2_pack_h2_bits(g * v0, g * v1);
            hix2_unpack_h2_word(gw[i], gf[2 * i], gf[2 * i + 1]);
            sq_c += gf[2 * i] * gf[2 * i] + gf[2 * i + 1] * gf[2 * i + 1];
        }
        reinterpret_cast<uint4*>(s_gated)[tid] = make_uint4(gw[0], gw[1], gw[2], gw[3]);
    }
    const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) * inv_H + eps);
    if (active) {
        const uint4 wc4 = reinterpret_cast<G_CPTR(uint4)>(wc)[tid];
        const uint32_t wcw[4] = { wc4.x, wc4.y, wc4.z, wc4.w };
        uint32_t cw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w0, w1;
            hix2_unpack_h2_word(wcw[i], w0, w1);
            cw[i] = hix2_pack_h2_bits(
                (gf[2 * i] * inv_c) * (1.0f + w0),
                (gf[2 * i + 1] * inv_c) * (1.0f + w1));
        }
        reinterpret_cast<uint4*>(s_conv_in)[tid] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
    }
    __syncthreads();

    const bool cw_aligned = ((reinterpret_cast<uint64_t>(conv_w_base) & 7ull) == 0ull);
    #pragma nounroll
    for (uint32_t c = tid; c < H; c += 256u) {
        G_CPTR(uint16_t) __restrict__ conv_w = conv_w_base + static_cast<uint64_t>(c) * 4u;
        G_PTR(uint16_t) __restrict__ conv_st = conv_st_base + static_cast<uint64_t>(c) * 3u;
        const uint16_t ci_u16 = s_conv_in[c];
        const float ci_f = hix2_h_bits2f(ci_u16);
        const uint16_t h0 = conv_st[0];
        const uint16_t h1 = conv_st[1];
        const uint16_t h2 = conv_st[2];
        uint16_t cw0, cw1, cw2, cw3;
        if (cw_aligned) {
            const uint2 w2 = *reinterpret_cast<G_CPTR(uint2)>(conv_w);
            cw0 = static_cast<uint16_t>(w2.x & 0xFFFFu);
            cw1 = static_cast<uint16_t>(w2.x >> 16);
            cw2 = static_cast<uint16_t>(w2.y & 0xFFFFu);
            cw3 = static_cast<uint16_t>(w2.y >> 16);
        } else {
            cw0 = conv_w[0];
            cw1 = conv_w[1];
            cw2 = conv_w[2];
            cw3 = conv_w[3];
        }
        float y = 0.0f;
        y += hix2_h_bits2f(cw0) * hix2_h_bits2f(h0);
        y += hix2_h_bits2f(cw1) * hix2_h_bits2f(h1);
        y += hix2_h_bits2f(cw2) * hix2_h_bits2f(h2);
        y += hix2_h_bits2f(cw3) * ci_f;
        conv_st[0] = h1;
        conv_st[1] = h2;
        conv_st[2] = ci_u16;
        const float yr = hix2_round_f16_f(y);
        const float act = yr / (1.0f + expf(-yr));
        h_io[c] = hix2_f2h_bits(hix2_h_bits2f(h_io[c]) + hix2_h_bits2f(s_gated[c]) + act);
    }
}
