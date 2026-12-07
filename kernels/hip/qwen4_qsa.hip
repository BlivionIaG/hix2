#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"

#define block_sum_128 hix2_block_sum_128_f32
#define apply_partial_neox_rope_128 hix2_apply_partial_neox_rope_128
#define apply_partial_neox_mrope_128 hix2_apply_partial_neox_mrope_128
#define nonneg_f32_to_u32 hix2_nonneg_f32_to_u32

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_prep_f16(Hix2Qwen4QsaPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 256u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t half = args.rotary_dim >> 1;
    const uint32_t idx0 = (tid < half) ? tid : (half + tid);
    const uint32_t idx1 = (tid < half) ? (tid + half) : (128u + tid);

    __shared__ float s_red[4];

    if (by < args.num_q_heads) {
        const uint32_t h = by;
        const uint64_t qg_off = (static_cast<uint64_t>(t) * args.num_q_heads * 2u + h * 2u) * 256u;
        const uint64_t q_out_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_gate_va) + qg_off;
        G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_norm_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) + q_out_off;
        G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(args.gate_out_va) + q_out_off;

        g_out[tid] = g_ptr[tid];
        g_out[tid + 128u] = g_ptr[tid + 128u];

        const float x0 = hix2_h_bits2f(q_ptr[idx0]);
        const float x1 = hix2_h_bits2f(q_ptr[idx1]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        const uint32_t kh = by - args.num_q_heads;
        const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 256u;
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va) + kv_in_off;
        G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) + kv_in_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

        const float x0 = hix2_h_bits2f(k_ptr[idx0]);
        const float x1 = hix2_h_bits2f(k_ptr[idx1]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);

        const uint32_t blk = blk_tbl[pos / args.block_size];
        const uint32_t slot = pos % args.block_size;
        const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            const uint64_t pool_stride = pool_recs * 256u;
            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                     (static_cast<uint64_t>(kh) * args.block_size + slot) * 256u;
            G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
            G_PTR(uint16_t) v_dst = k_dst + pool_stride;

            k_dst[idx0] = hix2_f2h_bits(r0);
            k_dst[idx1] = hix2_f2h_bits(r1);
            v_dst[tid] = v_ptr[tid];
            v_dst[tid + 128u] = v_ptr[tid + 128u];
        } else {
            constexpr uint64_t rec_bytes = 288ull;
            const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                                       static_cast<uint64_t>(kh) * args.block_size + slot;
            G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va) + k_rec_idx * rec_bytes;
            G_PTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;

            hix2_kv_quant_group32_write(r0, idx0 >> 5, idx0 & 31u, 256u, k_rec);
            hix2_kv_quant_group32_write(r1, idx1 >> 5, idx1 & 31u, 256u, k_rec);
            const float v0 = hix2_h_bits2f(v_ptr[tid]);
            const float v1 = hix2_h_bits2f(v_ptr[tid + 128u]);
            hix2_kv_quant_group32_write(v0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), 256u, v_rec);
            hix2_kv_quant_group32_write(v1, static_cast<uint32_t>(wave) + 4u, static_cast<uint32_t>(lane), 256u, v_rec);
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_prep_f16(Hix2Qwen4QsaIdxPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by > args.idx_n_heads || args.idx_head_dim != 128u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t R = args.compress_ratio;
    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    const uint32_t half = args.rotary_dim >> 1;
    const bool a0 = (tid < half) || (tid >= args.rotary_dim);
    const bool a1 = (tid < half);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + half;

    __shared__ float s_red[4];

    if (by < args.idx_n_heads) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) +
                                 static_cast<uint64_t>(t) * in_row_stride + static_cast<uint64_t>(by) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_ln_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) +
                                (static_cast<uint64_t>(t) * args.idx_n_heads + by) * 128u;

        const float x0 = a0 ? hix2_h_bits2f(q_ptr[idx0]) : 0.0f;
        const float x1 = a1 ? hix2_h_bits2f(q_ptr[idx1]) : 0.0f;
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1]))) : 0.0f;
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) q_out[idx0] = hix2_f2h_bits(r0);
        if (a1) q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        if ((pos % R) != (R - 1u)) return;
        const uint32_t blk = pos / R;
        const uint32_t blk_start_pos = blk * R;
        G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
        G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(args.k_raw_ring_va);
        G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_ln_w_va);
        G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(args.k_comp_va) + static_cast<uint64_t>(blk) * 128u;

        float mean0 = 0.0f;
        float mean1 = 0.0f;
        for (uint32_t u = 0u; u < R; ++u) {
            const uint32_t pu = blk_start_pos + u;
            if (pu >= args.pos_start) {
                G_CPTR(uint16_t) row = qk_base + static_cast<uint64_t>(pu - args.pos_start) * in_row_stride;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            } else {
                G_CPTR(uint16_t) row = ring_base + static_cast<uint64_t>(u) * 128u;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            }
        }
        const float k0 = a0 ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
        const float k1 = a1 ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
        const float inv_rms = rsqrtf(block_sum_128(k0 * k0 + k1 * k1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx1]))) : 0.0f;
        // CRITICAL: RoPE uses the FIRST token position (4 * blk) of the compressed block.
        apply_partial_neox_mrope_128(tid, blk_start_pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) k_comp[idx0] = hix2_f2h_bits(r0);
        if (a1) k_comp[idx1] = hix2_f2h_bits(r1);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_ring_commit_f16(Hix2Qwen4QsaIdxPrepArgs args) {
    if (blockIdx.x != 0 || args.idx_head_dim != 128u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t R = args.compress_ratio;
    const uint32_t pos_end = args.pos_start + args.m_tokens;
    const uint32_t tail_start = (pos_end / R) * R;
    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
    G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(args.k_raw_ring_va);

    for (uint32_t pu = tail_start; pu < pos_end; ++pu) {
        if (pu >= args.pos_start) {
            ring_base[static_cast<uint64_t>(pu % R) * 128u + tid] =
                qk_base[static_cast<uint64_t>(pu - args.pos_start) * in_row_stride + tid];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_idx_topk(Hix2Qwen4QsaIdxTopkArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t p = args.pos_start + t;
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
    const uint32_t max_sel = args.max_sel_blocks;

    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * max_sel;
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(args.sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    alignas(16) __shared__ uint4 s_q[4][16];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_ok;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_gt_count;

    const uint32_t scratch_stride = args.seq_len_total / args.compress_ratio + 1u;
    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va) +
                             static_cast<uint64_t>(t) * args.idx_n_heads * 128u;
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(args.k_comp_va);
    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(args.scores_scratch_va) +
                                 static_cast<uint64_t>(t) * scratch_stride;

    hix2_qwen4_idx_score_blocks_256(
        q_idx, k_comp, scores_u32, n_vis, args.idx_n_heads, args.idx_scale, tid, &s_q[0][0]);

    hix2_radix_topk_compact_u32_256(
        scores_u32, n_vis, max_sel, tid, sel_blocks, sel_counts + t,
        s_hist, &s_prefix_ok, &s_thresh, &s_gt_count);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_attn_f16(Hix2Qwen4QsaAttnArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u || args.num_kv_heads == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = args.pos_start + t;
    const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
    const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
    const bool blk16 = (args.block_size == 16u);
    const bool is_fp16 = (args.kv_mode == HIX2_KV_MODE_FP16);

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(args.kv_pool_va);

    const uint32_t causal_end = (p + 1u < args.seq_len_total) ? (p + 1u) : args.seq_len_total;
    const uint32_t R = args.compress_ratio;
    const bool is_sp = (args.use_sparse != 0u);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t] : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * args.max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = ((p + 1u) / R) * R;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;
    const uint32_t init_sb_base = (is_sp && sel_items > 0u) ? (sb[0] * R) : 0u;

    for (uint32_t g = wave; g < gqa_ratio; g += 8u) {
        const uint32_t h = kh * gqa_ratio + g;
        if (h >= args.num_q_heads) break;

        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off)[lane];
        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint32_t si = 0u;
        uint32_t u = 0u;
        uint32_t cur_sb_base = init_sb_base;
        for (uint32_t idx = 0u; idx < total_items; ++idx) {
            uint32_t kp;
            if (!is_sp) {
                kp = idx;
            } else if (idx < sel_items) {
                kp = cur_sb_base + u;
                if (++u == R) {
                    u = 0u;
                    ++si;
                    if (idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                }
                if (kp > p || kp >= args.seq_len_total) continue;
            } else {
                kp = tail_start + (idx - sel_items);
            }
            hix2_qwen4_qsa_attend_pos_w32<true>(
                kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4,
                pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
        }

        const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
        hix2_qwen4_qsa_gate_store_w32(args.gate_va, args.out_va, q_off, lane, inv_l, acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_attn_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.z);
    if (t >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits || args.head_dim != 256u || args.num_kv_heads == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = args.pos_start + t;
    const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
    const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
    const bool blk16 = (args.block_size == 16u);
    const bool is_fp16 = (args.kv_mode == HIX2_KV_MODE_FP16);

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(args.kv_pool_va);

    const uint32_t S = args.num_splits;
    const uint32_t causal_end = (p + 1u < args.seq_len_total) ? (p + 1u) : args.seq_len_total;
    const uint32_t R = args.compress_ratio;
    const bool is_sp = (args.use_sparse != 0u);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t] : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * args.max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = ((p + 1u) / R) * R;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;
    const uint32_t chunk = (total_items + S - 1u) / S;
    const uint32_t start = sp * chunk;
    const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;
    const uint32_t init_si = (is_sp && start < sel_items) ? (start / R) : 0u;
    const uint32_t init_u = (is_sp && start < sel_items) ? (start - init_si * R) : 0u;
    const uint32_t init_sb_base = (is_sp && start < sel_items) ? (sb[init_si] * R) : 0u;

    constexpr float kLn2 = 0.6931471805599453f;
    for (uint32_t g = wave; g < gqa_ratio; g += 8u) {
        const uint32_t h = kh * gqa_ratio + g;
        if (h >= args.num_q_heads) break;

        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(q_ptr)[lane];

        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint32_t si = init_si;
        uint32_t u = init_u;
        uint32_t cur_sb_base = init_sb_base;
        for (uint32_t idx = start; idx < end; ++idx) {
            uint32_t kp;
            if (!is_sp) {
                kp = idx;
            } else if (idx < sel_items) {
                kp = cur_sb_base + u;
                if (++u == R) {
                    u = 0u;
                    ++si;
                    if (idx + 1u < end && idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                }
                if (kp > p || kp >= args.seq_len_total) continue;
            } else {
                kp = tail_start + (idx - sel_items);
            }
            hix2_qwen4_qsa_attend_pos_w32<true>(
                kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4,
                pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
        }

        const uint64_t hs_idx = (static_cast<uint64_t>(t) * args.num_q_heads + h) * S + sp;
        if (lane == 0) {
            G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(args.partial_ml_va) + hs_idx * 2u;
            ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
            ml[1] = l_i;
        }
        G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(args.partial_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
        pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
        pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_attn_reduce_f16(Hix2Qwen4QsaAttnReduceArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || h >= args.num_q_heads || args.head_dim != 256u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t S = args.num_splits;
    const uint64_t base_hs = (static_cast<uint64_t>(t) * args.num_q_heads + h) * S;
    G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(args.partial_ml_va) + base_hs * 2u;
    G_CPTR(float) acc_base = reinterpret_cast<G_CPTR(float)>(args.partial_acc_va) + base_hs * 256u;

    float g_m = -1.0e30f;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f && m_s > g_m) g_m = m_s;
    }

    float tot_l = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    const uint32_t d_pair = tid * 2u;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = expf(m_s - g_m);
            tot_l += w * l_s;
            G_CPTR(float) pa = acc_base + static_cast<uint64_t>(sp) * 256u;
            a0 += w * pa[d_pair];
            a1 += w * pa[d_pair + 1u];
        }
    }

    const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
    const uint32_t g_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_va + q_off * 2ull)[tid];
    const float g0 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 & 0xFFFFu));
    const float g1 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 >> 16));
    const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
    const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
    const uint32_t o0 = static_cast<uint32_t>(hix2_f2h_bits((a0 * inv_l) * sig0));
    const uint32_t o1 = static_cast<uint32_t>(hix2_f2h_bits((a1 * inv_l) * sig1));
    reinterpret_cast<G_PTR(uint32_t)>(args.out_va + q_off * 2ull)[tid] = o0 | (o1 << 16);
}
