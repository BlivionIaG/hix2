#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

__device__ __forceinline__ float block_sum_128(float v, int wave, int lane, float* s_red) {
    v = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    const float sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ void apply_partial_neox_rope_128(
    const float* s_in,
    uint32_t dim,
    uint32_t tid,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta,
    float& out0,
    float& out1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        const float a = s_in[tid];
        const float b = s_in[tid + half];
        out0 = a * cs - b * sn;
    } else if (tid < rotary_dim) {
        const uint32_t j = tid - half;
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        const float a = s_in[j];
        const float b = s_in[j + half];
        out0 = a * sn + b * cs;
    } else {
        out0 = s_in[tid];
    }
    if (dim > 128u) {
        out1 = s_in[tid + 128u];
    }
}

__device__ __forceinline__ uint32_t nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ void qsa_quant_group32_write(
    float v,
    uint32_t grp,
    uint32_t lane,
    G_PTR(uint8_t) rec) {
    float lo = v;
    float hi = v;
    lo = fminf(lo, hix2_shfl_xor_f32<16>(lo)); hi = fmaxf(hi, hix2_shfl_xor_f32<16>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<8>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<8>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<4>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<4>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<2>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<2>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<1>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<1>(hi));

    const float zero = 0.5f * (lo + hi);
    const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
    const uint32_t meta_word = hix2_pack_h2_bits(scale, zero);
    float s_q = 0.0f, z_q = 0.0f;
    hix2_unpack_h2_word(meta_word, s_q, z_q);
    int qi = static_cast<int>(rintf((v - z_q) / s_q));
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        __shfl(qb, static_cast<int>(base_l + 0u), 32) |
        (__shfl(qb, static_cast<int>(base_l + 1u), 32) << 8) |
        (__shfl(qb, static_cast<int>(base_l + 2u), 32) << 16) |
        (__shfl(qb, static_cast<int>(base_l + 3u), 32) << 24);

    if (lane < 8u) {
        reinterpret_cast<G_PTR(uint32_t)>(rec + grp * 32u)[lane] = packed4;
    }
    if (lane == 0u) {
        *reinterpret_cast<G_PTR(uint32_t)>(rec + 256u + grp * 4u) = meta_word;
    }
}

__device__ __forceinline__ void qsa_attend_pos_w32(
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
    float& m_i,
    float& l_i,
    float (&acc)[8]) {
    const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                             static_cast<uint64_t>(kh) * block_size + ps;
    if (is_fp16) {
        G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(kv_pool_bytes) + rec_idx * 256u;
        G_CPTR(uint16_t) v_src = k_src + pool_recs * 256u;
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
        float dot = hix2_dot2_u32(q4.x, k4.x, 0.0f);
        dot = hix2_dot2_u32(q4.y, k4.y, dot);
        dot = hix2_dot2_u32(q4.z, k4.z, dot);
        dot = hix2_dot2_u32(q4.w, k4.w, dot);
        const float score = hix2_wave_sum_f32(dot) * attn_scale;

        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
        const float new_m = fmaxf(m_i, score);
        const float alpha = expf(m_i - new_m);
        const float w = expf(score - new_m);
        const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0, v1;
            hix2_unpack_h2_word(vw[p], v0, v1);
            acc[2 * p + 0] = acc[2 * p + 0] * alpha + w * v0;
            acc[2 * p + 1] = acc[2 * p + 1] * alpha + w * v1;
        }
        l_i = l_i * alpha + w;
        m_i = new_m;
    } else {
        constexpr uint64_t rec_bytes = 288ull; // 256B int8 + 8 * half2(scale, zero)
        const uint32_t grp = static_cast<uint32_t>(lane >> 2);
        G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * rec_bytes;
        G_CPTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
        const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(k_rec)[lane];
        const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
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
        const float score = hix2_wave_sum_f32(k_sc * qk_raw + k_zp * q_sum) * attn_scale;

        const uint2 v8 = reinterpret_cast<G_CPTR(uint2)>(v_rec)[lane];
        const uint32_t v_meta = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + grp * 4u);
        float v_sc = 0.0f, v_zp = 0.0f;
        hix2_unpack_h2_word(v_meta, v_sc, v_zp);
        const float new_m = fmaxf(m_i, score);
        const float alpha = expf(m_i - new_m);
        const float w = expf(score - new_m);
        const uint32_t vw[2] = { v8.x, v8.y };
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t vb = (vw[p >> 1] >> ((p & 1) * 16)) & 0xFFFFu;
            const float v0 = static_cast<float>(static_cast<int8_t>(vb & 0xFFu)) * v_sc + v_zp;
            const float v1 = static_cast<float>(static_cast<int8_t>((vb >> 8) & 0xFFu)) * v_sc + v_zp;
            acc[2 * p + 0] = acc[2 * p + 0] * alpha + w * v0;
            acc[2 * p + 1] = acc[2 * p + 1] * alpha + w * v1;
        }
        l_i = l_i * alpha + w;
        m_i = new_m;
    }
}

} // namespace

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

    __shared__ float s_x[256];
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

        const float x0 = hix2_h_bits2f(q_ptr[tid]);
        const float x1 = hix2_h_bits2f(q_ptr[tid + 128u]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        s_x[tid] = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[tid])));
        s_x[tid + 128u] = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[tid + 128u])));
        __syncthreads();

        float r0 = 0.0f, r1 = 0.0f;
        apply_partial_neox_rope_128(s_x, 256u, tid, pos, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[tid] = hix2_f2h_bits(r0);
        q_out[tid + 128u] = hix2_f2h_bits(r1);
    } else {
        const uint32_t kh = by - args.num_q_heads;
        const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 256u;
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va) + kv_in_off;
        G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) + kv_in_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

        const float x0 = hix2_h_bits2f(k_ptr[tid]);
        const float x1 = hix2_h_bits2f(k_ptr[tid + 128u]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        s_x[tid] = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[tid])));
        s_x[tid + 128u] = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[tid + 128u])));
        __syncthreads();

        float r0 = 0.0f, r1 = 0.0f;
        apply_partial_neox_rope_128(s_x, 256u, tid, pos, args.rotary_dim, args.rope_theta, r0, r1);

        const uint32_t blk = blk_tbl[pos / args.block_size];
        const uint32_t slot = pos % args.block_size;
        const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            const uint64_t pool_stride = pool_recs * 256u;
            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                     (static_cast<uint64_t>(kh) * args.block_size + slot) * 256u;
            G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
            G_PTR(uint16_t) v_dst = k_dst + pool_stride;

            k_dst[tid] = hix2_f2h_bits(r0);
            k_dst[tid + 128u] = hix2_f2h_bits(r1);
            v_dst[tid] = v_ptr[tid];
            v_dst[tid + 128u] = v_ptr[tid + 128u];
        } else {
            constexpr uint64_t rec_bytes = 288ull;
            const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                                       static_cast<uint64_t>(kh) * args.block_size + slot;
            G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va) + k_rec_idx * rec_bytes;
            G_PTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;

            qsa_quant_group32_write(r0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), k_rec);
            qsa_quant_group32_write(r1, static_cast<uint32_t>(wave) + 4u, static_cast<uint32_t>(lane), k_rec);
            const float v0 = hix2_h_bits2f(v_ptr[tid]);
            const float v1 = hix2_h_bits2f(v_ptr[tid + 128u]);
            qsa_quant_group32_write(v0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), v_rec);
            qsa_quant_group32_write(v1, static_cast<uint32_t>(wave) + 4u, static_cast<uint32_t>(lane), v_rec);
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

    __shared__ float s_x[128];
    __shared__ float s_red[4];

    if (by < args.idx_n_heads) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) +
                                 static_cast<uint64_t>(t) * in_row_stride + static_cast<uint64_t>(by) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_ln_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) +
                                (static_cast<uint64_t>(t) * args.idx_n_heads + by) * 128u;

        const float xv = hix2_h_bits2f(q_ptr[tid]);
        const float inv_rms = rsqrtf(block_sum_128(xv * xv, wave, lane, s_red) / 128.0f + args.eps);
        s_x[tid] = hix2_round_f16_f((xv * inv_rms) * (1.0f + hix2_h_bits2f(nw[tid])));
        __syncthreads();

        float r0 = 0.0f, r1_unused = 0.0f;
        apply_partial_neox_rope_128(s_x, 128u, tid, pos, args.rotary_dim, args.rope_theta, r0, r1_unused);
        q_out[tid] = hix2_f2h_bits(r0);
    } else {
        if ((pos % R) != (R - 1u)) return;
        const uint32_t blk = pos / R;
        const uint32_t blk_start_pos = blk * R;
        G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
        G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(args.k_raw_ring_va);
        G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_ln_w_va);
        G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(args.k_comp_va) + static_cast<uint64_t>(blk) * 128u;

        float mean_v = 0.0f;
        for (uint32_t u = 0u; u < R; ++u) {
            const uint32_t pu = blk_start_pos + u;
            uint16_t raw_b = 0u;
            if (pu >= args.pos_start) {
                raw_b = qk_base[static_cast<uint64_t>(pu - args.pos_start) * in_row_stride + tid];
            } else {
                raw_b = ring_base[static_cast<uint64_t>(u) * 128u + tid];
            }
            mean_v += hix2_h_bits2f(raw_b);
        }
        const float kv = hix2_round_f16_f(mean_v / static_cast<float>(R));
        const float inv_rms = rsqrtf(block_sum_128(kv * kv, wave, lane, s_red) / 128.0f + args.eps);
        s_x[tid] = hix2_round_f16_f((kv * inv_rms) * (1.0f + hix2_h_bits2f(kw[tid])));
        __syncthreads();

        float r0 = 0.0f, r1_unused = 0.0f;
        // CRITICAL: RoPE uses the FIRST token position (4 * blk) of the compressed block.
        apply_partial_neox_rope_128(s_x, 128u, tid, blk_start_pos, args.rotary_dim, args.rope_theta, r0, r1_unused);
        k_comp[tid] = hix2_f2h_bits(r0);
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

    // Pass 0: cache q_idx in LDS and score each compressed block coalesced (16 lanes/block, k_comp read once).
    if (args.idx_n_heads <= 4u) {
        const uint32_t total_q4 = args.idx_n_heads * 16u;
        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(q_idx);
        for (uint32_t idx = tid; idx < total_q4; idx += 256u) {
            s_q[idx >> 4][idx & 15u] = q4_src[idx];
        }
        __syncthreads();

        const uint32_t sub = tid >> 4;
        const uint32_t slane = tid & 15u;
        for (uint32_t b = sub; b < n_vis; b += 16u) {
            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
                const uint4 qv = s_q[h][slane];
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
                scores_u32[b] = nonneg_f32_to_u32(sum_relu * args.idx_scale);
            }
        }
    } else {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            G_CPTR(uint4) kb4 = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u);
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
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
            scores_u32[b] = nonneg_f32_to_u32(sum_relu * args.idx_scale);
        }
    }
    __syncthreads();

    // 4-pass MSB-first 8-bit radix select for the K-th largest key.
    if (tid == 0u) {
        s_prefix_ok = 0u;
        s_thresh = 0u;
    }
    __syncthreads();

    uint32_t rem_k = max_sel;
    uint32_t prefix = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t b = tid; b < n_vis; b += 256u) {
            const uint32_t key = scores_u32[b];
            if ((key & mask) == prefix) {
                const uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint32_t cnt = s_hist[bkt];
                if (acc + cnt >= rem_k) {
                    chosen = static_cast<uint32_t>(bkt);
                    s_prefix_ok = rem_k - acc;
                    break;
                }
                acc += cnt;
            }
            s_thresh = prefix | (chosen << shift);
        }
        __syncthreads();
        prefix = s_thresh;
        rem_k = s_prefix_ok;
    }

    const uint32_t thresh = s_thresh;
    // Count strictly > thresh over contiguous chunks so compacted sel_blocks order is deterministic.
    const uint32_t chunk = (n_vis + 255u) / 256u;
    const uint32_t b0 = tid * chunk;
    const uint32_t b1 = (b0 + chunk < n_vis) ? (b0 + chunk) : n_vis;
    uint32_t local_gt = 0u;
    for (uint32_t b = b0; b < b1; ++b) {
        if (scores_u32[b] > thresh) ++local_gt;
    }
    s_hist[tid] = local_gt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t cnt = s_hist[i];
            s_hist[i] = acc;
            acc += cnt;
        }
        s_gt_count = acc;
        sel_counts[t] = max_sel;
    }
    __syncthreads();

    // Collect strictly > thresh in ascending block order via per-thread prefix offset.
    uint32_t pos_out = s_hist[tid];
    for (uint32_t b = b0; b < b1; ++b) {
        if (scores_u32[b] > thresh && pos_out < max_sel) {
            sel_blocks[pos_out++] = b;
        }
    }
    __syncthreads();

    // Collect deterministic ascending ties (== thresh) sequentially to avoid tie race.
    if (tid == 0u) {
        uint32_t cursor = s_gt_count;
        for (uint32_t b = 0u; b < n_vis && cursor < max_sel; ++b) {
            if (scores_u32[b] == thresh) {
                sel_blocks[cursor++] = b;
            }
        }
    }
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
        float m_i = -1.0e30f;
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
            qsa_attend_pos_w32(kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i, l_i, acc);
        }

        const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
        const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va) + q_off)[lane];
        const uint32_t gw[4] = { g4.x, g4.y, g4.z, g4.w };
        uint32_t ow[4];
        #pragma unroll
        for (int p_i = 0; p_i < 4; ++p_i) {
            float g0, g1;
            hix2_unpack_h2_word(gw[p_i], g0, g1);
            const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
            const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
            ow[p_i] = hix2_pack_h2_bits((acc[2 * p_i + 0] * inv_l) * sig0, (acc[2 * p_i + 1] * inv_l) * sig1);
        }
        reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + q_off)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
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

    for (uint32_t g = wave; g < gqa_ratio; g += 8u) {
        const uint32_t h = kh * gqa_ratio + g;
        if (h >= args.num_q_heads) break;

        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(q_ptr)[lane];

        float m_i = -1.0e30f;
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
            qsa_attend_pos_w32(kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i, l_i, acc);
        }

        const uint64_t hs_idx = (static_cast<uint64_t>(t) * args.num_q_heads + h) * S + sp;
        if (lane == 0) {
            G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(args.partial_ml_va) + hs_idx * 2u;
            ml[0] = m_i;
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
