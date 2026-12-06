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
        const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 256u;
        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                 (static_cast<uint64_t>(kh) * args.block_size + slot) * 256u;
        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
        G_PTR(uint16_t) v_dst = k_dst + pool_stride;

        k_dst[tid] = hix2_f2h_bits(r0);
        k_dst[tid + 128u] = hix2_f2h_bits(r1);
        v_dst[tid] = v_ptr[tid];
        v_dst[tid + 128u] = v_ptr[tid + 128u];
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

    // Pass 0: score all visible compressed blocks once into scratch as sortable u32 keys.
    for (uint32_t b = tid; b < n_vis; b += 256u) {
        G_CPTR(uint16_t) kb = k_comp + static_cast<uint64_t>(b) * 128u;
        float sum_relu = 0.0f;
        for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
            G_CPTR(uint16_t) qh = q_idx + static_cast<uint64_t>(h) * 128u;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < 128u; ++d) {
                dot += hix2_h_bits2f(qh[d]) * hix2_h_bits2f(kb[d]);
            }
            if (dot > 0.0f) sum_relu += dot;
        }
        scores_u32[b] = nonneg_f32_to_u32(sum_relu * args.idx_scale);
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

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_attn_f16(Hix2Qwen4QsaAttnArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || h >= args.num_q_heads || args.head_dim != 256u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = args.pos_start + t;
    const uint32_t kh = h / (args.num_q_heads / args.num_kv_heads);

    __shared__ float s_red[4];

    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off;
    G_CPTR(uint16_t) gate_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va) + q_off;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(args.kv_pool_va);
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + q_off;

    const uint32_t q_u32 = reinterpret_cast<G_CPTR(uint32_t)>(q_ptr)[tid];
    const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 256u;
    const bool blk16 = (args.block_size == 16u);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    auto attend_pos = [&](uint32_t kp) {
        const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / args.block_size)];
        const uint32_t ps = blk16 ? (kp & 15u) : (kp % args.block_size);
        const uint64_t kv_off = static_cast<uint64_t>(pb) * 2u * pool_stride +
                                (static_cast<uint64_t>(kh) * args.block_size + ps) * 256u;
        G_CPTR(uint16_t) k_src = kv_pool + kv_off;
        G_CPTR(uint16_t) v_src = k_src + pool_stride;

        const uint32_t k_u32 = reinterpret_cast<G_CPTR(uint32_t)>(k_src)[tid];
        const float score = block_sum_128(hix2_dot2_u32(q_u32, k_u32, 0.0f), wave, lane, s_red) * args.attn_scale;

        const uint32_t v_u32 = reinterpret_cast<G_CPTR(uint32_t)>(v_src)[tid];
        const float v0 = hix2_h_bits2f(static_cast<uint16_t>(v_u32 & 0xFFFFu));
        const float v1 = hix2_h_bits2f(static_cast<uint16_t>(v_u32 >> 16));
        const float new_m = fmaxf(m_i, score);
        const float alpha = expf(m_i - new_m);
        const float w = expf(score - new_m);
        acc0 = acc0 * alpha + w * v0;
        acc1 = acc1 * alpha + w * v1;
        l_i = l_i * alpha + w;
        m_i = new_m;
    };

    if (args.use_sparse == 0u) {
        const uint32_t causal_end = (p + 1u < args.seq_len_total) ? (p + 1u) : args.seq_len_total;
        for (uint32_t kp = 0u; kp < causal_end; ++kp) {
            attend_pos(kp);
        }
    } else {
        const uint32_t R = args.compress_ratio;
        const uint32_t n_sel = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t];
        G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) +
                              static_cast<uint64_t>(t) * args.max_sel_blocks;
        for (uint32_t si = 0u; si < n_sel; ++si) {
            const uint32_t base_p = sb[si] * R;
            for (uint32_t u = 0u; u < R; ++u) {
                const uint32_t kp = base_p + u;
                if (kp <= p && kp < args.seq_len_total) attend_pos(kp);
            }
        }
        const uint32_t tail_start = ((p + 1u) / R) * R;
        const uint32_t causal_end = (p + 1u < args.seq_len_total) ? (p + 1u) : args.seq_len_total;
        for (uint32_t kp = tail_start; kp < causal_end; ++kp) {
            attend_pos(kp);
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const uint32_t g_u32 = reinterpret_cast<G_CPTR(uint32_t)>(gate_ptr)[tid];
    const float g0 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 & 0xFFFFu));
    const float g1 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 >> 16));
    const float sig0 = 1.0f / (1.0f + expf(-g0));
    const float sig1 = 1.0f / (1.0f + expf(-g1));
    const uint32_t o0 = static_cast<uint32_t>(hix2_f2h_bits((acc0 * inv_l) * sig0));
    const uint32_t o1 = static_cast<uint32_t>(hix2_f2h_bits((acc1 * inv_l) * sig1));
    reinterpret_cast<G_PTR(uint32_t)>(out_ptr)[tid] = o0 | (o1 << 16);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_attn_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.z);
    if (t >= args.m_tokens || h >= args.num_q_heads || sp >= args.num_splits || args.head_dim != 256u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = args.pos_start + t;
    const uint32_t kh = h / (args.num_q_heads / args.num_kv_heads);

    __shared__ float s_red[4];

    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(args.kv_pool_va);

    const uint32_t q_u32 = reinterpret_cast<G_CPTR(uint32_t)>(q_ptr)[tid];
    const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 256u;
    const bool blk16 = (args.block_size == 16u);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    auto attend_pos = [&](uint32_t kp) {
        const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / args.block_size)];
        const uint32_t ps = blk16 ? (kp & 15u) : (kp % args.block_size);
        const uint64_t kv_off = static_cast<uint64_t>(pb) * 2u * pool_stride +
                                (static_cast<uint64_t>(kh) * args.block_size + ps) * 256u;
        G_CPTR(uint16_t) k_src = kv_pool + kv_off;
        G_CPTR(uint16_t) v_src = k_src + pool_stride;

        const uint32_t k_u32 = reinterpret_cast<G_CPTR(uint32_t)>(k_src)[tid];
        const float score = block_sum_128(hix2_dot2_u32(q_u32, k_u32, 0.0f), wave, lane, s_red) * args.attn_scale;

        const uint32_t v_u32 = reinterpret_cast<G_CPTR(uint32_t)>(v_src)[tid];
        const float v0 = hix2_h_bits2f(static_cast<uint16_t>(v_u32 & 0xFFFFu));
        const float v1 = hix2_h_bits2f(static_cast<uint16_t>(v_u32 >> 16));
        const float new_m = fmaxf(m_i, score);
        const float alpha = expf(m_i - new_m);
        const float w = expf(score - new_m);
        acc0 = acc0 * alpha + w * v0;
        acc1 = acc1 * alpha + w * v1;
        l_i = l_i * alpha + w;
        m_i = new_m;
    };

    const uint32_t S = args.num_splits;
    const uint32_t causal_end = (p + 1u < args.seq_len_total) ? (p + 1u) : args.seq_len_total;
    if (args.use_sparse == 0u) {
        const uint32_t chunk = (causal_end + S - 1u) / S;
        const uint32_t start = sp * chunk;
        const uint32_t end = (start + chunk < causal_end) ? (start + chunk) : causal_end;
        for (uint32_t kp = start; kp < end; ++kp) {
            attend_pos(kp);
        }
    } else {
        const uint32_t R = args.compress_ratio;
        const uint32_t n_sel = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t];
        G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) +
                              static_cast<uint64_t>(t) * args.max_sel_blocks;
        const uint32_t sel_items = n_sel * R;
        const uint32_t tail_start = ((p + 1u) / R) * R;
        const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
        const uint32_t total_items = sel_items + tail_len;
        const uint32_t chunk = (total_items + S - 1u) / S;
        const uint32_t start = sp * chunk;
        const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;
        for (uint32_t idx = start; idx < end; ++idx) {
            uint32_t kp;
            if (idx < sel_items) {
                const uint32_t si = idx / R;
                const uint32_t u = idx - si * R;
                kp = sb[si] * R + u;
                if (kp > p || kp >= args.seq_len_total) continue;
            } else {
                kp = tail_start + (idx - sel_items);
            }
            attend_pos(kp);
        }
    }

    const uint64_t hs_idx = (static_cast<uint64_t>(t) * args.num_q_heads + h) * S + sp;
    if (tid == 0u) {
        G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(args.partial_ml_va) + hs_idx * 2u;
        ml[0] = m_i;
        ml[1] = l_i;
    }
    G_PTR(float) pacc = reinterpret_cast<G_PTR(float)>(args.partial_acc_va) + hs_idx * 256u;
    const uint32_t d_pair = tid * 2u;
    pacc[d_pair] = acc0;
    pacc[d_pair + 1u] = acc1;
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

    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
    const uint32_t g_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_va + q_off * 2ull)[tid];
    const float g0 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 & 0xFFFFu));
    const float g1 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 >> 16));
    const float sig0 = 1.0f / (1.0f + expf(-g0));
    const float sig1 = 1.0f / (1.0f + expf(-g1));
    const uint32_t o0 = static_cast<uint32_t>(hix2_f2h_bits((a0 * inv_l) * sig0));
    const uint32_t o1 = static_cast<uint32_t>(hix2_f2h_bits((a1 * inv_l) * sig1));
    reinterpret_cast<G_PTR(uint32_t)>(args.out_va + q_off * 2ull)[tid] = o0 | (o1 << 16);
}
