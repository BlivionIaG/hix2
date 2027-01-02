// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 3.2 & 4.0 kernels for Mistral-5-Nano
// (`Mistral5ForCausalLM`, 95B-A7B): Wide Residual (3 streams), GDP (k=4 conv,
// 3-step Householder delta rule), DSA Sparse MQA (NoPE, hd=256, n_kv=1) +
// Indexer Top-K, Shortcut Latent MoE routing/reduce, GLP steering, and fused
// WideRead/Write+RMSNorm+FWHT/FITQ2 activation quantization.
//
// Full symbol & ABI parity with `kernels/hip/mistral5/mistral5_ops.hip`.
// Reuses `hix2_metal_common.h`, `hix2_metal_fwht.h`, `hix2_metal_reduce.h`,
// `mistral5/hix2_mistral5_abi.h`, and `common/hix2_glp_abi.h`.
// Every threadgroup allocation stays strictly <= 24 KiB (Apple Silicon 32 KiB limit).

#include "hix2_metal_common.h"
#include "hix2_metal_fwht.h"
#include "hix2_metal_reduce.h"
#include "common/hix2_glp_abi.h"
#include "mistral5/hix2_mistral5_abi.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

namespace hix2_m5 {

using namespace hix2_metal;

static inline float m5_sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

static inline float m5_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return metal::log(1.0f + metal::exp(x));
}

static inline float m5_silu_f32(float x) {
    return x * m5_sigmoid_f32(x);
}

static inline uint32_t m5_float_to_ord(float f) {
    const uint32_t u = as_type<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline uint16_t m5_gdp_conv4_step(
    float w0, float w1, float w2, float w3,
    thread uint16_t& h0, thread uint16_t& h1, thread uint16_t& h2, uint16_t x_b) {
    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
    h0 = h1;
    h1 = h2;
    h2 = x_b;
    return hix2_f2h_bits(m5_silu_f32(y));
}

static inline uint32_t m5_apply_sign_word_u32(float v, uint32_t word, uint32_t idx) {
    const uint32_t sbit = ((word >> (idx & 31u)) & 1u) << 31;
    return as_type<uint32_t>(v) ^ sbit;
}

static inline void m5_kv_blk_pos(
    uint64_t block_table_va,
    uint32_t pos,
    thread uint32_t& blk,
    thread uint32_t& off) {
    blk = (block_table_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(block_table_va)[pos >> 4]
        : (pos >> 4);
    off = pos & 15u;
}

static inline uint64_t m5_kv_i8_blk_stride(uint32_t dim) {
    return uint64_t(dim) * 17ull;
}

static inline uint64_t m5_kv_blk_bytes(uint32_t head_dim, bool int8_kv) {
    return int8_kv ? m5_kv_i8_blk_stride(head_dim) : (uint64_t(head_dim) * 32ull);
}

template <bool INT8_KV>
static inline void m5_kv_read_blk_addrs(
    uint64_t k_cache_va,
    uint64_t v_cache_va,
    uint64_t host_kv_va,
    uint64_t res_va,
    uint32_t head_dim,
    uint32_t blk,
    thread uint64_t& k_blk_va,
    thread uint64_t& v_blk_va) {
    const uint64_t kv_blk_b = m5_kv_blk_bytes(head_dim, INT8_KV);
    if (res_va == 0ull) {
        const uint64_t off_b = uint64_t(blk) * kv_blk_b;
        k_blk_va = k_cache_va + off_b;
        v_blk_va = v_cache_va + off_b;
        return;
    }
    const int32_t slot = atomic_load_explicit(
        reinterpret_cast<device const atomic_int*>(res_va) + blk,
        memory_order_relaxed);
    const uint64_t base = (slot >= 0)
        ? (k_cache_va + uint64_t(slot) * (kv_blk_b * 2ull))
        : (host_kv_va + uint64_t(blk) * (kv_blk_b * 2ull));
    k_blk_va = base;
    v_blk_va = base + kv_blk_b;
}

static inline uint2 m5_i8x4_to_h2(uint32_t w4, uint16_t sc_h) {
    const float sc = hix2_h_bits2f(sc_h);
    const char4 c = as_type<char4>(w4);
    return uint2(hix2_pack_h2_bits(float(c.x) * sc, float(c.y) * sc),
                 hix2_pack_h2_bits(float(c.z) * sc, float(c.w) * sc));
}

static inline bool m5_glp_token_prepare(
    uint32_t tok,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t layer_idx,
    uint64_t x_io_va,
    uint64_t tok_alphas_va,
    uint64_t tok_layer_masks_va,
    float alpha_default,
    bool allow_zero_alpha) {
    if (tok >= m_tokens || hidden_size == 0u || layer_idx >= HIX2_GLP_MAX_LAYERS || x_io_va == 0ull) {
        return false;
    }
    if (tok_layer_masks_va != 0ull) {
        device const uint64_t* mask_ptr =
            reinterpret_cast<device const uint64_t*>(tok_layer_masks_va) +
            uint64_t(tok) * HIX2_GLP_LAYER_MASK_WORDS +
            uint64_t(layer_idx >> 6u);
        if (((*mask_ptr >> (layer_idx & 63u)) & 1ull) == 0ull) return false;
    }
    const float alpha_t = (tok_alphas_va != 0ull)
        ? reinterpret_cast<device const float*>(tok_alphas_va)[tok]
        : alpha_default;
    if (!allow_zero_alpha && alpha_t == 0.0f) return false;
    return true;
}

static inline void m5_conv2d_causal_silu_k4(
    uint64_t in_va,
    uint64_t out_va,
    uint64_t w_va,
    uint64_t state_va,
    uint32_t m_tokens,
    uint32_t channels,
    uint32_t chunk_t,
    uint3 tg_id,
    uint tid) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t t0 = tg_id.y * chunk_t;
    if (c >= channels || t0 >= m_tokens) return;
    const uint32_t t1 = metal::min(m_tokens, t0 + chunk_t);

    device const uint16_t* x_p = reinterpret_cast<device const uint16_t*>(in_va);
    device uint16_t* y_p = reinterpret_cast<device uint16_t*>(out_va);
    device const uint16_t* cw = reinterpret_cast<device const uint16_t*>(w_va) + uint64_t(c) * 4u;
    device const uint16_t* st = reinterpret_cast<device const uint16_t*>(state_va) + uint64_t(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    auto load_x = [&](int32_t ti) -> float {
        if (ti < 0) {
            const int32_t si = 3 + ti;
            return (si >= 0 && si < 3 && state_va != 0ull) ? hix2_h_bits2f(st[si]) : 0.0f;
        }
        return hix2_h_bits2f(x_p[uint64_t(ti) * channels + c]);
    };

    float x0 = load_x(int32_t(t0) - 3);
    float x1 = load_x(int32_t(t0) - 2);
    float x2 = load_x(int32_t(t0) - 1);
    for (uint32_t t = t0; t < t1; ++t) {
        const float x3 = hix2_h_bits2f(x_p[uint64_t(t) * channels + c]);
        const float y = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        y_p[uint64_t(t) * channels + c] = hix2_f2h_bits(m5_silu_f32(y));
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

static inline void m5_conv2d_state_commit_k4(
    uint64_t in_va,
    uint64_t state_va,
    uint32_t m_tokens,
    uint32_t channels,
    uint3 tg_id,
    uint tid) {
    const uint32_t c = tg_id.x * 256u + tid;
    if (c >= channels || state_va == 0ull || m_tokens == 0u) return;

    device const uint16_t* x_p = reinterpret_cast<device const uint16_t*>(in_va);
    device uint16_t* st = reinterpret_cast<device uint16_t*>(state_va) + uint64_t(c) * 3u;
    const uint16_t o0 = st[0];
    const uint16_t o1 = st[1];
    const uint16_t o2 = st[2];

    for (uint32_t k = 0u; k < 3u; ++k) {
        const int32_t src_t = int32_t(m_tokens) - 3 + int32_t(k);
        if (src_t >= 0) {
            st[k] = x_p[uint64_t(src_t) * channels + c];
        } else {
            const int32_t old_i = 3 + src_t;
            st[k] = (old_i == 0) ? o0 : ((old_i == 1) ? o1 : o2);
        }
    }
}

static inline void m5_quantize_blk128_simd32(
    thread const float (&v)[4],
    device uint32_t* out_w,
    device float* out_sc_row,
    device int32_t* out_sum_row,
    uint32_t blk_idx,
    uint32_t base_c,
    uint32_t lane) {
    const float local_am = metal::fmax(metal::fmax(metal::fabs(v[0]), metal::fabs(v[1])),
                                       metal::fmax(metal::fabs(v[2]), metal::fabs(v[3])));
    const float blk_am = kir_metal_wave_max_f32(local_am);
    const float inv = (blk_am > 0.0f) ? (127.0f / blk_am) : 0.0f;
    const uint32_t packed = kir_metal_pack_i8x4(v[0], v[1], v[2], v[3], inv);
    out_w[base_c >> 2] = packed;
    const char4 c4 = as_type<char4>(packed);
    const int32_t s = kir_metal_wave_sum_i32(int32_t(c4.x) + int32_t(c4.y) + int32_t(c4.z) + int32_t(c4.w));
    if (lane == 0u) {
        out_sc_row[blk_idx] = (blk_am > 0.0f) ? (blk_am * (1.0f / 127.0f)) : 0.0f;
        out_sum_row[blk_idx] = s;
    }
}

static inline void m5_sort_claims_tg(threadgroup int32_t* list, int32_t n, uint32_t tid, uint32_t n_threads) {
    if (n <= 1) return;
    int32_t n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int32_t i = n + int32_t(tid); i < n2; i += int32_t(n_threads)) list[i] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int32_t k = 2; k <= n2; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t i = int32_t(tid); i < n2; i += int32_t(n_threads)) {
                const int32_t ixj = i ^ j;
                if (ixj > i) {
                    const int32_t a = list[i];
                    const int32_t b = list[ixj];
                    const bool up = ((i & k) == 0);
                    if (up ? (a > b) : (a < b)) {
                        list[i] = b;
                        list[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline void m5_kv_probe_and_claim(
    int32_t b,
    int32_t blocks,
    int32_t slots,
    int32_t epoch,
    int32_t cap,
    device atomic_int* res,
    device atomic_int* slot_state,
    threadgroup atomic_int* s_claims,
    threadgroup int32_t* s_list,
    thread int32_t& lookups,
    thread int32_t& hits) {
    if (b < 0 || b >= blocks) return;
    ++lookups;
    const int32_t s = atomic_load_explicit(res + b, memory_order_relaxed);
    if (s >= 0 && s < slots) {
        const int32_t prev = atomic_exchange_explicit(slot_state + uint64_t(s) * 2ull, epoch, memory_order_relaxed);
        if (prev != epoch) {
            device atomic_int* h_ptr = slot_state + uint64_t(s) * 2ull + 1ull;
            const int32_t old_h = atomic_load_explicit(h_ptr, memory_order_relaxed);
            const int32_t new_h = (old_h < 0) ? 1 : ((old_h < 3) ? (old_h + 1) : 3);
            atomic_store_explicit(h_ptr, new_h, memory_order_relaxed);
            ++hits;
        }
    } else if (s == -1) {
        int32_t expected = -1;
        if (atomic_compare_exchange_weak_explicit(res + b, &expected, -2, memory_order_relaxed, memory_order_relaxed)) {
            const int32_t k = atomic_fetch_add_explicit(s_claims, 1, memory_order_relaxed);
            if (k < cap) s_list[k] = b;
        }
    }
}

} // namespace hix2_m5

using namespace hix2_m5;

// ---------------------------------------------------------------------------
// 1. Wide Residual: Embedding Init, Fused Read+RMSNorm, Fused Write
// ---------------------------------------------------------------------------

kernel void hix2_mistral5_wide_embed_init_f16(
    constant Hix2Mistral5WideEmbedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    uint16_t v = 0u;
    if (args.tokens_va == 0ull) {
        v = reinterpret_cast<device const uint16_t*>(args.emb_va)[uint64_t(t) * args.hidden_size + d];
    } else {
        const uint32_t tok = reinterpret_cast<device const uint32_t*>(args.tokens_va)[t];
        if (args.vocab_count == 0u) {
            v = reinterpret_cast<device const uint16_t*>(args.emb_va)[uint64_t(tok) * args.hidden_size + d];
        } else if (tok >= args.vocab_start && (tok - args.vocab_start) < args.vocab_count) {
            v = reinterpret_cast<device const uint16_t*>(args.emb_va)[uint64_t(tok - args.vocab_start) * args.hidden_size + d];
        }
    }
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.streams_va) +
                           uint64_t(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[uint64_t(s) * args.hidden_size + d] = v;
    }
}

kernel void hix2_mistral5_wide_embed_init_i8(
    constant Hix2Mistral5WideEmbedI8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    uint16_t v = 0u;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(args.tokens_va)[t];
    const uint32_t local_tok = (args.vocab_count == 0u) ? tok : (tok - args.vocab_start);
    const bool in_shard = (args.vocab_count == 0u) || (tok >= args.vocab_start && local_tok < args.vocab_count);
    if (in_shard) {
        const float sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.row_scale_va)[local_tok]);
        const float q = float(reinterpret_cast<device const int8_t*>(args.row_i8_va)[uint64_t(local_tok) * args.hidden_size + d]);
        v = hix2_f2h_bits(q * sc);
    }
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.streams_va) +
                           uint64_t(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[uint64_t(s) * args.hidden_size + d] = v;
    }
}

kernel void hix2_mistral5_embed_inject_f16(
    constant Hix2Mistral5EmbedInjectArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t i = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (i >= args.n_vis || d >= args.hidden_size) return;

    const uint32_t t = reinterpret_cast<device const uint32_t*>(args.vis_pos_va)[i];
    if (t >= args.m_tokens) return;

    const uint16_t v = reinterpret_cast<device const uint16_t*>(args.vis_emb_va)[uint64_t(i) * args.hidden_size + d];
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.streams_va) +
                           uint64_t(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[uint64_t(s) * args.hidden_size + d] = v;
    }
}

kernel void hix2_mistral5_wide_read_rmsnorm_f16(
    constant Hix2Mistral5WideReadNormArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= args.m_tokens) return;

    threadgroup float s_w[8];
    threadgroup float s_red[8];

    device const float* rlog = reinterpret_cast<device const float*>(args.read_logit_va);
    const uint32_t S = args.num_streams;
    if (tid < S && tid < 8u) {
        s_w[tid] = m5_sigmoid_f32(rlog[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t H = args.hidden_size;
    device const uint16_t* st_row = reinterpret_cast<device const uint16_t*>(args.streams_va) + uint64_t(t) * S * H;
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;

    if ((H & 7u) == 0u && H <= 4096u && S <= 8u &&
        ((args.streams_va | args.out_va) & 15ull) == 0ull &&
        (args.norm_w_va == 0ull || (args.norm_w_va & 15ull) == 0ull)) {
        const uint32_t n_vec = H >> 3;
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sq = 0.0f;
        const uint32_t v0 = tid;
        const uint32_t v1 = v0 + 256u;

        if (v0 < n_vec) {
            const uint32_t d8 = v0 * 8u;
            for (uint32_t s = 0u; s < S; ++s) {
                const float sw = s_w[s];
                const uint4 vec = *reinterpret_cast<device const uint4*>(st_row + uint64_t(s) * H + d8);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                hix2_unpack_h2_word(vec.x, a0, a1);
                hix2_unpack_h2_word(vec.y, a2, a3);
                hix2_unpack_h2_word(vec.z, a4, a5);
                hix2_unpack_h2_word(vec.w, a6, a7);
                acc0[0] += sw * a0; acc0[1] += sw * a1; acc0[2] += sw * a2; acc0[3] += sw * a3;
                acc0[4] += sw * a4; acc0[5] += sw * a5; acc0[6] += sw * a6; acc0[7] += sw * a7;
            }
            for (int i = 0; i < 8; ++i) sq += acc0[i] * acc0[i];
        }
        if (v1 < n_vec) {
            const uint32_t d8 = v1 * 8u;
            for (uint32_t s = 0u; s < S; ++s) {
                const float sw = s_w[s];
                const uint4 vec = *reinterpret_cast<device const uint4*>(st_row + uint64_t(s) * H + d8);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                hix2_unpack_h2_word(vec.x, a0, a1);
                hix2_unpack_h2_word(vec.y, a2, a3);
                hix2_unpack_h2_word(vec.z, a4, a5);
                hix2_unpack_h2_word(vec.w, a6, a7);
                acc1[0] += sw * a0; acc1[1] += sw * a1; acc1[2] += sw * a2; acc1[3] += sw * a3;
                acc1[4] += sw * a4; acc1[5] += sw * a5; acc1[6] += sw * a6; acc1[7] += sw * a7;
            }
            for (int i = 0; i < 8; ++i) sq += acc1[i] * acc1[i];
        }

        if (args.norm_w_va == 0ull) {
            if (v0 < n_vec) {
                *reinterpret_cast<device uint4*>(out_row + v0 * 8u) = uint4(
                    hix2_pack_h2_bits(acc0[0], acc0[1]), hix2_pack_h2_bits(acc0[2], acc0[3]),
                    hix2_pack_h2_bits(acc0[4], acc0[5]), hix2_pack_h2_bits(acc0[6], acc0[7]));
            }
            if (v1 < n_vec) {
                *reinterpret_cast<device uint4*>(out_row + v1 * 8u) = uint4(
                    hix2_pack_h2_bits(acc1[0], acc1[1]), hix2_pack_h2_bits(acc1[2], acc1[3]),
                    hix2_pack_h2_bits(acc1[4], acc1[5]), hix2_pack_h2_bits(acc1[6], acc1[7]));
            }
            return;
        }
        const float tot_sq = kir_metal_block_sum_f32<256>(sq, tid, s_red);
        const float inv_rms = metal::rsqrt(tot_sq / float(H) + args.eps);
        device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
        if (v0 < n_vec) {
            const uint32_t d8 = v0 * 8u;
            const uint4 wv = *reinterpret_cast<device const uint4*>(nw + d8);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            hix2_unpack_h2_word(wv.z, w4, w5);
            hix2_unpack_h2_word(wv.w, w6, w7);
            *reinterpret_cast<device uint4*>(out_row + d8) = uint4(
                hix2_pack_h2_bits((acc0[0] * inv_rms) * w0, (acc0[1] * inv_rms) * w1),
                hix2_pack_h2_bits((acc0[2] * inv_rms) * w2, (acc0[3] * inv_rms) * w3),
                hix2_pack_h2_bits((acc0[4] * inv_rms) * w4, (acc0[5] * inv_rms) * w5),
                hix2_pack_h2_bits((acc0[6] * inv_rms) * w6, (acc0[7] * inv_rms) * w7));
        }
        if (v1 < n_vec) {
            const uint32_t d8 = v1 * 8u;
            const uint4 wv = *reinterpret_cast<device const uint4*>(nw + d8);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            hix2_unpack_h2_word(wv.z, w4, w5);
            hix2_unpack_h2_word(wv.w, w6, w7);
            *reinterpret_cast<device uint4*>(out_row + d8) = uint4(
                hix2_pack_h2_bits((acc1[0] * inv_rms) * w0, (acc1[1] * inv_rms) * w1),
                hix2_pack_h2_bits((acc1[2] * inv_rms) * w2, (acc1[3] * inv_rms) * w3),
                hix2_pack_h2_bits((acc1[4] * inv_rms) * w4, (acc1[5] * inv_rms) * w5),
                hix2_pack_h2_bits((acc1[6] * inv_rms) * w6, (acc1[7] * inv_rms) * w7));
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[uint64_t(s) * H + d]);
        }
        sq += acc * acc;
        if (args.norm_w_va == 0ull) out_row[d] = hix2_f2h_bits(acc);
    }
    if (args.norm_w_va == 0ull) return;

    const float tot_sq = kir_metal_block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = metal::rsqrt(tot_sq / float(H) + args.eps);
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    for (uint32_t d = tid; d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[uint64_t(s) * H + d]);
        }
        out_row[d] = hix2_f2h_bits((acc * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

kernel void hix2_mistral5_wide_write_f16(
    constant Hix2Mistral5WideWriteArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = uint64_t(t) * H + d;
    float y = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y0_va)[y_idx]);
    if (args.y1_va != 0ull) {
        y += hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y1_va)[y_idx]);
    }

    device const float* ret_l = reinterpret_cast<device const float*>(args.ret_logit_va);
    device const float* wrt_l = reinterpret_cast<device const float*>(args.write_logit_va);
    device uint16_t* st_row = reinterpret_cast<device uint16_t*>(args.streams_va) + uint64_t(t) * S * H;
    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = 1.0f - args.max_forget * m5_sigmoid_f32(-ret_l[s]);
        const float w_fac = 2.0f * m5_sigmoid_f32(wrt_l[s]);
        const uint64_t idx = uint64_t(s) * H + d;
        const float prev = hix2_h_bits2f(st_row[idx]);
        st_row[idx] = hix2_f2h_bits(r_fac * prev + w_fac * y);
    }
}

kernel void hix2_mistral5_wide_write_v4_f16(
    constant Hix2Mistral5WideWriteArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d8 = (tg_id.y * 256u + tid) * 8u;
    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    if (t >= args.m_tokens || d8 + 8u > H || S > 8u) return;

    threadgroup float s_rfac[8];
    threadgroup float s_wfac[8];
    if (tid < S) {
        const float rl = reinterpret_cast<device const float*>(args.ret_logit_va)[tid];
        const float wl = reinterpret_cast<device const float*>(args.write_logit_va)[tid];
        s_rfac[tid] = 1.0f - args.max_forget * m5_sigmoid_f32(-rl);
        s_wfac[tid] = 2.0f * m5_sigmoid_f32(wl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t y_idx = uint64_t(t) * H + d8;
    const uint4 yv0 = *reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(args.y0_va) + y_idx);
    float y[8];
    hix2_unpack_h2_word(yv0.x, y[0], y[1]);
    hix2_unpack_h2_word(yv0.y, y[2], y[3]);
    hix2_unpack_h2_word(yv0.z, y[4], y[5]);
    hix2_unpack_h2_word(yv0.w, y[6], y[7]);
    if (args.y1_va != 0ull) {
        const uint4 yv1 = *reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(args.y1_va) + y_idx);
        float b[8];
        hix2_unpack_h2_word(yv1.x, b[0], b[1]);
        hix2_unpack_h2_word(yv1.y, b[2], b[3]);
        hix2_unpack_h2_word(yv1.z, b[4], b[5]);
        hix2_unpack_h2_word(yv1.w, b[6], b[7]);
        for (int i = 0; i < 8; ++i) y[i] += b[i];
    }

    device uint16_t* st_row = reinterpret_cast<device uint16_t*>(args.streams_va) + uint64_t(t) * S * H + d8;
    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = s_rfac[s];
        const float w_fac = s_wfac[s];
        device uint4* st_ptr = reinterpret_cast<device uint4*>(st_row + uint64_t(s) * H);
        const uint4 pv = *st_ptr;
        float p[8];
        hix2_unpack_h2_word(pv.x, p[0], p[1]);
        hix2_unpack_h2_word(pv.y, p[2], p[3]);
        hix2_unpack_h2_word(pv.z, p[4], p[5]);
        hix2_unpack_h2_word(pv.w, p[6], p[7]);
        *st_ptr = uint4(
            hix2_pack_h2_bits(r_fac * p[0] + w_fac * y[0], r_fac * p[1] + w_fac * y[1]),
            hix2_pack_h2_bits(r_fac * p[2] + w_fac * y[2], r_fac * p[3] + w_fac * y[3]),
            hix2_pack_h2_bits(r_fac * p[4] + w_fac * y[4], r_fac * p[5] + w_fac * y[5]),
            hix2_pack_h2_bits(r_fac * p[6] + w_fac * y[6], r_fac * p[7] + w_fac * y[7]));
    }
}

kernel void hix2_mistral5_vec_add_f32(
    constant Hix2Mistral5WideWriteGlpArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint64_t idx = uint64_t(t) * args.hidden_size + d;
    const float a = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y0_va)[idx]);
    const float b = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y1_va)[idx]);
    reinterpret_cast<device float*>(args.steer_y_va)[idx] = a + b;
}

kernel void hix2_mistral5_wide_write_steered_f16(
    constant Hix2Mistral5WideWriteGlpArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const bool allow_zero_alpha = (args.flags & HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA) != 0u;
    const bool steered = m5_glp_token_prepare(
        t, args.m_tokens, args.hidden_size, args.layer_idx,
        args.steer_y_va, args.tok_alphas_va, args.tok_layer_masks_va,
        args.alpha_default, allow_zero_alpha);

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = uint64_t(t) * H + d;
    const float y = steered
        ? reinterpret_cast<device const float*>(args.steer_y_va)[y_idx]
        : (hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y0_va)[y_idx]) +
           hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.y1_va)[y_idx]));

    device const float* ret_l = reinterpret_cast<device const float*>(args.ret_logit_va);
    device const float* wrt_l = reinterpret_cast<device const float*>(args.write_logit_va);
    device uint16_t* st_row = reinterpret_cast<device uint16_t*>(args.streams_va) + uint64_t(t) * S * H;
    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = 1.0f - args.max_forget * m5_sigmoid_f32(-ret_l[s]);
        const float w_fac = 2.0f * m5_sigmoid_f32(wrt_l[s]);
        const uint64_t idx = uint64_t(s) * H + d;
        const float prev = hix2_h_bits2f(st_row[idx]);
        st_row[idx] = hix2_f2h_bits(r_fac * prev + w_fac * y);
    }
}

kernel void hix2_mistral5_wide_read_rmsnorm_fwht_i8(
    constant Hix2Mistral5WideReadNormFwhtArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t H = args.hidden_size;
    const uint32_t tiles = H >> 7;
    if (t >= args.m_tokens || tiles == 0u || tiles > 24u || (H & 127u) != 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t S = args.num_streams;

    threadgroup float s_w[8];
    threadgroup float s_red[8];
    threadgroup float s_am[8];

    if (tid < S && tid < 8u) {
        s_w[tid] = m5_sigmoid_f32(reinterpret_cast<device const float*>(args.read_logit_va)[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint16_t* st_row = reinterpret_cast<device const uint16_t*>(args.streams_va) + uint64_t(t) * S * H;
    device const uint16_t* nw = (args.norm_w_va != 0ull) ? reinterpret_cast<device const uint16_t*>(args.norm_w_va) : nullptr;
    device uint16_t* out_f16 = (args.out_f16_va != 0ull)
        ? (reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(t) * H)
        : nullptr;
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(args.out_i8_va) + uint64_t(t) * H;
    device float* sc_out = reinterpret_cast<device float*>(args.out_sc_va);

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;

    for (uint32_t sl = 0u; sl < 3u; ++sl) {
        const uint32_t t_idx = wave + sl * 8u;
        if (t_idx >= tiles) break;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < S; ++s) {
            const float sw = s_w[s];
            const uint2 v2 = *reinterpret_cast<device const uint2*>(st_row + uint64_t(s) * H + base_c);
            float a0, a1, a2, a3;
            hix2_unpack_h2_word(v2.x, a0, a1);
            hix2_unpack_h2_word(v2.y, a2, a3);
            d[0] += sw * a0; d[1] += sw * a1; d[2] += sw * a2; d[3] += sw * a3;
        }
        sq += d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
        if (sl == 0u) { for (int i = 0; i < 4; ++i) r0[i] = d[i]; }
        else if (sl == 1u) { for (int i = 0; i < 4; ++i) r1[i] = d[i]; }
        else { for (int i = 0; i < 4; ++i) r2[i] = d[i]; }
    }

    const float tot_sq = kir_metal_block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = (nw != nullptr) ? metal::rsqrt(tot_sq / float(H) + args.eps) : 1.0f;

    float am = 0.0f;
    for (uint32_t sl = 0u; sl < 3u; ++sl) {
        const uint32_t t_idx = wave + sl * 8u;
        if (t_idx >= tiles) break;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        float d[4];
        if (sl == 0u) { for (int i = 0; i < 4; ++i) d[i] = r0[i]; }
        else if (sl == 1u) { for (int i = 0; i < 4; ++i) d[i] = r1[i]; }
        else { for (int i = 0; i < 4; ++i) d[i] = r2[i]; }
        if (nw != nullptr) {
            const uint2 wv = *reinterpret_cast<device const uint2*>(nw + base_c);
            float w0, w1, w2, w3;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            d[0] = (d[0] * inv_rms) * w0;
            d[1] = (d[1] * inv_rms) * w1;
            d[2] = (d[2] * inv_rms) * w2;
            d[3] = (d[3] * inv_rms) * w3;
        }
        const uint32_t h0 = hix2_pack_h2_bits(d[0], d[1]);
        const uint32_t h1 = hix2_pack_h2_bits(d[2], d[3]);
        if (out_f16 != nullptr) *reinterpret_cast<device uint2*>(out_f16 + base_c) = uint2(h0, h1);
        hix2_unpack_h2_word(h0, d[0], d[1]);
        hix2_unpack_h2_word(h1, d[2], d[3]);
        d[0] *= kir_metal_pw_sign_f32(args.col_off + base_c + 0u, args.seed);
        d[1] *= kir_metal_pw_sign_f32(args.col_off + base_c + 1u, args.seed);
        d[2] *= kir_metal_pw_sign_f32(args.col_off + base_c + 2u, args.seed);
        d[3] *= kir_metal_pw_sign_f32(args.col_off + base_c + 3u, args.seed);
        kir_metal_fwht128_norm_reg(lane, d[0], d[1], d[2], d[3]);
        am = metal::fmax(am, metal::fmax(metal::fmax(metal::fabs(d[0]), metal::fabs(d[1])),
                                         metal::fmax(metal::fabs(d[2]), metal::fabs(d[3]))));
        if (sl == 0u) { for (int i = 0; i < 4; ++i) r0[i] = d[i]; }
        else if (sl == 1u) { for (int i = 0; i < 4; ++i) r1[i] = d[i]; }
        else { for (int i = 0; i < 4; ++i) r2[i] = d[i]; }
    }

    am = kir_metal_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tok_am = s_am[0];
    for (int i = 1; i < 8; ++i) tok_am = metal::fmax(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if (wave < tiles) {
        const uint32_t base_c = wave * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_i8 + base_c) = kir_metal_pack_i8x4(r0[0], r0[1], r0[2], r0[3], inv);
    }
    if (wave + 8u < tiles) {
        const uint32_t base_c = (wave + 8u) * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_i8 + base_c) = kir_metal_pack_i8x4(r1[0], r1[1], r1[2], r1[3], inv);
    }
    if (wave + 16u < tiles) {
        const uint32_t base_c = (wave + 16u) * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_i8 + base_c) = kir_metal_pack_i8x4(r2[0], r2[1], r2[2], r2[3], inv);
    }
    if (tid == 0u) sc_out[t] = (tok_am > 0.0f) ? (tok_am / 127.0f) : 0.0f;
}

// ---------------------------------------------------------------------------
// 2. Clamped ReLU^2, LayerNorm, RMSNorm+Residual, MTP Concat Prep
// ---------------------------------------------------------------------------

kernel void hix2_mistral5_clamped_relu2_f16(
    constant Hix2Mistral5ActArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t idx = tg_id.x * 256u + tid;
    if (idx >= args.n_elems) return;

    float v = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.x_va)[idx]);
    if (v <= 0.0f) {
        v = 0.0f;
    } else {
        const float z = (args.clamp_scale > 0.0f)
            ? (args.clamp_scale * metal::tanh(v / args.clamp_scale))
            : v;
        v = z * z;
    }
    reinterpret_cast<device uint16_t*>(args.out_va)[idx] = hix2_f2h_bits(v);
}

kernel void hix2_mistral5_clamped_relu2_fwht_i8(
    constant Hix2FwhtQuantI8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t pid = tg_id.x;
    const uint32_t tiles = args.k_cols >> 7;
    if (pid >= args.n_rows || tiles == 0u || tiles > 24u) return;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const float clamp_scale = args.gate_cap;

    threadgroup float s_am[8];

    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(xrow) * args.k_cols;
    device int8_t* out_row = reinterpret_cast<device int8_t*>(args.out_i8_va) + uint64_t(pid) * args.k_cols;
    device float* sc_out = reinterpret_cast<device float*>(args.out_sc_va);

    auto eval_act = [&](float v) -> float {
        if (v <= 0.0f) return 0.0f;
        const float z = (clamp_scale > 0.0f) ? (clamp_scale * metal::tanh(v / clamp_scale)) : v;
        return hix2_round_f16_f(z * z);
    };

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;

    for (uint32_t sl = 0u; sl < 3u; ++sl) {
        const uint32_t t_idx = wave + sl * 8u;
        if (t_idx >= tiles) break;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        const uint2 v2 = *reinterpret_cast<device const uint2*>(x_row + base_c);
        float a0, a1, a2, a3;
        hix2_unpack_h2_word(v2.x, a0, a1);
        hix2_unpack_h2_word(v2.y, a2, a3);
        float d0 = eval_act(a0) * kir_metal_pw_sign_f32(args.col_off + base_c + 0u, args.seed);
        float d1 = eval_act(a1) * kir_metal_pw_sign_f32(args.col_off + base_c + 1u, args.seed);
        float d2 = eval_act(a2) * kir_metal_pw_sign_f32(args.col_off + base_c + 2u, args.seed);
        float d3 = eval_act(a3) * kir_metal_pw_sign_f32(args.col_off + base_c + 3u, args.seed);
        kir_metal_fwht128_norm_reg(lane, d0, d1, d2, d3);
        am = metal::fmax(am, metal::fmax(metal::fmax(metal::fabs(d0), metal::fabs(d1)),
                                         metal::fmax(metal::fabs(d2), metal::fabs(d3))));
        if (sl == 0u) { r0[0] = d0; r0[1] = d1; r0[2] = d2; r0[3] = d3; }
        else if (sl == 1u) { r1[0] = d0; r1[1] = d1; r1[2] = d2; r1[3] = d3; }
        else { r2[0] = d0; r2[1] = d1; r2[2] = d2; r2[3] = d3; }
    }

    am = kir_metal_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tok_am = s_am[0];
    for (int i = 1; i < 8; ++i) tok_am = metal::fmax(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if (wave < tiles) {
        const uint32_t base_c = wave * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_row + base_c) = kir_metal_pack_i8x4(r0[0], r0[1], r0[2], r0[3], inv);
    }
    if (wave + 8u < tiles) {
        const uint32_t base_c = (wave + 8u) * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_row + base_c) = kir_metal_pack_i8x4(r1[0], r1[1], r1[2], r1[3], inv);
    }
    if (wave + 16u < tiles) {
        const uint32_t base_c = (wave + 16u) * 128u + lane * 4u;
        *reinterpret_cast<device uint32_t*>(out_row + base_c) = kir_metal_pack_i8x4(r2[0], r2[1], r2[2], r2[3], inv);
    }
    if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

kernel void hix2_mistral5_layernorm_f16(
    constant Hix2Mistral5LayerNormArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= args.m_tokens) return;

    threadgroup float s_red[8];
    const uint32_t H = args.hidden_size;
    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(t) * H;
    device const uint16_t* w_p = reinterpret_cast<device const uint16_t*>(args.w_va);
    device const uint16_t* b_p = (args.b_va != 0ull) ? reinterpret_cast<device const uint16_t*>(args.b_va) : nullptr;
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;

    float sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) sum += hix2_h_bits2f(x_row[d]);
    const float mean = kir_metal_block_sum_f32<256>(sum, tid, s_red) / float(H);

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float df = hix2_h_bits2f(x_row[d]) - mean;
        var_sum += df * df;
    }
    const float inv_std = metal::rsqrt(kir_metal_block_sum_f32<256>(var_sum, tid, s_red) / float(H) + args.eps);

    for (uint32_t d = tid; d < H; d += 256u) {
        const float norm = (hix2_h_bits2f(x_row[d]) - mean) * inv_std;
        const float bias = (b_p != nullptr) ? hix2_h_bits2f(b_p[d]) : 0.0f;
        out_row[d] = hix2_f2h_bits(norm * hix2_h_bits2f(w_p[d]) + bias);
    }
}

kernel void hix2_mistral5_rmsnorm_add_f16(
    constant Hix2Mistral5RmsNormAddArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= args.m_tokens) return;

    threadgroup float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t row_off = uint64_t(t) * H;
    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(args.x_va) + row_off;
    device const uint16_t* a0_row = (args.add0_va != 0ull) ? (reinterpret_cast<device const uint16_t*>(args.add0_va) + row_off) : nullptr;
    device const uint16_t* a1_row = (args.add1_va != 0ull) ? (reinterpret_cast<device const uint16_t*>(args.add1_va) + row_off) : nullptr;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    device uint16_t* out_res = (args.out_res_va != 0ull) ? (reinterpret_cast<device uint16_t*>(args.out_res_va) + row_off) : nullptr;
    device uint16_t* out_norm = (args.out_norm_va != 0ull) ? (reinterpret_cast<device uint16_t*>(args.out_norm_va) + row_off) : nullptr;

    float sq = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        float v = hix2_h_bits2f(x_row[d]);
        if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
        if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        sq += v * v;
        if (out_res != nullptr) out_res[d] = hix2_f2h_bits(v);
    }
    if (out_norm == nullptr) return;
    const float inv_rms = metal::rsqrt(kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
    for (uint32_t d = tid; d < H; d += 256u) {
        float v;
        if (out_res != nullptr) {
            v = hix2_h_bits2f(out_res[d]);
        } else {
            v = hix2_h_bits2f(x_row[d]);
            if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
            if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        }
        out_norm[d] = hix2_f2h_bits((v * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

kernel void hix2_mistral5_mtp_prep_f16(
    constant Hix2Mistral5MtpPrepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t which = tg_id.y;
    if (t >= args.m_tokens || which >= 2u) return;

    threadgroup float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t src_va = (which == 0u) ? args.hidden_va : args.embed_va;
    const uint64_t nw_va = (which == 0u) ? args.norm_h_va : args.norm_e_va;
    const uint32_t dst_slot = (args.swap_order != 0u) ? (1u - which) : which;

    device const uint16_t* src_row = reinterpret_cast<device const uint16_t*>(src_va) + uint64_t(t) * H;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(nw_va);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) +
                               uint64_t(t) * (2u * H) + uint64_t(dst_slot) * H;

    float sq = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float v = hix2_h_bits2f(src_row[d]);
        sq += v * v;
    }
    const float inv_rms = metal::rsqrt(kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
    for (uint32_t d = tid; d < H; d += 256u) {
        out_row[d] = hix2_f2h_bits((hix2_h_bits2f(src_row[d]) * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// ---------------------------------------------------------------------------
// 3. Gated Delta Product (GDP): Causal Conv4+SiLU & 3-Householder Recurrence
// ---------------------------------------------------------------------------

kernel void hix2_mistral5_gdp_conv4_silu_f16(
    constant Hix2Mistral5GdpConvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t c = tg_id.x * 256u + tid;
    if (c >= args.channels) return;

    const uint32_t C = args.channels;
    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(args.qkv_io_va);
    device const uint16_t* cw = reinterpret_cast<device const uint16_t*>(args.conv_w_va) + uint64_t(c) * 4u;
    device uint16_t* st = reinterpret_cast<device uint16_t*>(args.conv_state_io_va) + uint64_t(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = uint64_t(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

kernel void hix2_mistral5_gdp_conv4_silu_banked_f16(
    constant Hix2Mistral5GdpConvBankedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t c = tg_id.x * 256u + tid;
    if (c >= args.channels || args.num_banks == 0u) return;

    const uint32_t C = args.channels;
    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(args.qkv_io_va);
    device const uint16_t* cw = reinterpret_cast<device const uint16_t*>(args.conv_w_va) + uint64_t(c) * 4u;
    device const uint16_t* st_init = reinterpret_cast<device const uint16_t*>(args.conv_state_bank_vas[args.base_bank]) +
                                     uint64_t(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = uint64_t(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        device uint16_t* st_dst = reinterpret_cast<device uint16_t*>(args.conv_state_bank_vas[dst_bank]) +
                                  uint64_t(c) * 3u;
        st_dst[0] = h0; st_dst[1] = h1; st_dst[2] = h2;
    }
}

kernel void hix2_mistral5_gdp_conv4_silu_2d_f16(
    constant Hix2Mistral5GdpConv3Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (args.chunk_t == 0u) return;
    const uint32_t seg = tg_id.z;
    if (seg == 0u) {
        m5_conv2d_causal_silu_k4(args.q_in_va, args.q_out_va, args.q_w_va, args.q_state_va, args.m_tokens, args.q_channels, args.chunk_t, tg_id, tid);
    } else if (seg == 1u) {
        m5_conv2d_causal_silu_k4(args.k_in_va, args.k_out_va, args.k_w_va, args.k_state_va, args.m_tokens, args.k_channels, args.chunk_t, tg_id, tid);
    } else if (seg == 2u) {
        m5_conv2d_causal_silu_k4(args.v_in_va, args.v_out_va, args.v_w_va, args.v_state_va, args.m_tokens, args.v_channels, args.chunk_t, tg_id, tid);
    }
}

kernel void hix2_mistral5_gdp_conv_state_commit_f16(
    constant Hix2Mistral5GdpConv3Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (args.update_state == 0u || args.m_tokens == 0u) return;
    const uint32_t seg = tg_id.z;
    if (seg == 0u) {
        m5_conv2d_state_commit_k4(args.q_in_va, args.q_state_va, args.m_tokens, args.q_channels, tg_id, tid);
    } else if (seg == 1u) {
        m5_conv2d_state_commit_k4(args.k_in_va, args.k_state_va, args.m_tokens, args.k_channels, tg_id, tid);
    } else if (seg == 2u) {
        m5_conv2d_state_commit_k4(args.v_in_va, args.v_state_va, args.m_tokens, args.v_channels, tg_id, tid);
    }
}

kernel void hix2_mistral5_gdp_conv4_silu_batch_f16(
    constant Hix2Mistral5GdpConvBatchArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t kind = tg_id.y;
    const uint32_t seq_i = tg_id.z;
    if (kind >= 3u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint32_t C = (kind == 0u) ? args.q_channels : ((kind == 1u) ? args.k_channels : args.v_channels);
    const uint32_t c = tg_id.x * 256u + tid;
    if (c >= C) return;

    const uint64_t io_va = (kind == 0u) ? args.q_io_va : ((kind == 1u) ? args.k_io_va : args.v_io_va);
    const uint64_t w_va = (kind == 0u) ? args.q_w_va : ((kind == 1u) ? args.k_w_va : args.v_w_va);
    const uint64_t st_va = (kind == 0u) ? args.q_state_vas[seq_i] : ((kind == 1u) ? args.k_state_vas[seq_i] : args.v_state_vas[seq_i]);

    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(io_va);
    device const uint16_t* cw = reinterpret_cast<device const uint16_t*>(w_va) + uint64_t(c) * 4u;
    device uint16_t* st = reinterpret_cast<device uint16_t*>(st_va) + uint64_t(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];
    if (args.banked_mode != 0u) {
        const uint64_t st1_va = (kind == 0u)
            ? args.q_state1_vas[seq_i]
            : ((kind == 1u) ? args.k_state1_vas[seq_i] : args.v_state1_vas[seq_i]);
        const uint64_t st2_va = (kind == 0u)
            ? args.q_state2_vas[seq_i]
            : ((kind == 1u) ? args.k_state2_vas[seq_i] : args.v_state2_vas[seq_i]);
        const uint64_t st3_va = (kind == 0u)
            ? args.q_state3_vas[seq_i]
            : ((kind == 1u) ? args.k_state3_vas[seq_i] : args.v_state3_vas[seq_i]);
        const uint32_t banked_m = (m_seq <= 4u) ? m_seq : 4u;
        for (uint32_t t = 0u; t < banked_m; ++t) {
            const uint64_t idx = uint64_t(tok0 + t) * C + c;
            qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
            if (args.update_state != 0u) {
                const uint64_t raw_dst = (t == 0u) ? st_va : ((t == 1u) ? st1_va : ((t == 2u) ? st2_va : st3_va));
                const uint64_t dst_va = (raw_dst != 0ull) ? raw_dst : st_va;
                device uint16_t* dst = reinterpret_cast<device uint16_t*>(dst_va) + uint64_t(c) * 3u;
                dst[0] = h0; dst[1] = h1; dst[2] = h2;
            }
        }
        return;
    }
    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t idx = uint64_t(tok0 + t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

// Register-resident 3-step Householder GDP recurrence using <= 1 KiB TG memory
// (Apple Silicon 32 KiB threadgroup cap cannot hold HIP's 32 KiB s_S[64*128] array).
// Block: (128) = 4 SIMD32 waves, each thread holds its own column dk=tid across 16 rows
// at a time directly from state_io/bank or register cache (64 floats/thread).
template <bool BANKED, typename ArgsT>
static inline void m5_gdp_step_impl(
    constant ArgsT& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* s_dot,
    threadgroup float* s_red) {
    const uint32_t hv = tg_id.x;
    if (hv >= args.num_heads) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint64_t head_state_elems = 64ull * 128ull;
    device const float* st_src = nullptr;
    if constexpr (BANKED) {
        st_src = reinterpret_cast<device const float*>(args.state_bank_vas[args.base_bank]) +
                 uint64_t(hv) * head_state_elems;
    } else {
        st_src = reinterpret_cast<device const float*>(args.state_io_va) +
                 uint64_t(hv) * head_state_elems;
    }

    // 4 SIMD32 waves, each owning 16 dv rows (dv = wave * 16 + r), 4 dk cols/lane (float4).
    float4 s_reg[16];
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t dv = wave * 16u + r;
        s_reg[r] = *reinterpret_cast<device const float4*>(st_src + uint64_t(dv) * 128ull + lane * 4u);
    }

    device const uint16_t* q_p = reinterpret_cast<device const uint16_t*>(args.q_va);
    device const uint16_t* k_p = reinterpret_cast<device const uint16_t*>(args.k_va);
    device const uint16_t* v_p = reinterpret_cast<device const uint16_t*>(args.v_va);
    device const uint16_t* a_p = reinterpret_cast<device const uint16_t*>(args.a_va);
    device const uint16_t* b_p = reinterpret_cast<device const uint16_t*>(args.b_va);
    device const uint16_t* z_p = reinterpret_cast<device const uint16_t*>(args.z_va);
    device const uint16_t* nw_p = reinterpret_cast<device const uint16_t*>(args.norm_w_va) + uint64_t(hv) * 64u;
    device uint16_t* out_p = reinterpret_cast<device uint16_t*>(args.out_va);

    const float exp_a = metal::exp(reinterpret_cast<device const float*>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<device const float*>(args.dt_bias_va)[hv];

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const float a_raw = hix2_h_bits2f(a_p[uint64_t(t) * args.num_heads + hv]);
        const float decay_t = metal::exp(-exp_a * m5_softplus_f32(a_raw + dt_b));

        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const uint64_t k_off = ((uint64_t(t) * args.num_heads + hv) * 3ull + hh) * 128ull + lane * 4u;
            const uint2 kv2 = *reinterpret_cast<device const uint2*>(k_p + k_off);
            float kf0, kf1, kf2, kf3;
            hix2_unpack_h2_word(kv2.x, kf0, kf1);
            hix2_unpack_h2_word(kv2.y, kf2, kf3);
            const float k_sq = kir_metal_wave_sum_f32(kf0 * kf0 + kf1 * kf1 + kf2 * kf2 + kf3 * kf3);
            const float k_inv = metal::rsqrt(k_sq + args.l2_eps);
            const float4 kn = float4(kf0 * k_inv, kf1 * k_inv, kf2 * k_inv, kf3 * k_inv);

            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(uint64_t(t) * args.num_heads + hv) * 3ull + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;
            const uint64_t v_base = ((uint64_t(t) * args.num_heads + hv) * 3ull + hh) * 64ull;

            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t dv = wave * 16u + r;
                const float dsum = kir_metal_wave_sum_f32(metal::dot(s_reg[r], kn));
                const float vf = hix2_h_bits2f(v_p[v_base + dv]);
                const float scale = beta * (vf - decay * dsum);
                s_reg[r] = decay * s_reg[r] + kn * scale;
            }
        }

        const uint64_t q_off = (uint64_t(t) * args.num_heads + hv) * 128ull + lane * 4u;
        const uint2 qv2 = *reinterpret_cast<device const uint2*>(q_p + q_off);
        float qf0, qf1, qf2, qf3;
        hix2_unpack_h2_word(qv2.x, qf0, qf1);
        hix2_unpack_h2_word(qv2.y, qf2, qf3);
        const float q_sq = kir_metal_wave_sum_f32(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3);
        const float q_inv = metal::rsqrt(q_sq + args.l2_eps) * args.q_scale;
        const float4 qn = float4(qf0 * q_inv, qf1 * q_inv, qf2 * q_inv, qf3 * q_inv);

        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t dv = wave * 16u + r;
            const float ysum = kir_metal_wave_sum_f32(metal::dot(s_reg[r], qn));
            if (lane == 0u) s_dot[dv] = ysum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float yg = (tid < 64u)
            ? (s_dot[tid] * m5_silu_f32(hix2_h_bits2f(z_p[(uint64_t(t) * args.num_heads + hv) * 64ull + tid])))
            : 0.0f;
        const float y_sq = kir_metal_block_sum_f32<128>(yg * yg, tid, s_red);
        if (tid < 64u) {
            const float inv_rms = metal::rsqrt(y_sq / 64.0f + args.norm_eps);
            const float nw_val = hix2_h_bits2f(nw_p[tid]);
            out_p[(uint64_t(t) * args.num_heads + hv) * 64ull + tid] = hix2_f2h_bits((yg * inv_rms) * nw_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (BANKED) {
            const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
            device float* st_dst = reinterpret_cast<device float*>(args.state_bank_vas[dst_bank]) +
                                   uint64_t(hv) * head_state_elems;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t dv = wave * 16u + r;
                *reinterpret_cast<device float4*>(st_dst + uint64_t(dv) * 128ull + lane * 4u) = s_reg[r];
            }
        }
    }

    if constexpr (!BANKED) {
        if (args.update_state != 0u) {
            device float* st_dst = reinterpret_cast<device float*>(args.state_io_va) +
                                   uint64_t(hv) * head_state_elems;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t dv = wave * 16u + r;
                *reinterpret_cast<device float4*>(st_dst + uint64_t(dv) * 128ull + lane * 4u) = s_reg[r];
            }
        }
    }
}

kernel void hix2_mistral5_gdp_step_f32(
    constant Hix2Mistral5GdpStepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_dot[64];
    threadgroup float s_red[4];
    m5_gdp_step_impl<false>(args, tg_id, tid, s_dot, s_red);
}

kernel void hix2_mistral5_gdp_step_banked_f32(
    constant Hix2Mistral5GdpStepBankedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (args.num_banks == 0u) return;
    threadgroup float s_dot[64];
    threadgroup float s_red[4];
    m5_gdp_step_impl<true>(args, tg_id, tid, s_dot, s_red);
}

kernel void hix2_mistral5_gdp_prefill_prep_f32(
    constant Hix2Mistral5GdpPrepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t hv = tg_id.y;
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;

    threadgroup float s_vec[4][128];
    threadgroup float s_meta[10];

    device const uint16_t* q_p = reinterpret_cast<device const uint16_t*>(args.q_conv_va);
    device const uint16_t* k_p = reinterpret_cast<device const uint16_t*>(args.k_conv_va);

    uint2 raw_u2;
    if (wave == 0u) {
        raw_u2 = *reinterpret_cast<device const uint2*>(
            q_p + (uint64_t(t) * args.num_heads + hv) * 128ull + d0);
    } else {
        raw_u2 = *reinterpret_cast<device const uint2*>(
            k_p + ((uint64_t(t) * args.num_heads + hv) * 3ull + (wave - 1u)) * 128ull + d0);
    }

    float x0, x1, x2, x3;
    hix2_unpack_h2_word(raw_u2.x, x0, x1);
    hix2_unpack_h2_word(raw_u2.y, x2, x3);
    const float sq = kir_metal_wave_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv = metal::rsqrt(sq + args.l2_eps) * ((wave == 0u) ? args.q_scale : 1.0f);
    const float4 nv = float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);

    *reinterpret_cast<threadgroup float4*>(&s_vec[wave][d0]) = nv;
    device float4* qk_out = reinterpret_cast<device float4*>(args.qk_norm_out_va) +
                            ((uint64_t(hv) * args.m_tokens + t) * 4ull + wave) * 32ull;
    qk_out[lane] = nv;

    if (wave == 3u && lane == 0u) {
        const float exp_a = metal::exp(reinterpret_cast<device const float*>(args.a_log_va)[hv]);
        const float dt_b = reinterpret_cast<device const float*>(args.dt_bias_va)[hv];
        const float a_raw = hix2_h_bits2f(
            reinterpret_cast<device const uint16_t*>(args.a_va)[uint64_t(t) * args.num_heads + hv]);
        s_meta[0] = metal::exp(-exp_a * m5_softplus_f32(a_raw + dt_b));
        device const uint16_t* bp = reinterpret_cast<device const uint16_t*>(args.b_va) +
                                    (uint64_t(t) * args.num_heads + hv) * 3ull;
        s_meta[1] = m5_sigmoid_f32(hix2_h_bits2f(bp[0]));
        s_meta[2] = m5_sigmoid_f32(hix2_h_bits2f(bp[1]));
        s_meta[3] = m5_sigmoid_f32(hix2_h_bits2f(bp[2]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave < 3u) {
        const float4 vq = *reinterpret_cast<threadgroup const float4*>(&s_vec[0][d0]);
        const float4 vk0 = *reinterpret_cast<threadgroup const float4*>(&s_vec[1][d0]);
        const float4 vk1 = *reinterpret_cast<threadgroup const float4*>(&s_vec[2][d0]);
        const float4 vk2 = *reinterpret_cast<threadgroup const float4*>(&s_vec[3][d0]);
        if (wave == 0u) {
            float qk0 = metal::dot(vq, vk0);
            float qk1 = metal::dot(vq, vk1);
            kir_metal_wave_sum2_f32(qk0, qk1);
            if (lane == 0u) { s_meta[7] = qk0; s_meta[8] = qk1; }
        } else if (wave == 1u) {
            float qk2 = metal::dot(vq, vk2);
            float d01 = metal::dot(vk0, vk1);
            kir_metal_wave_sum2_f32(qk2, d01);
            if (lane == 0u) { s_meta[9] = qk2; s_meta[4] = s_meta[2] * d01; }
        } else {
            float d02 = metal::dot(vk0, vk2);
            float d12 = metal::dot(vk1, vk2);
            kir_metal_wave_sum2_f32(d02, d12);
            if (lane == 0u) { s_meta[5] = s_meta[3] * d02; s_meta[6] = s_meta[3] * d12; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 10u) {
        device float* m_out = reinterpret_cast<device float*>(args.meta_out_va) +
                              (uint64_t(hv) * args.m_tokens + t) * 16ull;
        m_out[tid] = s_meta[tid];
    }
}

kernel void hix2_mistral5_gdp_step_prefill_f32(
    constant Hix2Mistral5GdpStepPrefillArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t hv = tg_id.x;
    const uint32_t dv0 = tg_id.y;
    if (hv >= args.num_heads || dv0 >= 64u || args.m_tokens == 0u) return;

    const uint32_t lane = tid & 31u;
    device float4* state_base = reinterpret_cast<device float4*>(args.state_io_va) +
                                (uint64_t(hv) * 64ull + dv0) * 32ull;
    float4 s = state_base[lane];

    device const float4* qk_base = reinterpret_cast<device const float4*>(args.qk_norm_va) +
                                   uint64_t(hv) * args.m_tokens * 128ull;
    device const float* meta_base = reinterpret_cast<device const float*>(args.meta_va) +
                                    uint64_t(hv) * args.m_tokens * 16ull;
    device const uint16_t* v_base = reinterpret_cast<device const uint16_t*>(args.v_va) +
                                    uint64_t(hv) * 192ull + dv0;
    const uint32_t v_tok_stride = args.num_heads * 192u;
    device float* y_base = reinterpret_cast<device float*>(args.y_raw_va) +
                           uint64_t(hv) * 64ull + dv0;
    const uint32_t y_tok_stride = args.num_heads * 64u;

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        device const float4* qkp = qk_base + uint64_t(t) * 128ull;
        const float4 vq = qkp[0u * 32u + lane];
        const float4 vk0 = qkp[1u * 32u + lane];
        const float4 vk1 = qkp[2u * 32u + lane];
        const float4 vk2 = qkp[3u * 32u + lane];

        device const float* mp = meta_base + uint64_t(t) * 16ull;
        const float decay = mp[0];
        const float b0 = mp[1];
        const float b1 = mp[2];
        const float b2 = mp[3];
        const float c01 = mp[4];
        const float c02 = mp[5];
        const float c12 = mp[6];
        const float qk0 = mp[7];
        const float qk1 = mp[8];
        const float qk2 = mp[9];

        float p0 = metal::dot(s, vk0);
        float p1 = metal::dot(s, vk1);
        float p2 = metal::dot(s, vk2);
        float pq = metal::dot(s, vq);
        kir_metal_wave_sum4_f32(p0, p1, p2, pq);

        device const uint16_t* vp = v_base + uint64_t(t) * v_tok_stride;
        const float v0 = hix2_h_bits2f(vp[0u * 64u]);
        const float v1 = hix2_h_bits2f(vp[1u * 64u]);
        const float v2 = hix2_h_bits2f(vp[2u * 64u]);

        const float e0 = b0 * (v0 - decay * p0);
        const float e1 = b1 * (v1 - decay * p1) - c01 * e0;
        const float e2 = b2 * (v2 - decay * p2) - c02 * e0 - c12 * e1;
        if (lane == 0u) {
            y_base[uint64_t(t) * y_tok_stride] = decay * pq + qk0 * e0 + qk1 * e1 + qk2 * e2;
        }
        s = decay * s + e0 * vk0 + e1 * vk1 + e2 * vk2;
    }

    if (args.update_state != 0u) state_base[lane] = s;
}

kernel void hix2_mistral5_gdp_norm_gate_f16(
    constant Hix2Mistral5GdpNormGateArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = tg_id.x * 4u + wave;
    const uint32_t hv = tg_id.y;
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint64_t row_off = (uint64_t(t) * args.num_heads + hv) * 64ull;
    const float2 yv = reinterpret_cast<device const float2*>(args.y_raw_va + row_off * 4ull)[lane];
    const uint32_t zw = reinterpret_cast<device const uint32_t*>(args.z_va + row_off * 2ull)[lane];
    const uint32_t nw = reinterpret_cast<device const uint32_t*>(args.norm_w_va + uint64_t(hv) * 128ull)[lane];

    float z0, z1, n0, n1;
    hix2_unpack_h2_word(zw, z0, z1);
    hix2_unpack_h2_word(nw, n0, n1);

    const float yg0 = yv.x * m5_silu_f32(z0);
    const float yg1 = yv.y * m5_silu_f32(z1);
    const float sq = kir_metal_wave_sum_f32(yg0 * yg0 + yg1 * yg1);
    const float inv_rms = metal::rsqrt(sq / 64.0f + args.norm_eps);

    reinterpret_cast<device uint32_t*>(args.out_va + row_off * 2ull)[lane] =
        hix2_pack_h2_bits((yg0 * inv_rms) * n0, (yg1 * inv_rms) * n1);
}

kernel void hix2_mistral5_gdp_step_split_f32(
    constant Hix2Mistral5GdpStepSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t hv = tg_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv = tg_id.y * 4u + wave;
    const uint32_t seq_i = tg_id.z;
    if (hv >= args.num_heads || dv >= 64u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint64_t row_off = uint64_t(hv) * (64ull * 128ull) + uint64_t(dv) * 128ull + uint64_t(lane) * 4ull;
    float4 sv = *reinterpret_cast<device const float4*>(args.state_src_vas[seq_i] + row_off * 4ull);

    device const uint16_t* q_p = reinterpret_cast<device const uint16_t*>(args.q_va);
    device const uint16_t* k_p = reinterpret_cast<device const uint16_t*>(args.k_va);
    device const uint16_t* v_p = reinterpret_cast<device const uint16_t*>(args.v_va);
    device const uint16_t* a_p = reinterpret_cast<device const uint16_t*>(args.a_va);
    device const uint16_t* b_p = reinterpret_cast<device const uint16_t*>(args.b_va);
    device float* y_raw_p = reinterpret_cast<device float*>(args.y_raw_va);

    const float exp_a = metal::exp(reinterpret_cast<device const float*>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<device const float*>(args.dt_bias_va)[hv];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];

    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t gt = uint64_t(tok0 + t);
        const float a_raw = hix2_h_bits2f(a_p[gt * args.num_heads + hv]);
        const float decay_t = metal::exp(-exp_a * m5_softplus_f32(a_raw + dt_b));

        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const uint64_t k_off = ((gt * args.num_heads + hv) * 3ull + hh) * 128ull + uint64_t(lane) * 4ull;
            const uint2 kv2 = *reinterpret_cast<device const uint2*>(k_p + k_off);
            float kf0, kf1, kf2, kf3;
            hix2_unpack_h2_word(kv2.x, kf0, kf1);
            hix2_unpack_h2_word(kv2.y, kf2, kf3);
            const float k_sq = kir_metal_wave_sum_f32(kf0 * kf0 + kf1 * kf1 + kf2 * kf2 + kf3 * kf3);
            const float k_inv = metal::rsqrt(k_sq + args.l2_eps);
            const float4 kn = float4(kf0 * k_inv, kf1 * k_inv, kf2 * k_inv, kf3 * k_inv);

            const float dsum = kir_metal_wave_sum_f32(metal::dot(sv, kn));
            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(gt * args.num_heads + hv) * 3ull + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;
            const float vf = hix2_h_bits2f(v_p[((gt * args.num_heads + hv) * 3ull + hh) * 64ull + dv]);
            const float scale = beta * (vf - decay * dsum);
            sv = decay * sv + kn * scale;
        }

        const uint64_t q_off = (gt * args.num_heads + hv) * 128ull + uint64_t(lane) * 4ull;
        const uint2 qv2 = *reinterpret_cast<device const uint2*>(q_p + q_off);
        float qf0, qf1, qf2, qf3;
        hix2_unpack_h2_word(qv2.x, qf0, qf1);
        hix2_unpack_h2_word(qv2.y, qf2, qf3);
        const float q_sq = kir_metal_wave_sum_f32(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3);
        const float q_inv = metal::rsqrt(q_sq + args.l2_eps) * args.q_scale;
        const float4 qn = float4(qf0 * q_inv, qf1 * q_inv, qf2 * q_inv, qf3 * q_inv);
        const float ysum = kir_metal_wave_sum_f32(metal::dot(sv, qn));
        if (lane == 0u) y_raw_p[(gt * args.num_heads + hv) * 64ull + dv] = ysum;

        if (args.banked_mode == 1u) {
            if (t < 16u && args.state_dst_vas[t] != 0ull) {
                *reinterpret_cast<device float4*>(args.state_dst_vas[t] + row_off * 4ull) = sv;
            }
        } else if (args.banked_mode == 2u) {
            const uint32_t dst_idx = tok0 + t;
            if (dst_idx < 16u && args.state_dst_vas[dst_idx] != 0ull) {
                *reinterpret_cast<device float4*>(args.state_dst_vas[dst_idx] + row_off * 4ull) = sv;
            }
        }
    }

    if (args.banked_mode == 0u && args.update_state != 0u) {
        *reinterpret_cast<device float4*>(args.state_dst_vas[seq_i * 2u] + row_off * 4ull) = sv;
    }
}

// ---------------------------------------------------------------------------
// 4. DSA Sparse MQA (NoPE, hd=256, n_kv=1) + Indexer Top-K Selection
// ---------------------------------------------------------------------------

template <bool INT8_KV>
static inline void m5_dsa_kv_commit_impl(constant Hix2Mistral5DsaKvCommitArgs& args, uint3 tg_id, uint tid) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens) return;

    const uint32_t pos0 = (args.pos_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.pos_ptr_va)
        : args.pos_imm;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    uint32_t blk, off;
    m5_kv_blk_pos(args.block_table_va, pos, blk, off);

    const uint64_t kv_blk_b = m5_kv_blk_bytes(args.head_dim, INT8_KV);
    const bool streaming = (args.res_va != 0ull);
    const uint64_t dst0_k_va = streaming
        ? (args.k_cache_va + uint64_t(blk) * (kv_blk_b * 2ull))
        : (args.k_cache_va + uint64_t(blk) * kv_blk_b);
    const uint64_t dst0_v_va = streaming
        ? (dst0_k_va + kv_blk_b)
        : (args.v_cache_va + uint64_t(blk) * kv_blk_b);
    int32_t ring_slot = -1;
    if (streaming && args.ring_kv_va != 0ull) {
        ring_slot = atomic_load_explicit(reinterpret_cast<device const atomic_int*>(args.res_va) + blk, memory_order_relaxed);
    }
    const bool has_ring = (ring_slot >= 0);
    const uint64_t dst1_k_va = has_ring ? (args.ring_kv_va + uint64_t(ring_slot) * (kv_blk_b * 2ull)) : 0ull;
    const uint64_t dst1_v_va = has_ring ? (dst1_k_va + kv_blk_b) : 0ull;

    if (!INT8_KV) {
        if (d < args.head_dim) {
            const uint64_t src_off = uint64_t(t) * args.head_dim + d;
            const uint64_t dst_off = uint64_t(off) * args.head_dim + d;
            const uint16_t kv_h = reinterpret_cast<device const uint16_t*>(args.k_in_va)[src_off];
            const uint16_t vv_h = reinterpret_cast<device const uint16_t*>(args.v_in_va)[src_off];
            reinterpret_cast<device uint16_t*>(dst0_k_va)[dst_off] = kv_h;
            reinterpret_cast<device uint16_t*>(dst0_v_va)[dst_off] = vv_h;
            if (has_ring) {
                reinterpret_cast<device uint16_t*>(dst1_k_va)[dst_off] = kv_h;
                reinterpret_cast<device uint16_t*>(dst1_v_va)[dst_off] = vv_h;
            }
        }
        if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
            const uint64_t phys_pos = uint64_t(blk) * 16ull + off;
            reinterpret_cast<device uint16_t*>(args.idx_k_cache_va)[phys_pos * args.idx_dim + d] =
                reinterpret_cast<device const uint16_t*>(args.idx_k_in_va)[uint64_t(t) * args.idx_dim + d];
        }
        return;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t grp = d >> 5;
    if (d < args.head_dim) {
        const uint64_t src_off = uint64_t(t) * args.head_dim + d;
        const uint64_t data_bytes = uint64_t(args.head_dim) * 16ull;
        const uint32_t groups_per_tok = args.head_dim >> 5;
        const uint64_t tok_elem_off = uint64_t(off) * args.head_dim + d;
        const uint64_t sc_elem_off = uint64_t(off) * groups_per_tok + grp;

        const float kv = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.k_in_va)[src_off]);
        const float k_amax = kir_metal_wave_max_f32(metal::fabs(kv));
        const uint16_t k_sc_h = hix2_f2h_bits(k_amax * (1.0f / 127.0f));
        const float k_sc_f = hix2_h_bits2f(k_sc_h);
        const float k_inv = (k_sc_f > 0.0f) ? (1.0f / k_sc_f) : 0.0f;
        const int8_t kq = int8_t(metal::clamp(int(metal::rint(kv * k_inv)), -127, 127));
        reinterpret_cast<device int8_t*>(dst0_k_va)[tok_elem_off] = kq;
        if (lane == 0u) reinterpret_cast<device uint16_t*>(dst0_k_va + data_bytes)[sc_elem_off] = k_sc_h;
        if (has_ring) {
            reinterpret_cast<device int8_t*>(dst1_k_va)[tok_elem_off] = kq;
            if (lane == 0u) reinterpret_cast<device uint16_t*>(dst1_k_va + data_bytes)[sc_elem_off] = k_sc_h;
        }

        const float vv = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.v_in_va)[src_off]);
        const float v_amax = kir_metal_wave_max_f32(metal::fabs(vv));
        const uint16_t v_sc_h = hix2_f2h_bits(v_amax * (1.0f / 127.0f));
        const float v_sc_f = hix2_h_bits2f(v_sc_h);
        const float v_inv = (v_sc_f > 0.0f) ? (1.0f / v_sc_f) : 0.0f;
        const int8_t vq = int8_t(metal::clamp(int(metal::rint(vv * v_inv)), -127, 127));
        reinterpret_cast<device int8_t*>(dst0_v_va)[tok_elem_off] = vq;
        if (lane == 0u) reinterpret_cast<device uint16_t*>(dst0_v_va + data_bytes)[sc_elem_off] = v_sc_h;
        if (has_ring) {
            reinterpret_cast<device int8_t*>(dst1_v_va)[tok_elem_off] = vq;
            if (lane == 0u) reinterpret_cast<device uint16_t*>(dst1_v_va + data_bytes)[sc_elem_off] = v_sc_h;
        }
    }
    if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
        const uint64_t isrc = uint64_t(t) * args.idx_dim + d;
        const uint64_t iblk_off = uint64_t(blk) * m5_kv_i8_blk_stride(args.idx_dim);
        const uint64_t idata_bytes = uint64_t(args.idx_dim) * 16ull;
        const uint32_t igroups = args.idx_dim >> 5;

        const float ikv = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.idx_k_in_va)[isrc]);
        const float ik_amax = kir_metal_wave_max_f32(metal::fabs(ikv));
        const uint16_t ik_sc_h = hix2_f2h_bits(ik_amax * (1.0f / 127.0f));
        const float ik_sc_f = hix2_h_bits2f(ik_sc_h);
        const float ik_inv = (ik_sc_f > 0.0f) ? (1.0f / ik_sc_f) : 0.0f;
        const int8_t ikq = int8_t(metal::clamp(int(metal::rint(ikv * ik_inv)), -127, 127));
        reinterpret_cast<device int8_t*>(args.idx_k_cache_va + iblk_off)[uint64_t(off) * args.idx_dim + d] = ikq;
        if (lane == 0u) {
            reinterpret_cast<device uint16_t*>(args.idx_k_cache_va + iblk_off + idata_bytes)[uint64_t(off) * igroups + grp] = ik_sc_h;
        }
    }
}

kernel void hix2_mistral5_dsa_kv_commit_f16(
    constant Hix2Mistral5DsaKvCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    m5_dsa_kv_commit_impl<false>(args, tg_id, tid);
}

kernel void hix2_mistral5_dsa_kv_commit_i8(
    constant Hix2Mistral5DsaKvCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    m5_dsa_kv_commit_impl<true>(args, tg_id, tid);
}

template <bool INT8_KV>
static inline void m5_dsa_idx_scores_impl(
    constant Hix2Mistral5DsaIdxScoresArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup uint32_t (*sK)[68],
    threadgroup uint32_t (*sQ)[68],
    threadgroup float (*sW)[8],
    threadgroup uint32_t* sBlk) {
    const uint32_t k0 = tg_id.x * 64u;
    const uint32_t t0 = tg_id.y * 32u;
    if (t0 >= args.m_tokens || k0 >= args.scores_stride) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_rem = (args.m_tokens - t0 < 32u) ? (args.m_tokens - t0) : 32u;
    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs_max = q_start + t0 + m_rem - 1u;
    if (k0 > q_abs_max) return;

    device const uint16_t* q_idx = reinterpret_cast<device const uint16_t*>(args.q_idx_va);
    device const uint16_t* w_proj = reinterpret_cast<device const uint16_t*>(args.w_proj_va);
    device const uint16_t* k_cache = reinterpret_cast<device const uint16_t*>(args.k_idx_cache_va);
    device float* sc_out = reinterpret_cast<device float*>(args.scores_out_va);

    if (m_rem == 1u && D == 128u && H <= 4u) {
        const uint32_t q_abs = q_start + t0;
        const uint64_t q_base = uint64_t(t0) * H * 128ull;
        const uint64_t w_base = uint64_t(t0) * H;
        if (tid < H * 32u) {
            const uint32_t hi = tid >> 5;
            const uint32_t l = tid & 31u;
            const uint2 qv = reinterpret_cast<device const uint2*>(q_idx + q_base + uint64_t(hi) * 128ull)[l];
            sQ[hi][l * 2u + 0u] = qv.x;
            sQ[hi][l * 2u + 1u] = qv.y;
        }
        if (tid < H) sW[0][tid] = hix2_h_bits2f(w_proj[w_base + tid]) * args.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* out_row = sc_out + uint64_t(t0) * args.scores_stride;
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t kp = k0 + wave * 8u + ki;
            if (kp >= args.scores_stride) break;
            if (kp > q_abs) {
                if (lane == 0u) out_row[kp] = -1.0e30f;
                continue;
            }
            uint32_t blk, off;
            m5_kv_blk_pos(args.block_table_va, kp, blk, off);
            uint2 kv;
            if (!INT8_KV) {
                const uint64_t phys_pos = uint64_t(blk) * 16ull + off;
                kv = reinterpret_cast<device const uint2*>(k_cache + phys_pos * 128ull)[lane];
            } else {
                const uint64_t blk_off = uint64_t(blk) * (128ull * 17ull);
                const uint32_t w4 = reinterpret_cast<device const uint32_t*>(
                    args.k_idx_cache_va + blk_off + uint64_t(off) * 128ull)[lane];
                const uint16_t sc_h = reinterpret_cast<device const uint16_t*>(
                    args.k_idx_cache_va + blk_off + 2048ull)[uint64_t(off) * 4ull + (lane >> 3)];
                kv = m5_i8x4_to_h2(w4, sc_h);
            }
            float tot = 0.0f;
            for (uint32_t hi = 0u; hi < H; ++hi) {
                const uint2 qv = uint2(sQ[hi][lane * 2u], sQ[hi][lane * 2u + 1u]);
                float d = hix2_dot2_u32(qv.x, kv.x, hix2_dot2_u32(qv.y, kv.y, 0.0f));
                d = kir_metal_wave_sum_f32(d);
                if (d > 0.0f) tot += d * sW[0][hi];
            }
            if (lane == 0u) out_row[kp] = tot;
        }
        return;
    }

    if (D != 128u || H > 8u) {
        const uint32_t k_pos = k0 + wave * 8u;
        for (uint32_t m_off = 0u; m_off < m_rem; ++m_off) {
            const uint32_t m = t0 + m_off;
            const uint32_t q_abs = q_start + m;
            device float* out_row = sc_out + uint64_t(m) * args.scores_stride;
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t kp = k_pos + ki;
                if (kp >= args.scores_stride) break;
                if (kp > q_abs) {
                    if (lane == 0u) out_row[kp] = -1.0e30f;
                    continue;
                }
                uint32_t blk, off;
                m5_kv_blk_pos(args.block_table_va, kp, blk, off);
                device const uint16_t* q_m = q_idx + uint64_t(m) * H * D;
                device const uint16_t* w_m = w_proj + uint64_t(m) * H;
                float total = 0.0f;
                if (!INT8_KV) {
                    const uint64_t phys_pos = uint64_t(blk) * 16ull + off;
                    device const uint16_t* k_row = k_cache + phys_pos * D;
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            dot += hix2_h_bits2f(k_row[d]) * hix2_h_bits2f(q_m[uint64_t(h) * D + d]);
                        }
                        dot = kir_metal_wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                    }
                } else {
                    const uint64_t blk_off = uint64_t(blk) * m5_kv_i8_blk_stride(D);
                    device const int8_t* k_row = reinterpret_cast<device const int8_t*>(
                        args.k_idx_cache_va + blk_off + uint64_t(off) * D);
                    device const uint16_t* k_sc = reinterpret_cast<device const uint16_t*>(
                        args.k_idx_cache_va + blk_off + uint64_t(D) * 16ull + uint64_t(off) * (D >> 5) * 2ull);
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            dot += (float(k_row[d]) * hix2_h_bits2f(k_sc[d >> 5])) * hix2_h_bits2f(q_m[uint64_t(h) * D + d]);
                        }
                        dot = kir_metal_wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                    }
                }
                if (lane == 0u) out_row[kp] = total;
            }
        }
        return;
    }

    if (tid < 4u) {
        const uint32_t k_blk_start = k0 + tid * 16u;
        if (k_blk_start <= q_abs_max && k_blk_start < args.scores_stride) {
            sBlk[tid] = (args.block_table_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(args.block_table_va)[k_blk_start >> 4]
                : (k_blk_start >> 4);
        } else {
            sBlk[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!INT8_KV) {
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint32_t kb = idx >> 4;
            const uint32_t c = idx & 15u;
            const uint32_t kp = k0 + kb;
            uint4 kv = uint4(0u);
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t phys_pos = uint64_t(sBlk[kb >> 4]) * 16ull + (kb & 15u);
                kv = reinterpret_cast<device const uint4*>(k_cache + phys_pos * 128ull)[c];
            }
            sK[kb][c * 4u + 0u] = kv.x;
            sK[kb][c * 4u + 1u] = kv.y;
            sK[kb][c * 4u + 2u] = kv.z;
            sK[kb][c * 4u + 3u] = kv.w;
        }
    } else {
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 256u) {
            const uint32_t kb = idx >> 3;
            const uint32_t c = idx & 7u;
            const uint32_t kp = k0 + kb;
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t blk_off = uint64_t(sBlk[kb >> 4]) * (128ull * 17ull);
                const uint32_t off = kb & 15u;
                const uint4 w4 = reinterpret_cast<device const uint4*>(
                    args.k_idx_cache_va + blk_off + uint64_t(off) * 128ull)[c];
                const uint16_t sc_h = reinterpret_cast<device const uint16_t*>(
                    args.k_idx_cache_va + blk_off + 2048ull)[uint64_t(off) * 4ull + (c >> 1)];
                const uint2 p0 = m5_i8x4_to_h2(w4.x, sc_h);
                const uint2 p1 = m5_i8x4_to_h2(w4.y, sc_h);
                const uint2 p2 = m5_i8x4_to_h2(w4.z, sc_h);
                const uint2 p3 = m5_i8x4_to_h2(w4.w, sc_h);
                h0 = p0.x; h1 = p0.y; h2 = p1.x; h3 = p1.y;
                h4 = p2.x; h5 = p2.y; h6 = p3.x; h7 = p3.y;
            }
            sK[kb][c * 8u + 0u] = h0; sK[kb][c * 8u + 1u] = h1;
            sK[kb][c * 8u + 2u] = h2; sK[kb][c * 8u + 3u] = h3;
            sK[kb][c * 8u + 4u] = h4; sK[kb][c * 8u + 5u] = h5;
            sK[kb][c * 8u + 6u] = h6; sK[kb][c * 8u + 7u] = h7;
        }
    }
    for (uint32_t idx = tid; idx < m_rem * H; idx += 256u) {
        const uint32_t mi = idx / H;
        const uint32_t hi = idx - mi * H;
        sW[mi][hi] = hix2_h_bits2f(w_proj[uint64_t(t0 + mi) * H + hi]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t m_base = wave * 4u;
    if (m_base >= m_rem) return;

    const uint32_t kl0 = lane;
    const uint32_t kl1 = lane + 32u;
    const uint32_t kp0 = k0 + kl0;
    const uint32_t kp1 = k0 + kl1;

    float total0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool k0_live = (kp0 < args.scores_stride) && (kp0 <= q_abs_max);
    const bool k1_live = (kp1 < args.scores_stride) && (kp1 <= q_abs_max);
    if (k0_live || k1_live) {
        for (uint32_t h = 0u; h < H; ++h) {
            float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t c4 = 0u; c4 < 16u; ++c4) {
                const uint4 ka = uint4(sK[kl0][c4 * 4u + 0u], sK[kl0][c4 * 4u + 1u], sK[kl0][c4 * 4u + 2u], sK[kl0][c4 * 4u + 3u]);
                const uint4 kb = uint4(sK[kl1][c4 * 4u + 0u], sK[kl1][c4 * 4u + 1u], sK[kl1][c4 * 4u + 2u], sK[kl1][c4 * 4u + 3u]);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t mi = (m_base + r < m_rem) ? (m_base + r) : m_base;
                    const uint4 qw4 = reinterpret_cast<device const uint4*>(
                        q_idx + (uint64_t(t0 + mi) * H + h) * 128ull)[c4];
                    dot0[r] = hix2_dot_u4_f16(qw4, ka, dot0[r]);
                    dot1[r] = hix2_dot_u4_f16(qw4, kb, dot1[r]);
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (dot0[r] > 0.0f) total0[r] += dot0[r] * sW[m_base + r][h];
                if (dot1[r] > 0.0f) total1[r] += dot1[r] * sW[m_base + r][h];
            }
        }
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m_off = m_base + r;
        if (m_off < m_rem) {
            const uint32_t q_abs = q_start + t0 + m_off;
            device float* row = sc_out + uint64_t(t0 + m_off) * args.scores_stride;
            if (kp0 < args.scores_stride) row[kp0] = (kp0 <= q_abs) ? total0[r] : -1.0e30f;
            if (kp1 < args.scores_stride) row[kp1] = (kp1 <= q_abs) ? total1[r] : -1.0e30f;
        }
    }
}

kernel void hix2_mistral5_dsa_idx_scores_f16(
    constant Hix2Mistral5DsaIdxScoresArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t sK[64][68];
    threadgroup uint32_t sQ[4][68];
    threadgroup float sW[32][8];
    threadgroup uint32_t sBlk[4];
    m5_dsa_idx_scores_impl<false>(args, tg_id, tid, sK, sQ, sW, sBlk);
}

kernel void hix2_mistral5_dsa_idx_scores_i8(
    constant Hix2Mistral5DsaIdxScoresArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t sK[64][68];
    threadgroup uint32_t sQ[4][68];
    threadgroup float sW[32][8];
    threadgroup uint32_t sBlk[4];
    m5_dsa_idx_scores_impl<true>(args, tg_id, tid, sK, sQ, sW, sBlk);
}

kernel void hix2_mistral5_dsa_idx_scores_i8_sdot4(
    constant Hix2Mistral5DsaIdxScoresArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t k0 = tg_id.x * 64u;
    const uint32_t t0 = tg_id.y * 32u;
    if (t0 >= args.m_tokens || k0 >= args.scores_stride) return;

    const uint32_t m_rem = (args.m_tokens - t0 < 32u) ? (args.m_tokens - t0) : 32u;
    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim;
    if (D != 128u || H > 8u) return;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs_max = q_start + t0 + m_rem - 1u;
    if (k0 > q_abs_max) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint16_t* q_idx = reinterpret_cast<device const uint16_t*>(args.q_idx_va);
    device const uint16_t* w_proj = reinterpret_cast<device const uint16_t*>(args.w_proj_va);
    device float* sc_out = reinterpret_cast<device float*>(args.scores_out_va);

    // ~16 KiB TG memory
    threadgroup uint32_t sK_i8[64][36];
    threadgroup uint32_t sQ_i8[32][36];
    threadgroup float sK_sc32[64][4];
    threadgroup float sQ_sc[32];
    threadgroup float sW[32][8];
    threadgroup uint32_t sBlk[4];

    if (tid < 4u) {
        const uint32_t k_blk_start = k0 + tid * 16u;
        if (k_blk_start <= q_abs_max && k_blk_start < args.scores_stride) {
            sBlk[tid] = (args.block_table_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(args.block_table_va)[k_blk_start >> 4]
                : (k_blk_start >> 4);
        } else {
            sBlk[tid] = 0u;
        }
    }
    for (uint32_t idx = tid; idx < m_rem * H; idx += 256u) {
        const uint32_t mi = idx / H;
        const uint32_t hi = idx - mi * H;
        sW[mi][hi] = hix2_h_bits2f(w_proj[uint64_t(t0 + mi) * H + hi]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t kb = wave * 8u + r;
        const uint32_t kp = k0 + kb;
        uint32_t w4 = 0u;
        if (kp <= q_abs_max && kp < args.scores_stride) {
            const uint64_t blk_off = uint64_t(sBlk[kb >> 4]) * (128ull * 17ull);
            const uint32_t off = kb & 15u;
            w4 = reinterpret_cast<device const uint32_t*>(
                args.k_idx_cache_va + blk_off + uint64_t(off) * 128ull)[lane];
            if (lane < 4u) {
                const uint16_t sc_h = reinterpret_cast<device const uint16_t*>(
                    args.k_idx_cache_va + blk_off + 2048ull)[uint64_t(off) * 4ull + lane];
                sK_sc32[kb][lane] = hix2_h_bits2f(sc_h);
            }
        } else if (lane < 4u) {
            sK_sc32[kb][lane] = 0.0f;
        }
        sK_i8[kb][lane] = w4;
    }

    const uint32_t m_base = wave * 4u;
    const uint32_t kl0 = lane;
    const uint32_t kl1 = lane + 32u;
    const uint32_t kp0 = k0 + kl0;
    const uint32_t kp1 = k0 + kl1;
    const bool k0_live = (kp0 < args.scores_stride) && (kp0 <= q_abs_max);
    const bool k1_live = (kp1 < args.scores_stride) && (kp1 <= q_abs_max);

    float total0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t mi = wave * 4u + r;
            uint32_t packed = 0u;
            float sc = 0.0f;
            if (mi < m_rem) {
                const uint2 qv = reinterpret_cast<device const uint2*>(
                    q_idx + (uint64_t(t0 + mi) * H + h) * 128ull)[lane];
                float x0, x1, x2, x3;
                hix2_unpack_h2_word(qv.x, x0, x1);
                hix2_unpack_h2_word(qv.y, x2, x3);
                const float amax = kir_metal_wave_max_f32(
                    metal::fmax(metal::fmax(metal::fabs(x0), metal::fabs(x1)),
                                metal::fmax(metal::fabs(x2), metal::fabs(x3))));
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sc = amax * (1.0f / 127.0f);
                packed = kir_metal_pack_i8x4(x0, x1, x2, x3, inv);
            }
            sQ_i8[mi][lane] = packed;
            if (lane == 0u) sQ_sc[mi] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_base < m_rem && (k0_live || k1_live)) {
            float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = 0u; g < 4u; ++g) {
                const float ksc0 = sK_sc32[kl0][g];
                const float ksc1 = sK_sc32[kl1][g];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    int32_t a = 0;
                    int32_t b = 0;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t qw = sQ_i8[m_base + r][g * 8u + i];
                        a = hix2_dot_i8x4_s16(qw, sK_i8[kl0][g * 8u + i], a);
                        b = hix2_dot_i8x4_s16(qw, sK_i8[kl1][g * 8u + i], b);
                    }
                    dot0[r] = metal::fma(float(a), ksc0, dot0[r]);
                    dot1[r] = metal::fma(float(b), ksc1, dot1[r]);
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                const float qsw = sQ_sc[m_base + r] * sW[m_base + r][h];
                if (dot0[r] > 0.0f) total0[r] = metal::fma(dot0[r], qsw, total0[r]);
                if (dot1[r] > 0.0f) total1[r] = metal::fma(dot1[r], qsw, total1[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m_off = m_base + r;
        if (m_off < m_rem) {
            const uint32_t q_abs = q_start + t0 + m_off;
            device float* row = sc_out + uint64_t(t0 + m_off) * args.scores_stride;
            if (kp0 < args.scores_stride) row[kp0] = (kp0 <= q_abs) ? total0[r] : -1.0e30f;
            if (kp1 < args.scores_stride) row[kp1] = (kp1 <= q_abs) ? total1[r] : -1.0e30f;
        }
    }
}

kernel void hix2_mistral5_dsa_idx_topk_select(
    constant Hix2Mistral5DsaIdxTopkArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    if (m >= args.m_tokens || args.topk == 0u) return;

    const uint32_t lane = tid & 31u;
    const uint32_t w_half = tid >> 7;
    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t n_valid = q_start + m + 1u;

    device int32_t* out_ids = reinterpret_cast<device int32_t*>(args.topk_ids_va) + uint64_t(m) * args.topk;
    if (n_valid <= args.topk) {
        for (uint32_t i = tid; i < args.topk; i += 256u) {
            out_ids[i] = (i < n_valid) ? int32_t(i) : -1;
        }
        return;
    }

    constexpr uint32_t kCandCap = 2048u;
    threadgroup atomic_uint s_hist_p1[2][2048];
    threadgroup atomic_uint s_hist_small[128];
    threadgroup uint32_t s_wave_sum[8];
    threadgroup atomic_uint s_bkt0;
    threadgroup atomic_uint s_gt0_tot;
    threadgroup atomic_uint s_cand0_tot;
    threadgroup atomic_uint s_out_gt;
    threadgroup atomic_uint s_cand_n;
    threadgroup uint32_t s_prefix;
    threadgroup uint32_t s_mask;
    threadgroup uint32_t s_need;

    device const float* sc_row = reinterpret_cast<device const float*>(args.scores_va) + uint64_t(m) * args.scores_stride;
    for (uint32_t b = tid; b < 4096u; b += 256u) {
        atomic_store_explicit(&s_hist_p1[b >> 11][b & 2047u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = tid; i < n_valid; i += 256u) {
        const uint32_t ord = m5_float_to_ord(sc_row[i]);
        atomic_fetch_add_explicit(&s_hist_p1[w_half][ord >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t grp_sum = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = atomic_load_explicit(&s_hist_p1[0][b], memory_order_relaxed) +
                           atomic_load_explicit(&s_hist_p1[1][b], memory_order_relaxed);
        atomic_store_explicit(&s_hist_p1[0][b], c, memory_order_relaxed);
        grp_sum += c;
    }
    uint32_t w_inc = grp_sum;
    for (ushort off = 1u; off < 32u; off <<= 1) {
        const uint32_t up = metal::simd_shuffle_up(w_inc, off);
        if (lane >= uint32_t(off)) w_inc += up;
    }
    if (lane == 31u) s_wave_sum[tid >> 5] = w_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t w_base = 0u;
    const uint32_t my_wave = tid >> 5;
    for (uint32_t w = 0u; w < my_wave; ++w) w_base += s_wave_sum[w];
    const uint32_t grp_exc = w_base + w_inc - grp_sum;

    if (tid == 0u) {
        atomic_store_explicit(&s_bkt0, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_gt0_tot, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_cand0_tot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (grp_exc < args.topk && grp_exc + grp_sum >= args.topk) {
        uint32_t cur = grp_exc;
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = atomic_load_explicit(&s_hist_p1[0][b], memory_order_relaxed);
            if (cur < args.topk && cur + c >= args.topk) {
                atomic_store_explicit(&s_bkt0, b, memory_order_relaxed);
                atomic_store_explicit(&s_gt0_tot, cur, memory_order_relaxed);
                atomic_store_explicit(&s_cand0_tot, c, memory_order_relaxed);
                break;
            }
            cur += c;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_out_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_cand_n, 0u, memory_order_relaxed);
        s_prefix = 0u;
        s_mask = 0xFFE00000u;
        s_need = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t bkt0 = atomic_load_explicit(&s_bkt0, memory_order_relaxed);
    const uint32_t gt0_tot = atomic_load_explicit(&s_gt0_tot, memory_order_relaxed);
    const uint32_t cand0_tot = atomic_load_explicit(&s_cand0_tot, memory_order_relaxed);

    // Emit > bkt0 directly, then 3x 7-bit radix refinement over the boundary bucket.
    for (uint32_t i = tid; i < n_valid; i += 256u) {
        const uint32_t ord = m5_float_to_ord(sc_row[i]);
        if ((ord >> 21) > bkt0) {
            const uint32_t slot = atomic_fetch_add_explicit(&s_out_gt, 1u, memory_order_relaxed);
            if (slot < args.topk) out_ids[slot] = int32_t(i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t need_rem = args.topk - gt0_tot;
    if (cand0_tot <= need_rem) {
        for (uint32_t i = tid; i < n_valid; i += 256u) {
            const uint32_t ord = m5_float_to_ord(sc_row[i]);
            if ((ord >> 21) == bkt0) {
                const uint32_t slot = atomic_fetch_add_explicit(&s_out_gt, 1u, memory_order_relaxed);
                if (slot < args.topk) out_ids[slot] = int32_t(i);
            }
        }
        return;
    }
    (void)kCandCap;

    if (tid == 0u) {
        s_prefix = bkt0 << 21;
        s_mask = 0xFFE00000u;
        s_need = need_rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = uint32_t(14 - pass * 7);
        if (tid < 128u) atomic_store_explicit(&s_hist_small[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t pfx = s_prefix;
        const uint32_t msk = s_mask;
        for (uint32_t i = tid; i < n_valid; i += 256u) {
            const uint32_t ord = m5_float_to_ord(sc_row[i]);
            if ((ord & msk) == pfx) {
                atomic_fetch_add_explicit(&s_hist_small[(ord >> shift) & 0x7Fu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint32_t need = s_need;
            uint32_t cum = 0u;
            uint32_t picked = 0u;
            for (int b = 127; b >= 0; --b) {
                const uint32_t c = atomic_load_explicit(&s_hist_small[b], memory_order_relaxed);
                if (cum + c >= need) {
                    picked = uint32_t(b);
                    s_need = need - cum;
                    break;
                }
                cum += c;
            }
            s_prefix = pfx | (picked << shift);
            s_mask = msk | (0x7Fu << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = tid; i < n_valid; i += 256u) {
        const uint32_t ord = m5_float_to_ord(sc_row[i]);
        if ((ord >> 21) == bkt0 && ord > thresh) {
            const uint32_t slot = atomic_fetch_add_explicit(&s_out_gt, 1u, memory_order_relaxed);
            if (slot < args.topk) out_ids[slot] = int32_t(i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_out_gt, memory_order_relaxed) < args.topk) {
        for (uint32_t i = tid; i < n_valid; i += 256u) {
            if (m5_float_to_ord(sc_row[i]) == thresh) {
                const uint32_t slot = atomic_fetch_add_explicit(&s_out_gt, 1u, memory_order_relaxed);
                if (slot < args.topk) out_ids[slot] = int32_t(i);
            }
        }
    }
}

template <bool INT8_KV>
static inline void m5_dsa_mqa_decode_splitk_impl(
    constant Hix2Mistral5DsaMqaDecodeArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* s_red) {
    const uint32_t h = tg_id.x;
    const uint32_t sp = tg_id.y;
    const uint32_t m = tg_id.z;
    if (h >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<device const uint32_t*>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    const uint64_t lse_idx = (uint64_t(m) * args.n_q_heads + h) * args.num_splits + sp;
    device float* partial = reinterpret_cast<device float*>(args.partial_va) + lse_idx * 256ull;
    device float* lse_out = reinterpret_cast<device float*>(args.lse_va);

    if (k0 >= k1) {
        if (tid == 0u) lse_out[lse_idx] = -1.0e30f;
        for (int i = 0; i < 4; ++i) partial[tid * 4u + i] = 0.0f;
        return;
    }

    device const uint16_t* q_row = reinterpret_cast<device const uint16_t*>(args.q_va) +
                                   (uint64_t(m) * args.n_q_heads + h) * 256ull;
    float qv[4];
    for (int i = 0; i < 4; ++i) qv[i] = hix2_h_bits2f(q_row[tid * 4u + i]) * args.scale;

    device const int32_t* tk_ids = use_topk
        ? (reinterpret_cast<device const int32_t*>(args.topk_ids_va) + uint64_t(m) * args.topk)
        : nullptr;

    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t grp = tid >> 3;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : int32_t(idx);
        if (kp < 0 || uint32_t(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, uint32_t(kp), blk, off);
        uint64_t k_blk_va = 0ull, v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot = 0.0f;
        uint64_t tok_off = 0ull;
        if (!INT8_KV) {
            tok_off = uint64_t(off) * 256ull + tid * 4u;
            device const uint16_t* kp_ptr = reinterpret_cast<device const uint16_t*>(k_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) dot += qv[i] * hix2_h_bits2f(kp_ptr[i]);
        } else {
            const uint32_t kw = reinterpret_cast<device const uint32_t*>(k_blk_va + uint64_t(off) * 256ull)[tid];
            const char4 kc = as_type<char4>(kw);
            const float k_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(k_blk_va + 4096ull)[uint64_t(off) * 8ull + grp]);
            dot = (qv[0] * float(kc.x) + qv[1] * float(kc.y) + qv[2] * float(kc.z) + qv[3] * float(kc.w)) * k_sc;
        }
        const float score = kir_metal_block_sum_f32<64>(dot, tid, s_red);

        const float new_max = (score > max_l) ? score : max_l;
        const float rescale = (max_l > -1.0e20f) ? metal::exp(max_l - new_max) : 0.0f;
        const float w = metal::exp(score - new_max);
        sum_exp = sum_exp * rescale + w;
        if (!INT8_KV) {
            device const uint16_t* vp_ptr = reinterpret_cast<device const uint16_t*>(v_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) acc[i] = acc[i] * rescale + w * hix2_h_bits2f(vp_ptr[i]);
        } else {
            const uint32_t vw = reinterpret_cast<device const uint32_t*>(v_blk_va + uint64_t(off) * 256ull)[tid];
            const char4 vc = as_type<char4>(vw);
            const float v_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(v_blk_va + 4096ull)[uint64_t(off) * 8ull + grp]);
            const float w_v = w * v_sc;
            acc[0] = acc[0] * rescale + w_v * float(vc.x);
            acc[1] = acc[1] * rescale + w_v * float(vc.y);
            acc[2] = acc[2] * rescale + w_v * float(vc.z);
            acc[3] = acc[3] * rescale + w_v * float(vc.w);
        }
        max_l = new_max;
    }

    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < 4; ++i) partial[tid * 4u + i] = acc[i] * inv_s;
    if (tid == 0u) lse_out[lse_idx] = (sum_exp > 0.0f) ? (max_l + metal::log(sum_exp)) : -1.0e30f;
}

kernel void hix2_mistral5_dsa_mqa_decode_splitk_f16(
    constant Hix2Mistral5DsaMqaDecodeArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[2];
    m5_dsa_mqa_decode_splitk_impl<false>(args, tg_id, tid, s_red);
}

kernel void hix2_mistral5_dsa_mqa_decode_splitk_i8(
    constant Hix2Mistral5DsaMqaDecodeArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[2];
    m5_dsa_mqa_decode_splitk_impl<true>(args, tg_id, tid, s_red);
}

kernel void hix2_mistral5_dsa_mqa_reduce_f16(
    constant Hix2Mistral5DsaMqaReduceArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t h = tg_id.x;
    const uint32_t m = tg_id.y;
    const uint32_t d = tid;
    if (h >= args.n_q_heads || m >= args.m_tokens || d >= args.head_dim) return;

    const uint64_t base_sp = (uint64_t(m) * args.n_q_heads + h) * args.num_splits;
    device const float* lse = reinterpret_cast<device const float*>(args.lse_va) + base_sp;
    device const float* partial = reinterpret_cast<device const float*>(args.partial_va) + base_sp * args.head_dim;

    float max_l = -1.0e30f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > max_l) max_l = l;
    }
    float w_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > -1.0e20f) {
            const float w = metal::exp(l - max_l);
            w_sum += w;
            acc += w * partial[uint64_t(s) * args.head_dim + d];
        }
    }
    const uint64_t out_idx = (uint64_t(m) * args.n_q_heads + h) * args.head_dim + d;
    reinterpret_cast<device uint16_t*>(args.out_va)[out_idx] = hix2_f2h_bits((w_sum > 0.0f) ? (acc / w_sum) : 0.0f);
}

template <bool INT8_KV>
static inline void m5_dsa_mqa_decode_4h_impl(constant Hix2Mistral5DsaMqaDecodeArgs& args, uint3 tg_id, uint tid) {
    const uint32_t qh_base = tg_id.x * 4u;
    const uint32_t sp = tg_id.y;
    const uint32_t m = tg_id.z;
    if (qh_base >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const uint32_t lane = tid & 31u;
    const uint32_t n_qh_loc = (args.n_q_heads - qh_base < 4u) ? (args.n_q_heads - qh_base) : 4u;

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<device const uint32_t*>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    device float* lse_out = reinterpret_cast<device float*>(args.lse_va);
    if (k0 >= k1) {
        for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
            const uint64_t lse_idx = (uint64_t(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
            if (lane == 0u) lse_out[lse_idx] = -1.0e30f;
            device float* p_out = reinterpret_cast<device float*>(args.partial_va) + lse_idx * 256ull + lane * 8u;
            *reinterpret_cast<device float4*>(p_out + 0u) = float4(0.0f);
            *reinterpret_cast<device float4*>(p_out + 4u) = float4(0.0f);
        }
        return;
    }

    uint4 q4[4];
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        if (hi < n_qh_loc) {
            q4[hi] = reinterpret_cast<device const uint4*>(
                args.q_va + (uint64_t(m) * args.n_q_heads + qh_base + hi) * 512ull)[lane];
        } else {
            q4[hi] = uint4(0u);
        }
    }

    device const int32_t* tk_ids = use_topk
        ? (reinterpret_cast<device const int32_t*>(args.topk_ids_va) + uint64_t(m) * args.topk)
        : nullptr;

    float max_l[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
    float sum_exp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8] = {};
    const uint32_t grp = lane >> 2;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : int32_t(idx);
        if (kp < 0 || uint32_t(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, uint32_t(kp), blk, off);
        uint64_t k_blk_va = 0ull, v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!INT8_KV) {
            const uint4 k4 = reinterpret_cast<device const uint4*>(k_blk_va + uint64_t(off) * 512ull)[lane];
            for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
                dot[hi] = hix2_dot_u4_f16(k4, q4[hi], 0.0f);
            }
        } else {
            const uint2 kw2 = reinterpret_cast<device const uint2*>(k_blk_va + uint64_t(off) * 256ull)[lane];
            const char4 kc0 = as_type<char4>(kw2.x);
            const char4 kc1 = as_type<char4>(kw2.y);
            const float k_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(k_blk_va + 4096ull)[uint64_t(off) * 8ull + grp]);
            const float kf[8] = {float(kc0.x), float(kc0.y), float(kc0.z), float(kc0.w),
                                 float(kc1.x), float(kc1.y), float(kc1.z), float(kc1.w)};
            for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
                float qf[8];
                hix2_unpack_h2_word(q4[hi].x, qf[0], qf[1]);
                hix2_unpack_h2_word(q4[hi].y, qf[2], qf[3]);
                hix2_unpack_h2_word(q4[hi].z, qf[4], qf[5]);
                hix2_unpack_h2_word(q4[hi].w, qf[6], qf[7]);
                float d = 0.0f;
                for (int i = 0; i < 8; ++i) d += qf[i] * kf[i];
                dot[hi] = d * k_sc;
            }
        }
        kir_metal_wave_sum4_f32(dot[0], dot[1], dot[2], dot[3]);

        float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rescale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
            const float sc = dot[hi] * args.scale;
            const float nm = (sc > max_l[hi]) ? sc : max_l[hi];
            const float rs = (max_l[hi] > -1.0e20f) ? metal::exp(max_l[hi] - nm) : 0.0f;
            const float wt = metal::exp(sc - nm);
            sum_exp[hi] = sum_exp[hi] * rs + wt;
            max_l[hi] = nm;
            rescale[hi] = rs;
            w[hi] = wt;
        }

        if (!INT8_KV) {
            const uint4 v4 = reinterpret_cast<device const uint4*>(v_blk_va + uint64_t(off) * 512ull)[lane];
            float vf[8];
            hix2_unpack_h2_word(v4.x, vf[0], vf[1]);
            hix2_unpack_h2_word(v4.y, vf[2], vf[3]);
            hix2_unpack_h2_word(v4.z, vf[4], vf[5]);
            hix2_unpack_h2_word(v4.w, vf[6], vf[7]);
            for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
                for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rescale[hi] + w[hi] * vf[i];
            }
        } else {
            const uint2 vw2 = reinterpret_cast<device const uint2*>(v_blk_va + uint64_t(off) * 256ull)[lane];
            const char4 vc0 = as_type<char4>(vw2.x);
            const char4 vc1 = as_type<char4>(vw2.y);
            const float v_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(v_blk_va + 4096ull)[uint64_t(off) * 8ull + grp]);
            const float vf[8] = {float(vc0.x), float(vc0.y), float(vc0.z), float(vc0.w),
                                 float(vc1.x), float(vc1.y), float(vc1.z), float(vc1.w)};
            for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
                const float wv = w[hi] * v_sc;
                for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rescale[hi] + wv * vf[i];
            }
        }
    }

    for (uint32_t hi = 0u; hi < n_qh_loc; ++hi) {
        const uint64_t lse_idx = (uint64_t(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
        const float inv_s = (sum_exp[hi] > 0.0f) ? (1.0f / sum_exp[hi]) : 0.0f;
        device float* p_out = reinterpret_cast<device float*>(args.partial_va) + lse_idx * 256ull + lane * 8u;
        *reinterpret_cast<device float4*>(p_out + 0u) = float4(acc[hi][0], acc[hi][1], acc[hi][2], acc[hi][3]) * inv_s;
        *reinterpret_cast<device float4*>(p_out + 4u) = float4(acc[hi][4], acc[hi][5], acc[hi][6], acc[hi][7]) * inv_s;
        if (lane == 0u) lse_out[lse_idx] = (sum_exp[hi] > 0.0f) ? (max_l[hi] + metal::log(sum_exp[hi])) : -1.0e30f;
    }
}

kernel void hix2_mistral5_dsa_mqa_decode_4h_f16(
    constant Hix2Mistral5DsaMqaDecodeArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    m5_dsa_mqa_decode_4h_impl<false>(args, tg_id, tid);
}

kernel void hix2_mistral5_dsa_mqa_decode_4h_i8(
    constant Hix2Mistral5DsaMqaDecodeArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    m5_dsa_mqa_decode_4h_impl<true>(args, tg_id, tid);
}

template <bool INT8_KV>
static inline void m5_dsa_mqa_prefill_impl(
    constant Hix2Mistral5DsaMqaPrefillArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup uint32_t (*sK)[128],
    threadgroup int32_t* s_ids,
    threadgroup uint64_t* s_v_va,
    threadgroup uint32_t* s_v_off) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = tg_id.x * 4u + wave;
    const uint32_t m = tg_id.y;
    if (m >= args.m_tokens || args.head_dim != 256u || args.n_q_heads == 0u) return;

    const uint32_t n_valid = args.q_start_pos + m + 1u;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;
    const bool h_act = (h < args.n_q_heads);

    if (eff_len == 0u) {
        if (h_act) {
            reinterpret_cast<device uint4*>(args.out_va + (uint64_t(m) * args.n_q_heads + h) * 512ull)[lane] = uint4(0u);
        }
        return;
    }

    uint4 q_u4 = h_act
        ? reinterpret_cast<device const uint4*>(args.q_va + (uint64_t(m) * args.n_q_heads + h) * 512ull)[lane]
        : uint4(0u);
    device const int32_t* tk_ids = use_topk
        ? (reinterpret_cast<device const int32_t*>(args.topk_ids_va) + uint64_t(m) * args.topk)
        : nullptr;

    const float scale_log2 = args.scale * HIX2_LOG2E;
    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t grp = lane >> 2;

    for (uint32_t k0 = 0u; k0 < eff_len; k0 += 16u) {
        int32_t kp_self = -1;
        if (lane < 16u && (k0 + lane) < eff_len) {
            const int32_t raw_kp = use_topk ? tk_ids[k0 + lane] : int32_t(k0 + lane);
            kp_self = (raw_kp >= 0 && uint32_t(raw_kp) < n_valid) ? raw_kp : -1;
        }
        if (wave == 0u && lane < 16u) s_ids[lane] = kp_self;

        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t r = wave + s * 4u;
            const int32_t kp = metal::simd_shuffle(kp_self, ushort(r));
            uint4 kr = uint4(0u);
            uint64_t v_va = 0ull;
            uint32_t off = 0u;
            if (kp >= 0) {
                uint32_t blk;
                m5_kv_blk_pos(args.block_table_va, uint32_t(kp), blk, off);
                uint64_t k_va = 0ull;
                m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_va, v_va);
                if constexpr (!INT8_KV) {
                    kr = reinterpret_cast<device const uint4*>(k_va + uint64_t(off) * 512ull)[lane];
                } else {
                    const uint2 kw = reinterpret_cast<device const uint2*>(k_va + uint64_t(off) * 256ull)[lane];
                    const uint16_t ksc = reinterpret_cast<device const uint16_t*>(k_va + 4096ull)[uint64_t(off) * 8ull + grp];
                    const uint2 kp0 = m5_i8x4_to_h2(kw.x, ksc);
                    const uint2 kp1 = m5_i8x4_to_h2(kw.y, ksc);
                    kr = uint4(kp0.x, kp0.y, kp1.x, kp1.y);
                }
            }
            if (lane == 0u) {
                s_v_va[r] = v_va;
                s_v_off[r] = off;
            }
            sK[r][lane * 4u + 0u] = kr.x;
            sK[r][lane * 4u + 1u] = kr.y;
            sK[r][lane * 4u + 2u] = kr.z;
            sK[r][lane * 4u + 3u] = kr.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h_act) {
            float sc[16];
            float bmax = -1.0e30f;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint4 kv = uint4(sK[r][lane * 4u + 0u], sK[r][lane * 4u + 1u], sK[r][lane * 4u + 2u], sK[r][lane * 4u + 3u]);
                const float d = kir_metal_wave_sum_f32(hix2_dot_u4_f16(q_u4, kv, 0.0f));
                sc[r] = (s_ids[r] >= 0) ? (d * scale_log2) : -1.0e30f;
                bmax = (sc[r] > bmax) ? sc[r] : bmax;
            }
            if (bmax > -1.0e20f) {
                const float new_max = (bmax > max_l) ? bmax : max_l;
                const float rescale = (max_l > -1.0e20f) ? metal::exp2(max_l - new_max) : 0.0f;
                sum_exp *= rescale;
                for (int i = 0; i < 8; ++i) acc[i] *= rescale;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    if (s_ids[r] >= 0) {
                        const float w = metal::exp2(sc[r] - new_max);
                        sum_exp += w;
                        const uint64_t v_va = s_v_va[r];
                        const uint32_t off = s_v_off[r];
                        uint4 vv;
                        if constexpr (!INT8_KV) {
                            vv = reinterpret_cast<device const uint4*>(v_va + uint64_t(off) * 512ull)[lane];
                        } else {
                            const uint2 vw = reinterpret_cast<device const uint2*>(v_va + uint64_t(off) * 256ull)[lane];
                            const uint16_t vsc = reinterpret_cast<device const uint16_t*>(v_va + 4096ull)[uint64_t(off) * 8ull + grp];
                            const uint2 vp0 = m5_i8x4_to_h2(vw.x, vsc);
                            const uint2 vp1 = m5_i8x4_to_h2(vw.y, vsc);
                            vv = uint4(vp0.x, vp0.y, vp1.x, vp1.y);
                        }
                        float vf[8];
                        hix2_unpack_h2_word(vv.x, vf[0], vf[1]);
                        hix2_unpack_h2_word(vv.y, vf[2], vf[3]);
                        hix2_unpack_h2_word(vv.z, vf[4], vf[5]);
                        hix2_unpack_h2_word(vv.w, vf[6], vf[7]);
                        for (int i = 0; i < 8; ++i) acc[i] = metal::fma(w, vf[i], acc[i]);
                    }
                }
                max_l = new_max;
            }
        }
        if (k0 + 16u < eff_len) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h_act) {
        const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        uint4 out_u4;
        out_u4.x = hix2_pack_h2_bits(acc[0] * inv_s, acc[1] * inv_s);
        out_u4.y = hix2_pack_h2_bits(acc[2] * inv_s, acc[3] * inv_s);
        out_u4.z = hix2_pack_h2_bits(acc[4] * inv_s, acc[5] * inv_s);
        out_u4.w = hix2_pack_h2_bits(acc[6] * inv_s, acc[7] * inv_s);
        reinterpret_cast<device uint4*>(args.out_va + (uint64_t(m) * args.n_q_heads + h) * 512ull)[lane] = out_u4;
    }
}

kernel void hix2_mistral5_dsa_mqa_prefill_f16(
    constant Hix2Mistral5DsaMqaPrefillArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t sK[16][128];
    threadgroup int32_t s_ids[16];
    threadgroup uint64_t s_v_va[16];
    threadgroup uint32_t s_v_off[16];
    m5_dsa_mqa_prefill_impl<false>(args, tg_id, tid, sK, s_ids, s_v_va, s_v_off);
}

kernel void hix2_mistral5_dsa_mqa_prefill_i8(
    constant Hix2Mistral5DsaMqaPrefillArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t sK[16][128];
    threadgroup int32_t s_ids[16];
    threadgroup uint64_t s_v_va[16];
    threadgroup uint32_t s_v_off[16];
    m5_dsa_mqa_prefill_impl<true>(args, tg_id, tid, sK, s_ids, s_v_va, s_v_off);
}

kernel void hix2_mistral5_dsa_kv_resolve_meta(
    constant Hix2Mistral5DsaKvResolveArgs& args [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr int32_t kThreads = 1024;
    constexpr int32_t kClaimCap = 2048;
    const int32_t blocks = int32_t(args.n_blocks);
    const int32_t slots = int32_t(args.n_slots);
    if (blocks <= 0 || slots <= 0 || args.n_items == 0u) return;

    device const Hix2Mistral5DsaKvResolveItem* items = reinterpret_cast<device const Hix2Mistral5DsaKvResolveItem*>(args.items_va);
    device atomic_int* res = reinterpret_cast<device atomic_int*>(args.res_va);
    device int32_t* slot_block = reinterpret_cast<device int32_t*>(args.slot_block_va);
    device atomic_int* slot_state = reinterpret_cast<device atomic_int*>(args.slot_state_va);
    device int32_t* ctl = reinterpret_cast<device int32_t*>(args.ctl_va);
    device int32_t* miss_block = reinterpret_cast<device int32_t*>(args.miss_block_va);
    device int32_t* miss_slot = reinterpret_cast<device int32_t*>(args.miss_slot_va);

    threadgroup atomic_int s_epoch;
    threadgroup int32_t s_hand;
    threadgroup atomic_int s_claims;
    threadgroup int32_t s_placed;
    threadgroup int32_t s_list[kClaimCap];
    threadgroup int32_t s_lookups;
    threadgroup int32_t s_hits;

    if (tid == 0u) {
        int32_t e = ctl[0] + 1;
        if (e <= 0) e = 1;
        atomic_store_explicit(&s_epoch, e, memory_order_relaxed);
        int32_t h = ctl[1];
        if (h < 0 || h >= slots) h = 0;
        s_hand = h;
        atomic_store_explicit(&s_claims, 0, memory_order_relaxed);
        s_placed = 0;
        s_lookups = 0;
        s_hits = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int32_t epoch = atomic_load_explicit(&s_epoch, memory_order_relaxed);
    int32_t lookups = 0;
    int32_t hits = 0;

    for (uint32_t bi = 0u; bi < args.n_items; ++bi) {
        const Hix2Mistral5DsaKvResolveItem it = items[bi];
        if (it.m_tokens == 0u || it.block_table_va == 0ull) continue;
        const uint32_t pos0 = (it.pos_ptr_va != 0ull)
            ? *reinterpret_cast<device const uint32_t*>(it.pos_ptr_va)
            : it.pos_start;
        const uint32_t n_valid = pos0 + it.m_tokens;
        if (n_valid == 0u) continue;
        device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(it.block_table_va);
        const bool use_topk = (it.topk_ids_va != 0ull && n_valid > it.topk && it.topk > 0u);
        if (use_topk) {
            device const int32_t* tk = reinterpret_cast<device const int32_t*>(it.topk_ids_va);
            const uint32_t total = it.m_tokens * it.topk;
            for (uint32_t idx = tid; idx < total; idx += uint32_t(kThreads)) {
                const int32_t kp = tk[idx];
                if (kp >= 0 && uint32_t(kp) < n_valid) {
                    const int32_t b = int32_t(blk_tbl[uint32_t(kp) >> 4]);
                    m5_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &s_claims, s_list, lookups, hits);
                }
            }
        } else {
            const uint32_t n_lb = (n_valid + 15u) >> 4;
            for (uint32_t lb = tid; lb < n_lb; lb += uint32_t(kThreads)) {
                const int32_t b = int32_t(blk_tbl[lb]);
                m5_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &s_claims, s_list, lookups, hits);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simple deterministic single-thread CLOCK placement (runs only for streaming KV misses).
    const int32_t tot_lookups = kir_metal_wave_sum_i32(lookups);
    const int32_t tot_hits = kir_metal_wave_sum_i32(hits);
    if ((tid & 31u) == 0u) {
        if (tot_lookups != 0) atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(ctl + 4), tot_lookups, memory_order_relaxed);
        if (tot_hits != 0) atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(ctl + 5), tot_hits, memory_order_relaxed);
    }
    const int32_t claims_raw = atomic_load_explicit(&s_claims, memory_order_relaxed);
    const int32_t claims = (claims_raw < kClaimCap) ? claims_raw : kClaimCap;
    if (claims > 1) m5_sort_claims_tg(s_list, claims, tid, uint32_t(kThreads));

    if (tid == 0u) {
        int32_t hand = s_hand;
        int32_t placed = 0;
        const int32_t want = (claims < slots) ? claims : slots;
        for (int32_t ci = 0; ci < want; ++ci) {
            const int32_t b = s_list[ci];
            int32_t victim = -1;
            for (int32_t pass = 0; pass < 4 && victim < 0; ++pass) {
                for (int32_t sc = 0; sc < slots; ++sc) {
                    const int32_t s = (hand + sc) % slots;
                    const int32_t ep = atomic_load_explicit(slot_state + uint64_t(s) * 2ull, memory_order_relaxed);
                    if (ep == epoch) continue;
                    const int32_t h = atomic_load_explicit(slot_state + uint64_t(s) * 2ull + 1ull, memory_order_relaxed);
                    if (h <= 0 || pass == 3) {
                        victim = s;
                        hand = (s + 1) % slots;
                        break;
                    }
                    atomic_store_explicit(slot_state + uint64_t(s) * 2ull + 1ull, h >> 1, memory_order_relaxed);
                }
            }
            if (victim < 0) {
                atomic_store_explicit(res + b, -1, memory_order_relaxed);
                continue;
            }
            const int32_t old_b = slot_block[victim];
            if (old_b >= 0 && old_b < blocks) atomic_store_explicit(res + old_b, -1, memory_order_relaxed);
            slot_block[victim] = b;
            atomic_store_explicit(slot_state + uint64_t(victim) * 2ull, epoch, memory_order_relaxed);
            atomic_store_explicit(slot_state + uint64_t(victim) * 2ull + 1ull, 1, memory_order_relaxed);
            atomic_store_explicit(res + b, victim, memory_order_relaxed);
            miss_block[placed] = b;
            miss_slot[placed] = victim;
            ++placed;
        }
        for (int32_t ci = want; ci < claims; ++ci) {
            atomic_store_explicit(res + s_list[ci], -1, memory_order_relaxed);
        }
        s_placed = placed;
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[6] += claims_raw;
    }
    (void)s_placed;
    (void)s_lookups;
    (void)s_hits;
}

kernel void hix2_mistral5_dsa_kv_copy_misses(
    constant Hix2Mistral5DsaKvCopyMissesArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    device const int32_t* ctl = reinterpret_cast<device const int32_t*>(args.ctl_va);
    const int32_t n_miss = ctl[2];
    if (n_miss <= 0) return;

    device const int32_t* miss_block = reinterpret_cast<device const int32_t*>(args.miss_block_va);
    device const int32_t* miss_slot = reinterpret_cast<device const int32_t*>(args.miss_slot_va);
    const uint64_t stride_b = uint64_t(args.kv_block_bytes) * 2ull;
    const uint64_t n_u4 = stride_b >> 4;

    for (int32_t i = int32_t(tg_id.x); i < n_miss; i += int32_t(grid_dim.x)) {
        const int32_t b = miss_block[i];
        const int32_t s = miss_slot[i];
        if (b < 0 || uint32_t(b) >= args.n_blocks || s < 0 || uint32_t(s) >= args.n_slots) continue;
        device const uint4* src = reinterpret_cast<device const uint4*>(args.host_kv_va + uint64_t(b) * stride_b);
        device uint4* dst = reinterpret_cast<device uint4*>(args.ring_kv_va + uint64_t(s) * stride_b);
        for (uint64_t q = tid; q < n_u4; q += 256ull) dst[q] = src[q];
    }
}

// ---------------------------------------------------------------------------
// 5. Shortcut MoE: Sigmoid Top-K Router, MXFP Sort, Weighted Slot Reduce
// ---------------------------------------------------------------------------

kernel void hix2_mistral5_sigmoid_topk_route(
    constant Hix2Mistral5RouterArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= args.m_tokens || args.num_experts > 512u || args.top_k > 16u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    threadgroup float s_wval[8];
    threadgroup uint32_t s_wid[8];
    threadgroup float s_raw[16];

    device const uint16_t* l_row = reinterpret_cast<device const uint16_t*>(args.logits_va) + uint64_t(t) * args.num_experts;
    device const float* b_p = (args.biases_va != 0ull) ? reinterpret_cast<device const float*>(args.biases_va) : nullptr;
    device uint32_t* id_out = reinterpret_cast<device uint32_t*>(args.ids_va) + uint64_t(t) * args.top_k;
    device float* wt_out = reinterpret_cast<device float*>(args.weights_va) + uint64_t(t) * args.top_k;

    const uint32_t e0 = tid;
    const uint32_t e1 = tid + 256u;
    float sc0 = (e0 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e0])) : 0.0f;
    float sc1 = (e1 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e1])) : 0.0f;
    float sel0 = (e0 < args.num_experts) ? (sc0 + ((b_p != nullptr) ? b_p[e0] : 0.0f)) : -1.0e30f;
    float sel1 = (e1 < args.num_experts) ? (sc1 + ((b_p != nullptr) ? b_p[e1] : 0.0f)) : -1.0e30f;

    float sum_sel = 0.0f;
    for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
        float best_v = (sel0 >= sel1) ? sel0 : sel1;
        uint32_t best_id = (sel0 >= sel1) ? e0 : e1;
        kir_metal_wave_argmax_32(best_v, best_id);
        if (lane == 0u) {
            s_wval[wave] = best_v;
            s_wid[wave] = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = s_wval[0];
            uint32_t gid = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > gv || (s_wval[w] == gv && s_wid[w] < gid)) {
                    gv = s_wval[w];
                    gid = s_wid[w];
                }
            }
            s_wid[0] = gid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t win = s_wid[0];
        if (e0 == win) {
            s_raw[ki] = sc0;
            id_out[ki] = win;
            sel0 = -1.0e30f;
        }
        if (e1 == win) {
            s_raw[ki] = sc1;
            id_out[ki] = win;
            sel1 = -1.0e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sum_sel += s_raw[ki];
    }

    if (tid == 0u) {
        const float inv = (sum_sel > 0.0f) ? (args.routed_scale / sum_sel) : 0.0f;
        for (uint32_t ki = 0u; ki < args.top_k; ++ki) wt_out[ki] = s_raw[ki] * inv;
    }
}

kernel void hix2_mistral5_mxfp_moe_sort_1cta(
    constant Hix2Mistral5MoeSortArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (tg_id.x != 0u || args.num_experts == 0u || args.num_experts > 512u || args.tile_bm == 0u) return;

    const uint32_t E = args.num_experts;
    const uint32_t bm = args.tile_bm;
    const uint32_t pairs = args.m_tokens * args.top_k;

    threadgroup atomic_uint s_counts[512];
    threadgroup uint32_t s_blk_off[512];
    threadgroup atomic_uint s_offsets[512];
    threadgroup atomic_uint s_total_blocks;

    for (uint32_t i = tid; i < E; i += 256u) {
        atomic_store_explicit(&s_counts[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_offsets[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint32_t* rids = reinterpret_cast<device const uint32_t*>(args.router_ids_va);
    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) atomic_fetch_add_explicit(&s_counts[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t blk_cur = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_blk_off[e] = blk_cur;
            const uint32_t c = atomic_load_explicit(&s_counts[e], memory_order_relaxed);
            if (c > 0u) blk_cur += (c + bm - 1u) / bm;
        }
        atomic_store_explicit(&s_total_blocks, blk_cur, memory_order_relaxed);
        *reinterpret_cast<device int32_t*>(args.num_tokens_post_padded_va) = int32_t(blk_cur * bm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t tot_pad = atomic_load_explicit(&s_total_blocks, memory_order_relaxed) * bm;
    device int32_t* sorted_ids = reinterpret_cast<device int32_t*>(args.sorted_ids_va);
    device int32_t* exp_ids = reinterpret_cast<device int32_t*>(args.expert_ids_va);

    for (uint32_t i = tid; i < tot_pad; i += 256u) sorted_ids[i] = -100000;
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t c = atomic_load_explicit(&s_counts[e], memory_order_relaxed);
        if (c > 0u) {
            const uint32_t nb = (c + bm - 1u) / bm;
            const uint32_t b0 = s_blk_off[e];
            for (uint32_t b = 0u; b < nb; ++b) exp_ids[b0 + b] = int32_t(e);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) {
            const uint32_t slot = atomic_fetch_add_explicit(&s_offsets[eid], 1u, memory_order_relaxed);
            sorted_ids[s_blk_off[eid] * bm + slot] = int32_t(p);
        }
    }
}

kernel void hix2_mistral5_moe_weighted_reduce_f16(
    constant Hix2Mistral5MoeReduceArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t d = tg_id.y * 256u + tid;
    if (t >= args.m_tokens || d >= args.dim) return;

    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(args.slot_out_va);
    device const float* wts = (args.mul_weights != 0u && args.weights_va != 0ull)
        ? (reinterpret_cast<device const float*>(args.weights_va) + uint64_t(t) * args.top_k)
        : nullptr;

    float acc = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const uint64_t p = uint64_t(t) * args.top_k + k;
        const float v = hix2_h_bits2f(src[p * args.dim + d]);
        acc += (wts != nullptr) ? (v * wts[k]) : v;
    }
    reinterpret_cast<device uint16_t*>(args.out_va)[uint64_t(t) * args.dim + d] = hix2_f2h_bits(acc);
}

// ---------------------------------------------------------------------------
// 6. Fused Wide-Residual [Write +] Read + RMSNorm + FITQ2 blk128 FWHT Quant
// ---------------------------------------------------------------------------

template <bool DoWrite>
static inline void m5_wide_wr_rmsnorm_fitq2_quant_impl(
    constant Hix2Mistral5WideWriteReadNormFitq2QuantArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* s_rw,
    threadgroup float* s_rfac,
    threadgroup float* s_wfac,
    threadgroup float* s_red) {
    const uint32_t t = tg_id.x;
    const uint32_t H = args.hidden_size;
    const uint32_t tiles = H >> 7;
    if (t >= args.m_tokens || tiles == 0u || tiles > 24u || (H & 127u) != 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t S = args.num_streams;
    if (S > 8u) return;

    if (tid < S) {
        s_rw[tid] = m5_sigmoid_f32(reinterpret_cast<device const float*>(args.read_logit_va)[tid]);
        if constexpr (DoWrite) {
            const float rl = reinterpret_cast<device const float*>(args.ret_logit_va)[tid];
            const float wl = reinterpret_cast<device const float*>(args.write_logit_va)[tid];
            s_rfac[tid] = 1.0f - args.max_forget * m5_sigmoid_f32(-rl);
            s_wfac[tid] = 2.0f * m5_sigmoid_f32(wl);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint16_t* st_row = reinterpret_cast<device uint16_t*>(args.streams_va) + uint64_t(t) * S * H;
    device const uint16_t* y0_row = DoWrite ? (reinterpret_cast<device const uint16_t*>(args.y0_va) + uint64_t(t) * H) : nullptr;
    device const uint16_t* y1_row = (DoWrite && args.y1_va != 0ull)
        ? (reinterpret_cast<device const uint16_t*>(args.y1_va) + uint64_t(t) * H)
        : nullptr;
    device const uint16_t* nw = (args.norm_w_va != 0ull) ? reinterpret_cast<device const uint16_t*>(args.norm_w_va) : nullptr;
    device const uint32_t* sig = (args.sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(args.sign_in_va) : nullptr;
    device uint16_t* out_f16 = (args.out_f16_va != 0ull)
        ? (reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(t) * H)
        : nullptr;
    const bool do_quant = (args.out_i8_va != 0ull);
    const uint32_t k_blk = tiles;
    device uint32_t* out_w = do_quant
        ? (reinterpret_cast<device uint32_t*>(args.out_i8_va) + uint64_t(t) * (H >> 2))
        : nullptr;
    device float* out_sc_row = do_quant
        ? (reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(t) * k_blk)
        : nullptr;
    device int32_t* out_sum_row = do_quant
        ? (reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(t) * k_blk)
        : nullptr;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;

    for (uint32_t sl = 0u; sl < 3u; ++sl) {
        const uint32_t t_idx = wave + sl * 8u;
        if (t_idx >= tiles) break;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (DoWrite) {
            const uint2 yv0 = *reinterpret_cast<device const uint2*>(y0_row + base_c);
            hix2_unpack_h2_word(yv0.x, y[0], y[1]);
            hix2_unpack_h2_word(yv0.y, y[2], y[3]);
            if (y1_row != nullptr) {
                const uint2 yv1 = *reinterpret_cast<device const uint2*>(y1_row + base_c);
                float b0, b1, b2, b3;
                hix2_unpack_h2_word(yv1.x, b0, b1);
                hix2_unpack_h2_word(yv1.y, b2, b3);
                y[0] += b0; y[1] += b1; y[2] += b2; y[3] += b3;
            }
        }
        for (uint32_t s = 0u; s < S; ++s) {
            const float sw = s_rw[s];
            device uint2* st_p = reinterpret_cast<device uint2*>(st_row + uint64_t(s) * H + base_c);
            const uint2 v2 = *st_p;
            float a0, a1, a2, a3;
            hix2_unpack_h2_word(v2.x, a0, a1);
            hix2_unpack_h2_word(v2.y, a2, a3);
            if constexpr (DoWrite) {
                const float rf = s_rfac[s];
                const float wf = s_wfac[s];
                const uint32_t p0 = hix2_pack_h2_bits(rf * a0 + wf * y[0], rf * a1 + wf * y[1]);
                const uint32_t p1 = hix2_pack_h2_bits(rf * a2 + wf * y[2], rf * a3 + wf * y[3]);
                *st_p = uint2(p0, p1);
                hix2_unpack_h2_word(p0, a0, a1);
                hix2_unpack_h2_word(p1, a2, a3);
            }
            d[0] += sw * a0; d[1] += sw * a1; d[2] += sw * a2; d[3] += sw * a3;
        }
        sq += d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
        if (sl == 0u) { for (int i = 0; i < 4; ++i) r0[i] = d[i]; }
        else if (sl == 1u) { for (int i = 0; i < 4; ++i) r1[i] = d[i]; }
        else { for (int i = 0; i < 4; ++i) r2[i] = d[i]; }
    }

    const float tot_sq = kir_metal_block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = (nw != nullptr) ? metal::rsqrt(tot_sq / float(H) + args.eps) : 1.0f;

    for (uint32_t sl = 0u; sl < 3u; ++sl) {
        const uint32_t t_idx = wave + sl * 8u;
        if (t_idx >= tiles) break;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        float d[4];
        if (sl == 0u) { for (int i = 0; i < 4; ++i) d[i] = r0[i]; }
        else if (sl == 1u) { for (int i = 0; i < 4; ++i) d[i] = r1[i]; }
        else { for (int i = 0; i < 4; ++i) d[i] = r2[i]; }
        if (nw != nullptr) {
            const uint2 wv = *reinterpret_cast<device const uint2*>(nw + base_c);
            float w0, w1, w2, w3;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            d[0] = (d[0] * inv_rms) * w0;
            d[1] = (d[1] * inv_rms) * w1;
            d[2] = (d[2] * inv_rms) * w2;
            d[3] = (d[3] * inv_rms) * w3;
        }
        const uint32_t h0 = hix2_pack_h2_bits(d[0], d[1]);
        const uint32_t h1 = hix2_pack_h2_bits(d[2], d[3]);
        if (out_f16 != nullptr) *reinterpret_cast<device uint2*>(out_f16 + base_c) = uint2(h0, h1);
        if (!do_quant) continue;
        hix2_unpack_h2_word(h0, d[0], d[1]);
        hix2_unpack_h2_word(h1, d[2], d[3]);
        if (sig != nullptr) {
            const uint32_t sw = sig[base_c >> 5];
            for (uint32_t i = 0u; i < 4u; ++i) d[i] = as_type<float>(m5_apply_sign_word_u32(d[i], sw, base_c + i));
        }
        if (args.rot_in > 1u) kir_metal_fwht_block_simd_regs(d, lane, args.rot_in);
        m5_quantize_blk128_simd32(d, out_w, out_sc_row, out_sum_row, t_idx, base_c, lane);
    }
}

kernel void hix2_mistral5_wide_read_rmsnorm_fitq2_quant_i8(
    constant Hix2Mistral5WideWriteReadNormFitq2QuantArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_rw[8];
    threadgroup float s_rfac[8];
    threadgroup float s_wfac[8];
    threadgroup float s_red[8];
    m5_wide_wr_rmsnorm_fitq2_quant_impl<false>(args, tg_id, tid, s_rw, s_rfac, s_wfac, s_red);
}

kernel void hix2_mistral5_wide_write_read_rmsnorm_fitq2_quant_i8(
    constant Hix2Mistral5WideWriteReadNormFitq2QuantArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_rw[8];
    threadgroup float s_rfac[8];
    threadgroup float s_wfac[8];
    threadgroup float s_red[8];
    m5_wide_wr_rmsnorm_fitq2_quant_impl<true>(args, tg_id, tid, s_rw, s_rfac, s_wfac, s_red);
}
