// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 kernels for Muse-Glimmer-1.5 (30B)
// Full symbol & ABI parity with kernels/hip/glimmer/glimmer_ops.hip:
// - Centered/effective-scale FP32->FP16 RMSNorm & fused post-add+pre-next RMSNorm
// - Weightless or weighted per-head QK RMSNorm + q_scale + SWA NeoX RoPE / Global NoPE + Paged KV (FP16 / INT8_PER32)
// - G<=16 GQA Split-K Decode (incl. One-Pass SoloSpec masked) & Combine + Tiled Prefill Attention with sigmoid gate
// - SwiGLU activation, output_multiplier + final_logit_softcapping, FP16 embedding gather
// - Fused RMSNorm/PostAdd/SwiGLU + fq4 dynamic INT8 activation quantizers & DFlash-2 aux pack

#include "hix2_metal_common.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16 0u
#endif

// Exact mirror of abi/glimmer/hix2_glimmer_abi.h (which includes <stdint.h> unguarded for Metal).
struct Hix2GlimmerRmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t resid_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormArgs {
    uint64_t x_va;
    uint64_t w_post_va;
    uint64_t resid_va;
    uint64_t w_next_va;
    uint64_t out_next_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerQkPrepArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t batch_bt_va;
    uint64_t batch_pos_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t block_size;
    uint32_t kv_mode;
    float rope_theta;
    float eps;
    float q_scale;
    uint32_t kv_ring_slots;
};

struct Hix2GlimmerAttnArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint64_t block_table_va;
    uint64_t partial_va;
    uint64_t batch_bt_va;
    uint64_t batch_pos_va;
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window;
    uint32_t m_tokens;
    uint32_t n_splits;
    uint32_t kv_mode;
    uint32_t kv_ring_slots;
};

struct Hix2GlimmerQkPrepOnePassArgs {
    Hix2GlimmerQkPrepArgs base;
    uint64_t rope_pos_va;
    uint64_t pad;
};

struct Hix2GlimmerAttnMaskedArgs {
    Hix2GlimmerAttnArgs base;
    uint64_t intra_mask_va;
    uint64_t rope_pos_va;
};

struct Hix2GlimmerSwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint64_t n;
};

struct Hix2GlimmerLogitScaleSoftcapArgs {
    uint64_t logits_va;
    uint64_t n_elems;
    float output_multiplier;
    float softcap;
};

struct Hix2GlimmerEmbedGatherArgs {
    uint64_t emb_va;
    uint64_t ids_va;
    uint64_t out_va;
    uint32_t vocab_size;
    uint32_t hidden;
    uint32_t m_tokens;
    uint32_t pad;
};

struct Hix2GlimmerRmsNormQuantArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormQuantArgs {
    uint64_t x_va;
    uint64_t w_post_va;
    uint64_t resid_va;
    uint64_t w_next_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerSwigluQuantArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
};

struct Hix2GlimmerPackAuxArgs {
    uint64_t src_vas[8];
    uint64_t dst_va;
    uint32_t count;
    uint32_t num_aux;
    uint32_t hidden;
    uint32_t pad;
};

static_assert(sizeof(Hix2GlimmerRmsNormArgs) == 48u, "Hix2GlimmerRmsNormArgs size");
static_assert(sizeof(Hix2GlimmerPostAddRmsNormArgs) == 56u, "Hix2GlimmerPostAddRmsNormArgs size");
static_assert(sizeof(Hix2GlimmerQkPrepArgs) == 128u, "Hix2GlimmerQkPrepArgs size");
static_assert(sizeof(Hix2GlimmerQkPrepOnePassArgs) == 144u, "Hix2GlimmerQkPrepOnePassArgs size");
static_assert(sizeof(Hix2GlimmerAttnArgs) == 104u, "Hix2GlimmerAttnArgs size");
static_assert(sizeof(Hix2GlimmerAttnMaskedArgs) == 120u, "Hix2GlimmerAttnMaskedArgs size");
static_assert(sizeof(Hix2GlimmerSwigluArgs) == 32u, "Hix2GlimmerSwigluArgs size");
static_assert(sizeof(Hix2GlimmerLogitScaleSoftcapArgs) == 24u, "Hix2GlimmerLogitScaleSoftcapArgs size");
static_assert(sizeof(Hix2GlimmerEmbedGatherArgs) == 40u, "Hix2GlimmerEmbedGatherArgs size");
static_assert(sizeof(Hix2GlimmerRmsNormQuantArgs) == 56u, "Hix2GlimmerRmsNormQuantArgs size");
static_assert(sizeof(Hix2GlimmerPostAddRmsNormQuantArgs) == 72u, "Hix2GlimmerPostAddRmsNormQuantArgs size");
static_assert(sizeof(Hix2GlimmerSwigluQuantArgs) == 48u, "Hix2GlimmerSwigluQuantArgs size");
static_assert(sizeof(Hix2GlimmerPackAuxArgs) == 88u, "Hix2GlimmerPackAuxArgs size");

namespace {

static inline float glimmer_sigmoid_f32(float x) {
    return hix2_metal::kir_metal_sigmoid_f32(x);
}

static inline void glimmer_unpack_i8_u32x4(
    uint4 qv,
    float sc,
    float zp,
    thread uint32_t* out_h2 /* 8 words */) {
    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t pk = words[w];
        const int32_t q0 = static_cast<int8_t>(static_cast<uint8_t>(pk & 0xFFu));
        const int32_t q1 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 8) & 0xFFu));
        const int32_t q2 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 16) & 0xFFu));
        const int32_t q3 = static_cast<int8_t>(static_cast<uint8_t>(pk >> 24));
        out_h2[2u * w + 0u] = hix2_pack_h2_bits(static_cast<float>(q0) * sc + zp, static_cast<float>(q1) * sc + zp);
        out_h2[2u * w + 1u] = hix2_pack_h2_bits(static_cast<float>(q2) * sc + zp, static_cast<float>(q3) * sc + zp);
    }
}

static inline void glimmer_fetch_kv_group32_raw(
    device const uint8_t* rec,
    uint32_t grp,
    thread uint32_t& out_meta,
    thread uint4& out_qv0,
    thread uint4& out_qv1) {
    out_meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
    device const uint4* qw4 = reinterpret_cast<device const uint4*>(rec + grp * 32u);
    out_qv0 = qw4[0];
    out_qv1 = qw4[1];
}

static inline void glimmer_dequant_kv_group32_from_raw(
    uint32_t meta,
    uint4 qv0,
    uint4 qv1,
    thread uint32_t* out_h2 /* 16 words */) {
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    glimmer_unpack_i8_u32x4(qv0, sc, zp, out_h2);
    glimmer_unpack_i8_u32x4(qv1, sc, zp, out_h2 + 8);
}

static inline void glimmer_kv_quant_group32_write(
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
    int32_t qi = static_cast<int32_t>(rint((val - z_q) / s_q));
    qi = clamp(qi, -127, 127);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        simd_shuffle(qb, static_cast<ushort>(base_l + 0u)) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 1u)) << 8) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 2u)) << 16) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 3u)) << 24);

    if (lane < 8u) {
        reinterpret_cast<device uint32_t*>(rec + grp * 32u)[lane] = packed4;
    }
    if (lane == 0u) {
        *reinterpret_cast<device uint32_t*>(rec + meta_byte_off + grp * 4u) = meta_word;
    }
}

static inline void glimmer_apply_neox_rope_128(
    uint32_t tid, /* 0..63 */
    uint32_t pos,
    float theta,
    thread float& r0,
    thread float& r1) {
    if (theta <= 0.0f) return;
    const float freq = pow(theta, -2.0f * static_cast<float>(tid) / 128.0f);
    const float ang = static_cast<float>(pos) * freq;
    float c_a = 1.0f;
    const float s_a = sincos(ang, c_a);
    const float nr0 = r0 * c_a - r1 * s_a;
    const float nr1 = r1 * c_a + r0 * s_a;
    r0 = nr0;
    r1 = nr1;
}

static inline uint32_t glimmer_pack_v_pair_lo(uint32_t ev, uint32_t od) {
    return (ev & 0xFFFFu) | ((od & 0xFFFFu) << 16);
}

static inline uint32_t glimmer_pack_v_pair_hi(uint32_t ev, uint32_t od) {
    return (ev >> 16) | (od & 0xFFFF0000u);
}

static inline void glimmer_fq4_unpack_8_f16(uint4 xv, thread float (&out_v)[8]) {
    const uint32_t w[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hix2_unpack_h2_word(w[i], out_v[i * 2], out_v[i * 2 + 1]);
    }
}

static inline uint32_t glimmer_fq4_pack4_i8(float v0, float v1, float v2, float v3, float inv_sc) {
    const int32_t q0 = clamp(static_cast<int32_t>(rint(v0 * inv_sc)), -127, 127);
    const int32_t q1 = clamp(static_cast<int32_t>(rint(v1 * inv_sc)), -127, 127);
    const int32_t q2 = clamp(static_cast<int32_t>(rint(v2 * inv_sc)), -127, 127);
    const int32_t q3 = clamp(static_cast<int32_t>(rint(v3 * inv_sc)), -127, 127);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

static inline void glimmer_fq4_emit_group256_simd32(
    thread const float (&v)[8],
    float inv_sc,
    uint32_t g,
    uint32_t lane,
    device uint8_t* out_i8,
    device float* out_gsum) {
    const float lsum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    const float gsum = hix2_metal::kir_metal_wave_sum_f32(lsum);
    if (lane == 0u) {
        out_gsum[g] = gsum;
    }
    const uint32_t w0 = glimmer_fq4_pack4_i8(v[0], v[1], v[2], v[3], inv_sc);
    const uint32_t w1 = glimmer_fq4_pack4_i8(v[4], v[5], v[6], v[7], inv_sc);
    reinterpret_cast<device uint2*>(out_i8 + static_cast<uint64_t>(g) * 256u)[lane] = uint2(w0, w1);
}

static inline void glimmer_load_w8(device const float4* w4, uint32_t u4_idx, thread float (&wv)[8]) {
    if (w4 != nullptr) {
        const float4 wa = w4[u4_idx * 2u + 0u];
        const float4 wb = w4[u4_idx * 2u + 1u];
        wv[0] = wa.x; wv[1] = wa.y; wv[2] = wa.z; wv[3] = wa.w;
        wv[4] = wb.x; wv[5] = wb.y; wv[6] = wb.z; wv[7] = wb.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = 1.0f;
    }
}

struct GlimmerAttnSplitSmem {
    uint16_t Qs[16u * 136u];
    uint16_t Ks[32u * 136u];
    uint32_t Vs_p2[16u * 132u];
};
static_assert(sizeof(GlimmerAttnSplitSmem) == 21504u, "GlimmerAttnSplitSmem size");
static_assert(sizeof(GlimmerAttnSplitSmem) <= hix2_metal::kMaxThreadgroupBytes, "GlimmerAttnSplitSmem TG budget");

constant constexpr uint32_t kGTKeys = 32u;
constant constexpr uint32_t kGTHd = 128u;
constant constexpr uint32_t kGQKStride = kGTHd + 8u;
constant constexpr uint32_t kGVtStride = kGTKeys + 2u;
constant constexpr uint32_t kGPStride = kGTKeys + 2u;

struct GlimmerAttnTiledSmem {
    uint16_t Qs[64u * kGQKStride];
    union {
        uint16_t Ks[kGTKeys * kGQKStride];
        uint16_t Vt[kGTHd * kGVtStride];
    } kv;
    uint16_t Ps[64u * kGPStride];
};
static_assert(sizeof(GlimmerAttnTiledSmem) == 30464u, "GlimmerAttnTiledSmem size");
static_assert(sizeof(GlimmerAttnTiledSmem) <= hix2_metal::kMaxThreadgroupBytes, "GlimmerAttnTiledSmem TG budget");

} // namespace

// ---------------------------------------------------------------------------
// 1. RMSNorm: out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:], eps) * w
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_rmsnorm_f16(
    constant Hix2GlimmerRmsNormArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = t_id.x;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device const float* w = reinterpret_cast<device const float*>(a.w_va);
    device const uint16_t* resid = reinterpret_cast<device const uint16_t*>(a.resid_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + off;
    threadgroup float s_red[8];

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq = fma(v, v, sq);
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(a.hidden) + a.eps);

    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wv = (w != nullptr) ? w[h] : 1.0f;
        float y = (hix2_h_bits2f(x[h]) * inv) * wv;
        if (resid != nullptr) {
            y += hix2_h_bits2f(resid[off + h]);
        }
        out[h] = hix2_f2h_bits(y);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused sandwich boundary (non-GLP layers):
//    resid_new = resid + rmsnorm(x, eps_post) * w_post
//    out_next  = rmsnorm(f16(resid_new), eps_next) * w_next
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_post_add_rmsnorm_f16(
    constant Hix2GlimmerPostAddRmsNormArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = t_id.x;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device const float* wp = reinterpret_cast<device const float*>(a.w_post_va);
    device uint16_t* resid = reinterpret_cast<device uint16_t*>(a.resid_va) + off;
    device const float* wn = reinterpret_cast<device const float*>(a.w_next_va);
    device uint16_t* out_next = reinterpret_cast<device uint16_t*>(a.out_next_va) + off;
    threadgroup float s_red[8];

    float sq1 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq1 = fma(v, v, sq1);
    }
    const float inv1 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq1, tid, s_red) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wp_v = (wp != nullptr) ? wp[h] : 1.0f;
        const float y = hix2_h_bits2f(x[h]) * inv1 * wp_v + hix2_h_bits2f(resid[h]);
        const uint16_t yb = hix2_f2h_bits(y);
        resid[h] = yb;
        const float yf = hix2_h_bits2f(yb);
        sq2 = fma(yf, yf, sq2);
    }
    const float inv2 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq2, tid, s_red) / static_cast<float>(a.hidden) + a.eps_next);

    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wn_v = (wn != nullptr) ? wn[h] : 1.0f;
        const float n = hix2_h_bits2f(resid[h]) * inv2 * wn_v;
        out_next[h] = hix2_f2h_bits(n);
    }
}

// ---------------------------------------------------------------------------
// 3. QK-Norm + q_scale + optional NeoX RoPE + Paged KV commit (FP16 / INT8_PER32)
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
template <bool SeparateRopePos>
static inline void glimmer_qk_prep_run(
    constant Hix2GlimmerQkPrepArgs& a,
    uint64_t rope_pos_va,
    uint3 tg_id,
    uint32_t tid,
    threadgroup float* s_red) {
    const uint32_t t = tg_id.x;
    const uint32_t by = tg_id.y;
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != 128u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = SeparateRopePos
        ? (a.pos_start + t)
        : ((a.batch_pos_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
            : (a.pos_start + t));
    const uint32_t rope_pos = (SeparateRopePos && rope_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(rope_pos_va)[t]
        : pos;

    if (by < a.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.num_q_heads + h) * 128u;
        device const uint16_t* q_in = reinterpret_cast<device const uint16_t*>(a.q_va) + q_off;
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(a.q_out_va) + q_off;
        device const float* q_nw = reinterpret_cast<device const float*>(a.q_norm_w_va);

        const float x0 = hix2_h_bits2f(q_in[idx0]);
        const float x1 = hix2_h_bits2f(q_in[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (q_nw != nullptr) ? q_nw[idx0] : 1.0f;
        const float w1 = (q_nw != nullptr) ? q_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0 * a.q_scale;
        float r1 = (x1 * inv_rms) * w1 * a.q_scale;
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        const uint32_t kh = by - a.num_q_heads;
        const uint64_t kv_off = (static_cast<uint64_t>(t) * a.num_kv_heads + kh) * 128u;
        device const uint16_t* k_in = reinterpret_cast<device const uint16_t*>(a.k_va) + kv_off;
        device const uint16_t* v_in = reinterpret_cast<device const uint16_t*>(a.v_va) + kv_off;
        device const float* k_nw = reinterpret_cast<device const float*>(a.k_norm_w_va);
        device const uint32_t* bt = (a.batch_bt_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
            : reinterpret_cast<device const uint32_t*>(a.block_table_va);

        const float x0 = hix2_h_bits2f(k_in[idx0]);
        const float x1 = hix2_h_bits2f(k_in[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (k_nw != nullptr) ? k_nw[idx0] : 1.0f;
        const float w1 = (k_nw != nullptr) ? k_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0;
        float r1 = (x1 * inv_rms) * w1;
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);

        const uint32_t eff_pos = (a.window_size != 0u)
            ? (pos % ((a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window_size))
            : pos;
        const uint32_t blk = bt[eff_pos / a.block_size];
        const uint32_t slot = eff_pos % a.block_size;
        const uint64_t pool_recs = static_cast<uint64_t>(a.num_kv_heads) * a.block_size;
        const uint64_t intra_rec = static_cast<uint64_t>(kh) * a.block_size + slot;

        if (a.kv_mode == HIX2_KV_MODE_FP16) {
            const uint64_t pool_stride = pool_recs * 128u;
            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride + intra_rec * 128u;
            device uint16_t* k_dst = reinterpret_cast<device uint16_t*>(a.kv_pool_va) + dst_off;
            device uint16_t* v_dst = k_dst + pool_stride;
            k_dst[idx0] = hix2_f2h_bits(r0);
            k_dst[idx1] = hix2_f2h_bits(r1);
            v_dst[idx0] = v_in[idx0];
            v_dst[idx1] = v_in[idx1];
        } else {
            constexpr uint64_t kRecBytes = 144ull;
            const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
            device uint8_t* k_rec = reinterpret_cast<device uint8_t*>(a.kv_pool_va) + k_rec_idx * kRecBytes;
            device uint8_t* v_rec = k_rec + pool_recs * kRecBytes;
            glimmer_kv_quant_group32_write(r0, wave, lane, 128u, k_rec);
            glimmer_kv_quant_group32_write(r1, wave + 2u, lane, 128u, k_rec);
            const float v0 = hix2_h_bits2f(v_in[idx0]);
            const float v1 = hix2_h_bits2f(v_in[idx1]);
            glimmer_kv_quant_group32_write(v0, wave, lane, 128u, v_rec);
            glimmer_kv_quant_group32_write(v1, wave + 2u, lane, 128u, v_rec);
        }
    }
}

kernel void hix2_glimmer_qk_prep_f16(
    constant Hix2GlimmerQkPrepArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[2];
    glimmer_qk_prep_run<false>(a, 0ull, tg_id, t_id.x, s_red);
}

kernel void hix2_glimmer_qk_prep_onepass_f16(
    constant Hix2GlimmerQkPrepOnePassArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[2];
    glimmer_qk_prep_run<true>(a.base, a.rope_pos_va, tg_id, t_id.x, s_red);
}

// ---------------------------------------------------------------------------
// 4. Split-K GQA Decode Attention (supports G <= 16, head_dim = 128, FP16 & INT8_PER32)
//    Grid: (n_splits, n_kv, m_tokens), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template <bool KvInt8, bool HasIntraMask>
static inline void glimmer_attn_split_run(
    constant Hix2GlimmerAttnArgs& a,
    uint64_t intra_mask_va,
    uint64_t rope_pos_va,
    uint3 tg_id,
    uint32_t tid,
    threadgroup GlimmerAttnSplitSmem& sm) {
    const uint32_t split = tg_id.x;
    const uint32_t kvh = tg_id.y;
    const uint32_t t = tg_id.z;
    if (t >= a.m_tokens || kvh >= a.n_kv || split >= a.n_splits || a.head_dim != 128u) return;
    if (HasIntraMask && a.m_tokens > 64u) return;

    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || G > 16u) return;
    const uint32_t n_passes = (G + 7u) / 8u;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    const uint32_t q_pos = (HasIntraMask && rope_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(rope_pos_va)[t]
        : pos;
    device const int32_t* bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<device const int32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
        : reinterpret_cast<device const int32_t*>(a.block_table_va);

    const uint32_t lo = (a.window != 0u && q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint32_t end_pos = HasIntraMask ? (a.start_pos + a.m_tokens) : (pos + 1u);
    const uint32_t len = (end_pos > lo) ? (end_pos - lo) : 0u;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(end_pos, c0 + chunk);
    const uint64_t row_mask = (HasIntraMask && intra_mask_va != 0ull)
        ? reinterpret_cast<device const uint64_t*>(intra_mask_va)[t]
        : 0ull;
    const float scale_l2 = rsqrt(128.0f) * HIX2_LOG2E;

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device float* partial = reinterpret_cast<device float*>(a.partial_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;

    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t row = i >> 4;
        const uint32_t ch = i & 15u;
        *reinterpret_cast<threadgroup uint4*>(&sm.Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<device const uint4*>(q + (static_cast<uint64_t>(t) * a.n_q + kvh * G + row) * 128u + ch * 8u);
    }

    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    float m_run[2] = { -INFINITY, -INFINITY };
    float l_run[2] = { 0.0f, 0.0f };

    if constexpr (KvInt8) {
        constexpr uint64_t kRecBytes = 144ull;
        const bool is_v = (tid >= 128u);
        const uint32_t id128 = tid & 127u;
        const uint32_t key = id128 >> 2;
        const uint32_t grp = id128 & 3u;
        const bool even_key = ((key & 1u) == 0u);

        uint32_t cur_meta = 0u;
        uint4 cur_qv0 = uint4(0u), cur_qv1 = uint4(0u);
        if (c0 < c1) {
            const uint32_t kp = c0 + key;
            if (kp < c1) {
                const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) +
                    (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                glimmer_fetch_kv_group32_raw(rec, grp, cur_meta, cur_qv0, cur_qv1);
            }
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            uint32_t words[16];
            glimmer_dequant_kv_group32_from_raw(cur_meta, cur_qv0, cur_qv1, words);

            uint32_t nxt_meta = 0u;
            uint4 nxt_qv0 = uint4(0u), nxt_qv1 = uint4(0u);
            if (tile0 + 32u < c1) {
                const uint32_t kp = tile0 + 32u + key;
                if (kp < c1) {
                    const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                    device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) +
                        (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                    glimmer_fetch_kv_group32_raw(rec, grp, nxt_meta, nxt_qv0, nxt_qv1);
                }
            }

            if (tile0 > c0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_v) {
                threadgroup uint32_t* k_dst = reinterpret_cast<threadgroup uint32_t*>(&sm.Ks[key * 136u + grp * 32u]);
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    k_dst[w] = words[w];
                }
            } else {
                const uint32_t k_pair = key >> 1;
                const uint32_t d_base = grp * 32u + (even_key ? 0u : 16u);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t send = even_key ? words[8u + w] : words[w];
                    const uint32_t recv = simd_shuffle_xor(send, ushort(4u));
                    const uint32_t ev = even_key ? words[w] : recv;
                    const uint32_t od = even_key ? recv : words[8u + w];
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = glimmer_pack_v_pair_lo(ev, od);
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = glimmer_pack_v_pair_hi(ev, od);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t kp = tile0 + lane;
            const bool valid = HasIntraMask
                ? ((kp < c1) && ((kp < a.start_pos) || (((row_mask >> (kp - a.start_pos)) & 1ull) != 0ull)))
                : (kp < c1);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p >= n_passes) break;
                const uint32_t qh_loc = p * 8u + wave;
                if (qh_loc >= G) continue;
                float s = 0.0f;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[qh_loc * 136u + c * 8u]);
                    const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.Ks[lane * 136u + c * 8u]);
                    s = hix2_dot_u4_f16(qv, kv, s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmax(m_run[p], hix2_metal::kir_metal_wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? exp2(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? exp2(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_metal::kir_metal_wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = simd_shuffle_xor(ph, ushort(1u));
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = simd_shuffle(p_pk, static_cast<ushort>(k2 * 2u));
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_dot2_u32(pp, sm.Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
                    }
                }
            }
            cur_meta = nxt_meta;
            cur_qv0 = nxt_qv0;
            cur_qv1 = nxt_qv1;
        }
    } else {
        const uint64_t pool_stride = pool_recs * 128u;
        device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
        const uint32_t pair = tid >> 4;
        const uint32_t ch = tid & 15u;

        uint4 cur_k[2] = {uint4(0u), uint4(0u)};
        uint4 cur_v[2] = {uint4(0u), uint4(0u)};
        if (c0 < c1) {
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                const uint32_t kp = c0 + key;
                if (kp < c1) {
                    const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                    cur_k[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                    cur_v[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off + pool_stride);
                }
            }
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            uint4 nxt_k[2] = {uint4(0u), uint4(0u)};
            uint4 nxt_v[2] = {uint4(0u), uint4(0u)};
            if (tile0 + 32u < c1) {
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    const uint32_t key = pair + 16u * u;
                    const uint32_t kp = tile0 + 32u + key;
                    if (kp < c1) {
                        const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                        const uint32_t sl = eff % a.page_size;
                        const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                            (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                        nxt_k[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                        nxt_v[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off + pool_stride);
                    }
                }
            }

            if (tile0 > c0) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                *reinterpret_cast<threadgroup uint4*>(&sm.Ks[key * 136u + ch * 8u]) = cur_k[u];
                const bool ev_k = ((key & 1u) == 0u);
                const uint32_t k_pair = key >> 1;
                const uint32_t d_base = ch * 8u + (ev_k ? 0u : 4u);
                const uint32_t vw[4] = {cur_v[u].x, cur_v[u].y, cur_v[u].z, cur_v[u].w};
                #pragma unroll
                for (uint32_t w = 0u; w < 2u; ++w) {
                    const uint32_t my_w = ev_k ? vw[2u + w] : vw[w];
                    const uint32_t recv = simd_shuffle_xor(my_w, ushort(16u));
                    const uint32_t ev = ev_k ? vw[w] : recv;
                    const uint32_t od = ev_k ? recv : vw[2u + w];
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = glimmer_pack_v_pair_lo(ev, od);
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = glimmer_pack_v_pair_hi(ev, od);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t kp = tile0 + lane;
            const bool valid = HasIntraMask
                ? ((kp < c1) && ((kp < a.start_pos) || (((row_mask >> (kp - a.start_pos)) & 1ull) != 0ull)))
                : (kp < c1);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p >= n_passes) break;
                const uint32_t qh_loc = p * 8u + wave;
                if (qh_loc >= G) continue;
                float s = 0.0f;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[qh_loc * 136u + c * 8u]);
                    const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.Ks[lane * 136u + c * 8u]);
                    s = hix2_dot_u4_f16(qv, kv, s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmax(m_run[p], hix2_metal::kir_metal_wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? exp2(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? exp2(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_metal::kir_metal_wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = simd_shuffle_xor(ph, ushort(1u));
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = simd_shuffle(p_pk, static_cast<ushort>(k2 * 2u));
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_dot2_u32(pp, sm.Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
                    }
                }
            }
            cur_k[0] = nxt_k[0]; cur_k[1] = nxt_k[1];
            cur_v[0] = nxt_v[0]; cur_v[1] = nxt_v[1];
        }
    }

    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        if (p >= n_passes) break;
        const uint32_t qh_loc = p * 8u + wave;
        if (qh_loc >= G) continue;
        const uint32_t h = kvh * G + qh_loc;
        if (a.n_splits == 1u && a.partial_va == 0ull) {
            const uint64_t out_off = (static_cast<uint64_t>(t) * a.n_q + h) * 128u;
            device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + out_off;
            device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(a.gate_va);
            const float inv_l = (l_run[p] > 0.0f) ? (1.0f / l_run[p]) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t d = lane + 32u * j;
                float val = hix2_round_f16_f(acc[p][j] * inv_l);
                if (gp != nullptr) {
                    const float gl = hix2_h_bits2f(gp[out_off + d]);
                    val *= glimmer_sigmoid_f32(gl);
                }
                op[d] = hix2_f2h_bits(val);
            }
        } else {
            device float* po = partial + ((static_cast<uint64_t>(t) * a.n_q + h) * a.n_splits + split) * 130u;
            if (lane == 0u) {
                po[0] = (m_run[p] == -INFINITY) ? -INFINITY : (m_run[p] * 0.6931471805599453f);
                po[1] = l_run[p];
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                po[2u + lane + 32u * j] = acc[p][j];
            }
        }
    }
}

kernel void hix2_glimmer_attn_split_f16(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<false, false>(a, 0ull, 0ull, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_i8(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<true, false>(a, 0ull, 0ull, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_masked_f16(
    constant Hix2GlimmerAttnMaskedArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<false, true>(a.base, a.intra_mask_va, a.rope_pos_va, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_masked_i8(
    constant Hix2GlimmerAttnMaskedArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<true, true>(a.base, a.intra_mask_va, a.rope_pos_va, tg_id, t_id.x, sm);
}

// ---------------------------------------------------------------------------
// 5. Split-K Attention Combine + Elementwise Sigmoid Gate
//    Grid: (m_tokens, n_q, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_attn_combine_f16(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t h = tg_id.y;
    if (t >= a.m_tokens || h >= a.n_q || a.head_dim != 128u) return;

    const uint32_t lane = t_id.x;
    const uint32_t ns = a.n_splits;
    device const float* ps = reinterpret_cast<device const float*>(a.partial_va) +
                             (static_cast<uint64_t>(t) * a.n_q + h) * ns * 130u;

    float mx = -INFINITY;
    for (uint32_t s = 0u; s < ns; ++s) {
        mx = fmax(mx, ps[s * 130u]);
    }
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = ps[s * 130u];
        if (ms == -INFINITY) continue;
        const float w = exp2((ms - mx) * HIX2_LOG2E);
        l += w * ps[s * 130u + 1u];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            acc[j] += w * ps[s * 130u + 2u + lane + 32u * j];
        }
    }

    const uint64_t out_off = (static_cast<uint64_t>(t) * a.n_q + h) * 128u;
    device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + out_off;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(a.gate_va);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t d = lane + 32u * j;
        float val = hix2_round_f16_f(acc[j] * inv_l);
        if (gp != nullptr) {
            const float gl = hix2_h_bits2f(gp[out_off + d]);
            val *= glimmer_sigmoid_f32(gl);
        }
        op[d] = hix2_f2h_bits(val);
    }
}

// ---------------------------------------------------------------------------
// 6. Tiled Prefill & Split-K Verify Attention (SIMD32 DOT2, <= 30 KiB TG mem)
//    Aliases Ks and Vt inside GlimmerAttnTiledSmem union to stay strictly under 32 KiB.
//    Grid: (ceil(M / (64 / G)), n_kv, SplitK ? n_splits : 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template <bool KvInt8, bool SplitK>
static inline void glimmer_attn_tiled_sub64(
    constant Hix2GlimmerAttnArgs& a,
    uint32_t t0,
    uint32_t kvh,
    uint32_t split,
    uint32_t tid,
    threadgroup GlimmerAttnTiledSmem& sm) {
    constexpr uint32_t kTileRows = 64u;
    if (a.head_dim != kGTHd || a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (kTileRows % G) != 0u) return;

    const uint32_t BQ = kTileRows / G;
    const uint32_t M = a.m_tokens;
    if (t0 >= M || kvh >= a.n_kv) return;

    const uint32_t ns = (SplitK && a.n_splits > 1u) ? a.n_splits : 1u;
    if (SplitK && split >= ns) return;

    const uint32_t start_pos = a.start_pos;
    const uint32_t window = a.window;
    const float scale = rsqrt(static_cast<float>(kGTHd));

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* gate = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(a.block_table_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : window;

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = ((t0 + BQ < M) ? (t0 + BQ) : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? (first_pos + 1u - window) : 0u;

    uint32_t c0 = kv_lo;
    uint32_t c1 = kv_hi + 1u;
    if constexpr (SplitK) {
        const uint32_t len = (kv_hi >= kv_lo) ? (kv_hi - kv_lo + 1u) : 0u;
        uint32_t chunk = (len + ns - 1u) / ns;
        chunk = (chunk + kGTKeys - 1u) & ~(kGTKeys - 1u);
        c0 = kv_lo + split * chunk;
        c1 = min(kv_hi + 1u, c0 + chunk);
    }

    for (uint32_t c = tid; c < kTileRows * 16u; c += 256u) {
        const uint32_t row = c >> 4;
        const uint32_t ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        uint4 v = uint4(0u);
        if (tk < M) {
            v = *reinterpret_cast<device const uint4*>(q + (static_cast<uint64_t>(tk) * a.n_q + hd) * kGTHd + ch * 8u);
        }
        *reinterpret_cast<threadgroup uint4*>(&sm.Qs[row * kGQKStride + ch * 8u]) = v;
    }

    const uint32_t r = tid >> 2;
    const uint32_t g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = (tok < M) && (r < kTileRows);
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kGTKeys) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Stage 1: load K into sm.kv.Ks
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            const uint32_t key = tid >> 3;
            const uint32_t oct = tid & 7u;
            const uint32_t grp = oct >> 1;
            const uint32_t kp = tile0 + key;
            uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                    static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) + k_rec_idx * kRecBytes;
                const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                float sc = 0.0f, zp = 0.0f;
                hix2_unpack_h2_word(meta, sc, zp);
                glimmer_unpack_i8_u32x4(qv, sc, zp, words);
            }
            threadgroup uint32_t* k_dst = reinterpret_cast<threadgroup uint32_t*>(&sm.kv.Ks[key * kGQKStride + oct * 16u]);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                k_dst[w] = words[w];
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
            for (uint32_t c = tid; c < kGTKeys * 16u; c += 256u) {
                const uint32_t key = c >> 4;
                const uint32_t ch = c & 15u;
                const uint32_t kp = tile0 + key;
                uint4 kv = uint4(0u);
                if (kp < c1) {
                    const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * kGTHd + ch * 8u;
                    kv = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                }
                *reinterpret_cast<threadgroup uint4*>(&sm.kv.Ks[key * kGQKStride + ch * 8u]) = kv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Q * K^T + online softmax into sm.Ps
        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[r * kGQKStride + c * 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.kv.Ks[(g + 4u * j) * kGQKStride + c * 8u]);
                s[j] = hix2_dot_u4_f16(qv, kv, s[j]);
            }
        }
        float mx = -INFINITY;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && (kp < c1) && (kp <= pos) && (kp >= row_lo);
            s[j] = valid ? (s[j] * scale) : -INFINITY;
            mx = fmax(mx, s[j]);
        }
        mx = fmax(mx, hix2_metal::kir_metal_shfl_xor_f32<1>(mx));
        mx = fmax(mx, hix2_metal::kir_metal_shfl_xor_f32<2>(mx));
        const float m_new = fmax(m_run, mx);
        const bool live = (m_new != -INFINITY);
        const float corr = live ? exp2((m_run - m_new) * HIX2_LOG2E) : 1.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits(live ? exp2((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            sm.Ps[r * kGPStride + g + 4u * j] = ph;
        }
        lsum += hix2_metal::kir_metal_shfl_xor_f32<1>(lsum);
        lsum += hix2_metal::kir_metal_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: overwrite union with V^T
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            const uint32_t key = tid >> 3;
            const uint32_t oct = tid & 7u;
            const uint32_t grp = oct >> 1;
            const uint32_t kp = tile0 + key;
            uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t v_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + pool_recs +
                    static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) + v_rec_idx * kRecBytes;
                const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                float sc = 0.0f, zp = 0.0f;
                hix2_unpack_h2_word(meta, sc, zp);
                glimmer_unpack_i8_u32x4(qv, sc, zp, words);
            }
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                sm.kv.Vt[(oct * 16u + 2u * w) * kGVtStride + key] = static_cast<uint16_t>(words[w] & 0xFFFFu);
                sm.kv.Vt[(oct * 16u + 2u * w + 1u) * kGVtStride + key] = static_cast<uint16_t>(words[w] >> 16);
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
            for (uint32_t c = tid; c < kGTKeys * 16u; c += 256u) {
                const uint32_t key = c >> 4;
                const uint32_t ch = c & 15u;
                const uint32_t kp = tile0 + key;
                uint4 vv = uint4(0u);
                if (kp < c1) {
                    const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t v_off = static_cast<uint64_t>(blk) * 2u * pool_stride + pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * kGTHd + ch * 8u;
                    vv = *reinterpret_cast<device const uint4*>(kv_pool + v_off);
                }
                const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t w = vw[i];
                    sm.kv.Vt[(ch * 8u + 2u * i) * kGVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                    sm.kv.Vt[(ch * 8u + 2u * i + 1u) * kGVtStride + key] = static_cast<uint16_t>(w >> 16);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 4: O += P * V
        for (uint32_t i = 0u; i < kGTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<threadgroup const uint32_t*>(&sm.Ps[r * kGPStride + 2u * i]);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<threadgroup const uint32_t*>(&sm.kv.Vt[(g + 4u * j) * kGVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    if constexpr (SplitK) {
        device float* partial = reinterpret_cast<device float*>(a.partial_va);
        device float* po = partial + ((static_cast<uint64_t>(tok) * a.n_q + head) * ns + split) * 130u;
        if (g == 0u) {
            po[0] = m_run;
            po[1] = l_run;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            po[2u + g + 4u * j] = acc[j];
        }
    } else {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const uint64_t out_off = (static_cast<uint64_t>(tok) * a.n_q + head) * kGTHd;
        device uint16_t* op = out + out_off;
        device const uint16_t* gp = (gate != nullptr) ? (gate + out_off) : nullptr;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t d = g + 4u * j;
            float val = hix2_round_f16_f(acc[j] * inv_l);
            if (gp != nullptr) {
                val *= glimmer_sigmoid_f32(hix2_h_bits2f(gp[d]));
            }
            op[d] = hix2_f2h_bits(val);
        }
    }
}

template <bool KvInt8, bool SplitK, uint32_t TileRows>
static inline void glimmer_attn_tiled_dispatch(
    constant Hix2GlimmerAttnArgs& a,
    uint3 tg_id,
    uint32_t tid,
    threadgroup GlimmerAttnTiledSmem& sm) {
    if (a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (64u % G) != 0u) return;
    const uint32_t bq64 = 64u / G;
    const uint32_t split = SplitK ? tg_id.z : 0u;
    if constexpr (TileRows == 128u) {
        const uint32_t t_base = tg_id.x * (bq64 * 2u);
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, t_base, tg_id.y, split, tid, sm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, t_base + bq64, tg_id.y, split, tid, sm);
    } else {
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, tg_id.x * bq64, tg_id.y, split, tid, sm);
    }
}

#define HIX2_GLIMMER_TILED_KERNEL(NAME, KV_I8, SPLIT_K, TILE_ROWS) \
kernel void NAME( \
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint3 t_id [[thread_position_in_threadgroup]]) { \
    threadgroup GlimmerAttnTiledSmem sm; \
    glimmer_attn_tiled_dispatch<KV_I8, SPLIT_K, TILE_ROWS>(a, tg_id, t_id.x, sm); \
}

HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_f16, false, false, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_i8, true, false, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_nowmma_f16, false, false, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_nowmma_i8, true, false, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_f16, false, true, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_i8, true, true, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_nowmma_f16, false, true, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_nowmma_i8, true, true, 64u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_bq8_f16, false, false, 128u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_bq8_i8, true, false, 128u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_bq8_f16, false, true, 128u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_bq8_i8, true, true, 128u)

// ---------------------------------------------------------------------------
// 7. SwiGLU: out[i] = silu(gate[i]) * up[i]
//    Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_swiglu_f16(
    constant Hix2GlimmerSwigluArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint64_t i = static_cast<uint64_t>(tg_id.x) * 256ull + t_id.x;
    if (i >= a.n) return;
    const float g = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[i]);
    const float u = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.up_va)[i]);
    const float sg = hix2_metal::kir_metal_silu_f32(g);
    reinterpret_cast<device uint16_t*>(a.out_va)[i] = hix2_f2h_bits(sg * u);
}

// ---------------------------------------------------------------------------
// 8. Final Logit Scaling + Softcapping
//    Grid: (min(ceil(n/256), 4096), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_logit_scale_softcap_f32(
    constant Hix2GlimmerLogitScaleSoftcapArgs& a [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint64_t gid = static_cast<uint64_t>(tg_id.x) * 256ull + t_id.x;
    const uint64_t stride = static_cast<uint64_t>(grid_dim.x) * 256ull;
    device float* logits = reinterpret_cast<device float*>(a.logits_va);
    for (uint64_t i = gid; i < a.n_elems; i += stride) {
        float v = logits[i] * a.output_multiplier;
        if (a.softcap > 0.0f) {
            v = tanh(v / a.softcap) * a.softcap;
        }
        logits[i] = v;
    }
}

// ---------------------------------------------------------------------------
// 9. Dense FP16 Embedding Gather: out[m, d] = emb[ids[m], d]
//    Grid: (m_tokens, ceil(hidden / 256), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_embed_gather_f16(
    constant Hix2GlimmerEmbedGatherArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    const uint32_t d = tg_id.y * 256u + t_id.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.ids_va)[m];
    uint16_t v = 0u;
    if (tok < a.vocab_size) {
        v = reinterpret_cast<device const uint16_t*>(a.emb_va)[static_cast<uint64_t>(tok) * a.hidden + d];
    }
    reinterpret_cast<device uint16_t*>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = v;
}

// ---------------------------------------------------------------------------
// 10. Fused RMSNorm + fq4 dynamic INT8 activation quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_rmsnorm_quant_fq4(
    constant Hix2GlimmerRmsNormQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;

    device const uint4* x = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const uint16_t*>(a.x_va) + static_cast<uint64_t>(t) * a.hidden);
    device const float4* w4 = reinterpret_cast<device const float4*>(a.w_va);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + static_cast<uint64_t>(t) * a.hidden;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    float sq = 0.0f;
    float max_uw = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq = fma(xv[i], xv[i], sq);
            max_uw = fmax(max_uw, fabs(xv[i] * wv[i]));
        }
    }

    threadgroup float s_sum[8];
    threadgroup float s_max[8];
    const float w_sq = hix2_metal::kir_metal_wave_sum_f32(sq);
    const float w_mx = hix2_metal::kir_metal_wave_max_f32(max_uw);
    if (lane == 0u) {
        s_sum[wave] = w_sq;
        s_max[wave] = w_mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    float tot_mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq += s_sum[i];
        tot_mx = fmax(tot_mx, s_max[i]);
    }
    const float inv_rms = rsqrt(tot_sq / static_cast<float>(a.hidden) + a.eps);
    const float row_max = tot_mx * inv_rms;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8], yv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(xv[i] * inv_rms * wv[i]);
        }
        glimmer_fq4_emit_group256_simd32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 11. Fused Post-Add Residual + Next-Norm + fq4 dynamic INT8 quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_post_add_rmsnorm_quant_fq4(
    constant Hix2GlimmerPostAddRmsNormQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    device const uint4* x = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.x_va) + off);
    device uint4* resid = reinterpret_cast<device uint4*>(reinterpret_cast<device uint16_t*>(a.resid_va) + off);
    device const float4* wp4 = reinterpret_cast<device const float4*>(a.w_post_va);
    device const float4* wn4 = reinterpret_cast<device const float4*>(a.w_next_va);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + off;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    threadgroup float s_sum[8];
    threadgroup float s_max[8];

    float sq1 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        float xv[8];
        glimmer_fq4_unpack_8_f16(x[g * 32u + lane], xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq1 = fma(xv[i], xv[i], sq1);
    }
    const float inv1 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq1, tid, s_sum) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    float max_uw2 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], rv[8], wpv[8], wnv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wp4, u4_idx, wpv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        uint32_t r_pk[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y0 = hix2_round_f16_f(xv[i * 2 + 0] * inv1 * wpv[i * 2 + 0] + rv[i * 2 + 0]);
            const float y1 = hix2_round_f16_f(xv[i * 2 + 1] * inv1 * wpv[i * 2 + 1] + rv[i * 2 + 1]);
            r_pk[i] = hix2_pack_h2_bits(y0, y1);
            sq2 = fma(y0, y0, fma(y1, y1, sq2));
            max_uw2 = fmax(max_uw2, fmax(fabs(y0 * wnv[i * 2 + 0]), fabs(y1 * wnv[i * 2 + 1])));
        }
        resid[u4_idx] = uint4(r_pk[0], r_pk[1], r_pk[2], r_pk[3]);
    }

    const float w_sq2 = hix2_metal::kir_metal_wave_sum_f32(sq2);
    const float w_mx2 = hix2_metal::kir_metal_wave_max_f32(max_uw2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        s_sum[wave] = w_sq2;
        s_max[wave] = w_mx2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq2 = 0.0f;
    float tot_mx2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq2 += s_sum[i];
        tot_mx2 = fmax(tot_mx2, s_max[i]);
    }
    const float inv2 = rsqrt(tot_sq2 / static_cast<float>(a.hidden) + a.eps_next);
    const float row_max = tot_mx2 * inv2;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float rv[8], wnv[8], yv[8];
        glimmer_fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(rv[i] * inv2 * wnv[i]);
        }
        glimmer_fq4_emit_group256_simd32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 12. Fused SwiGLU + fq4 dynamic INT8 activation quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_swiglu_quant_fq4(
    constant Hix2GlimmerSwigluQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    device const uint4* gp = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.gate_va) + off);
    device const uint4* up = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.up_va) + off);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + off;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    threadgroup float s_max[8];
    float max_abs = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        glimmer_fq4_unpack_8_f16(gp[u4_idx], gv);
        glimmer_fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float y = hix2_round_f16_f(hix2_metal::kir_metal_silu_f32(gv[i]) * uv[i]);
            max_abs = fmax(max_abs, fabs(y));
        }
    }

    const float w_mx = hix2_metal::kir_metal_wave_max_f32(max_abs);
    if (lane == 0u) s_max[wave] = w_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) row_max = fmax(row_max, s_max[i]);
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        glimmer_fq4_unpack_8_f16(gp[u4_idx], gv);
        glimmer_fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gv[i] = hix2_round_f16_f(hix2_metal::kir_metal_silu_f32(gv[i]) * uv[i]);
        }
        glimmer_fq4_emit_group256_simd32(gv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 13. Single-launch DFlash-2 Aux Hidden Interleave Pack
//     Grid: (count, num_aux, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_pack_aux_f16(
    constant Hix2GlimmerPackAuxArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t k_idx = tg_id.y;
    if (t >= a.count || k_idx >= a.num_aux || a.num_aux > 8u) return;

    const uint32_t tid = t_id.x;
    const uint32_t n_u4 = a.hidden >> 3;
    const uint32_t n_u32 = a.hidden >> 1;
    device const uint16_t* src_base = reinterpret_cast<device const uint16_t*>(a.src_vas[k_idx]) +
                                      static_cast<uint64_t>(t) * a.hidden;
    device uint16_t* dst_base = reinterpret_cast<device uint16_t*>(a.dst_va) +
                                static_cast<uint64_t>(t * a.num_aux + k_idx) * a.hidden;

    if ((a.hidden & 7u) == 0u) {
        device const uint4* s4 = reinterpret_cast<device const uint4*>(src_base);
        device uint4* d4 = reinterpret_cast<device uint4*>(dst_base);
        for (uint32_t i = tid; i < n_u4; i += 256u) {
            d4[i] = s4[i];
        }
    } else {
        device const uint32_t* s2 = reinterpret_cast<device const uint32_t*>(src_base);
        device uint32_t* d2 = reinterpret_cast<device uint32_t*>(dst_base);
        for (uint32_t i = tid; i < n_u32; i += 256u) {
            d2[i] = s2[i];
        }
    }
}
