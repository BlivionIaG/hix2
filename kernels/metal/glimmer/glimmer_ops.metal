// HIX2 Metal port of the Muse-Glimmer-1.5 kernels.
// Correctness-first scalar/simd reductions; the HIP file remains the fast path.
#include <metal_stdlib>
#include "../../../abi/glimmer/hix2_glimmer_abi.h"
#include "../common/hix2_metal_common.h"

using namespace metal;

static inline float h2f(uint16_t h) { return hix2_h_bits2f(h); }
static inline uint16_t f2h(float f) { return hix2_f2h_bits(f); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

static inline float sum64(threadgroup float* s, float v, uint tid) {
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0u; i < 64u; ++i) t += s[i];
        s[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s[0];
}
static inline float sum256(threadgroup float* s, float v, uint tid) {
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0u; i < 256u; ++i) t += s[i];
        s[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s[0];
}
static inline float max256(threadgroup float* s, float v, uint tid) {
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = -INFINITY;
        for (uint i = 0u; i < 256u; ++i) t = max(t, s[i]);
        s[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s[0];
}

static inline void rope_pair(uint tid, uint pos, float theta, thread float& r0, thread float& r1) {
    if (theta <= 0.0f || tid >= 64u) return;
    const float freq = pow(theta, -2.0f * float(tid) / 128.0f);
    const float ang = float(pos) * freq;
    const float c = cos(ang);
    const float s = sin(ang);
    const float n0 = r0 * c - r1 * s;
    const float n1 = r1 * c + r0 * s;
    r0 = n0;
    r1 = n1;
}

// 1. RMSNorm (adds optional residual) -------------------------------------------------
kernel void hix2_glimmer_rmsnorm_f16(
    constant Hix2GlimmerRmsNormArgs& a [[buffer(0)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    const uint t = gid.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(t) * a.hidden;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(t) * a.hidden;
    device const uint16_t* resid = a.resid_va ? reinterpret_cast<device const uint16_t*>(a.resid_va) + uint64_t(t) * a.hidden : nullptr;
    device const float* w = a.w_va ? reinterpret_cast<device const float*>(a.w_va) : nullptr;
    float sq = 0.0f;
    for (uint h = tid; h < a.hidden; h += 256u) {
        float v = h2f(x[h]);
        if (resid) v += h2f(resid[h]);
        sq += v * v;
    }
    const float inv = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps);
    for (uint h = tid; h < a.hidden; h += 256u) {
        float v = h2f(x[h]);
        if (resid) v += h2f(resid[h]);
        v *= inv * (w ? w[h] : 1.0f);
        out[h] = f2h(v);
    }
}

// 2. Post-add + next RMSNorm ----------------------------------------------------------
kernel void hix2_glimmer_post_add_rmsnorm_f16(
    constant Hix2GlimmerPostAddRmsNormArgs& a [[buffer(0)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    const uint t = gid.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;
    const uint64_t off = uint64_t(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device uint16_t* resid = reinterpret_cast<device uint16_t*>(a.resid_va) + off;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_next_va) + off;
    device const float* wp = a.w_post_va ? reinterpret_cast<device const float*>(a.w_post_va) : nullptr;
    device const float* wn = a.w_next_va ? reinterpret_cast<device const float*>(a.w_next_va) : nullptr;
    float sq = 0.0f;
    for (uint h = tid; h < a.hidden; h += 256u) sq += h2f(x[h]) * h2f(x[h]);
    const float inv1 = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps_post);
    for (uint h = tid; h < a.hidden; h += 256u) {
        const float v = h2f(x[h]) * inv1 * (wp ? wp[h] : 1.0f) + h2f(resid[h]);
        resid[h] = f2h(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = 0.0f;
    for (uint h = tid; h < a.hidden; h += 256u) {
        const float v = h2f(resid[h]);
        sq += v * v;
    }
    const float inv2 = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps_next);
    for (uint h = tid; h < a.hidden; h += 256u) out[h] = f2h(h2f(resid[h]) * inv2 * (wn ? wn[h] : 1.0f));
}

// 3. QK RMSNorm + RoPE + paged KV write ------------------------------------------------
kernel void hix2_glimmer_qk_prep_f16(
    constant Hix2GlimmerQkPrepArgs& a [[buffer(0)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float ss[256];
    threadgroup float vals[128];
    const uint t = gid.x;
    const uint by = gid.y;
    if (t >= a.m_tokens || by >= a.num_q_heads + a.num_kv_heads || a.head_dim != 128u) return;
    const uint pos = a.batch_pos_va ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t] : a.pos_start + t;
    if (by < a.num_q_heads) {
        const uint h = by;
        const uint64_t off = (uint64_t(t) * a.num_q_heads + h) * 128u;
        device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va) + off;
        device uint16_t* qo = reinterpret_cast<device uint16_t*>(a.q_out_va) + off;
        device const float* qw = a.q_norm_w_va ? reinterpret_cast<device const float*>(a.q_norm_w_va) : nullptr;
        float x0 = 0.0f, x1 = 0.0f;
        if (tid < 64u) {
            x0 = h2f(q[tid]);
            x1 = h2f(q[tid + 64u]);
        }
        const float sq = (tid < 64u) ? x0 * x0 + x1 * x1 : 0.0f;
        const float inv = rsqrt(sum64(ss, sq, tid) / 128.0f + a.eps);
        if (tid < 64u) {
            float r0 = x0 * inv * (qw ? qw[tid] : 1.0f) * a.q_scale;
            float r1 = x1 * inv * (qw ? qw[tid + 64u] : 1.0f) * a.q_scale;
            rope_pair(tid, pos, a.rope_theta, r0, r1);
            qo[tid] = f2h(r0);
            qo[tid + 64u] = f2h(r1);
        }
    } else {
        const uint kh = by - a.num_q_heads;
        const uint64_t off = (uint64_t(t) * a.num_kv_heads + kh) * 128u;
        device const uint16_t* kin = reinterpret_cast<device const uint16_t*>(a.k_va) + off;
        device const uint16_t* vin = reinterpret_cast<device const uint16_t*>(a.v_va) + off;
        device const float* kw = a.k_norm_w_va ? reinterpret_cast<device const float*>(a.k_norm_w_va) : nullptr;
        float x0 = 0.0f, x1 = 0.0f;
        if (tid < 64u) { x0 = h2f(kin[tid]); x1 = h2f(kin[tid + 64u]); }
        const float sq = (tid < 64u) ? x0 * x0 + x1 * x1 : 0.0f;
        const float inv = rsqrt(sum64(ss, sq, tid) / 128.0f + a.eps);
        if (tid < 64u) {
            float r0 = x0 * inv * (kw ? kw[tid] : 1.0f);
            float r1 = x1 * inv * (kw ? kw[tid + 64u] : 1.0f);
            rope_pair(tid, pos, a.rope_theta, r0, r1);
            vals[tid] = r0;
            vals[tid + 64u] = r1;
        }
        if (tid < 64u) {
            vals[tid] = vals[tid];
            vals[tid + 64u] = vals[tid + 64u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uint32_t* bt_base = nullptr;
        if (a.batch_bt_va) bt_base = reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t]);
        else bt_base = reinterpret_cast<device const uint32_t*>(a.block_table_va);
        const uint ring = a.kv_ring_slots ? a.kv_ring_slots : a.window_size;
        const uint eff = a.window_size ? (pos % ring) : pos;
        const uint blk = bt_base[eff / a.block_size];
        const uint slot = eff % a.block_size;
        const uint64_t pool_recs = uint64_t(a.num_kv_heads) * a.block_size;
        const uint64_t intra = uint64_t(kh) * a.block_size + slot;
        if (a.kv_mode == 0u) {
            const uint64_t stride = pool_recs * 128u;
            device uint16_t* kd = reinterpret_cast<device uint16_t*>(a.kv_pool_va) + uint64_t(blk) * 2u * stride + intra * 128u;
            device uint16_t* vd = kd + stride;
            if (tid < 128u) {
                kd[tid] = f2h(vals[tid]);
                vd[tid] = vin[tid];
            }
        } else {
            constexpr uint64_t RB = 144u;
            const uint64_t ridx = uint64_t(blk) * 2u * pool_recs + intra;
            device uint8_t* kr = reinterpret_cast<device uint8_t*>(a.kv_pool_va) + ridx * RB;
            device uint8_t* vr = kr + pool_recs * RB;
            if (tid == 0u) {
                for (uint g = 0u; g < 4u; ++g) {
                    float lo = INFINITY, hi = -INFINITY;
                    for (uint j = 0u; j < 32u; ++j) { const float v = vals[g * 32u + j]; lo = min(lo, v); hi = max(hi, v); }
                    const float zero = 0.5f * (lo + hi);
                    const float scale = max((hi - lo) / 254.0f, 1.0e-6f);
                    for (uint j = 0u; j < 32u; ++j) {
                        int qi = int(rint((vals[g * 32u + j] - zero) / scale));
                        qi = max(-127, min(127, qi));
                        kr[g * 32u + j] = uint8_t(int8_t(qi));
                        const float v = h2f(vin[g * 32u + j]);
                        int vi = int(rint((v - zero) / scale));
                        vi = max(-127, min(127, vi));
                        vr[g * 32u + j] = uint8_t(int8_t(vi));
                    }
                    const uint32_t meta = uint32_t(f2h(scale)) | (uint32_t(f2h(zero)) << 16);
                    *reinterpret_cast<device uint32_t*>(kr + 128u + g * 4u) = meta;
                    *reinterpret_cast<device uint32_t*>(vr + 128u + g * 4u) = meta;
                }
            }
        }
    }
}

// 4/5/6. Naive paged attention ---------------------------------------------------------
// Shared implementation, tid passed explicitly.
static inline void glimmer_attention_one(
    constant Hix2GlimmerAttnArgs& a, uint t, uint kvh, uint split, uint tid,
    threadgroup float* red, bool write_partial, bool direct) {
    const uint G = a.n_q / a.n_kv;
    const uint pos = a.batch_pos_va ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t] : a.start_pos + t;
    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va) + (uint64_t(t) * a.n_q + kvh * G) * 128u;
    device const uint16_t* gate = a.gate_va ? reinterpret_cast<device const uint16_t*>(a.gate_va) : nullptr;
    device const uint32_t* bt;
    if (a.batch_bt_va) bt = reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t]);
    else bt = reinterpret_cast<device const uint32_t*>(a.block_table_va);
    const uint lo = (a.window != 0u && pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
    const uint ring = a.kv_ring_slots ? a.kv_ring_slots : a.window;
    const uint64_t pool_recs = uint64_t(a.n_kv) * a.page_size;
    const uint64_t stride = pool_recs * 128u;
    device const uint16_t* pool16 = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
    device const uint8_t* pool8 = reinterpret_cast<device const uint8_t*>(a.kv_pool_va);
    const bool active = tid < 128u;
    for (uint gh = 0u; gh < G; ++gh) {
        float s0 = active ? h2f(q[gh * 128u + tid]) : 0.0f;
        float m = -INFINITY;
        float l = 0.0f;
        float acc = 0.0f;
        for (uint c = lo; c <= pos; ++c) {
            float k = 0.0f, v = 0.0f;
            if (active) {
                const uint eff = (a.window != 0u) ? (c % ring) : c;
                const uint blk = bt[eff / a.page_size];
                const uint slot = eff % a.page_size;
                if (a.kv_mode == 0u) {
                    const uint64_t koff = uint64_t(blk) * 2u * stride + (uint64_t(kvh) * a.page_size + slot) * 128u + tid;
                    k = h2f(pool16[koff]);
                    v = h2f(pool16[koff + stride]);
                } else {
                    constexpr uint64_t RB = 144u;
                    const uint64_t ridx = uint64_t(blk) * 2u * pool_recs + uint64_t(kvh) * a.page_size + slot;
                    const uint g = tid / 32u;
                    const uint j = tid % 32u;
                    device const uint8_t* kr = pool8 + ridx * RB;
                    device const uint8_t* vr = kr + pool_recs * RB;
                    const uint32_t km = *reinterpret_cast<device const uint32_t*>(kr + 128u + g * 4u);
                    const uint32_t vm = *reinterpret_cast<device const uint32_t*>(vr + 128u + g * 4u);
                    const float ks = h2f(uint16_t(km & 0xFFFFu)), kz = h2f(uint16_t(km >> 16));
                    const float vs = h2f(uint16_t(vm & 0xFFFFu)), vz = h2f(uint16_t(vm >> 16));
                    k = float(int8_t(kr[g * 32u + j])) * ks + kz;
                    v = float(int8_t(vr[g * 32u + j])) * vs + vz;
                }
            }
            red[tid] = s0 * k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float dot = 0.0f;
                for (uint i = 0u; i < 128u; ++i) dot += red[i];
                red[0] = dot * 0.08838834764831845f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float score = red[0];
            const float mnew = max(m, score);
            const float alpha = exp(m - mnew);
            const float p = exp(score - mnew);
            if (active) { l = l * alpha + p; acc = acc * alpha + p * v; }
            m = mnew;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (write_partial) {
            device float* po = reinterpret_cast<device float*>(a.partial_va) + ((uint64_t(t) * a.n_q + kvh * G + gh) * a.n_splits + split) * 130u;
            if (tid == 0u) { po[0] = m; po[1] = l; }
            if (active) po[2u + tid] = acc;
        } else if (direct && active) {
            const uint64_t ooff = (uint64_t(t) * a.n_q + kvh * G + gh) * 128u;
            device uint16_t* o = reinterpret_cast<device uint16_t*>(a.out_va) + ooff;
            float v = l > 0.0f ? acc / l : 0.0f;
            if (gate) v *= sigmoid_f(h2f(gate[ooff + tid]));
            o[tid] = f2h(v);
        }
    }
}

kernel void hix2_glimmer_attn_split_f16(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float red[256];
    if (gid.z >= a.m_tokens || gid.y >= a.n_kv || gid.x >= a.n_splits) return;
    glimmer_attention_one(a, gid.z, gid.y, gid.x, tid, red, a.partial_va != 0ull, a.partial_va == 0ull && a.n_splits == 1u);
}
kernel void hix2_glimmer_attn_split_i8(constant Hix2GlimmerAttnArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float red[256];
    if (gid.z >= a.m_tokens || gid.y >= a.n_kv || gid.x >= a.n_splits) return;
    glimmer_attention_one(a, gid.z, gid.y, gid.x, tid, red, a.partial_va != 0ull, a.partial_va == 0ull && a.n_splits == 1u);
}
kernel void hix2_glimmer_attn_combine_f16(constant Hix2GlimmerAttnArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint t = gid.x, h = gid.y;
    if (t >= a.m_tokens || h >= a.n_q || tid >= 32u) return;
    device const float* ps = reinterpret_cast<device const float*>(a.partial_va) + (uint64_t(t) * a.n_q + h) * a.n_splits * 130u;
    // Every split computed the full range in the Metal fallback; split 0 is canonical.
    const float l = ps[1];
    const uint64_t ooff = (uint64_t(t) * a.n_q + h) * 128u;
    device uint16_t* o = reinterpret_cast<device uint16_t*>(a.out_va) + ooff;
    device const uint16_t* gate = a.gate_va ? reinterpret_cast<device const uint16_t*>(a.gate_va) : nullptr;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = tid + 32u * j;
        float v = ps[2u + d] * inv;
        if (gate) v *= sigmoid_f(h2f(gate[ooff + d]));
        o[d] = f2h(v);
    }
}

#define GLIMMER_TILED_N(name, TILE) \
kernel void name(constant Hix2GlimmerAttnArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) { \
    const uint tid = tid3.x; \
    threadgroup float red[256]; \
    for (uint i = 0u; i < (TILE); ++i) { \
        const uint t = gid.x * (TILE) + i; \
        if (t >= a.m_tokens) break; \
        if (gid.y >= a.n_kv) return; \
        glimmer_attention_one(a, t, gid.y, gid.z, tid, red, a.partial_va != 0ull, a.partial_va == 0ull && a.n_splits == 1u); \
    } \
}
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_f16, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_i8, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_nowmma_f16, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_nowmma_i8, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_f16, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_i8, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_nowmma_f16, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_nowmma_i8, 4u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_bq8_f16, 8u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_bq8_i8, 8u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_bq8_f16, 8u)
GLIMMER_TILED_N(hix2_glimmer_attn_tiled_split_bq8_i8, 8u)

// 7. SwiGLU --------------------------------------------------------------------------
kernel void hix2_glimmer_swiglu_f16(constant Hix2GlimmerSwigluArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint64_t i = uint64_t(gid.x) * 256u + tid;
    if (i >= a.n) return;
    const float g = h2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[i]);
    const float u = h2f(reinterpret_cast<device const uint16_t*>(a.up_va)[i]);
    reinterpret_cast<device uint16_t*>(a.out_va)[i] = f2h(g * sigmoid_f(g) * u);
}

// 8. Logit scaling + softcap ---------------------------------------------------------
kernel void hix2_glimmer_logit_scale_softcap_f32(constant Hix2GlimmerLogitScaleSoftcapArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint64_t i = uint64_t(gid.x) * 256u + tid;
    if (i >= a.n_elems) return;
    float v = reinterpret_cast<device float*>(a.logits_va)[i] * a.output_multiplier;
    if (a.softcap > 0.0f) v = tanh(v / a.softcap) * a.softcap;
    reinterpret_cast<device float*>(a.logits_va)[i] = v;
}

// 9. Embedding gather ----------------------------------------------------------------
kernel void hix2_glimmer_embed_gather_f16(constant Hix2GlimmerEmbedGatherArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint64_t d = uint64_t(gid.y) * 256u + tid;
    if (gid.x >= a.m_tokens || d >= a.hidden) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.ids_va)[gid.x];
    uint16_t v = 0u;
    if (tok < a.vocab_size) v = reinterpret_cast<device const uint16_t*>(a.emb_va)[uint64_t(tok) * a.hidden + d];
    reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(gid.x) * a.hidden + d] = v;
}

// 10-12. Fused quantizers (recompute; correctness-first) ------------------------------
static inline void fq4_quant_row(device const uint16_t* x, device const float* w, device uint8_t* out_i8,
                                 device float* out_sc, device float* out_gsum, uint hidden, float inv_rms, float inv_sc,
                                 float row_sc, uint tid, threadgroup float* s) {
    const uint ng = hidden / 256u;
    for (uint g = 0u; g < ng; ++g) {
        float gs = 0.0f;
        for (uint j = 0u; j < 256u; ++j) {
            const uint k = g * 256u + j;
            const float y = h2f(x[k]) * inv_rms * (w ? w[k] : 1.0f);
            const int qi = max(-127, min(127, int(rint(y * inv_sc))));
            out_i8[k] = uint8_t(int8_t(qi));
            gs += float(qi);
        }
        out_gsum[g] = gs;
    }
    if (tid == 0u) out_sc[0] = row_sc;
}
kernel void hix2_glimmer_rmsnorm_quant_fq4(constant Hix2GlimmerRmsNormQuantArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    const uint t = gid.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;
    const uint64_t off = uint64_t(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device const float* w = a.w_va ? reinterpret_cast<device const float*>(a.w_va) : nullptr;
    float sq = 0.0f, mx = 0.0f;
    for (uint k = tid; k < a.hidden; k += 256u) {
        const float xv = h2f(x[k]);
        sq += xv * xv;
        mx = max(mx, fabs(xv * (w ? w[k] : 1.0f)));
    }
    const float inv = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps);
    const float row_max = max256(s, mx * inv, tid);
    const float sc = row_max > 0.0f ? row_max / 127.0f : 1.0f;
    const float isc = row_max > 0.0f ? 127.0f / row_max : 0.0f;
    if (tid == 0u) reinterpret_cast<device float*>(a.out_sc_va)[t] = sc;
    if (tid == 0u) fq4_quant_row(x, w, reinterpret_cast<device uint8_t*>(a.out_i8_va) + off,
                  reinterpret_cast<device float*>(a.out_sc_va) + t,
                  reinterpret_cast<device float*>(a.out_gsum_va) + uint64_t(t) * (a.hidden / 256u),
                  a.hidden, inv, isc, sc, tid, s);
}
kernel void hix2_glimmer_post_add_rmsnorm_quant_fq4(constant Hix2GlimmerPostAddRmsNormQuantArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    const uint t = gid.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;
    const uint64_t off = uint64_t(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device uint16_t* resid = reinterpret_cast<device uint16_t*>(a.resid_va) + off;
    device const float* wp = a.w_post_va ? reinterpret_cast<device const float*>(a.w_post_va) : nullptr;
    device const float* wn = a.w_next_va ? reinterpret_cast<device const float*>(a.w_next_va) : nullptr;
    float sq = 0.0f;
    for (uint k = tid; k < a.hidden; k += 256u) sq += h2f(x[k]) * h2f(x[k]);
    const float inv1 = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps_post);
    for (uint k = tid; k < a.hidden; k += 256u) {
        const float v = h2f(x[k]) * inv1 * (wp ? wp[k] : 1.0f) + h2f(resid[k]);
        resid[k] = f2h(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = 0.0f; float mx = 0.0f;
    for (uint k = tid; k < a.hidden; k += 256u) {
        const float v = h2f(resid[k]) * (wn ? wn[k] : 1.0f);
        sq += v * v; mx = max(mx, fabs(v));
    }
    const float inv2 = rsqrt(sum256(s, sq, tid) / float(a.hidden) + a.eps_next);
    const float row_max = max256(s, mx * inv2, tid);
    const float sc = row_max > 0.0f ? row_max / 127.0f : 1.0f;
    const float isc = row_max > 0.0f ? 127.0f / row_max : 0.0f;
    if (tid == 0u) reinterpret_cast<device float*>(a.out_sc_va)[t] = sc;
    if (tid == 0u) fq4_quant_row(resid, wn, reinterpret_cast<device uint8_t*>(a.out_i8_va) + off,
                  reinterpret_cast<device float*>(a.out_sc_va) + t,
                  reinterpret_cast<device float*>(a.out_gsum_va) + uint64_t(t) * (a.hidden / 256u),
                  a.hidden, inv2, isc, sc, tid, s);
}
kernel void hix2_glimmer_swiglu_quant_fq4(constant Hix2GlimmerSwigluQuantArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    const uint t = gid.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;
    const uint64_t off = uint64_t(t) * a.hidden;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(a.gate_va) + off;
    device const uint16_t* up = reinterpret_cast<device const uint16_t*>(a.up_va) + off;
    float mx = 0.0f;
    for (uint k = tid; k < a.hidden; k += 256u) {
        const float g = h2f(gp[k]);
        const float v = g * sigmoid_f(g) * h2f(up[k]);
        mx = max(mx, fabs(v));
    }
    const float row_max = max256(s, mx, tid);
    const float sc = row_max > 0.0f ? row_max / 127.0f : 1.0f;
    const float isc = row_max > 0.0f ? 127.0f / row_max : 0.0f;
    if (tid == 0u) reinterpret_cast<device float*>(a.out_sc_va)[t] = sc;
    for (uint k = tid; k < a.hidden; k += 256u) {
        const float g = h2f(gp[k]);
        const float v = g * sigmoid_f(g) * h2f(up[k]);
        const int qi = max(-127, min(127, int(rint(v * isc))));
        reinterpret_cast<device uint8_t*>(a.out_i8_va)[off + k] = uint8_t(int8_t(qi));
    }
    // group sums need an extra pass over the int8 row
    if (tid == 0u) for (uint g = 0u; g < a.hidden / 256u; ++g) {
        float gs = 0.0f;
        for (uint j = 0u; j < 256u; ++j) gs += float(int8_t(reinterpret_cast<device uint8_t*>(a.out_i8_va)[off + g * 256u + j]));
        reinterpret_cast<device float*>(a.out_gsum_va)[uint64_t(t) * (a.hidden / 256u) + g] = gs;
    }
}

// 13. Pack aux ------------------------------------------------------------------------
kernel void hix2_glimmer_pack_aux_f16(constant Hix2GlimmerPackAuxArgs& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint t = gid.x, k = gid.y;
    if (t >= a.count || k >= a.num_aux || k >= 8u) return;
    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.src_vas[k]) + uint64_t(t) * a.hidden;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.dst_va) + uint64_t(t * a.num_aux + k) * a.hidden;
    for (uint d = tid; d < a.hidden; d += 256u) dst[d] = src[d];
}
