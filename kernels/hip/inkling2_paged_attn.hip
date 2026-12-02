#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr int kKvPrepThreads = 128;

using v2h = __fp16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v2h as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ uint16_t f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float round_f16_f(float v) {
    return h_bits2f(f2h_bits(v));
}

__device__ __forceinline__ uint32_t pack_h2_bits(float lo, float hi) {
    return static_cast<uint32_t>(f2h_bits(lo)) | (static_cast<uint32_t>(f2h_bits(hi)) << 16);
}

__device__ __forceinline__ void unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = h_bits2f(static_cast<uint16_t>(word & 0xFFFFu));
    hi = h_bits2f(static_cast<uint16_t>(word >> 16));
}

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, kWave);
    }
    return v;
}

__device__ __forceinline__ int sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const int av = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
        const int bv = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
        acc += av * bv;
    }
    return acc;
#endif
}

__device__ __forceinline__ uint32_t group8_absmax_and_sum(float v0, float v1, float v2, float v3, float& out_fsum) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float fsum = v0 + v1 + v2 + v3;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, kWave));
        fsum += __shfl_xor(fsum, o, kWave);
    }
    out_fsum = fsum;
    return __builtin_bit_cast(uint32_t, amax);
}

__device__ __forceinline__ int32_t quant_pack_q4(float v0, float v1, float v2, float v3, float inv_scale) {
    auto q1 = [inv_scale](float x) -> uint32_t {
        int q = static_cast<int>(rintf(x * inv_scale));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t p = q1(v0) | (q1(v1) << 8) | (q1(v2) << 16) | (q1(v3) << 24);
    return static_cast<int32_t>(p);
}

extern "C" __global__ __launch_bounds__(kKvPrepThreads)
void hix2_kv_prep_paged_f16(
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    const float* __restrict__ dyn_k,
    const float* __restrict__ dyn_v,
    uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    uint32_t m_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t is_dynamic,
    uint32_t seq_pos,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    float qk_clip,
    float rms_eps) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ float lds_sq[4];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= num_kv_heads || d >= head_dim) {
        return;
    }
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & (kWave - 1u);
    const uint32_t channels = num_kv_heads * head_dim;
    const uint32_t ch = kv_h * head_dim + d;
    const uint32_t rec_bytes_i8 = head_dim + 4u * (head_dim >> 5);

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        const uint16_t* __restrict__ raw_ptr = (side == 0u) ? k_raw : v_raw;
        float* __restrict__ st_ptr = (side == 0u) ? k_state : v_state;
        const float* __restrict__ w_ptr = (side == 0u) ? k_w : v_w;
        const float* __restrict__ dyn_ptr = (side == 0u) ? dyn_k : dyn_v;

        float h1 = (seq_pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        float h2 = (seq_pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        float h3 = (seq_pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;

        for (uint32_t t = 0u; t < m_tokens; ++t) {
            const uint32_t pos = seq_pos + t;
            const float x0 = h_bits2f(raw_ptr[static_cast<uint64_t>(t) * channels + ch]);
            const float t1 = (pos >= 1u) ? h1 : 0.0f;
            const float t2 = (pos >= 2u) ? h2 : 0.0f;
            const float t3 = (pos >= 3u) ? h3 : 0.0f;

            float val;
            if (is_dynamic == 0u) {
                val = (x0 * w_ptr[ch * 4u + 3u] + t1 * w_ptr[ch * 4u + 2u] +
                       t2 * w_ptr[ch * 4u + 1u] + t3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
            } else {
                const uint64_t d_off = (static_cast<uint64_t>(t) * num_kv_heads + kv_h) * 4u;
                val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                       t1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                       t2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                       t3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
            }
            h3 = h2; h2 = h1; h1 = x0;

            const float wsum = wave_sum(val * val);
            __syncthreads();
            if (lane == 0u) {
                lds_sq[wave] = wsum;
            }
            __syncthreads();
            const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
            const float mul = (side == 0u)
                ? fminf(1.0f, qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
                : rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
            const float norm_val = val * mul;

            const uint32_t eff_pos = (window > 0u) ? (pos & (window - 1u)) : pos;
            const uint32_t phys_blk = block_table[eff_pos / block_size];
            const uint32_t slot = eff_pos % block_size;
            const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * block_size + slot) * num_kv_heads + kv_h) * 2u + side;

            if (kv_mode == HIX2_KV_MODE_FP16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(kv_pool) + head_slot * head_dim;
                dst[d] = f2h_bits(norm_val);
            } else {
                // Packed per-32-channel asymmetric INT8 + half2(scale, zero) (144 B/head for D=128)
                float lo = norm_val;
                float hi = norm_val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lo = fminf(lo, __shfl_xor(lo, off, kWave));
                    hi = fmaxf(hi, __shfl_xor(hi, off, kWave));
                }
                const float zero = 0.5f * (lo + hi);
                const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
                const uint32_t meta_word = pack_h2_bits(scale, zero);
                const float s_q = h_bits2f(static_cast<uint16_t>(meta_word & 0xFFFFu));
                const float z_q = h_bits2f(static_cast<uint16_t>(meta_word >> 16));
                int qi = static_cast<int>(rintf((norm_val - z_q) / s_q));
                qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
                const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

                const uint32_t base_l = (lane & 7u) * 4u;
                const uint32_t b0 = __shfl(qb, static_cast<int>(base_l + 0u), kWave);
                const uint32_t b1 = __shfl(qb, static_cast<int>(base_l + 1u), kWave);
                const uint32_t b2 = __shfl(qb, static_cast<int>(base_l + 2u), kWave);
                const uint32_t b3 = __shfl(qb, static_cast<int>(base_l + 3u), kWave);
                const uint32_t packed4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

                uint8_t* rec = kv_pool + head_slot * rec_bytes_i8;
                if (lane < 8u) {
                    reinterpret_cast<uint32_t*>(rec + wave * 32u)[lane] = packed4;
                }
                if (lane == 0u) {
                    *reinterpret_cast<uint32_t*>(rec + head_dim + wave * 4u) = meta_word;
                }
            }
        }

        st_ptr[0u * channels + ch] = h1;
        st_ptr[1u * channels + ch] = h2;
        st_ptr[2u * channels + ch] = h3;
    }
#endif
}

extern "C" __global__ __launch_bounds__(kWave)
void hix2_rel_attn_split_paged(
    const uint16_t* __restrict__ q_raw,
    const float* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_raw,
    const float* __restrict__ rel_scale,
    const uint16_t* __restrict__ rel_proj_t,
    const uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    uint32_t m_tokens,
    uint32_t seq_pos,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    uint32_t split_kv,
    uint32_t num_splits,
    float qk_clip,
    float rel_clip,
    float log_alpha,
    float log_n_floor) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t rel_lds[8];

    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (q_h >= num_heads || s_idx >= num_splits || t >= m_tokens) {
        return;
    }
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pos = seq_pos + t;
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t base_lo = (window > 0u && seq_pos >= window) ? (((seq_pos - window + 1u) / split_kv) * split_kv) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t chunk_hi = chunk_lo + split_kv;
    const uint32_t p_lo = (lo > chunk_lo) ? lo : chunk_lo;
    const uint32_t p_hi = ((pos + 1u) < chunk_hi) ? (pos + 1u) : chunk_hi;

    const uint64_t split_slot = (static_cast<uint64_t>(t) * num_heads + q_h) * num_splits + s_idx;
    if (p_lo >= p_hi) {
        if (lane == 0u) {
            split_m[split_slot] = -1.0e30f;
            split_l[split_slot] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) {
            split_o[split_slot * head_dim + lane * 4u + i] = 0.0f;
        }
        return;
    }

    const uint32_t groups = num_heads / num_kv_heads;
    const uint32_t kv_h = q_h / groups;
    const float tau = (window == 0u)
        ? (1.0f + log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    // 1. Q ScaledL2Clip (+ LogScale if full)
    const uint64_t q_off = (static_cast<uint64_t>(t) * num_heads + q_h) * head_dim + lane * 4u;
    const uint64_t qs_off = static_cast<uint64_t>(q_h) * head_dim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qf[i] = h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fminf(1.0f, qk_clip / (sqrtf(wave_sum(q_sq)) + 1.0e-6f));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = round_f16_f(qf[i] * q_clip_mul);
        if (window == 0u) {
            y = round_f16_f(y * tau);
        }
        qf[i] = y;
    }

    // 2. Rel features ScaledL2Clip (+ LogScale if full) -> rel_lds[0..7]
    const uint64_t r_off = (static_cast<uint64_t>(t) * num_heads + q_h) * d_rel;
    const uint64_t rs_off = static_cast<uint64_t>(q_h) * d_rel;
    const float rv = (lane < d_rel) ? (h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fminf(1.0f, rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
    float rv_norm = (lane < d_rel) ? round_f16_f(rv * r_clip_mul) : 0.0f;
    if (window == 0u && lane < d_rel) {
        rv_norm = round_f16_f(rv_norm * tau);
    }
    const float rv_hi = __shfl_xor(rv_norm, 1, kWave);
    if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
        rel_lds[lane >> 1] = pack_h2_bits(rv_norm, rv_hi);
    }
    __syncthreads();

    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const uint32_t* rel_proj_u32 = reinterpret_cast<const uint32_t*>(rel_proj_t);
    const uint32_t rec_bytes_i8 = head_dim + 4u * (head_dim >> 5);

    uint32_t q_p0 = 0u, q_p1 = 0u;
    int32_t q_i8x4 = 0;
    float q_sc_g = 0.0f;
    float q_fsum_g = 0.0f;
    if (kv_mode == HIX2_KV_MODE_FP16) {
        q_p0 = pack_h2_bits(qf[0], qf[1]);
        q_p1 = pack_h2_bits(qf[2], qf[3]);
    } else {
        const float amax = __builtin_bit_cast(float, group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], q_fsum_g));
        q_sc_g = amax * (1.0f / 127.0f);
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q_i8x4 = quant_pack_q4(qf[0], qf[1], qf[2], qf[3], q_inv);
    }

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t g_idx = lane >> 3;
    const uint32_t sub_lane = lane & 7u;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        const uint32_t eff_p = (window > 0u) ? (p & (window - 1u)) : p;
        const uint32_t phys_blk = block_table[eff_p / block_size];
        const uint32_t slot = eff_p % block_size;
        const uint64_t k_head_slot = ((static_cast<uint64_t>(phys_blk) * block_size + slot) * num_kv_heads + kv_h) * 2u;

        float dot_qk;
        if (kv_mode == HIX2_KV_MODE_FP16) {
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + k_head_slot * head_dim);
            const uint32_t kp0 = k_u32[lane * 2u + 0u];
            const uint32_t kp1 = k_u32[lane * 2u + 1u];
            float d_part = 0.0f;
            d_part = __builtin_amdgcn_fdot2(as_v2h(q_p0), as_v2h(kp0), d_part, false);
            d_part = __builtin_amdgcn_fdot2(as_v2h(q_p1), as_v2h(kp1), d_part, false);
            dot_qk = wave_sum(d_part);
        } else {
            const uint8_t* k_rec = kv_pool + k_head_slot * rec_bytes_i8;
            const int32_t k_i8x4 = reinterpret_cast<const int32_t*>(k_rec)[lane];
            const uint32_t k_meta = *reinterpret_cast<const uint32_t*>(k_rec + head_dim + g_idx * 4u);
            float k_sc, k_zp;
            unpack_h2_word(k_meta, k_sc, k_zp);
            int g_dot = sdot4_i8(q_i8x4, k_i8x4, 0);
            g_dot += __shfl_xor(g_dot, 4, kWave);
            g_dot += __shfl_xor(g_dot, 2, kWave);
            g_dot += __shfl_xor(g_dot, 1, kWave);
            const float g_val = (sub_lane == 0u)
                ? ((q_sc_g * k_sc) * static_cast<float>(g_dot) + k_zp * q_fsum_g)
                : 0.0f;
            dot_qk = wave_sum(g_val);
        }

        float score = dot_qk * attn_scale;
        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            float rb_part = 0.0f;
            if (lane < (d_rel / 2u)) {
                const uint32_t r_w = rel_lds[lane];
                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (d_rel / 2u) + lane];
                rb_part = __builtin_amdgcn_fdot2(as_v2h(r_w), as_v2h(p_w), 0.0f, false);
            }
            rb_part += __shfl_xor(rb_part, 1, kWave);
            rb_part += __shfl_xor(rb_part, 2, kWave);
            rb_part += __shfl_xor(rb_part, 4, kWave);
            score += __shfl(rb_part, 0, kWave);
        }

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        const float pv = expf(score - new_m);
        l_sum = l_sum * alpha + pv;

        if (kv_mode == HIX2_KV_MODE_FP16) {
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + (k_head_slot + 1u) * head_dim);
            const uint32_t vp0 = v_u32[lane * 2u + 0u];
            const uint32_t vp1 = v_u32[lane * 2u + 1u];
            o0 = o0 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 & 0xFFFFu));
            o1 = o1 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 >> 16));
            o2 = o2 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 & 0xFFFFu));
            o3 = o3 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 >> 16));
        } else {
            const uint8_t* v_rec = kv_pool + (k_head_slot + 1u) * rec_bytes_i8;
            const uint32_t v_i8x4 = reinterpret_cast<const uint32_t*>(v_rec)[lane];
            const uint32_t v_meta = *reinterpret_cast<const uint32_t*>(v_rec + head_dim + g_idx * 4u);
            float v_sc, v_zp;
            unpack_h2_word(v_meta, v_sc, v_zp);
            const float vv0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
            const float vv1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
            const float vv2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
            const float vv3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
            o0 = o0 * alpha + pv * vv0;
            o1 = o1 * alpha + pv * vv1;
            o2 = o2 * alpha + pv * vv2;
            o3 = o3 * alpha + pv * vv3;
        }
        m_max = new_m;
    }

    if (lane == 0u) {
        split_m[split_slot] = m_max;
        split_l[split_slot] = l_sum;
    }
    const uint64_t out_base = split_slot * head_dim + lane * 4u;
    split_o[out_base + 0u] = o0;
    split_o[out_base + 1u] = o1;
    split_o[out_base + 2u] = o2;
    split_o[out_base + 3u] = o3;
#endif
}

extern "C" __global__ __launch_bounds__(128)
void hix2_rel_attn_split_reduce(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const float* __restrict__ sinks,
    const uint16_t* __restrict__ gate_raw,
    uint16_t* __restrict__ out,
    uint32_t m_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t num_splits) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (q_h >= num_heads || t >= m_tokens || d >= head_dim) {
        return;
    }

    const uint64_t head_slot = static_cast<uint64_t>(t) * num_heads + q_h;
    float m_tot = sinks[head_slot];
    float l_tot = 1.0f;
    float o_tot = 0.0f;

    for (uint32_t s = 0u; s < num_splits; ++s) {
        const uint64_t ss = head_slot * num_splits + s;
        const float l_s = split_l[ss];
        if (l_s <= 0.0f) {
            continue;
        }
        const float m_s = split_m[ss];
        const float new_m = fmaxf(m_tot, m_s);
        const float a_tot = expf(m_tot - new_m);
        const float a_s = expf(m_s - new_m);
        l_tot = l_tot * a_tot + l_s * a_s;
        o_tot = o_tot * a_tot + split_o[ss * head_dim + d] * a_s;
        m_tot = new_m;
    }

    const uint64_t out_idx = head_slot * head_dim + d;
    const float g = 1.0f / (1.0f + expf(-h_bits2f(gate_raw[out_idx])));
    out[out_idx] = f2h_bits((o_tot / l_tot) * g);
#endif
}
