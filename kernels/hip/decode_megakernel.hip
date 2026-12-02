#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr int kMegaThreads = 256;
static constexpr int kMegaWaves = 8;
static constexpr uint32_t kSeedCol = HIX2_SEED_COL;
static constexpr uint32_t kHashMul = HIX2_HASH_MUL;

static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kAttnScale128 = 0.08838834764831845f;

static_assert(HIX2_KV_BLOCK_SIZE == 16u && HIX2_SPLIT_KV == 256u, "power-of-2 KV block/split assumptions");
static_assert(kRecBytesI8 == kHeadDim + 4u * (kHeadDim >> 5), "INT8 per-32 head record bytes");

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using v4u32 = uint32_t __attribute__((ext_vector_type(4)));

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

__device__ __forceinline__ uint16_t f2bf16_rtne_bits(float v) {
    uint32_t bits = __builtin_bit_cast(uint32_t, v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ void store_slc_u16(uint16_t* p, uint16_t v) {
#if defined(HIX2_RDNA2)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_slc_f32(float* p, float v) {
#if defined(HIX2_RDNA2)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if defined(HIX2_RDNA2)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
#else
    return __shfl_xor(v, Mask, kWave);
#endif
}

template <int Mask>
__device__ __forceinline__ int shfl_xor_i32(int v) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1F);
#else
    return __shfl_xor(v, Mask, kWave);
#endif
}

__device__ __forceinline__ float wave_sum(float v) {
    v += shfl_xor_f32<16>(v);
    v += shfl_xor_f32<8>(v);
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float cta64_sum(float v, float* lds_w) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float w = wave_sum(v);
    __syncthreads();
    if (lane == 0u) {
        lds_w[wave] = w;
    }
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaWaves; ++i) {
        tot += lds_w[i];
    }
    return tot;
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

__device__ __forceinline__ uint32_t v_perm_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_perm(src0, src1, sel);
#else
    uint32_t out = 0u;
    for (int b = 0; b < 4; ++b) {
        const uint32_t idx = (sel >> (b * 8)) & 0xFFu;
        uint32_t byte_val = 0u;
        if (idx < 4u) {
            byte_val = (src1 >> (idx * 8u)) & 0xFFu;
        } else if (idx < 8u) {
            byte_val = (src0 >> ((idx - 4u) * 8u)) & 0xFFu;
        } else if (idx == 0x0Cu) {
            byte_val = 0x00u;
        } else if (idx >= 0x0Du) {
            byte_val = 0xFFu;
        }
        out |= (byte_val << (b * 8));
    }
    return out;
#endif
}

__device__ __forceinline__ float rademacher_sign(uint32_t col_idx) {
    const uint32_t h = (kSeedCol ^ col_idx) * kHashMul;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
}

__device__ __forceinline__ float dot_f16_v4_slc(
    const uint4* __restrict__ x_v4,
    const uint4* __restrict__ w_v4,
    uint32_t n_v4,
    uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t p = lane; p < n_v4; p += kWave) {
        const v4u32 xv = *reinterpret_cast<const v4u32*>(x_v4 + p);
        const v4u32 wv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w_v4 + p));
        acc = __builtin_amdgcn_fdot2(as_v2h(xv[0]), as_v2h(wv[0]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_v2h(xv[1]), as_v2h(wv[1]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_v2h(xv[2]), as_v2h(wv[2]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_v2h(xv[3]), as_v2h(wv[3]), acc, false);
    }
    return wave_sum(acc);
}

template <int Mask>
__device__ __forceinline__ void fwht_bfly_step(float (&a)[4], uint32_t lane) {
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float peer = shfl_xor_f32<Mask>(a[i]);
        a[i] = hi ? (peer - a[i]) : (a[i] + peer);
    }
}

__device__ __forceinline__ void fwht128_butterfly_store(
    float (&a)[4],
    uint16_t* __restrict__ y,
    uint32_t base_c,
    uint32_t lane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    fwht_bfly_step<1>(a, lane);
    fwht_bfly_step<2>(a, lane);
    fwht_bfly_step<4>(a, lane);
    fwht_bfly_step<8>(a, lane);
    fwht_bfly_step<16>(a, lane);

    const float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[base_c + static_cast<uint32_t>(i)] = f2h_bits(a[i] * inv_sqrt128);
    }
}

__device__ __forceinline__ void fwht128_wave(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ inv_col_scale,
    uint16_t* __restrict__ y,
    uint32_t k_local,
    uint32_t act_offset,
    uint32_t col_off,
    uint32_t strip,
    uint32_t lane) {
    const uint32_t base_c = strip * 128u + lane * 4u;
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = base_c + static_cast<uint32_t>(i);
        float v = 0.0f;
        if (c >= act_offset && c < act_offset + k_local) {
            v = h_bits2f(x[c - act_offset]);
            if (inv_col_scale != nullptr) {
                v *= h_bits2f(inv_col_scale[c]);
            }
            v *= rademacher_sign(col_off + c);
        }
        a[i] = v;
    }
    fwht128_butterfly_store(a, y, base_c, lane);
}

__device__ __forceinline__ uint64_t gpu_wall_clock64() {
#if defined(HIX2_RDNA2)
    uint64_t clk;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(clk));
    return clk;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t phase_u32(uint32_t x) {
#if defined(HIX2_RDNA2)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

__device__ __forceinline__ uint64_t lds_uniform_u64(uint64_t v) {
#if defined(HIX2_RDNA2)
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
#else
    return v;
#endif
}

__device__ __forceinline__ const Hix2MegaState* uniform_st(uint64_t state_va) {
#if defined(HIX2_RDNA2)
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(state_va));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(state_va >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    const uint64_t u_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return reinterpret_cast<const Hix2MegaState*>(u_va);
#else
    return reinterpret_cast<const Hix2MegaState*>(state_va);
#endif
}

__device__ __forceinline__ const Hix2LayerDesc* uniform_lay(
    const Hix2MegaState* __restrict__ st,
    const Hix2VisitDesc* __restrict__ vis) {
    const Hix2LayerDesc* lay = &reinterpret_cast<const Hix2LayerDesc*>(st->layers_va)[vis->layer_idx];
    return reinterpret_cast<const Hix2LayerDesc*>(lds_uniform_u64(reinterpret_cast<uint64_t>(lay)));
}

__device__ __forceinline__ void mega_grid_sync(uint64_t state_va, uint32_t* lds_step_gen) {
    const Hix2MegaState* __restrict__ st = uniform_st(state_va);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (*lds_step_gen) + 1u;

#if defined(HIX2_RDNA2)
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
#else
    __threadfence();
#endif
    __syncthreads();
    if (tid == 0u) {
#if defined(HIX2_RDNA2)
        using global_u32_ptr = uint32_t __attribute__((address_space(1))) *;
#else
        using global_u32_ptr = uint32_t*;
#endif
        global_u32_ptr ctr = reinterpret_cast<global_u32_ptr>(st->barrier_ctr_va);
        global_u32_ptr gen = reinterpret_cast<global_u32_ptr>(st->barrier_gen_va);
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        if (ticket + 1u == next_gen * HIX2_MEGA_CTAS) {
            __atomic_store_n(gen, next_gen, __ATOMIC_RELEASE);
        } else {
            while (static_cast<int32_t>(__atomic_load_n(gen, __ATOMIC_ACQUIRE) - next_gen) < 0) {
#if defined(HIX2_RDNA2)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        *lds_step_gen = next_gen;
    }
    __syncthreads();
#if defined(HIX2_RDNA2)
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
#endif
}

__device__ __forceinline__ void compute_attn_res_cta0(
    const float* __restrict__ block_states,
    uint32_t n_blocks,
    const float* __restrict__ partial,
    const float* __restrict__ query,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t num_queries,
    uint32_t hidden_size,
    float eps,
    float* lds2,
    float* lds_inv,
    float* lds_w) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_states = n_blocks + 1u;
    const float scaling = rsqrtf(static_cast<float>(hidden_size));

    #pragma nounroll
    for (uint32_t s = 0u; s < n_states; ++s) {
        const float* st_ptr = (s < n_blocks)
            ? (block_states + static_cast<uint64_t>(s) * hidden_size)
            : partial;
        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h = tid; h < hidden_size; h += kMegaThreads) {
            const float x = st_ptr[h];
            sq += x * x;
            d0 += x * query[0u * hidden_size + h];
            if (num_queries > 1u) d1 += x * query[1u * hidden_size + h];
            if (num_queries > 2u) d2 += x * query[2u * hidden_size + h];
            if (num_queries > 3u) d3 += x * query[3u * hidden_size + h];
        }
        const float mean_sq = cta64_sum(sq, lds2) / static_cast<float>(hidden_size);
        const float inv_rms = rsqrtf(mean_sq + eps);
        const float s0 = cta64_sum(d0, lds2) * inv_rms * scaling;
        const float s1 = (num_queries > 1u) ? (cta64_sum(d1, lds2) * inv_rms * scaling) : 0.0f;
        const float s2 = (num_queries > 2u) ? (cta64_sum(d2, lds2) * inv_rms * scaling) : 0.0f;
        const float s3 = (num_queries > 3u) ? (cta64_sum(d3, lds2) * inv_rms * scaling) : 0.0f;
        if (tid == 0u) {
            lds_inv[s] = inv_rms;
            lds_w[0u * 16u + s] = s0;
            if (num_queries > 1u) lds_w[1u * 16u + s] = s1;
            if (num_queries > 2u) lds_w[2u * 16u + s] = s2;
            if (num_queries > 3u) lds_w[3u * 16u + s] = s3;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        #pragma nounroll
        for (uint32_t q = 0u; q < num_queries; ++q) {
            float mv = lds_w[q * 16u];
            for (uint32_t s = 1u; s < n_states; ++s) {
                mv = fmaxf(mv, lds_w[q * 16u + s]);
            }
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float e = expf(lds_w[q * 16u + s] - mv);
                lds_w[q * 16u + s] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; ++s) {
                lds_w[q * 16u + s] *= inv_d;
            }
        }
    }
    __syncthreads();

    #pragma nounroll
    for (uint32_t q = 0u; q < num_queries; ++q) {
        float out_sq = 0.0f;
        for (uint32_t h = tid; h < hidden_size; h += kMegaThreads) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float* st_ptr = (s < n_blocks)
                    ? (block_states + static_cast<uint64_t>(s) * hidden_size)
                    : partial;
                acc += (lds_w[q * 16u + s] * lds_inv[s]) * st_ptr[h];
            }
            if (out_f32 != nullptr) {
                out_f32[q * hidden_size + h] = acc;
            }
            out_sq += acc * acc;
        }
        if (norm_w != nullptr && out_f16 != nullptr) {
            const float inv_o = rsqrtf(cta64_sum(out_sq, lds2) / static_cast<float>(hidden_size) + eps);
            for (uint32_t h = tid; h < hidden_size; h += kMegaThreads) {
                const float y = out_f32[q * hidden_size + h] * inv_o * norm_w[q * hidden_size + h];
                out_f16[q * hidden_size + h] = f2h_bits(y);
            }
        }
    }
}

__device__ __forceinline__ uint32_t decode_i3_pair(
    uint32_t m2,
    uint32_t s2,
    uint32_t pos_lo,
    uint32_t pos_hi,
    uint32_t neg_lo,
    uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t n = v_perm_u32(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                           ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return v_perm_u32(n, p, s_sel);
}

__device__ __forceinline__ uint32_t decode_i3_pair_sym(
    uint32_t m2,
    uint32_t s2,
    uint32_t pos_lo,
    uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = v_perm_u32(pos_hi, pos_lo, m_sel);
    return p ^ (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
}

__device__ __forceinline__ float dot4_i3_perm(
    uint32_t w16,
    uint32_t s8,
    uint4 x,
    uint32_t pos_lo,
    uint32_t pos_hi,
    uint32_t neg_lo,
    uint32_t neg_hi,
    float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w16, s8, pos_lo, pos_hi, neg_lo, neg_hi)), as_v2h(x.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w16 >> 4, s8 >> 2, pos_lo, pos_hi, neg_lo, neg_hi)), as_v2h(x.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w16 >> 8, s8 >> 4, pos_lo, pos_hi, neg_lo, neg_hi)), as_v2h(x.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w16 >> 12, s8 >> 6, pos_lo, pos_hi, neg_lo, neg_hi)), as_v2h(x.w), acc, false);
    return acc;
}

__device__ __forceinline__ float dot4_i3_perm_sym(
    uint32_t w16,
    uint32_t s8,
    uint4 x,
    uint32_t pos_lo,
    uint32_t pos_hi,
    float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w16, s8, pos_lo, pos_hi)), as_v2h(x.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w16 >> 4, s8 >> 2, pos_lo, pos_hi)), as_v2h(x.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w16 >> 8, s8 >> 4, pos_lo, pos_hi)), as_v2h(x.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w16 >> 12, s8 >> 6, pos_lo, pos_hi)), as_v2h(x.w), acc, false);
    return acc;
}

__device__ __forceinline__ void load_hi2_cbs_smem(
    const Hix2Hi2ExpertDesc* __restrict__ desc,
    uint32_t tid,
    uint32_t* __restrict__ cb2_smem,
    uint32_t* __restrict__ cb4_smem) {
    const uint16_t* cb4 = reinterpret_cast<const uint16_t*>(desc->cb4_va);
    const uint16_t* cb2 = reinterpret_cast<const uint16_t*>(desc->cb2_va);
    if (tid < 16u) {
        cb2_smem[tid] = static_cast<uint32_t>(cb2[tid & 3u]) |
                        (static_cast<uint32_t>(cb2[(tid >> 2) & 3u]) << 16);
    }
    cb4_smem[tid] = static_cast<uint32_t>(cb4[tid & 15u]) |
                    (static_cast<uint32_t>(cb4[(tid >> 4) & 15u]) << 16);
    __syncthreads();
}

__device__ __forceinline__ float hi2_gemv_row_m1(
    const uint4* __restrict__ x_v4,
    const Hix2Hi2ExpertDesc* __restrict__ desc,
    uint32_t row,
    const uint32_t* lds_cb) {
    const float rscale = h_bits2f(reinterpret_cast<const uint16_t*>(desc->row_scale_va)[row]);

    float acc = 0.0f;
    if (row < desc->c3) {
        const uint32_t r3 = row;
        const uint32_t ng = desc->k_pad >> 5;
        const uint32_t c3 = desc->c3;
        const uint32_t* w3 = reinterpret_cast<const uint32_t*>(desc->w_i3_va);
        const uint32_t pos_lo = desc->cb3_pack[0];
        const uint32_t pos_hi = desc->cb3_pack[1];
        const uint32_t neg_lo = desc->cb3_pack[2];
        const uint32_t neg_hi = desc->cb3_pack[3];
        const bool sym = (neg_lo == pos_lo) && (neg_hi == (pos_hi ^ 0x80808080u));

        if (sym) {
            #pragma nounroll
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 0u) * c3 + r3);
                const uint32_t w1 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 1u) * c3 + r3);
                const uint32_t s32 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 2u) * c3 + r3);
                acc = dot4_i3_perm_sym(w0, s32, x_v4[g * 4u + 0u], pos_lo, pos_hi, acc);
                acc = dot4_i3_perm_sym(w0 >> 16, s32 >> 8, x_v4[g * 4u + 1u], pos_lo, pos_hi, acc);
                acc = dot4_i3_perm_sym(w1, s32 >> 16, x_v4[g * 4u + 2u], pos_lo, pos_hi, acc);
                acc = dot4_i3_perm_sym(w1 >> 16, s32 >> 24, x_v4[g * 4u + 3u], pos_lo, pos_hi, acc);
            }
        } else {
            #pragma nounroll
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 0u) * c3 + r3);
                const uint32_t w1 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 1u) * c3 + r3);
                const uint32_t s32 = __builtin_nontemporal_load(w3 + static_cast<uint64_t>(g * 3u + 2u) * c3 + r3);
                acc = dot4_i3_perm(w0, s32, x_v4[g * 4u + 0u], pos_lo, pos_hi, neg_lo, neg_hi, acc);
                acc = dot4_i3_perm(w0 >> 16, s32 >> 8, x_v4[g * 4u + 1u], pos_lo, pos_hi, neg_lo, neg_hi, acc);
                acc = dot4_i3_perm(w1, s32 >> 16, x_v4[g * 4u + 2u], pos_lo, pos_hi, neg_lo, neg_hi, acc);
                acc = dot4_i3_perm(w1 >> 16, s32 >> 24, x_v4[g * 4u + 3u], pos_lo, pos_hi, neg_lo, neg_hi, acc);
            }
        }
    } else if (row < desc->c3 + desc->c4) {
        const uint32_t r4 = row - desc->c3;
        const uint32_t nw = desc->k_pad >> 3;
        const uint32_t c4 = desc->c4;
        const uint32_t* w4 = reinterpret_cast<const uint32_t*>(desc->w_i4_va);
        #pragma nounroll
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w4 + static_cast<uint64_t>(wi) * c4 + r4);
            const uint4 xv = x_v4[wi];
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[w & 0xFFu]), as_v2h(xv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 8) & 0xFFu]), as_v2h(xv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 16) & 0xFFu]), as_v2h(xv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[w >> 24]), as_v2h(xv.w), acc, false);
        }
    } else {
        const uint32_t r2 = row - desc->c3 - desc->c4;
        const uint32_t nw = desc->k_pad >> 4;
        const uint32_t c2 = desc->c2;
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(desc->w_i2_va);
        #pragma nounroll
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w2 + static_cast<uint64_t>(wi) * c2 + r2);
            const uint4 xa = x_v4[wi * 2u + 0u];
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[w & 0xFu]), as_v2h(xa.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 4) & 0xFu]), as_v2h(xa.y), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 8) & 0xFu]), as_v2h(xa.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 12) & 0xFu]), as_v2h(xa.w), acc, false);
            const uint4 xb = x_v4[wi * 2u + 1u];
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 16) & 0xFu]), as_v2h(xb.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 20) & 0xFu]), as_v2h(xb.y), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[(w >> 24) & 0xFu]), as_v2h(xb.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_cb[w >> 28]), as_v2h(xb.w), acc, false);
        }
    }
    return acc * rscale;
}

template <bool IsFp16, typename SmemAttn>
__device__ __forceinline__ void stage_c2_task_loop(
    uint64_t state_va,
    SmemAttn& attn_smem,
    uint32_t wave,
    uint32_t lane,
    uint32_t global_wave,
    uint32_t total_waves) {
    const uint32_t num_splits = attn_smem.num_splits;
    const uint32_t total_splits = attn_smem.total_splits;

    #pragma nounroll
    for (uint32_t task = global_wave; task < total_splits; task += total_waves) {
        const uint32_t win = attn_smem.win;
        const uint32_t lo_tok = attn_smem.lo_tok;
        const uint32_t base_lo = attn_smem.base_lo;
        const uint32_t seq_pos = attn_smem.seq_pos;
        const uint32_t groups = attn_smem.groups;
        uint32_t q_h = 0u, s_idx = task;
        while (s_idx >= num_splits) { s_idx -= num_splits; ++q_h; }
        uint32_t kv_h = 0u, rem_q = q_h;
        while (rem_q >= groups) { rem_q -= groups; ++kv_h; }
        const uint32_t chunk_lo = base_lo + (s_idx << 8u);
        const uint32_t chunk_hi = chunk_lo + HIX2_SPLIT_KV;
        const uint32_t p_lo = (lo_tok > chunk_lo) ? lo_tok : chunk_lo;
        const uint32_t p_hi = ((seq_pos + 1u) < chunk_hi) ? (seq_pos + 1u) : chunk_hi;
        const uint64_t split_slot_init = static_cast<uint64_t>(q_h) * num_splits + s_idx;

        if (p_lo >= p_hi) {
            const Hix2MegaState* __restrict__ st0 = uniform_st(state_va);
            if (lane == 0u) {
                reinterpret_cast<float*>(st0->split_m_va)[split_slot_init] = -1.0e30f;
                reinterpret_cast<float*>(st0->split_l_va)[split_slot_init] = 0.0f;
            }
            float* so = reinterpret_cast<float*>(st0->split_o_va) + split_slot_init * kHeadDim + lane * 4u;
            so[0] = 0.0f; so[1] = 0.0f; so[2] = 0.0f; so[3] = 0.0f;
            continue;
        }
        if (lane == 0u) {
            attn_smem.split_slot[wave] = split_slot_init;
        }

        float qf0, qf1, qf2, qf3;
        uint32_t rel_extent = 0u;
        uint32_t nkv = 0u;
        {
            const Hix2MegaState* __restrict__ st_q = uniform_st(state_va);
            const Hix2LayerDesc* lay = reinterpret_cast<const Hix2LayerDesc*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.lay)));
            const float tau = attn_smem.tau;
            rel_extent = st_q->rel_extent;
            nkv = st_q->num_kv_heads;
            const uint64_t q_off = static_cast<uint64_t>(q_h) * kHeadDim + lane * 4u;
            const uint16_t* qr = reinterpret_cast<const uint16_t*>(st_q->q_raw_va) + q_off;
            const float* qs = reinterpret_cast<const float*>(lay->q_scale_va) + q_off;
            qf0 = h_bits2f(qr[0]) * qs[0];
            qf1 = h_bits2f(qr[1]) * qs[1];
            qf2 = h_bits2f(qr[2]) * qs[2];
            qf3 = h_bits2f(qr[3]) * qs[3];
            const float qm = fminf(1.0f, st_q->qk_clip / (sqrtf(wave_sum(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3)) + 1.0e-6f));
            qf0 = round_f16_f(qf0 * qm); if (win == 0u) qf0 = round_f16_f(qf0 * tau);
            qf1 = round_f16_f(qf1 * qm); if (win == 0u) qf1 = round_f16_f(qf1 * tau);
            qf2 = round_f16_f(qf2 * qm); if (win == 0u) qf2 = round_f16_f(qf2 * tau);
            qf3 = round_f16_f(qf3 * qm); if (win == 0u) qf3 = round_f16_f(qf3 * tau);

            const uint64_t r_off = static_cast<uint64_t>(q_h) * kDRel;
            const float rv = (lane < kDRel)
                ? (h_bits2f(reinterpret_cast<const uint16_t*>(st_q->rel_raw_va)[r_off + lane]) *
                   reinterpret_cast<const float*>(lay->rel_scale_va)[r_off + lane])
                : 0.0f;
            const float rm = fminf(1.0f, st_q->rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
            float rv_n = (lane < kDRel) ? round_f16_f(rv * rm) : 0.0f;
            if (win == 0u && lane < kDRel) rv_n = round_f16_f(rv_n * tau);
            const float rv_hi = shfl_xor_f32<1>(rv_n);
            if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
                attn_smem.rel_lds[wave][lane >> 1] = pack_h2_bits(rv_n, rv_hi);
            }
        }

        uint32_t q_p0 = 0u, q_p1 = 0u;
        float q_sc_g = 0.0f, q_fsum_g = 0.0f;
        int32_t q_i8x4 = 0;
        if constexpr (IsFp16) {
            q_p0 = pack_h2_bits(qf0, qf1);
            q_p1 = pack_h2_bits(qf2, qf3);
        } else {
            float amax = fmaxf(fmaxf(fabsf(qf0), fabsf(qf1)), fmaxf(fabsf(qf2), fabsf(qf3)));
            q_fsum_g = qf0 + qf1 + qf2 + qf3;
            amax = fmaxf(amax, shfl_xor_f32<4>(amax)); q_fsum_g += shfl_xor_f32<4>(q_fsum_g);
            amax = fmaxf(amax, shfl_xor_f32<2>(amax)); q_fsum_g += shfl_xor_f32<2>(q_fsum_g);
            amax = fmaxf(amax, shfl_xor_f32<1>(amax)); q_fsum_g += shfl_xor_f32<1>(q_fsum_g);
            q_sc_g = amax * (1.0f / 127.0f);
            const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            auto q1 = [q_inv](float x) -> uint32_t {
                int q = static_cast<int>(rintf(x * q_inv));
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            };
            q_i8x4 = static_cast<int32_t>(q1(qf0) | (q1(qf1) << 8) | (q1(qf2) << 16) | (q1(qf3) << 24));
        }

        const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.blk_tbl)));
        const uint8_t* kv_pool = reinterpret_cast<const uint8_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.kv_pool)));
        const uint32_t* rel_proj_u32 = reinterpret_cast<const uint32_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.rel_proj_u32)));

        float m_max = -1.0e30f;
        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        const uint32_t g_idx = lane >> 3;
        const uint32_t sub_lane = lane & 7u;

        #pragma nounroll
        for (uint32_t p = p_lo; p < p_hi; ++p) {
            const uint32_t eff_p = (win > 0u) ? (p & (win - 1u)) : p;
            const uint32_t phys_blk = blk_tbl[eff_p >> 4u];
            const uint32_t slot = eff_p & 15u;
            const uint64_t k_head_slot = ((static_cast<uint64_t>(phys_blk) * HIX2_KV_BLOCK_SIZE + slot) * nkv + kv_h) * 2u;

            float dot_qk;
            if constexpr (IsFp16) {
                const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + k_head_slot * kHeadDim);
                float dp = __builtin_amdgcn_fdot2(as_v2h(q_p0), as_v2h(k_u32[lane * 2u + 0u]), 0.0f, false);
                dp = __builtin_amdgcn_fdot2(as_v2h(q_p1), as_v2h(k_u32[lane * 2u + 1u]), dp, false);
                dot_qk = wave_sum(dp);
            } else {
                const uint8_t* k_rec = kv_pool + k_head_slot * kRecBytesI8;
                const int32_t k_i8x4 = reinterpret_cast<const int32_t*>(k_rec)[lane];
                const uint32_t k_meta = *reinterpret_cast<const uint32_t*>(k_rec + kHeadDim + g_idx * 4u);
                float k_sc, k_zp;
                unpack_h2_word(k_meta, k_sc, k_zp);
                int g_dot = sdot4_i8(q_i8x4, k_i8x4, 0);
                g_dot += shfl_xor_i32<4>(g_dot);
                g_dot += shfl_xor_i32<2>(g_dot);
                g_dot += shfl_xor_i32<1>(g_dot);
                const float gv = (sub_lane == 0u) ? ((q_sc_g * k_sc) * static_cast<float>(g_dot) + k_zp * q_fsum_g) : 0.0f;
                dot_qk = wave_sum(gv);
            }

            float score = dot_qk * kAttnScale128;
            const uint32_t dist = seq_pos - p;
            if (dist < rel_extent) {
                float rb = 0.0f;
                if (lane < (kDRel >> 1)) {
                    rb = __builtin_amdgcn_fdot2(
                        as_v2h(attn_smem.rel_lds[wave][lane]),
                        as_v2h(rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane]),
                        0.0f,
                        false);
                }
                rb += shfl_xor_f32<1>(rb);
                rb += shfl_xor_f32<2>(rb);
                rb += shfl_xor_f32<4>(rb);
                score += __shfl(rb, 0, kWave);
            }

            const float new_m = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            const float pv = expf(score - new_m);
            l_sum = l_sum * alpha + pv;

            if constexpr (IsFp16) {
                const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + (k_head_slot + 1u) * kHeadDim);
                const uint32_t vp0 = v_u32[lane * 2u + 0u];
                const uint32_t vp1 = v_u32[lane * 2u + 1u];
                o0 = o0 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 & 0xFFFFu));
                o1 = o1 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 >> 16));
                o2 = o2 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 & 0xFFFFu));
                o3 = o3 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 >> 16));
            } else {
                const uint8_t* v_rec = kv_pool + (k_head_slot + 1u) * kRecBytesI8;
                const uint32_t v_i8x4 = reinterpret_cast<const uint32_t*>(v_rec)[lane];
                const uint32_t v_meta = *reinterpret_cast<const uint32_t*>(v_rec + kHeadDim + g_idx * 4u);
                float v_sc, v_zp;
                unpack_h2_word(v_meta, v_sc, v_zp);
                o0 = o0 * alpha + pv * (static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp);
                o1 = o1 * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp);
                o2 = o2 * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp);
                o3 = o3 * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp);
            }
            m_max = new_m;
        }

        const Hix2MegaState* __restrict__ st_out = uniform_st(state_va);
        const uint64_t split_slot = attn_smem.split_slot[wave];
        if (lane == 0u) {
            reinterpret_cast<float*>(st_out->split_m_va)[split_slot] = m_max;
            reinterpret_cast<float*>(st_out->split_l_va)[split_slot] = l_sum;
        }
        float* so = reinterpret_cast<float*>(st_out->split_o_va) + split_slot * kHeadDim + lane * 4u;
        so[0] = o0; so[1] = o1; so[2] = o2; so[3] = o3;
    }
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(16, 16)))
void hix2_decode_megakernel(uint64_t state_va) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ union {
        struct {
            float lds2[kMegaWaves];
            float lds_inv[16];
            float lds_w[64];
            float lds_sq[4];
        } ar;
        struct {
            float lds_sq[4];
            float val[128];
        } kv;
        struct {
            uint32_t rel_lds[kMegaWaves][8];
            uint64_t split_slot[kMegaWaves];
            const Hix2VisitDesc* vis;
            const Hix2LayerDesc* lay;
            const uint32_t* blk_tbl;
            const uint8_t* kv_pool;
            const uint32_t* rel_proj_u32;
            uint32_t seq_pos;
            uint32_t kv_mode;
            uint32_t win;
            uint32_t lo_tok;
            uint32_t base_lo;
            uint32_t num_splits;
            uint32_t total_splits;
            uint32_t groups;
            float tau;
        } attn;
        struct {
            uint32_t cb4[256];
            uint32_t cb2[16];
        } hi2;
        struct {
            float val[kMegaWaves];
            uint32_t idx[kMegaWaves];
        } lm;
    } smem;

    __shared__ struct {
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint32_t step_gen;
        uint32_t n_blocks;
        uint32_t n_pre;
        uint32_t n_prev;
        uint32_t num_visits;
        uint32_t pad;
    } s_loop;

    const uint32_t total_waves = HIX2_MEGA_CTAS * kMegaWaves;

#define MEGA_PHASE_CTA_TID \
    const uint32_t cta = static_cast<uint32_t>(blockIdx.x); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define MEGA_PHASE_WAVES \
    MEGA_PHASE_CTA_TID; \
    const uint32_t wave = tid >> 5; \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = cta * kMegaWaves + wave

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.step_gen = 0u;
        s_loop.n_blocks = 0u;
        s_loop.n_pre = 0u;
        s_loop.n_prev = 0u;
        s_loop.num_visits = HIX2_NUM_VISITS;
        s_loop.pad = 0u;
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (static_cast<uint32_t>(blockIdx.x) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(uniform_st(state_va)->step_pkt_va);
            const uint64_t cur_seen = s_loop.seen_seq;
            do {
                const uint64_t next_seq = __atomic_load_n(const_cast<uint64_t*>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                if (next_seq > cur_seen) break;
#if defined(HIX2_RDNA2)
                __builtin_amdgcn_s_sleep(1);
#endif
            } while (true);
            s_loop.t0_clk = gpu_wall_clock64();
        }
        mega_grid_sync(state_va, &s_loop.step_gen);

        uint32_t step_num_visits = HIX2_NUM_VISITS;
        {
            MEGA_PHASE_CTA_TID;
            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
            if (tid == 0u) {
                const uint32_t cmd = __atomic_load_n(const_cast<uint32_t*>(&pkt->cmd), __ATOMIC_ACQUIRE);
                s_loop.pad = cmd;
                if (cmd != HIX2_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __atomic_load_n(const_cast<uint64_t*>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                    const uint32_t pv = pkt->num_visits;
                    s_loop.num_visits = (pv != 0u) ? pv : HIX2_NUM_VISITS;
                    s_loop.n_blocks = 0u;
                    s_loop.n_pre = 0u;
                    s_loop.n_prev = 0u;
                }
            }
            __syncthreads();
#if defined(HIX2_RDNA2)
            const uint32_t u_cmd = __builtin_amdgcn_readfirstlane(s_loop.pad);
            step_num_visits = __builtin_amdgcn_readfirstlane(s_loop.num_visits);
#else
            const uint32_t u_cmd = s_loop.pad;
            step_num_visits = s_loop.num_visits;
#endif
            if (u_cmd == HIX2_STEP_CMD_SHUTDOWN) {
                break;
            }

            // 0. Embedding + embed_norm -> hidden_va
            if (cta == 0u) {
                const uint32_t H = st->hidden_size;
                const uint16_t* emb_row = reinterpret_cast<const uint16_t*>(st->embed_table_va) + static_cast<uint64_t>(pkt->token_id) * H;
                const float* ew = reinterpret_cast<const float*>(st->embed_norm_w_va);
                float* hid = reinterpret_cast<float*>(st->hidden_va);
                float sq = 0.0f;
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    const float x = h_bits2f(emb_row[h]);
                    sq += x * x;
                }
                const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    hid[h] = h_bits2f(emb_row[h]) * inv * ew[h];
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        #pragma nounroll
        for (uint32_t v = 0u; v < step_num_visits; ++v) {
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const uint32_t H = st->hidden_size;

                if (v == st->loop_start) {
                    if (tid == 0u) s_loop.n_pre = s_loop.n_blocks;
                    const uint32_t gidx = cta * kMegaThreads + tid;
                    if (gidx < H) {
                        reinterpret_cast<float*>(st->pre_hidden_va)[gidx] = reinterpret_cast<const float*>(st->hidden_va)[gidx];
                    }
                    __syncthreads();
                }

                if (vis->has_msgs != 0u && vis->layer_idx == st->loop_start) {
                    const uint32_t n_pre_cur = s_loop.n_pre;
                    const uint32_t n_blocks_cur = s_loop.n_blocks;
                    const uint32_t n_prev_cur = (n_blocks_cur > (n_pre_cur + 1u)) ? (n_blocks_cur - n_pre_cur - 1u) : 0u;
                    const uint32_t gidx = cta * kMegaThreads + tid;
                    if (gidx < H) {
                        const float* hid_in = reinterpret_cast<const float*>(st->hidden_va);
                        float* prev_h = reinterpret_cast<float*>(st->prev_hidden_va);
                        const float* pre_h = reinterpret_cast<const float*>(st->pre_hidden_va);
                        prev_h[gidx] = hid_in[gidx];
                        for (uint32_t b = 0u; b < n_prev_cur; ++b) {
                            const float* src_blk = reinterpret_cast<const float*>(st->block_states_va) + static_cast<uint64_t>(n_pre_cur + 1u + b) * H;
                            float* dst_blk = reinterpret_cast<float*>(st->prev_blocks_va) + static_cast<uint64_t>(b) * H;
                            dst_blk[gidx] = src_blk[gidx];
                        }
                        reinterpret_cast<float*>(st->hidden_va)[gidx] = pre_h[gidx];
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        s_loop.n_prev = n_prev_cur;
                        s_loop.n_blocks = n_pre_cur;
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                if (pkt->capture_taps != 0u && vis->tap_slot != HIX2_TAP_NONE && pkt->taps_bf16_va != 0ull) {
                    const uint32_t gidx = cta * kMegaThreads + tid;
                    if (gidx < H) {
                        const float hv = reinterpret_cast<const float*>(st->hidden_va)[gidx];
                        store_slc_u16(&reinterpret_cast<uint16_t*>(pkt->taps_bf16_va)[static_cast<uint64_t>(vis->tap_slot) * H + gidx], f2bf16_rtne_bits(hv));
                    }
                }

                if (vis->has_msgs != 0u) {
                    if (cta == 0u) {
                        compute_attn_res_cta0(
                            reinterpret_cast<const float*>(st->prev_blocks_va),
                            s_loop.n_prev,
                            reinterpret_cast<const float*>(st->prev_hidden_va),
                            reinterpret_cast<const float*>(vis->msg_query_va),
                            nullptr,
                            reinterpret_cast<float*>(st->messages_va),
                            nullptr,
                            4u,
                            H,
                            st->rms_eps,
                            smem.ar.lds2,
                            smem.ar.lds_inv,
                            smem.ar.lds_w);
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }
            }

            // Stage A: Attention Input -> hq, hk, hv
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t g_ar = (lay->is_sliding != 0u) ? 1u : 3u;

                if (vis->layer_idx == 0u) {
                    if (cta == 0u) {
                        const float* hid = reinterpret_cast<const float*>(st->hidden_va);
                        const float* nw = reinterpret_cast<const float*>(lay->attn_norm_w_va);
                        uint16_t* hq = reinterpret_cast<uint16_t*>(st->hq_va);
                        uint16_t* hk = reinterpret_cast<uint16_t*>(st->hk_va);
                        uint16_t* hv = reinterpret_cast<uint16_t*>(st->hv_va);
                        float sq = 0.0f;
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            const float x = hid[h];
                            sq += x * x;
                        }
                        const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            const uint16_t yh = f2h_bits(hid[h] * inv * nw[h]);
                            hq[h] = yh; hk[h] = yh; hv[h] = yh;
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                } else {
                    if (cta == 0u) {
                        compute_attn_res_cta0(
                            reinterpret_cast<const float*>(st->block_states_va),
                            s_loop.n_blocks,
                            reinterpret_cast<const float*>(st->hidden_va),
                            reinterpret_cast<const float*>(lay->attn_ar_q_va),
                            (vis->has_msgs == 0u) ? reinterpret_cast<const float*>(lay->attn_norm_w_va) : nullptr,
                            reinterpret_cast<float*>(st->ar_qkv_va),
                            (vis->has_msgs == 0u) ? reinterpret_cast<uint16_t*>(st->hq_va) : nullptr,
                            g_ar,
                            H,
                            st->rms_eps,
                            smem.ar.lds2,
                            smem.ar.lds_inv,
                            smem.ar.lds_w);
                        if (vis->has_msgs == 0u) {
                            const uint16_t* src_qkv = reinterpret_cast<const uint16_t*>(st->hq_va);
                            uint16_t* dst_k = reinterpret_cast<uint16_t*>(st->hk_va);
                            uint16_t* dst_v = reinterpret_cast<uint16_t*>(st->hv_va);
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                dst_k[h] = (g_ar == 3u) ? src_qkv[H + h] : src_qkv[h];
                                dst_v[h] = (g_ar == 3u) ? src_qkv[2u * H + h] : src_qkv[h];
                            }
                        }
                    }
                    if (vis->has_msgs != 0u) {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        const Hix2MegaState* __restrict__ st2 = uniform_st(state_va);
                        const Hix2VisitDesc* vis2 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                        const Hix2LayerDesc* lay2 = uniform_lay(st2, vis2);

                        if (cta < 3u) {
                            const uint32_t s = cta;
                            const uint32_t x_slot = (lay2->is_sliding != 0u) ? 0u : s;
                            const float* x_s = reinterpret_cast<const float*>(st2->ar_qkv_va) + static_cast<uint64_t>(x_slot) * H;
                            const float* m_s = reinterpret_cast<const float*>(st2->messages_va) + static_cast<uint64_t>(s) * H;
                            float sq_h = 0.0f, sq_m = 0.0f;
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                sq_h += x_s[h] * x_s[h];
                                sq_m += m_s[h] * m_s[h];
                            }
                            const float inv_h = rsqrtf(cta64_sum(sq_h, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                            const float inv_m = rsqrtf(cta64_sum(sq_m, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                            uint16_t* cat = reinterpret_cast<uint16_t*>(st2->gated_va) + static_cast<uint64_t>(s) * (2u * H);
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                cat[h] = f2h_bits(x_s[h] * inv_h);
                                cat[H + h] = f2h_bits(m_s[h] * inv_m);
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (global_wave < 3u * st2->gate_rank) {
                            uint32_t s = 0u, gr = global_wave;
                            while (gr >= st2->gate_rank) { gr -= st2->gate_rank; ++s; }
                            const uint32_t n_v4 = (2u * H) >> 3;
                            const uint4* cat_v4 = reinterpret_cast<const uint4*>(
                                reinterpret_cast<const uint16_t*>(st2->gated_va) + static_cast<uint64_t>(s) * (2u * H));
                            const uint64_t wd_base = lay2->qkv_msg_wd_va + static_cast<uint64_t>(s) * st2->gate_rank * (2u * H) * sizeof(uint16_t);
                            const uint4* w_v4 = reinterpret_cast<const uint4*>(wd_base) + static_cast<uint64_t>(gr) * n_v4;
                            const float acc = dot_f16_v4_slc(cat_v4, w_v4, n_v4, lane);
                            if (lane == 0u) {
                                reinterpret_cast<float*>(st2->msg_glow_va)[static_cast<uint64_t>(s) * st2->gate_rank + gr] = acc;
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (cta < 3u) {
                            const uint32_t s = cta;
                            const uint32_t x_slot = (lay2->is_sliding != 0u) ? 0u : s;
                            const float* x_s = reinterpret_cast<const float*>(st2->ar_qkv_va) + static_cast<uint64_t>(x_slot) * H;
                            const float* m_s = reinterpret_cast<const float*>(st2->messages_va) + static_cast<uint64_t>(s) * H;
                            const float* gl = reinterpret_cast<const float*>(st2->msg_glow_va) + static_cast<uint64_t>(s) * st2->gate_rank;
                            const float* wf = reinterpret_cast<const float*>(lay2->qkv_msg_wf_va + static_cast<uint64_t>(s) * H * st2->gate_rank * sizeof(float));
                            const float* wg = reinterpret_cast<const float*>(lay2->qkv_msg_wg_va + static_cast<uint64_t>(s) * H * st2->gate_rank * sizeof(float));
                            const float* nw = reinterpret_cast<const float*>(lay2->attn_norm_w_va) + static_cast<uint64_t>(x_slot) * H;
                            float* gated = reinterpret_cast<float*>(st2->gated_va) + static_cast<uint64_t>(s) * H;
                            float sq_g = 0.0f;
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                float df = 0.0f, dm = 0.0f;
                                const uint64_t woff = static_cast<uint64_t>(h) * st2->gate_rank;
                                for (uint32_t r = 0u; r < st2->gate_rank; ++r) {
                                    const float g = gl[r];
                                    df += wf[woff + r] * g;
                                    dm += wg[woff + r] * g;
                                }
                                const float gv = (1.0f - tanhf(df)) * x_s[h] + tanhf(dm) * m_s[h];
                                gated[h] = gv;
                                sq_g += gv * gv;
                            }
                            const float inv_g = rsqrtf(cta64_sum(sq_g, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                            uint16_t* dst16 = (s == 0u)
                                ? reinterpret_cast<uint16_t*>(st2->hq_va)
                                : ((s == 1u) ? reinterpret_cast<uint16_t*>(st2->hk_va) : reinterpret_cast<uint16_t*>(st2->hv_va));
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                dst16[h] = f2h_bits(gated[h] * inv_g * nw[h]);
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }
            }

            // Stage B: QKV + Gate + Rel + Sink + DynKV Projections
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t q_ch = st->num_heads * st->head_dim;
                const uint32_t kv_ch = st->num_kv_heads * st->head_dim;
                const uint32_t rel_ch = st->num_heads * st->d_rel;
                const uint32_t n_sink = st->num_heads;
                const uint32_t dyn_ch = (lay->is_sliding == 0u) ? (st->num_kv_heads * 4u) : 0u;
                const uint32_t tot_rows = q_ch + kv_ch + kv_ch + q_ch + rel_ch + n_sink + dyn_ch + dyn_ch;
                const uint32_t n_v4 = st->hidden_size >> 3;

                #pragma nounroll
                for (uint32_t r = global_wave; r < tot_rows; r += total_waves) {
                    uint64_t x_va = st->hq_va;
                    uint64_t w_va = lay->w_q_va;
                    uint32_t local_r = r;
                    uint64_t out_va = st->q_raw_va;
                    bool out_f32 = false;

                    if (local_r < q_ch) {
                        w_va = lay->w_q_va; out_va = st->q_raw_va;
                    } else if ((local_r -= q_ch) < kv_ch) {
                        x_va = st->hk_va; w_va = lay->w_k_va; out_va = st->k_raw_va;
                    } else if ((local_r -= kv_ch) < kv_ch) {
                        x_va = st->hv_va; w_va = lay->w_v_va; out_va = st->v_raw_va;
                    } else if ((local_r -= kv_ch) < q_ch) {
                        w_va = lay->w_gate_va; out_va = st->gate_raw_va;
                    } else if ((local_r -= q_ch) < rel_ch) {
                        w_va = lay->w_rel_va; out_va = st->rel_raw_va;
                    } else if ((local_r -= rel_ch) < n_sink) {
                        w_va = lay->w_sink_va; out_va = st->sinks_va; out_f32 = true;
                    } else if ((local_r -= n_sink) < dyn_ch) {
                        x_va = st->hk_va; w_va = lay->w_dyn_k_va; out_va = st->dyn_k_va; out_f32 = true;
                    } else {
                        local_r -= dyn_ch;
                        x_va = st->hv_va; w_va = lay->w_dyn_v_va; out_va = st->dyn_v_va; out_f32 = true;
                    }

                    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_va);
                    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_va) + static_cast<uint64_t>(local_r) * n_v4;
                    const float acc = dot_f16_v4_slc(x_v4, w_v4, n_v4, lane);
                    if (lane == 0u) {
                        if (out_f32) reinterpret_cast<float*>(out_va)[local_r] = acc;
                        else reinterpret_cast<uint16_t*>(out_va)[local_r] = f2h_bits(acc);
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C1: Paged KV Prep (LDS-staged so sconv & INT8 pack never overlap VGPRs)
            {
                const uint32_t nkv = uniform_st(state_va)->num_kv_heads;
                const uint32_t D = uniform_st(state_va)->head_dim;
                if (static_cast<uint32_t>(blockIdx.x) < nkv) {
                    #pragma nounroll
                    for (uint32_t side = 0u; side < 2u; ++side) {
                        float mul = 1.0f;
                        {
                            MEGA_PHASE_WAVES;
                            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                            const uint32_t seq_pos = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va)->seq_pos;
                            const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                            const Hix2LayerDesc* lay = uniform_lay(st, vis);
                            const uint32_t channels = nkv * D;
                            const uint32_t is_dyn = (lay->is_sliding == 0u) ? 1u : 0u;
                            const uint16_t* raw_ptr = reinterpret_cast<const uint16_t*>((side == 0u) ? st->k_raw_va : st->v_raw_va);
                            float* st_ptr = reinterpret_cast<float*>((side == 0u) ? vis->k_state_va : vis->v_state_va);
                            const float* w_ptr = reinterpret_cast<const float*>((side == 0u) ? lay->k_conv_w_va : lay->v_conv_w_va);
                            const float* dyn_ptr = reinterpret_cast<const float*>((side == 0u) ? st->dyn_k_va : st->dyn_v_va);

                            if (tid < D) {
                                const uint32_t d = tid;
                                const uint32_t ch = cta * D + d;
                                const float h1 = (seq_pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
                                const float h2 = (seq_pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
                                const float h3 = (seq_pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
                                const float x0 = h_bits2f(raw_ptr[ch]);

                                float val;
                                if (is_dyn == 0u) {
                                    val = (x0 * w_ptr[ch * 4u + 3u] + h1 * w_ptr[ch * 4u + 2u] +
                                           h2 * w_ptr[ch * 4u + 1u] + h3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
                                } else {
                                    const uint32_t d_off = cta * 4u;
                                    val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                                           h1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                                           h2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                                           h3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
                                }
                                smem.kv.val[d] = val;
                                st_ptr[0u * channels + ch] = x0;
                                st_ptr[1u * channels + ch] = h1;
                                st_ptr[2u * channels + ch] = h2;
                                const float ws = wave_sum(val * val);
                                if (lane == 0u) smem.kv.lds_sq[wave] = ws;
                            }
                            __syncthreads();
                            const float tot_sq = smem.kv.lds_sq[0] + smem.kv.lds_sq[1] + smem.kv.lds_sq[2] + smem.kv.lds_sq[3];
                            mul = (side == 0u)
                                ? fminf(1.0f, st->qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
                                : rsqrtf(tot_sq / static_cast<float>(D) + st->rms_eps);
                        }
                        {
                            MEGA_PHASE_WAVES;
                            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                            const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                            const uint32_t seq_pos = pkt->seq_pos;
                            const uint32_t kv_mode = pkt->kv_mode;
                            const uint32_t eff_pos = (vis->window > 0u) ? (seq_pos & (vis->window - 1u)) : seq_pos;
                            const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(vis->block_table_va);
                            const uint32_t phys_blk = blk_tbl[eff_pos >> 4u];
                            const uint32_t slot = eff_pos & 15u;
                            const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * HIX2_KV_BLOCK_SIZE + slot) * nkv + cta) * 2u + side;
                            uint8_t* kv_pool = reinterpret_cast<uint8_t*>(vis->kv_pool_va);
                            const uint32_t rec_bytes_i8 = D + 4u * (D >> 5);

                            if (tid < D) {
                                const uint32_t d = tid;
                                const float norm_val = smem.kv.val[d] * mul;
                                if (kv_mode == HIX2_KV_MODE_FP16) {
                                    reinterpret_cast<uint16_t*>(kv_pool)[head_slot * D + d] = f2h_bits(norm_val);
                                } else {
                                    const uint32_t grp = wave;
                                    float lo = norm_val, hi = norm_val;
                                    lo = fminf(lo, shfl_xor_f32<16>(lo)); hi = fmaxf(hi, shfl_xor_f32<16>(hi));
                                    lo = fminf(lo, shfl_xor_f32<8>(lo));  hi = fmaxf(hi, shfl_xor_f32<8>(hi));
                                    lo = fminf(lo, shfl_xor_f32<4>(lo));  hi = fmaxf(hi, shfl_xor_f32<4>(hi));
                                    lo = fminf(lo, shfl_xor_f32<2>(lo));  hi = fmaxf(hi, shfl_xor_f32<2>(hi));
                                    lo = fminf(lo, shfl_xor_f32<1>(lo));  hi = fmaxf(hi, shfl_xor_f32<1>(hi));
                                    const float zero = 0.5f * (lo + hi);
                                    const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
                                    const uint32_t meta_word = pack_h2_bits(scale, zero);
                                    float s_q, z_q;
                                    unpack_h2_word(meta_word, s_q, z_q);
                                    int qi = static_cast<int>(rintf((norm_val - z_q) / s_q));
                                    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
                                    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
                                    const uint32_t bl = (lane & 7u) * 4u;
                                    const uint32_t packed4 =
                                        __shfl(qb, static_cast<int>(bl + 0u), kWave) |
                                        (__shfl(qb, static_cast<int>(bl + 1u), kWave) << 8) |
                                        (__shfl(qb, static_cast<int>(bl + 2u), kWave) << 16) |
                                        (__shfl(qb, static_cast<int>(bl + 3u), kWave) << 24);
                                    uint8_t* rec = kv_pool + head_slot * rec_bytes_i8;
                                    if (lane < 8u) reinterpret_cast<uint32_t*>(rec + grp * 32u)[lane] = packed4;
                                    if (lane == 0u) *reinterpret_cast<uint32_t*>(rec + D + grp * 4u) = meta_word;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C2: Split-KV Attention (FP16 and INT8 split cleanly into separate loops)
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                if (tid == 0u) {
                    volatile Hix2StepPacket* pkt0 = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                    const Hix2VisitDesc* vis0 = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    const Hix2LayerDesc* lay0 = &reinterpret_cast<const Hix2LayerDesc*>(st->layers_va)[vis0->layer_idx];
                    const uint32_t seq_pos0 = pkt0->seq_pos;
                    const uint32_t nh0 = st->num_heads;
                    const uint32_t nkv0 = st->num_kv_heads;
                    const uint32_t win0 = vis0->window;
                    const uint32_t lo0 = (win0 > 0u && seq_pos0 >= win0) ? (seq_pos0 - win0 + 1u) : 0u;
                    const uint32_t blo0 = (lo0 >> 8u) << 8u;
                    const uint32_t ns0 = (seq_pos0 >= blo0) ? (((seq_pos0 - blo0) >> 8u) + 1u) : 1u;
                    uint32_t grp0 = 0u, rem0 = nh0;
                    while (rem0 >= nkv0) { rem0 -= nkv0; ++grp0; }
                    smem.attn.vis = vis0;
                    smem.attn.lay = lay0;
                    smem.attn.blk_tbl = reinterpret_cast<const uint32_t*>(vis0->block_table_va);
                    smem.attn.kv_pool = reinterpret_cast<const uint8_t*>(vis0->kv_pool_va);
                    smem.attn.rel_proj_u32 = reinterpret_cast<const uint32_t*>(lay0->rel_proj_t_va);
                    smem.attn.seq_pos = seq_pos0;
                    smem.attn.kv_mode = pkt0->kv_mode;
                    smem.attn.win = win0;
                    smem.attn.lo_tok = lo0;
                    smem.attn.base_lo = blo0;
                    smem.attn.num_splits = ns0;
                    smem.attn.total_splits = nh0 * ns0;
                    smem.attn.groups = grp0;
                    smem.attn.tau = (win0 == 0u)
                        ? (1.0f + st->log_alpha * logf(fmaxf(static_cast<float>(seq_pos0 + 1u) / st->log_n_floor, 1.0f)))
                        : 1.0f;
                }
                __syncthreads();

                if (smem.attn.kv_mode == HIX2_KV_MODE_FP16) {
                    stage_c2_task_loop<true>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                } else {
                    stage_c2_task_loop<false>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C3: Split Reduce + Sink + Gate
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const uint32_t nh = st->num_heads;
                if (cta < nh) {
                    volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                    const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    const uint32_t seq_pos = pkt->seq_pos;
                    const uint32_t win = vis->window;
                    const uint32_t lo_tok = (win > 0u && seq_pos >= win) ? (seq_pos - win + 1u) : 0u;
                    const uint32_t base_lo = (lo_tok >> 8u) << 8u;
                    const uint32_t num_splits = (seq_pos >= base_lo) ? (((seq_pos - base_lo) >> 8u) + 1u) : 1u;
                    const uint32_t D = st->head_dim;
                    const uint32_t q_h = cta;
                    const float* sm_ptr = reinterpret_cast<const float*>(st->split_m_va);
                    const float* sl_ptr = reinterpret_cast<const float*>(st->split_l_va);
                    const float* so_ptr = reinterpret_cast<const float*>(st->split_o_va);
                    const float sink_val = reinterpret_cast<const float*>(st->sinks_va)[q_h];
                    const uint16_t* gate_ptr = reinterpret_cast<const uint16_t*>(st->gate_raw_va) + static_cast<uint64_t>(q_h) * D;
                    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(st->attn_out_va) + static_cast<uint64_t>(q_h) * D;

                    if (tid < D) {
                        const uint32_t d = tid;
                        float m_tot = sink_val;
                        float l_tot = 1.0f;
                        float o_tot = 0.0f;
                        for (uint32_t s = 0u; s < num_splits; ++s) {
                            const uint64_t ss = static_cast<uint64_t>(q_h) * num_splits + s;
                            const float l_s = sl_ptr[ss];
                            if (l_s <= 0.0f) continue;
                            const float m_s = sm_ptr[ss];
                            const float nm = fmaxf(m_tot, m_s);
                            const float a_tot = expf(m_tot - nm);
                            const float a_s = expf(m_s - nm);
                            l_tot = l_tot * a_tot + l_s * a_s;
                            o_tot = o_tot * a_tot + so_ptr[ss * D + d] * a_s;
                            m_tot = nm;
                        }
                        const float g = 1.0f / (1.0f + expf(-h_bits2f(gate_ptr[d])));
                        out_ptr[d] = f2h_bits((o_tot / l_tot) * g);
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D1: O_proj + Stage D2: post_attn_sconv + boundary + residual
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t q_ch = st->num_heads * st->head_dim;
                const uint32_t n_v4 = q_ch >> 3;
                const uint4* x_v4 = reinterpret_cast<const uint4*>(st->attn_out_va);
                const uint4* w_base = reinterpret_cast<const uint4*>(lay->w_o_va);
                uint16_t* o_out = reinterpret_cast<uint16_t*>(st->o_out_va);

                #pragma nounroll
                for (uint32_t r = global_wave; r < H; r += total_waves) {
                    const uint4* w_row = w_base + static_cast<uint64_t>(r) * n_v4;
                    const float acc = dot_f16_v4_slc(x_v4, w_row, n_v4, lane);
                    if (lane == 0u) o_out[r] = f2h_bits(acc);
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t seq_pos = pkt->seq_pos;
                const uint32_t H = st->hidden_size;
                const uint32_t n_blocks_cur = s_loop.n_blocks;
                const uint32_t c = cta * kMegaThreads + tid;
                if (c < H) {
                    const float x0 = h_bits2f(reinterpret_cast<const uint16_t*>(st->o_out_va)[c]);
                    float* ast = reinterpret_cast<float*>(vis->attn_state_va);
                    const float* cw = reinterpret_cast<const float*>(lay->post_attn_conv_w_va);
                    const float h1 = (seq_pos >= 1u) ? ast[0u * H + c] : 0.0f;
                    const float h2 = (seq_pos >= 2u) ? ast[1u * H + c] : 0.0f;
                    const float h3 = (seq_pos >= 3u) ? ast[2u * H + c] : 0.0f;
                    const float pa = (x0 * cw[c * 4u + 3u] + h1 * cw[c * 4u + 2u] +
                                      h2 * cw[c * 4u + 1u] + h3 * cw[c * 4u + 0u] + x0) * rsqrtf(5.0f);
                    ast[0u * H + c] = x0;
                    ast[1u * H + c] = h1;
                    ast[2u * H + c] = h2;
                    reinterpret_cast<float*>(st->post_attn_va)[c] = pa;

                    const float* hid = reinterpret_cast<const float*>(st->hidden_va);
                    float* res = reinterpret_cast<float*>(st->residual_va);
                    if (lay->is_boundary != 0u) {
                        reinterpret_cast<float*>(st->block_states_va)[static_cast<uint64_t>(n_blocks_cur) * H + c] = hid[c];
                        res[c] = pa;
                    } else {
                        res[c] = hid[c] + pa;
                    }
                }
                __syncthreads();
                if (tid == 0u && lay->is_boundary != 0u) {
                    s_loop.n_blocks = n_blocks_cur + 1u;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D3: MLP AttnRes + optional MsgGate + post_attn_norm -> ln2
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;

                if (cta == 0u) {
                    compute_attn_res_cta0(
                        reinterpret_cast<const float*>(st->block_states_va),
                        s_loop.n_blocks,
                        reinterpret_cast<const float*>(st->residual_va),
                        reinterpret_cast<const float*>(lay->mlp_ar_q_va),
                        (vis->has_msgs == 0u) ? reinterpret_cast<const float*>(lay->post_attn_norm_w_va) : nullptr,
                        reinterpret_cast<float*>(st->ar_qkv_va),
                        (vis->has_msgs == 0u) ? reinterpret_cast<uint16_t*>(st->ln2_va) : nullptr,
                        1u,
                        H,
                        st->rms_eps,
                        smem.ar.lds2,
                        smem.ar.lds_inv,
                        smem.ar.lds_w);
                }
                if (vis->has_msgs != 0u) {
                    mega_grid_sync(state_va, &s_loop.step_gen);
                    const Hix2MegaState* __restrict__ st2 = uniform_st(state_va);
                    const float* x_m = reinterpret_cast<const float*>(st2->ar_qkv_va);
                    const float* m_m = reinterpret_cast<const float*>(st2->messages_va) + static_cast<uint64_t>(3u) * H;
                    if (cta == 0u) {
                        float sq_h = 0.0f, sq_m = 0.0f;
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            sq_h += x_m[h] * x_m[h];
                            sq_m += m_m[h] * m_m[h];
                        }
                        const float inv_h = rsqrtf(cta64_sum(sq_h, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                        const float inv_m = rsqrtf(cta64_sum(sq_m, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                        uint16_t* cat = reinterpret_cast<uint16_t*>(st2->gated_va);
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            cat[h] = f2h_bits(x_m[h] * inv_h);
                            cat[H + h] = f2h_bits(m_m[h] * inv_m);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    if (global_wave < st2->gate_rank) {
                        const uint32_t n_v4 = (2u * H) >> 3;
                        const uint4* cat_v4 = reinterpret_cast<const uint4*>(st2->gated_va);
                        const Hix2VisitDesc* vis2 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                        const Hix2LayerDesc* lay2 = uniform_lay(st2, vis2);
                        const uint4* w_v4 = reinterpret_cast<const uint4*>(lay2->mlp_msg_wd_va) + static_cast<uint64_t>(global_wave) * n_v4;
                        const float acc = dot_f16_v4_slc(cat_v4, w_v4, n_v4, lane);
                        if (lane == 0u) reinterpret_cast<float*>(st2->msg_glow_va)[global_wave] = acc;
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    if (cta == 0u) {
                        const Hix2VisitDesc* vis2 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                        const Hix2LayerDesc* lay2 = uniform_lay(st2, vis2);
                        const float* gl = reinterpret_cast<const float*>(st2->msg_glow_va);
                        const float* wf = reinterpret_cast<const float*>(lay2->mlp_msg_wf_va);
                        const float* wg = reinterpret_cast<const float*>(lay2->mlp_msg_wg_va);
                        const float* nw = reinterpret_cast<const float*>(lay2->post_attn_norm_w_va);
                        float* gated = reinterpret_cast<float*>(st2->gated_va);
                        float sq_g = 0.0f;
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            float df = 0.0f, dm = 0.0f;
                            const uint64_t woff = static_cast<uint64_t>(h) * st2->gate_rank;
                            for (uint32_t r = 0u; r < st2->gate_rank; ++r) {
                                const float g = gl[r];
                                df += wf[woff + r] * g;
                                dm += wg[woff + r] * g;
                            }
                            const float gv = (1.0f - tanhf(df)) * x_m[h] + tanhf(dm) * m_m[h];
                            gated[h] = gv;
                            sq_g += gv * gv;
                        }
                        const float inv_g = rsqrtf(cta64_sum(sq_g, smem.ar.lds2) / static_cast<float>(H) + st2->rms_eps);
                        uint16_t* ln2 = reinterpret_cast<uint16_t*>(st2->ln2_va);
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            ln2[h] = f2h_bits(gated[h] * inv_g * nw[h]);
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D4: MoE Router
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t ne = st->num_experts;
                const uint16_t* ln2 = reinterpret_cast<const uint16_t*>(st->ln2_va);
                float* r_sc = reinterpret_cast<float*>(st->logits_va);
                if (global_wave < ne) {
                    const float* w_row = reinterpret_cast<const float*>(lay->w_router_va) + static_cast<uint64_t>(global_wave) * H;
                    float dot = 0.0f;
                    for (uint32_t h = lane * 4u; h < H; h += kWave * 4u) {
                        const float4 w4 = *reinterpret_cast<const float4*>(w_row + h);
                        dot += h_bits2f(ln2[h + 0u]) * w4.x;
                        dot += h_bits2f(ln2[h + 1u]) * w4.y;
                        dot += h_bits2f(ln2[h + 2u]) * w4.z;
                        dot += h_bits2f(ln2[h + 3u]) * w4.w;
                    }
                    dot = wave_sum(dot);
                    if (lane == 0u) r_sc[global_wave] = 1.0f / (1.0f + expf(-dot));
                }
                mega_grid_sync(state_va, &s_loop.step_gen);

                if (cta == 0u && tid == 0u) {
                    const float* bias = reinterpret_cast<const float*>(lay->router_bias_va);
                    uint32_t* out_ids = reinterpret_cast<uint32_t*>(st->router_ids_va);
                    float* out_wts = reinterpret_cast<float*>(st->router_wts_va);
                    float sum_w = 0.0f;
                    for (uint32_t k = 0u; k < st->top_k; ++k) {
                        float best_v = -1.0e30f;
                        uint32_t best_e = 0u;
                        for (uint32_t e = 0u; e < ne; ++e) {
                            bool used = false;
                            for (uint32_t pk = 0u; pk < k; ++pk) {
                                if (out_ids[pk] == e) { used = true; break; }
                            }
                            if (used) continue;
                            const float sc = r_sc[e] + bias[e];
                            if (sc > best_v) { best_v = sc; best_e = e; }
                        }
                        out_ids[k] = best_e;
                        out_wts[k] = r_sc[best_e];
                        sum_w += r_sc[best_e];
                    }
                    const float inv_s = st->route_scale / (sum_w + 1.0e-20f);
                    for (uint32_t k = 0u; k < st->top_k; ++k) out_wts[k] *= inv_s;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage E: All 8 Routed Experts in Parallel + Fused SwiGLU/FWHT2 (Unified 2-part loop, 4 barriers/visit)
            #pragma nounroll
            for (uint32_t moe_part = 0u; moe_part < 2u; ++moe_part) {
                {
                    MEGA_PHASE_WAVES;
                    const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                    const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    const Hix2LayerDesc* lay = uniform_lay(st, vis);
                    const uint32_t H = st->hidden_size;
                    const uint32_t inter = st->intermediate_size;
                    const uint32_t k_dim = (moe_part == 0u) ? H : inter;
                    const uint32_t top_k = st->top_k;
                    const uint32_t emod = lay->expert_mod;
                    const uint32_t n_strips = k_dim >> 7;
                    const uint32_t tot_strips = top_k * n_strips;
                    for (uint32_t task = global_wave; task < tot_strips; task += total_waves) {
                        uint32_t ek = 0u, strip = task;
                        while (strip >= n_strips) { strip -= n_strips; ++ek; }
                        uint32_t eid = reinterpret_cast<const uint32_t*>(st->router_ids_va)[ek];
                        while (eid >= emod) eid -= emod;
                        const Hix2Hi2ExpertDesc* desc = (moe_part == 0u)
                            ? &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w13_va)[eid]
                            : &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w2_va)[eid];
                        if (moe_part == 0u) {
                            fwht128_wave(
                                reinterpret_cast<const uint16_t*>(st->ln2_va),
                                reinterpret_cast<const uint16_t*>(desc->inv_col_scale_va),
                                reinterpret_cast<uint16_t*>(st->x_rot_va) + static_cast<uint64_t>(ek) * H,
                                desc->k_pad,
                                0u,
                                0u,
                                strip,
                                lane);
                        } else {
                            const uint16_t* gu = reinterpret_cast<const uint16_t*>(st->gu_va) + static_cast<uint64_t>(ek) * (2u * inter);
                            const uint16_t* ics = reinterpret_cast<const uint16_t*>(desc->inv_col_scale_va);
                            uint16_t* x_out = reinterpret_cast<uint16_t*>(st->x_rot_va) + static_cast<uint64_t>(ek) * inter;
                            const uint32_t base_c = strip * 128u + lane * 4u;
                            float a[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t c = base_c + static_cast<uint32_t>(i);
                                const float g = h_bits2f(gu[c]);
                                const float u = h_bits2f(gu[inter + c]);
                                float y = round_f16_f((tanhf(g / st->gate_cap) * st->gate_cap) *
                                                      (1.0f / (1.0f + expf(-g))) *
                                                      (tanhf(u / st->up_cap) * st->up_cap));
                                if (ics != nullptr) y *= h_bits2f(ics[c]);
                                a[i] = y * rademacher_sign(c);
                            }
                            fwht128_butterfly_store(a, x_out, base_c, lane);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                {
                    MEGA_PHASE_WAVES;
                    const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                    const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    const Hix2LayerDesc* lay = uniform_lay(st, vis);
                    const uint32_t H = st->hidden_size;
                    const uint32_t inter = st->intermediate_size;
                    const uint32_t ek = cta & 7u;
                    const uint32_t local_cta = cta >> 3;
                    const uint32_t ctas_per_exp = HIX2_MEGA_CTAS >> 3;
                    const uint32_t emod = lay->expert_mod;
                    uint32_t eid = reinterpret_cast<const uint32_t*>(st->router_ids_va)[ek];
                    while (eid >= emod) eid -= emod;
                    const Hix2Hi2ExpertDesc* desc = (moe_part == 0u)
                        ? &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w13_va)[eid]
                        : &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w2_va)[eid];

                    load_hi2_cbs_smem(desc, tid, smem.hi2.cb2, smem.hi2.cb4);

                    const uint64_t x_stride = (moe_part == 0u) ? H : inter;
                    const uint4* x_v4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(st->x_rot_va) + static_cast<uint64_t>(ek) * x_stride);
                    uint16_t* dst_out = (moe_part == 0u)
                        ? (reinterpret_cast<uint16_t*>(st->gu_va) + static_cast<uint64_t>(ek) * (2u * inter))
                        : (reinterpret_cast<uint16_t*>(st->expert_outs_va) + static_cast<uint64_t>(ek) * H);
                    const uint32_t local_tid = local_cta * kMegaThreads + tid;
                    const uint32_t local_threads = ctas_per_exp * kMegaThreads;
                    #pragma nounroll
                    for (uint32_t r = local_tid; r < desc->r_total; r += local_threads) {
                        const uint32_t* lds_ptr = (r < desc->c3 + desc->c4) ? smem.hi2.cb4 : smem.hi2.cb2;
                        const float acc = hi2_gemv_row_m1(x_v4, desc, r, lds_ptr);
                        const uint32_t phys_r = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(desc->row_id_va)[r]);
                        dst_out[phys_r] = f2h_bits(acc);
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }
            }

            // Stage E5: Weighted MoE sum + post_mlp_sconv + Residual Update
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t seq_pos = pkt->seq_pos;
                const uint32_t H = st->hidden_size;
                const uint32_t c = cta * kMegaThreads + tid;
                if (c < H) {
                    const uint16_t* eo = reinterpret_cast<const uint16_t*>(st->expert_outs_va);
                    const float* wts = reinterpret_cast<const float*>(st->router_wts_va);
                    float x0 = 0.0f;
                    for (uint32_t k = 0u; k < st->top_k; ++k) {
                        x0 += wts[k] * h_bits2f(eo[static_cast<uint64_t>(k) * H + c]);
                    }
                    float* mst = reinterpret_cast<float*>(vis->mlp_state_va);
                    const float* cw = reinterpret_cast<const float*>(lay->post_mlp_conv_w_va);
                    const float h1 = (seq_pos >= 1u) ? mst[0u * H + c] : 0.0f;
                    const float h2 = (seq_pos >= 2u) ? mst[1u * H + c] : 0.0f;
                    const float h3 = (seq_pos >= 3u) ? mst[2u * H + c] : 0.0f;
                    const float pm = (x0 * cw[c * 4u + 3u] + h1 * cw[c * 4u + 2u] +
                                      h2 * cw[c * 4u + 1u] + h3 * cw[c * 4u + 0u] + x0) * rsqrtf(5.0f);
                    mst[0u * H + c] = x0;
                    mst[1u * H + c] = h1;
                    mst[2u * H + c] = h2;
                    reinterpret_cast<float*>(st->hidden_va)[c] = reinterpret_cast<const float*>(st->residual_va)[c] + pm;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }
        } // end visits loop

        // 2. Final AttnRes + RMSNorm -> hq (FP16) and BF16 tap3
        {
            MEGA_PHASE_CTA_TID;
            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
            const uint32_t H = st->hidden_size;
            if (cta == 0u) {
                compute_attn_res_cta0(
                    reinterpret_cast<const float*>(st->block_states_va),
                    s_loop.n_blocks,
                    reinterpret_cast<const float*>(st->hidden_va),
                    reinterpret_cast<const float*>(st->final_ar_q_va),
                    nullptr,
                    reinterpret_cast<float*>(st->ar_qkv_va),
                    nullptr,
                    1u,
                    H,
                    st->rms_eps,
                    smem.ar.lds2,
                    smem.ar.lds_inv,
                    smem.ar.lds_w);

                const float* src_f = reinterpret_cast<const float*>(st->ar_qkv_va);
                const float* nw = reinterpret_cast<const float*>(st->final_norm_w_va);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(st->hq_va);
                float sq = 0.0f;
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    sq += src_f[h] * src_f[h];
                }
                const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    const float y = src_f[h] * inv * nw[h];
                    if (pkt->capture_taps != 0u && pkt->taps_bf16_va != 0ull) {
                        store_slc_u16(&reinterpret_cast<uint16_t*>(pkt->taps_bf16_va)[static_cast<uint64_t>(3u) * H + h], f2bf16_rtne_bits(y));
                    }
                    dst16[h] = f2h_bits(y);
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        // 3. LM Head GEMV + Softcap(30) + Deterministic Argmax
        {
            MEGA_PHASE_WAVES;
            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
            const uint32_t H = st->hidden_size;
            const uint32_t vocab_size = pkt->vocab_size;
            const float softcap = pkt->softcap;
            const uint32_t n_v4 = H >> 3;
            const uint4* x_v4 = reinterpret_cast<const uint4*>(st->hq_va);
            const uint4* w_base = reinterpret_cast<const uint4*>(st->lm_head_w_va);
            float* logits_dst = reinterpret_cast<float*>((pkt->out_logits_va != 0ull) ? pkt->out_logits_va : st->logits_va);

            float best_val = -1.0e30f;
            uint32_t best_idx = 0xFFFFFFFFu;
            #pragma nounroll
            for (uint32_t row = global_wave; row < vocab_size; row += total_waves) {
                const uint4* w_row = w_base + static_cast<uint64_t>(row) * n_v4;
                const float acc = dot_f16_v4_slc(x_v4, w_row, n_v4, lane);
                if (lane == 0u) {
                    const float lg = (softcap > 0.0f) ? (tanhf(acc / softcap) * softcap) : acc;
                    store_slc_f32(&logits_dst[row], lg);
                    if (lg > best_val || (lg == best_val && row < best_idx)) {
                        best_val = lg;
                        best_idx = row;
                    }
                }
            }
            if (lane == 0u) {
                smem.lm.val[wave] = best_val;
                smem.lm.idx[wave] = best_idx;
            }
            __syncthreads();
            if (tid == 0u) {
                float c_val = smem.lm.val[0];
                uint32_t c_idx = smem.lm.idx[0];
                for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                    if (smem.lm.val[w] > c_val || (smem.lm.val[w] == c_val && smem.lm.idx[w] < c_idx)) {
                        c_val = smem.lm.val[w];
                        c_idx = smem.lm.idx[w];
                    }
                }
                reinterpret_cast<float*>(st->argmax_val_va)[cta] = c_val;
                reinterpret_cast<uint32_t*>(st->argmax_idx_va)[cta] = c_idx;
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        if (static_cast<uint32_t>(blockIdx.x) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
            volatile Hix2StepPacket* pkt = reinterpret_cast<volatile Hix2StepPacket*>(st->step_pkt_va);
            const float* av = reinterpret_cast<const float*>(st->argmax_val_va);
            const uint32_t* ai = reinterpret_cast<const uint32_t*>(st->argmax_idx_va);
            float g_val = av[0];
            uint32_t g_idx = ai[0];
            for (uint32_t c = 1u; c < HIX2_MEGA_CTAS; ++c) {
                if (av[c] > g_val || (av[c] == g_val && ai[c] < g_idx)) {
                    g_val = av[c];
                    g_idx = ai[c];
                }
            }
            pkt->out_token_id = g_idx;
            pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
#if defined(HIX2_RDNA2)
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
#else
            __threadfence_system();
#endif
            __atomic_store_n(const_cast<uint64_t*>(&pkt->complete_seq), s_loop.seen_seq, __ATOMIC_RELEASE);
        }
        __syncthreads();
    }
#undef MEGA_PHASE_WAVES
#undef MEGA_PHASE_CTA_TID
#endif
}
