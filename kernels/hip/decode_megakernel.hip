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

static_assert(HIX2_KV_BLOCK_SIZE == 16u, "power-of-2 KV block size assumption");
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

template <bool V>
struct BoolTag {
    static constexpr bool value = V;
};

template <bool UseSlc>
__device__ __forceinline__ v4u32 load_v4u32(const uint4* __restrict__ p) {
    if constexpr (UseSlc) {
#if defined(HIX2_RDNA2)
        return __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
#else
        return *reinterpret_cast<const v4u32*>(p);
#endif
    } else {
        return *reinterpret_cast<const v4u32*>(p);
    }
}

template <bool UseSlc>
__device__ __forceinline__ uint4 load_uint4(const uint4* __restrict__ p) {
    if constexpr (UseSlc) {
#if defined(HIX2_RDNA2)
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *p;
#endif
    } else {
        return *p;
    }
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

template <int Mask>
__device__ __forceinline__ uint32_t shfl_xor_u32(uint32_t v) {
#if defined(HIX2_RDNA2)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v), (Mask << 10) | 0x1F));
#else
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Mask, kWave));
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

__device__ __forceinline__ void stage_x_v4(
    const uint4* __restrict__ x_v4,
    uint32_t n_v4,
    uint4* __restrict__ xs4,
    uint32_t tid) {
    __syncthreads();
    for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
        xs4[p] = x_v4[p];
    }
    __syncthreads();
}

template <bool UseSlc>
__device__ __forceinline__ void dot2_f16_lds_r2(
    const uint4* __restrict__ xs4,
    const uint4* __restrict__ w0_v4,
    const uint4* __restrict__ w1_v4,
    uint32_t n_v4,
    uint32_t lane,
    bool has_r1,
    float& out0,
    float& out1) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t p0 = lane; p0 < n_v4; p0 += kWave * 2u) {
        const uint32_t p1 = p0 + kWave;
        const v4u32 w0a = load_v4u32<UseSlc>(w0_v4 + p0);
        const v4u32 w0b = (p1 < n_v4) ? load_v4u32<UseSlc>(w0_v4 + p1) : v4u32{0u, 0u, 0u, 0u};
        const v4u32 w1a = has_r1 ? load_v4u32<UseSlc>(w1_v4 + p0) : v4u32{0u, 0u, 0u, 0u};
        const v4u32 w1b = (has_r1 && p1 < n_v4) ? load_v4u32<UseSlc>(w1_v4 + p1) : v4u32{0u, 0u, 0u, 0u};
        const uint4 xa = xs4[p0];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.x), as_v2h(w0a[0]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.y), as_v2h(w0a[1]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.z), as_v2h(w0a[2]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.w), as_v2h(w0a[3]), acc0, false);
        if (has_r1) {
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.x), as_v2h(w1a[0]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.y), as_v2h(w1a[1]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.z), as_v2h(w1a[2]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.w), as_v2h(w1a[3]), acc1, false);
        }
        if (p1 < n_v4) {
            const uint4 xb = xs4[p1];
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.x), as_v2h(w0b[0]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.y), as_v2h(w0b[1]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.z), as_v2h(w0b[2]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.w), as_v2h(w0b[3]), acc0, false);
            if (has_r1) {
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.x), as_v2h(w1b[0]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.y), as_v2h(w1b[1]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.z), as_v2h(w1b[2]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.w), as_v2h(w1b[3]), acc1, false);
            }
        }
    }
    out0 = wave_sum(acc0);
    out1 = has_r1 ? wave_sum(acc1) : 0.0f;
}

template <bool UseSlc>
__device__ __forceinline__ void dot2_f16_lds_r4(
    const uint4* __restrict__ xs4,
    const uint4* __restrict__ w0_v4,
    const uint4* __restrict__ w1_v4,
    const uint4* __restrict__ w2_v4,
    const uint4* __restrict__ w3_v4,
    uint32_t n_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t p = lane; p < n_v4; p += kWave) {
        const v4u32 w0 = load_v4u32<UseSlc>(w0_v4 + p);
        const v4u32 w1 = load_v4u32<UseSlc>(w1_v4 + p);
        const v4u32 w2 = load_v4u32<UseSlc>(w2_v4 + p);
        const v4u32 w3 = load_v4u32<UseSlc>(w3_v4 + p);
        const uint4 x = xs4[p];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w0[0]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w0[1]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w0[2]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w0[3]), acc0, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w1[0]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w1[1]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w1[2]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w1[3]), acc1, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w2[0]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w2[1]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w2[2]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w2[3]), acc2, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w3[0]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w3[1]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w3[2]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w3[3]), acc3, false);
    }
    out0 = wave_sum(acc0);
    out1 = wave_sum(acc1);
    out2 = wave_sum(acc2);
    out3 = wave_sum(acc3);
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

__device__ __forceinline__ uint32_t uniform_u32(uint32_t v) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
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
    const uint32_t h4_cnt = hidden_size >> 2;
    const float scaling = rsqrtf(static_cast<float>(hidden_size));

    #pragma nounroll
    for (uint32_t s = 0u; s < n_states; ++s) {
        const float4* st_ptr = reinterpret_cast<const float4*>((s < n_blocks)
            ? (block_states + static_cast<uint64_t>(s) * hidden_size)
            : partial);
        const float4* q0 = reinterpret_cast<const float4*>(query + 0u * hidden_size);
        const float4* q1 = reinterpret_cast<const float4*>(query + 1u * hidden_size);
        const float4* q2 = reinterpret_cast<const float4*>(query + 2u * hidden_size);
        const float4* q3 = reinterpret_cast<const float4*>(query + 3u * hidden_size);

        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
            const float4 x = st_ptr[h4];
            sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float4 y0 = q0[h4];
            d0 += x.x * y0.x + x.y * y0.y + x.z * y0.z + x.w * y0.w;
            if (num_queries > 1u) {
                const float4 y1 = q1[h4];
                d1 += x.x * y1.x + x.y * y1.y + x.z * y1.z + x.w * y1.w;
            }
            if (num_queries > 2u) {
                const float4 y2 = q2[h4];
                d2 += x.x * y2.x + x.y * y2.y + x.z * y2.z + x.w * y2.w;
            }
            if (num_queries > 3u) {
                const float4 y3 = q3[h4];
                d3 += x.x * y3.x + x.y * y3.y + x.z * y3.z + x.w * y3.w;
            }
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
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float4* st_ptr = reinterpret_cast<const float4*>((s < n_blocks)
                    ? (block_states + static_cast<uint64_t>(s) * hidden_size)
                    : partial);
                const float wt = lds_w[q * 16u + s] * lds_inv[s];
                const float4 v = st_ptr[h4];
                acc.x += wt * v.x;
                acc.y += wt * v.y;
                acc.z += wt * v.z;
                acc.w += wt * v.w;
            }
            if (out_f32 != nullptr) {
                reinterpret_cast<float4*>(out_f32 + q * hidden_size)[h4] = acc;
            }
            out_sq += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        if (norm_w != nullptr && out_f16 != nullptr) {
            const float inv_o = rsqrtf(cta64_sum(out_sq, lds2) / static_cast<float>(hidden_size) + eps);
            const float4* src4 = reinterpret_cast<const float4*>(out_f32 + q * hidden_size);
            const float4* nw4 = reinterpret_cast<const float4*>(norm_w + q * hidden_size);
            uint2* dst2 = reinterpret_cast<uint2*>(out_f16 + q * hidden_size);
            for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                const float4 v = src4[h4];
                const float4 w = nw4[h4];
                dst2[h4] = make_uint2(
                    pack_h2_bits(v.x * inv_o * w.x, v.y * inv_o * w.y),
                    pack_h2_bits(v.z * inv_o * w.z, v.w * inv_o * w.w));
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

__device__ __forceinline__ float rel16_wave_sum(float v) {
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
#if defined(HIX2_RDNA2)
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
#else
    return __shfl(v, 0, kWave);
#endif
}

__device__ __forceinline__ void compute_attn_split(
    uint32_t seq_pos,
    uint32_t win,
    uint32_t& lo_tok,
    uint32_t& base_lo,
    uint32_t& sk_shift,
    uint32_t& num_splits) {
    lo_tok = (win > 0u && seq_pos >= win) ? (seq_pos - win + 1u) : 0u;
    const uint32_t span = (seq_pos >= lo_tok) ? (seq_pos - lo_tok + 1u) : 1u;
    if (span <= 2048u) sk_shift = 5u;
    else if (span <= 4096u) sk_shift = 6u;
    else if (span <= 8192u) sk_shift = 7u;
    else sk_shift = 8u;
    const uint32_t sk_mask = (1u << sk_shift) - 1u;
    base_lo = lo_tok & ~sk_mask;
    num_splits = (seq_pos >= base_lo) ? (((seq_pos - base_lo) >> sk_shift) + 1u) : 1u;
}

// GQA=3 Shared-KV Vectorized Decode Attention (32 lanes/key -> 4 dims/lane, coalesced 256B/wave, 3x KV reuse)
template <bool IsFp16, uint32_t Groups, typename SmemAttn>
__device__ __forceinline__ void stage_c2_gqa_loop(
    uint64_t state_va,
    SmemAttn& attn_smem,
    uint32_t wave,
    uint32_t lane,
    uint32_t global_wave,
    uint32_t total_waves) {
    const uint32_t num_splits = uniform_u32(attn_smem.num_splits);
    const uint32_t total_tasks = uniform_u32(attn_smem.total_kv_splits);
    const uint32_t split_kv = uniform_u32(1u << attn_smem.sk_shift);

    #pragma nounroll
    for (uint32_t task = uniform_u32(global_wave); task < total_tasks; task = uniform_u32(task + total_waves)) {
        const uint32_t win = uniform_u32(attn_smem.win);
        const uint32_t lo_tok = uniform_u32(attn_smem.lo_tok);
        const uint32_t base_lo = uniform_u32(attn_smem.base_lo);
        const uint32_t seq_pos = uniform_u32(attn_smem.seq_pos);
        uint32_t kv_h = 0u, s_idx = task;
        while (s_idx >= num_splits) { s_idx -= num_splits; ++kv_h; }
        kv_h = uniform_u32(kv_h);
        s_idx = uniform_u32(s_idx);
        const uint32_t chunk_lo = uniform_u32(base_lo + s_idx * split_kv);
        const uint32_t chunk_hi = uniform_u32(chunk_lo + split_kv);
        const uint32_t p_lo = uniform_u32((lo_tok > chunk_lo) ? lo_tok : chunk_lo);
        const uint32_t p_hi = uniform_u32(((seq_pos + 1u) < chunk_hi) ? (seq_pos + 1u) : chunk_hi);
        const uint32_t hq0 = uniform_u32(kv_h * Groups);

        if (p_lo >= p_hi) {
            const Hix2MegaState* __restrict__ st0 = uniform_st(state_va);
            #pragma unroll
            for (uint32_t g = 0u; g < Groups; ++g) {
                const uint64_t split_slot = static_cast<uint64_t>(hq0 + g) * num_splits + s_idx;
                if (lane == 0u) {
                    reinterpret_cast<float*>(st0->split_m_va)[split_slot] = -1.0e30f;
                    reinterpret_cast<float*>(st0->split_l_va)[split_slot] = 0.0f;
                }
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(st0->split_o_va) + split_slot * kHeadDim + lane * 4u) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            continue;
        }

        uint32_t q_p[Groups][2];
        int32_t q_i8[Groups];
        float q_sc_g[Groups];
        float q_fsum_g[Groups];
        uint32_t rel_extent = 0u;
        uint32_t nkv = 0u;
        {
            const Hix2MegaState* __restrict__ st_q = uniform_st(state_va);
            const Hix2LayerDesc* lay = reinterpret_cast<const Hix2LayerDesc*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.lay)));
            const float tau = attn_smem.tau;
            const float qk_clip = st_q->qk_clip;
            const float rel_clip = st_q->rel_clip;
            rel_extent = uniform_u32(st_q->rel_extent);
            nkv = uniform_u32(st_q->num_kv_heads);

            #pragma unroll
            for (uint32_t g = 0u; g < Groups; ++g) {
                const uint32_t q_h = uniform_u32(hq0 + g);
                const uint64_t q_off = static_cast<uint64_t>(q_h) * kHeadDim + lane * 4u;
                const uint2 qv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(st_q->q_raw_va) + q_off);
                const float4 qs = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(lay->q_scale_va) + q_off);
                float qf0, qf1, qf2, qf3;
                unpack_h2_word(qv.x, qf0, qf1); qf0 *= qs.x; qf1 *= qs.y;
                unpack_h2_word(qv.y, qf2, qf3); qf2 *= qs.z; qf3 *= qs.w;
                const float qm = fminf(1.0f, qk_clip / (sqrtf(wave_sum(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3)) + 1.0e-6f));
                qf0 = round_f16_f(qf0 * qm); if (win == 0u) qf0 = round_f16_f(qf0 * tau);
                qf1 = round_f16_f(qf1 * qm); if (win == 0u) qf1 = round_f16_f(qf1 * tau);
                qf2 = round_f16_f(qf2 * qm); if (win == 0u) qf2 = round_f16_f(qf2 * tau);
                qf3 = round_f16_f(qf3 * qm); if (win == 0u) qf3 = round_f16_f(qf3 * tau);

                if constexpr (IsFp16) {
                    q_p[g][0] = pack_h2_bits(qf0, qf1);
                    q_p[g][1] = pack_h2_bits(qf2, qf3);
                } else {
                    float amax = fmaxf(fmaxf(fabsf(qf0), fabsf(qf1)), fmaxf(fabsf(qf2), fabsf(qf3)));
                    float fsum = qf0 + qf1 + qf2 + qf3;
                    amax = fmaxf(amax, shfl_xor_f32<4>(amax)); fsum += shfl_xor_f32<4>(fsum);
                    amax = fmaxf(amax, shfl_xor_f32<2>(amax)); fsum += shfl_xor_f32<2>(fsum);
                    amax = fmaxf(amax, shfl_xor_f32<1>(amax)); fsum += shfl_xor_f32<1>(fsum);
                    q_sc_g[g] = amax * (1.0f / 127.0f);
                    q_fsum_g[g] = fsum;
                    const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    auto q1 = [q_inv](float x) -> uint32_t {
                        int q = static_cast<int>(rintf(x * q_inv));
                        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
                    };
                    q_i8[g] = static_cast<int32_t>(q1(qf0) | (q1(qf1) << 8) | (q1(qf2) << 16) | (q1(qf3) << 24));
                }

                if (lane < (kDRel >> 1)) {
                    const uint64_t r_off = static_cast<uint64_t>(q_h) * kDRel + lane * 2u;
                    const uint32_t rr = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(st_q->rel_raw_va) + r_off);
                    const float2 rs = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(lay->rel_scale_va) + r_off);
                    float r0, r1;
                    unpack_h2_word(rr, r0, r1);
                    r0 *= rs.x; r1 *= rs.y;
                    float rss = r0 * r0 + r1 * r1;
                    rss += shfl_xor_f32<1>(rss);
                    rss += shfl_xor_f32<2>(rss);
                    rss += shfl_xor_f32<4>(rss);
                    const float rm = fminf(1.0f, rel_clip / (sqrtf(rss) + 1.0e-6f));
                    r0 = round_f16_f(r0 * rm);
                    r1 = round_f16_f(r1 * rm);
                    if (win == 0u) { r0 = round_f16_f(r0 * tau); r1 = round_f16_f(r1 * tau); }
                    attn_smem.rel_lds[wave][g][lane] = pack_h2_bits(r0, r1);
                }
            }
        }

        const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.blk_tbl)));
        const uint8_t* kv_pool = reinterpret_cast<const uint8_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.kv_pool)));
        const uint32_t* rel_proj_u32 = reinterpret_cast<const uint32_t*>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.rel_proj_u32)));

        float m_max[Groups];
        float l_sum[Groups];
        float o0[Groups], o1[Groups], o2[Groups], o3[Groups];
        #pragma unroll
        for (uint32_t g = 0u; g < Groups; ++g) {
            m_max[g] = -1.0e30f;
            l_sum[g] = 0.0f;
            o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
        }
        const uint32_t g_idx = lane >> 3;
        const uint32_t sub_lane = lane & 7u;

        #pragma nounroll
        for (uint32_t p = p_lo; p < p_hi; ++p) {
            const uint32_t eff_p = uniform_u32((win > 0u) ? (p & (win - 1u)) : p);
            const uint32_t phys_blk = uniform_u32(blk_tbl[eff_p >> 4u]);
            const uint32_t slot = uniform_u32(eff_p & 15u);
            const uint64_t k_head_slot = lds_uniform_u64(((static_cast<uint64_t>(phys_blk) * HIX2_KV_BLOCK_SIZE + slot) * nkv + kv_h) * 2u);

            const uint32_t dist = uniform_u32(seq_pos - p);
            uint32_t pw = 0u;
            if (dist < rel_extent && lane < (kDRel >> 1)) {
                pw = rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane];
            }

            if constexpr (IsFp16) {
                const uint2 kv = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(kv_pool) + k_head_slot * kHeadDim + lane * 4u);
                const uint2 vv = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(kv_pool) + (k_head_slot + 1u) * kHeadDim + lane * 4u);

                #pragma unroll
                for (uint32_t g = 0u; g < Groups; ++g) {
                    float dp = __builtin_amdgcn_fdot2(as_v2h(q_p[g][0]), as_v2h(kv.x), 0.0f, false);
                    dp = __builtin_amdgcn_fdot2(as_v2h(q_p[g][1]), as_v2h(kv.y), dp, false);
                    float rb = 0.0f;
                    if (dist < rel_extent && lane < (kDRel >> 1)) {
                        rb = __builtin_amdgcn_fdot2(as_v2h(attn_smem.rel_lds[wave][g][lane]), as_v2h(pw), 0.0f, false);
                    }
                    const float score = wave_sum(dp) * kAttnScale128 + ((dist < rel_extent) ? rel16_wave_sum(rb) : 0.0f);
                    const float new_m = fmaxf(m_max[g], score);
                    const float alpha = (l_sum[g] > 0.0f) ? expf(m_max[g] - new_m) : 0.0f;
                    const float pv = expf(score - new_m);
                    l_sum[g] = l_sum[g] * alpha + pv;
                    float va, vb;
                    unpack_h2_word(vv.x, va, vb);
                    o0[g] = o0[g] * alpha + pv * va;
                    o1[g] = o1[g] * alpha + pv * vb;
                    unpack_h2_word(vv.y, va, vb);
                    o2[g] = o2[g] * alpha + pv * va;
                    o3[g] = o3[g] * alpha + pv * vb;
                    m_max[g] = new_m;
                }
            } else {
                const uint8_t* k_rec = kv_pool + k_head_slot * kRecBytesI8;
                const uint8_t* v_rec = kv_pool + (k_head_slot + 1u) * kRecBytesI8;
                const int32_t k_i8x4 = reinterpret_cast<const int32_t*>(k_rec)[lane];
                const uint32_t v_i8x4 = reinterpret_cast<const uint32_t*>(v_rec)[lane];
                const uint32_t k_meta = *reinterpret_cast<const uint32_t*>(k_rec + kHeadDim + g_idx * 4u);
                const uint32_t v_meta = *reinterpret_cast<const uint32_t*>(v_rec + kHeadDim + g_idx * 4u);
                float k_sc, k_zp, v_sc, v_zp;
                unpack_h2_word(k_meta, k_sc, k_zp);
                unpack_h2_word(v_meta, v_sc, v_zp);

                #pragma unroll
                for (uint32_t g = 0u; g < Groups; ++g) {
                    int g_dot = sdot4_i8(q_i8[g], k_i8x4, 0);
                    g_dot += shfl_xor_i32<4>(g_dot);
                    g_dot += shfl_xor_i32<2>(g_dot);
                    g_dot += shfl_xor_i32<1>(g_dot);
                    const float gv = (sub_lane == 0u) ? ((q_sc_g[g] * k_sc) * static_cast<float>(g_dot) + k_zp * q_fsum_g[g]) : 0.0f;
                    float rb = 0.0f;
                    if (dist < rel_extent && lane < (kDRel >> 1)) {
                        rb = __builtin_amdgcn_fdot2(as_v2h(attn_smem.rel_lds[wave][g][lane]), as_v2h(pw), 0.0f, false);
                    }
                    const float score = wave_sum(gv) * kAttnScale128 + ((dist < rel_extent) ? rel16_wave_sum(rb) : 0.0f);
                    const float new_m = fmaxf(m_max[g], score);
                    const float alpha = (l_sum[g] > 0.0f) ? expf(m_max[g] - new_m) : 0.0f;
                    const float pv = expf(score - new_m);
                    l_sum[g] = l_sum[g] * alpha + pv;
                    o0[g] = o0[g] * alpha + pv * (static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp);
                    o1[g] = o1[g] * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp);
                    o2[g] = o2[g] * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp);
                    o3[g] = o3[g] * alpha + pv * (static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp);
                    m_max[g] = new_m;
                }
            }
        }

        const Hix2MegaState* __restrict__ st_out = uniform_st(state_va);
        #pragma unroll
        for (uint32_t g = 0u; g < Groups; ++g) {
            const uint64_t split_slot = static_cast<uint64_t>(hq0 + g) * num_splits + s_idx;
            if (lane == 0u) {
                reinterpret_cast<float*>(st_out->split_m_va)[split_slot] = m_max[g];
                reinterpret_cast<float*>(st_out->split_l_va)[split_slot] = l_sum[g];
            }
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(st_out->split_o_va) + split_slot * kHeadDim + lane * 4u) =
                make_float4(o0[g], o1[g], o2[g], o3[g]);
        }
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
            uint4 xs4[576];
        } gemv;
        struct {
            float lds_sq[4];
            float val[128];
        } kv;
        struct {
            uint32_t rel_lds[kMegaWaves][3][8];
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
            uint32_t sk_shift;
            uint32_t num_splits;
            uint32_t total_kv_splits;
            float tau;
        } attn;
        struct {
            uint4 x_lds[288];
            float kred[kMegaWaves][4][32];
            uint32_t cb4[256];
            uint32_t cb2[16];
            uint32_t exp_off[9];
            uint32_t exp_t3[8];
            uint32_t exp_t4[8];
            uint32_t exp_t2[8];
        } hi2_sk;
        struct {
            float glow[192];
            float lds2[kMegaWaves];
        } msg;
        struct {
            float val[kMegaWaves];
            uint32_t idx[kMegaWaves];
        } lm;
    } smem;

    __shared__ struct {
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint64_t out_logits_va;
        uint64_t taps_bf16_va;
        uint32_t step_gen;
        uint32_t n_blocks;
        uint32_t n_pre;
        uint32_t n_prev;
        uint32_t num_visits;
        uint32_t cmd;
        uint32_t seq_pos;
        uint32_t token_id;
        uint32_t kv_mode;
        uint32_t vocab_size;
        uint32_t capture_taps;
        uint32_t cta;
        float softcap;
    } s_loop;

    const uint32_t total_waves = HIX2_MEGA_CTAS * kMegaWaves;

#define MEGA_PHASE_CTA_TID \
    const uint32_t cta = uniform_u32(s_loop.cta); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define MEGA_PHASE_WAVES \
    MEGA_PHASE_CTA_TID; \
    const uint32_t wave = uniform_u32(tid >> 5); \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.out_logits_va = 0ull;
        s_loop.taps_bf16_va = 0ull;
        s_loop.step_gen = 0u;
        s_loop.n_blocks = 0u;
        s_loop.n_pre = 0u;
        s_loop.n_prev = 0u;
        s_loop.num_visits = HIX2_NUM_VISITS;
        s_loop.cmd = 0u;
        s_loop.seq_pos = 0u;
        s_loop.token_id = 0u;
        s_loop.kv_mode = 0u;
        s_loop.vocab_size = 0u;
        s_loop.capture_taps = 0u;
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.softcap = 0.0f;
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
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
                s_loop.cmd = cmd;
                if (cmd != HIX2_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __atomic_load_n(const_cast<uint64_t*>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                    const uint32_t pv = pkt->num_visits;
                    s_loop.num_visits = (pv != 0u) ? pv : HIX2_NUM_VISITS;
                    s_loop.seq_pos = pkt->seq_pos;
                    s_loop.token_id = pkt->token_id;
                    s_loop.kv_mode = pkt->kv_mode;
                    s_loop.vocab_size = pkt->vocab_size;
                    s_loop.capture_taps = pkt->capture_taps;
                    s_loop.softcap = pkt->softcap;
                    s_loop.out_logits_va = pkt->out_logits_va;
                    s_loop.taps_bf16_va = pkt->taps_bf16_va;
                    s_loop.n_blocks = 0u;
                    s_loop.n_pre = 0u;
                    s_loop.n_prev = 0u;
                }
            }
            __syncthreads();
#if defined(HIX2_RDNA2)
            const uint32_t u_cmd = __builtin_amdgcn_readfirstlane(s_loop.cmd);
            step_num_visits = __builtin_amdgcn_readfirstlane(s_loop.num_visits);
#else
            const uint32_t u_cmd = s_loop.cmd;
            step_num_visits = s_loop.num_visits;
#endif
            if (u_cmd == HIX2_STEP_CMD_SHUTDOWN) {
                break;
            }

            // 0. Embedding + embed_norm -> hidden_va
            if (cta == 0u) {
                const uint32_t H = st->hidden_size;
                const uint16_t* emb_row = reinterpret_cast<const uint16_t*>(st->embed_table_va) + static_cast<uint64_t>(s_loop.token_id) * H;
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
        for (uint32_t v = 0u; v < step_num_visits; v = uniform_u32(v + 1u)) {
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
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

                if (s_loop.capture_taps != 0u && vis->tap_slot != HIX2_TAP_NONE && s_loop.taps_bf16_va != 0ull) {
                    const uint32_t gidx = cta * kMegaThreads + tid;
                    if (gidx < H) {
                        const float hv = reinterpret_cast<const float*>(st->hidden_va)[gidx];
                        store_slc_u16(&reinterpret_cast<uint16_t*>(s_loop.taps_bf16_va)[static_cast<uint64_t>(vis->tap_slot) * H + gidx], f2bf16_rtne_bits(hv));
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
                            const uint4* src_k = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(st->hq_va) + (g_ar == 3u ? H : 0u));
                            const uint4* src_v = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(st->hq_va) + (g_ar == 3u ? 2u * H : 0u));
                            uint4* dst_k = reinterpret_cast<uint4*>(st->hk_va);
                            uint4* dst_v = reinterpret_cast<uint4*>(st->hv_va);
                            for (uint32_t h = tid; h < (H >> 3); h += kMegaThreads) {
                                dst_k[h] = src_k[h];
                                dst_v[h] = src_v[h];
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

                        // Run all 3 qkv_msg_wd streams in parallel (24 CTAs = 192 waves per stream)
                        {
                            const uint32_t s_wd = uniform_u32(cta / 24u);
                            const uint32_t local_wave = uniform_u32((cta - s_wd * 24u) * kMegaWaves + wave);
                            const uint32_t n_v4 = (2u * H) >> 3;
                            const uint4* cat_v4 = reinterpret_cast<const uint4*>(
                                reinterpret_cast<const uint16_t*>(st2->gated_va) + static_cast<uint64_t>(s_wd) * (2u * H));
                            stage_x_v4(cat_v4, n_v4, smem.gemv.xs4, tid);
                            const uint64_t wd_base = lay2->qkv_msg_wd_va + static_cast<uint64_t>(s_wd) * st2->gate_rank * (2u * H) * sizeof(uint16_t);
                            if (local_wave < ((st2->gate_rank + 1u) >> 1)) {
                                const uint32_t gr0 = local_wave * 2u;
                                const uint32_t gr1 = gr0 + 1u;
                                const bool has1 = gr1 < st2->gate_rank;
                                float a0, a1;
                                dot2_f16_lds_r2<false>(
                                    smem.gemv.xs4,
                                    reinterpret_cast<const uint4*>(wd_base) + static_cast<uint64_t>(gr0) * n_v4,
                                    reinterpret_cast<const uint4*>(wd_base) + static_cast<uint64_t>(gr1) * n_v4,
                                    n_v4, lane, has1, a0, a1);
                                if (lane == 0u) {
                                    reinterpret_cast<float*>(st2->msg_glow_va)[static_cast<uint64_t>(s_wd) * st2->gate_rank + gr0] = a0;
                                    if (has1) reinterpret_cast<float*>(st2->msg_glow_va)[static_cast<uint64_t>(s_wd) * st2->gate_rank + gr1] = a1;
                                }
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        // Coalesced full-GPU wf/wg mix across all 576 waves
                        {
                            const uint32_t gate_rank = uniform_u32(st2->gate_rank);
                            {
                                __syncthreads();
                                const float* gl_g = reinterpret_cast<const float*>(st2->msg_glow_va);
                                for (uint32_t i = tid; i < 3u * gate_rank; i += kMegaThreads) {
                                    smem.msg.glow[i] = gl_g[i];
                                }
                                __syncthreads();
                            }
                            const uint32_t tot_rows = uniform_u32(3u * H);
                            #pragma nounroll
                            for (uint32_t row = global_wave; row < tot_rows; row += total_waves) {
                                const uint32_t s = (row < H) ? 0u : ((row < 2u * H) ? 1u : 2u);
                                const uint32_t h = row - s * H;
                                const uint32_t x_slot = (lay2->is_sliding != 0u) ? 0u : s;
                                const float* wf_row = reinterpret_cast<const float*>(lay2->qkv_msg_wf_va + static_cast<uint64_t>(s) * H * gate_rank * sizeof(float)) + static_cast<uint64_t>(h) * gate_rank;
                                const float* wg_row = reinterpret_cast<const float*>(lay2->qkv_msg_wg_va + static_cast<uint64_t>(s) * H * gate_rank * sizeof(float)) + static_cast<uint64_t>(h) * gate_rank;
                                const float* gl_s = smem.msg.glow + s * gate_rank;
                                float df = 0.0f, dm = 0.0f;
                                for (uint32_t r = lane; r < gate_rank; r += kWave) {
                                    const float g = gl_s[r];
                                    df += wf_row[r] * g;
                                    dm += wg_row[r] * g;
                                }
                                df = wave_sum(df);
                                dm = wave_sum(dm);
                                if (lane == 0u) {
                                    const float x_v = reinterpret_cast<const float*>(st2->ar_qkv_va)[static_cast<uint64_t>(x_slot) * H + h];
                                    const float m_v = reinterpret_cast<const float*>(st2->messages_va)[static_cast<uint64_t>(s) * H + h];
                                    reinterpret_cast<float*>(st2->gated_va)[static_cast<uint64_t>(s) * H + h] =
                                        (1.0f - tanhf(df)) * x_v + tanhf(dm) * m_v;
                                }
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (cta < 3u) {
                            const uint32_t s = cta;
                            const uint32_t x_slot = (lay2->is_sliding != 0u) ? 0u : s;
                            const float* nw = reinterpret_cast<const float*>(lay2->attn_norm_w_va) + static_cast<uint64_t>(x_slot) * H;
                            const float* gated = reinterpret_cast<const float*>(st2->gated_va) + static_cast<uint64_t>(s) * H;
                            float sq_g = 0.0f;
                            for (uint32_t h = tid; h < H; h += kMegaThreads) {
                                const float gv = gated[h];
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

            // Stage B: QKV + Gate + Rel + Sink + DynKV Projections (LDS-staged x, 2 rows/wave, Infinity-Cache-aware)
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
                const uint32_t n_v4 = st->hidden_size >> 3;
                const bool one_stream = (lay->is_sliding != 0u) && (vis->has_msgs == 0u);

                // Group 1: x = hq (Q + Gate + Rel + Sink) [+ K + V if one_stream], R=4 rows/wave, SLC on all layers
                stage_x_v4(reinterpret_cast<const uint4*>(st->hq_va), n_v4, smem.gemv.xs4, tid);
                const uint32_t g1_rows = q_ch + q_ch + rel_ch + n_sink + (one_stream ? (kv_ch + kv_ch) : 0u);
                const uint32_t g1_quads = g1_rows >> 2;

                #pragma nounroll
                for (uint32_t quad = global_wave; quad < g1_quads; quad += total_waves) {
                    uint32_t local_r = quad * 4u;
                    uint64_t w_va = lay->w_q_va;
                    uint64_t out_va = st->q_raw_va;
                    bool out_f32 = false;
                    if (local_r < q_ch) {
                    } else if ((local_r -= q_ch) < q_ch) {
                        w_va = lay->w_gate_va; out_va = st->gate_raw_va;
                    } else if ((local_r -= q_ch) < rel_ch) {
                        w_va = lay->w_rel_va; out_va = st->rel_raw_va;
                    } else if ((local_r -= rel_ch) < n_sink) {
                        w_va = lay->w_sink_va; out_va = st->sinks_va; out_f32 = true;
                    } else if ((local_r -= n_sink) < kv_ch) {
                        w_va = lay->w_k_va; out_va = st->k_raw_va;
                    } else {
                        local_r -= kv_ch;
                        w_va = lay->w_v_va; out_va = st->v_raw_va;
                    }
                    const uint4* wp = reinterpret_cast<const uint4*>(w_va) + static_cast<uint64_t>(local_r) * n_v4;
                    float a0, a1, a2, a3;
                    dot2_f16_lds_r4<true>(
                        smem.gemv.xs4,
                        wp,
                        wp + 1u * n_v4,
                        wp + 2u * n_v4,
                        wp + 3u * n_v4,
                        n_v4, lane, a0, a1, a2, a3);
                    if (lane == 0u) {
                        if (out_f32) {
                            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_va) + local_r) = make_float4(a0, a1, a2, a3);
                        } else {
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(out_va) + local_r) = make_uint2(pack_h2_bits(a0, a1), pack_h2_bits(a2, a3));
                        }
                    }
                }

                if (!one_stream) {
                    const uint32_t g2_quads = (kv_ch + dyn_ch) >> 2;
                    // Group 2: x = hk (K + DynK)
                    stage_x_v4(reinterpret_cast<const uint4*>(st->hk_va), n_v4, smem.gemv.xs4, tid);
                    #pragma nounroll
                    for (uint32_t quad = global_wave; quad < g2_quads; quad += total_waves) {
                        uint32_t local_r = quad * 4u;
                        uint64_t w_va = lay->w_k_va;
                        uint64_t out_va = st->k_raw_va;
                        bool out_f32 = false;
                        if (local_r >= kv_ch) {
                            local_r -= kv_ch;
                            w_va = lay->w_dyn_k_va; out_va = st->dyn_k_va; out_f32 = true;
                        }
                        const uint4* wp = reinterpret_cast<const uint4*>(w_va) + static_cast<uint64_t>(local_r) * n_v4;
                        float a0, a1, a2, a3;
                        dot2_f16_lds_r4<true>(
                            smem.gemv.xs4,
                            wp,
                            wp + 1u * n_v4,
                            wp + 2u * n_v4,
                            wp + 3u * n_v4,
                            n_v4, lane, a0, a1, a2, a3);
                        if (lane == 0u) {
                            if (out_f32) {
                                *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_va) + local_r) = make_float4(a0, a1, a2, a3);
                            } else {
                                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(out_va) + local_r) = make_uint2(pack_h2_bits(a0, a1), pack_h2_bits(a2, a3));
                            }
                        }
                    }

                    // Group 3: x = hv (V + DynV)
                    stage_x_v4(reinterpret_cast<const uint4*>(st->hv_va), n_v4, smem.gemv.xs4, tid);
                    #pragma nounroll
                    for (uint32_t quad = global_wave; quad < g2_quads; quad += total_waves) {
                        uint32_t local_r = quad * 4u;
                        uint64_t w_va = lay->w_v_va;
                        uint64_t out_va = st->v_raw_va;
                        bool out_f32 = false;
                        if (local_r >= kv_ch) {
                            local_r -= kv_ch;
                            w_va = lay->w_dyn_v_va; out_va = st->dyn_v_va; out_f32 = true;
                        }
                        const uint4* wp = reinterpret_cast<const uint4*>(w_va) + static_cast<uint64_t>(local_r) * n_v4;
                        float a0, a1, a2, a3;
                        dot2_f16_lds_r4<true>(
                            smem.gemv.xs4,
                            wp,
                            wp + 1u * n_v4,
                            wp + 2u * n_v4,
                            wp + 3u * n_v4,
                            n_v4, lane, a0, a1, a2, a3);
                        if (lane == 0u) {
                            if (out_f32) {
                                *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_va) + local_r) = make_float4(a0, a1, a2, a3);
                            } else {
                                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(out_va) + local_r) = make_uint2(pack_h2_bits(a0, a1), pack_h2_bits(a2, a3));
                            }
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C1: Paged KV Prep (seq_pos & kv_mode cached in s_loop)
            {
                const uint32_t nkv = uniform_st(state_va)->num_kv_heads;
                const uint32_t D = uniform_st(state_va)->head_dim;
                if (uniform_u32(s_loop.cta) < nkv) {
                    #pragma nounroll
                    for (uint32_t side = 0u; side < 2u; ++side) {
                        float mul = 1.0f;
                        {
                            MEGA_PHASE_WAVES;
                            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                            const uint32_t seq_pos = s_loop.seq_pos;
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
                            const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                            const uint32_t seq_pos = s_loop.seq_pos;
                            const uint32_t kv_mode = s_loop.kv_mode;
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

            // Stage C2: GQA=3 Shared-KV Vectorized 128-bit Split-KV Attention
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                if (tid == 0u) {
                    const Hix2VisitDesc* vis0 = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    const Hix2LayerDesc* lay0 = &reinterpret_cast<const Hix2LayerDesc*>(st->layers_va)[vis0->layer_idx];
                    const uint32_t seq_pos0 = s_loop.seq_pos;
                    const uint32_t nkv0 = st->num_kv_heads;
                    const uint32_t win0 = vis0->window;
                    uint32_t lo0, blo0, sh0, ns0;
                    compute_attn_split(seq_pos0, win0, lo0, blo0, sh0, ns0);
                    smem.attn.vis = vis0;
                    smem.attn.lay = lay0;
                    smem.attn.blk_tbl = reinterpret_cast<const uint32_t*>(vis0->block_table_va);
                    smem.attn.kv_pool = reinterpret_cast<const uint8_t*>(vis0->kv_pool_va);
                    smem.attn.rel_proj_u32 = reinterpret_cast<const uint32_t*>(lay0->rel_proj_t_va);
                    smem.attn.seq_pos = seq_pos0;
                    smem.attn.kv_mode = s_loop.kv_mode;
                    smem.attn.win = win0;
                    smem.attn.lo_tok = lo0;
                    smem.attn.base_lo = blo0;
                    smem.attn.sk_shift = sh0;
                    smem.attn.num_splits = ns0;
                    smem.attn.total_kv_splits = nkv0 * ns0;
                    smem.attn.tau = (win0 == 0u)
                        ? (1.0f + st->log_alpha * logf(fmaxf(static_cast<float>(seq_pos0 + 1u) / st->log_n_floor, 1.0f)))
                        : 1.0f;
                }
                __syncthreads();

                if (smem.attn.kv_mode == HIX2_KV_MODE_FP16) {
                    stage_c2_gqa_loop<true, 3u>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                } else {
                    stage_c2_gqa_loop<false, 3u>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C3: Split Reduce + Sink + Gate
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const uint32_t nh = st->num_heads;
                if (cta < nh) {
                    const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                    uint32_t lo_tok, base_lo, sk_shift, num_splits;
                    compute_attn_split(s_loop.seq_pos, vis->window, lo_tok, base_lo, sk_shift, num_splits);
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

            // Stage D1: O_proj (LDS-staged, R=2 rows/wave, Infinity-Cache-aware)
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t q_ch = st->num_heads * st->head_dim;
                const uint32_t n_v4 = q_ch >> 3;
                stage_x_v4(reinterpret_cast<const uint4*>(st->attn_out_va), n_v4, smem.gemv.xs4, tid);
                const uint4* w_base = reinterpret_cast<const uint4*>(lay->w_o_va);
                uint16_t* o_out = reinterpret_cast<uint16_t*>(st->o_out_va);
                const uint32_t n_quads = H >> 2;
                #pragma nounroll
                for (uint32_t quad = global_wave; quad < n_quads; quad += total_waves) {
                    const uint32_t r0 = quad * 4u;
                    const uint4* wp = w_base + static_cast<uint64_t>(r0) * n_v4;
                    float a0, a1, a2, a3;
                    dot2_f16_lds_r4<true>(
                        smem.gemv.xs4,
                        wp,
                        wp + 1u * n_v4,
                        wp + 2u * n_v4,
                        wp + 3u * n_v4,
                        n_v4, lane, a0, a1, a2, a3);
                    if (lane == 0u) *reinterpret_cast<uint2*>(o_out + r0) = make_uint2(pack_h2_bits(a0, a1), pack_h2_bits(a2, a3));
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D2: post_attn_sconv + boundary + residual
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t seq_pos = s_loop.seq_pos;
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

                    const uint32_t n_v4 = (2u * H) >> 3;
                    stage_x_v4(reinterpret_cast<const uint4*>(st2->gated_va), n_v4, smem.gemv.xs4, tid);
                    const Hix2VisitDesc* vis2 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                    const Hix2LayerDesc* lay2 = uniform_lay(st2, vis2);
                    for (uint32_t pair = global_wave; pair < ((st2->gate_rank + 1u) >> 1); pair += total_waves) {
                        const uint32_t gr0 = pair * 2u;
                        const uint32_t gr1 = gr0 + 1u;
                        const bool has1 = gr1 < st2->gate_rank;
                        float a0, a1;
                        dot2_f16_lds_r2<false>(
                            smem.gemv.xs4,
                            reinterpret_cast<const uint4*>(lay2->mlp_msg_wd_va) + static_cast<uint64_t>(gr0) * n_v4,
                            reinterpret_cast<const uint4*>(lay2->mlp_msg_wd_va) + static_cast<uint64_t>(gr1) * n_v4,
                            n_v4, lane, has1, a0, a1);
                        if (lane == 0u) {
                            reinterpret_cast<float*>(st2->msg_glow_va)[gr0] = a0;
                            if (has1) reinterpret_cast<float*>(st2->msg_glow_va)[gr1] = a1;
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    // Coalesced full-GPU mlp_msg_wf/wg mix across all 576 waves
                    {
                        const Hix2VisitDesc* vis3 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                        const Hix2LayerDesc* lay3 = uniform_lay(st2, vis3);
                        const uint32_t gate_rank = uniform_u32(st2->gate_rank);
                        {
                            __syncthreads();
                            const float* gl_g = reinterpret_cast<const float*>(st2->msg_glow_va);
                            for (uint32_t i = tid; i < gate_rank; i += kMegaThreads) {
                                smem.msg.glow[i] = gl_g[i];
                            }
                            __syncthreads();
                        }
                        #pragma nounroll
                        for (uint32_t h = global_wave; h < H; h += total_waves) {
                            const float* wf_row = reinterpret_cast<const float*>(lay3->mlp_msg_wf_va) + static_cast<uint64_t>(h) * gate_rank;
                            const float* wg_row = reinterpret_cast<const float*>(lay3->mlp_msg_wg_va) + static_cast<uint64_t>(h) * gate_rank;
                            float df = 0.0f, dm = 0.0f;
                            for (uint32_t r = lane; r < gate_rank; r += kWave) {
                                const float g = smem.msg.glow[r];
                                df += wf_row[r] * g;
                                dm += wg_row[r] * g;
                            }
                            df = wave_sum(df);
                            dm = wave_sum(dm);
                            if (lane == 0u) {
                                reinterpret_cast<float*>(st2->gated_va)[h] = (1.0f - tanhf(df)) * x_m[h] + tanhf(dm) * m_m[h];
                            }
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    if (cta == 0u) {
                        const Hix2VisitDesc* vis3 = &reinterpret_cast<const Hix2VisitDesc*>(st2->visits_va)[v];
                        const Hix2LayerDesc* lay3 = uniform_lay(st2, vis3);
                        const float* nw = reinterpret_cast<const float*>(lay3->post_attn_norm_w_va);
                        const float* gated = reinterpret_cast<const float*>(st2->gated_va);
                        float sq_g = 0.0f;
                        for (uint32_t h = tid; h < H; h += kMegaThreads) {
                            const float gv = gated[h];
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

            // Stage D4: MoE Router (LDS-staged ln2 + wave-parallel TopK-8)
            {
                MEGA_PHASE_WAVES;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t ne = st->num_experts;
                const uint32_t n_v4 = H >> 3;
                stage_x_v4(reinterpret_cast<const uint4*>(st->ln2_va), n_v4, smem.gemv.xs4, tid);
                const uint16_t* ln2_lds = reinterpret_cast<const uint16_t*>(smem.gemv.xs4);
                float* r_sc = reinterpret_cast<float*>(st->logits_va);

                if (global_wave < ne) {
                    const float4* w_row = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(lay->w_router_va) + static_cast<uint64_t>(global_wave) * H);
                    float dot = 0.0f;
                    for (uint32_t h4 = lane; h4 < (H >> 2); h4 += kWave) {
                        const float4 w4 = w_row[h4];
                        const uint32_t h = h4 * 4u;
                        dot += h_bits2f(ln2_lds[h + 0u]) * w4.x;
                        dot += h_bits2f(ln2_lds[h + 1u]) * w4.y;
                        dot += h_bits2f(ln2_lds[h + 2u]) * w4.z;
                        dot += h_bits2f(ln2_lds[h + 3u]) * w4.w;
                    }
                    dot = wave_sum(dot);
                    if (lane == 0u) r_sc[global_wave] = 1.0f / (1.0f + expf(-dot));
                }
                mega_grid_sync(state_va, &s_loop.step_gen);

                if (cta == 0u && wave == 0u) {
                    const float* bias = reinterpret_cast<const float*>(lay->router_bias_va);
                    uint32_t* out_ids = reinterpret_cast<uint32_t*>(st->router_ids_va);
                    float* out_wts = reinterpret_cast<float*>(st->router_wts_va);
                    float sc[4], sb[4];
                    bool used[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
                        if (e < ne) {
                            sc[j] = r_sc[e];
                            sb[j] = sc[j] + bias[e];
                            used[j] = false;
                        } else {
                            sc[j] = 0.0f;
                            sb[j] = -1.0e30f;
                            used[j] = true;
                        }
                    }
                    float sum_w = 0.0f;
                    const uint32_t tk = st->top_k;
                    for (uint32_t k = 0u; k < tk; ++k) {
                        float bv = -1.0e30f;
                        uint32_t be = 0xFFFFFFFFu;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
                            if (!used[j] && (sb[j] > bv || (sb[j] == bv && e < be))) {
                                bv = sb[j];
                                be = e;
                            }
                        }
                        #pragma unroll
                        for (int mask = 16; mask >= 1; mask >>= 1) {
                            const float ob = (mask == 16) ? shfl_xor_f32<16>(bv) : ((mask == 8) ? shfl_xor_f32<8>(bv) : ((mask == 4) ? shfl_xor_f32<4>(bv) : ((mask == 2) ? shfl_xor_f32<2>(bv) : shfl_xor_f32<1>(bv))));
                            const uint32_t oe = (mask == 16) ? shfl_xor_u32<16>(be) : ((mask == 8) ? shfl_xor_u32<8>(be) : ((mask == 4) ? shfl_xor_u32<4>(be) : ((mask == 2) ? shfl_xor_u32<2>(be) : shfl_xor_u32<1>(be))));
                            if (ob > bv || (ob == bv && oe < be)) {
                                bv = ob;
                                be = oe;
                            }
                        }
                        if (lane == 0u) out_ids[k] = be;
                        float chosen_sc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (static_cast<uint32_t>(j) * 32u + lane == be) {
                                used[j] = true;
                                chosen_sc = sc[j];
                            }
                        }
                        chosen_sc = wave_sum(chosen_sc);
                        if (lane == 0u) {
                            out_wts[k] = chosen_sc;
                            sum_w += chosen_sc;
                        }
                    }
                    if (lane == 0u) {
                        const float inv_s = st->route_scale / (sum_w + 1.0e-20f);
                        for (uint32_t k = 0u; k < tk; ++k) out_wts[k] *= inv_s;
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage E: HI2 v4.1 Decode MoE (FWHT-128 + Intra-CTA SPLIT_K=8, 4 rows/lane uint4 loads)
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
                    const uint32_t emod = lay->expert_mod;
                    const uint32_t top_k = st->top_k;
                    const uint32_t x_stride = (moe_part == 0u) ? H : inter;
                    const uint32_t n_xv4 = x_stride >> 3;

                    if (tid == 0u) {
                        uint32_t acc_t = 0u;
                        for (uint32_t ek = 0u; ek < top_k; ++ek) {
                            smem.hi2_sk.exp_off[ek] = acc_t;
                            uint32_t eid = reinterpret_cast<const uint32_t*>(st->router_ids_va)[ek];
                            while (eid >= emod) eid -= emod;
                            const Hix2Hi2ExpertDesc* desc = (moe_part == 0u)
                                ? &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w13_va)[eid]
                                : &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w2_va)[eid];
                            const uint32_t t3 = (desc->c3 + 127u) >> 7;
                            const uint32_t t4 = (desc->c4 + 127u) >> 7;
                            const uint32_t t2 = (desc->c2 + 127u) >> 7;
                            smem.hi2_sk.exp_t3[ek] = t3;
                            smem.hi2_sk.exp_t4[ek] = t4;
                            smem.hi2_sk.exp_t2[ek] = t2;
                            acc_t += t3 + t4 + t2;
                        }
                        smem.hi2_sk.exp_off[top_k] = acc_t;
                    }
                    __syncthreads();

                    const uint32_t tot_tiles = uniform_u32(smem.hi2_sk.exp_off[top_k]);
                    const uint32_t ks = uniform_u32(wave);
                    const uint32_t col = lane;

                    #pragma nounroll
                    for (uint32_t task = uniform_u32(cta); task < tot_tiles; task = uniform_u32(task + HIX2_MEGA_CTAS)) {
                        uint32_t ek = 0u;
                        while (ek + 1u < top_k && task >= smem.hi2_sk.exp_off[ek + 1u]) ++ek;
                        ek = uniform_u32(ek);
                        const uint32_t by = uniform_u32(task - smem.hi2_sk.exp_off[ek]);
                        const uint32_t t3 = uniform_u32(smem.hi2_sk.exp_t3[ek]);
                        const uint32_t t4 = uniform_u32(smem.hi2_sk.exp_t4[ek]);

                        uint32_t eid = uniform_u32(reinterpret_cast<const uint32_t*>(st->router_ids_va)[ek]);
                        while (eid >= emod) eid -= emod;
                        eid = uniform_u32(eid);
                        const Hix2Hi2ExpertDesc* desc = reinterpret_cast<const Hix2Hi2ExpertDesc*>(lds_uniform_u64(
                            reinterpret_cast<uint64_t>((moe_part == 0u)
                                ? &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w13_va)[eid]
                                : &reinterpret_cast<const Hix2Hi2ExpertDesc*>(lay->experts_w2_va)[eid])));

                        const uint4* gx_v4 = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(st->x_rot_va) + static_cast<uint64_t>(ek) * x_stride);
                        for (uint32_t p = tid; p < n_xv4; p += kMegaThreads) {
                            smem.hi2_sk.x_lds[p] = gx_v4[p];
                        }
                        if (by >= t3 && by < t3 + t4) {
                            const uint16_t* cb4 = reinterpret_cast<const uint16_t*>(desc->cb4_va);
                            smem.hi2_sk.cb4[tid] = static_cast<uint32_t>(cb4[tid & 15u]) |
                                                   (static_cast<uint32_t>(cb4[(tid >> 4) & 15u]) << 16);
                        } else if (by >= t3 + t4) {
                            if (tid < 16u) {
                                const uint16_t* cb2 = reinterpret_cast<const uint16_t*>(desc->cb2_va);
                                smem.hi2_sk.cb2[tid] = static_cast<uint32_t>(cb2[tid & 3u]) |
                                                       (static_cast<uint32_t>(cb2[(tid >> 2) & 3u]) << 16);
                            }
                        }
                        __syncthreads();

                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        uint32_t b_start = 0u, b_count = 0u, n = 0u;
                        bool valid = false;

                        if (by < t3) {
                            b_start = 0u;
                            b_count = uniform_u32(desc->c3);
                            n = by * 128u + col * 4u;
                            valid = (n < b_count);
                            if (valid) {
                                const uint32_t c3_p = uniform_u32((b_count + 3u) & ~3u);
                                const uint32_t ng = uniform_u32(desc->k_pad >> 5);
                                const uint32_t g0 = uniform_u32((ng * ks) / kMegaWaves);
                                const uint32_t g1 = uniform_u32((ng * (ks + 1u)) / kMegaWaves);
                                const uint32_t* bp = reinterpret_cast<const uint32_t*>(desc->w_i3_va) +
                                    n + static_cast<uint64_t>(g0) * 3u * c3_p;
                                const uint32_t pos_lo = uniform_u32(desc->cb3_pack[0]);
                                const uint32_t pos_hi = uniform_u32(desc->cb3_pack[1]);
                                const uint32_t neg_lo = uniform_u32(desc->cb3_pack[2]);
                                const uint32_t neg_hi = uniform_u32(desc->cb3_pack[3]);
                                const bool sym = (neg_lo == pos_lo) && (neg_hi == (pos_hi ^ 0x80808080u));

                                if (sym) {
                                    for (uint32_t g = g0; g < g1; ++g) {
                                        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                                        const uint4 ws = *reinterpret_cast<const uint4*>(bp + 2u * c3_p);
                                        const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
                                        {
                                            const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                                            #pragma nounroll
                                            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                                const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                const uint32_t sh_w = sub * 16u;
                                                const uint32_t sh_s = sub * 8u;
                                                #pragma unroll
                                                for (uint32_t j = 0u; j < 4u; ++j) {
                                                    acc[j] = dot4_i3_perm_sym(w0a[j] >> sh_w, wsa[j] >> sh_s, x4, pos_lo, pos_hi, acc[j]);
                                                }
                                            }
                                        }
                                        const uint4 w1 = *reinterpret_cast<const uint4*>(bp + c3_p);
                                        bp += 3u * c3_p;
                                        {
                                            const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                                            #pragma nounroll
                                            for (uint32_t sub = 2u; sub < 4u; ++sub) {
                                                const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                const uint32_t sh_w = (sub & 1u) * 16u;
                                                const uint32_t sh_s = sub * 8u;
                                                #pragma unroll
                                                for (uint32_t j = 0u; j < 4u; ++j) {
                                                    acc[j] = dot4_i3_perm_sym(w1a[j] >> sh_w, wsa[j] >> sh_s, x4, pos_lo, pos_hi, acc[j]);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    for (uint32_t g = g0; g < g1; ++g) {
                                        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                                        const uint4 ws = *reinterpret_cast<const uint4*>(bp + 2u * c3_p);
                                        const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
                                        {
                                            const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                                            #pragma nounroll
                                            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                                const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                const uint32_t sh_w = sub * 16u;
                                                const uint32_t sh_s = sub * 8u;
                                                #pragma unroll
                                                for (uint32_t j = 0u; j < 4u; ++j) {
                                                    acc[j] = dot4_i3_perm(w0a[j] >> sh_w, wsa[j] >> sh_s, x4, pos_lo, pos_hi, neg_lo, neg_hi, acc[j]);
                                                }
                                            }
                                        }
                                        const uint4 w1 = *reinterpret_cast<const uint4*>(bp + c3_p);
                                        bp += 3u * c3_p;
                                        {
                                            const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                                            #pragma nounroll
                                            for (uint32_t sub = 2u; sub < 4u; ++sub) {
                                                const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                const uint32_t sh_w = (sub & 1u) * 16u;
                                                const uint32_t sh_s = sub * 8u;
                                                #pragma unroll
                                                for (uint32_t j = 0u; j < 4u; ++j) {
                                                    acc[j] = dot4_i3_perm(w1a[j] >> sh_w, wsa[j] >> sh_s, x4, pos_lo, pos_hi, neg_lo, neg_hi, acc[j]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (by < t3 + t4) {
                            b_start = uniform_u32(desc->c3);
                            b_count = uniform_u32(desc->c4);
                            n = (by - t3) * 128u + col * 4u;
                            valid = (n < b_count);
                            if (valid) {
                                const uint32_t c4_p = uniform_u32((b_count + 3u) & ~3u);
                                const uint32_t nw = uniform_u32(desc->k_pad >> 3);
                                const uint32_t w0_k = uniform_u32((nw * ks) / kMegaWaves);
                                const uint32_t w1_k = uniform_u32((nw * (ks + 1u)) / kMegaWaves);
                                const uint32_t* bp = reinterpret_cast<const uint32_t*>(desc->w_i4_va) +
                                    n + static_cast<uint64_t>(w0_k) * c4_p;
                                for (uint32_t wi = w0_k; wi < w1_k; ++wi) {
                                    const uint4 w = *reinterpret_cast<const uint4*>(bp);
                                    bp += c4_p;
                                    const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
                                    const uint4 x4 = smem.hi2_sk.x_lds[wi];
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                        const uint32_t wv = wa[j];
                                        float c = acc[j];
                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[wv & 0xFFu]), as_v2h(x4.x), c, false);
                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[(wv >> 8) & 0xFFu]), as_v2h(x4.y), c, false);
                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[(wv >> 16) & 0xFFu]), as_v2h(x4.z), c, false);
                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[wv >> 24]), as_v2h(x4.w), c, false);
                                        acc[j] = c;
                                    }
                                }
                            }
                        } else {
                            b_start = uniform_u32(desc->c3 + desc->c4);
                            b_count = uniform_u32(desc->c2);
                            n = (by - t3 - t4) * 128u + col * 4u;
                            valid = (n < b_count);
                            if (valid) {
                                const uint32_t c2_p = uniform_u32((b_count + 3u) & ~3u);
                                const uint32_t nw = uniform_u32(desc->k_pad >> 4);
                                const uint32_t w0_k = uniform_u32((nw * ks) / kMegaWaves);
                                const uint32_t w1_k = uniform_u32((nw * (ks + 1u)) / kMegaWaves);
                                const uint32_t* bp = reinterpret_cast<const uint32_t*>(desc->w_i2_va) +
                                    n + static_cast<uint64_t>(w0_k) * c2_p;
                                for (uint32_t wi = w0_k; wi < w1_k; ++wi) {
                                    const uint4 w = *reinterpret_cast<const uint4*>(bp);
                                    bp += c2_p;
                                    const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
                                    #pragma unroll
                                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                        const uint4 x4 = smem.hi2_sk.x_lds[wi * 2u + sub];
                                        const uint32_t sh_w = sub * 16u;
                                        #pragma unroll
                                        for (uint32_t j = 0u; j < 4u; ++j) {
                                            const uint32_t w16 = wa[j] >> sh_w;
                                            float c = acc[j];
                                            c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[w16 & 0xFu]), as_v2h(x4.x), c, false);
                                            c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 4) & 0xFu]), as_v2h(x4.y), c, false);
                                            c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 8) & 0xFu]), as_v2h(x4.z), c, false);
                                            c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 12) & 0xFu]), as_v2h(x4.w), c, false);
                                            acc[j] = c;
                                        }
                                    }
                                }
                            }
                        }

                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            smem.hi2_sk.kred[ks][j][col] = acc[j];
                        }
                        __syncthreads();

                        if (ks == 0u && valid) {
                            uint16_t* dst_out = (moe_part == 0u)
                                ? (reinterpret_cast<uint16_t*>(st->gu_va) + static_cast<uint64_t>(ek) * (2u * inter))
                                : (reinterpret_cast<uint16_t*>(st->expert_outs_va) + static_cast<uint64_t>(ek) * H);
                            const uint16_t* rsc = reinterpret_cast<const uint16_t*>(desc->row_scale_va);
                            const uint16_t* rid = reinterpret_cast<const uint16_t*>(desc->row_id_va);
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                if (n + j < b_count) {
                                    const uint32_t row = b_start + n + j;
                                    float tot = 0.0f;
                                    #pragma unroll
                                    for (uint32_t w = 0u; w < kMegaWaves; ++w) {
                                        tot += smem.hi2_sk.kred[w][j][col];
                                    }
                                    const float sc = h_bits2f(rsc[row]);
                                    const uint32_t phys_r = static_cast<uint32_t>(rid[row]);
                                    dst_out[phys_r] = f2h_bits(tot * sc);
                                }
                            }
                        }
                        __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }
            }

            // Stage E5: Weighted MoE sum + post_mlp_sconv + Residual Update
            {
                MEGA_PHASE_CTA_TID;
                const Hix2MegaState* __restrict__ st = uniform_st(state_va);
                const Hix2VisitDesc* vis = &reinterpret_cast<const Hix2VisitDesc*>(st->visits_va)[v];
                const Hix2LayerDesc* lay = uniform_lay(st, vis);
                const uint32_t seq_pos = s_loop.seq_pos;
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
                const bool cap = (s_loop.capture_taps != 0u && s_loop.taps_bf16_va != 0ull);
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    const float y = src_f[h] * inv * nw[h];
                    if (cap) {
                        store_slc_u16(&reinterpret_cast<uint16_t*>(s_loop.taps_bf16_va)[static_cast<uint64_t>(3u) * H + h], f2bf16_rtne_bits(y));
                    }
                    dst16[h] = f2h_bits(y);
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        // 3. LM Head GEMV (LDS-staged x, R=2 rows/wave) + Softcap(30) + Deterministic Argmax
        {
            MEGA_PHASE_WAVES;
            const Hix2MegaState* __restrict__ st = uniform_st(state_va);
            const uint32_t H = st->hidden_size;
            const uint32_t vocab_size = s_loop.vocab_size;
            const float softcap = s_loop.softcap;
            const uint32_t n_v4 = H >> 3;
            stage_x_v4(reinterpret_cast<const uint4*>(st->hq_va), n_v4, smem.gemv.xs4, tid);
            const uint4* w_base = reinterpret_cast<const uint4*>(st->lm_head_w_va);
            float* logits_dst = reinterpret_cast<float*>((s_loop.out_logits_va != 0ull) ? s_loop.out_logits_va : st->logits_va);
            const uint32_t n_pairs = (vocab_size + 1u) >> 1;

            float best_val = -1.0e30f;
            uint32_t best_idx = 0xFFFFFFFFu;
            #pragma nounroll
            for (uint32_t pair = global_wave; pair < n_pairs; pair += total_waves) {
                const uint32_t r0 = pair * 2u;
                const uint32_t r1 = r0 + 1u;
                const bool has1 = r1 < vocab_size;
                float a0, a1;
                dot2_f16_lds_r2<true>(
                    smem.gemv.xs4,
                    w_base + static_cast<uint64_t>(r0) * n_v4,
                    w_base + static_cast<uint64_t>(r1) * n_v4,
                    n_v4, lane, has1, a0, a1);
                if (lane == 0u) {
                    const float lg0 = (softcap > 0.0f) ? (tanhf(a0 / softcap) * softcap) : a0;
                    store_slc_f32(&logits_dst[r0], lg0);
                    if (lg0 > best_val || (lg0 == best_val && r0 < best_idx)) {
                        best_val = lg0;
                        best_idx = r0;
                    }
                    if (has1) {
                        const float lg1 = (softcap > 0.0f) ? (tanhf(a1 / softcap) * softcap) : a1;
                        store_slc_f32(&logits_dst[r1], lg1);
                        if (lg1 > best_val || (lg1 == best_val && r1 < best_idx)) {
                            best_val = lg1;
                            best_idx = r1;
                        }
                    }
                }
            }
            __syncthreads();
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

        if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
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
