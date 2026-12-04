#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "hix2_rdna.h"

static constexpr int HIX2_WAVE_SIZE = 32;

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using v4u32 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v2h hix2_as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ uint16_t hix2_f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float hix2_h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float hix2_round_f16_f(float v) {
    return hix2_h_bits2f(hix2_f2h_bits(v));
}

__device__ __forceinline__ uint32_t hix2_pack_h2_bits(float lo, float hi) {
    return static_cast<uint32_t>(hix2_f2h_bits(lo)) |
           (static_cast<uint32_t>(hix2_f2h_bits(hi)) << 16);
}

__device__ __forceinline__ void hix2_unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = hix2_h_bits2f(static_cast<uint16_t>(word & 0xFFFFu));
    hi = hix2_h_bits2f(static_cast<uint16_t>(word >> 16));
}

__device__ __forceinline__ uint16_t hix2_f2bf16_rtne_bits(float v) {
    uint32_t bits = __builtin_bit_cast(uint32_t, v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

template <int Mask>
__device__ __forceinline__ float hix2_shfl_xor_f32(float v) {
#if defined(HIX2_RDNA)
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
#else
    return __shfl_xor(v, Mask, HIX2_WAVE_SIZE);
#endif
}

template <int Mask>
__device__ __forceinline__ int hix2_shfl_xor_i32(int v) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1F);
#else
    return __shfl_xor(v, Mask, HIX2_WAVE_SIZE);
#endif
}

template <int Mask>
__device__ __forceinline__ uint32_t hix2_shfl_xor_u32(uint32_t v) {
#if defined(HIX2_RDNA)
    return static_cast<uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(v), (Mask << 10) | 0x1F));
#else
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Mask, HIX2_WAVE_SIZE));
#endif
}

__device__ __forceinline__ float hix2_wave_sum_f32(float v) {
    v += hix2_shfl_xor_f32<16>(v);
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float hix2_wave_max_f32(float v) {
    v = fmaxf(v, hix2_shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t hix2_v_perm_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(HIX2_RDNA)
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

__device__ __forceinline__ float hix2_dot2_u32(uint32_t a, uint32_t b, float acc) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_fdot2(hix2_as_v2h(a), hix2_as_v2h(b), acc, false);
#else
    float a0, a1, b0, b1;
    hix2_unpack_h2_word(a, a0, a1);
    hix2_unpack_h2_word(b, b0, b1);
    return acc + a0 * b0 + a1 * b1;
#endif
}

__device__ __forceinline__ uint32_t hix2_readfirst_u32(uint32_t v) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ void hix2_store_nt_f32(float* p, float v) {
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(p)));
#else
    *p = v;
#endif
}

__device__ __forceinline__ void hix2_store_nt_f4(float* p, float a, float b, float c, float d) {
    const f32x4 v = f32x4{a, b, c, d};
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(f32x4)>(reinterpret_cast<uint64_t>(p)));
#else
    *reinterpret_cast<f32x4*>(p) = v;
#endif
}

__device__ __forceinline__ uint4 hix2_load_uint4_slc(const uint4* __restrict__ p, uint32_t use_slc) {
#if defined(HIX2_RDNA)
    if (use_slc != 0u) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    (void)use_slc;
    return *p;
}

__device__ __forceinline__ float hix2_block_sum_256_f32(float v, float* lds_red) {
    v = hix2_wave_sum_f32(v);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (HIX2_WAVE_SIZE - 1);
    const int wave = tid >> 5;
    __syncthreads();
    if (lane == 0) {
        lds_red[wave] = v;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        acc += lds_red[w];
    }
    return acc;
}
