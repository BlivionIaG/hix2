#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kDecodeThreads = 64;
using v2h = __fp16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v2h as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ float half_bits_to_float(uint16_t bits) {
    return __half2float(__builtin_bit_cast(__half, bits));
}

__device__ __forceinline__ uint16_t float_to_half_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ uint32_t decode_i3_pair(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = __builtin_amdgcn_perm(pos_hi, pos_lo, m_sel);
    const uint32_t n = __builtin_amdgcn_perm(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                           ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return __builtin_amdgcn_perm(n, p, s_sel);
}

__device__ __forceinline__ float dot8_i3_perm(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    float acc) {
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xa.x), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xa.y), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xa.z), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xa.w), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xb.x), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 20, s16 >> 10, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xb.y), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 24, s16 >> 12, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xb.z), acc, false);
    acc = __builtin_amdgcn_fdot2(
        as_v2h(decode_i3_pair(w >> 28, s16 >> 14, pos_lo, pos_hi, neg_lo, neg_hi)),
        as_v2h(xb.w), acc, false);
    return acc;
}

extern "C" __global__ __launch_bounds__(kDecodeThreads)
void hix2_hi2_gemv_f16(
    const uint16_t* __restrict__ x_rot,
    const uint32_t* __restrict__ w_i3,
    const uint32_t* __restrict__ w_i4,
    const uint32_t* __restrict__ w_i2,
    const uint16_t* __restrict__ row_scale,
    const uint16_t* __restrict__ row_id,
    const uint16_t* __restrict__ cb2,
    const uint16_t* __restrict__ cb4,
    uint16_t* __restrict__ out,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    uint32_t m_tokens,
    uint32_t r_total,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t k_pad) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ union {
        uint32_t i4[256];
        uint2 i2[256];
    } lds;

    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= m_tokens) {
        return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles3 = (c3 + 63u) / 64u;
    const uint32_t tiles4 = (c4 + 63u) / 64u;

    const uint16_t* __restrict__ x_row = x_rot + static_cast<uint64_t>(m) * k_pad;
    const uint4* __restrict__ x_v4 = reinterpret_cast<const uint4*>(x_row);

    float acc = 0.0f;
    uint32_t global_bucket_r = 0u;

    if (bx < tiles3) {
        // Homogeneous INT3 bucket: zero-LDS v_perm_b32 + v_dot2_f32_f16
        const uint32_t r = bx * 64u + tid;
        if (r >= c3) {
            return;
        }
        global_bucket_r = r;
        const uint32_t ng = k_pad / 32u;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint64_t p0_idx = static_cast<uint64_t>(g * 3u + 0u) * c3 + r;
            const uint64_t p1_idx = static_cast<uint64_t>(g * 3u + 1u) * c3 + r;
            const uint64_t p2_idx = static_cast<uint64_t>(g * 3u + 2u) * c3 + r;
            const uint32_t w0 = __builtin_nontemporal_load(w_i3 + p0_idx);
            const uint32_t w1 = __builtin_nontemporal_load(w_i3 + p1_idx);
            const uint32_t s32 = __builtin_nontemporal_load(w_i3 + p2_idx);
            const uint4 xa = x_v4[g * 4u + 0u];
            const uint4 xb = x_v4[g * 4u + 1u];
            const uint4 xc = x_v4[g * 4u + 2u];
            const uint4 xd = x_v4[g * 4u + 3u];
            acc = dot8_i3_perm(
                w0, s32, xa, xb, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc);
            acc = dot8_i3_perm(
                w1, s32 >> 16, xc, xd, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc);
        }
    } else if (bx < tiles3 + tiles4) {
        // Homogeneous INT4 bucket: 1-barrier 256-entry LDS LUT
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += kDecodeThreads) {
            const uint32_t c0 = cb4[t & 0xFu];
            const uint32_t c1 = cb4[t >> 4];
            lds.i4[t] = c0 | (c1 << 16);
        }
        __syncthreads();

        const uint32_t r = (bx - tiles3) * 64u + tid;
        if (r >= c4) {
            return;
        }
        global_bucket_r = c3 + r;
        const uint32_t nw = k_pad / 8u;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(
                w_i4 + static_cast<uint64_t>(wi) * c4 + r);
            const uint4 x4 = x_v4[wi];
            acc = __builtin_amdgcn_fdot2(as_v2h(lds.i4[w & 0xFFu]), as_v2h(x4.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds.i4[(w >> 8) & 0xFFu]), as_v2h(x4.y), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds.i4[(w >> 16) & 0xFFu]), as_v2h(x4.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(lds.i4[w >> 24]), as_v2h(x4.w), acc, false);
        }
    } else {
        // Homogeneous INT2 bucket: 1-barrier 256-entry LDS LUT (4 weights per lookup)
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += kDecodeThreads) {
            const uint32_t e0 = cb2[t & 3u];
            const uint32_t e1 = cb2[(t >> 2) & 3u];
            const uint32_t e2 = cb2[(t >> 4) & 3u];
            const uint32_t e3 = cb2[(t >> 6) & 3u];
            lds.i2[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
        }
        __syncthreads();

        const uint32_t r = (bx - tiles3 - tiles4) * 64u + tid;
        if (r >= c2) {
            return;
        }
        global_bucket_r = c3 + c4 + r;
        const uint32_t nw = k_pad / 16u;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(
                w_i2 + static_cast<uint64_t>(wi) * c2 + r);
            const uint4 x4_lo = x_v4[wi * 2u + 0u];
            const uint4 x4_hi = x_v4[wi * 2u + 1u];

            const uint2 d0 = lds.i2[w & 0xFFu];
            acc = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x4_lo.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x4_lo.y), acc, false);

            const uint2 d1 = lds.i2[(w >> 8) & 0xFFu];
            acc = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x4_lo.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x4_lo.w), acc, false);

            const uint2 d2 = lds.i2[(w >> 16) & 0xFFu];
            acc = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x4_hi.x), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x4_hi.y), acc, false);

            const uint2 d3 = lds.i2[w >> 24];
            acc = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x4_hi.z), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x4_hi.w), acc, false);
        }
    }

    const float sc = half_bits_to_float(row_scale[global_bucket_r]);
    const uint32_t dst_row = static_cast<uint32_t>(row_id[global_bucket_r]);
    out[static_cast<uint64_t>(m) * r_total + dst_row] = float_to_half_bits(acc * sc);
#endif
}
