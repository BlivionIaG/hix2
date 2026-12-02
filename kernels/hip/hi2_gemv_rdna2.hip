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

__device__ __forceinline__ uint32_t decode_i3_pair_sym(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = __builtin_amdgcn_perm(pos_hi, pos_lo, m_sel);
    const uint32_t sign_xor = ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    return p ^ sign_xor;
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

__device__ __forceinline__ float dot8_i3_perm_sym(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w, s16, pos_lo, pos_hi)), as_v2h(xa.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 4, s16 >> 2, pos_lo, pos_hi)), as_v2h(xa.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 8, s16 >> 4, pos_lo, pos_hi)), as_v2h(xa.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 12, s16 >> 6, pos_lo, pos_hi)), as_v2h(xa.w), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 16, s16 >> 8, pos_lo, pos_hi)), as_v2h(xb.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 20, s16 >> 10, pos_lo, pos_hi)), as_v2h(xb.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 24, s16 >> 12, pos_lo, pos_hi)), as_v2h(xb.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair_sym(w >> 28, s16 >> 14, pos_lo, pos_hi)), as_v2h(xb.w), acc, false);
    return acc;
}

__device__ __forceinline__ void decode8_i3(
    const uint32_t w,
    const uint32_t s16,
    const bool sym,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    uint32_t (&d)[8]) {
    if (sym) {
        d[0] = decode_i3_pair_sym(w, s16, pos_lo, pos_hi);
        d[1] = decode_i3_pair_sym(w >> 4, s16 >> 2, pos_lo, pos_hi);
        d[2] = decode_i3_pair_sym(w >> 8, s16 >> 4, pos_lo, pos_hi);
        d[3] = decode_i3_pair_sym(w >> 12, s16 >> 6, pos_lo, pos_hi);
        d[4] = decode_i3_pair_sym(w >> 16, s16 >> 8, pos_lo, pos_hi);
        d[5] = decode_i3_pair_sym(w >> 20, s16 >> 10, pos_lo, pos_hi);
        d[6] = decode_i3_pair_sym(w >> 24, s16 >> 12, pos_lo, pos_hi);
        d[7] = decode_i3_pair_sym(w >> 28, s16 >> 14, pos_lo, pos_hi);
    } else {
        d[0] = decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi);
        d[1] = decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi);
        d[2] = decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi);
        d[3] = decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi);
        d[4] = decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi);
        d[5] = decode_i3_pair(w >> 20, s16 >> 10, pos_lo, pos_hi, neg_lo, neg_hi);
        d[6] = decode_i3_pair(w >> 24, s16 >> 12, pos_lo, pos_hi, neg_lo, neg_hi);
        d[7] = decode_i3_pair(w >> 28, s16 >> 14, pos_lo, pos_hi, neg_lo, neg_hi);
    }
}

__device__ __forceinline__ float dot8_decoded(
    const uint32_t (&d)[8],
    const uint4 xa,
    const uint4 xb,
    float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(d[0]), as_v2h(xa.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[1]), as_v2h(xa.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[2]), as_v2h(xa.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[3]), as_v2h(xa.w), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[4]), as_v2h(xb.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[5]), as_v2h(xb.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[6]), as_v2h(xb.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(d[7]), as_v2h(xb.w), acc, false);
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

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= m_tokens) {
        return;
    }
    const uint32_t rem_m = m_tokens - m_base;
    const uint32_t n_m = rem_m < 4u ? rem_m : 4u;
    const uint32_t v4_stride = k_pad / 8u;
    const bool sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles3 = (c3 + 63u) / 64u;
    const uint32_t tiles4 = (c4 + 63u) / 64u;
    const uint32_t c3_p = (c3 + 3u) & ~3u;
    const uint32_t c4_p = (c4 + 3u) & ~3u;
    const uint32_t c2_p = (c2 + 3u) & ~3u;

    const uint4* __restrict__ x_v4 = reinterpret_cast<const uint4*>(
        x_rot + static_cast<uint64_t>(m_base) * k_pad);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    uint32_t global_bucket_r = 0u;

    if (bx < tiles3) {
        // Homogeneous INT3 bucket: zero-LDS v_perm_b32 (1-perm sym fast-path) + v_dot2_f32_f16
        const uint32_t r = bx * 64u + tid;
        if (r >= c3) {
            return;
        }
        global_bucket_r = r;
        const uint32_t ng = k_pad / 32u;
        if (n_m == 1u) {
            if (sym) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                    const uint4 xa = x_v4[g * 4u + 0u];
                    const uint4 xb = x_v4[g * 4u + 1u];
                    const uint4 xc = x_v4[g * 4u + 2u];
                    const uint4 xd = x_v4[g * 4u + 3u];
                    acc0 = dot8_i3_perm_sym(w0, s32, xa, xb, cb3_pos_lo, cb3_pos_hi, acc0);
                    acc0 = dot8_i3_perm_sym(w1, s32 >> 16, xc, xd, cb3_pos_lo, cb3_pos_hi, acc0);
                }
            } else {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                    const uint4 xa = x_v4[g * 4u + 0u];
                    const uint4 xb = x_v4[g * 4u + 1u];
                    const uint4 xc = x_v4[g * 4u + 2u];
                    const uint4 xd = x_v4[g * 4u + 3u];
                    acc0 = dot8_i3_perm(w0, s32, xa, xb, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc0);
                    acc0 = dot8_i3_perm(w1, s32 >> 16, xc, xd, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc0);
                }
            }
        } else {
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                uint32_t d[8];
                decode8_i3(w0, s32, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = dot8_decoded(d, x_v4[0u * v4_stride + g * 4u + 0u], x_v4[0u * v4_stride + g * 4u + 1u], acc0);
                acc1 = dot8_decoded(d, x_v4[1u * v4_stride + g * 4u + 0u], x_v4[1u * v4_stride + g * 4u + 1u], acc1);
                if (n_m > 2u) acc2 = dot8_decoded(d, x_v4[2u * v4_stride + g * 4u + 0u], x_v4[2u * v4_stride + g * 4u + 1u], acc2);
                if (n_m > 3u) acc3 = dot8_decoded(d, x_v4[3u * v4_stride + g * 4u + 0u], x_v4[3u * v4_stride + g * 4u + 1u], acc3);
                decode8_i3(w1, s32 >> 16, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = dot8_decoded(d, x_v4[0u * v4_stride + g * 4u + 2u], x_v4[0u * v4_stride + g * 4u + 3u], acc0);
                acc1 = dot8_decoded(d, x_v4[1u * v4_stride + g * 4u + 2u], x_v4[1u * v4_stride + g * 4u + 3u], acc1);
                if (n_m > 2u) acc2 = dot8_decoded(d, x_v4[2u * v4_stride + g * 4u + 2u], x_v4[2u * v4_stride + g * 4u + 3u], acc2);
                if (n_m > 3u) acc3 = dot8_decoded(d, x_v4[3u * v4_stride + g * 4u + 2u], x_v4[3u * v4_stride + g * 4u + 3u], acc3);
            }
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
        if (n_m == 1u) {
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = __builtin_nontemporal_load(w_i4 + static_cast<uint64_t>(wi) * c4_p + r);
                const uint4 x0 = x_v4[wi];
                acc0 = __builtin_amdgcn_fdot2(as_v2h(lds.i4[w & 0xFFu]), as_v2h(x0.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(lds.i4[(w >> 8) & 0xFFu]), as_v2h(x0.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(lds.i4[(w >> 16) & 0xFFu]), as_v2h(x0.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(lds.i4[w >> 24]), as_v2h(x0.w), acc0, false);
            }
        } else {
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = __builtin_nontemporal_load(w_i4 + static_cast<uint64_t>(wi) * c4_p + r);
                const v2h d0 = as_v2h(lds.i4[w & 0xFFu]);
                const v2h d1 = as_v2h(lds.i4[(w >> 8) & 0xFFu]);
                const v2h d2 = as_v2h(lds.i4[(w >> 16) & 0xFFu]);
                const v2h d3 = as_v2h(lds.i4[w >> 24]);

                const uint4 x0 = x_v4[wi];
                acc0 = __builtin_amdgcn_fdot2(d0, as_v2h(x0.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(d1, as_v2h(x0.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(d2, as_v2h(x0.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(d3, as_v2h(x0.w), acc0, false);
                const uint4 x1 = x_v4[1u * v4_stride + wi];
                acc1 = __builtin_amdgcn_fdot2(d0, as_v2h(x1.x), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(d1, as_v2h(x1.y), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(d2, as_v2h(x1.z), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(d3, as_v2h(x1.w), acc1, false);
                if (n_m > 2u) {
                    const uint4 x2 = x_v4[2u * v4_stride + wi];
                    acc2 = __builtin_amdgcn_fdot2(d0, as_v2h(x2.x), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(d1, as_v2h(x2.y), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(d2, as_v2h(x2.z), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(d3, as_v2h(x2.w), acc2, false);
                }
                if (n_m > 3u) {
                    const uint4 x3 = x_v4[3u * v4_stride + wi];
                    acc3 = __builtin_amdgcn_fdot2(d0, as_v2h(x3.x), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(d1, as_v2h(x3.y), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(d2, as_v2h(x3.z), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(d3, as_v2h(x3.w), acc3, false);
                }
            }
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
        if (n_m == 1u) {
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = __builtin_nontemporal_load(w_i2 + static_cast<uint64_t>(wi) * c2_p + r);
                const uint4 x0_lo = x_v4[wi * 2u + 0u];
                const uint4 x0_hi = x_v4[wi * 2u + 1u];
                const uint2 d0 = lds.i2[w & 0xFFu];
                const uint2 d1 = lds.i2[(w >> 8) & 0xFFu];
                const uint2 d2 = lds.i2[(w >> 16) & 0xFFu];
                const uint2 d3 = lds.i2[w >> 24];
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x0_lo.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x0_lo.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x0_lo.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x0_lo.w), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x0_hi.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x0_hi.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x0_hi.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x0_hi.w), acc0, false);
            }
        } else {
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = __builtin_nontemporal_load(w_i2 + static_cast<uint64_t>(wi) * c2_p + r);
                const uint2 d0 = lds.i2[w & 0xFFu];
                const uint2 d1 = lds.i2[(w >> 8) & 0xFFu];
                const uint2 d2 = lds.i2[(w >> 16) & 0xFFu];
                const uint2 d3 = lds.i2[w >> 24];

                const uint4 x0_lo = x_v4[wi * 2u + 0u];
                const uint4 x0_hi = x_v4[wi * 2u + 1u];
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x0_lo.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x0_lo.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x0_lo.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x0_lo.w), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x0_hi.x), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x0_hi.y), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x0_hi.z), acc0, false);
                acc0 = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x0_hi.w), acc0, false);

                const uint4 x1_lo = x_v4[1u * v4_stride + wi * 2u + 0u];
                const uint4 x1_hi = x_v4[1u * v4_stride + wi * 2u + 1u];
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x1_lo.x), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x1_lo.y), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x1_lo.z), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x1_lo.w), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x1_hi.x), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x1_hi.y), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x1_hi.z), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x1_hi.w), acc1, false);
                if (n_m > 2u) {
                    const uint4 x2_lo = x_v4[2u * v4_stride + wi * 2u + 0u];
                    const uint4 x2_hi = x_v4[2u * v4_stride + wi * 2u + 1u];
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x2_lo.x), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x2_lo.y), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x2_lo.z), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x2_lo.w), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x2_hi.x), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x2_hi.y), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x2_hi.z), acc2, false);
                    acc2 = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x2_hi.w), acc2, false);
                }
                if (n_m > 3u) {
                    const uint4 x3_lo = x_v4[3u * v4_stride + wi * 2u + 0u];
                    const uint4 x3_hi = x_v4[3u * v4_stride + wi * 2u + 1u];
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d0.x), as_v2h(x3_lo.x), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d0.y), as_v2h(x3_lo.y), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d1.x), as_v2h(x3_lo.z), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d1.y), as_v2h(x3_lo.w), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d2.x), as_v2h(x3_hi.x), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d2.y), as_v2h(x3_hi.y), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d3.x), as_v2h(x3_hi.z), acc3, false);
                    acc3 = __builtin_amdgcn_fdot2(as_v2h(d3.y), as_v2h(x3_hi.w), acc3, false);
                }
            }
        }
    }

    const float sc = half_bits_to_float(row_scale[global_bucket_r]);
    const uint32_t dst_row = static_cast<uint32_t>(row_id[global_bucket_r]);
    out[static_cast<uint64_t>(m_base + 0u) * r_total + dst_row] = float_to_half_bits(acc0 * sc);
    if (n_m > 1u) out[static_cast<uint64_t>(m_base + 1u) * r_total + dst_row] = float_to_half_bits(acc1 * sc);
    if (n_m > 2u) out[static_cast<uint64_t>(m_base + 2u) * r_total + dst_row] = float_to_half_bits(acc2 * sc);
    if (n_m > 3u) out[static_cast<uint64_t>(m_base + 3u) * r_total + dst_row] = float_to_half_bits(acc3 * sc);
#endif
}
