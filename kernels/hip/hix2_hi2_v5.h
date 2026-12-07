#pragma once

#include "hix2_fwht.h"

// ---------------------------------------------------------------------------
// HI2 v5.0 (hi2v5) Zero-LDS Register Unpack & Transform Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hix2_v5_unpack_i2_4(
    const uint32_t w,
    const uint32_t cb2_i8,
    uint32_t (&q)[4]) {
    q[0] = hix2_v_perm_u32(cb2_i8, cb2_i8, w & 0x03030303u);
    q[1] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 2) & 0x03030303u);
    q[2] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 4) & 0x03030303u);
    q[3] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 6) & 0x03030303u);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_8(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[8]) {
    const uint32_t s0 = w0 & 0x07070707u;
    const uint32_t s1 = (w0 >> 3) & 0x07070707u;
    const uint32_t s2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    const uint32_t s3 = (w1 >> 1) & 0x07070707u;
    const uint32_t s4 = (w1 >> 4) & 0x07070707u;
    const uint32_t s5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    const uint32_t s6 = (w2 >> 2) & 0x07070707u;
    const uint32_t s7 = (w2 >> 5) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s2);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s3);
    q[4] = hix2_v_perm_u32(cb3_neg, cb3_pos, s4);
    q[5] = hix2_v_perm_u32(cb3_neg, cb3_pos, s5);
    q[6] = hix2_v_perm_u32(cb3_neg, cb3_pos, s6);
    q[7] = hix2_v_perm_u32(cb3_neg, cb3_pos, s7);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_lo(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s0 = w0 & 0x07070707u;
    const uint32_t s1 = (w0 >> 3) & 0x07070707u;
    const uint32_t s2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    const uint32_t s3 = (w1 >> 1) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s2);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s3);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_hi(
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s4 = (w1 >> 4) & 0x07070707u;
    const uint32_t s5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    const uint32_t s6 = (w2 >> 2) & 0x07070707u;
    const uint32_t s7 = (w2 >> 5) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s4);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s5);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s6);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s7);
}

__device__ __forceinline__ void hix2_v5_unpack_i4_2(
    const uint32_t w,
    const uint32_t cb0,
    const uint32_t cb1,
    const uint32_t cb2,
    const uint32_t cb3,
    uint32_t& q0,
    uint32_t& q1) {
    const uint32_t idx0 = w & 0x07070707u;
    const uint32_t lo0 = hix2_v_perm_u32(cb1, cb0, idx0);
    const uint32_t hi0 = hix2_v_perm_u32(cb3, cb2, idx0);
    const uint32_t sel0 = ((w >> 1) & 0x04040404u) | 0x03020100u;
    q0 = hix2_v_perm_u32(hi0, lo0, sel0);

    const uint32_t z1 = w >> 4;
    const uint32_t idx1 = z1 & 0x07070707u;
    const uint32_t lo1 = hix2_v_perm_u32(cb1, cb0, idx1);
    const uint32_t hi1 = hix2_v_perm_u32(cb3, cb2, idx1);
    const uint32_t sel1 = ((z1 >> 1) & 0x04040404u) | 0x03020100u;
    q1 = hix2_v_perm_u32(hi1, lo1, sel1);
}

__device__ __forceinline__ uint32_t hix2_v5_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
}

__device__ __forceinline__ uint16_t hix2_v5_scale_to_f16(
    int32_t acc,
    float rs,
    float xs) {
    float prod = static_cast<float>(acc) * (rs * xs);
    // Optimization barrier prevents LLVM from contracting acc1..3 / GEMM into
    // single-rounded v_fma_mixlo_f16 while leaving hoisted acc0 double-rounded
    // (v_mul_f32 + v_cvt_f16_f32), guaranteeing bitwise-identical chunked prefill.
    asm volatile("" : "+v"(prod));
    return hix2_f2h_bits(prod);
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float (*lds_fwht)[128]) {
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht[wave][lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p1 = wave ^ 1u;
        const bool hi1 = (wave & 1u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht[p1][lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi1 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in == 512u) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht[wave][lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p2 = wave ^ 2u;
        const bool hi2 = (wave & 2u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht[p2][lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi2 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in >= 256u) {
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t hix2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p,
    uint32_t use_slc) {
    (void)use_slc;
    return __builtin_nontemporal_load(p);
}
