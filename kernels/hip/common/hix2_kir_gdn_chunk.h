#pragma once

#include "hix2_common.h"

namespace hix2_kir {

// 32x32 block-lower-triangular unit-diagonal Schur inversion in LDS:
//   input:  s_m[32][LdM] strictly lower triangular (L)
//   output: s_m[32][LdM] = (I + L)^(-1) (unit lower triangular, FP32)
// Assumes 256 threads (8 waves x 32 lanes). Uses 4 waves for 8x8 diagonal
// blocks while waves 4..7 run `epilogue_fn(wave - 4u, lane)` concurrently.
template <uint32_t LdM, typename EpilogueFn>
__device__ __forceinline__ void gdn_chunk_schur_inv_32(
    float (*s_m)[LdM],
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    EpilogueFn&& epilogue_fn) {
    if (wave < 4u) {
        const uint32_t row_off = wave * 8u;
        if (lane < 8u) s_m[row_off + lane][row_off + lane] = 1.0f;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        for (uint32_t i = 1u; i < 8u; ++i) {
            if (lane < i) {
                const uint32_t r = row_off + i;
                const uint32_t c = row_off + lane;
                float acc = -s_m[r][c];
                for (uint32_t m = lane + 1u; m < i; ++m) {
                    acc -= s_m[r][row_off + m] * s_m[row_off + m][c];
                }
                s_m[r][c] = acc;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    } else {
        epilogue_fn(wave - 4u, lane);
    }
    kir_lds_barrier();

    if (tid < 128u) {
        const uint32_t blk = tid >> 6;
        const uint32_t r = (tid >> 3) & 7u;
        const uint32_t c = tid & 7u;
        const uint32_t row_src = (blk == 0u) ? 8u : 24u;
        const uint32_t col_src = (blk == 0u) ? 0u : 16u;
        float x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            x += s_m[row_src + r][col_src + k] * s_m[col_src + k][col_src + c];
        }
        s_m[blk * 8u + r][16u + c] = x;
    }
    kir_lds_barrier();

    if (tid < 128u) {
        const uint32_t blk = tid >> 6;
        const uint32_t r = (tid >> 3) & 7u;
        const uint32_t c = tid & 7u;
        const uint32_t row_src = (blk == 0u) ? 8u : 24u;
        const uint32_t col_src = (blk == 0u) ? 0u : 16u;
        float t_val = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            t_val -= s_m[row_src + r][row_src + k] * s_m[blk * 8u + k][16u + c];
        }
        s_m[row_src + r][col_src + c] = t_val;
    }
    kir_lds_barrier();

    {
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        float x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            x += s_m[16u + r][k] * s_m[k][c];
        }
        s_m[r][16u + c] = x;
    }
    kir_lds_barrier();

    {
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        float t_val = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t_val -= s_m[16u + r][16u + k] * s_m[k][16u + c];
        }
        s_m[16u + r][c] = t_val;
    }
    kir_lds_barrier();
}

// Pack a 32x32 FP32 lower-triangular matrix A[r][c] into half2 pairs
// s_a_h2[r][j/2] = half2(A[r][j]*inv_s, A[r][j+1]*inv_s) with a single
// block-wide amax scale so dynamic ranges outside FP16 stay exact.
// Returns the unscale factor `a_scale` (0.0f if matrix is identically zero;
// negative sentinel -1.0f if non-finite/extreme -> caller uses FP32 path).
template <uint32_t LdA>
__device__ __forceinline__ float gdn_chunk_pack_a32_h2(
    const float (*s_a)[LdA],
    uint32_t (*s_a_h2)[16],
    float* s_red8,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane) {
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const float v = (c <= r) ? fabsf(s_a[r][c]) : 0.0f;
        amax = fmaxf(amax, v);
    }
    amax = hix2_wave_max_f32(amax);
    if (lane == 0u) s_red8[wave] = amax;
    kir_lds_barrier();
    float m_all = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) m_all = fmaxf(m_all, s_red8[w]);
    if (m_all == 0.0f) return 0.0f;
    if (!(m_all > 1.0e-30f && m_all < 1.0e30f)) return -1.0f;
    const float inv_s = 1.0f / m_all;
    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t r = idx >> 4;
        const uint32_t jp = idx & 15u;
        const uint32_t j = jp * 2u;
        const float a0 = (j <= r) ? (s_a[r][j] * inv_s) : 0.0f;
        const float a1 = (j + 1u <= r) ? (s_a[r][j + 1u] * inv_s) : 0.0f;
        s_a_h2[r][jp] = hix2_pack_h2_bits(a0, a1);
    }
    return m_all;
}

// Compute 4 output rows x 4 columns (d4..d4+3) for one wave of the 32x32 @ 32x128
// lower-triangular matmul using v_dot2_f32_f16 (half2).
// s_a_h2[32][16] holds packed (j, j+1) row pairs scaled by 1/a_scale.
// s_b_t[16][32][4] holds packed (j, j+1) col pairs for lane=d4/4 scaled by 1/b_scale.
__device__ __forceinline__ void gdn_chunk_mm32x128_dot2_f16(
    const uint32_t (*s_a_h2)[16],
    const uint32_t (*s_b_t)[32][4],
    uint32_t wave,
    uint32_t lane,
    const uint32_t (&row_a)[2],
    const uint32_t (&row_b)[2],
    uint32_t j_end,
    float unscale,
    f32x4 (&suma)[2],
    f32x4 (&sumb)[2]) {
    const uint32_t jp_lim1 = (j_end < 15u) ? (j_end >> 1) : 7u;
    const uint32_t jp_end = j_end >> 1;
    (void)wave;
    #pragma unroll 2
    for (uint32_t jp = 0u; jp <= jp_lim1; ++jp) {
        const uint4 bv = *reinterpret_cast<const uint4*>(&s_b_t[jp][lane][0]);
        const uint32_t a00 = s_a_h2[row_a[0]][jp];
        const uint32_t a01 = s_a_h2[row_a[1]][jp];
        const uint32_t b00 = s_a_h2[row_b[0]][jp];
        const uint32_t b01 = s_a_h2[row_b[1]][jp];
        __builtin_amdgcn_sched_barrier(0);
        suma[0][0] = hix2_dot2_u32(a00, bv.x, suma[0][0]);
        suma[0][1] = hix2_dot2_u32(a00, bv.y, suma[0][1]);
        suma[0][2] = hix2_dot2_u32(a00, bv.z, suma[0][2]);
        suma[0][3] = hix2_dot2_u32(a00, bv.w, suma[0][3]);
        suma[1][0] = hix2_dot2_u32(a01, bv.x, suma[1][0]);
        suma[1][1] = hix2_dot2_u32(a01, bv.y, suma[1][1]);
        suma[1][2] = hix2_dot2_u32(a01, bv.z, suma[1][2]);
        suma[1][3] = hix2_dot2_u32(a01, bv.w, suma[1][3]);
        sumb[0][0] = hix2_dot2_u32(b00, bv.x, sumb[0][0]);
        sumb[0][1] = hix2_dot2_u32(b00, bv.y, sumb[0][1]);
        sumb[0][2] = hix2_dot2_u32(b00, bv.z, sumb[0][2]);
        sumb[0][3] = hix2_dot2_u32(b00, bv.w, sumb[0][3]);
        sumb[1][0] = hix2_dot2_u32(b01, bv.x, sumb[1][0]);
        sumb[1][1] = hix2_dot2_u32(b01, bv.y, sumb[1][1]);
        sumb[1][2] = hix2_dot2_u32(b01, bv.z, sumb[1][2]);
        sumb[1][3] = hix2_dot2_u32(b01, bv.w, sumb[1][3]);
    }
    if (j_end >= 16u) {
        #pragma unroll 2
        for (uint32_t jp = 8u; jp <= jp_end; ++jp) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_b_t[jp][lane][0]);
            const uint32_t b00 = s_a_h2[row_b[0]][jp];
            const uint32_t b01 = s_a_h2[row_b[1]][jp];
            __builtin_amdgcn_sched_barrier(0);
            sumb[0][0] = hix2_dot2_u32(b00, bv.x, sumb[0][0]);
            sumb[0][1] = hix2_dot2_u32(b00, bv.y, sumb[0][1]);
            sumb[0][2] = hix2_dot2_u32(b00, bv.z, sumb[0][2]);
            sumb[0][3] = hix2_dot2_u32(b00, bv.w, sumb[0][3]);
            sumb[1][0] = hix2_dot2_u32(b01, bv.x, sumb[1][0]);
            sumb[1][1] = hix2_dot2_u32(b01, bv.y, sumb[1][1]);
            sumb[1][2] = hix2_dot2_u32(b01, bv.z, sumb[1][2]);
            sumb[1][3] = hix2_dot2_u32(b01, bv.w, sumb[1][3]);
        }
    }
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        suma[p] *= unscale;
        sumb[p] *= unscale;
    }
}

// Compute block-wide max-abs over 4 f32x4 rows/wave (total 32x128 tensor in regs)
// and return unscale factor. Same safe bounds (0.0 -> zero, <0 -> FP32 fallback).
__device__ __forceinline__ float gdn_chunk_scale_reg32x128(
    const f32x4 (&r0)[2],
    const f32x4 (&r1)[2],
    float* s_red8,
    uint32_t wave,
    uint32_t lane) {
    float am = 0.0f;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            am = fmaxf(am, fabsf(r0[p][c]));
            am = fmaxf(am, fabsf(r1[p][c]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_red8[wave] = am;
    kir_lds_barrier();
    float m_all = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) m_all = fmaxf(m_all, s_red8[w]);
    if (m_all == 0.0f) return 0.0f;
    if (!(m_all > 1.0e-30f && m_all < 1.0e30f)) return -1.0f;
    return m_all;
}

// Transpose-pack 4 FP32 rows held by one wave into s_b_t[jp][lane][0..3] half2 pairs.
// Caller maps rows `row_a[p]` (p*8+wave) and `row_b[p]` (31-p*8-wave) — note wave 0..7
// owns even/odd row pairs (row_a[0]=wave, row_b[0]=31-wave, etc.). Since lane pairs
// aren't adjacent rows, write via a compact 2-step pack using __shfl_xor? No:
// even simpler! Wave w writes even/odd row half into uint16_t view of s_b_t!
// Each row r writes to half slot (r & 1) of s_b_t[r >> 1][lane][c] (disjoint 16-bit writes,
// or 32-bit pack via s_f32).
__device__ __forceinline__ void gdn_chunk_store_bt_h2(
    uint32_t (*s_b_t)[32][4],
    uint32_t lane,
    uint32_t row,
    bool act,
    const f32x4& v,
    float inv_s) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(&s_b_t[row >> 1][lane][0]);
    const uint32_t h = row & 1u;
    if (act) {
        dst16[0u + h] = hix2_f2h_bits(v[0] * inv_s);
        dst16[2u + h] = hix2_f2h_bits(v[1] * inv_s);
        dst16[4u + h] = hix2_f2h_bits(v[2] * inv_s);
        dst16[6u + h] = hix2_f2h_bits(v[3] * inv_s);
    } else {
        dst16[0u + h] = 0u;
        dst16[2u + h] = 0u;
        dst16[4u + h] = 0u;
        dst16[6u + h] = 0u;
    }
}

}  // namespace hix2_kir
