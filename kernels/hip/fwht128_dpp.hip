#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr int kXformWaves = 2;
static constexpr int kXformThreads = kXformWaves * kWave;

__device__ __forceinline__ uint32_t pw_sbit(uint32_t seed, uint32_t idx) {
    return ((seed ^ idx) * HIX2_HASH_MUL) & 0x80000000u;
}

__device__ __forceinline__ float xor_sign(float v, uint32_t sbit) {
    return __uint_as_float(__float_as_uint(v) ^ sbit);
}

__device__ __forceinline__ void fwht128_wave32(
    float v0, float v1, float v2, float v3, int lane,
    float& r0, float& r1, float& r2, float& r3) {
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    float b0 = a0 + a2;
    float b1 = a1 + a3;
    float b2 = a0 - a2;
    float b3 = a1 - a3;

    #pragma unroll
    for (int bit = 1; bit < kWave; bit <<= 1) {
        const float sgn = (lane & bit) ? -1.0f : 1.0f;
        b0 = sgn * b0 + __shfl_xor(b0, bit, kWave);
        b1 = sgn * b1 + __shfl_xor(b1, bit, kWave);
        b2 = sgn * b2 + __shfl_xor(b2, bit, kWave);
        b3 = sgn * b3 + __shfl_xor(b3, bit, kWave);
    }

    constexpr float inv_sqrt128 = 0.08838834764831844f;
    r0 = b0 * inv_sqrt128;
    r1 = b1 * inv_sqrt128;
    r2 = b2 * inv_sqrt128;
    r3 = b3 * inv_sqrt128;
}

extern "C" __global__ __launch_bounds__(kXformThreads)
void hix2_fwht128_f16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t num_tiles,
    uint32_t col_off,
    uint32_t seed) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_idx =
        static_cast<uint32_t>(blockIdx.x) * kXformWaves +
        (static_cast<uint32_t>(threadIdx.x) / kWave);
    if (wave_idx >= num_tiles) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const uint32_t base_col = (wave_idx * HIX2_TILE) + static_cast<uint32_t>(lane * 4);

    const uint2 raw = *reinterpret_cast<const uint2*>(x + base_col);
    const __half2 h01 = __builtin_bit_cast(__half2, raw.x);
    const __half2 h23 = __builtin_bit_cast(__half2, raw.y);

    const uint32_t g_col = col_off + base_col;
    const float v0 = xor_sign(__half2float(__low2half(h01)), pw_sbit(seed, g_col + 0u));
    const float v1 = xor_sign(__half2float(__high2half(h01)), pw_sbit(seed, g_col + 1u));
    const float v2 = xor_sign(__half2float(__low2half(h23)), pw_sbit(seed, g_col + 2u));
    const float v3 = xor_sign(__half2float(__high2half(h23)), pw_sbit(seed, g_col + 3u));

    float r0, r1, r2, r3;
    fwht128_wave32(v0, v1, v2, v3, lane, r0, r1, r2, r3);

    const __half2 o01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
    const __half2 o23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
    uint2 out;
    out.x = __builtin_bit_cast(uint32_t, o01);
    out.y = __builtin_bit_cast(uint32_t, o23);
    *reinterpret_cast<uint2*>(y + base_col) = out;
#endif
}
