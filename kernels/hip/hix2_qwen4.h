#pragma once

#include "hix2_common.h"

__device__ __forceinline__ void hix2_apply_partial_neox_rope_128(
    const float* s_in,
    uint32_t dim,
    uint32_t tid,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta,
    float& out0,
    float& out1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        out0 = s_in[tid] * cs - s_in[tid + half] * sn;
    } else if (tid < rotary_dim) {
        const uint32_t j = tid - half;
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        out0 = s_in[j] * sn + s_in[j + half] * cs;
    } else {
        out0 = s_in[tid];
    }
    if (dim > 128u) {
        out1 = s_in[tid + 128u];
    }
}

__device__ __forceinline__ uint32_t hix2_nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, v);
}
