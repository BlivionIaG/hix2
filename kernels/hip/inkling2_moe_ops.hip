#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr int kRouterThreads = 128;
static constexpr int kRouterWaves = kRouterThreads / kWave;
static constexpr int kSwiGluThreads = 256;

__device__ __forceinline__ uint16_t f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, kWave);
    }
    return v;
}

extern "C" __global__ __launch_bounds__(kRouterThreads)
void hix2_moe_router_topk8_f32(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w_router,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float route_scale,
    uint32_t pad) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    (void)pad;
    __shared__ float lds_scores[256];
    __shared__ uint8_t lds_used[256];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kWave - 1u);
    const uint16_t* x_row = x + static_cast<uint64_t>(t) * hidden_size;

    for (uint32_t e = wave; e < num_experts; e += kRouterWaves) {
        const float* w_row = w_router + static_cast<uint64_t>(e) * hidden_size;
        float dot = 0.0f;
        for (uint32_t h = lane * 4u; h < hidden_size; h += kWave * 4u) {
            const float4 w4 = *reinterpret_cast<const float4*>(w_row + h);
            dot += h_bits2f(x_row[h + 0u]) * w4.x;
            dot += h_bits2f(x_row[h + 1u]) * w4.y;
            dot += h_bits2f(x_row[h + 2u]) * w4.z;
            dot += h_bits2f(x_row[h + 3u]) * w4.w;
        }
        dot = wave_sum(dot);
        if (lane == 0u) {
            lds_scores[e] = 1.0f / (1.0f + expf(-dot));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t e = 0u; e < num_experts; ++e) {
            lds_used[e] = 0u;
        }
        const uint64_t out_off = static_cast<uint64_t>(t) * top_k;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_val = -1.0e30f;
            uint32_t best_e = 0u;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (lds_used[e] != 0u) {
                    continue;
                }
                const float v = lds_scores[e] + bias[e];
                if (v > best_val) {
                    best_val = v;
                    best_e = e;
                }
            }
            lds_used[best_e] = 1u;
            const float s_best = lds_scores[best_e];
            out_ids[out_off + k] = best_e;
            out_weights[out_off + k] = s_best;
            sum_w += s_best;
        }
        const float inv_sum = route_scale / (sum_w + 1.0e-20f);
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_weights[out_off + k] *= inv_sum;
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(kSwiGluThreads)
void hix2_softcapped_swiglu_f16(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    uint32_t n_rows,
    uint32_t inter_size,
    float gate_cap,
    float up_cap) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kSwiGluThreads + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(n_rows) * inter_size;
    if (idx >= total) {
        return;
    }
    const uint64_t row = idx / inter_size;
    const uint64_t col = idx - row * inter_size;
    const float g = h_bits2f(gate_up[row * (2u * inter_size) + col]);
    const float u = h_bits2f(gate_up[row * (2u * inter_size) + inter_size + col]);
    const float y = (tanhf(g / gate_cap) * gate_cap) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / up_cap) * up_cap);
    out[idx] = f2h_bits(y);
#endif
}

extern "C" __global__ __launch_bounds__(kSwiGluThreads)
void hix2_moe_weighted_accum_f32(
    const uint16_t* __restrict__ expert_outs,
    const float* __restrict__ topk_weights,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k,
    uint32_t pad) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    (void)pad;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kSwiGluThreads + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(m_tokens) * hidden_size;
    if (idx >= total) {
        return;
    }
    const uint64_t t = idx / hidden_size;
    const uint64_t h = idx - t * hidden_size;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float w = topk_weights[t * top_k + k];
        const float v = h_bits2f(expert_outs[(t * top_k + k) * hidden_size + h]);
        acc += w * v;
    }
    out_f32[idx] = acc;
#endif
}
