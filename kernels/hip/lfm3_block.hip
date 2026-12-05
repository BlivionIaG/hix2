// LFM block primitives shared by every LFM3-Omni stack (backbone, audio encoder,
// depthformer, vision tower, codec decoder). FP16 activations, FP32 accumulation.
#include "hix2_common.h"

namespace {

__device__ __forceinline__ float lfm3_block_sum_256(float v, float* s_red) {
    v = hix2_wave_sum_f32(v);
    const uint32_t wave = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) s_red[wave] = v;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_red[i];
    __syncthreads();
    return sum;
}

} // namespace

// out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:]) * w      grid=(M), block=(256)
// resid may alias out (in-place residual add). Sandwich norms use resid != null.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_rmsnorm_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* resid,
    uint16_t* out,
    uint32_t hidden,
    float eps) {
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * hidden;
    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq += v * v;
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(hidden) + eps);
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        // HF Lfm RMSNorm: normalize in fp32, round to fp16, then scale by weight.
        float y = hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv) * hix2_h_bits2f(w[h]);
        if (resid != nullptr) y = hix2_round_f16_f(y) + hix2_h_bits2f(resid[off + h]);
        out[off + h] = hix2_f2h_bits(y);
    }
#endif
}

// out[i] = silu(a[i]) * b[i]       grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_swiglu_f16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    uint64_t n) {
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float g = hix2_h_bits2f(a[i]);
    out[i] = hix2_f2h_bits((g / (1.0f + expf(-g))) * hix2_h_bits2f(b[i]));
#endif
}

// Gated short conv (LFM2 ShortConv core), kernel size K <= 8, one thread per channel:
//   bcx[t] = [B | C | x] (3H wide);  u = B*x;  y = C * sum_k w[c,k] * u[t-(K-1)+k]
// state is a per-sequence ring of the last K-1 values of u, laid out [H][K-1].
// grid=(ceil(H/128)), block=(128). out is [M,H]. update_state=0 for speculative/probe use.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_short_conv_f16(
    const uint16_t* __restrict__ bcx,
    const uint16_t* __restrict__ w,
    uint16_t* state,
    uint16_t* __restrict__ out,
    uint32_t hidden,
    uint32_t m_tokens,
    uint32_t ksize,
    uint32_t update_state) {
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= hidden || ksize > 8u || ksize < 2u) return;
    const uint32_t hist = ksize - 1u;
    float wk[8];
    float h[7];
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) wk[k] = k < ksize ? hix2_h_bits2f(w[static_cast<uint64_t>(c) * ksize + k]) : 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 7u; ++k) h[k] = k < hist ? hix2_h_bits2f(state[static_cast<uint64_t>(c) * hist + k]) : 0.0f;

    const uint64_t row = 3ull * hidden;
    for (uint32_t t = 0; t < m_tokens; ++t) {
        const uint64_t base = static_cast<uint64_t>(t) * row;
        const float bv = hix2_h_bits2f(bcx[base + c]);
        const float cv = hix2_h_bits2f(bcx[base + hidden + c]);
        const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
        const float u = hix2_round_f16_f(bv * xv);
        float acc = wk[hist] * u;
#pragma unroll
        for (uint32_t k = 0; k < 7u; ++k) {
            if (k < hist) acc += wk[k] * h[k];
        }
#pragma unroll
        for (uint32_t k = 0; k < 6u; ++k) {
            if (k + 1u < hist) h[k] = h[k + 1u];
        }
        h[hist - 1u] = u;
        out[static_cast<uint64_t>(t) * hidden + c] = hix2_f2h_bits(cv * hix2_round_f16_f(acc));
    }
    if (update_state != 0u) {
#pragma unroll
        for (uint32_t k = 0; k < 7u; ++k) {
            if (k < hist) state[static_cast<uint64_t>(c) * hist + k] = hix2_f2h_bits(h[k]);
        }
    }
#endif
}
