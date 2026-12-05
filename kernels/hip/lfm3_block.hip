// LFM block primitives shared by every LFM3-Omni stack (backbone, audio encoder,
// depthformer, vision tower, codec decoder). FP16 activations, FP32 accumulation.
#include "hix2_abi.h"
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
void hix2_lfm3_rmsnorm_f16(Hix2Lfm3RmsNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) resid = reinterpret_cast<G_CPTR(uint16_t)>(a.resid_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t hidden = a.hidden;
    const float eps = a.eps;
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
void hix2_lfm3_swiglu_f16(Hix2Lfm3SwigluArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t n = a.n;
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float g = hix2_h_bits2f(pa[i]);
    out[i] = hix2_f2h_bits((g / (1.0f + expf(-g))) * hix2_h_bits2f(b[i]));
#endif
}

// Gated short conv (LFM2 ShortConv core), kernel size K <= 8, one thread per channel:
//   bcx[t] = [B | C | x] (3H wide);  u = B*x;  y = C * sum_k w[c,k] * u[t-(K-1)+k]
// state is a per-sequence ring of the last K-1 values of u, laid out [H][K-1].
// grid=(ceil(H/128)), block=(128). out is [M,H]. update_state=0 for speculative/probe use.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_short_conv_f16(Hix2Lfm3ShortConvArgs a) {
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) state = reinterpret_cast<G_PTR(uint16_t)>(a.state_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t hidden = a.hidden, m_tokens = a.m_tokens, ksize = a.ksize, update_state = a.update_state;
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

// ---------------------------------------------------------------------------
// Gated GQA attention (LFM3 Attention): per-head Q/K RMSNorm, zero-tail partial RoPE
// (rotate_half pairing over the full head dim, only the first `rope_angles` pairs rotate),
// paged K/V cache, optional sliding window, per-head sigmoid output gate.
// One wave (32 lanes) per (token, head); head_dim in {32,64,96,128}.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ int32_t lfm3_slot(G_CPTR(int32_t) __restrict__ block_table, uint32_t pos, uint32_t page_size) {
    return block_table[pos / page_size] * static_cast<int32_t>(page_size) + static_cast<int32_t>(pos % page_size);
}

} // namespace

// grid=(M, n_q + 2*n_kv), block=(32). y < n_q: Q head -> q_out; next n_kv: K head -> cache; rest: V -> cache.
// q/k/v are the raw projection outputs [M, n*hd]; positions are start_pos + t.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_qk_prep_f16(Hix2Lfm3QkPrepArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_CPTR(uint16_t) __restrict__ q_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va);
    G_CPTR(uint16_t) __restrict__ k_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.k_norm_w_va);
    G_PTR(uint16_t) __restrict__ q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va);
    G_PTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_PTR(uint16_t)>(a.k_cache_va);
    G_PTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_PTR(uint16_t)>(a.v_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t head_dim = a.head_dim, rope_angles = a.rope_angles;
    const float rope_theta = a.rope_theta, eps = a.eps;
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_x[128];
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos = start_pos + t;
    const uint32_t epl = head_dim / 32u;
    const uint32_t kind = h < n_q ? 0u : (h < n_q + n_kv ? 1u : 2u);
    const uint32_t hh = kind == 0u ? h : (kind == 1u ? h - n_q : h - n_q - n_kv);
    G_CPTR(uint16_t) src = (kind == 0u ? q : (kind == 1u ? k : v)) +
        (static_cast<uint64_t>(t) * (kind == 0u ? n_q : n_kv) + hh) * head_dim;
    const uint64_t slot = static_cast<uint64_t>(lfm3_slot(block_table, pos, page_size)) * n_kv * head_dim + static_cast<uint64_t>(hh) * head_dim;

    if (kind == 2u) {
        for (uint32_t d = lane; d < head_dim; d += 32u) v_cache[slot + d] = src[d];
        return;
    }
    const uint16_t* nw = kind == 0u ? q_norm_w : k_norm_w;
    float sq = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        const float x = hix2_h_bits2f(src[d]);
        sq += x * x;
    }
    const float inv = rsqrtf(hix2_wave_sum_f32(sq) / static_cast<float>(head_dim) + eps);
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        s_x[d] = hix2_round_f16_f(hix2_round_f16_f(hix2_h_bits2f(src[d]) * inv) * hix2_h_bits2f(nw[d]));
    }
    __syncthreads();
    const uint32_t half = head_dim / 2u;
    G_PTR(uint16_t) dst = kind == 0u ? (q_out + (static_cast<uint64_t>(t) * n_q + hh) * head_dim) : (k_cache + slot);
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        const uint32_t i = d < half ? d : d - half;
        float cs = 1.0f, sn = 0.0f;
        if (i < rope_angles) {
            const float freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            cs = hix2_round_f16_f(cosf(ang));
            sn = hix2_round_f16_f(sinf(ang));
        }
        const float rot = d < half ? -s_x[d + half] : s_x[d - half];
        dst[d] = hix2_f2h_bits(s_x[d] * cs + rot * sn);
    }
    (void)epl;
#endif
}

// grid=(M, n_q), block=(32). window==0 -> full causal. gate is [M, n_q] raw gate_proj logits.
// out is [M, n_q*hd] = attn * sigmoid(gate). Online softmax in fp32.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_attn_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.v_cache_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t head_dim = a.head_dim, window = a.window;
#if defined(HIX2_RDNA) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos = start_pos + t;
    const uint32_t epl = head_dim / 32u;
    const uint32_t kvh = h / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const uint16_t* qp = q + (static_cast<uint64_t>(t) * n_q + h) * head_dim;
    float qv[4], acc[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        qv[j] = j < epl ? hix2_h_bits2f(qp[lane + 32u * j]) : 0.0f;
        acc[j] = 0.0f;
    }
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    float m = -INFINITY, l = 0.0f;
    for (uint32_t p = lo; p <= pos; ++p) {
        const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, p, page_size)) * n_kv + kvh) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) s += qv[j] * hix2_h_bits2f(k_cache[base + lane + 32u * j]);
        }
        s = hix2_wave_sum_f32(s) * scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn);
        const float pr = expf(s - mn);
        l = l * corr + pr;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) acc[j] = acc[j] * corr + pr * hix2_h_bits2f(v_cache[base + lane + 32u * j]);
        }
        m = mn;
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(t) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
    uint16_t* op = out + (static_cast<uint64_t>(t) * n_q + h) * head_dim;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l) * sg);
    }
#endif
}
