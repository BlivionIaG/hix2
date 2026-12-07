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

// out[t,:] = embed[ids[t],:]      grid=(M), block=(256); hidden even.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_embed_gather_f16(Hix2Lfm3EmbedArgs a) {
    G_CPTR(uint32_t) __restrict__ src = reinterpret_cast<G_CPTR(uint32_t)>(a.embed_va);
    G_CPTR(uint32_t) __restrict__ ids = reinterpret_cast<G_CPTR(uint32_t)>(a.ids_va);
    G_PTR(uint32_t) __restrict__ dst = reinterpret_cast<G_PTR(uint32_t)>(a.out_va);
    const uint32_t words = a.hidden / 2u;
    const uint64_t row = static_cast<uint64_t>(ids[blockIdx.x]) * words;
    const uint64_t o = static_cast<uint64_t>(blockIdx.x) * words;
    for (uint32_t i = threadIdx.x; i < words; i += 256u) dst[o + i] = src[row + i];
}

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
}

// out[i] = a[i] + b[i]            grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_add_f16(Hix2Lfm3AddArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ pb = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    out[i] = hix2_f2h_bits(hix2_h_bits2f(pa[i]) + hix2_h_bits2f(pb[i]));
}

// out[r,:] = LayerNorm(x[r,:]) * w + b (fp32 statistics)   grid=(rows), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_layernorm_f16(Hix2Lfm3LayerNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t width = a.width;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) sum += hix2_h_bits2f(x[off + h]);
    const float mean = lfm3_block_sum_256(sum, s_red) / static_cast<float>(width);
    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        const float d = hix2_h_bits2f(x[off + h]) - mean;
        sq += d * d;
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(width) + a.eps);
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        out[off + h] = hix2_f2h_bits((hix2_h_bits2f(x[off + h]) - mean) * inv * hix2_h_bits2f(w[h]) + hix2_h_bits2f(b[h]));
    }
}

// out[i] = act(x[i] + bias[i % width])   grid=(ceil(n/256)), block=(256); act 0 = none, 1 = GELU (erf)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_bias_act_f16(Hix2Lfm3BiasActArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    float v = hix2_round_f16_f(hix2_h_bits2f(x[i]) + hix2_h_bits2f(bias[i % a.width]));
    if (a.act == 1u) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    else if (a.act == 2u) v = v / (1.0f + expf(-v));
    out[i] = hix2_f2h_bits(v);
}

// out[i] = silu(a[i]) * b[i]       grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_swiglu_f16(Hix2Lfm3SwigluArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t n = a.n;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float g = hix2_h_bits2f(pa[i]);
    out[i] = hix2_f2h_bits((g / (1.0f + expf(-g))) * hix2_h_bits2f(b[i]));
}

// Gated short conv (LFM2 ShortConv core), kernel size K <= 8, one thread per channel:
//   bcx[t] = [B | C | x] (3H wide);  u = B*x;  y = C * sum_k w[c,k] * u[t-(K-1)+k]
// state is a per-sequence ring of the last K-1 values of u, laid out [H][K-1].
// grid=(ceil(H/128)), block=(128). out is [M,H]. update_state=0 for speculative/probe use.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_short_conv_f16(Hix2Lfm3ShortConvArgs a) {
    const bool bd = a.desc_va != 0u;
    const uint32_t sq = bd ? blockIdx.y : 0u;
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va) + static_cast<uint64_t>(sq) * 3u * a.hidden;
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) state = reinterpret_cast<G_PTR(uint16_t)>(bd ? reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va)[sq].conv_state[a.layer] : a.state_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(sq) * a.hidden;
    const uint32_t hidden = a.hidden, m_tokens = a.m_tokens, ksize = a.ksize, update_state = a.update_state;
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
}

// ---------------------------------------------------------------------------
// Gated GQA attention (LFM3 Attention): per-head Q/K RMSNorm, zero-tail partial RoPE
// (rotate_half pairing over the full head dim, only the first `rope_angles` pairs rotate),
// paged K/V cache, optional sliding window, per-head sigmoid output gate.
// One wave (32 lanes) per (token, head); head_dim in {32,64,96,128}.
// ---------------------------------------------------------------------------
namespace {

typedef uint32_t lfm3_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int32_t lfm3_slot(G_CPTR(int32_t) __restrict__ block_table, uint32_t pos, uint32_t page_size) {
    return block_table[pos / page_size] * static_cast<int32_t>(page_size) + static_cast<int32_t>(pos % page_size);
}

} // namespace

// grid=(M, n_q + 2*n_kv), block=(32). y < n_q: Q head -> q_out; next n_kv: K head -> cache; rest: V -> cache.
// q/k/v are the raw projection outputs [M, n*hd]; positions are start_pos + t.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_qk_prep_f16(Hix2Lfm3QkPrepArgs a) {
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? blockIdx.x : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_CPTR(uint16_t) __restrict__ q_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va);
    G_CPTR(uint16_t) __restrict__ k_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.k_norm_w_va);
    G_PTR(uint16_t) __restrict__ q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va);
    G_PTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_PTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = bd ? dsc->start_pos : a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t head_dim = a.head_dim, rope_angles = a.rope_angles;
    const float rope_theta = a.rope_theta, eps = a.eps;
    __shared__ float s_x[128];
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos = bd ? start_pos : start_pos + t; // batched: token t is sequence t, at its own position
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
}

// Decode / small-batch attention, split over the key axis. Pass 1: grid=(n_splits, n_kv, M), block=(32*G),
// G = n_q/n_kv <= 8: one wave per q head, lane = key within a 32-key tile staged in LDS (scores via V_DOT2,
// one wave max/sum per tile instead of per key). Each block writes {max, sum, acc[hd]} for its key chunk to
// `partial`; pass 2 (hix2_lfm3_attn_combine_f16) merges the chunks and applies the sigmoid gate.
// head_dim in {32, 64, 128}. window==0 -> full causal. gate is [M, n_q] raw gate_proj logits.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_attn_split_f16(Hix2Lfm3AttnArgs a) {
    const uint32_t t = blockIdx.z, kvh = blockIdx.y, split = blockIdx.x;
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? t : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_PTR(float) __restrict__ partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, n_q = a.n_q, n_kv = a.n_kv, hd = a.head_dim, window = a.window;
    const uint32_t G = n_q / n_kv;
    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t nthr = 32u * G;
    const uint32_t h = kvh * G + wave;
    const uint32_t pos = bd ? dsc->start_pos : a.start_pos + t;
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(pos + 1u, c0 + chunk);
    const uint32_t epl = hd / 32u;
    const uint32_t cpr = hd / 8u; // 16-byte chunks per row
    const float scale = rsqrtf(static_cast<float>(hd));
    G_PTR(float) po = partial + ((static_cast<uint64_t>(t) * n_q + h) * a.n_splits + split) * (hd + 2u);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[8 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Vs[32 * 128];
    __shared__ float Ps[8 * 32];

    for (uint32_t i = tid; i < G * cpr; i += nthr) {
        const uint32_t row = i / cpr, ch = i % cpr;
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(t) * n_q + kvh * G + row) * hd + ch * 8u);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
        __syncthreads();
        for (uint32_t i = tid; i < 32u * cpr; i += nthr) {
            const uint32_t key = i / cpr, ch = i % cpr;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (tile0 + key < c1) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, tile0 + key, page_size)) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * 136u + ch * 8u]) = kv;
            *reinterpret_cast<lfm3_u32x4*>(&Vs[key * hd + ch * 8u]) = vv;
        }
        __syncthreads();
        float s = 0.0f;
        for (uint32_t c = 0; c < cpr; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[wave * 136u + c * 8u]);
            const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot2_u32(qv[0], kv[0], s);
            s = hix2_dot2_u32(qv[1], kv[1], s);
            s = hix2_dot2_u32(qv[2], kv[2], s);
            s = hix2_dot2_u32(qv[3], kv[3], s);
        }
        const bool valid = tile0 + lane < c1;
        s = valid ? s * scale : -INFINITY;
        const float m_new = fmaxf(m_run, hix2_wave_max_f32(s));
        const float corr = expf(m_run - m_new); // m_new is finite: every tile holds >= 1 valid key
        const float p = valid ? expf(s - m_new) : 0.0f;
        l_run = l_run * corr + hix2_wave_sum_f32(p);
        m_run = m_new;
        Ps[wave * 32u + lane] = p;
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[j] *= corr;
        for (uint32_t key = 0; key < 32u; ++key) {
            const float pk = Ps[wave * 32u + key];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (j < epl) acc[j] += pk * hix2_h_bits2f(Vs[key * hd + lane + 32u * j]);
            }
        }
    }
    if (lane == 0u) {
        po[0] = m_run;
        po[1] = l_run;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) po[2u + lane + 32u * j] = acc[j];
    }
}

// grid=(M, n_q), block=(32). Merges the split-K chunks, applies sigmoid(gate): out = round_f16(acc/l) * sigmoid.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_attn_combine_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(float) __restrict__ partial = reinterpret_cast<G_CPTR(float)>(a.partial_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t n_q = a.n_q, hd = a.head_dim, ns = a.n_splits;
    const uint32_t t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const uint32_t epl = hd / 32u;
    G_CPTR(float) ps = partial + (static_cast<uint64_t>(t) * n_q + h) * ns * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0; s < ns; ++s) mx = fmaxf(mx, ps[s * (hd + 2u)]);
    float l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0; s < ns; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - mx);
        l += w * ps[s * (hd + 2u) + 1u];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) acc[j] += w * ps[s * (hd + 2u) + 2u + lane + 32u * j];
        }
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(t) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(t) * n_q + h) * hd;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l) * sg);
    }
}

// ---------------------------------------------------------------------------------------------------
// Tiled prefill attention. grid=(ceil(M/BQ), n_kv), block=(128), head_dim == 128, BQ = 32 / (n_q/n_kv).
// One block = BQ tokens x the G heads of one KV head = 32 "rows"; K/V tiles of 32 keys are staged once in
// LDS and shared by all rows. Thread (r = tid/4, g = tid%4): scores for row r, keys g+4j (V_DOT2 over LDS),
// then PV for row r, dims g+4j (V_DOT2 over key pairs, V staged transposed, P rounded to f16).
// Same math as hix2_lfm3_attn_f16 up to the f16 rounding of P (l accumulates the rounded values).
// ---------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t kTRows = 32u;   // rows per block
constexpr uint32_t kTKeys = 32u;   // keys per tile
constexpr uint32_t kTHd = 128u;
constexpr uint32_t kQKStride = kTHd + 8u;   // halves; 272 B keeps b128 alignment and spreads banks
constexpr uint32_t kVtStride = kTKeys + 2u; // halves per transposed V row (17 dwords)
constexpr uint32_t kPStride = kTKeys + 2u;

} // namespace

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_tiled_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.v_cache_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t window = a.window, M = a.m_tokens;
    const uint32_t G = n_q / n_kv;
    const uint32_t BQ = kTRows / G;
    const uint32_t t0 = blockIdx.x * BQ;
    const uint32_t kvh = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = tid >> 2, g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = tok < M;
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const float scale = rsqrtf(static_cast<float>(kTHd));

    __shared__ __attribute__((aligned(16))) uint16_t Qs[kTRows * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[kTKeys * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[kTHd * kVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[kTRows * kPStride];

    for (uint32_t c = tid; c < kTRows * 16u; c += 128u) {
        const uint32_t row = c >> 4, ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        lfm3_u32x4 v = {0u, 0u, 0u, 0u};
        if (tk < M) v = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(tk) * n_q + hd) * kTHd + ch * 8u);
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * kQKStride + ch * 8u]) = v;
    }

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = (t0 + BQ < M ? t0 + BQ : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? first_pos + 1u - window : 0u;

    float acc[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (uint32_t tile0 = kv_lo; tile0 <= kv_hi; tile0 += kTKeys) {
        __syncthreads();
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp <= kv_hi) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = static_cast<uint16_t>(w >> 16);
            }
        }
        __syncthreads();

        float s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = 0.0f;
#pragma unroll 1
        for (uint32_t c = 0; c < 16u; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[r * kQKStride + c * 8u]);
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 4u * j) * kQKStride + c * 8u]);
                s[j] = hix2_dot2_u32(qv[0], kv[0], s[j]);
                s[j] = hix2_dot2_u32(qv[1], kv[1], s[j]);
                s[j] = hix2_dot2_u32(qv[2], kv[2], s[j]);
                s[j] = hix2_dot2_u32(qv[3], kv[3], s[j]);
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && kp <= pos && kp >= row_lo;
            s[j] = valid ? s[j] * scale : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
        mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
        const float m_new = fmaxf(m_run, mx);
        const bool live = m_new != -INFINITY;
        const float corr = live ? expf(m_run - m_new) : 1.0f;
        float lsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits(live ? expf(s[j] - m_new) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            Ps[r * kPStride + g + 4u * j] = ph;
        }
        lsum += hix2_shfl_xor_f32<1>(lsum);
        lsum += hix2_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        __syncthreads();

#pragma unroll 1
        for (uint32_t i = 0; i < kTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<const uint32_t*>(&Ps[r * kPStride + 2u * i]);
#pragma unroll
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&Vt[(g + 4u * j) * kVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(tok) * n_q + head]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-gl)));
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(tok) * n_q + head) * kTHd;
#pragma unroll
    for (uint32_t j = 0; j < 32u; ++j) op[g + 4u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l_run) * sg);
}
