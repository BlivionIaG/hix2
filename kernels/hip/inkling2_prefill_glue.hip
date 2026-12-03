#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;

__device__ __forceinline__ uint16_t f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ uint16_t f2bf16_rtne_bits(float v) {
    uint32_t bits = __builtin_bit_cast(uint32_t, v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if defined(HIX2_RDNA2)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
#else
    return __shfl_xor(v, Mask, kWave);
#endif
}

__device__ __forceinline__ float wave_sum(float v) {
    v += shfl_xor_f32<16>(v);
    v += shfl_xor_f32<8>(v);
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float cta256_sum(float v, float* lds_w) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float ws = wave_sum(v);
    __syncthreads();
    if (lane == 0u) lds_w[wave] = ws;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += lds_w[i];
    return tot;
}

// 1. Batched Embed + EmbedNorm -> FP32 hidden[m_tokens, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_embed_norm_prefill(Hix2PrefillEmbedArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens) return;
    __shared__ float lds_w[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t tok = reinterpret_cast<const uint32_t*>(args.tokens_va)[m];
    const uint16_t* row = reinterpret_cast<const uint16_t*>(args.embed_table_va) + static_cast<uint64_t>(tok) * H;
    const float* ew = reinterpret_cast<const float*>(args.embed_norm_w_va);
    float* out = reinterpret_cast<float*>(args.out_hidden_va) + static_cast<uint64_t>(m) * H;

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        const float x = h_bits2f(row[h]);
        sq += x * x;
    }
    const float inv = rsqrtf(cta256_sum(sq, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        out[h] = h_bits2f(row[h]) * inv * ew[h];
    }
}

// 2. Batched AttnRes -> out_f32[q, M, H] + optional RMSNorm out_f16[q, M, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_attn_res_prefill(Hix2PrefillAttnResArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens) return;

    __shared__ float lds2[8];
    __shared__ float lds_inv[16];
    __shared__ float lds_w[64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t n_states = n_blocks + 1u;
    const uint32_t nq = args.num_queries;
    const uint32_t h4_cnt = H >> 2;
    const float scaling = rsqrtf(static_cast<float>(H));

    const float* block_states = reinterpret_cast<const float*>(args.block_states_va);
    const float* partial = reinterpret_cast<const float*>(args.partial_va);
    const float* query = reinterpret_cast<const float*>(args.query_va);
    const float* norm_w = reinterpret_cast<const float*>(args.norm_w_va);
    float* out_f32 = reinterpret_cast<float*>(args.out_f32_va);
    uint16_t* out_f16 = reinterpret_cast<uint16_t*>(args.out_f16_va);

    for (uint32_t s = 0u; s < n_states; ++s) {
        const float4* st_ptr = reinterpret_cast<const float4*>((s < n_blocks)
            ? (block_states + static_cast<uint64_t>(s) * args.block_stride_elems + static_cast<uint64_t>(m) * args.tok_stride_elems)
            : (partial + static_cast<uint64_t>(m) * H));
        const float4* q0 = reinterpret_cast<const float4*>(query + 0u * H);
        const float4* q1 = reinterpret_cast<const float4*>(query + 1u * H);
        const float4* q2 = reinterpret_cast<const float4*>(query + 2u * H);
        const float4* q3 = reinterpret_cast<const float4*>(query + 3u * H);

        float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            const float4 x = st_ptr[h4];
            sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float4 y0 = q0[h4];
            d0 += x.x * y0.x + x.y * y0.y + x.z * y0.z + x.w * y0.w;
            if (nq > 1u) {
                const float4 y1 = q1[h4];
                d1 += x.x * y1.x + x.y * y1.y + x.z * y1.z + x.w * y1.w;
            }
            if (nq > 2u) {
                const float4 y2 = q2[h4];
                d2 += x.x * y2.x + x.y * y2.y + x.z * y2.z + x.w * y2.w;
            }
            if (nq > 3u) {
                const float4 y3 = q3[h4];
                d3 += x.x * y3.x + x.y * y3.y + x.z * y3.z + x.w * y3.w;
            }
        }
        const float inv_rms = rsqrtf(cta256_sum(sq, lds2) / static_cast<float>(H) + args.eps);
        const float s0 = cta256_sum(d0, lds2) * inv_rms * scaling;
        const float s1 = (nq > 1u) ? (cta256_sum(d1, lds2) * inv_rms * scaling) : 0.0f;
        const float s2 = (nq > 2u) ? (cta256_sum(d2, lds2) * inv_rms * scaling) : 0.0f;
        const float s3 = (nq > 3u) ? (cta256_sum(d3, lds2) * inv_rms * scaling) : 0.0f;
        if (tid == 0u) {
            lds_inv[s] = inv_rms;
            lds_w[0u * 16u + s] = s0;
            if (nq > 1u) lds_w[1u * 16u + s] = s1;
            if (nq > 2u) lds_w[2u * 16u + s] = s2;
            if (nq > 3u) lds_w[3u * 16u + s] = s3;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t q = 0u; q < nq; ++q) {
            float mv = lds_w[q * 16u];
            for (uint32_t s = 1u; s < n_states; ++s) mv = fmaxf(mv, lds_w[q * 16u + s]);
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float e = expf(lds_w[q * 16u + s] - mv);
                lds_w[q * 16u + s] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; ++s) lds_w[q * 16u + s] *= inv_d;
        }
    }
    __syncthreads();

    for (uint32_t q = 0u; q < nq; ++q) {
        const uint64_t out_off = (static_cast<uint64_t>(q) * M + m) * H;
        float out_sq = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float4* st_ptr = reinterpret_cast<const float4*>((s < n_blocks)
                    ? (block_states + static_cast<uint64_t>(s) * args.block_stride_elems + static_cast<uint64_t>(m) * args.tok_stride_elems)
                    : (partial + static_cast<uint64_t>(m) * H));
                const float wt = lds_w[q * 16u + s] * lds_inv[s];
                const float4 v = st_ptr[h4];
                acc.x += wt * v.x;
                acc.y += wt * v.y;
                acc.z += wt * v.z;
                acc.w += wt * v.w;
            }
            if (out_f32 != nullptr) {
                reinterpret_cast<float4*>(out_f32 + out_off)[h4] = acc;
            }
            out_sq += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        if (norm_w != nullptr && out_f16 != nullptr) {
            const float inv_o = rsqrtf(cta256_sum(out_sq, lds2) / static_cast<float>(H) + args.eps);
            const float4* src4 = reinterpret_cast<const float4*>(out_f32 + out_off);
            const float4* nw4 = reinterpret_cast<const float4*>(norm_w + static_cast<uint64_t>(q) * H);
            uint2* dst2 = reinterpret_cast<uint2*>(out_f16 + out_off);
            for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
                const float4 v = src4[h4];
                const float4 w = nw4[h4];
                dst2[h4] = make_uint2(
                    static_cast<uint32_t>(f2h_bits(v.x * inv_o * w.x)) | (static_cast<uint32_t>(f2h_bits(v.y * inv_o * w.y)) << 16),
                    static_cast<uint32_t>(f2h_bits(v.z * inv_o * w.z)) | (static_cast<uint32_t>(f2h_bits(v.w * inv_o * w.w)) << 16));
            }
        }
    }
}

// 3. Batched MsgGate Prep: cat[s, M, 2*H] (f16) from ar_qkv[x_slot, M, H] and messages[s, M, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_prep_prefill(Hix2PrefillMsgPrepArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || s >= args.num_streams) return;

    __shared__ float lds_w[8];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    const float* x_s = reinterpret_cast<const float*>(args.ar_qkv_va) + (static_cast<uint64_t>(x_slot) * M + m) * H;
    const float* m_s = reinterpret_cast<const float*>(args.messages_va) + (static_cast<uint64_t>(s) * M + m) * H;
    uint16_t* cat = reinterpret_cast<uint16_t*>(args.out_cat_va) + (static_cast<uint64_t>(s) * M + m) * (2u * H);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        sq_h += x_s[h] * x_s[h];
        sq_m += m_s[h] * m_s[h];
    }
    const float inv_h = rsqrtf(cta256_sum(sq_h, lds_w) / static_cast<float>(H) + args.rms_eps);
    const float inv_m = rsqrtf(cta256_sum(sq_m, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        cat[h] = f2h_bits(x_s[h] * inv_h);
        cat[H + h] = f2h_bits(m_s[h] * inv_m);
    }
}

// 4. Batched MsgGate Mix + RMSNorm: grid=(m_tokens, num_streams), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_mix_norm_prefill(Hix2PrefillMsgMixArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || s >= args.num_streams) return;

    __shared__ float s_glow[64];
    __shared__ float s_gv[2304];
    __shared__ float lds_w[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t rank = args.gate_rank;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    const float* gl_g = reinterpret_cast<const float*>(args.g_low_va) + (static_cast<uint64_t>(s) * M + m) * rank;
    if (tid < rank) s_glow[tid] = gl_g[tid];
    __syncthreads();

    const float* x_s = reinterpret_cast<const float*>(args.ar_qkv_va) + (static_cast<uint64_t>(x_slot) * M + m) * H;
    const float* m_s = reinterpret_cast<const float*>(args.messages_va) + (static_cast<uint64_t>(s) * M + m) * H;
    const float* wf_s = reinterpret_cast<const float*>(args.w_forget_va) + static_cast<uint64_t>(s) * H * rank;
    const float* wg_s = reinterpret_cast<const float*>(args.w_msg_va) + static_cast<uint64_t>(s) * H * rank;
    const float* nw = reinterpret_cast<const float*>(args.norm_w_va) + static_cast<uint64_t>(x_slot) * H;
    uint16_t* dst = reinterpret_cast<uint16_t*>(args.out_f16_va) + (static_cast<uint64_t>(s) * M + m) * H;

    float sq_sum = 0.0f;
    for (uint32_t h = wave; h < H; h += 8u) {
        const float* wfr = wf_s + static_cast<uint64_t>(h) * rank;
        const float* wgr = wg_s + static_cast<uint64_t>(h) * rank;
        float df = 0.0f, dm = 0.0f;
        for (uint32_t r = lane; r < rank; r += kWave) {
            const float g = s_glow[r];
            df += wfr[r] * g;
            dm += wgr[r] * g;
        }
        df = wave_sum(df);
        dm = wave_sum(dm);
        if (lane == 0u) {
            const float gv = (1.0f - tanhf(df)) * x_s[h] + tanhf(dm) * m_s[h];
            s_gv[h] = gv;
            sq_sum += gv * gv;
        }
    }
    const float inv_g = rsqrtf(cta256_sum(sq_sum, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        dst[h] = f2h_bits(s_gv[h] * inv_g * nw[h]);
    }
}

// 5. Batched post_attn SConv + block_states save + residual: grid=((H+255)/256, ceil(M/32))
template <typename SrcT>
__device__ __forceinline__ float load_sconv_src(const SrcT* p, uint64_t idx);

template <>
__device__ __forceinline__ float load_sconv_src<uint16_t>(const uint16_t* p, uint64_t idx) {
    return h_bits2f(p[idx]);
}

template <>
__device__ __forceinline__ float load_sconv_src<float>(const float* p, uint64_t idx) {
    return p[idx];
}

template <typename SrcT>
__device__ __forceinline__ void sconv_residual_prefill_impl(Hix2PrefillSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;

    const uint32_t m_end = ((m_base + 32u) < args.m_tokens) ? (m_base + 32u) : args.m_tokens;
    const SrcT* o_out = reinterpret_cast<const SrcT*>(args.o_out_va);
    const float* ast = reinterpret_cast<const float*>(args.attn_state_va);
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrtf(5.0f);

    float* pa_ptr = (args.post_attn_va != 0ull) ? reinterpret_cast<float*>(args.post_attn_va) : nullptr;
    const float* hid = reinterpret_cast<const float*>(args.hidden_va);
    float* res = reinterpret_cast<float*>(args.residual_va);
    float* bs = reinterpret_cast<float*>(args.block_states_va) + static_cast<uint64_t>(args.n_blocks) * args.block_stride_elems;

    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint32_t seq_pos = args.seq_pos_start + m;
        const float x0 = load_sconv_src(o_out, static_cast<uint64_t>(m) * H + c);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? load_sconv_src(o_out, static_cast<uint64_t>(m - 1u) * H + c) : ast[0u * H + c])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? load_sconv_src(o_out, static_cast<uint64_t>(m - 2u) * H + c) : ast[static_cast<uint64_t>(1u - m) * H + c])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? load_sconv_src(o_out, static_cast<uint64_t>(m - 3u) * H + c) : ast[static_cast<uint64_t>(2u - m) * H + c])
            : 0.0f;

        const float pa = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        const uint64_t idx = static_cast<uint64_t>(m) * H + c;
        if (pa_ptr != nullptr) pa_ptr[idx] = pa;
        const float hv = hid[idx];
        if (args.is_boundary != 0u) {
            bs[idx] = hv;
            res[idx] = pa;
        } else {
            res[idx] = hv + pa;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_residual_prefill(Hix2PrefillSconvResArgs args) {
    sconv_residual_prefill_impl<uint16_t>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_residual_f32_prefill(Hix2PrefillSconvResArgs args) {
    sconv_residual_prefill_impl<float>(args);
}

template <typename SrcT>
__device__ __forceinline__ void sconv_state_commit_impl(uint64_t src_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= hidden_size || m_tokens == 0u) return;
    const SrcT* src = reinterpret_cast<const SrcT*>(src_va);
    float* st = reinterpret_cast<float*>(state_f32_va);
    const float n0 = load_sconv_src(src, static_cast<uint64_t>(m_tokens - 1u) * hidden_size + c);
    const float n1 = (m_tokens >= 2u) ? load_sconv_src(src, static_cast<uint64_t>(m_tokens - 2u) * hidden_size + c) : st[0u * hidden_size + c];
    const float n2 = (m_tokens >= 3u)
        ? load_sconv_src(src, static_cast<uint64_t>(m_tokens - 3u) * hidden_size + c)
        : ((m_tokens == 2u) ? st[0u * hidden_size + c] : st[1u * hidden_size + c]);
    st[0u * hidden_size + c] = n0;
    st[1u * hidden_size + c] = n1;
    st[2u * hidden_size + c] = n2;
}

// 5b/6b. Shared state commit for 4-tap F16 history -> 3-slot F32 state: grid=((H+255)/256)
extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_state_commit_f16(uint64_t src_f16_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    sconv_state_commit_impl<uint16_t>(src_f16_va, state_f32_va, m_tokens, hidden_size);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_state_commit_f32(uint64_t src_f32_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    sconv_state_commit_impl<float>(src_f32_va, state_f32_va, m_tokens, hidden_size);
}

// 6. Batched TopK-8 MoE Weighted Sum + post_mlp SConv + residual update
// Uses tmp f16 staging via post_mlp buffer or saves x0 in o_out? Actually compute x0 inline for m-3..m!
//Wait: for post_mlp_sconv commit without overwriting, we write x0 into expert_outs[0, m, c] (slot 0 no longer needed after reading all k=0..7)!
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_accum_prefill(Hix2PrefillMoeAccumArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;

    const uint32_t m_end = ((m_base + 32u) < args.m_tokens) ? (m_base + 32u) : args.m_tokens;
    const uint16_t* eo = reinterpret_cast<const uint16_t*>(args.expert_outs_va);
    const float* wts = reinterpret_cast<const float*>(args.router_wts_va);
    uint16_t* x0_buf = reinterpret_cast<uint16_t*>(args.hidden_va); // temporary? NO! Write x0 into x_rot? Wait: better run accum + sconv cleanly!
    (void)x0_buf;
    // Actually save f32 weighted sum directly to hidden_va first? No, residual_va is distinct from hidden_va and o_out_va?
    // Even cleaner: split accum (writes residual_va += ...? No, needs sconv!) vs store f32 sum into post_attn_va (already free in D3!)!
    // No ABI change: keep hix2_moe_accum_sconv_prefill reading expert_outs directly for m, m-1, m-2, m-3! It's 4 tokens * 8 reads in L1!
    const float* mst = reinterpret_cast<const float*>(args.mlp_state_va);
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrtf(5.0f);
    const float* res = reinterpret_cast<const float*>(args.residual_va);
    float* hid = reinterpret_cast<float*>(args.hidden_va);

    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = static_cast<uint64_t>(tok) * args.top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            s += wts[p_base + k] * h_bits2f(eo[(p_base + k) * H + c]);
        }
        return s;
    };

    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint32_t seq_pos = args.seq_pos_start + m;
        const float x0 = eval_moe(m);
        const float h1 = (seq_pos >= 1u) ? ((m >= 1u) ? eval_moe(m - 1u) : mst[0u * H + c]) : 0.0f;
        const float h2 = (seq_pos >= 2u) ? ((m >= 2u) ? eval_moe(m - 2u) : mst[static_cast<uint64_t>(1u - m) * H + c]) : 0.0f;
        const float h3 = (seq_pos >= 3u) ? ((m >= 3u) ? eval_moe(m - 3u) : mst[static_cast<uint64_t>(2u - m) * H + c]) : 0.0f;
        const float pm = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        const uint64_t idx = static_cast<uint64_t>(m) * H + c;
        hid[idx] = res[idx] + pm;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_state_commit(uint64_t expert_outs_va, uint64_t router_wts_va, uint64_t mlp_state_va, uint32_t m_tokens, uint32_t hidden_size, uint32_t top_k) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= hidden_size || m_tokens == 0u) return;
    const uint16_t* eo = reinterpret_cast<const uint16_t*>(expert_outs_va);
    const float* wts = reinterpret_cast<const float*>(router_wts_va);
    float* mst = reinterpret_cast<float*>(mlp_state_va);

    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = static_cast<uint64_t>(tok) * top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            s += wts[p_base + k] * h_bits2f(eo[(p_base + k) * hidden_size + c]);
        }
        return s;
    };

    const float n0 = eval_moe(m_tokens - 1u);
    const float n1 = (m_tokens >= 2u) ? eval_moe(m_tokens - 2u) : mst[0u * hidden_size + c];
    const float n2 = (m_tokens >= 3u)
        ? eval_moe(m_tokens - 3u)
        : ((m_tokens == 2u) ? mst[0u * hidden_size + c] : mst[1u * hidden_size + c]);
    mst[0u * hidden_size + c] = n0;
    mst[1u * hidden_size + c] = n1;
    mst[2u * hidden_size + c] = n2;
}

// 7. Capture BF16 auxiliary tap from FP32 hidden buffer: grid=((H+255)/256)
extern "C" __global__ __launch_bounds__(256)
void hix2_capture_tap_bf16(uint64_t src_f32_va, uint64_t dst_bf16_va, uint32_t hidden_size) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (h < hidden_size) {
        reinterpret_cast<uint16_t*>(dst_bf16_va)[h] = f2bf16_rtne_bits(reinterpret_cast<const float*>(src_f32_va)[h]);
    }
}

// 7b. GPU D2D FP32 copy helper
extern "C" __global__ __launch_bounds__(256)
void hix2_copy_f32(uint64_t src_va, uint64_t dst_va, uint32_t count) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i < count) {
        reinterpret_cast<float*>(dst_va)[i] = reinterpret_cast<const float*>(src_va)[i];
    }
}

// 8. Batched RMSNorm (F32 -> FP16) + optional BF16 tap3: grid=(m_tokens), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_final_norm_tap_prefill(Hix2PrefillFinalNormArgs args) {
    __shared__ float lds_w[8];
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const float* src = reinterpret_cast<const float*>(args.in_f32_va) + static_cast<uint64_t>(m) * H;
    const float* nw = reinterpret_cast<const float*>(args.norm_w_va);
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(args.out_f16_va) + static_cast<uint64_t>(m) * H;
    uint16_t* tap = reinterpret_cast<uint16_t*>(args.tap_bf16_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        const float v = src[h];
        sq += v * v;
    }
    const float inv = rsqrtf(cta256_sum(sq, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        const float y = src[h] * inv * nw[h];
        if (m == 0u && args.write_tap != 0u && tap != nullptr) {
            tap[h] = f2bf16_rtne_bits(y);
        }
        dst16[h] = f2h_bits(y);
    }
}

// 9. Softcap + Deterministic Argmax over FP32 logits: grid=(1), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_f32(Hix2SoftcapArgmaxArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.vocab_size;
    const float sc = args.softcap;
    float* logits = reinterpret_cast<float*>(args.logits_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (sc > 0.0f) {
            v = tanhf(v / sc) * sc;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) *reinterpret_cast<uint32_t*>(args.out_tok_va) = s_idx[0];
}

// 10. Vectorized Device-to-Device Bulk Copy (16B uint4 + u32 tail): grid=((n_u32/4 + 255)/256), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_copy_bytes_u32(Hix2CopyBytesU32Args args) {
    const uint32_t tid_g = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride_g = static_cast<uint32_t>(gridDim.x) * 256u;
    const uint32_t count = args.count_u32;
    const uint32_t vec_cnt = count >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(args.src_va);
    uint4* dst4 = reinterpret_cast<uint4*>(args.dst_va);
    for (uint32_t i = tid_g; i < vec_cnt; i += stride_g) {
        dst4[i] = src4[i];
    }
    const uint32_t tail_base = vec_cnt << 2;
    const uint32_t* src1 = reinterpret_cast<const uint32_t*>(args.src_va);
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(args.dst_va);
    for (uint32_t i = tail_base + tid_g; i < count; i += stride_g) {
        dst1[i] = src1[i];
    }
}

// 11. GPU Softcap + Temp + Top-K + Top-P + Seeded Categorical Sampler: grid=(1), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_sample_logits_f32(Hix2SampleLogitsArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_win_tid;
    __shared__ float s_thr;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.vocab_size;
    if (n == 0u) return;
    const float sc = args.softcap;
    float* logits = reinterpret_cast<float*>(args.logits_va);

    // Pass 1: apply optional softcap + find global min, max, argmax
    float bv = -1.0e30f;
    float mv = 1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (isnan(v)) v = -1.0e30f;
        if (sc > 0.0f) {
            v = tanhf(v / sc) * sc;
            logits[i] = v;
        }
        if (v < mv) mv = v;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_cnt[tid] = bi;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_cnt[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_cnt[tid])) {
                s_val[tid] = ov;
                s_cnt[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float g_max = s_val[0];
    const uint32_t argmax_i = s_cnt[0];
    if (args.temperature <= 0.0f || args.top_k == 1u) {
        if (tid == 0u) *reinterpret_cast<uint32_t*>(args.out_tok_va) = argmax_i;
        return;
    }

    s_val[tid] = mv;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] < s_val[tid]) s_val[tid] = s_val[tid + stride];
        }
        __syncthreads();
    }
    const float g_min = s_val[0];

    float l_thr = g_min - 1.0f;
    if (args.top_k > 0u && args.top_k < n) {
        float lo = g_min;
        float hi = g_max;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t ge = 0u;
            for (uint32_t i = tid; i < n; i += 256u) {
                if (logits[i] >= mid) ++ge;
            }
            s_cnt[tid] = ge;
            __syncthreads();
            for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
                if (tid < stride) s_cnt[tid] += s_cnt[tid + stride];
                __syncthreads();
            }
            if (s_cnt[0] >= args.top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }

    const float inv_t = 1.0f / args.temperature;
    // Pass 2: sum exp over l_thr and refine threshold if top_p < 1.0
    float sum_k = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= l_thr) {
            sum_k += expf((v - g_max) * inv_t);
        }
    }
    s_val[tid] = sum_k;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_val[tid] += s_val[tid + stride];
        __syncthreads();
    }
    const float tot_k = s_val[0];

    if (args.top_p > 0.0f && args.top_p < 1.0f && tot_k > 0.0f) {
        // Since exp((v - g_max) * inv_t) is monotone in v, binary-search logit cutoff >= l_thr
        float lo = l_thr;
        float hi = g_max;
        const float target_sum = args.top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= mid) partial += expf((v - g_max) * inv_t);
            }
            s_val[tid] = partial;
            __syncthreads();
            for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
                if (tid < stride) s_val[tid] += s_val[tid + stride];
                __syncthreads();
            }
            if (s_val[0] >= target_sum) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }
    if (tid == 0u) s_thr = l_thr;
    __syncthreads();
    const float final_thr = s_thr;

    // Pass 3: thread prefix sums -> find single winning thread -> linear scan inside winning thread
    float my_w = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= final_thr) my_w += expf((v - g_max) * inv_t);
    }
    s_val[tid] = my_w;
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < 256u; ++t) {
            acc += s_val[t];
            s_val[t] = acc;
        }
        const float tot_f = acc;
        const float u = (args.rand_u01 < 0.0f) ? 0.0f : ((args.rand_u01 >= 1.0f) ? 0.99999994f : args.rand_u01);
        const float tgt = u * tot_f;
        uint32_t wtid = 255u;
        for (uint32_t t = 0u; t < 256u; ++t) {
            if (s_val[t] >= tgt && (s_val[t] > (t == 0u ? 0.0f : s_val[t - 1u]))) {
                wtid = t;
                break;
            }
        }
        s_win_tid = wtid;
    }
    __syncthreads();

    if (tid == s_win_tid) {
        const float tot_f = s_val[255];
        if (!(tot_f > 0.0f)) {
            *reinterpret_cast<uint32_t*>(args.out_tok_va) = argmax_i;
            return;
        }
        const float u = (args.rand_u01 < 0.0f) ? 0.0f : ((args.rand_u01 >= 1.0f) ? 0.99999994f : args.rand_u01);
        const float tgt = u * tot_f;
        float cdf = (tid == 0u) ? 0.0f : s_val[tid - 1u];
        uint32_t picked = argmax_i;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= final_thr) {
                cdf += expf((v - g_max) * inv_t);
                picked = i;
                if (cdf >= tgt) break;
            }
        }
        *reinterpret_cast<uint32_t*>(args.out_tok_va) = picked;
    }
}

template <typename DstT>
__device__ __forceinline__ void store_moe_dst(DstT* dst, uint64_t idx, float s);

template <>
__device__ __forceinline__ void store_moe_dst<uint16_t>(uint16_t* dst, uint64_t idx, float s) {
    dst[idx] = f2h_bits(s);
}

template <>
__device__ __forceinline__ void store_moe_dst<float>(float* dst, uint64_t idx, float s) {
    dst[idx] = s;
}

template <typename DstT>
__device__ __forceinline__ void moe_weighted_sum_impl(
    uint64_t expert_outs_va,
    uint64_t router_wts_va,
    uint64_t out_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (c >= hidden_size || m_base >= m_tokens) return;
    const uint32_t m_end = ((m_base + 32u) < m_tokens) ? (m_base + 32u) : m_tokens;
    const uint16_t* eo = reinterpret_cast<const uint16_t*>(expert_outs_va);
    const float* wts = reinterpret_cast<const float*>(router_wts_va);
    DstT* dst = reinterpret_cast<DstT*>(out_va);
    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint64_t p_base = static_cast<uint64_t>(m) * top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            s += wts[p_base + k] * h_bits2f(eo[(p_base + k) * hidden_size + c]);
        }
        store_moe_dst(dst, static_cast<uint64_t>(m) * hidden_size + c, s);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_sum_f16(
    uint64_t expert_outs_va,
    uint64_t router_wts_va,
    uint64_t out_f16_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k) {
    moe_weighted_sum_impl<uint16_t>(expert_outs_va, router_wts_va, out_f16_va, m_tokens, hidden_size, top_k);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_sum_f32(
    uint64_t expert_outs_va,
    uint64_t router_wts_va,
    uint64_t out_f32_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k) {
    moe_weighted_sum_impl<float>(expert_outs_va, router_wts_va, out_f32_va, m_tokens, hidden_size, top_k);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_val_f32(
    uint64_t logits_va,
    uint64_t out_val_va,
    uint64_t out_idx_va,
    uint32_t vocab_size,
    float softcap) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = vocab_size;
    float* logits = reinterpret_cast<float*>(logits_va);
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (softcap > 0.0f) {
            v = tanhf(v / softcap) * softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *reinterpret_cast<float*>(out_val_va) = s_val[0];
        *reinterpret_cast<uint32_t*>(out_idx_va) = s_idx[0];
    }
}

