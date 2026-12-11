#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_dense_gemm.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_expand_f16(Hix2Qwen4HcExpandArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if ((H & 7u) == 0u && ((args.x_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H);
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + (static_cast<uint64_t>(t) * args.hc_count + c) * H);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            dst4[i] = src4[i];
        }
        return;
    }
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                          (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    for (uint32_t i = tid; i < H; i += 256u) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_norm_f16(Hix2Qwen4HcNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    const uint64_t w_off = static_cast<uint64_t>(c) * H;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + stream_off;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(args.weight_va) + w_off;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + stream_off;

    if ((H & 7u) == 0u && ((args.x_va | args.weight_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        if (nv4 <= 512u) {
            uint32_t xbw[2][4];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
                    xbw[p][0] = x4.x;
                    xbw[p][1] = x4.y;
                    xbw[p][2] = x4.z;
                    xbw[p][3] = x4.w;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1;
                        hix2_unpack_h2_word(xbw[p][k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
                    const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1, w0, w1;
                        hix2_unpack_h2_word(xbw[p][k], x0, x1);
                        hix2_unpack_h2_word(ww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits(
                            (x0 * inv_rms) * (1.0f + w0),
                            (x1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        float sq = 0.0f;
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1;
                hix2_unpack_h2_word(words[k], f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
            const uint32_t xw[4] = { x4.x, x4.y, x4.z, x4.w };
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[k], x0, x1);
                hix2_unpack_h2_word(ww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits(
                    (x0 * inv_rms) * (1.0f + w0),
                    (x1 * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);

    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        const float gw = 1.0f + hix2_h_bits2f(w[i]);
        out[i] = hix2_f2h_bits((v * inv_rms) * gw);
    }
}

__device__ __forceinline__ float qwen4_hc_silu_f32(float v) {
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

__device__ __forceinline__ uint32_t qwen4_hc_silu_div_h2(uint32_t word, float inv_scale) {
    float v0, v1;
    hix2_unpack_h2_word(word, v0, v1);
    const float s0 = qwen4_hc_silu_f32(v0 * inv_scale);
    __builtin_amdgcn_sched_barrier(0);
    const float s1 = qwen4_hc_silu_f32(v1 * inv_scale);
    return hix2_pack_h2_bits(s0, s1);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_silu_div_f16(Hix2Qwen4HcSiluDivArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t D = args.dim;
    const float inv_sc = args.inv_scale;
    if (args.pad == 1u && (D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        const uint64_t nv4 = (static_cast<uint64_t>(args.m_tokens) * D) >> 3;
        const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + tid;
        if (gid < nv4) {
            G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(args.x_io_va);
            uint4 xv = x4_io[gid];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[gid] = xv;
        }
        return;
    }

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    G_PTR(uint16_t) x_io = reinterpret_cast<G_PTR(uint16_t)>(args.x_io_va) + static_cast<uint64_t>(t) * D;
    if ((D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(x_io);
        const uint32_t nv4 = D >> 3;
        #pragma unroll 1
        for (uint32_t i = tid; i < nv4; i += 256u) {
            uint4 xv = x4_io[i];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[i] = xv;
        }
        return;
    }
    #pragma unroll 1
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = hix2_h_bits2f(x_io[i]) * inv_sc;
        x_io[i] = hix2_f2h_bits(qwen4_hc_silu_f32(v));
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_gate_mix_f16(Hix2Qwen4HcGateMixArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t i = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || i >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) s_hat = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * HC * H + i;
    G_CPTR(uint16_t) g_log = reinterpret_cast<G_CPTR(uint16_t)>(args.g_logits_va) + static_cast<uint64_t>(t) * HC * H + i;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H + i;

    float acc = 0.0f;
    for (uint32_t c = 0u; c < HC; ++c) {
        const uint64_t off = static_cast<uint64_t>(c) * H;
        const float gl = hix2_h_bits2f(g_log[off]);
        const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
        acc += sig * hix2_h_bits2f(s_hat[off]);
    }
    *out = hix2_f2h_bits(acc * args.inv_hc);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_f16(Hix2Qwen4HcCombineArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC + c;
    const float inj_v = hix2_h_bits2f(*inj) * args.inv_hc;
    constexpr float kLog2E = 1.4426950408889634f;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));

    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) +
                           (static_cast<uint64_t>(t) * HC + c) * H;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && ((args.s_io_va | args.sublayer_out_va) & 15ull) == 0ull) {
        G_PTR(uint4) s4_io = reinterpret_cast<G_PTR(uint4)>(s_io);
        G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(sub);
        const uint32_t nv4 = H >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 sv = s4_io[i];
            const uint4 av = sub4[i];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(sw[k], c0, c1);
                hix2_unpack_h2_word(aw[k], a0, a1);
                ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
            }
            s4_io[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        const float cur = hix2_h_bits2f(s_io[i]);
        const float add = hix2_h_bits2f(sub[i]);
        s_io[i] = hix2_f2h_bits(cur + alpha * add);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_norm_f16(Hix2Qwen4HcCombineNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC + c;
    const float inj_v = hix2_h_bits2f(*inj) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));

    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
    const uint64_t w_off = static_cast<uint64_t>(c) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) + w_off;
    G_PTR(uint16_t) s_hat = reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off;

    if ((H & 7u) == 0u &&
        ((args.s_io_va | args.sublayer_out_va | args.norm_w_va | args.s_hat_out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        if (nv4 <= 512u) {
            uint32_t vbw[2][4];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
                    const uint4 av = reinterpret_cast<G_CPTR(uint4)>(sub)[idx];
                    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                    const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float c0, c1, a0, a1;
                        hix2_unpack_h2_word(sw[k], c0, c1);
                        hix2_unpack_h2_word(aw[k], a0, a1);
                        vbw[p][k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                        float f0, f1;
                        hix2_unpack_h2_word(vbw[p][k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                    reinterpret_cast<G_PTR(uint4)>(s_io)[idx] = make_uint4(vbw[p][0], vbw[p][1], vbw[p][2], vbw[p][3]);
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[idx];
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[p][k], f0, f1);
                        hix2_unpack_h2_word(nww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(s_hat)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        float sq = 0.0f;
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
            const uint4 av = reinterpret_cast<G_CPTR(uint4)>(sub)[idx];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            uint32_t vw[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(sw[k], c0, c1);
                hix2_unpack_h2_word(aw[k], a0, a1);
                vw[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                float f0, f1;
                hix2_unpack_h2_word(vw[k], f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
            reinterpret_cast<G_PTR(uint4)>(s_io)[idx] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
            const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[idx];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1, w0, w1;
                hix2_unpack_h2_word(sw[k], f0, f1);
                hix2_unpack_h2_word(nww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(s_hat)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
        s_io[i] = vb;
        const float v = hix2_h_bits2f(vb);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(s_io[i]);
        s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
    }
}

template <int NM>
__device__ __forceinline__ void qwen4_hc_down_silu_inj_v4(
    const Hix2Qwen4HcDownSiluInjArgs& args,
    uint32_t m_base,
    uint32_t row,
    uint32_t half,
    uint32_t htid,
    uint32_t hwave,
    uint32_t hlane,
    bool active,
    float (&lds_red)[2][4][4]) {
    const uint32_t K = args.hch_cols;
    const uint32_t n_v4 = K >> 3;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const bool is_inj = (row >= args.r_hc);
        const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
            static_cast<uint64_t>(w_row_idx) * K);
        G_CPTR(uint4) x_rows[NM];
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) {
            x_rows[ti] = reinterpret_cast<G_CPTR(uint4)>(x_f16 + static_cast<uint64_t>(ti) * K);
        }

        uint32_t p = htid;
        for (; p + 128u < n_v4; p += 256u) {
            const uint4 wv0 = hix2_load_u4_slc(&w_u4[p]);
            const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xa = x_rows[ti][p];
                const uint4 xb = x_rows[ti][p + 128u];
                acc[ti] = hix2_dot2_u32(xa.x, wv0.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.y, wv0.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.z, wv0.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.w, wv0.w, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.x, wv1.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.y, wv1.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.z, wv1.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.w, wv1.w, acc[ti]);
            }
        }
        if (p < n_v4) {
            const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xv = x_rows[ti][p];
                acc[ti] = hix2_dot2_u32(xv.x, wv.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.y, wv.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.z, wv.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.w, wv.w, acc[ti]);
            }
        }
    }

    if constexpr (NM == 1) {
        acc[0] = hix2_wave_sum_f32(acc[0]);
    } else if constexpr (NM == 2) {
        hix2_wave_sum2_f32(acc[0], acc[1]);
    } else {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
    }
    if (hlane == 0u) {
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) lds_red[half][hwave][ti] = acc[ti];
    }
    __syncthreads();
    if (active && htid < static_cast<uint32_t>(NM)) {
        const uint32_t ti = htid;
        const float sum = lds_red[half][0][ti] + lds_red[half][1][ti] + lds_red[half][2][ti] + lds_red[half][3][ti];
        const float gemv_f16 = hix2_round_f16_f(sum);
        const uint32_t t = m_base + ti;
        if (row >= args.r_hc) {
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + (row - args.r_hc)] =
                hix2_f2h_bits(gemv_f16);
        } else {
            const float v = gemv_f16 * args.inv_hc;
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + row] =
                hix2_f2h_bits(qwen4_hc_silu_f32(v));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_down_silu_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[2][4][4];

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 7;
    const uint32_t htid = tid & 127u;
    const uint32_t hwave = htid >> 5;
    const uint32_t hlane = htid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + half;
    const uint32_t total_rows = args.r_hc + ((args.inj_w_va != 0ull) ? args.hc_count : 0u);
    const bool active = (row < total_rows);

    const uint32_t K = args.hch_cols;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    const bool can_v4 = ((K & 7u) == 0u) &&
                        ((reinterpret_cast<uint64_t>(x_f16) | args.down_w_va) & 15ull) == 0ull &&
                        (args.inj_w_va == 0ull || (args.inj_w_va & 15ull) == 0ull);

    if (can_v4) {
        if (n_m == 1u) {
            qwen4_hc_down_silu_inj_v4<1>(args, m_base, row, half, htid, hwave, hlane, active, lds_red);
        } else if (n_m == 2u) {
            qwen4_hc_down_silu_inj_v4<2>(args, m_base, row, half, htid, hwave, hlane, active, lds_red);
        } else if (n_m == 3u) {
            qwen4_hc_down_silu_inj_v4<3>(args, m_base, row, half, htid, hwave, hlane, active, lds_red);
        } else {
            qwen4_hc_down_silu_inj_v4<4>(args, m_base, row, half, htid, hwave, hlane, active, lds_red);
        }
        return;
    }

    if (!active || hwave != 0u) return;
    const uint32_t lane = hlane;
    const bool is_inj = (row >= args.r_hc);
    const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                             static_cast<uint64_t>(w_row_idx) * K;
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const uint32_t t = m_base + ti;
        G_CPTR(uint16_t) x_t = x_f16 + static_cast<uint64_t>(ti) * K;
        float acc = 0.0f;
        if ((K & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_t) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
            G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_t);
            G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
            const uint32_t n_pairs = K >> 1;
            for (uint32_t p = lane; p < n_pairs; p += 32u) {
                acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
            }
        } else {
            for (uint32_t p = lane; p < K; p += 32u) {
                acc += hix2_h_bits2f(x_t[p]) * hix2_h_bits2f(w_f16[p]);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) {
            const float gemv_f16 = hix2_round_f16_f(acc);
            if (is_inj) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + w_row_idx] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + w_row_idx] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_hc_up_gate_mix_f16(Hix2Qwen4HcUpGateMixArgs args) {
    alignas(16) __shared__ uint16_t s_u16[2048];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;
    const uint32_t global_wave = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t total_waves = static_cast<uint32_t>(gridDim.x) * 4u;

    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) u_base = reinterpret_cast<G_CPTR(uint16_t)>(args.hc_u_va) + static_cast<uint64_t>(m_base) * R;
    const bool use_lds = (n_m * R <= 2048u);
    if (use_lds) {
        const uint32_t tot_u = n_m * R;
        for (uint32_t p = tid; p < tot_u; p += 128u) {
            s_u16[p] = u_base[p];
        }
        __syncthreads();
    }

    const bool can_v4 = use_lds && ((R & 7u) == 0u) && ((args.up_w_va & 15ull) == 0ull) &&
                        (((static_cast<uint64_t>(H) * R * 2ull) & 15ull) == 0ull);
    const bool can_u32 = use_lds && ((R & 1u) == 0u) && ((args.up_w_va & 3ull) == 0ull) &&
                         (((static_cast<uint64_t>(H) * R * 2ull) & 3ull) == 0ull);
    const uint32_t r_v4 = R >> 3;
    const uint32_t r_pairs = R >> 1;
    const uint4* su_u4 = reinterpret_cast<const uint4*>(s_u16);
    const uint32_t* su_u32 = reinterpret_cast<const uint32_t*>(s_u16);
    G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(args.up_w_va);
    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) +
                                   static_cast<uint64_t>(m_base) * HC * H;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                               static_cast<uint64_t>(m_base) * H;

    if (n_m == 1u && HC == 4u && can_v4 && r_v4 <= 64u) {
        const uint4 xv_reg0 = (lane < r_v4) ? su_u4[lane] : make_uint4(0u, 0u, 0u, 0u);
        const bool lane_act0 = (lane < r_v4);
        const bool lane_act1 = (r_v4 > 32u) && ((lane + 32u) < r_v4);
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv3 = make_uint4(0u, 0u, 0u, 0u);
        if (global_wave < H && lane_act0) {
            wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + global_wave) * R) + lane);
            wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + global_wave) * R) + lane);
            wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + global_wave) * R) + lane);
            wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + global_wave) * R) + lane);
        }
        for (uint32_t i = global_wave; i < H; i += total_waves) {
            const float sh_val = (lane < 4u)
                ? hix2_h_bits2f(s_hat_base[static_cast<uint64_t>(lane) * H + i])
                : 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (lane_act0) {
                d0 = hix2_dot2_u32(xv_reg0.x, wv0.x, d0); d0 = hix2_dot2_u32(xv_reg0.y, wv0.y, d0);
                d0 = hix2_dot2_u32(xv_reg0.z, wv0.z, d0); d0 = hix2_dot2_u32(xv_reg0.w, wv0.w, d0);
                d1 = hix2_dot2_u32(xv_reg0.x, wv1.x, d1); d1 = hix2_dot2_u32(xv_reg0.y, wv1.y, d1);
                d1 = hix2_dot2_u32(xv_reg0.z, wv1.z, d1); d1 = hix2_dot2_u32(xv_reg0.w, wv1.w, d1);
                d2 = hix2_dot2_u32(xv_reg0.x, wv2.x, d2); d2 = hix2_dot2_u32(xv_reg0.y, wv2.y, d2);
                d2 = hix2_dot2_u32(xv_reg0.z, wv2.z, d2); d2 = hix2_dot2_u32(xv_reg0.w, wv2.w, d2);
                d3 = hix2_dot2_u32(xv_reg0.x, wv3.x, d3); d3 = hix2_dot2_u32(xv_reg0.y, wv3.y, d3);
                d3 = hix2_dot2_u32(xv_reg0.z, wv3.z, d3); d3 = hix2_dot2_u32(xv_reg0.w, wv3.w, d3);
            }
            if (lane_act1) {
                const uint4 hx = su_u4[32u + lane];
                uint4 hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + i) * R) + 32u + lane);
                d0 = hix2_dot2_u32(hx.x, hw.x, d0); d0 = hix2_dot2_u32(hx.y, hw.y, d0);
                d0 = hix2_dot2_u32(hx.z, hw.z, d0); d0 = hix2_dot2_u32(hx.w, hw.w, d0);
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + i) * R) + 32u + lane);
                d1 = hix2_dot2_u32(hx.x, hw.x, d1); d1 = hix2_dot2_u32(hx.y, hw.y, d1);
                d1 = hix2_dot2_u32(hx.z, hw.z, d1); d1 = hix2_dot2_u32(hx.w, hw.w, d1);
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + i) * R) + 32u + lane);
                d2 = hix2_dot2_u32(hx.x, hw.x, d2); d2 = hix2_dot2_u32(hx.y, hw.y, d2);
                d2 = hix2_dot2_u32(hx.z, hw.z, d2); d2 = hix2_dot2_u32(hx.w, hw.w, d2);
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + i) * R) + 32u + lane);
                d3 = hix2_dot2_u32(hx.x, hw.x, d3); d3 = hix2_dot2_u32(hx.y, hw.y, d3);
                d3 = hix2_dot2_u32(hx.z, hw.z, d3); d3 = hix2_dot2_u32(hx.w, hw.w, d3);
            }
            const uint32_t next_i = i + total_waves;
            if (next_i < H && lane_act0) {
                wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + next_i) * R) + lane);
                wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + next_i) * R) + lane);
                wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + next_i) * R) + lane);
                wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + next_i) * R) + lane);
            }
            hix2_wave_sum4_f32(d0, d1, d2, d3);
            if (lane < 4u) {
                const float ds_c = (lane == 0u) ? d0 : ((lane == 1u) ? d1 : ((lane == 2u) ? d2 : d3));
                const float gl = hix2_round_f16_f(ds_c);
                const float sig = 1.0f / (1.0f + expf(-gl));
                const float sig1 = hix2_shfl_xor_f32<1>(sig);
                const float sig2 = hix2_shfl_xor_f32<2>(sig);
                const float sig3 = hix2_shfl_xor_f32<3>(sig);
                const float sh1 = hix2_shfl_xor_f32<1>(sh_val);
                const float sh2 = hix2_shfl_xor_f32<2>(sh_val);
                const float sh3 = hix2_shfl_xor_f32<3>(sh_val);
                if (lane == 0u) {
                    float mix_acc = 0.0f;
                    mix_acc = fmaf(sig, sh_val, mix_acc);
                    mix_acc = fmaf(sig1, sh1, mix_acc);
                    mix_acc = fmaf(sig2, sh2, mix_acc);
                    mix_acc = fmaf(sig3, sh3, mix_acc);
                    out_base[i] = hix2_f2h_bits(mix_acc * args.inv_hc);
                }
            }
        }
        return;
    }

    if (HC == 4u && can_v4 && r_v4 <= 64u) {
        const bool lane_act = (lane < r_v4);
        uint4 xv[4];
        #pragma unroll
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            xv[ti] = (lane_act && ti < n_m) ? su_u4[ti * r_v4 + lane] : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv3 = make_uint4(0u, 0u, 0u, 0u);
        if (global_wave < H && lane_act) {
            wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + global_wave) * R) + lane);
            wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + global_wave) * R) + lane);
            wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + global_wave) * R) + lane);
            wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + global_wave) * R) + lane);
        }
        const uint32_t sh_ti = lane >> 2;
        const uint32_t sh_c = lane & 3u;
        for (uint32_t i = global_wave; i < H; i += total_waves) {
            const float sh_val = (lane < 16u && sh_ti < n_m)
                ? hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(sh_ti) * HC + sh_c) * H + i])
                : 0.0f;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (lane_act) {
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < n_m) {
                        d0[ti] = hix2_dot2_u32(xv[ti].x, wv0.x, d0[ti]); d0[ti] = hix2_dot2_u32(xv[ti].y, wv0.y, d0[ti]);
                        d0[ti] = hix2_dot2_u32(xv[ti].z, wv0.z, d0[ti]); d0[ti] = hix2_dot2_u32(xv[ti].w, wv0.w, d0[ti]);
                        d1[ti] = hix2_dot2_u32(xv[ti].x, wv1.x, d1[ti]); d1[ti] = hix2_dot2_u32(xv[ti].y, wv1.y, d1[ti]);
                        d1[ti] = hix2_dot2_u32(xv[ti].z, wv1.z, d1[ti]); d1[ti] = hix2_dot2_u32(xv[ti].w, wv1.w, d1[ti]);
                        d2[ti] = hix2_dot2_u32(xv[ti].x, wv2.x, d2[ti]); d2[ti] = hix2_dot2_u32(xv[ti].y, wv2.y, d2[ti]);
                        d2[ti] = hix2_dot2_u32(xv[ti].z, wv2.z, d2[ti]); d2[ti] = hix2_dot2_u32(xv[ti].w, wv2.w, d2[ti]);
                        d3[ti] = hix2_dot2_u32(xv[ti].x, wv3.x, d3[ti]); d3[ti] = hix2_dot2_u32(xv[ti].y, wv3.y, d3[ti]);
                        d3[ti] = hix2_dot2_u32(xv[ti].z, wv3.z, d3[ti]); d3[ti] = hix2_dot2_u32(xv[ti].w, wv3.w, d3[ti]);
                    }
                }
            }
            if (r_v4 > 32u && (lane + 32u) < r_v4) {
                const uint32_t hi_off = 32u + lane;
                uint4 hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + i) * R) + hi_off);
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < n_m) {
                        const uint4 hx = su_u4[ti * r_v4 + hi_off];
                        d0[ti] = hix2_dot2_u32(hx.x, hw.x, d0[ti]); d0[ti] = hix2_dot2_u32(hx.y, hw.y, d0[ti]);
                        d0[ti] = hix2_dot2_u32(hx.z, hw.z, d0[ti]); d0[ti] = hix2_dot2_u32(hx.w, hw.w, d0[ti]);
                    }
                }
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + i) * R) + hi_off);
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < n_m) {
                        const uint4 hx = su_u4[ti * r_v4 + hi_off];
                        d1[ti] = hix2_dot2_u32(hx.x, hw.x, d1[ti]); d1[ti] = hix2_dot2_u32(hx.y, hw.y, d1[ti]);
                        d1[ti] = hix2_dot2_u32(hx.z, hw.z, d1[ti]); d1[ti] = hix2_dot2_u32(hx.w, hw.w, d1[ti]);
                    }
                }
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + i) * R) + hi_off);
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < n_m) {
                        const uint4 hx = su_u4[ti * r_v4 + hi_off];
                        d2[ti] = hix2_dot2_u32(hx.x, hw.x, d2[ti]); d2[ti] = hix2_dot2_u32(hx.y, hw.y, d2[ti]);
                        d2[ti] = hix2_dot2_u32(hx.z, hw.z, d2[ti]); d2[ti] = hix2_dot2_u32(hx.w, hw.w, d2[ti]);
                    }
                }
                hw = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + i) * R) + hi_off);
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < n_m) {
                        const uint4 hx = su_u4[ti * r_v4 + hi_off];
                        d3[ti] = hix2_dot2_u32(hx.x, hw.x, d3[ti]); d3[ti] = hix2_dot2_u32(hx.y, hw.y, d3[ti]);
                        d3[ti] = hix2_dot2_u32(hx.z, hw.z, d3[ti]); d3[ti] = hix2_dot2_u32(hx.w, hw.w, d3[ti]);
                    }
                }
            }
            const uint32_t next_i = i + total_waves;
            if (next_i < H && lane_act) {
                wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + next_i) * R) + lane);
                wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + next_i) * R) + lane);
                wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + next_i) * R) + lane);
                wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + next_i) * R) + lane);
            }
            for (uint32_t ti = 0u; ti < n_m; ++ti) {
                hix2_wave_sum4_f32(d0[ti], d1[ti], d2[ti], d3[ti]);
            }
            if (lane < 16u && sh_ti < n_m) {
                const float d0_t = (sh_ti == 0u) ? d0[0] : ((sh_ti == 1u) ? d0[1] : ((sh_ti == 2u) ? d0[2] : d0[3]));
                const float d1_t = (sh_ti == 0u) ? d1[0] : ((sh_ti == 1u) ? d1[1] : ((sh_ti == 2u) ? d1[2] : d1[3]));
                const float d2_t = (sh_ti == 0u) ? d2[0] : ((sh_ti == 1u) ? d2[1] : ((sh_ti == 2u) ? d2[2] : d2[3]));
                const float d3_t = (sh_ti == 0u) ? d3[0] : ((sh_ti == 1u) ? d3[1] : ((sh_ti == 2u) ? d3[2] : d3[3]));
                const float ds_c = (sh_c == 0u) ? d0_t : ((sh_c == 1u) ? d1_t : ((sh_c == 2u) ? d2_t : d3_t));
                const float gl = hix2_round_f16_f(ds_c);
                const float sig = 1.0f / (1.0f + expf(-gl));
                const float sig1 = hix2_shfl_xor_f32<1>(sig);
                const float sig2 = hix2_shfl_xor_f32<2>(sig);
                const float sig3 = hix2_shfl_xor_f32<3>(sig);
                const float sh1 = hix2_shfl_xor_f32<1>(sh_val);
                const float sh2 = hix2_shfl_xor_f32<2>(sh_val);
                const float sh3 = hix2_shfl_xor_f32<3>(sh_val);
                if (sh_c == 0u) {
                    float mix_acc = 0.0f;
                    mix_acc = fmaf(sig, sh_val, mix_acc);
                    mix_acc = fmaf(sig1, sh1, mix_acc);
                    mix_acc = fmaf(sig2, sh2, mix_acc);
                    mix_acc = fmaf(sig3, sh3, mix_acc);
                    out_base[static_cast<uint64_t>(sh_ti) * H + i] = hix2_f2h_bits(mix_acc * args.inv_hc);
                }
            }
        }
        return;
    }

    for (uint32_t i = global_wave; i < H; i += total_waves) {
        float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t row_idx = static_cast<uint64_t>(c) * H + i;
            G_CPTR(uint16_t) up_row = up_base + row_idx * R;
            float dot_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (can_v4 && ((reinterpret_cast<uint64_t>(up_row) & 15ull) == 0ull)) {
                G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(up_row);
                for (uint32_t p = lane; p < r_v4; p += 32u) {
                    const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                    #pragma unroll
                    for (uint32_t ti = 0u; ti < 4u; ++ti) {
                        if (ti < n_m) {
                            const uint4 xv = su_u4[ti * r_v4 + p];
                            dot_g[ti] = hix2_dot2_u32(xv.x, wv.x, dot_g[ti]);
                            dot_g[ti] = hix2_dot2_u32(xv.y, wv.y, dot_g[ti]);
                            dot_g[ti] = hix2_dot2_u32(xv.z, wv.z, dot_g[ti]);
                            dot_g[ti] = hix2_dot2_u32(xv.w, wv.w, dot_g[ti]);
                        }
                    }
                }
            } else if (can_u32 && ((reinterpret_cast<uint64_t>(up_row) & 3ull) == 0ull)) {
                G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                for (uint32_t p = lane; p < r_pairs; p += 32u) {
                    const uint32_t wv = w_u32[p];
                    for (uint32_t ti = 0u; ti < n_m; ++ti) {
                        dot_g[ti] = hix2_dot2_u32(su_u32[ti * r_pairs + p], wv, dot_g[ti]);
                    }
                }
            } else if (use_lds) {
                for (uint32_t p = lane; p < R; p += 32u) {
                    const float wv = hix2_h_bits2f(up_row[p]);
                    for (uint32_t ti = 0u; ti < n_m; ++ti) {
                        dot_g[ti] += hix2_h_bits2f(s_u16[ti * R + p]) * wv;
                    }
                }
            } else {
                for (uint32_t p = lane; p < R; p += 32u) {
                    const float wv = hix2_h_bits2f(up_row[p]);
                    for (uint32_t ti = 0u; ti < n_m; ++ti) {
                        dot_g[ti] += hix2_h_bits2f(u_base[static_cast<uint64_t>(ti) * R + p]) * wv;
                    }
                }
            }
            for (uint32_t ti = 0u; ti < n_m; ++ti) {
                const float dg = hix2_wave_sum_f32(dot_g[ti]);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dg);
                    const float sig = 1.0f / (1.0f + expf(-gl));
                    const uint64_t sh_off = (static_cast<uint64_t>(ti) * HC + c) * H + i;
                    mix_acc[ti] += sig * hix2_h_bits2f(s_hat_base[sh_off]);
                }
            }
        }
        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < n_m; ++ti) {
                out_base[static_cast<uint64_t>(ti) * H + i] = hix2_f2h_bits(mix_acc[ti] * args.inv_hc);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[4][8];
    __shared__ float lds_one[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.inj_w_va == 0ull || args.hc_inj_out_va == 0ull) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.hch_cols;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va) + static_cast<uint64_t>(t) * HC;

    if (HC == 4u && (K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | args.inj_w_va) & 15ull) == 0ull) {
        const uint32_t nv4 = K >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
        G_CPTR(uint4) w0 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + 0ull * nv4;
        G_CPTR(uint4) w1 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + 1ull * nv4;
        G_CPTR(uint4) w2 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + 2ull * nv4;
        G_CPTR(uint4) w3 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + 3ull * nv4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 xv = x4[p];
            const uint4 v0 = w0[p];
            const uint4 v1 = w1[p];
            const uint4 v2 = w2[p];
            const uint4 v3 = w3[p];
            d0 = hix2_dot2_u32(xv.x, v0.x, d0); d0 = hix2_dot2_u32(xv.y, v0.y, d0);
            d0 = hix2_dot2_u32(xv.z, v0.z, d0); d0 = hix2_dot2_u32(xv.w, v0.w, d0);
            d1 = hix2_dot2_u32(xv.x, v1.x, d1); d1 = hix2_dot2_u32(xv.y, v1.y, d1);
            d1 = hix2_dot2_u32(xv.z, v1.z, d1); d1 = hix2_dot2_u32(xv.w, v1.w, d1);
            d2 = hix2_dot2_u32(xv.x, v2.x, d2); d2 = hix2_dot2_u32(xv.y, v2.y, d2);
            d2 = hix2_dot2_u32(xv.z, v2.z, d2); d2 = hix2_dot2_u32(xv.w, v2.w, d2);
            d3 = hix2_dot2_u32(xv.x, v3.x, d3); d3 = hix2_dot2_u32(xv.y, v3.y, d3);
            d3 = hix2_dot2_u32(xv.z, v3.z, d3); d3 = hix2_dot2_u32(xv.w, v3.w, d3);
        }
        hix2_wave_sum4_f32(d0, d1, d2, d3);
        if (lane == 0u) {
            lds_red[0][wave] = d0;
            lds_red[1][wave] = d1;
            lds_red[2][wave] = d2;
            lds_red[3][wave] = d3;
        }
        __syncthreads();
        if (tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += lds_red[tid][w];
            out_f16[tid] = hix2_f2h_bits(sum);
        }
        return;
    }

    for (uint32_t c = 0u; c < HC; ++c) {
        G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_w_va) + static_cast<uint64_t>(c) * K;
        float acc = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            acc += hix2_h_bits2f(x_f16[i]) * hix2_h_bits2f(w_f16[i]);
        }
        const float sum = hix2_block_sum_256_f32(acc, lds_one);
        if (tid == 0u) out_f16[c] = hix2_f2h_bits(sum);
    }
}

using HcUp32x64 = hix2_gemm_detail::GemmDesign<32, 64, 32, 4, 4, 2, 0, 0, true, 1, 2>;
using HcUp64x64 = hix2_gemm_detail::GemmDesign<64, 64, 32, 8, 4, 2, 0, 0, true, 1, 2>;

extern "C" __global__ __launch_bounds__(HcUp32x64::T, 8)
void hix2_qwen4_hc_up_gate_mix_32x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    hix2_gemm_detail::hix2_hc_up_gate_mix_tiled_run<HcUp32x64>(args);
}

extern "C" __global__ __launch_bounds__(HcUp64x64::T)
void hix2_qwen4_hc_up_gate_mix_64x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    hix2_gemm_detail::hix2_hc_up_gate_mix_tiled_run<HcUp64x64>(args);
}
