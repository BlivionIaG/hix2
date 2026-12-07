#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_router_topk8_f32(Hix2Qwen4RouterTopk8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;

    __shared__ uint32_t sx_u32[2048];
    __shared__ float s_logits[512];

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(args.x_va) + static_cast<uint64_t>(t) * (H >> 1);
    const uint32_t h_words = H >> 1;
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((args.gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 8u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            const uint4* sx4 = reinterpret_cast<const uint4*>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 32u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 32u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        hix2_qwen4_router_select_wave0(
            args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
            args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
            ne, args.top_k, args.norm_topk_prob, lane, s_logits);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_combine_f16(Hix2Qwen4MoeCombineArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.out_va) & 15ull) == 0ull) {
        __shared__ float s_rw[16];
        if (tid < K) s_rw[tid] = rw[tid];
        __syncthreads();
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out);
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 sv = sh4[p];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            out4[p] = make_uint4(
                hix2_pack_h2_bits(acc[0], acc[1]),
                hix2_pack_h2_bits(acc[2], acc[3]),
                hix2_pack_h2_bits(acc[4], acc[5]),
                hix2_pack_h2_bits(acc[6], acc[7]));
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        out[i] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_f16(Hix2Qwen4MoeHcCombineArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_alpha[16];
    __shared__ float s_rw[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.hc_count > 16u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
    }
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H;

    if ((H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_PTR(uint4) s4_io = reinterpret_cast<G_PTR(uint4)>(s_io);
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 sv = sh4[p];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = hix2_round_f16_f(acc[j]);
            for (uint32_t c = 0u; c < HC; ++c) {
                const float alpha = s_alpha[c];
                const uint64_t off4 = static_cast<uint64_t>(c) * nv4 + p;
                const uint4 cv = s4_io[off4];
                const uint32_t cw[4] = { cv.x, cv.y, cv.z, cv.w };
                uint32_t ow[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float c0, c1;
                    hix2_unpack_h2_word(cw[j], c0, c1);
                    ow[j] = hix2_pack_h2_bits(c0 + alpha * acc[2 * j], c1 + alpha * acc[2 * j + 1]);
                }
                s4_io[off4] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t off = static_cast<uint64_t>(c) * H + i;
            const float cur = hix2_h_bits2f(s_io[off]);
            s_io[off] = hix2_f2h_bits(cur + s_alpha[c] * sub_f16);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_embed_int8_f16(Hix2Qwen4EmbedInt8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t i = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || i >= args.hidden_size) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;
    const int8_t q = reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va)[static_cast<uint64_t>(tok) * args.hidden_size + i];
    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[tok]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va)[static_cast<uint64_t>(t) * args.hidden_size + i] =
        hix2_f2h_bits(static_cast<float>(q) * sc);
}
