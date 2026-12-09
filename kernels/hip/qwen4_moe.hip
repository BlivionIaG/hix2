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
void hix2_qwen4_router_logits_f32(Hix2Qwen4RouterLogitsArgs args) {
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t e = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (e >= args.num_experts || m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;

    const uint32_t H = args.hidden_size;
    const uint32_t h_words = H >> 1;
    const uint32_t h_v4 = H >> 3;
    const bool can_v4 = ((H & 7u) == 0u) && (((args.x_va | args.gate_w_va) & 15ull) == 0ull);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (can_v4) {
        G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(args.gate_w_va) + static_cast<uint64_t>(e) * h_v4;
        G_CPTR(uint4) x0 = reinterpret_cast<G_CPTR(uint4)>(args.x_va) + static_cast<uint64_t>(m_base) * h_v4;
        G_CPTR(uint4) x1 = x0 + ((n_m > 1u) ? 1ull * h_v4 : 0ull);
        G_CPTR(uint4) x2 = x0 + ((n_m > 2u) ? 2ull * h_v4 : 0ull);
        G_CPTR(uint4) x3 = x0 + ((n_m > 3u) ? 3ull * h_v4 : 0ull);
        for (uint32_t v = lane; v < h_v4; v += 32u) {
            const uint4 gq = hix2_load_uint4_slc(&gw4[v], 1u);
            {
                const uint4 xq = x0[v];
                acc[0] = hix2_dot2_u32(xq.x, gq.x, acc[0]);
                acc[0] = hix2_dot2_u32(xq.y, gq.y, acc[0]);
                acc[0] = hix2_dot2_u32(xq.z, gq.z, acc[0]);
                acc[0] = hix2_dot2_u32(xq.w, gq.w, acc[0]);
            }
            if (n_m > 1u) {
                const uint4 xq = x1[v];
                acc[1] = hix2_dot2_u32(xq.x, gq.x, acc[1]);
                acc[1] = hix2_dot2_u32(xq.y, gq.y, acc[1]);
                acc[1] = hix2_dot2_u32(xq.z, gq.z, acc[1]);
                acc[1] = hix2_dot2_u32(xq.w, gq.w, acc[1]);
            }
            if (n_m > 2u) {
                const uint4 xq = x2[v];
                acc[2] = hix2_dot2_u32(xq.x, gq.x, acc[2]);
                acc[2] = hix2_dot2_u32(xq.y, gq.y, acc[2]);
                acc[2] = hix2_dot2_u32(xq.z, gq.z, acc[2]);
                acc[2] = hix2_dot2_u32(xq.w, gq.w, acc[2]);
            }
            if (n_m > 3u) {
                const uint4 xq = x3[v];
                acc[3] = hix2_dot2_u32(xq.x, gq.x, acc[3]);
                acc[3] = hix2_dot2_u32(xq.y, gq.y, acc[3]);
                acc[3] = hix2_dot2_u32(xq.z, gq.z, acc[3]);
                acc[3] = hix2_dot2_u32(xq.w, gq.w, acc[3]);
            }
        }
    } else {
        G_CPTR(uint32_t) gw = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_w_va) + static_cast<uint64_t>(e) * h_words;
        G_CPTR(uint32_t) x_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_va) + static_cast<uint64_t>(m_base) * h_words;
        for (uint32_t w = lane; w < h_words; w += 32u) {
            const uint32_t gq = gw[w];
            for (uint32_t ti = 0u; ti < n_m; ++ti) {
                acc[ti] = hix2_dot2_u32(x_base[static_cast<uint64_t>(ti) * h_words + w], gq, acc[ti]);
            }
        }
    }

    G_PTR(float) out_p = reinterpret_cast<G_PTR(float)>(args.out_logits_va);
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const float sum = hix2_wave_sum_f32(acc[ti]);
        if (lane == 0u) {
            out_p[static_cast<uint64_t>(m_base + ti) * args.num_experts + e] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_qwen4_router_select_f32(Hix2Qwen4RouterSelectArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    __shared__ float s_logits[512];
    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(t) * args.num_experts;
    for (uint32_t e = lane; e < args.num_experts; e += 32u) {
        s_logits[e] = src[e];
    }
    __syncwarp();
    hix2_qwen4_router_select_wave0(
        args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
        args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
        args.num_experts, args.top_k, args.norm_topk_prob, lane, s_logits);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_router_select_batch_f32(Hix2Qwen4RouterSelectArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t ne = args.num_experts;
    if (t >= args.m_tokens || ne == 0u || ne > 512u ||
        args.top_k == 0u || args.top_k > ne) return;

    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(t) * ne;
    const uint64_t out_ids_va = args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull;
    const uint64_t out_wts_va = args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull;

    if (ne <= 256u) {
        const uint32_t n_chunks = (ne + 31u) >> 5;
        float p_reg[8];
        float max_v = -1.0e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            const float v = (j < n_chunks && e < ne) ? src[e] : -1.0e30f;
            p_reg[j] = v;
            max_v = fmaxf(max_v, v);
        }
        max_v = hix2_wave_max_f32(max_v);

        float sum_exp = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            const float ex = (j < n_chunks && e < ne) ? expf(p_reg[j] - max_v) : 0.0f;
            p_reg[j] = ex;
            sum_exp += ex;
        }
        sum_exp = hix2_wave_sum_f32(sum_exp);
        const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            p_reg[j] *= inv_exp;
        }

        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(out_ids_va);
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(out_wts_va);
        uint32_t used_mask = 0u;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            float bv = -1.0e30f;
            uint32_t be = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                    const float p = p_reg[j];
                    if (p > bv || (p == bv && e < be)) {
                        bv = p;
                        be = e;
                    }
                }
            }
            hix2_argmax_step<16>(bv, be);
            hix2_argmax_step<8>(bv, be);
            hix2_argmax_step<4>(bv, be);
            hix2_argmax_step<2>(bv, be);
            hix2_argmax_step<1>(bv, be);
            if ((be & 31u) == lane && (be >> 5) < 16u) {
                used_mask |= (1u << (be >> 5));
            }
            if (lane == 0u) {
                out_ids[k] = be;
                out_wts[k] = bv;
                sum_w += bv;
            }
        }
        if (lane == 0u && args.norm_topk_prob != 0u) {
            const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (uint32_t k = 0u; k < args.top_k; ++k) {
                out_wts[k] *= inv;
            }
        }
        return;
    }

    __shared__ float s_logits[4][512];
    for (uint32_t e = lane; e < ne; e += 32u) {
        s_logits[wave][e] = src[e];
    }
    __syncwarp();
    hix2_qwen4_router_select_wave0<false>(
        out_ids_va, out_wts_va, ne, args.top_k, args.norm_topk_prob, lane, s_logits[wave]);
}

__device__ __forceinline__ float hix2_qwen4_shared_gate_dot(
    G_CPTR(uint16_t) x_row,
    G_CPTR(uint16_t) sg_w,
    uint32_t H,
    uint32_t tid) {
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
    return sg_dot;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_norm_f16(Hix2Qwen4MoeHcCombineNormArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_rw[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    const float sg_dot = hix2_qwen4_shared_gate_dot(x_row, sg_w, H, tid);
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));
    const float inj_v = hix2_h_bits2f(
        reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + c]) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));

    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    if (K <= 16u) __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
    G_CPTR(uint16_t) nw = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.next_norm_w_va) + static_cast<uint64_t>(c) * H)
        : nullptr;
    G_PTR(uint16_t) s_hat = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off)
        : nullptr;

    if (H <= 2048u && (H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull &&
        (args.next_norm_w_va == 0ull || ((args.next_norm_w_va | args.s_hat_out_va) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        uint32_t vbw[4] = {0u, 0u, 0u, 0u};
        float sq = 0.0f;
        if (active) {
            float acc[8];
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(shared)[tid];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + tid];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            const uint4 sc4 = reinterpret_cast<G_CPTR(uint4)>(s_io)[tid];
            const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float c0, c1;
                hix2_unpack_h2_word(scw[j], c0, c1);
                const float sub0 = hix2_round_f16_f(acc[2 * j]);
                const float sub1 = hix2_round_f16_f(acc[2 * j + 1]);
                vbw[j] = hix2_pack_h2_bits(c0 + alpha * sub0, c1 + alpha * sub1);
                if (nw != nullptr) {
                    float f0, f1;
                    hix2_unpack_h2_word(vbw[j], f0, f1);
                    sq += f0 * f0 + f1 * f1;
                }
            }
            reinterpret_cast<G_PTR(uint4)>(s_io)[tid] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
        }
        if (nw != nullptr) {
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            if (active) {
                const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[tid];
                const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                uint32_t ow[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float f0, f1, w0, w1;
                    hix2_unpack_h2_word(vbw[j], f0, f1);
                    hix2_unpack_h2_word(nww[j], w0, w1);
                    ow[j] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                }
                reinterpret_cast<G_PTR(uint4)>(s_hat)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * sub_f16);
        s_io[i] = vb;
        if (nw != nullptr) {
            const float v = hix2_h_bits2f(vb);
            sq += v * v;
        }
    }
    if (nw != nullptr) {
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(s_io[i]);
            s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_norm_prefill_f16(Hix2Qwen4MoeHcCombineNormArgs args) {
    __shared__ float lds_red[8];
    __shared__ float lds_sq[4][8];
    __shared__ float s_rw[16];
    __shared__ float s_alpha[4];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    const float sg_dot = hix2_qwen4_shared_gate_dot(x_row, sg_w, H, tid);

    constexpr float kLog2E = 1.4426950408889634f;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    if (HC <= 4u && tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
    }
    // hix2_block_sum_256_f32 synchronizes the CTA, making s_rw and s_alpha visible.
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;

    if (H <= 2048u && (H & 7u) == 0u && K <= 16u && HC <= 4u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull &&
        (args.next_norm_w_va == 0ull || ((args.next_norm_w_va | args.s_hat_out_va) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        uint32_t sub_h2[4] = {0u, 0u, 0u, 0u};
        if (active) {
            float acc[8];
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(shared)[tid];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + tid];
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
            for (int j = 0; j < 4; ++j) {
                sub_h2[j] = hix2_pack_h2_bits(acc[2 * j], acc[2 * j + 1]);
            }
        }

        G_PTR(uint4) s_io_base4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H);
        if (args.next_norm_w_va == 0ull) {
            if (active) {
                float sub_f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hix2_unpack_h2_word(sub_h2[j], sub_f[2 * j], sub_f[2 * j + 1]);
                }
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (c < HC) {
                        const float alpha = s_alpha[c];
                        const uint4 sc4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + tid];
                        const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                        uint32_t vbw[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float c0, c1;
                            hix2_unpack_h2_word(scw[j], c0, c1);
                            vbw[j] = hix2_pack_h2_bits(c0 + alpha * sub_f[2 * j], c1 + alpha * sub_f[2 * j + 1]);
                        }
                        s_io_base4[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
                    }
                }
            }
            return;
        }

        uint32_t vbw[4][4];
        float sq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (active) {
            float sub_f[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hix2_unpack_h2_word(sub_h2[j], sub_f[2 * j], sub_f[2 * j + 1]);
            }
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const float alpha = s_alpha[c];
                    const uint4 sc4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + tid];
                    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                    float sq_c = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float c0, c1;
                        hix2_unpack_h2_word(scw[j], c0, c1);
                        const uint32_t pk = hix2_pack_h2_bits(c0 + alpha * sub_f[2 * j], c1 + alpha * sub_f[2 * j + 1]);
                        vbw[c][j] = pk;
                        float f0, f1;
                        hix2_unpack_h2_word(pk, f0, f1);
                        sq_c += f0 * f0 + f1 * f1;
                    }
                    s_io_base4[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(vbw[c][0], vbw[c][1], vbw[c][2], vbw[c][3]);
                    sq[c] = sq_c;
                }
            }
        }
        hix2_wave_sum4_f32(sq[0], sq[1], sq[2], sq[3]);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                lds_sq[c][wave] = sq[c];
            }
        }
        __syncthreads();
        const float inv_H = 1.0f / static_cast<float>(H);
        float inv_rms[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            float total_sq = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                total_sq += lds_sq[c][w];
            }
            inv_rms[c] = rsqrtf(total_sq * inv_H + args.eps);
        }
        if (active) {
            G_CPTR(uint4) nw4_base = reinterpret_cast<G_CPTR(uint4)>(args.next_norm_w_va);
            G_PTR(uint4) sh4_base = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + static_cast<uint64_t>(t) * HC * H);
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const uint4 nw4 = nw4_base[static_cast<uint64_t>(c) * nv4 + tid];
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    const float ir = inv_rms[c];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[c][j], f0, f1);
                        hix2_unpack_h2_word(nww[j], w0, w1);
                        ow[j] = hix2_pack_h2_bits((f0 * ir) * (1.0f + w0), (f1 * ir) * (1.0f + w1));
                    }
                    sh4_base[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
        }
        return;
    }

    for (uint32_t c = 0u; c < HC; ++c) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + c]) * args.inv_hc;
        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
        const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
        G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
        G_CPTR(uint16_t) nw = (args.next_norm_w_va != 0ull)
            ? (reinterpret_cast<G_CPTR(uint16_t)>(args.next_norm_w_va) + static_cast<uint64_t>(c) * H)
            : nullptr;
        G_PTR(uint16_t) s_hat = (args.next_norm_w_va != 0ull)
            ? (reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off)
            : nullptr;
        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float acc = sg * hix2_h_bits2f(shared[i]);
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = (K <= 16u) ? s_rw[k] : rw[k];
                acc += w * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
            }
            const float sub_f16 = hix2_round_f16_f(acc);
            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * sub_f16);
            s_io[i] = vb;
            if (nw != nullptr) {
                const float v = hix2_h_bits2f(vb);
                sq += v * v;
            }
        }
        if (nw != nullptr) {
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = hix2_h_bits2f(s_io[i]);
                s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
            }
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
