#include "hix2_abi.h"
#include "hix2_common.h"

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
        const uint32_t n_chunks = (ne + 31u) >> 5;
        float max_v = -1.0e30f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
        }
        max_v = hix2_wave_max_f32(max_v);

        float sum_exp = 0.0f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne) {
                const float ex = expf(s_logits[e] - max_v);
                s_logits[e] = ex;
                sum_exp += ex;
            }
        }
        sum_exp = hix2_wave_sum_f32(sum_exp);
        const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne) s_logits[e] *= inv_exp;
        }

        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(t) * args.top_k;
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(t) * args.top_k;

        uint32_t used_mask = 0u;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            float bv = -1.0e30f;
            uint32_t be = 0xFFFFFFFFu;
            for (uint32_t j = 0u; j < n_chunks; ++j) {
                const uint32_t e = j * 32u + lane;
                if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                    const float p = s_logits[e];
                    if (p > bv || (p == bv && e < be)) {
                        bv = p;
                        be = e;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const uint32_t oe = static_cast<uint32_t>(__shfl_xor(static_cast<int>(be), off, 32));
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    be = oe;
                }
            }
            if ((be & 31u) == lane && (be >> 5) < 16u) {
                used_mask |= (1u << (be >> 5));
            }
            if (lane == 0u) {
                out_ids[k] = be;
                const float w_sel = s_logits[be];
                out_wts[k] = w_sel;
                sum_w += w_sel;
            }
        }
        if (lane == 0u && args.norm_topk_prob != 0u) {
            const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (uint32_t k = 0u; k < args.top_k; ++k) {
                out_wts[k] *= inv;
            }
        }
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
    for (uint32_t i = tid; i < H; i += 256u) {
        sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
    }
    const float sg = 1.0f / (1.0f + expf(-hix2_block_sum_256_f32(sg_dot, lds_red)));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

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
    const float sg = 1.0f / (1.0f + expf(-hix2_block_sum_256_f32(sg_dot, lds_red)));

    if (tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + expf(-inj_v));
    }
    __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H;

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
