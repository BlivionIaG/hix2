#include "hix2_abi.h"
#include "hix2_hi2_v5.h"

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

    if (H <= 2048u && (H & 7u) == 0u &&
        ((args.x_va | args.weight_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        float xv[8];
        float sq = 0.0f;
        if (active) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
                sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
            }
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        if (active) {
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1;
                hix2_unpack_h2_word(ww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits(
                    (xv[2 * k] * inv_rms) * (1.0f + w0),
                    (xv[2 * k + 1] * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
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
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t D = args.dim;
    G_PTR(uint16_t) x_io = reinterpret_cast<G_PTR(uint16_t)>(args.x_io_va) + static_cast<uint64_t>(t) * D;
    const float inv_sc = args.inv_scale;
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
        const float sig = 1.0f / (1.0f + expf(-gl));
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
void hix2_qwen4_hc_down_silu_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    alignas(16) __shared__ uint4 s_x4[1024];
    __shared__ float lds_red[8];

    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 7;
    const uint32_t htid = tid & 127u;
    const uint32_t hwave = htid >> 5;
    const uint32_t hlane = htid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + half;
    const uint32_t total_rows = args.r_hc + ((args.inj_w_va != 0ull) ? args.hc_count : 0u);
    const bool active = (row < total_rows);

    const uint32_t K = args.hch_cols;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * K;
    const bool can_v4 = ((K & 7u) == 0u) &&
                        ((reinterpret_cast<uint64_t>(x_f16) | args.down_w_va) & 15ull) == 0ull &&
                        (args.inj_w_va == 0ull || (args.inj_w_va & 15ull) == 0ull);
    const uint32_t n_v4 = K >> 3;

    if (can_v4 && n_v4 <= 1024u) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            s_x4[p] = x_u4[p];
        }
        __syncthreads();

        float acc = 0.0f;
        if (active) {
            const bool is_inj = (row >= args.r_hc);
            const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
            G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
                reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                static_cast<uint64_t>(w_row_idx) * K);
            uint32_t p = htid;
            for (; p + 384u < n_v4; p += 512u) {
                const uint4 wv0 = hix2_load_u4_slc(&w_u4[p + 0u]);
                const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
                const uint4 wv2 = hix2_load_u4_slc(&w_u4[p + 256u]);
                const uint4 wv3 = hix2_load_u4_slc(&w_u4[p + 384u]);
                const uint4 xv0 = s_x4[p + 0u];
                const uint4 xv1 = s_x4[p + 128u];
                const uint4 xv2 = s_x4[p + 256u];
                const uint4 xv3 = s_x4[p + 384u];
                acc = hix2_dot2_u32(xv0.x, wv0.x, acc);
                acc = hix2_dot2_u32(xv0.y, wv0.y, acc);
                acc = hix2_dot2_u32(xv0.z, wv0.z, acc);
                acc = hix2_dot2_u32(xv0.w, wv0.w, acc);
                acc = hix2_dot2_u32(xv1.x, wv1.x, acc);
                acc = hix2_dot2_u32(xv1.y, wv1.y, acc);
                acc = hix2_dot2_u32(xv1.z, wv1.z, acc);
                acc = hix2_dot2_u32(xv1.w, wv1.w, acc);
                acc = hix2_dot2_u32(xv2.x, wv2.x, acc);
                acc = hix2_dot2_u32(xv2.y, wv2.y, acc);
                acc = hix2_dot2_u32(xv2.z, wv2.z, acc);
                acc = hix2_dot2_u32(xv2.w, wv2.w, acc);
                acc = hix2_dot2_u32(xv3.x, wv3.x, acc);
                acc = hix2_dot2_u32(xv3.y, wv3.y, acc);
                acc = hix2_dot2_u32(xv3.z, wv3.z, acc);
                acc = hix2_dot2_u32(xv3.w, wv3.w, acc);
            }
            for (; p + 128u < n_v4; p += 256u) {
                const uint4 wv0 = hix2_load_u4_slc(&w_u4[p]);
                const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
                const uint4 xv0 = s_x4[p];
                const uint4 xv1 = s_x4[p + 128u];
                acc = hix2_dot2_u32(xv0.x, wv0.x, acc);
                acc = hix2_dot2_u32(xv0.y, wv0.y, acc);
                acc = hix2_dot2_u32(xv0.z, wv0.z, acc);
                acc = hix2_dot2_u32(xv0.w, wv0.w, acc);
                acc = hix2_dot2_u32(xv1.x, wv1.x, acc);
                acc = hix2_dot2_u32(xv1.y, wv1.y, acc);
                acc = hix2_dot2_u32(xv1.z, wv1.z, acc);
                acc = hix2_dot2_u32(xv1.w, wv1.w, acc);
            }
            if (p < n_v4) {
                const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                const uint4 xv = s_x4[p];
                acc = hix2_dot2_u32(xv.x, wv.x, acc);
                acc = hix2_dot2_u32(xv.y, wv.y, acc);
                acc = hix2_dot2_u32(xv.z, wv.z, acc);
                acc = hix2_dot2_u32(xv.w, wv.w, acc);
            }
        }
        acc = hix2_block_sum_128_f32(acc, static_cast<int>(hwave), static_cast<int>(hlane), &lds_red[half * 4u]);
        if (active && htid == 0u) {
            const float gemv_f16 = hix2_round_f16_f(acc);
            if (row >= args.r_hc) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + (row - args.r_hc)] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + row] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
        return;
    }

    if (!active || hwave != 0u) return;
    const uint32_t lane = hlane;
    const bool is_inj = (row >= args.r_hc);
    const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                             static_cast<uint64_t>(w_row_idx) * K;

    float acc = 0.0f;
    if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | reinterpret_cast<uint64_t>(w_f16)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_f16);
        for (uint32_t p = lane; p < n_v4; p += 32u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            acc = hix2_dot2_u32(xv.x, wv.x, acc);
            acc = hix2_dot2_u32(xv.y, wv.y, acc);
            acc = hix2_dot2_u32(xv.z, wv.z, acc);
            acc = hix2_dot2_u32(xv.w, wv.w, acc);
        }
    } else if ((K & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_f16);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
        const uint32_t n_pairs = K >> 1;
        for (uint32_t p = lane; p < n_pairs; p += 32u) {
            acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
        }
    } else {
        for (uint32_t p = lane; p < K; p += 32u) {
            acc += hix2_h_bits2f(x_f16[p]) * hix2_h_bits2f(w_f16[p]);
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

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_hc_up_gate_mix_f16(Hix2Qwen4HcUpGateMixArgs args) {
    alignas(16) __shared__ uint16_t s_u16[1024];
    __shared__ uint16_t s_out[4];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    const uint32_t i_base = static_cast<uint32_t>(blockIdx.x) * 4u;
    const uint32_t i = i_base + wave;
    if (t >= args.m_tokens) return;

    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(args.hc_u_va) + static_cast<uint64_t>(t) * R;
    const bool use_lds = (R <= 1024u);
    if (use_lds) {
        for (uint32_t p = tid; p < R; p += 128u) {
            s_u16[p] = u_row[p];
        }
        __syncthreads();
    }

    const bool can_v4 = use_lds && ((R & 7u) == 0u) && ((args.up_w_va & 15ull) == 0ull);
    const bool can_u32 = use_lds && ((R & 1u) == 0u) && ((args.up_w_va & 3ull) == 0ull);
    const uint32_t r_v4 = R >> 3;
    const uint32_t r_pairs = R >> 1;
    const uint4* su_u4 = reinterpret_cast<const uint4*>(s_u16);
    const uint32_t* su_u32 = reinterpret_cast<const uint32_t*>(s_u16);
    G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(args.up_w_va);
    G_CPTR(uint16_t) s_hat_col = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) +
                                 static_cast<uint64_t>(t) * HC * H + i;

    float mix_acc = 0.0f;
    if (i < H) {
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t row_idx = static_cast<uint64_t>(c) * H + i;
            G_CPTR(uint16_t) up_row = up_base + row_idx * R;
            float dot_g = 0.0f;
            if (can_v4 && ((reinterpret_cast<uint64_t>(up_row) & 15ull) == 0ull)) {
                G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(up_row);
                for (uint32_t p = lane; p < r_v4; p += 32u) {
                    const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                    const uint4 xv = su_u4[p];
                    dot_g = hix2_dot2_u32(xv.x, wv.x, dot_g);
                    dot_g = hix2_dot2_u32(xv.y, wv.y, dot_g);
                    dot_g = hix2_dot2_u32(xv.z, wv.z, dot_g);
                    dot_g = hix2_dot2_u32(xv.w, wv.w, dot_g);
                }
            } else if (can_u32 && ((reinterpret_cast<uint64_t>(up_row) & 3ull) == 0ull)) {
                G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                for (uint32_t p = lane; p < r_pairs; p += 32u) {
                    dot_g = hix2_dot2_u32(su_u32[p], w_u32[p], dot_g);
                }
            } else if (use_lds) {
                for (uint32_t p = lane; p < R; p += 32u) {
                    dot_g += hix2_h_bits2f(s_u16[p]) * hix2_h_bits2f(up_row[p]);
                }
            } else {
                for (uint32_t p = lane; p < R; p += 32u) {
                    dot_g += hix2_h_bits2f(u_row[p]) * hix2_h_bits2f(up_row[p]);
                }
            }
            dot_g = hix2_wave_sum_f32(dot_g);
            if (lane == 0u) {
                const float gl = hix2_round_f16_f(dot_g);
                const float sig = 1.0f / (1.0f + expf(-gl));
                mix_acc += sig * hix2_h_bits2f(s_hat_col[static_cast<uint64_t>(c) * H]);
            }
        }
        if (lane == 0u) {
            s_out[wave] = hix2_f2h_bits(mix_acc * args.inv_hc);
        }
    }
    __syncthreads();
    if (tid < 4u && (i_base + tid) < H) {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[static_cast<uint64_t>(t) * H + i_base + tid] = s_out[tid];
    }
}
