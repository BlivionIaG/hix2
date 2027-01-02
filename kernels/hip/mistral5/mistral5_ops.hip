#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_conv2d.h"
#include "hix2_fwht.h"
#include "hix2_kir_act_quant.h"
#include "hix2_kir_glp.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kv_ring.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

namespace {

__device__ __forceinline__ float m5_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float m5_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

__device__ __forceinline__ float m5_silu_f32(float x) {
    return x * m5_sigmoid_f32(x);
}

__device__ __forceinline__ uint32_t m5_float_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint16_t m5_gdp_conv4_step(
    float w0, float w1, float w2, float w3,
    uint16_t& h0, uint16_t& h1, uint16_t& h2, uint16_t x_b
) {
    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
    h0 = h1;
    h1 = h2;
    h2 = x_b;
    return hix2_f2h_bits(m5_silu_f32(y));
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Wide Residual: Embedding Init, Fused Read+RMSNorm, Fused Write
// ---------------------------------------------------------------------------

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_embed_init_f16(Hix2Mistral5WideEmbedArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    uint16_t v = 0u;
    if (args.tokens_va == 0ull) {
        // Broadcast [m_tokens, hidden_size] buffer into S residual streams
        v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
            static_cast<uint64_t>(t) * args.hidden_size + d];
    } else {
        const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[t];
        if (args.vocab_count == 0u) {
            v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
                static_cast<uint64_t>(tok) * args.hidden_size + d];
        } else if (tok >= args.vocab_start && (tok - args.vocab_start) < args.vocab_count) {
            v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
                static_cast<uint64_t>(tok - args.vocab_start) * args.hidden_size + d];
        }
    }
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_embed_init_i8(Hix2Mistral5WideEmbedI8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    uint16_t v = 0u;
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[t];
    const uint32_t local_tok = (args.vocab_count == 0u) ? tok : (tok - args.vocab_start);
    const bool in_shard = (args.vocab_count == 0u) || (tok >= args.vocab_start && local_tok < args.vocab_count);
    if (in_shard) {
        const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[local_tok]);
        const float q = static_cast<float>(reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va)[
            static_cast<uint64_t>(local_tok) * args.hidden_size + d]);
        v = hix2_f2h_bits(q * sc);
    }
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (n_vis, (hidden_size + 255) / 256, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_embed_inject_f16(Hix2Mistral5EmbedInjectArgs args) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i >= args.n_vis || d >= args.hidden_size) return;

    const uint32_t t = reinterpret_cast<G_CPTR(uint32_t)>(args.vis_pos_va)[i];
    if (t >= args.m_tokens) return;

    const uint16_t v = reinterpret_cast<G_CPTR(uint16_t)>(args.vis_emb_va)[
        static_cast<uint64_t>(i) * args.hidden_size + d];
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_read_rmsnorm_f16(Hix2Mistral5WideReadNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_w[8];
    __shared__ float s_red[8];

    G_CPTR(float) rlog = reinterpret_cast<G_CPTR(float)>(args.read_logit_va);
    const uint32_t S = args.num_streams;
    if (static_cast<uint32_t>(tid) < S && static_cast<uint32_t>(tid) < 8u) {
        s_w[tid] = m5_sigmoid_f32(rlog[tid]);
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t H = args.hidden_size;
    G_CPTR(uint16_t) st_row = reinterpret_cast<G_CPTR(uint16_t)>(args.streams_va) +
                              static_cast<uint64_t>(t) * S * H;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && H <= 4096u && S <= 8u &&
        ((args.streams_va | args.out_va) & 15ull) == 0ull &&
        (args.norm_w_va == 0ull || (args.norm_w_va & 15ull) == 0ull)) {
        const uint32_t n_vec = H >> 3;
        float acc0[8] = {};
        float acc1[8] = {};
        float sq = 0.0f;
        const uint32_t v0 = static_cast<uint32_t>(tid);
        const uint32_t v1 = v0 + 256u;

        auto load_vec = [&](uint32_t v_idx, float (&acc)[8]) __attribute__((always_inline)) {
            const uint32_t d8 = v_idx * 8u;
            for (uint32_t s = 0u; s < S; ++s) {
                const float sw = s_w[s];
                const uint4 vec = *reinterpret_cast<G_CPTR(uint4)>(st_row + static_cast<uint64_t>(s) * H + d8);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                hix2_kir::unpack_h2_word(vec.x, a0, a1);
                hix2_kir::unpack_h2_word(vec.y, a2, a3);
                hix2_kir::unpack_h2_word(vec.z, a4, a5);
                hix2_kir::unpack_h2_word(vec.w, a6, a7);
                acc[0] += sw * a0; acc[1] += sw * a1; acc[2] += sw * a2; acc[3] += sw * a3;
                acc[4] += sw * a4; acc[5] += sw * a5; acc[6] += sw * a6; acc[7] += sw * a7;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += acc[i] * acc[i];
        };
        if (v0 < n_vec) load_vec(v0, acc0);
        if (v1 < n_vec) load_vec(v1, acc1);

        if (args.norm_w_va == 0ull) {
            if (v0 < n_vec) {
                *reinterpret_cast<G_PTR(uint4)>(out_row + v0 * 8u) = make_uint4(
                    hix2_kir::pack_h2_bits_rn(acc0[0], acc0[1]), hix2_kir::pack_h2_bits_rn(acc0[2], acc0[3]),
                    hix2_kir::pack_h2_bits_rn(acc0[4], acc0[5]), hix2_kir::pack_h2_bits_rn(acc0[6], acc0[7]));
            }
            if (v1 < n_vec) {
                *reinterpret_cast<G_PTR(uint4)>(out_row + v1 * 8u) = make_uint4(
                    hix2_kir::pack_h2_bits_rn(acc1[0], acc1[1]), hix2_kir::pack_h2_bits_rn(acc1[2], acc1[3]),
                    hix2_kir::pack_h2_bits_rn(acc1[4], acc1[5]), hix2_kir::pack_h2_bits_rn(acc1[6], acc1[7]));
            }
            return;
        }
        const float tot_sq = hix2_kir::block_sum_f32<256>(sq, tid, s_red);
        const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
        auto store_norm = [&](uint32_t v_idx, const float (&acc)[8]) __attribute__((always_inline)) {
            const uint32_t d8 = v_idx * 8u;
            const uint4 wv = *reinterpret_cast<G_CPTR(uint4)>(nw + d8);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            hix2_kir::unpack_h2_word(wv.x, w0, w1);
            hix2_kir::unpack_h2_word(wv.y, w2, w3);
            hix2_kir::unpack_h2_word(wv.z, w4, w5);
            hix2_kir::unpack_h2_word(wv.w, w6, w7);
            *reinterpret_cast<G_PTR(uint4)>(out_row + d8) = make_uint4(
                hix2_kir::pack_h2_bits_rn((acc[0] * inv_rms) * w0, (acc[1] * inv_rms) * w1),
                hix2_kir::pack_h2_bits_rn((acc[2] * inv_rms) * w2, (acc[3] * inv_rms) * w3),
                hix2_kir::pack_h2_bits_rn((acc[4] * inv_rms) * w4, (acc[5] * inv_rms) * w5),
                hix2_kir::pack_h2_bits_rn((acc[6] * inv_rms) * w6, (acc[7] * inv_rms) * w7));
        };
        if (v0 < n_vec) store_norm(v0, acc0);
        if (v1 < n_vec) store_norm(v1, acc1);
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[static_cast<uint64_t>(s) * H + d]);
        }
        sq += acc * acc;
        if (args.norm_w_va == 0ull) {
            out_row[d] = hix2_f2h_bits(acc);
        }
    }
    if (args.norm_w_va == 0ull) return;

    const float tot_sq = hix2_kir::block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);

    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[static_cast<uint64_t>(s) * H + d]);
        }
        out_row[d] = hix2_f2h_bits((acc * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_f16(Hix2Mistral5WideWriteArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d;
    float y = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[y_idx]);
    if (args.y1_va != 0ull) {
        y += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[y_idx]);
    }

    G_CPTR(float) ret_l = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va);
    G_CPTR(float) wrt_l = reinterpret_cast<G_CPTR(float)>(args.write_logit_va);
    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H;

    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = 1.0f - args.max_forget * m5_sigmoid_f32(-ret_l[s]);
        const float w_fac = 2.0f * m5_sigmoid_f32(wrt_l[s]);
        const uint64_t idx = static_cast<uint64_t>(s) * H + d;
        const float prev = hix2_h_bits2f(st_row[idx]);
        st_row[idx] = hix2_f2h_bits(r_fac * prev + w_fac * y);
    }
}

// ---------------------------------------------------------------------------
// 2. Clamped ReLU^2, LayerNorm, RMSNorm+Residual, MTP Concat Prep
// ---------------------------------------------------------------------------

// Grid: (ceil(n_elems / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_clamped_relu2_f16(Hix2Mistral5ActArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (idx >= args.n_elems) return;

    float v = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.x_va)[idx]);
    if (v <= 0.0f) {
        v = 0.0f;
    } else {
        const float z = (args.clamp_scale > 0.0f)
            ? (args.clamp_scale * tanhf(v / args.clamp_scale))
            : v;
        v = z * z;
    }
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_bits(v);
}

// Fused clampedReLU^2 + FWHT128 + per-row dynamic int8 quant (k_cols <= 3072, k_cols % 128 == 0)
// Grid: (n_rows, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_clamped_relu2_fwht_i8(Hix2FwhtQuantI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles = args.k_cols >> 7;
    if (pid >= args.n_rows || tiles == 0u || tiles > 24u) return;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const float clamp_scale = args.gate_cap;

    __shared__ float s_am[8];

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) +
                             static_cast<uint64_t>(xrow) * args.k_cols;
    G_PTR(int8_t) out_row = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) +
                            static_cast<uint64_t>(pid) * args.k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    auto eval_act = [&](float v) __attribute__((always_inline)) -> float {
        if (v <= 0.0f) return 0.0f;
        const float z = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(v / clamp_scale)) : v;
        return hix2_h_bits2f(hix2_f2h_bits(z * z));
    };

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;

    auto load_rot_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        const uint2 v2 = *reinterpret_cast<G_CPTR(uint2)>(x_row + base_c);
        float a0, a1, a2, a3;
        hix2_kir::unpack_h2_word(v2.x, a0, a1);
        hix2_kir::unpack_h2_word(v2.y, a2, a3);
        dst[0] = eval_act(a0) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 0u);
        dst[1] = eval_act(a1) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 1u);
        dst[2] = eval_act(a2) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 2u);
        dst[3] = eval_act(a3) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 3u);
        hix2_fwht128_wave32_regs(dst, lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(dst[0]), fabsf(dst[1])), fmaxf(fabsf(dst[2]), fabsf(dst[3]))));
    };

    load_rot_slot(wave, r0);
    if (tiles > 8u) load_rot_slot(wave + 8u, r1);
    if (tiles > 16u) load_rot_slot(wave + 16u, r2);

    am = hix2_kir::wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    hix2_kir::kir_lds_barrier();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    auto store_slot = [&](uint32_t t_idx, const float (&src)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint32_t)>(out_row + base_c) =
            hix2_pack_i8x4_from_f(src[0], src[1], src[2], src[3], inv);
    };

    store_slot(wave, r0);
    if (tiles > 8u) store_slot(wave + 8u, r1);
    if (tiles > 16u) store_slot(wave + 16u, r2);
    if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_layernorm_f16(Hix2Mistral5LayerNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va);
    G_CPTR(uint16_t) b_p = (args.b_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) : nullptr;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    float sum = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        sum += hix2_h_bits2f(x_row[d]);
    }
    const float mean = hix2_kir::block_sum_f32<256>(sum, tid, s_red) / static_cast<float>(H);

    float var_sum = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float df = hix2_h_bits2f(x_row[d]) - mean;
        var_sum += df * df;
    }
    const float inv_std = rsqrtf(hix2_kir::block_sum_f32<256>(var_sum, tid, s_red) / static_cast<float>(H) + args.eps);

    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float norm = (hix2_h_bits2f(x_row[d]) - mean) * inv_std;
        const float bias = (b_p != nullptr) ? hix2_h_bits2f(b_p[d]) : 0.0f;
        out_row[d] = hix2_f2h_bits(norm * hix2_h_bits2f(w_p[d]) + bias);
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_rmsnorm_add_f16(Hix2Mistral5RmsNormAddArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t row_off = static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + row_off;
    G_CPTR(uint16_t) a0_row = (args.add0_va != 0ull) ? (reinterpret_cast<G_CPTR(uint16_t)>(args.add0_va) + row_off) : nullptr;
    G_CPTR(uint16_t) a1_row = (args.add1_va != 0ull) ? (reinterpret_cast<G_CPTR(uint16_t)>(args.add1_va) + row_off) : nullptr;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out_res = (args.out_res_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_res_va) + row_off) : nullptr;
    G_PTR(uint16_t) out_norm = (args.out_norm_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_norm_va) + row_off) : nullptr;

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float v = hix2_h_bits2f(x_row[d]);
        if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
        if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        sq += v * v;
        if (out_res != nullptr) out_res[d] = hix2_f2h_bits(v);
    }
    if (out_norm == nullptr) return;
    const float inv_rms = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(H) + args.eps);
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float v;
        if (out_res != nullptr) {
            v = hix2_h_bits2f(out_res[d]);
        } else {
            v = hix2_h_bits2f(x_row[d]);
            if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
            if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        }
        out_norm[d] = hix2_f2h_bits((v * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// Grid: (m_tokens, 2, 1), Block: (256)
// blockIdx.y == 0 normalizes hidden, blockIdx.y == 1 normalizes embed into out[m, 2*H]
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_mtp_prep_f16(Hix2Mistral5MtpPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t which = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || which >= 2u) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t src_va = (which == 0u) ? args.hidden_va : args.embed_va;
    const uint64_t nw_va = (which == 0u) ? args.norm_h_va : args.norm_e_va;
    const uint32_t dst_slot = (args.swap_order != 0u) ? (1u - which) : which;

    G_CPTR(uint16_t) src_row = reinterpret_cast<G_CPTR(uint16_t)>(src_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(nw_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              static_cast<uint64_t>(t) * (2u * H) + static_cast<uint64_t>(dst_slot) * H;

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float v = hix2_h_bits2f(src_row[d]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(H) + args.eps);
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        out_row[d] = hix2_f2h_bits((hix2_h_bits2f(src_row[d]) * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// ---------------------------------------------------------------------------
// 3. Gated Delta Product (GDP): Causal Conv4+SiLU & 3-Householder Recurrence
// ---------------------------------------------------------------------------

// Grid: (ceil(channels / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_f16(Hix2Mistral5GdpConvArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels) return;

    const uint32_t C = args.channels;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

// Grid: (ceil(channels / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_banked_f16(Hix2Mistral5GdpConvBankedArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.num_banks == 0u) return;

    const uint32_t C = args.channels;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_bank_vas[args.base_bank]) +
                               static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        G_PTR(uint16_t) st_dst = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                 static_cast<uint64_t>(c) * 3u;
        st_dst[0] = h0; st_dst[1] = h1; st_dst[2] = h2;
    }
}

namespace {

template <bool BANKED, typename ArgsT>
__device__ __forceinline__ void m5_gdp_step_impl(const ArgsT& args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // 32 KB state tile + vectors in LDS -> zero VGPR spills for d_v=64, d_k=128
    __shared__ float s_S[64 * 128];
    __shared__ float s_vec[128];
    __shared__ float s_dot[64];
    __shared__ float s_red[4];

    const uint64_t head_state_elems = 64u * 128u;
    G_CPTR(float) st_src = nullptr;
    if constexpr (BANKED) {
        st_src = reinterpret_cast<G_CPTR(float)>(args.state_bank_vas[args.base_bank]) +
                 static_cast<uint64_t>(hv) * head_state_elems;
    } else {
        st_src = reinterpret_cast<G_CPTR(float)>(args.state_io_va) +
                 static_cast<uint64_t>(hv) * head_state_elems;
    }

#pragma unroll 4
    for (uint32_t dv = 0u; dv < 64u; ++dv) {
        s_S[dv * 128u + static_cast<uint32_t>(tid)] = st_src[static_cast<uint64_t>(dv) * 128u + tid];
    }
    hix2_kir::kir_lds_barrier();

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va);
    G_CPTR(uint16_t) v_p = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va);
    G_CPTR(uint16_t) a_p = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_p = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) + static_cast<uint64_t>(hv) * 64u;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
    const float nw_val = (tid < 64) ? hix2_h_bits2f(nw_p[tid]) : 0.0f;

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const float a_raw = hix2_h_bits2f(a_p[static_cast<uint64_t>(t) * args.num_heads + hv]);
        const float decay_t = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));

        // 3 Householder delta-rule updates: k is [T, n_h, 3, 128], v is [T, n_h, 3, 64]
#pragma unroll 1
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const float kf = hix2_h_bits2f(k_p[((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh) * 128u + tid]);
            const float k_sq = hix2_kir::block_sum_f32<128>(kf * kf, tid, s_red);
            const float kn = kf * rsqrtf(k_sq + args.l2_eps);
            s_vec[tid] = kn;
            hix2_kir::kir_lds_barrier();

            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;

            // Compute s_dot[dv] = sum_{dk=0..127} s_S[dv, dk] * s_vec[dk] across 4 warps (4 rows/step)
#pragma unroll 2
            for (int r0 = 0; r0 < 64; r0 += 4) {
                const int dv = r0 + wave;
                float dsum = s_S[dv * 128 + lane] * s_vec[lane]
                           + s_S[dv * 128 + 32 + lane] * s_vec[32 + lane]
                           + s_S[dv * 128 + 64 + lane] * s_vec[64 + lane]
                           + s_S[dv * 128 + 96 + lane] * s_vec[96 + lane];
                dsum = hix2_kir::wave_sum_f32(dsum);
                if (lane == 0) s_dot[dv] = dsum;
            }
            hix2_kir::kir_lds_barrier();

            const float kv_scale_kn = s_vec[tid] * beta;
            const uint64_t v_base = ((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh) * 64u;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                const float vf = hix2_h_bits2f(v_p[v_base + dv]);
                const float delta = vf - decay * s_dot[dv];
                s_S[dv * 128u + static_cast<uint32_t>(tid)] = decay * s_S[dv * 128u + static_cast<uint32_t>(tid)] + kv_scale_kn * delta;
            }
            hix2_kir::kir_lds_barrier();
        }

        // Readout y = S @ qn, then per-head RMSNorm + SiLU(z) gate
        const float qf = hix2_h_bits2f(q_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 128u + tid]);
        const float q_sq = hix2_kir::block_sum_f32<128>(qf * qf, tid, s_red);
        s_vec[tid] = qf * rsqrtf(q_sq + args.l2_eps) * args.q_scale;
        hix2_kir::kir_lds_barrier();

#pragma unroll 2
        for (int r0 = 0; r0 < 64; r0 += 4) {
            const int dv = r0 + wave;
            float ysum = s_S[dv * 128 + lane] * s_vec[lane]
                       + s_S[dv * 128 + 32 + lane] * s_vec[32 + lane]
                       + s_S[dv * 128 + 64 + lane] * s_vec[64 + lane]
                       + s_S[dv * 128 + 96 + lane] * s_vec[96 + lane];
            ysum = hix2_kir::wave_sum_f32(ysum);
            if (lane == 0) s_dot[dv] = ysum;
        }
        hix2_kir::kir_lds_barrier();

        const float yg = (tid < 64) ? (s_dot[tid] * m5_silu_f32(hix2_h_bits2f(z_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 64u + tid]))) : 0.0f;
        const float y_sq = hix2_kir::block_sum_f32<128>(yg * yg, tid, s_red);
        if (tid < 64) {
            const float inv_rms = rsqrtf(y_sq / 64.0f + args.norm_eps);
            const uint64_t o_idx = (static_cast<uint64_t>(t) * args.num_heads + hv) * 64u + tid;
            out_p[o_idx] = hix2_f2h_bits((yg * inv_rms) * nw_val);
        }
        hix2_kir::kir_lds_barrier();

        if constexpr (BANKED) {
            const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
            G_PTR(float) st_dst = reinterpret_cast<G_PTR(float)>(args.state_bank_vas[dst_bank]) +
                                  static_cast<uint64_t>(hv) * head_state_elems;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                st_dst[static_cast<uint64_t>(dv) * 128u + tid] = s_S[dv * 128u + static_cast<uint32_t>(tid)];
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    if constexpr (!BANKED) {
        if (args.update_state != 0u) {
            G_PTR(float) st_dst = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                                  static_cast<uint64_t>(hv) * head_state_elems;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                st_dst[static_cast<uint64_t>(dv) * 128u + tid] = s_S[dv * 128u + static_cast<uint32_t>(tid)];
            }
        }
    }
}

}  // namespace

// Grid: (num_heads, 1, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_f32(Hix2Mistral5GdpStepArgs args) {
    m5_gdp_step_impl<false>(args);
}

// Grid: (num_heads, 1, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_banked_f32(Hix2Mistral5GdpStepBankedArgs args) {
    if (args.num_banks == 0u) return;
    m5_gdp_step_impl<true>(args);
}

// Grid: (ceil(max_ch / 512), ceil(m_tokens / chunk_t), 3), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_2d_f16(Hix2Mistral5GdpConv3Args args) {
    if (args.chunk_t == 0u) return;
    const uint32_t seg = static_cast<uint32_t>(blockIdx.z);
    if (seg == 0u) {
        hix2_conv2d_causal_silu_f16_k4(args.q_in_va, args.q_out_va, args.q_w_va, args.q_state_va, args.m_tokens, args.q_channels, args.chunk_t);
    } else if (seg == 1u) {
        hix2_conv2d_causal_silu_f16_k4(args.k_in_va, args.k_out_va, args.k_w_va, args.k_state_va, args.m_tokens, args.k_channels, args.chunk_t);
    } else if (seg == 2u) {
        hix2_conv2d_causal_silu_f16_k4(args.v_in_va, args.v_out_va, args.v_w_va, args.v_state_va, args.m_tokens, args.v_channels, args.chunk_t);
    }
}

// Grid: (ceil(max_ch / 512), 1, 3), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv_state_commit_f16(Hix2Mistral5GdpConv3Args args) {
    if (args.update_state == 0u || args.m_tokens == 0u) return;
    const uint32_t seg = static_cast<uint32_t>(blockIdx.z);
    if (seg == 0u) {
        hix2_conv2d_state_commit_f16(args.q_in_va, args.q_state_va, args.m_tokens, args.q_channels, 4u, 1u);
    } else if (seg == 1u) {
        hix2_conv2d_state_commit_f16(args.k_in_va, args.k_state_va, args.m_tokens, args.k_channels, 4u, 1u);
    } else if (seg == 2u) {
        hix2_conv2d_state_commit_f16(args.v_in_va, args.v_state_va, args.m_tokens, args.v_channels, 4u, 1u);
    }
}

// Grid: (m_tokens, num_heads, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_prefill_prep_f32(Hix2Mistral5GdpPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hv = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5; // 0=q, 1=k0, 2=k1, 3=k2
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;

    __shared__ float s_vec[4][128];
    __shared__ float s_meta[10];

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_conv_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_conv_va);

    uint2 raw_u2;
    if (wave == 0u) {
        raw_u2 = *reinterpret_cast<G_CPTR(uint2)>(
            q_p + (static_cast<uint64_t>(t) * args.num_heads + hv) * 128u + d0);
    } else {
        raw_u2 = *reinterpret_cast<G_CPTR(uint2)>(
            k_p + ((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + (wave - 1u)) * 128u + d0);
    }

    float x0, x1, x2, x3;
    hix2_kir::unpack_h2_word(raw_u2.x, x0, x1);
    hix2_kir::unpack_h2_word(raw_u2.y, x2, x3);
    const float sq = hix2_kir::wave_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv = rsqrtf(sq + args.l2_eps) * ((wave == 0u) ? args.q_scale : 1.0f);
    const f32x4 nv = f32x4{x0 * inv, x1 * inv, x2 * inv, x3 * inv};

    *reinterpret_cast<f32x4*>(&s_vec[wave][d0]) = nv;
    G_PTR(f32x4) qk_out = reinterpret_cast<G_PTR(f32x4)>(args.qk_norm_out_va) +
                          ((static_cast<uint64_t>(hv) * args.m_tokens + t) * 4u + wave) * 32u;
    qk_out[lane] = nv;

    if (wave == 3u && lane == 0u) {
        const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
        const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
        const float a_raw = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.a_va)[static_cast<uint64_t>(t) * args.num_heads + hv]);
        s_meta[0] = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));
        G_CPTR(uint16_t) bp = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) +
                              (static_cast<uint64_t>(t) * args.num_heads + hv) * 3u;
        s_meta[1] = m5_sigmoid_f32(hix2_h_bits2f(bp[0]));
        s_meta[2] = m5_sigmoid_f32(hix2_h_bits2f(bp[1]));
        s_meta[3] = m5_sigmoid_f32(hix2_h_bits2f(bp[2]));
    }
    hix2_kir::kir_lds_barrier();

    if (wave < 3u) {
        const f32x4 vq = *reinterpret_cast<const f32x4*>(&s_vec[0][d0]);
        const f32x4 vk0 = *reinterpret_cast<const f32x4*>(&s_vec[1][d0]);
        const f32x4 vk1 = *reinterpret_cast<const f32x4*>(&s_vec[2][d0]);
        const f32x4 vk2 = *reinterpret_cast<const f32x4*>(&s_vec[3][d0]);
        auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        };
        if (wave == 0u) {
            float qk0 = dot4(vq, vk0);
            float qk1 = dot4(vq, vk1);
            hix2_kir::wave_sum2_f32(qk0, qk1);
            if (lane == 0u) {
                s_meta[7] = qk0;
                s_meta[8] = qk1;
            }
        } else if (wave == 1u) {
            float qk2 = dot4(vq, vk2);
            float d01 = dot4(vk0, vk1);
            hix2_kir::wave_sum2_f32(qk2, d01);
            if (lane == 0u) {
                s_meta[9] = qk2;
                s_meta[4] = s_meta[2] * d01;
            }
        } else {
            float d02 = dot4(vk0, vk2);
            float d12 = dot4(vk1, vk2);
            hix2_kir::wave_sum2_f32(d02, d12);
            if (lane == 0u) {
                s_meta[5] = s_meta[3] * d02;
                s_meta[6] = s_meta[3] * d12;
            }
        }
    }
    hix2_kir::kir_lds_barrier();

    if (tid < 10u) {
        G_PTR(float) m_out = reinterpret_cast<G_PTR(float)>(args.meta_out_va) +
                             (static_cast<uint64_t>(hv) * args.m_tokens + t) * 16u;
        m_out[tid] = s_meta[tid];
    }
}

namespace {

template <uint32_t DV_ROWS>
__device__ __forceinline__ void m5_gdp_step_prefill_impl(Hix2Mistral5GdpStepPrefillArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t dv0 = static_cast<uint32_t>(blockIdx.y) * DV_ROWS;
    if (hv >= args.num_heads || dv0 >= 64u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    G_PTR(f32x4) state_base = reinterpret_cast<G_PTR(f32x4)>(args.state_io_va) +
                              (static_cast<uint64_t>(hv) * 64u + dv0) * 32u;

    f32x4 s_reg[DV_ROWS];
    #pragma unroll
    for (uint32_t r = 0u; r < DV_ROWS; ++r) {
        s_reg[r] = state_base[static_cast<uint64_t>(r) * 32u + lane];
    }

    G_CPTR(f32x4) qk_base = reinterpret_cast<G_CPTR(f32x4)>(args.qk_norm_va) +
                            static_cast<uint64_t>(hv) * args.m_tokens * 128u;
    G_CPTR(float) meta_base = reinterpret_cast<G_CPTR(float)>(args.meta_va) +
                              static_cast<uint64_t>(hv) * args.m_tokens * 16u;
    G_CPTR(uint16_t) v_base = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) +
                                 static_cast<uint64_t>(hv) * 192u + dv0;
    const uint32_t v_tok_stride = args.num_heads * 192u;
    G_PTR(float) y_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va) +
                          static_cast<uint64_t>(hv) * 64u + dv0;
    const uint32_t y_tok_stride = args.num_heads * 64u;

    if (args.m_tokens == 0u) return;

    auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
        return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], a[0] * b[0])));
    };

    if constexpr (DV_ROWS == 1u) {
        // Software-pipeline qk_norm[t+1] + v[t+1] + meta[t+1] loads across wave_sum4_f32
        // to hide global latency inside the serial token recurrence (zero extra VRAM/LDS).
        f32x4 nvq = qk_base[0u * 32u + lane];
        f32x4 nk0 = qk_base[1u * 32u + lane];
        f32x4 nk1 = qk_base[2u * 32u + lane];
        f32x4 nk2 = qk_base[3u * 32u + lane];
        uint16_t n_v0 = v_base[0u * 64u];
        uint16_t n_v1 = v_base[1u * 64u];
        uint16_t n_v2 = v_base[2u * 64u];
        G_CPTR(float) mp_cur = meta_base;
        f32x4 s = s_reg[0];

        for (uint32_t t = 0u; t < args.m_tokens; ++t) {
            const f32x4 vq = nvq;
            const f32x4 vk0 = nk0;
            const f32x4 vk1 = nk1;
            const f32x4 vk2 = nk2;
            const float v0 = hix2_h_bits2f(n_v0);
            const float v1 = hix2_h_bits2f(n_v1);
            const float v2 = hix2_h_bits2f(n_v2);
            const float decay = mp_cur[0];
            const float b0 = mp_cur[1];
            const float b1 = mp_cur[2];
            const float b2 = mp_cur[3];
            const float c01 = mp_cur[4];
            const float c02 = mp_cur[5];
            const float c12 = mp_cur[6];
            const float qk0 = mp_cur[7];
            const float qk1 = mp_cur[8];
            const float qk2 = mp_cur[9];

            float p0 = dot4(s, vk0);
            float p1 = dot4(s, vk1);
            float p2 = dot4(s, vk2);
            float pq = dot4(s, vq);

            if (t + 1u < args.m_tokens) {
                G_CPTR(f32x4) qkn = qk_base + static_cast<uint64_t>(t + 1u) * 128u;
                nvq = qkn[0u * 32u + lane];
                nk0 = qkn[1u * 32u + lane];
                nk1 = qkn[2u * 32u + lane];
                nk2 = qkn[3u * 32u + lane];
                G_CPTR(uint16_t) vn = v_base + static_cast<uint64_t>(t + 1u) * v_tok_stride;
                n_v0 = vn[0u * 64u];
                n_v1 = vn[1u * 64u];
                n_v2 = vn[2u * 64u];
                mp_cur = meta_base + static_cast<uint64_t>(t + 1u) * 16u;
            }

            hix2_kir::wave_sum4_f32(p0, p1, p2, pq);
            // Prevent LLVM from sinking pq's final permlanex16 under EXEC=(lane==0).
            asm volatile("" : "+v"(pq));

            const float e0 = b0 * (v0 - decay * p0);
            const float e1 = b1 * (v1 - decay * p1) - c01 * e0;
            const float e2 = b2 * (v2 - decay * p2) - c02 * e0 - c12 * e1;
            if (lane == 0u) {
                y_base[static_cast<uint64_t>(t) * y_tok_stride] =
                    decay * pq + qk0 * e0 + qk1 * e1 + qk2 * e2;
            }
            s = f32x4{
                fmaf(e2, vk2[0], fmaf(e1, vk1[0], fmaf(e0, vk0[0], decay * s[0]))),
                fmaf(e2, vk2[1], fmaf(e1, vk1[1], fmaf(e0, vk0[1], decay * s[1]))),
                fmaf(e2, vk2[2], fmaf(e1, vk1[2], fmaf(e0, vk0[2], decay * s[2]))),
                fmaf(e2, vk2[3], fmaf(e1, vk1[3], fmaf(e0, vk0[3], decay * s[3]))),
            };
        }
        s_reg[0] = s;
    } else {
        for (uint32_t t = 0u; t < args.m_tokens; ++t) {
            G_CPTR(float) mp = meta_base + static_cast<uint64_t>(t) * 16u;
            const float decay = mp[0];
            const float b0 = mp[1];
            const float b1 = mp[2];
            const float b2 = mp[3];
            const float c01 = mp[4];
            const float c02 = mp[5];
            const float c12 = mp[6];
            const float qk0 = mp[7];
            const float qk1 = mp[8];
            const float qk2 = mp[9];

            G_CPTR(f32x4) qkp = qk_base + static_cast<uint64_t>(t) * 128u;
            const f32x4 vq = qkp[0u * 32u + lane];
            const f32x4 vk0 = qkp[1u * 32u + lane];
            const f32x4 vk1 = qkp[2u * 32u + lane];
            const f32x4 vk2 = qkp[3u * 32u + lane];

            float p0[DV_ROWS], p1[DV_ROWS], p2[DV_ROWS], pq[DV_ROWS];
            #pragma unroll
            for (uint32_t r = 0u; r < DV_ROWS; ++r) {
                p0[r] = dot4(s_reg[r], vk0);
                p1[r] = dot4(s_reg[r], vk1);
                p2[r] = dot4(s_reg[r], vk2);
                pq[r] = dot4(s_reg[r], vq);
                hix2_kir::wave_sum4_f32(p0[r], p1[r], p2[r], pq[r]);
            }

            G_CPTR(uint16_t) vp = v_base + static_cast<uint64_t>(t) * v_tok_stride;
            G_PTR(float) yp = y_base + static_cast<uint64_t>(t) * y_tok_stride;
            #pragma unroll
            for (uint32_t r = 0u; r < DV_ROWS; ++r) {
                const float v0 = hix2_h_bits2f(vp[0u * 64u + r]);
                const float v1 = hix2_h_bits2f(vp[1u * 64u + r]);
                const float v2 = hix2_h_bits2f(vp[2u * 64u + r]);
                const float e0 = b0 * (v0 - decay * p0[r]);
                const float e1 = b1 * (v1 - decay * p1[r]) - c01 * e0;
                const float e2 = b2 * (v2 - decay * p2[r]) - c02 * e0 - c12 * e1;
                if (lane == 0u) yp[r] = decay * pq[r] + qk0 * e0 + qk1 * e1 + qk2 * e2;
                s_reg[r][0] = decay * s_reg[r][0] + e0 * vk0[0] + e1 * vk1[0] + e2 * vk2[0];
                s_reg[r][1] = decay * s_reg[r][1] + e0 * vk0[1] + e1 * vk1[1] + e2 * vk2[1];
                s_reg[r][2] = decay * s_reg[r][2] + e0 * vk0[2] + e1 * vk1[2] + e2 * vk2[2];
                s_reg[r][3] = decay * s_reg[r][3] + e0 * vk0[3] + e1 * vk1[3] + e2 * vk2[3];
            }
        }
    }

    if (args.update_state != 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < DV_ROWS; ++r) {
            state_base[static_cast<uint64_t>(r) * 32u + lane] = s_reg[r];
        }
    }
}

}  // namespace

// Grid: (num_heads, 64, 1), Block: (32)
extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_gdp_step_prefill_f32(Hix2Mistral5GdpStepPrefillArgs args) {
    m5_gdp_step_prefill_impl<1u>(args);
}

// ---------------------------------------------------------------------------
// Chunkwise WY (C=16, 3C=48) GDP Prefill — zero extra VRAM (reuses dead q_conv+k_conv)
// Per (hv, chunk) layout (12,544 B = 49 * 256 B):
//   [0 .. 9215]      T_cm[48][48]   column-major (L^{-1})[row, col]
//   [9216 .. 12287]  QK_T[48][16]   causal intra-chunk weights
//   [12288 .. 12351] P[16]          prefix decay product prod_{r=0..t} dec[r]
//   [12352 .. 12415] D_end[16]      suffix decay product prod_{r=s+1..clen-1} dec[r]
//   [12416 .. 12543] pad (128 B)
// ---------------------------------------------------------------------------

// Grid: (num_heads, ceil(m_tokens / 16), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_wy_prep_c16_f32(Hix2Mistral5GdpWyArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ch = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_chunks = (args.m_tokens + 15u) >> 4;
    if (hv >= args.num_heads || ch >= n_chunks) return;

    const uint32_t c0 = ch << 4;
    const uint32_t clen = (args.m_tokens - c0 < 16u) ? (args.m_tokens - c0) : 16u;
    const uint32_t R = clen * 3u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;

    __shared__ __attribute__((aligned(16))) float s_k[48][128];
    __shared__ __attribute__((aligned(16))) float s_q[16][128];
    __shared__ float s_L[48][48];
    __shared__ float s_T[48][49]; // stride 49 (coprime to 32) avoids column-solve bank conflicts
    __shared__ float s_dec[16];
    __shared__ float s_b[48];
    __shared__ float s_c[48];
    __shared__ float s_qk[48];

    G_CPTR(f32x4) qk_base = reinterpret_cast<G_CPTR(f32x4)>(args.qk_norm_va) +
                            (static_cast<uint64_t>(hv) * args.m_tokens + c0) * 128u;
    G_CPTR(float) meta_base = reinterpret_cast<G_CPTR(float)>(args.meta_va) +
                              (static_cast<uint64_t>(hv) * args.m_tokens + c0) * 16u;
    const uint64_t wy_off = (static_cast<uint64_t>(hv) * n_chunks + ch) *
                            static_cast<uint64_t>(HIX2_M5_GDP_WY_CHUNK_BYTES);
    G_PTR(float) t_cm_out = reinterpret_cast<G_PTR(float)>(args.wy_va + wy_off);
    G_PTR(float) qk_t_out = reinterpret_cast<G_PTR(float)>(args.wy_va + wy_off + 9216ull);
    G_PTR(float) p_out = reinterpret_cast<G_PTR(float)>(args.wy_va + wy_off + 12288ull);
    G_PTR(float) d_end_out = reinterpret_cast<G_PTR(float)>(args.wy_va + wy_off + 12352ull);

    // Stage 1: cooperative load of qk_norm (reads 1x instead of 64x!) and meta
    const uint32_t vec_cnt = clen * 4u * 32u;
    for (uint32_t idx = tid; idx < vec_cnt; idx += 256u) {
        const uint32_t l = idx & 31u;
        const uint32_t tw = idx >> 5;
        const uint32_t t = tw >> 2;
        const uint32_t w = tw & 3u;
        const f32x4 v = qk_base[static_cast<uint64_t>(idx)];
        if (w == 0u) {
            *reinterpret_cast<f32x4*>(&s_q[t][l * 4u]) = v;
        } else {
            *reinterpret_cast<f32x4*>(&s_k[t * 3u + (w - 1u)][l * 4u]) = v;
        }
    }
    if (tid < clen) {
        G_CPTR(float) mp = meta_base + static_cast<uint64_t>(tid) * 16u;
        s_dec[tid] = mp[0];
        s_b[tid * 3u + 0u] = mp[1];
        s_b[tid * 3u + 1u] = mp[2];
        s_b[tid * 3u + 2u] = mp[3];
        s_c[tid * 3u + 0u] = mp[4];
        s_c[tid * 3u + 1u] = mp[5];
        s_c[tid * 3u + 2u] = mp[6];
        s_qk[tid * 3u + 0u] = mp[7];
        s_qk[tid * 3u + 1u] = mp[8];
        s_qk[tid * 3u + 2u] = mp[9];
    }
    hix2_kir::kir_lds_barrier();

    // Stage 2: prefix/suffix decays + diagonal 3x3 blocks of L & QK_T + strictly lower Gram pairs
    if (tid == 0u) {
        float acc = 1.0f;
        for (uint32_t t = 0u; t < clen; ++t) {
            acc *= s_dec[t];
            p_out[t] = acc;
        }
        acc = 1.0f;
        for (int32_t s = static_cast<int32_t>(clen) - 1; s >= 0; --s) {
            d_end_out[s] = acc;
            acc *= s_dec[s];
        }
    }
    if (tid < clen) {
        const uint32_t t = tid;
        const uint32_t b3 = t * 3u;
        s_L[b3 + 1u][b3 + 0u] = s_c[b3 + 0u];
        s_L[b3 + 2u][b3 + 0u] = s_c[b3 + 1u];
        s_L[b3 + 2u][b3 + 1u] = s_c[b3 + 2u];
        s_L[b3 + 0u][b3 + 1u] = 0.0f;
        s_L[b3 + 0u][b3 + 2u] = 0.0f;
        s_L[b3 + 1u][b3 + 2u] = 0.0f;
        qk_t_out[(b3 + 0u) * 16u + t] = s_qk[b3 + 0u];
        qk_t_out[(b3 + 1u) * 16u + t] = s_qk[b3 + 1u];
        qk_t_out[(b3 + 2u) * 16u + t] = s_qk[b3 + 2u];
    }

    auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
        return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], a[0] * b[0])));
    };

    const uint32_t n_pairs = (clen * (clen - 1u)) >> 1;
    const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave);
    for (uint32_t p_idx = wave_u; p_idx < n_pairs; p_idx += 8u) {
        uint32_t t = 1u;
        while (((t * (t + 1u)) >> 1) <= p_idx) ++t;
        const uint32_t s = p_idx - ((t * (t - 1u)) >> 1);

        float ds = 1.0f;
        for (uint32_t r = s + 1u; r <= t; ++r) ds *= s_dec[r];

        const uint32_t t3 = t * 3u;
        const uint32_t s3 = s * 3u;
        const f32x4 kt0 = *reinterpret_cast<const f32x4*>(&s_k[t3 + 0u][d0]);
        const f32x4 kt1 = *reinterpret_cast<const f32x4*>(&s_k[t3 + 1u][d0]);
        const f32x4 kt2 = *reinterpret_cast<const f32x4*>(&s_k[t3 + 2u][d0]);
        const f32x4 qt = *reinterpret_cast<const f32x4*>(&s_q[t][d0]);
        const float bt0 = s_b[t3 + 0u] * ds;
        const float bt1 = s_b[t3 + 1u] * ds;
        const float bt2 = s_b[t3 + 2u] * ds;

        #pragma unroll
        for (uint32_t a = 0u; a < 3u; ++a) {
            const f32x4 ksa = *reinterpret_cast<const f32x4*>(&s_k[s3 + a][d0]);
            float d0k = dot4(ksa, kt0);
            float d1k = dot4(ksa, kt1);
            float d2k = dot4(ksa, kt2);
            float dq = dot4(ksa, qt);
            hix2_kir::wave_sum4_f32(d0k, d1k, d2k, dq);
            asm volatile("" : "+v"(dq));
            if (lane == 0u) {
                s_L[t3 + 0u][s3 + a] = bt0 * d0k;
                s_L[t3 + 1u][s3 + a] = bt1 * d1k;
                s_L[t3 + 2u][s3 + a] = bt2 * d2k;
                qk_t_out[(s3 + a) * 16u + t] = ds * dq;
            }
        }
    }
    hix2_kir::kir_lds_barrier();

    // Stage 3: barrier-free independent column forward substitution for T = L^{-1}
    if (tid < R) {
        const uint32_t c = tid;
        s_T[c][c] = 1.0f;
        for (uint32_t r = c + 1u; r < R; ++r) {
            float acc = 0.0f;
            for (uint32_t kk = c; kk < r; ++kk) {
                acc = fmaf(-s_L[r][kk], s_T[c][kk], acc);
            }
            s_T[c][r] = acc;
        }
    }
    hix2_kir::kir_lds_barrier();

    // Coalesced write of column-major lower triangle T_cm[c * 48 + r] (Phase 2 only reads r >= c)
    for (uint32_t idx = tid; idx < R * R; idx += 256u) {
        const uint32_t c = idx / R;
        const uint32_t r = idx - c * R;
        if (r >= c) {
            t_cm_out[c * 48u + r] = s_T[c][r];
        }
    }
}

// Grid: (num_heads, 64, 1), Block: (32) — keeps 384 CTAs occupancy while breaking the serial chain 16x
extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_gdp_wy_step_c16_f32(Hix2Mistral5GdpWyArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t dv = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_heads || dv >= 64u || args.m_tokens == 0u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t n_chunks = (args.m_tokens + 15u) >> 4;

    __shared__ float s_rhs[48];
    __shared__ float s_e[48];
    __shared__ float s_pq[16];

    G_PTR(f32x4) state_ptr = reinterpret_cast<G_PTR(f32x4)>(args.state_io_va) +
                             (static_cast<uint64_t>(hv) * 64u + dv) * 32u;
    f32x4 s = state_ptr[lane];

    G_CPTR(f32x4) qk_base = reinterpret_cast<G_CPTR(f32x4)>(args.qk_norm_va) +
                            static_cast<uint64_t>(hv) * args.m_tokens * 128u;
    G_CPTR(float) meta_base = reinterpret_cast<G_CPTR(float)>(args.meta_va) +
                              static_cast<uint64_t>(hv) * args.m_tokens * 16u;
    G_CPTR(uint16_t) v_base = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) +
                              static_cast<uint64_t>(hv) * 192u + dv;
    const uint32_t v_tok_stride = args.num_heads * 192u;
    G_PTR(float) y_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va) +
                          static_cast<uint64_t>(hv) * 64u + dv;
    const uint32_t y_tok_stride = args.num_heads * 64u;
    const uint64_t wy_head_base = args.wy_va +
                                  static_cast<uint64_t>(hv) * n_chunks *
                                      static_cast<uint64_t>(HIX2_M5_GDP_WY_CHUNK_BYTES);

    auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
        return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], a[0] * b[0])));
    };

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 4;
        const uint32_t clen = (args.m_tokens - c0 < 16u) ? (args.m_tokens - c0) : 16u;
        const uint32_t R = clen * 3u;
        const uint64_t wy_c = wy_head_base + static_cast<uint64_t>(ch) *
                                                 static_cast<uint64_t>(HIX2_M5_GDP_WY_CHUNK_BYTES);
        G_CPTR(float) t_cm = reinterpret_cast<G_CPTR(float)>(wy_c);
        G_CPTR(float) qk_t = reinterpret_cast<G_CPTR(float)>(wy_c + 9216ull);
        G_CPTR(float) p_arr = reinterpret_cast<G_CPTR(float)>(wy_c + 12288ull);
        G_CPTR(float) d_end = reinterpret_cast<G_CPTR(float)>(wy_c + 12352ull);

        // Stage A: independent state projections across all tokens in chunk (no serial e0/e1/e2 chain!)
        #pragma unroll 1
        for (uint32_t t = 0u; t < clen; ++t) {
            const uint32_t tt = c0 + t;
            G_CPTR(f32x4) qkp = qk_base + static_cast<uint64_t>(tt) * 128u;
            const f32x4 vq = qkp[0u * 32u + lane];
            const f32x4 vk0 = qkp[1u * 32u + lane];
            const f32x4 vk1 = qkp[2u * 32u + lane];
            const f32x4 vk2 = qkp[3u * 32u + lane];
            G_CPTR(uint16_t) vp = v_base + static_cast<uint64_t>(tt) * v_tok_stride;
            const float v0 = hix2_h_bits2f(vp[0u * 64u]);
            const float v1 = hix2_h_bits2f(vp[1u * 64u]);
            const float v2 = hix2_h_bits2f(vp[2u * 64u]);
            G_CPTR(float) mp = meta_base + static_cast<uint64_t>(tt) * 16u;
            const float b0 = mp[1];
            const float b1 = mp[2];
            const float b2 = mp[3];
            const float pt = p_arr[t];

            float p0 = dot4(s, vk0);
            float p1 = dot4(s, vk1);
            float p2 = dot4(s, vk2);
            float pq = dot4(s, vq);
            hix2_kir::wave_sum4_f32(p0, p1, p2, pq);
            asm volatile("" : "+v"(pq));
            if (lane == 0u) {
                s_rhs[t * 3u + 0u] = b0 * (v0 - pt * p0);
                s_rhs[t * 3u + 1u] = b1 * (v1 - pt * p1);
                s_rhs[t * 3u + 2u] = b2 * (v2 - pt * p2);
                s_pq[t] = pt * pq;
            }
        }
        hix2_kir::kir_lds_barrier();

        // Stage B: e = T @ rhs (column-major coalesced, zero shuffles)
        float e_lo = 0.0f;
        float e_hi = 0.0f;
        #pragma unroll 1
        for (uint32_t col = 0u; col < R; ++col) {
            const float rv = s_rhs[col];
            G_CPTR(float) tcol = t_cm + static_cast<uint64_t>(col) * 48u;
            if (lane >= col && lane < R) e_lo = fmaf(tcol[lane], rv, e_lo);
            if (lane < 16u && lane + 32u >= col && lane + 32u < R) {
                e_hi = fmaf(tcol[lane + 32u], rv, e_hi);
            }
        }
        if (lane < R) s_e[lane] = e_lo;
        if (lane < 16u && lane + 32u < R) s_e[lane + 32u] = e_hi;
        hix2_kir::kir_lds_barrier();

        // Stage C: y_t = P[t] * pq[t] + QK_T[:, t] @ e (16 tokens in parallel, zero shuffles)
        if (lane < clen) {
            float yt = s_pq[lane];
            const uint32_t col_lim = lane * 3u + 3u;
            #pragma unroll 1
            for (uint32_t col = 0u; col < col_lim; ++col) {
                yt = fmaf(qk_t[col * 16u + lane], s_e[col], yt);
            }
            y_base[static_cast<uint64_t>(c0 + lane) * y_tok_stride] = yt;
        }

        // Stage D: state update S = P[clen-1] * S + sum_{t,a} (D_end[t] * e[3t+a]) * k_{t,a}
        const float p_last = p_arr[clen - 1u];
        s = f32x4{s[0] * p_last, s[1] * p_last, s[2] * p_last, s[3] * p_last};
        #pragma unroll 1
        for (uint32_t t = 0u; t < clen; ++t) {
            const float de = d_end[t];
            const float w0 = de * s_e[t * 3u + 0u];
            const float w1 = de * s_e[t * 3u + 1u];
            const float w2 = de * s_e[t * 3u + 2u];
            G_CPTR(f32x4) qkp = qk_base + static_cast<uint64_t>(c0 + t) * 128u;
            const f32x4 vk0 = qkp[1u * 32u + lane];
            const f32x4 vk1 = qkp[2u * 32u + lane];
            const f32x4 vk2 = qkp[3u * 32u + lane];
            s = f32x4{
                fmaf(w2, vk2[0], fmaf(w1, vk1[0], fmaf(w0, vk0[0], s[0]))),
                fmaf(w2, vk2[1], fmaf(w1, vk1[1], fmaf(w0, vk0[1], s[1]))),
                fmaf(w2, vk2[2], fmaf(w1, vk1[2], fmaf(w0, vk0[2], s[2]))),
                fmaf(w2, vk2[3], fmaf(w1, vk1[3], fmaf(w0, vk0[3], s[3]))),
            };
        }
        hix2_kir::kir_lds_barrier();
    }

    if (args.update_state != 0u) {
        state_ptr[lane] = s;
    }
}

// Grid: (ceil(m_tokens / 4), num_heads, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_norm_gate_f16(Hix2Mistral5GdpNormGateArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t hv = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint64_t row_off = (static_cast<uint64_t>(t) * args.num_heads + hv) * 64u;
    const float2 yv = reinterpret_cast<G_CPTR(float2)>(args.y_raw_va + row_off * 4u)[lane];
    const uint32_t zw = reinterpret_cast<G_CPTR(uint32_t)>(args.z_va + row_off * 2u)[lane];
    const uint32_t nw = reinterpret_cast<G_CPTR(uint32_t)>(args.norm_w_va + static_cast<uint64_t>(hv) * 128u)[lane];

    float z0, z1, n0, n1;
    hix2_kir::unpack_h2_word(zw, z0, z1);
    hix2_kir::unpack_h2_word(nw, n0, n1);

    const float yg0 = yv.x * m5_silu_f32(z0);
    const float yg1 = yv.y * m5_silu_f32(z1);
    const float sq = hix2_kir::wave_sum_f32(yg0 * yg0 + yg1 * yg1);
    const float inv_rms = rsqrtf(sq / 64.0f + args.norm_eps);

    reinterpret_cast<G_PTR(uint32_t)>(args.out_va + row_off * 2u)[lane] =
        hix2_kir::pack_h2_bits_rn((yg0 * inv_rms) * n0, (yg1 * inv_rms) * n1);
}

// ---------------------------------------------------------------------------
// 4. DSA Sparse MQA (NoPE, hd=256, n_kv=1) + Indexer Top-K Selection
// ---------------------------------------------------------------------------

__device__ __forceinline__ void m5_kv_blk_pos(
    uint64_t block_table_va,
    uint32_t pos,
    uint32_t& blk,
    uint32_t& off) {
    blk = (block_table_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(block_table_va)[pos >> 4]
        : (pos >> 4);
    off = pos & 15u;
}

__device__ __forceinline__ uint64_t m5_kv_i8_blk_stride(uint32_t dim) {
    return static_cast<uint64_t>(dim) * 17ull;
}

__device__ __forceinline__ uint64_t m5_kv_blk_bytes(uint32_t head_dim, bool int8_kv) {
    return int8_kv ? m5_kv_i8_blk_stride(head_dim) : (static_cast<uint64_t>(head_dim) * 32ull);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_kv_read_blk_addrs(
    uint64_t k_cache_va,
    uint64_t v_cache_va,
    uint64_t host_kv_va,
    uint64_t res_va,
    uint32_t head_dim,
    uint32_t blk,
    uint64_t& k_blk_va,
    uint64_t& v_blk_va) {
    const uint64_t kv_blk_b = m5_kv_blk_bytes(head_dim, INT8_KV);
    if (res_va == 0ull) {
        const uint64_t off_b = static_cast<uint64_t>(blk) * kv_blk_b;
        k_blk_va = k_cache_va + off_b;
        v_blk_va = v_cache_va + off_b;
        return;
    }
    const int32_t slot = __hip_atomic_load(
        &reinterpret_cast<G_CPTR(int32_t)>(res_va)[blk],
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t base = (slot >= 0)
        ? (k_cache_va + static_cast<uint64_t>(slot) * (kv_blk_b * 2ull))
        : (host_kv_va + static_cast<uint64_t>(blk) * (kv_blk_b * 2ull));
    k_blk_va = base;
    v_blk_va = base + kv_blk_b;
}

__device__ __forceinline__ void m5_i8x4_to_h2_u32(
    uint32_t w4,
    uint16_t sc_h,
    uint32_t& lo_h2,
    uint32_t& hi_h2) {
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    const uint32_t sc_u32 = static_cast<uint32_t>(sc_h) | (static_cast<uint32_t>(sc_h) << 16);
    const v2h sc2 = __builtin_bit_cast(v2h, sc_u32);
    const uint32_t u = w4 ^ 0x80808080u;
    const v2h h0 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)) - bias) * sc2;
    const v2h h1 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)) - bias) * sc2;
    lo_h2 = __builtin_bit_cast(uint32_t, h0);
    hi_h2 = __builtin_bit_cast(uint32_t, h1);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_kv_commit_impl(Hix2Mistral5DsaKvCommitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + tid;
    if (t >= args.m_tokens) return;

    const uint32_t pos0 = (args.pos_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va)
        : args.pos_imm;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    uint32_t blk, off;
    m5_kv_blk_pos(args.block_table_va, pos, blk, off);

    const uint64_t kv_blk_b = m5_kv_blk_bytes(args.head_dim, INT8_KV);
    const bool streaming = (args.res_va != 0ull);
    const uint64_t dst0_k_va = streaming
        ? (args.k_cache_va + static_cast<uint64_t>(blk) * (kv_blk_b * 2ull))
        : (args.k_cache_va + static_cast<uint64_t>(blk) * kv_blk_b);
    const uint64_t dst0_v_va = streaming
        ? (dst0_k_va + kv_blk_b)
        : (args.v_cache_va + static_cast<uint64_t>(blk) * kv_blk_b);
    int32_t ring_slot = -1;
    if (streaming && args.ring_kv_va != 0ull) {
        ring_slot = __hip_atomic_load(
            &reinterpret_cast<G_CPTR(int32_t)>(args.res_va)[blk],
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT);
    }
    const bool has_ring = (ring_slot >= 0);
    const uint64_t dst1_k_va = has_ring
        ? (args.ring_kv_va + static_cast<uint64_t>(ring_slot) * (kv_blk_b * 2ull))
        : 0ull;
    const uint64_t dst1_v_va = has_ring ? (dst1_k_va + kv_blk_b) : 0ull;

    if (!INT8_KV) {
        if (d < args.head_dim) {
            const uint64_t src_off = static_cast<uint64_t>(t) * args.head_dim + d;
            const uint64_t dst_off = static_cast<uint64_t>(off) * args.head_dim + d;
            const uint16_t kv_h = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va)[src_off];
            const uint16_t vv_h = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va)[src_off];
            reinterpret_cast<G_PTR(uint16_t)>(dst0_k_va)[dst_off] = kv_h;
            reinterpret_cast<G_PTR(uint16_t)>(dst0_v_va)[dst_off] = vv_h;
            if (has_ring) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_k_va)[dst_off] = kv_h;
                reinterpret_cast<G_PTR(uint16_t)>(dst1_v_va)[dst_off] = vv_h;
            }
        }
        if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
            const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
            const uint64_t isrc = static_cast<uint64_t>(t) * args.idx_dim + d;
            const uint64_t idst = phys_pos * args.idx_dim + d;
            reinterpret_cast<G_PTR(uint16_t)>(args.idx_k_cache_va)[idst] =
                reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va)[isrc];
        }
        return;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t grp = d >> 5;
    if (d < args.head_dim) {
        const uint64_t src_off = static_cast<uint64_t>(t) * args.head_dim + d;
        const uint64_t data_bytes = static_cast<uint64_t>(args.head_dim) * 16ull;
        const uint32_t groups_per_tok = args.head_dim >> 5;
        const uint64_t tok_elem_off = static_cast<uint64_t>(off) * args.head_dim + d;
        const uint64_t sc_elem_off = static_cast<uint64_t>(off) * groups_per_tok + grp;

        const float kv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va)[src_off]);
        const float k_amax = hix2_kir::wave_max_f32(fabsf(kv));
        const uint16_t k_sc_h = hix2_f2h_bits(k_amax * (1.0f / 127.0f));
        const float k_sc_f = hix2_h_bits2f(k_sc_h);
        const float k_inv = (k_sc_f > 0.0f) ? (1.0f / k_sc_f) : 0.0f;
        int32_t kq = __float2int_rn(kv * k_inv);
        kq = (kq > 127) ? 127 : ((kq < -127) ? -127 : kq);
        reinterpret_cast<G_PTR(int8_t)>(dst0_k_va)[tok_elem_off] = static_cast<int8_t>(kq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(dst0_k_va + data_bytes)[sc_elem_off] = k_sc_h;
        }
        if (has_ring) {
            reinterpret_cast<G_PTR(int8_t)>(dst1_k_va)[tok_elem_off] = static_cast<int8_t>(kq);
            if (lane == 0u) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_k_va + data_bytes)[sc_elem_off] = k_sc_h;
            }
        }

        const float vv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va)[src_off]);
        const float v_amax = hix2_kir::wave_max_f32(fabsf(vv));
        const uint16_t v_sc_h = hix2_f2h_bits(v_amax * (1.0f / 127.0f));
        const float v_sc_f = hix2_h_bits2f(v_sc_h);
        const float v_inv = (v_sc_f > 0.0f) ? (1.0f / v_sc_f) : 0.0f;
        int32_t vq = __float2int_rn(vv * v_inv);
        vq = (vq > 127) ? 127 : ((vq < -127) ? -127 : vq);
        reinterpret_cast<G_PTR(int8_t)>(dst0_v_va)[tok_elem_off] = static_cast<int8_t>(vq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(dst0_v_va + data_bytes)[sc_elem_off] = v_sc_h;
        }
        if (has_ring) {
            reinterpret_cast<G_PTR(int8_t)>(dst1_v_va)[tok_elem_off] = static_cast<int8_t>(vq);
            if (lane == 0u) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_v_va + data_bytes)[sc_elem_off] = v_sc_h;
            }
        }
    }
    if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
        const uint64_t isrc = static_cast<uint64_t>(t) * args.idx_dim + d;
        const uint64_t iblk_off = static_cast<uint64_t>(blk) * m5_kv_i8_blk_stride(args.idx_dim);
        const uint64_t idata_bytes = static_cast<uint64_t>(args.idx_dim) * 16ull;
        const uint32_t igroups = args.idx_dim >> 5;

        const float ikv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va)[isrc]);
        const float ik_amax = hix2_kir::wave_max_f32(fabsf(ikv));
        const uint16_t ik_sc_h = hix2_f2h_bits(ik_amax * (1.0f / 127.0f));
        const float ik_sc_f = hix2_h_bits2f(ik_sc_h);
        const float ik_inv = (ik_sc_f > 0.0f) ? (1.0f / ik_sc_f) : 0.0f;
        int32_t ikq = __float2int_rn(ikv * ik_inv);
        ikq = (ikq > 127) ? 127 : ((ikq < -127) ? -127 : ikq);
        reinterpret_cast<G_PTR(int8_t)>(args.idx_k_cache_va + iblk_off)[static_cast<uint64_t>(off) * args.idx_dim + d] =
            static_cast<int8_t>(ikq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(args.idx_k_cache_va + iblk_off + idata_bytes)[
                static_cast<uint64_t>(off) * igroups + grp] = ik_sc_h;
        }
    }
}

// Grid: (m_tokens, ceil(max(head_dim, idx_dim) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_f16(Hix2Mistral5DsaKvCommitArgs args) {
    m5_dsa_kv_commit_impl<false>(args);
}

// Grid: (m_tokens, ceil(max(head_dim, idx_dim) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_i8(Hix2Mistral5DsaKvCommitArgs args) {
    m5_dsa_kv_commit_impl<true>(args);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_idx_scores_impl(Hix2Mistral5DsaIdxScoresArgs args) {
    const uint32_t k0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (t0 >= args.m_tokens || k0 >= args.scores_stride) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_rem = (args.m_tokens - t0 < 32u) ? (args.m_tokens - t0) : 32u;
    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs_max = q_start + t0 + m_rem - 1u;

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va);
    G_CPTR(uint16_t) w_proj = reinterpret_cast<G_CPTR(uint16_t)>(args.w_proj_va);
    G_CPTR(uint16_t) k_cache = reinterpret_cast<G_CPTR(uint16_t)>(args.k_idx_cache_va);
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.scores_out_va);

    // Causal tile early-out: topk_select only inspects [0 .. q_start + m].
    if (k0 > q_abs_max) return;

    // Tiled prefill & decode path: BM=32 x BN=64, D=128 (64 uint32_t words), H<=8.
    // Row-major [row][word] K tile with a 68-word (272 B, 16 B-aligned) pitch so the inner loop uses
    // ds_read_b128 (one row per lane, bank-conflict-free per 8-lane phase). Prefill reads each wave's
    // 4 Q rows directly via global/L1 uint4 loads (no sQ LDS staging, zero barriers inside the h loop
    // vs 2*H previously), keeping sQ[4][68] solely for the m_rem==1 (H<=4) decode fast path.
    // sK[64][68] (17 KiB) + sQ[4][68] (1.1 KiB) + sW[32][8] (1 KiB) = 19.1 KiB -> 3 CTAs/CU.
    __shared__ __attribute__((aligned(16))) uint32_t sK[64][68];
    __shared__ __attribute__((aligned(16))) uint32_t sQ[4][68];
    __shared__ float sW[32][8];

    // Decode fast path (m_rem == 1, D == 128, H <= 4): 8 keys/wave, Q in sQ, 1 barrier.
    if (m_rem == 1u && D == 128u && H <= 4u) {
        const uint32_t q_abs = q_start + t0;
        const uint64_t q_base = static_cast<uint64_t>(t0) * H * 128u;
        const uint64_t w_base = static_cast<uint64_t>(t0) * H;
        if (tid < H * 32u) {
            const uint32_t hi = tid >> 5;
            const uint32_t l = tid & 31u;
            const uint2 qv = reinterpret_cast<G_CPTR(uint2)>(q_idx + q_base + static_cast<uint64_t>(hi) * 128u)[l];
            sQ[hi][l * 2u + 0u] = qv.x;
            sQ[hi][l * 2u + 1u] = qv.y;
        }
        if (tid < H) {
            sW[0][tid] = hix2_h_bits2f(w_proj[w_base + tid]) * args.scale;
        }
        hix2_kir::kir_lds_barrier();
        G_PTR(float) out_row = sc_out + static_cast<uint64_t>(t0) * args.scores_stride;
        #pragma unroll 1
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t kp = k0 + wave * 8u + ki;
            if (kp >= args.scores_stride) break;
            if (kp > q_abs) {
                if (lane == 0u) out_row[kp] = -1.0e30f;
                continue;
            }
            uint32_t blk, off;
            m5_kv_blk_pos(args.block_table_va, kp, blk, off);
            uint2 kv;
            if (!INT8_KV) {
                const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
                kv = reinterpret_cast<G_CPTR(uint2)>(k_cache + phys_pos * 128u)[lane];
            } else {
                const uint64_t blk_off = static_cast<uint64_t>(blk) * (128ull * 17ull);
                const uint32_t w4 = reinterpret_cast<G_CPTR(uint32_t)>(
                    args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * 128u)[lane];
                const uint16_t sc_h = reinterpret_cast<G_CPTR(uint16_t)>(
                    args.k_idx_cache_va + blk_off + 2048ull)[static_cast<uint64_t>(off) * 4u + (lane >> 3)];
                m5_i8x4_to_h2_u32(w4, sc_h, kv.x, kv.y);
            }
            float tot = 0.0f;
            for (uint32_t hi = 0u; hi < H; ++hi) {
                const uint2 qv = *reinterpret_cast<const uint2*>(&sQ[hi][lane * 2u]);
                float d = hix2_kir::kir_dot2_f16(qv.x, kv.x, hix2_kir::kir_dot2_f16(qv.y, kv.y, 0.0f));
                d = hix2_kir::wave_sum_f32(d);
                if (d > 0.0f) tot += d * sW[0][hi];
            }
            if (lane == 0u) out_row[kp] = tot;
        }
        return;
    }

    // Generic fallback for non-128 head_dim or H > 8
    if (D != 128u || H > 8u) {
        const uint32_t k_pos = k0 + wave * 8u;
        for (uint32_t m_off = 0u; m_off < m_rem; ++m_off) {
            const uint32_t m = t0 + m_off;
            const uint32_t q_abs = q_start + m;
            G_PTR(float) out_row = sc_out + static_cast<uint64_t>(m) * args.scores_stride;
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t kp = k_pos + ki;
                if (kp >= args.scores_stride) break;
                if (kp > q_abs) {
                    if (lane == 0u) out_row[kp] = -1.0e30f;
                    continue;
                }
                uint32_t blk, off;
                m5_kv_blk_pos(args.block_table_va, kp, blk, off);
                G_CPTR(uint16_t) q_m = q_idx + static_cast<uint64_t>(m) * H * D;
                G_CPTR(uint16_t) w_m = w_proj + static_cast<uint64_t>(m) * H;
                float total = 0.0f;
                if (!INT8_KV) {
                    const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
                    G_CPTR(uint16_t) k_row = k_cache + phys_pos * D;
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            dot += hix2_h_bits2f(k_row[d]) * hix2_h_bits2f(q_m[static_cast<uint64_t>(h) * D + d]);
                        }
                        dot = hix2_kir::wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) {
                            total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                        }
                    }
                } else {
                    const uint64_t blk_off = static_cast<uint64_t>(blk) * m5_kv_i8_blk_stride(D);
                    G_CPTR(int8_t) k_row = reinterpret_cast<G_CPTR(int8_t)>(
                        args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * D);
                    G_CPTR(uint16_t) k_sc = reinterpret_cast<G_CPTR(uint16_t)>(
                        args.k_idx_cache_va + blk_off + static_cast<uint64_t>(D) * 16ull +
                        static_cast<uint64_t>(off) * (D >> 5) * 2ull);
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            const float kv = static_cast<float>(k_row[d]) * hix2_h_bits2f(k_sc[d >> 5]);
                            dot += kv * hix2_h_bits2f(q_m[static_cast<uint64_t>(h) * D + d]);
                        }
                        dot = hix2_kir::wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) {
                            total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                        }
                    }
                }
                if (lane == 0u) out_row[kp] = total;
            }
        }
        return;
    }

    const auto read_blk = [&](uint32_t b_idx) __attribute__((always_inline)) -> uint32_t {
        const uint32_t k_blk_start = k0 + b_idx * 16u;
        if (k_blk_start <= q_abs_max && k_blk_start < args.scores_stride) {
            return (args.block_table_va != 0ull)
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va)[k_blk_start >> 4]
                : (k_blk_start >> 4);
        }
        return 0u;
    };

    if (!INT8_KV) {
        // Load 64 keys x 128 fp16s (1024 uint4s) into sK[kb][word] (b128 stores).
        // Unrolled 4x256 so each iteration maps to one wave-uniform 16-key block (no sBlk/barrier #1).
        #pragma unroll
        for (uint32_t b_idx = 0u; b_idx < 4u; ++b_idx) {
            const uint32_t blk_id = read_blk(b_idx);
            const uint32_t kb = b_idx * 16u + (tid >> 4);
            const uint32_t c = tid & 15u;
            const uint32_t kp = k0 + kb;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t phys_pos = static_cast<uint64_t>(blk_id) * 16ull + (kb & 15u);
                kv = reinterpret_cast<G_CPTR(uint4)>(k_cache + phys_pos * 128u)[c];
            }
            *reinterpret_cast<uint4*>(&sK[kb][c * 4u]) = kv;
        }
    } else {
        // Load 64 keys x 128 int8s (512 uint4s) + f16 scales and dequantize into sK[kb][word] (b128 stores).
        // 2x256: waves 0..3 read block 2*it, waves 4..7 read block 2*it+1 (wave-uniform, no sBlk/barrier #1).
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t b_idx = it * 2u + (wave >> 2);
            const uint32_t blk_id = read_blk(b_idx);
            const uint32_t kb = it * 32u + (tid >> 3);
            const uint32_t c = tid & 7u;
            const uint32_t kp = k0 + kb;
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t blk_off = static_cast<uint64_t>(blk_id) * (128ull * 17ull);
                const uint32_t off = kb & 15u;
                const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(
                    args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * 128u)[c];
                const uint16_t sc_h = reinterpret_cast<G_CPTR(uint16_t)>(
                    args.k_idx_cache_va + blk_off + 2048ull)[static_cast<uint64_t>(off) * 4u + (c >> 1)];
                m5_i8x4_to_h2_u32(w4.x, sc_h, h0, h1);
                m5_i8x4_to_h2_u32(w4.y, sc_h, h2, h3);
                m5_i8x4_to_h2_u32(w4.z, sc_h, h4, h5);
                m5_i8x4_to_h2_u32(w4.w, sc_h, h6, h7);
            }
            *reinterpret_cast<uint4*>(&sK[kb][c * 8u]) = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(&sK[kb][c * 8u + 4u]) = make_uint4(h4, h5, h6, h7);
        }
    }
    for (uint32_t idx = tid; idx < m_rem * H; idx += 256u) {
        const uint32_t mi = idx / H;
        const uint32_t hi = idx - mi * H;
        sW[mi][hi] = hix2_h_bits2f(w_proj[static_cast<uint64_t>(t0 + mi) * H + hi]) * args.scale;
    }
    hix2_kir::kir_lds_barrier();

    // 8 waves, each owning 4 rows (R=4) x 2 keys per lane (C=2: keys `lane` and `lane+32` of the 64-key tile).
    // Each wave loads its own 4 Q rows directly via wave-uniform L1-cached uint4 reads (zero sQ LDS traffic
    // and zero barriers inside the h loop). Out-of-range keys are zero-filled in sK, so their dot is 0 and
    // the final store masks them exactly as before.
    const uint32_t m_base = wave * 4u;
    if (m_base >= m_rem) return;

    const uint32_t kl0 = lane;
    const uint32_t kl1 = lane + 32u;
    const uint32_t kp0 = k0 + kl0;
    const uint32_t kp1 = k0 + kl1;

    float total0[4];
    float total1[4];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        total0[r] = 0.0f;
        total1[r] = 0.0f;
    }

    const bool k0_live = (kp0 < args.scores_stride) && (kp0 <= q_abs_max);
    const bool k1_live = (kp1 < args.scores_stride) && (kp1 <= q_abs_max);
    if (k0_live || k1_live) {
        // Flip loop to c4-outer / head-inner and mark wave-uniform q_idx pointers via lo/hi 32-bit
        // readfirstlane + address_space(4) so Q streams through K$ scalar broadcasts (s_load_dwordx4) and
        // sK is read once per 4-head group (4x fewer ds_read_b128 for H==4, 2x fewer for general H).
        // Per-(row, key, head) dot2 order remains strictly ascending in c4 / word index (bit-identical).
        const auto uniform_q_ptr = [](uint64_t va) __attribute__((always_inline)) {
            const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
            const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
            const uint64_t u_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            return reinterpret_cast<const uint4 __attribute__((address_space(4)))*>(u_va);
        };
        const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave);
        const uint32_t mb_u = wave_u * 4u;
        const uint4 __attribute__((address_space(4)))* q_row[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t mi = (mb_u + r < m_rem) ? (mb_u + r) : mb_u;
            q_row[r] = uniform_q_ptr(args.q_idx_va + static_cast<uint64_t>(t0 + mi) * H * 256ull);
        }
        if (H == 4u) {
            float d0[4][4];
            float d1[4][4];
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    d0[h][r] = 0.0f;
                    d1[h][r] = 0.0f;
                }
            }
            #pragma unroll 1
            for (uint32_t c4 = 0u; c4 < 16u; ++c4) {
                const uint4 ka = *reinterpret_cast<const uint4*>(&sK[kl0][c4 * 4u]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&sK[kl1][c4 * 4u]);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint4 q0 = q_row[r][0u * 16u + c4];
                    const uint4 q1 = q_row[r][1u * 16u + c4];
                    const uint4 q2 = q_row[r][2u * 16u + c4];
                    const uint4 q3 = q_row[r][3u * 16u + c4];
                    #define M5_IDX_D4(H_, Q_)                                                                          \
                        d0[H_][r] = hix2_kir::kir_dot2_f16(                                                            \
                            Q_.w, ka.w,                                                                                \
                            hix2_kir::kir_dot2_f16(                                                                    \
                                Q_.z, ka.z,                                                                            \
                                hix2_kir::kir_dot2_f16(                                                                \
                                    Q_.y, ka.y, hix2_kir::kir_dot2_f16(Q_.x, ka.x, d0[H_][r]))));                      \
                        d1[H_][r] = hix2_kir::kir_dot2_f16(                                                            \
                            Q_.w, kb.w,                                                                                \
                            hix2_kir::kir_dot2_f16(                                                                    \
                                Q_.z, kb.z,                                                                            \
                                hix2_kir::kir_dot2_f16(                                                                \
                                    Q_.y, kb.y, hix2_kir::kir_dot2_f16(Q_.x, kb.x, d1[H_][r]))))
                    M5_IDX_D4(0, q0);
                    M5_IDX_D4(1, q1);
                    M5_IDX_D4(2, q2);
                    M5_IDX_D4(3, q3);
                    #undef M5_IDX_D4
                    // Bound live s_load_dwordx4 SGPRs to one row (4x4=16 SGPRs -> s=79 vs 99).
                    asm volatile("" : "+v"(d0[3][r]), "+v"(d1[3][r]));
                }
            }
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (d0[h][r] > 0.0f) total0[r] += d0[h][r] * sW[mb_u + r][h];
                    if (d1[h][r] > 0.0f) total1[r] += d1[h][r] * sW[mb_u + r][h];
                }
            }
        } else {
            const uint32_t h_pairs = H & ~1u;
            #pragma unroll 1
            for (uint32_t h = 0u; h < h_pairs; h += 2u) {
                float dot00[4], dot01[4], dot10[4], dot11[4];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    dot00[r] = 0.0f;
                    dot01[r] = 0.0f;
                    dot10[r] = 0.0f;
                    dot11[r] = 0.0f;
                }
                #pragma unroll 1
                for (uint32_t c4 = 0u; c4 < 16u; ++c4) {
                    const uint4 ka = *reinterpret_cast<const uint4*>(&sK[kl0][c4 * 4u]);
                    const uint4 kb = *reinterpret_cast<const uint4*>(&sK[kl1][c4 * 4u]);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint4 q0 = q_row[r][h * 16u + c4];
                        dot00[r] = hix2_kir::kir_dot2_f16(
                            q0.w, ka.w,
                            hix2_kir::kir_dot2_f16(
                                q0.z, ka.z,
                                hix2_kir::kir_dot2_f16(
                                    q0.y, ka.y,
                                    hix2_kir::kir_dot2_f16(q0.x, ka.x, dot00[r]))));
                        dot10[r] = hix2_kir::kir_dot2_f16(
                            q0.w, kb.w,
                            hix2_kir::kir_dot2_f16(
                                q0.z, kb.z,
                                hix2_kir::kir_dot2_f16(
                                    q0.y, kb.y,
                                    hix2_kir::kir_dot2_f16(q0.x, kb.x, dot10[r]))));
                        const uint4 q1 = q_row[r][(h + 1u) * 16u + c4];
                        dot01[r] = hix2_kir::kir_dot2_f16(
                            q1.w, ka.w,
                            hix2_kir::kir_dot2_f16(
                                q1.z, ka.z,
                                hix2_kir::kir_dot2_f16(
                                    q1.y, ka.y,
                                    hix2_kir::kir_dot2_f16(q1.x, ka.x, dot01[r]))));
                        dot11[r] = hix2_kir::kir_dot2_f16(
                            q1.w, kb.w,
                            hix2_kir::kir_dot2_f16(
                                q1.z, kb.z,
                                hix2_kir::kir_dot2_f16(
                                    q1.y, kb.y,
                                    hix2_kir::kir_dot2_f16(q1.x, kb.x, dot11[r]))));
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (dot00[r] > 0.0f) total0[r] += dot00[r] * sW[mb_u + r][h];
                    if (dot10[r] > 0.0f) total1[r] += dot10[r] * sW[mb_u + r][h];
                    if (dot01[r] > 0.0f) total0[r] += dot01[r] * sW[mb_u + r][h + 1u];
                    if (dot11[r] > 0.0f) total1[r] += dot11[r] * sW[mb_u + r][h + 1u];
                }
            }
            if ((H & 1u) != 0u) {
                const uint32_t h = h_pairs;
                float dot0[4], dot1[4];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    dot0[r] = 0.0f;
                    dot1[r] = 0.0f;
                }
                #pragma unroll 1
                for (uint32_t c4 = 0u; c4 < 16u; ++c4) {
                    const uint4 ka = *reinterpret_cast<const uint4*>(&sK[kl0][c4 * 4u]);
                    const uint4 kb = *reinterpret_cast<const uint4*>(&sK[kl1][c4 * 4u]);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint4 q0 = q_row[r][h * 16u + c4];
                        dot0[r] = hix2_kir::kir_dot2_f16(
                            q0.w, ka.w,
                            hix2_kir::kir_dot2_f16(
                                q0.z, ka.z,
                                hix2_kir::kir_dot2_f16(
                                    q0.y, ka.y,
                                    hix2_kir::kir_dot2_f16(q0.x, ka.x, dot0[r]))));
                        dot1[r] = hix2_kir::kir_dot2_f16(
                            q0.w, kb.w,
                            hix2_kir::kir_dot2_f16(
                                q0.z, kb.z,
                                hix2_kir::kir_dot2_f16(
                                    q0.y, kb.y,
                                    hix2_kir::kir_dot2_f16(q0.x, kb.x, dot1[r]))));
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (dot0[r] > 0.0f) total0[r] += dot0[r] * sW[mb_u + r][h];
                    if (dot1[r] > 0.0f) total1[r] += dot1[r] * sW[mb_u + r][h];
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m_off = m_base + r;
        if (m_off < m_rem) {
            const uint32_t q_abs = q_start + t0 + m_off;
            G_PTR(float) row = sc_out + static_cast<uint64_t>(t0 + m_off) * args.scores_stride;
            if (kp0 < args.scores_stride) row[kp0] = (kp0 <= q_abs) ? total0[r] : -1.0e30f;
            if (kp1 < args.scores_stride) row[kp1] = (kp1 <= q_abs) ? total1[r] : -1.0e30f;
        }
    }
}

// Grid: (ceil(scores_stride / 64), ceil(m_tokens / 32), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_f16(Hix2Mistral5DsaIdxScoresArgs args) {
    m5_dsa_idx_scores_impl<false>(args);
}

// Grid: (ceil(scores_stride / 64), ceil(m_tokens / 32), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_i8(Hix2Mistral5DsaIdxScoresArgs args) {
    m5_dsa_idx_scores_impl<true>(args);
}

// Dynamic symmetric INT8 sdot4 indexer scoring for opted-in `--kv-cache int8` prefill.
// Reads already-quantized per-32 INT8 K_idx directly (zero requantization, lossless FP16 KV never uses this).
// Grid: (ceil(scores_stride / 64), ceil(m_tokens / 32), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_i8_sdot4(Hix2Mistral5DsaIdxScoresArgs args) {
    const uint32_t k0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (t0 >= args.m_tokens || k0 >= args.scores_stride) return;

    const uint32_t m_rem = (args.m_tokens - t0 < 32u) ? (args.m_tokens - t0) : 32u;
    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim;
    if (D != 128u || H > 8u) return;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs_max = q_start + t0 + m_rem - 1u;
    if (k0 > q_abs_max) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va);
    G_CPTR(uint16_t) w_proj = reinterpret_cast<G_CPTR(uint16_t)>(args.w_proj_va);
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.scores_out_va);

    // sK_i8[64][36] (9 KiB) + sQ_i8[32][36] (4.5 KiB) + sK_sc32[64][4] (1 KiB) + sQ_sc + sW ~= 16 KiB -> 4 CTAs/CU
    __shared__ __attribute__((aligned(16))) uint32_t sK_i8[64][36];
    __shared__ __attribute__((aligned(16))) uint32_t sQ_i8[32][36];
    __shared__ float sK_sc32[64][4];
    __shared__ float sQ_sc[32];
    __shared__ float sW[32][8];
    __shared__ uint32_t sBlk[4];

    if (tid < 4u) {
        const uint32_t k_blk_start = k0 + tid * 16u;
        if (k_blk_start <= q_abs_max && k_blk_start < args.scores_stride) {
            sBlk[tid] = (args.block_table_va != 0ull)
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va)[k_blk_start >> 4]
                : (k_blk_start >> 4);
        } else {
            sBlk[tid] = 0u;
        }
    }
    for (uint32_t idx = tid; idx < m_rem * H; idx += 256u) {
        const uint32_t mi = idx / H;
        const uint32_t hi = idx - mi * H;
        sW[mi][hi] = hix2_h_bits2f(w_proj[static_cast<uint64_t>(t0 + mi) * H + hi]) * args.scale;
    }
    hix2_kir::kir_lds_barrier();

    // Load pre-quantized per-32 INT8 K_idx[64, 128] + FP16 group scales directly (8 keys per wave)
    #pragma unroll 1
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t kb = wave * 8u + r;
        const uint32_t kp = k0 + kb;
        uint32_t w4 = 0u;
        if (kp <= q_abs_max && kp < args.scores_stride) {
            const uint64_t blk_off = static_cast<uint64_t>(sBlk[kb >> 4]) * (128ull * 17ull);
            const uint32_t off = kb & 15u;
            w4 = reinterpret_cast<G_CPTR(uint32_t)>(
                args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * 128u)[lane];
            if (lane < 4u) {
                const uint16_t sc_h = reinterpret_cast<G_CPTR(uint16_t)>(
                    args.k_idx_cache_va + blk_off + 2048ull)[static_cast<uint64_t>(off) * 4u + lane];
                sK_sc32[kb][lane] = hix2_h_bits2f(sc_h);
            }
        } else if (lane < 4u) {
            sK_sc32[kb][lane] = 0.0f;
        }
        sK_i8[kb][lane] = w4;
    }

    const uint32_t m_base = wave * 4u;
    const uint32_t kl0 = lane;
    const uint32_t kl1 = lane + 32u;
    const uint32_t kp0 = k0 + kl0;
    const uint32_t kp1 = k0 + kl1;
    const bool k0_live = (kp0 < args.scores_stride) && (kp0 <= q_abs_max);
    const bool k1_live = (kp1 < args.scores_stride) && (kp1 <= q_abs_max);

    float total0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t h = 0u; h < H; ++h) {
        // Dynamic per-query symmetric INT8 quant of Q[32, h, 128] (4 rows per wave)
        #pragma unroll 1
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t mi = wave * 4u + r;
            uint32_t packed = 0u;
            float sc = 0.0f;
            if (mi < m_rem) {
                const uint2 qv = reinterpret_cast<G_CPTR(uint2)>(
                    q_idx + (static_cast<uint64_t>(t0 + mi) * H + h) * 128u)[lane];
                float x0, x1, x2, x3;
                hix2_kir::unpack_h2_word(qv.x, x0, x1);
                hix2_kir::unpack_h2_word(qv.y, x2, x3);
                const float amax = hix2_kir::wave_max_f32(
                    fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sc = amax * (1.0f / 127.0f);
                auto q8 = [](float v) __attribute__((always_inline)) -> uint32_t {
                    int32_t qi = __float2int_rn(v);
                    qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
                    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
                };
                packed = q8(x0 * inv) | (q8(x1 * inv) << 8) | (q8(x2 * inv) << 16) | (q8(x3 * inv) << 24);
            }
            sQ_i8[mi][lane] = packed;
            if (lane == 0u) sQ_sc[mi] = sc;
        }
        hix2_kir::kir_lds_barrier();

        if (m_base < m_rem && (k0_live || k1_live)) {
            float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint4 ka0 = *reinterpret_cast<const uint4*>(&sK_i8[kl0][g * 8u]);
                const uint4 ka1 = *reinterpret_cast<const uint4*>(&sK_i8[kl0][g * 8u + 4u]);
                const uint4 kb0 = *reinterpret_cast<const uint4*>(&sK_i8[kl1][g * 8u]);
                const uint4 kb1 = *reinterpret_cast<const uint4*>(&sK_i8[kl1][g * 8u + 4u]);
                const float ksc0 = sK_sc32[kl0][g];
                const float ksc1 = sK_sc32[kl1][g];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint4 q0 = *reinterpret_cast<const uint4*>(&sQ_i8[m_base + r][g * 8u]);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(&sQ_i8[m_base + r][g * 8u + 4u]);
                    int32_t a = 0;
                    a = hix2_kir::kir_dot4_i8(q0.x, ka0.x, a);
                    a = hix2_kir::kir_dot4_i8(q0.y, ka0.y, a);
                    a = hix2_kir::kir_dot4_i8(q0.z, ka0.z, a);
                    a = hix2_kir::kir_dot4_i8(q0.w, ka0.w, a);
                    a = hix2_kir::kir_dot4_i8(q1.x, ka1.x, a);
                    a = hix2_kir::kir_dot4_i8(q1.y, ka1.y, a);
                    a = hix2_kir::kir_dot4_i8(q1.z, ka1.z, a);
                    a = hix2_kir::kir_dot4_i8(q1.w, ka1.w, a);
                    dot0[r] = fmaf(static_cast<float>(a), ksc0, dot0[r]);
                    int32_t b = 0;
                    b = hix2_kir::kir_dot4_i8(q0.x, kb0.x, b);
                    b = hix2_kir::kir_dot4_i8(q0.y, kb0.y, b);
                    b = hix2_kir::kir_dot4_i8(q0.z, kb0.z, b);
                    b = hix2_kir::kir_dot4_i8(q0.w, kb0.w, b);
                    b = hix2_kir::kir_dot4_i8(q1.x, kb1.x, b);
                    b = hix2_kir::kir_dot4_i8(q1.y, kb1.y, b);
                    b = hix2_kir::kir_dot4_i8(q1.z, kb1.z, b);
                    b = hix2_kir::kir_dot4_i8(q1.w, kb1.w, b);
                    dot1[r] = fmaf(static_cast<float>(b), ksc1, dot1[r]);
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const float qsw = sQ_sc[m_base + r] * sW[m_base + r][h];
                if (dot0[r] > 0.0f) total0[r] = fmaf(dot0[r], qsw, total0[r]);
                if (dot1[r] > 0.0f) total1[r] = fmaf(dot1[r], qsw, total1[r]);
            }
        }
        hix2_kir::kir_lds_barrier();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m_off = m_base + r;
        if (m_off < m_rem) {
            const uint32_t q_abs = q_start + t0 + m_off;
            G_PTR(float) row = sc_out + static_cast<uint64_t>(t0 + m_off) * args.scores_stride;
            if (kp0 < args.scores_stride) row[kp0] = (kp0 <= q_abs) ? total0[r] : -1.0e30f;
            if (kp1 < args.scores_stride) row[kp1] = (kp1 <= q_abs) ? total1[r] : -1.0e30f;
        }
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_topk_select(Hix2Mistral5DsaIdxTopkArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens || args.topk == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t w_half = tid >> 7;
    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t n_valid = q_start + m + 1u;

    G_PTR(int32_t) out_ids = reinterpret_cast<G_PTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk;
    if (n_valid <= args.topk) {
        for (uint32_t i = tid; i < args.topk; i += 256u) {
            out_ids[i] = (i < n_valid) ? static_cast<int32_t>(i) : -1;
        }
        return;
    }

    constexpr uint32_t kCandCap = 2048u;
    __shared__ union {
        uint32_t hist_p1[2][2048];
        struct {
            uint32_t cand_idx[kCandCap];
            uint32_t cand_ord[kCandCap];
        } c;
    } s_u;
    __shared__ uint32_t s_hist_small[256];
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_bkt0;
    __shared__ uint32_t s_gt0_tot;
    __shared__ uint32_t s_cand0_tot;
    __shared__ uint32_t s_out_gt;
    __shared__ uint32_t s_cand_n;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_need;

    G_CPTR(float) sc_row = reinterpret_cast<G_CPTR(float)>(args.scores_va) + static_cast<uint64_t>(m) * args.scores_stride;
    const uint32_t align_u32 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(sc_row) >> 2) & 3ull);
    const uint32_t head_raw = (4u - align_u32) & 3u;
    const uint32_t lead = (head_raw < n_valid) ? head_raw : n_valid;
    const uint32_t n_vec4 = (n_valid - lead) >> 2;
    const uint32_t tail0 = lead + (n_vec4 << 2);
    G_CPTR(uint4) sc_v4 = reinterpret_cast<G_CPTR(uint4)>(sc_row + lead);

    for (uint32_t b = tid; b < 4096u; b += 256u) s_u.hist_p1[b >> 11][b & 2047u] = 0u;
    hix2_kir::kir_lds_barrier();

    // Pass 1: 11-bit MSB histogram (bits [31..21]) with vectorized uint4 loads
    if (tid < lead) {
        const uint32_t ord = m5_float_to_ord(sc_row[tid]);
        atomicAdd(&s_u.hist_p1[w_half][ord >> 21], 1u);
    }
    const uint32_t n_vec_full2 = n_vec4 & ~511u;
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = sc_v4[vi];
        const uint4 v1 = sc_v4[vi + 256u];
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.w)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.w)) >> 21], 1u);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec4; vi += 256u) {
        const uint4 v = sc_v4[vi];
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.w)) >> 21], 1u);
    }
    if (tail0 + tid < n_valid) {
        const uint32_t ord = m5_float_to_ord(sc_row[tail0 + tid]);
        atomicAdd(&s_u.hist_p1[w_half][ord >> 21], 1u);
    }
    hix2_kir::kir_lds_barrier();

    // Parallel block scan over 2048 MSB buckets descending
    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = s_u.hist_p1[0][b] + s_u.hist_p1[1][b];
        s_u.hist_p1[0][b] = c;
        grp_sum += c;
    }
    uint32_t w_inc = grp_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = static_cast<uint32_t>(__shfl_up(static_cast<int>(w_inc), off, 32));
        if (lane >= static_cast<uint32_t>(off)) w_inc += up;
    }
    if (lane == 31u) s_wave_sum[tid >> 5] = w_inc;
    hix2_kir::kir_lds_barrier();
    uint32_t w_base = 0u;
    const uint32_t my_wave = tid >> 5;
    for (uint32_t w = 0u; w < my_wave; ++w) w_base += s_wave_sum[w];
    const uint32_t grp_exc = w_base + w_inc - grp_sum;

    if (grp_exc < args.topk && grp_exc + grp_sum >= args.topk) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s_u.hist_p1[0][b];
            if (cur < args.topk && cur + c >= args.topk) {
                s_bkt0 = b;
                s_gt0_tot = cur;
                s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    }
    if (tid == 0u) {
        s_out_gt = 0u;
        s_cand_n = 0u;
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t bkt0 = s_bkt0;
    const uint32_t gt0_tot = s_gt0_tot;
    const uint32_t cand0_tot = s_cand0_tot;

    // Pass 2: emit > bkt0 directly, and either buffer == bkt0 in LDS (fast path) or refine via 3 passes
    if (cand0_tot <= kCandCap) {
        auto emit_p2 = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
            const uint32_t bkt = ord >> 21;
            if (bkt > bkt0) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
            } else if (bkt == bkt0) {
                const uint32_t cslot = atomicAdd(&s_cand_n, 1u);
                if (cslot < kCandCap) {
                    s_u.c.cand_idx[cslot] = idx;
                    s_u.c.cand_ord[cslot] = ord;
                }
            }
        };
        if (tid < lead) {
            emit_p2(tid, m5_float_to_ord(sc_row[tid]));
        }
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            const uint32_t base_i = lead + (vi << 2);
            emit_p2(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
            emit_p2(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
            emit_p2(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
            emit_p2(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) {
            emit_p2(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
        }
        hix2_kir::kir_lds_barrier();

        const uint32_t need_rem = args.topk - gt0_tot;
        const uint32_t nc = (s_cand_n < kCandCap) ? s_cand_n : kCandCap;
        if (nc <= need_rem) {
            for (uint32_t i = tid; i < nc; i += 256u) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
            }
            return;
        }

        if (tid == 0u) {
            s_prefix = bkt0 << 21;
            s_mask = 0xFFE00000u;
            s_need = need_rem;
        }
        hix2_kir::kir_lds_barrier();

        // 3 passes x 7 bits in LDS over <= 2048 candidates (bits 20..14, 13..7, 6..0)
        for (int pass = 0; pass < 3; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(14 - pass * 7);
            if (tid < 128u) s_hist_small[tid] = 0u;
            hix2_kir::kir_lds_barrier();

            const uint32_t pfx = s_prefix;
            const uint32_t msk = s_mask;
            for (uint32_t i = tid; i < nc; i += 256u) {
                const uint32_t ord = s_u.c.cand_ord[i];
                if ((ord & msk) == pfx) {
                    atomicAdd(&s_hist_small[(ord >> shift) & 0x7Fu], 1u);
                }
            }
            hix2_kir::kir_lds_barrier();

            if (tid == 0u) {
                uint32_t need = s_need;
                uint32_t cum = 0u;
                uint32_t picked = 0u;
                for (int b = 127; b >= 0; --b) {
                    const uint32_t c = s_hist_small[b];
                    if (cum + c >= need) {
                        picked = static_cast<uint32_t>(b);
                        s_need = need - cum;
                        break;
                    }
                    cum += c;
                }
                s_prefix = pfx | (picked << shift);
                s_mask = msk | (0x7Fu << shift);
            }
            hix2_kir::kir_lds_barrier();
        }

        const uint32_t thresh = s_prefix;
        for (uint32_t i = tid; i < nc; i += 256u) {
            if (s_u.c.cand_ord[i] > thresh) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
            }
        }
        hix2_kir::kir_lds_barrier();
        if (s_out_gt < args.topk) {
            for (uint32_t i = tid; i < nc; i += 256u) {
                if (s_u.c.cand_ord[i] == thresh) {
                    const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                    if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
                }
            }
        }
        return;
    }

    // Fallback when > 2048 items tie in the boundary 11-bit bucket
    if (tid == 0u) {
        s_prefix = bkt0 << 21;
        s_mask = 0xFFE00000u;
        s_need = args.topk - gt0_tot;
    }
    hix2_kir::kir_lds_barrier();

    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(14 - pass * 7);
        if (tid < 128u) s_hist_small[tid] = 0u;
        hix2_kir::kir_lds_barrier();

        const uint32_t pfx = s_prefix;
        const uint32_t msk = s_mask;
        auto hist_fb = [&](uint32_t ord) __attribute__((always_inline)) {
            if ((ord & msk) == pfx) atomicAdd(&s_hist_small[(ord >> shift) & 0x7Fu], 1u);
        };
        if (tid < lead) hist_fb(m5_float_to_ord(sc_row[tid]));
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            hist_fb(m5_float_to_ord(__uint_as_float(v.x)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.y)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.z)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) hist_fb(m5_float_to_ord(sc_row[tail0 + tid]));
        hix2_kir::kir_lds_barrier();

        if (tid == 0u) {
            uint32_t need = s_need;
            uint32_t cum = 0u;
            uint32_t picked = 0u;
            for (int b = 127; b >= 0; --b) {
                const uint32_t c = s_hist_small[b];
                if (cum + c >= need) {
                    picked = static_cast<uint32_t>(b);
                    s_need = need - cum;
                    break;
                }
                cum += c;
            }
            s_prefix = pfx | (picked << shift);
            s_mask = msk | (0x7Fu << shift);
        }
        hix2_kir::kir_lds_barrier();
    }

    const uint32_t thresh = s_prefix;
    auto emit_gt = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
        if (ord > thresh) {
            const uint32_t slot = atomicAdd(&s_out_gt, 1u);
            if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
        }
    };
    if (tid < lead) emit_gt(tid, m5_float_to_ord(sc_row[tid]));
    for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
        const uint4 v = sc_v4[vi];
        const uint32_t base_i = lead + (vi << 2);
        emit_gt(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
        emit_gt(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
        emit_gt(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
        emit_gt(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
    }
    if (tail0 + tid < n_valid) emit_gt(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
    hix2_kir::kir_lds_barrier();

    if (s_out_gt < args.topk) {
        auto emit_eq = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
            if (ord == thresh) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
            }
        };
        if (tid < lead) emit_eq(tid, m5_float_to_ord(sc_row[tid]));
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            const uint32_t base_i = lead + (vi << 2);
            emit_eq(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
            emit_eq(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
            emit_eq(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
            emit_eq(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) emit_eq(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
    }
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_decode_splitk_impl(Hix2Mistral5DsaMqaDecodeArgs args) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = static_cast<uint32_t>(blockIdx.z);
    if (h >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[2];

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.num_splits + sp;
    G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u;
    G_PTR(float) lse_out = reinterpret_cast<G_PTR(float)>(args.lse_va);

    if (k0 >= k1) {
        if (tid == 0) lse_out[lse_idx] = -1.0e30f;
        for (int i = 0; i < 4; ++i) partial[tid * 4 + i] = 0.0f;
        return;
    }

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) +
                             (static_cast<uint64_t>(m) * args.n_q_heads + h) * 256u;
    float qv[4];
    for (int i = 0; i < 4; ++i) {
        qv[i] = hix2_h_bits2f(q_row[tid * 4 + i]) * args.scale;
    }

    G_CPTR(uint16_t) kc = reinterpret_cast<G_CPTR(uint16_t)>(args.k_cache_va);
    G_CPTR(uint16_t) vc = reinterpret_cast<G_CPTR(uint16_t)>(args.v_cache_va);
    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const uint32_t grp = static_cast<uint32_t>(tid) >> 3;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp), blk, off);
        uint64_t k_blk_va = 0ull;
        uint64_t v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot = 0.0f;
        uint64_t tok_off = 0ull;
        if (!INT8_KV) {
            tok_off = static_cast<uint64_t>(off) * 256u + static_cast<uint32_t>(tid) * 4u;
            G_CPTR(uint16_t) kp_ptr = reinterpret_cast<G_CPTR(uint16_t)>(k_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) dot += qv[i] * hix2_h_bits2f(kp_ptr[i]);
        } else {
            const uint32_t kw = reinterpret_cast<G_CPTR(uint32_t)>(
                k_blk_va + static_cast<uint64_t>(off) * 256u)[tid];
            const float k_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                k_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            dot = (qv[0] * static_cast<float>(static_cast<int8_t>(kw & 0xFFu)) +
                   qv[1] * static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)) +
                   qv[2] * static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)) +
                   qv[3] * static_cast<float>(static_cast<int8_t>(kw >> 24))) * k_sc;
        }
        const float score = hix2_kir::block_sum_f32<64>(dot, tid, s_red);

        const float new_max = (score > max_l) ? score : max_l;
        const float rescale = (max_l > -1.0e20f) ? expf(max_l - new_max) : 0.0f;
        const float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        if (!INT8_KV) {
            G_CPTR(uint16_t) vp_ptr = reinterpret_cast<G_CPTR(uint16_t)>(v_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) {
                acc[i] = acc[i] * rescale + w * hix2_h_bits2f(vp_ptr[i]);
            }
        } else {
            const uint32_t vw = reinterpret_cast<G_CPTR(uint32_t)>(
                v_blk_va + static_cast<uint64_t>(off) * 256u)[tid];
            const float v_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                v_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            const float w_v = w * v_sc;
            acc[0] = acc[0] * rescale + w_v * static_cast<float>(static_cast<int8_t>(vw & 0xFFu));
            acc[1] = acc[1] * rescale + w_v * static_cast<float>(static_cast<int8_t>((vw >> 8) & 0xFFu));
            acc[2] = acc[2] * rescale + w_v * static_cast<float>(static_cast<int8_t>((vw >> 16) & 0xFFu));
            acc[3] = acc[3] * rescale + w_v * static_cast<float>(static_cast<int8_t>(vw >> 24));
        }
        max_l = new_max;
    }

    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < 4; ++i) partial[tid * 4 + i] = acc[i] * inv_s;
    if (tid == 0) {
        lse_out[lse_idx] = (sum_exp > 0.0f) ? (max_l + logf(sum_exp)) : -1.0e30f;
    }
}

// Grid: (n_q_heads, num_splits, m_tokens), Block: (64) -> d = lane*4 + 0..3 (or 2 waves covering 64*4=256)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_decode_splitk_f16(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_splitk_impl<false>(args);
}

// Grid: (n_q_heads, num_splits, m_tokens), Block: (64) -> d = lane*4 + 0..3 (or 2 waves covering 64*4=256)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_decode_splitk_i8(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_splitk_impl<true>(args);
}

// Grid: (n_q_heads, m_tokens, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_mqa_reduce_f16(Hix2Mistral5DsaMqaReduceArgs args) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (h >= args.n_q_heads || m >= args.m_tokens || d >= args.head_dim) return;

    const uint64_t base_sp = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.num_splits;
    G_CPTR(float) lse = reinterpret_cast<G_CPTR(float)>(args.lse_va) + base_sp;
    G_CPTR(float) partial = reinterpret_cast<G_CPTR(float)>(args.partial_va) + base_sp * args.head_dim;

    float max_l = -1.0e30f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > max_l) max_l = l;
    }
    float w_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > -1.0e20f) {
            const float w = expf(l - max_l);
            w_sum += w;
            acc += w * partial[static_cast<uint64_t>(s) * args.head_dim + d];
        }
    }
    const uint64_t out_idx = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.head_dim + d;
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = hix2_f2h_bits((w_sum > 0.0f) ? (acc / w_sum) : 0.0f);
}

template <bool INT8_KV, bool STREAMING>
__device__ __forceinline__ void m5_dsa_mqa_prefill_tile16(
    Hix2Mistral5DsaMqaPrefillArgs args,
    uint32_t (&sK)[16][128],
    int32_t (&s_ids)[16],
    uint64_t (&s_v_va)[16],
    uint32_t (&s_v_off)[16]) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || args.head_dim != 256u || args.n_q_heads == 0u) return;

    const uint32_t n_valid = args.q_start_pos + m + 1u;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;
    const bool h_act = (h < args.n_q_heads);

    if (eff_len == 0u) {
        if (h_act) {
            reinterpret_cast<G_PTR(uint4)>(
                args.out_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (h_act) {
        q_u4 = reinterpret_cast<G_CPTR(uint4)>(
            args.q_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane];
    }

    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    // BK=16 tile with K-only LDS (shared from caller -> 8.25 KiB vs 16.3 KiB when duplicated across
    // streaming/non-streaming branches) and direct cached uint4 V loads: 1 barrier/tile, 4x fewer online
    // softmax rescales, and zero sV LDS traffic.

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = args.scale * kLog2e;
    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint32_t grp = lane >> 2;
    const uint64_t kv_blk_b = m5_kv_blk_bytes(256u, INT8_KV);
    const uint64_t kv_res_stride = kv_blk_b * 2ull;

    auto resolve_blk = [&](uint32_t kp, uint32_t& off_out, uint64_t& k_va, uint64_t& v_va) __attribute__((always_inline)) {
        uint32_t blk;
        m5_kv_blk_pos(args.block_table_va, kp, blk, off_out);
        if constexpr (!STREAMING) {
            const uint64_t off_b = static_cast<uint64_t>(blk) * kv_blk_b;
            k_va = args.k_cache_va + off_b;
            v_va = args.v_cache_va + off_b;
        } else {
            const int32_t slot = __hip_atomic_load(
                &reinterpret_cast<G_CPTR(int32_t)>(args.res_va)[blk],
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t base = (slot >= 0)
                ? (args.k_cache_va + static_cast<uint64_t>(slot) * kv_res_stride)
                : (args.host_kv_va + static_cast<uint64_t>(blk) * kv_res_stride);
            k_va = base;
            v_va = base + kv_blk_b;
        }
    };

    for (uint32_t k0 = 0u; k0 < eff_len; k0 += 16u) {
        int32_t kp_self = -1;
        if (lane < 16u && (k0 + lane) < eff_len) {
            const int32_t raw_kp = use_topk ? tk_ids[k0 + lane] : static_cast<int32_t>(k0 + lane);
            kp_self = (raw_kp >= 0 && static_cast<uint32_t>(raw_kp) < n_valid) ? raw_kp : -1;
        }
        if (wave == 0u && lane < 16u) s_ids[lane] = kp_self;

        // Each of 4 waves loads 4 K rows into sK[16] (streaming also caches resolved V pointers)
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t r = wave + s * 4u;
            const int32_t kp = __shfl(kp_self, static_cast<int>(r));
            uint4 kr = make_uint4(0u, 0u, 0u, 0u);
            uint64_t v_va = 0ull;
            uint32_t off = 0u;
            if (kp >= 0) {
                uint64_t k_va = 0ull;
                resolve_blk(static_cast<uint32_t>(kp), off, k_va, v_va);
                if constexpr (!INT8_KV) {
                    kr = reinterpret_cast<G_CPTR(uint4)>(k_va + static_cast<uint64_t>(off) * 512ull)[lane];
                } else {
                    const uint64_t row_off = static_cast<uint64_t>(off) * 256u;
                    const uint64_t sc_idx = static_cast<uint64_t>(off) * 8u + grp;
                    const uint2 kw = reinterpret_cast<G_CPTR(uint2)>(k_va + row_off)[lane];
                    const uint16_t ksc = reinterpret_cast<G_CPTR(uint16_t)>(k_va + 4096ull)[sc_idx];
                    m5_i8x4_to_h2_u32(kw.x, ksc, kr.x, kr.y);
                    m5_i8x4_to_h2_u32(kw.y, ksc, kr.z, kr.w);
                }
            }
            if constexpr (STREAMING) {
                if (lane == 0u) {
                    s_v_va[r] = v_va;
                    s_v_off[r] = off;
                }
            }
            *reinterpret_cast<uint4*>(&sK[r][lane * 4u]) = kr;
        }
        hix2_kir::kir_lds_barrier();

        if (h_act) {
            auto dot_key = [&](uint32_t r) __attribute__((always_inline)) -> float {
                const uint4 kv = *reinterpret_cast<const uint4*>(&sK[r][lane * 4u]);
                float d = hix2_kir::kir_dot2_f16(q_u4.x, kv.x, 0.0f);
                d = hix2_kir::kir_dot2_f16(q_u4.y, kv.y, d);
                d = hix2_kir::kir_dot2_f16(q_u4.z, kv.z, d);
                return hix2_kir::kir_dot2_f16(q_u4.w, kv.w, d);
            };
            float sc[16];
            float bmax = -1.0e30f;
            #pragma unroll
            for (uint32_t g = 0u; g < 16u; g += 4u) {
                float d0 = dot_key(g + 0u);
                float d1 = dot_key(g + 1u);
                float d2 = dot_key(g + 2u);
                float d3 = dot_key(g + 3u);
                hix2_kir::wave_sum4_f32(d0, d1, d2, d3);
                // wave_sum4_f32 broadcasts identical sums to all lanes; hoist into SGPRs so the
                // 16 scores (and sc[r] - new_max) don't occupy 32 VGPRs and cross the 128-VGPR cliff.
                auto to_sgpr_f32 = [](float v) __attribute__((always_inline)) -> float {
                    return __builtin_bit_cast(float, hix2_readfirst_u32(__builtin_bit_cast(uint32_t, v)));
                };
                sc[g + 0u] = (s_ids[g + 0u] >= 0) ? to_sgpr_f32(d0 * scale_log2) : -1.0e30f;
                sc[g + 1u] = (s_ids[g + 1u] >= 0) ? to_sgpr_f32(d1 * scale_log2) : -1.0e30f;
                sc[g + 2u] = (s_ids[g + 2u] >= 0) ? to_sgpr_f32(d2 * scale_log2) : -1.0e30f;
                sc[g + 3u] = (s_ids[g + 3u] >= 0) ? to_sgpr_f32(d3 * scale_log2) : -1.0e30f;
                const float gmax = fmaxf(fmaxf(sc[g + 0u], sc[g + 1u]), fmaxf(sc[g + 2u], sc[g + 3u]));
                bmax = (gmax > bmax) ? gmax : bmax;
            }
            if (bmax > -1.0e20f) {
                auto to_sgpr_f32 = [](float v) __attribute__((always_inline)) -> float {
                    return __builtin_bit_cast(float, hix2_readfirst_u32(__builtin_bit_cast(uint32_t, v)));
                };
                const float new_max = to_sgpr_f32((bmax > max_l) ? bmax : max_l);
                // Hardware v_exp_f32 flushes subnormal softmax tails (< 2^-126) directly to 0, matching
                // dsv41_rkv_mla.hip and avoiding libdevice's 16-way subnormal fixup (+18 VGPRs/wave).
                auto fast_exp2f = [](float x) __attribute__((always_inline)) -> float {
#if defined(__HIP_DEVICE_COMPILE__)
                    return __builtin_amdgcn_exp2f(x);
#else
                    return exp2f(x);
#endif
                };
                const float rescale = (max_l > -1.0e20f) ? to_sgpr_f32(fast_exp2f(max_l - new_max)) : 0.0f;
                sum_exp *= rescale;
                acc0 *= rescale; acc1 *= rescale; acc2 *= rescale; acc3 *= rescale;
                acc4 *= rescale; acc5 *= rescale; acc6 *= rescale; acc7 *= rescale;
                if constexpr (!STREAMING && !INT8_KV) {
                    const uint32_t valid_mask = __ballot(kp_self >= 0) & 0xFFFFu;
                    if (valid_mask == 0xFFFFu) {
                        const bool has_bt = (args.block_table_va != 0ull);
                        G_CPTR(uint32_t) bt = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
                        G_CPTR(uint4) v_base_u4 = reinterpret_cast<G_CPTR(uint4)>(args.v_cache_va);
                        // Batch 4 direct uint4 V loads at a time (full unroll -> compile-time sc[] indices,
                        // zero v_movrel) to keep latency hidden while staying well under the 128-VGPR cliff.
                        #pragma unroll
                        for (uint32_t b = 0u; b < 16u; b += 4u) {
                            uint4 vv[4];
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const uint32_t kp = static_cast<uint32_t>(s_ids[b + j]);
                                const uint64_t phys = has_bt
                                    ? (static_cast<uint64_t>(bt[kp >> 4]) * 16ull + (kp & 15u))
                                    : static_cast<uint64_t>(kp);
                                vv[j] = v_base_u4[phys * 32ull + lane];
                            }
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const float w = fast_exp2f(sc[b + j] - new_max);
                                sum_exp += w;
                                float v0, v1, v2, v3, v4, v5, v6, v7;
                                hix2_kir::unpack_h2_word(vv[j].x, v0, v1);
                                hix2_kir::unpack_h2_word(vv[j].y, v2, v3);
                                hix2_kir::unpack_h2_word(vv[j].z, v4, v5);
                                hix2_kir::unpack_h2_word(vv[j].w, v6, v7);
                                acc0 = fmaf(w, v0, acc0); acc1 = fmaf(w, v1, acc1);
                                acc2 = fmaf(w, v2, acc2); acc3 = fmaf(w, v3, acc3);
                                acc4 = fmaf(w, v4, acc4); acc5 = fmaf(w, v5, acc5);
                                acc6 = fmaf(w, v6, acc6); acc7 = fmaf(w, v7, acc7);
                            }
                        }
                        max_l = new_max;
                        if (k0 + 16u < eff_len) hix2_kir::kir_lds_barrier();
                        continue;
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const int32_t idr = s_ids[r];
                    if (idr >= 0) {
                        const float w = fast_exp2f(sc[r] - new_max);
                        sum_exp += w;
                        uint64_t v_va;
                        uint32_t off;
                        if constexpr (STREAMING) {
                            v_va = s_v_va[r];
                            off = s_v_off[r];
                        } else {
                            uint32_t blk;
                            m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(idr), blk, off);
                            v_va = args.v_cache_va + static_cast<uint64_t>(blk) * kv_blk_b;
                        }
                        uint4 vv;
                        if constexpr (!INT8_KV) {
                            vv = reinterpret_cast<G_CPTR(uint4)>(v_va + static_cast<uint64_t>(off) * 512ull)[lane];
                        } else {
                            const uint2 vw = reinterpret_cast<G_CPTR(uint2)>(v_va + static_cast<uint64_t>(off) * 256u)[lane];
                            const uint16_t vsc = reinterpret_cast<G_CPTR(uint16_t)>(v_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp];
                            m5_i8x4_to_h2_u32(vw.x, vsc, vv.x, vv.y);
                            m5_i8x4_to_h2_u32(vw.y, vsc, vv.z, vv.w);
                        }
                        float v0, v1, v2, v3, v4, v5, v6, v7;
                        hix2_kir::unpack_h2_word(vv.x, v0, v1);
                        hix2_kir::unpack_h2_word(vv.y, v2, v3);
                        hix2_kir::unpack_h2_word(vv.z, v4, v5);
                        hix2_kir::unpack_h2_word(vv.w, v6, v7);
                        acc0 = fmaf(w, v0, acc0); acc1 = fmaf(w, v1, acc1);
                        acc2 = fmaf(w, v2, acc2); acc3 = fmaf(w, v3, acc3);
                        acc4 = fmaf(w, v4, acc4); acc5 = fmaf(w, v5, acc5);
                        acc6 = fmaf(w, v6, acc6); acc7 = fmaf(w, v7, acc7);
                    }
                }
                max_l = new_max;
            }
        }
        if (k0 + 16u < eff_len) hix2_kir::kir_lds_barrier();
    }

    if (h_act) {
        const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        uint4 out_u4;
        out_u4.x = hix2_kir::pack_h2_bits_rn(acc0 * inv_s, acc1 * inv_s);
        out_u4.y = hix2_kir::pack_h2_bits_rn(acc2 * inv_s, acc3 * inv_s);
        out_u4.z = hix2_kir::pack_h2_bits_rn(acc4 * inv_s, acc5 * inv_s);
        out_u4.w = hix2_kir::pack_h2_bits_rn(acc6 * inv_s, acc7 * inv_s);
        reinterpret_cast<G_PTR(uint4)>(
            args.out_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane] = out_u4;
    }
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_prefill_impl(Hix2Mistral5DsaMqaPrefillArgs args) {
    // Hoist shared buffers above the streaming branch so clang allocates one 8.25 KiB tile
    // instead of duplicating sK/s_ids for both template instantiations (16.3 KiB -> 3 CTAs/CU cap).
    __shared__ __attribute__((aligned(16))) uint32_t sK[16][128];
    __shared__ int32_t s_ids[16];
    __shared__ uint64_t s_v_va[16];
    __shared__ uint32_t s_v_off[16];
    if (args.res_va == 0ull) {
        m5_dsa_mqa_prefill_tile16<INT8_KV, false>(args, sK, s_ids, s_v_va, s_v_off);
    } else {
        m5_dsa_mqa_prefill_tile16<INT8_KV, true>(args, sK, s_ids, s_v_va, s_v_off);
    }
}

// Grid: (ceil(n_q_heads / 4), m_tokens, 1), Block: (128) -> 4 waves share K/V & topk_ids per token
extern "C" __global__ __launch_bounds__(128, 4)
void hix2_mistral5_dsa_mqa_prefill_f16(Hix2Mistral5DsaMqaPrefillArgs args) {
    m5_dsa_mqa_prefill_impl<false>(args);
}

// Grid: (ceil(n_q_heads / 4), m_tokens, 1), Block: (128) -> 4 waves share K/V & topk_ids per token
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_dsa_mqa_prefill_i8(Hix2Mistral5DsaMqaPrefillArgs args) {
    m5_dsa_mqa_prefill_impl<true>(args);
}

// Grid: (1, 1, 1), Block: (1024, 1, 1)
extern "C" __global__ __launch_bounds__(1024)
void hix2_mistral5_dsa_kv_resolve_meta(Hix2Mistral5DsaKvResolveArgs args) {
    constexpr int kThreads = 1024;
    constexpr int kClaimCap = 4096;
    const int tid = static_cast<int>(threadIdx.x);
    const int blocks = static_cast<int>(args.n_blocks);
    const int slots = static_cast<int>(args.n_slots);
    if (blocks <= 0 || slots <= 0 || args.n_items == 0u) return;

    G_CPTR(Hix2Mistral5DsaKvResolveItem) items = reinterpret_cast<G_CPTR(Hix2Mistral5DsaKvResolveItem)>(args.items_va);
    G_PTR(int32_t) res = reinterpret_cast<G_PTR(int32_t)>(args.res_va);
    G_PTR(int32_t) slot_block = reinterpret_cast<G_PTR(int32_t)>(args.slot_block_va);
    G_PTR(int32_t) slot_state = reinterpret_cast<G_PTR(int32_t)>(args.slot_state_va);
    G_PTR(int32_t) ctl = reinterpret_cast<G_PTR(int32_t)>(args.ctl_va);
    G_PTR(int32_t) miss_block = reinterpret_cast<G_PTR(int32_t)>(args.miss_block_va);
    G_PTR(int32_t) miss_slot = reinterpret_cast<G_PTR(int32_t)>(args.miss_slot_va);

    __shared__ Hix2KvResolveSmem<kThreads, kClaimCap> sm;
    if (tid == 0) {
        int e = ctl[0] + 1;
        if (e <= 0) e = 1;
        sm.s_epoch = e;
        int h = ctl[1];
        if (h < 0 || h >= slots) h = 0;
        sm.s_hand = h;
        sm.s_claims = 0;
        sm.s_hits = 0;
        sm.s_lookups = 0;
        sm.s_placed = 0;
        sm.s_overflow = 0;
    }
    hix2_kir::kir_lds_barrier();

    const int epoch = sm.s_epoch;
    int lookups = 0;
    int hits = 0;

    for (uint32_t bi = 0u; bi < args.n_items; ++bi) {
        const Hix2Mistral5DsaKvResolveItem it = items[bi];
        if (it.m_tokens == 0u || it.block_table_va == 0ull) continue;
        const uint32_t pos0 = (it.pos_ptr_va != 0ull)
            ? *reinterpret_cast<G_CPTR(uint32_t)>(it.pos_ptr_va)
            : it.pos_start;
        const uint32_t n_valid = pos0 + it.m_tokens;
        if (n_valid == 0u) continue;
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(it.block_table_va);
        const bool use_topk = (it.topk_ids_va != 0ull && n_valid > it.topk && it.topk > 0u);
        if (use_topk) {
            G_CPTR(int32_t) tk = reinterpret_cast<G_CPTR(int32_t)>(it.topk_ids_va);
            const uint32_t total = it.m_tokens * it.topk;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total; idx += static_cast<uint32_t>(kThreads)) {
                const int32_t kp = tk[idx];
                if (kp >= 0 && static_cast<uint32_t>(kp) < n_valid) {
                    const uint32_t p = static_cast<uint32_t>(kp);
                    const int32_t b = static_cast<int32_t>(blk_tbl[p >> 4]);
                    hix2_kv_probe_and_claim(
                        b, blocks, slots, epoch, kClaimCap,
                        res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                }
            }
        } else {
            const uint32_t n_lb = (n_valid + 15u) >> 4;
            for (uint32_t lb = static_cast<uint32_t>(tid); lb < n_lb; lb += static_cast<uint32_t>(kThreads)) {
                const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                hix2_kv_probe_and_claim(
                    b, blocks, slots, epoch, kClaimCap,
                    res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
            }
        }
    }
    hix2_kir::kir_lds_barrier();

    hix2_kv_clock_finish_claims<kThreads, kClaimCap, false>(
        res, slot_block, slot_state, ctl, miss_block, miss_slot,
        blocks, slots, epoch, lookups, hits, sm);
}

// Grid: (min(n_slots, 64), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_copy_misses(Hix2Mistral5DsaKvCopyMissesArgs args) {
    hix2_kv_copy_misses_grid<256, 2>(
        static_cast<uint32_t>(blockIdx.x),
        static_cast<uint32_t>(gridDim.x),
        static_cast<uint32_t>(threadIdx.x),
        args.ctl_va,
        args.miss_block_va,
        args.miss_slot_va,
        args.host_kv_va,
        args.ring_kv_va,
        args.kv_block_bytes * 2u,
        args.n_blocks,
        args.n_slots);
}

// ---------------------------------------------------------------------------
// 5. Shortcut MoE: Sigmoid Top-K Router, MXFP Sort, Weighted Slot Reduce
// ---------------------------------------------------------------------------

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_sigmoid_topk_route(Hix2Mistral5RouterArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts > 512u || args.top_k > 16u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_wid[8];
    __shared__ float s_raw[16];

    G_CPTR(uint16_t) l_row = reinterpret_cast<G_CPTR(uint16_t)>(args.logits_va) +
                             static_cast<uint64_t>(t) * args.num_experts;
    G_CPTR(float) b_p = (args.biases_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.biases_va) : nullptr;
    G_PTR(uint32_t) id_out = reinterpret_cast<G_PTR(uint32_t)>(args.ids_va) + static_cast<uint64_t>(t) * args.top_k;
    G_PTR(float) wt_out = reinterpret_cast<G_PTR(float)>(args.weights_va) + static_cast<uint64_t>(t) * args.top_k;

    const uint32_t e0 = tid;
    const uint32_t e1 = tid + 256u;
    float sc0 = (e0 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e0])) : 0.0f;
    float sc1 = (e1 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e1])) : 0.0f;
    float sel0 = (e0 < args.num_experts) ? (sc0 + ((b_p != nullptr) ? b_p[e0] : 0.0f)) : -1.0e30f;
    float sel1 = (e1 < args.num_experts) ? (sc1 + ((b_p != nullptr) ? b_p[e1] : 0.0f)) : -1.0e30f;

    float sum_sel = 0.0f;
    for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
        float best_v = (sel0 >= sel1) ? sel0 : sel1;
        uint32_t best_id = (sel0 >= sel1) ? e0 : e1;

        hix2_kir::wave_argmax_32(best_v, best_id);
        if (lane == 0u) {
            s_wval[wave] = best_v;
            s_wid[wave] = best_id;
        }
        hix2_kir::kir_lds_barrier();

        if (tid == 0u) {
            float gv = s_wval[0];
            uint32_t gid = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > gv || (s_wval[w] == gv && s_wid[w] < gid)) {
                    gv = s_wval[w]; gid = s_wid[w];
                }
            }
            s_wid[0] = gid;
        }
        hix2_kir::kir_lds_barrier();

        const uint32_t win = s_wid[0];
        if (e0 == win) {
            s_raw[ki] = sc0;
            id_out[ki] = win;
            sel0 = -1.0e30f;
        }
        if (e1 == win) {
            s_raw[ki] = sc1;
            id_out[ki] = win;
            sel1 = -1.0e30f;
        }
        hix2_kir::kir_lds_barrier();
        if (tid == 0u) sum_sel += s_raw[ki];
    }

    if (tid == 0u) {
        const float inv = (sum_sel > 0.0f) ? (args.routed_scale / sum_sel) : 0.0f;
        for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
            wt_out[ki] = s_raw[ki] * inv;
        }
    }
}

// Grid: (1, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_mxfp_moe_sort_1cta(Hix2Mistral5MoeSortArgs args) {
    if (blockIdx.x != 0u || args.num_experts == 0u || args.num_experts > 512u || args.tile_bm == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t E = args.num_experts;
    const uint32_t bm = args.tile_bm;
    const uint32_t pairs = args.m_tokens * args.top_k;

    __shared__ uint32_t s_counts[512];
    __shared__ uint32_t s_blk_off[512];
    __shared__ uint32_t s_offsets[512];
    __shared__ uint32_t s_total_blocks;

    for (uint32_t i = tid; i < E; i += 256u) {
        s_counts[i] = 0u;
        s_offsets[i] = 0u;
    }
    hix2_kir::kir_lds_barrier();

    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) atomicAdd(&s_counts[eid], 1u);
    }
    hix2_kir::kir_lds_barrier();

    if (tid == 0u) {
        uint32_t blk_cur = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_blk_off[e] = blk_cur;
            const uint32_t c = s_counts[e];
            if (c > 0u) blk_cur += (c + bm - 1u) / bm;
        }
        s_total_blocks = blk_cur;
        *reinterpret_cast<G_PTR(int32_t)>(args.num_tokens_post_padded_va) = static_cast<int32_t>(blk_cur * bm);
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t tot_blks = s_total_blocks;
    G_PTR(int32_t) sorted_ids = reinterpret_cast<G_PTR(int32_t)>(args.sorted_ids_va);
    G_PTR(int32_t) exp_ids = reinterpret_cast<G_PTR(int32_t)>(args.expert_ids_va);

    // Fill expert_ids and pad sorted_ids with -100000 (< -top_k so tok_id / top_k < 0!)
    const uint32_t tot_pad = tot_blks * bm;
    for (uint32_t i = tid; i < tot_pad; i += 256u) {
        sorted_ids[i] = -100000;
    }
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t c = s_counts[e];
        if (c > 0u) {
            const uint32_t nb = (c + bm - 1u) / bm;
            const uint32_t b0 = s_blk_off[e];
            for (uint32_t b = 0u; b < nb; ++b) {
                exp_ids[b0 + b] = static_cast<int32_t>(e);
            }
        }
    }
    hix2_kir::kir_lds_barrier();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) {
            const uint32_t slot = atomicAdd(&s_offsets[eid], 1u);
            sorted_ids[s_blk_off[eid] * bm + slot] = static_cast<int32_t>(p);
        }
    }
}

// Grid: (m_tokens, ceil(dim / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_moe_weighted_reduce_f16(Hix2Mistral5MoeReduceArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.dim) return;

    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.slot_out_va);
    G_CPTR(float) wts = (args.mul_weights != 0u && args.weights_va != 0ull)
        ? (reinterpret_cast<G_CPTR(float)>(args.weights_va) + static_cast<uint64_t>(t) * args.top_k)
        : nullptr;

    float acc = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const uint64_t p = static_cast<uint64_t>(t) * args.top_k + k;
        const float v = hix2_h_bits2f(src[p * args.dim + d]);
        acc += (wts != nullptr) ? (v * wts[k]) : v;
    }
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[static_cast<uint64_t>(t) * args.dim + d] = hix2_f2h_bits(acc);
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
// Computes y0 + y1 in FP32 so shortcut-MoE pre-residual GLP runs without F16 quantization.
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vec_add_f32(Hix2Mistral5WideWriteGlpArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint64_t idx = static_cast<uint64_t>(t) * args.hidden_size + d;
    const float a = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[idx]);
    const float b = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[idx]);
    reinterpret_cast<G_PTR(float)>(args.steer_y_va)[idx] = a + b;
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
// Reads FP32 steered sum from steer_y_va when steered, or exact FP32 (y0 + y1) when alpha_eff == 0 or masked.
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_steered_f16(Hix2Mistral5WideWriteGlpArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const bool allow_zero_alpha = (args.flags & HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA) != 0u;
    float alpha_t = 0.0f;
    const bool steered = hix2_glp_token_prepare_common(
        t,
        args.m_tokens,
        args.hidden_size,
        args.layer_idx,
        args.steer_y_va,
        args.tok_alphas_va,
        args.tok_layer_masks_va,
        args.alpha_default,
        allow_zero_alpha,
        alpha_t
    );

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d;
    const float y = steered
        ? reinterpret_cast<G_CPTR(float)>(args.steer_y_va)[y_idx]
        : (hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[y_idx]) +
           hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[y_idx]));

    G_CPTR(float) ret_l = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va);
    G_CPTR(float) wrt_l = reinterpret_cast<G_CPTR(float)>(args.write_logit_va);
    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H;

    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = 1.0f - args.max_forget * hix2_kir::sigmoid_f32(-ret_l[s]);
        const float w_fac = 2.0f * hix2_kir::sigmoid_f32(wrt_l[s]);
        const uint64_t idx = static_cast<uint64_t>(s) * H + d;
        const float prev = hix2_kir::f16_bits_to_f32(st_row[idx]);
        st_row[idx] = hix2_kir::f32_to_f16_bits_rn(r_fac * prev + w_fac * y);
    }
}

// ---------------------------------------------------------------------------
// 7. Wave 1B Optimized Decode Kernels
// ---------------------------------------------------------------------------

// Fused wide_read_rmsnorm + FWHT128 + dynamic int8 quant (optional F16 norm output)
// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_read_rmsnorm_fwht_i8(Hix2Mistral5WideReadNormFwhtArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t tiles = H >> 7;
    if (t >= args.m_tokens || tiles == 0u || tiles > 24u || (H & 127u) != 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = static_cast<uint32_t>(tid) >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
    const uint32_t S = args.num_streams;

    __shared__ float s_w[8];
    __shared__ float s_red[8];
    __shared__ float s_am[8];

    G_CPTR(float) rlog = reinterpret_cast<G_CPTR(float)>(args.read_logit_va);
    if (static_cast<uint32_t>(tid) < S && static_cast<uint32_t>(tid) < 8u) {
        s_w[tid] = m5_sigmoid_f32(rlog[tid]);
    }
    hix2_kir::kir_lds_barrier();

    G_CPTR(uint16_t) st_row = reinterpret_cast<G_CPTR(uint16_t)>(args.streams_va) +
                              static_cast<uint64_t>(t) * S * H;
    G_CPTR(uint16_t) nw = (args.norm_w_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) : nullptr;
    G_PTR(uint16_t) out_f16 = (args.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(t) * H;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;

    auto read_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        for (uint32_t s = 0u; s < S; ++s) {
            const float sw = s_w[s];
            const uint2 v2 = *reinterpret_cast<G_CPTR(uint2)>(st_row + static_cast<uint64_t>(s) * H + base_c);
            float a0, a1, a2, a3;
            hix2_kir::unpack_h2_word(v2.x, a0, a1);
            hix2_kir::unpack_h2_word(v2.y, a2, a3);
            dst[0] += sw * a0; dst[1] += sw * a1; dst[2] += sw * a2; dst[3] += sw * a3;
        }
        sq += dst[0] * dst[0] + dst[1] * dst[1] + dst[2] * dst[2] + dst[3] * dst[3];
    };
    read_slot(wave, r0);
    if (tiles > 8u) read_slot(wave + 8u, r1);
    if (tiles > 16u) read_slot(wave + 16u, r2);

    const float tot_sq = hix2_kir::block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = (nw != nullptr) ? rsqrtf(tot_sq / static_cast<float>(H) + args.eps) : 1.0f;

    float am = 0.0f;
    auto norm_rot_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        if (nw != nullptr) {
            const uint2 wv = *reinterpret_cast<G_CPTR(uint2)>(nw + base_c);
            float w0, w1, w2, w3;
            hix2_kir::unpack_h2_word(wv.x, w0, w1);
            hix2_kir::unpack_h2_word(wv.y, w2, w3);
            dst[0] = (dst[0] * inv_rms) * w0;
            dst[1] = (dst[1] * inv_rms) * w1;
            dst[2] = (dst[2] * inv_rms) * w2;
            dst[3] = (dst[3] * inv_rms) * w3;
        }
        const uint32_t h0 = hix2_kir::pack_h2_bits_rn(dst[0], dst[1]);
        const uint32_t h1 = hix2_kir::pack_h2_bits_rn(dst[2], dst[3]);
        if (out_f16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(out_f16 + base_c) = make_uint2(h0, h1);
        }
        hix2_kir::unpack_h2_word(h0, dst[0], dst[1]);
        hix2_kir::unpack_h2_word(h1, dst[2], dst[3]);
        dst[0] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 0u);
        dst[1] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 1u);
        dst[2] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 2u);
        dst[3] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 3u);
        hix2_fwht128_wave32_regs(dst, lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(dst[0]), fabsf(dst[1])), fmaxf(fabsf(dst[2]), fabsf(dst[3]))));
    };
    norm_rot_slot(wave, r0);
    if (tiles > 8u) norm_rot_slot(wave + 8u, r1);
    if (tiles > 16u) norm_rot_slot(wave + 16u, r2);

    am = hix2_kir::wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    hix2_kir::kir_lds_barrier();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    auto store_i8_slot = [&](uint32_t t_idx, const float (&src)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + base_c) =
            hix2_pack_i8x4_from_f(src[0], src[1], src[2], src[3], inv);
    };
    store_i8_slot(wave, r0);
    if (tiles > 8u) store_i8_slot(wave + 8u, r1);
    if (tiles > 16u) store_i8_slot(wave + 16u, r2);

    if (tid == 0) {
        sc_out[t] = (tok_am > 0.0f) ? (tok_am / 127.0f) : 0.0f;
    }
}

// Vectorized wide residual write: Grid (m_tokens, ceil(H / 2048), 1), Block (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_v4_f16(Hix2Mistral5WideWriteArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t d8 = (static_cast<uint32_t>(blockIdx.y) * 256u + tid) * 8u;
    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    if (t >= args.m_tokens || d8 + 8u > H || S > 8u) return;

    __shared__ float s_rfac[8];
    __shared__ float s_wfac[8];
    if (tid < S) {
        const float rl = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va)[tid];
        const float wl = reinterpret_cast<G_CPTR(float)>(args.write_logit_va)[tid];
        s_rfac[tid] = 1.0f - args.max_forget * m5_sigmoid_f32(-rl);
        s_wfac[tid] = 2.0f * m5_sigmoid_f32(wl);
    }
    hix2_kir::kir_lds_barrier();

    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d8;
    const uint4 yv0 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va) + y_idx);
    float y[8];
    hix2_kir::unpack_h2_word(yv0.x, y[0], y[1]);
    hix2_kir::unpack_h2_word(yv0.y, y[2], y[3]);
    hix2_kir::unpack_h2_word(yv0.z, y[4], y[5]);
    hix2_kir::unpack_h2_word(yv0.w, y[6], y[7]);
    if (args.y1_va != 0ull) {
        const uint4 yv1 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va) + y_idx);
        float b[8];
        hix2_kir::unpack_h2_word(yv1.x, b[0], b[1]);
        hix2_kir::unpack_h2_word(yv1.y, b[2], b[3]);
        hix2_kir::unpack_h2_word(yv1.z, b[4], b[5]);
        hix2_kir::unpack_h2_word(yv1.w, b[6], b[7]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] += b[i];
    }

    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H + d8;
    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = s_rfac[s];
        const float w_fac = s_wfac[s];
        G_PTR(uint4) st_ptr = reinterpret_cast<G_PTR(uint4)>(st_row + static_cast<uint64_t>(s) * H);
        const uint4 pv = *st_ptr;
        float p[8];
        hix2_kir::unpack_h2_word(pv.x, p[0], p[1]);
        hix2_kir::unpack_h2_word(pv.y, p[2], p[3]);
        hix2_kir::unpack_h2_word(pv.z, p[4], p[5]);
        hix2_kir::unpack_h2_word(pv.w, p[6], p[7]);
        *st_ptr = make_uint4(
            hix2_kir::pack_h2_bits_rn(r_fac * p[0] + w_fac * y[0], r_fac * p[1] + w_fac * y[1]),
            hix2_kir::pack_h2_bits_rn(r_fac * p[2] + w_fac * y[2], r_fac * p[3] + w_fac * y[3]),
            hix2_kir::pack_h2_bits_rn(r_fac * p[4] + w_fac * y[4], r_fac * p[5] + w_fac * y[5]),
            hix2_kir::pack_h2_bits_rn(r_fac * p[6] + w_fac * y[6], r_fac * p[7] + w_fac * y[7]));
    }
}

// Batched multi-sequence GDP conv4+SiLU (Q+K+V combined in 1 dispatch)
// Grid: (ceil(max_ch / 256), 3, n_seqs), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_batch_f16(Hix2Mistral5GdpConvBatchArgs args) {
    const uint32_t kind = static_cast<uint32_t>(blockIdx.y);
    const uint32_t seq_i = static_cast<uint32_t>(blockIdx.z);
    if (kind >= 3u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint32_t C = (kind == 0u) ? args.q_channels : ((kind == 1u) ? args.k_channels : args.v_channels);
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= C) return;

    const uint64_t io_va = (kind == 0u) ? args.q_io_va : ((kind == 1u) ? args.k_io_va : args.v_io_va);
    const uint64_t w_va = (kind == 0u) ? args.q_w_va : ((kind == 1u) ? args.k_w_va : args.v_w_va);
    const uint64_t st_va = (kind == 0u) ? args.q_state_vas[seq_i] : ((kind == 1u) ? args.k_state_vas[seq_i] : args.v_state_vas[seq_i]);

    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(st_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];
    if (args.banked_mode != 0u) {
        const uint64_t st1_va = (kind == 0u)
            ? args.q_state1_vas[seq_i]
            : ((kind == 1u) ? args.k_state1_vas[seq_i] : args.v_state1_vas[seq_i]);
        const uint64_t st2_va = (kind == 0u)
            ? args.q_state2_vas[seq_i]
            : ((kind == 1u) ? args.k_state2_vas[seq_i] : args.v_state2_vas[seq_i]);
        const uint64_t st3_va = (kind == 0u)
            ? args.q_state3_vas[seq_i]
            : ((kind == 1u) ? args.k_state3_vas[seq_i] : args.v_state3_vas[seq_i]);
        const uint32_t banked_m = (m_seq <= 4u) ? m_seq : 4u;
        for (uint32_t t = 0u; t < banked_m; ++t) {
            const uint64_t idx = static_cast<uint64_t>(tok0 + t) * C + c;
            qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
            if (args.update_state != 0u) {
                const uint64_t raw_dst = (t == 0u) ? st_va : ((t == 1u) ? st1_va : ((t == 2u) ? st2_va : st3_va));
                const uint64_t dst_va = (raw_dst != 0ull) ? raw_dst : st_va;
                G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(dst_va) + static_cast<uint64_t>(c) * 3u;
                dst[0] = h0; dst[1] = h1; dst[2] = h2;
            }
        }
        return;
    }
    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t idx = static_cast<uint64_t>(tok0 + t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

// Parallel split-dv, register-resident, batched GDP step (outputs y_raw for gdp_norm_gate)
// Grid: (num_heads, 16, n_seqs), Block: (128) -> 4 waves/CTA, 1 Wave32 per dv row (64 dv rows = 16 * 4)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_split_f32(Hix2Mistral5GdpStepSplitArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv = static_cast<uint32_t>(blockIdx.y) * 4u + wave;
    const uint32_t seq_i = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_heads || dv >= 64u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint64_t head_state_elems = 64ull * 128ull;
    const uint64_t row_off = static_cast<uint64_t>(hv) * head_state_elems +
                             static_cast<uint64_t>(dv) * 128ull +
                             static_cast<uint64_t>(lane) * 4ull;
    G_CPTR(float4) st_src = reinterpret_cast<G_CPTR(float4)>(args.state_src_vas[seq_i] + row_off * 4ull);
    float4 sv = *st_src;

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va);
    G_CPTR(uint16_t) v_p = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va);
    G_CPTR(uint16_t) a_p = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_p = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_PTR(float) y_raw_p = reinterpret_cast<G_PTR(float)>(args.y_raw_va);

    const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];

    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t gt = static_cast<uint64_t>(tok0 + t);
        const float a_raw = hix2_h_bits2f(a_p[gt * args.num_heads + hv]);
        const float decay_t = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));

        #pragma unroll 1
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const uint64_t k_off = ((gt * args.num_heads + hv) * 3ull + hh) * 128ull + static_cast<uint64_t>(lane) * 4ull;
            const uint2 kv2 = *reinterpret_cast<G_CPTR(uint2)>(k_p + k_off);
            float kf0, kf1, kf2, kf3;
            hix2_kir::unpack_h2_word(kv2.x, kf0, kf1);
            hix2_kir::unpack_h2_word(kv2.y, kf2, kf3);
            const float k_sq = hix2_kir::wave_sum_f32(kf0 * kf0 + kf1 * kf1 + kf2 * kf2 + kf3 * kf3);
            const float k_inv = rsqrtf(k_sq + args.l2_eps);
            const float kn0 = kf0 * k_inv;
            const float kn1 = kf1 * k_inv;
            const float kn2 = kf2 * k_inv;
            const float kn3 = kf3 * k_inv;

            const float dsum = hix2_kir::wave_sum_f32(sv.x * kn0 + sv.y * kn1 + sv.z * kn2 + sv.w * kn3);
            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(gt * args.num_heads + hv) * 3ull + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;
            const uint64_t v_idx = ((gt * args.num_heads + hv) * 3ull + hh) * 64ull + dv;
            const float vf = hix2_h_bits2f(v_p[v_idx]);
            const float scale = beta * (vf - decay * dsum);
            sv.x = decay * sv.x + kn0 * scale;
            sv.y = decay * sv.y + kn1 * scale;
            sv.z = decay * sv.z + kn2 * scale;
            sv.w = decay * sv.w + kn3 * scale;
        }

        const uint64_t q_off = (gt * args.num_heads + hv) * 128ull + static_cast<uint64_t>(lane) * 4ull;
        const uint2 qv2 = *reinterpret_cast<G_CPTR(uint2)>(q_p + q_off);
        float qf0, qf1, qf2, qf3;
        hix2_kir::unpack_h2_word(qv2.x, qf0, qf1);
        hix2_kir::unpack_h2_word(qv2.y, qf2, qf3);
        const float q_sq = hix2_kir::wave_sum_f32(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3);
        const float q_inv = rsqrtf(q_sq + args.l2_eps) * args.q_scale;
        const float ysum = hix2_kir::wave_sum_f32(
            sv.x * (qf0 * q_inv) + sv.y * (qf1 * q_inv) + sv.z * (qf2 * q_inv) + sv.w * (qf3 * q_inv));
        if (lane == 0u) {
            y_raw_p[(gt * args.num_heads + hv) * 64ull + dv] = ysum;
        }

        if (args.banked_mode == 1u) {
            if (t < 16u && args.state_dst_vas[t] != 0ull) {
                *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[t] + row_off * 4ull) = sv;
            }
        } else if (args.banked_mode == 2u) {
            const uint32_t dst_idx = tok0 + t;
            if (dst_idx < 16u && args.state_dst_vas[dst_idx] != 0ull) {
                *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[dst_idx] + row_off * 4ull) = sv;
            }
        }
    }

    if (args.banked_mode == 0u && args.update_state != 0u) {
        *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[seq_i * 2u] + row_off * 4ull) = sv;
    }
}

// 4-head shared-KV Wave32 DSA MQA Decode SplitK (hd=256, 8 dims/lane, zero barriers in K loop)
// Grid: (ceil(n_q_heads / 4), num_splits, m_tokens), Block: (32)
template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_decode_4h_impl(Hix2Mistral5DsaMqaDecodeArgs args) {
    const uint32_t qh_base = static_cast<uint32_t>(blockIdx.x) * 4u;
    const uint32_t sp = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = static_cast<uint32_t>(blockIdx.z);
    if (qh_base >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t n_qh_loc = (args.n_q_heads - qh_base < 4u) ? (args.n_q_heads - qh_base) : 4u;

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    G_PTR(float) lse_out = reinterpret_cast<G_PTR(float)>(args.lse_va);
    if (k0 >= k1) {
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            if (hi < n_qh_loc) {
                const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
                if (lane == 0u) lse_out[lse_idx] = -1.0e30f;
                G_PTR(float) p_out = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u + lane * 8u;
                *reinterpret_cast<G_PTR(float4)>(p_out + 0u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<G_PTR(float4)>(p_out + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    __shared__ uint32_t s_q[4][4][32];
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        if (hi < n_qh_loc) {
            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
                args.q_va + (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * 512ull)[lane];
            s_q[hi][0][lane] = q4.x;
            s_q[hi][1][lane] = q4.y;
            s_q[hi][2][lane] = q4.z;
            s_q[hi][3][lane] = q4.w;
        }
    }

    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    float max_l[4] = { -1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f };
    float sum_exp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc[4][8] = {};
    const uint32_t grp = lane >> 2;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp), blk, off);
        uint64_t k_blk_va = 0ull;
        uint64_t v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (!INT8_KV) {
            const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(
                k_blk_va + static_cast<uint64_t>(off) * 512ull)[lane];
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    float d = hix2_kir::kir_dot2_f16(k4.x, s_q[hi][0][lane], 0.0f);
                    d = hix2_kir::kir_dot2_f16(k4.y, s_q[hi][1][lane], d);
                    d = hix2_kir::kir_dot2_f16(k4.z, s_q[hi][2][lane], d);
                    dot[hi] = hix2_kir::kir_dot2_f16(k4.w, s_q[hi][3][lane], d);
                }
            }
        } else {
            const uint2 kw2 = reinterpret_cast<G_CPTR(uint2)>(
                k_blk_va + static_cast<uint64_t>(off) * 256ull)[lane];
            const float k_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                k_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            float kf[8];
            kf[0] = static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu));
            kf[1] = static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu));
            kf[2] = static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu));
            kf[3] = static_cast<float>(static_cast<int8_t>(kw2.x >> 24));
            kf[4] = static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu));
            kf[5] = static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu));
            kf[6] = static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu));
            kf[7] = static_cast<float>(static_cast<int8_t>(kw2.y >> 24));
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    float qf[8];
                    hix2_kir::unpack_h2_word(s_q[hi][0][lane], qf[0], qf[1]);
                    hix2_kir::unpack_h2_word(s_q[hi][1][lane], qf[2], qf[3]);
                    hix2_kir::unpack_h2_word(s_q[hi][2][lane], qf[4], qf[5]);
                    hix2_kir::unpack_h2_word(s_q[hi][3][lane], qf[6], qf[7]);
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d += qf[i] * kf[i];
                    dot[hi] = d * k_sc;
                }
            }
        }

        hix2_kir::wave_sum4_f32(dot[0], dot[1], dot[2], dot[3]);

        float w[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float rescale[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            if (hi < n_qh_loc) {
                const float sc = dot[hi] * args.scale;
                const float nm = (sc > max_l[hi]) ? sc : max_l[hi];
                const float rs = (max_l[hi] > -1.0e20f) ? expf(max_l[hi] - nm) : 0.0f;
                const float wt = expf(sc - nm);
                sum_exp[hi] = sum_exp[hi] * rs + wt;
                max_l[hi] = nm;
                rescale[hi] = rs;
                w[hi] = wt;
            }
        }

        if (!INT8_KV) {
            const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(
                v_blk_va + static_cast<uint64_t>(off) * 512ull)[lane];
            float vf[8];
            hix2_kir::unpack_h2_word(v4.x, vf[0], vf[1]);
            hix2_kir::unpack_h2_word(v4.y, vf[2], vf[3]);
            hix2_kir::unpack_h2_word(v4.z, vf[4], vf[5]);
            hix2_kir::unpack_h2_word(v4.w, vf[6], vf[7]);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    const float rs = rescale[hi];
                    const float wt = w[hi];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rs + wt * vf[i];
                }
            }
        } else {
            const uint2 vw2 = reinterpret_cast<G_CPTR(uint2)>(
                v_blk_va + static_cast<uint64_t>(off) * 256ull)[lane];
            const float v_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                v_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            float vf[8];
            vf[0] = static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu));
            vf[1] = static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu));
            vf[2] = static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu));
            vf[3] = static_cast<float>(static_cast<int8_t>(vw2.x >> 24));
            vf[4] = static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu));
            vf[5] = static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu));
            vf[6] = static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu));
            vf[7] = static_cast<float>(static_cast<int8_t>(vw2.y >> 24));
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    const float rs = rescale[hi];
                    const float wv = w[hi] * v_sc;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rs + wv * vf[i];
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        if (hi < n_qh_loc) {
            const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
            const float inv_s = (sum_exp[hi] > 0.0f) ? (1.0f / sum_exp[hi]) : 0.0f;
            G_PTR(float) p_out = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u + lane * 8u;
            *reinterpret_cast<G_PTR(float4)>(p_out + 0u) = make_float4(
                acc[hi][0] * inv_s, acc[hi][1] * inv_s, acc[hi][2] * inv_s, acc[hi][3] * inv_s);
            *reinterpret_cast<G_PTR(float4)>(p_out + 4u) = make_float4(
                acc[hi][4] * inv_s, acc[hi][5] * inv_s, acc[hi][6] * inv_s, acc[hi][7] * inv_s);
            if (lane == 0u) {
                lse_out[lse_idx] = (sum_exp[hi] > 0.0f) ? (max_l[hi] + logf(sum_exp[hi])) : -1.0e30f;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_dsa_mqa_decode_4h_f16(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_4h_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_dsa_mqa_decode_4h_i8(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_4h_impl<true>(args);
}

// ---------------------------------------------------------------------------
// Fused wide-residual [write +] read + RMSNorm + FITQ2 blk128 FWHT quant
// ---------------------------------------------------------------------------
// Collapses wide_write_v4 + wide_read_rmsnorm + fitq2_quant_a8_blk128 (up to 3
// launches + 2 drains + S*H stream re-read + H DRAM round-trip) into 1 CTA/token.
// Bit-exact with the unfused sequence: updates streams in FP32 -> packs FP16 ->
// unpacks exact rounded FP16 into read+norm -> packs FP16 (optional out_f16) ->
// unpacks -> sign -> FWHT128 -> kir_quantize_blk128_wave32.
template <bool DoWrite>
__device__ __forceinline__ void m5_wide_wr_rmsnorm_fitq2_quant_impl(
    const Hix2Mistral5WideWriteReadNormFitq2QuantArgs& args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t tiles = H >> 7;
    if (t >= args.m_tokens || tiles == 0u || tiles > 24u || (H & 127u) != 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = static_cast<uint32_t>(tid) >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
    const uint32_t S = args.num_streams;
    if (S > 8u) return;

    __shared__ float s_rw[8];
    __shared__ float s_rfac[8];
    __shared__ float s_wfac[8];
    __shared__ float s_red[8];

    if (static_cast<uint32_t>(tid) < S) {
        s_rw[tid] = m5_sigmoid_f32(reinterpret_cast<G_CPTR(float)>(args.read_logit_va)[tid]);
        if constexpr (DoWrite) {
            const float rl = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va)[tid];
            const float wl = reinterpret_cast<G_CPTR(float)>(args.write_logit_va)[tid];
            s_rfac[tid] = 1.0f - args.max_forget * m5_sigmoid_f32(-rl);
            s_wfac[tid] = 2.0f * m5_sigmoid_f32(wl);
        }
    }
    hix2_kir::kir_lds_barrier();

    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H;
    G_CPTR(uint16_t) y0_row = DoWrite ? (reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va) + static_cast<uint64_t>(t) * H) : nullptr;
    G_CPTR(uint16_t) y1_row = (DoWrite && args.y1_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va) + static_cast<uint64_t>(t) * H)
        : nullptr;
    G_CPTR(uint16_t) nw = (args.norm_w_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) : nullptr;
    G_CPTR(uint32_t) sig = (args.sign_in_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va) : nullptr;
    G_PTR(uint16_t) out_f16 = (args.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H)
        : nullptr;
    const bool do_quant = (args.out_i8_va != 0ull);
    const uint32_t k_blk = tiles;
    G_PTR(uint32_t) out_w = do_quant
        ? (reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) + static_cast<uint64_t>(t) * (H >> 2))
        : nullptr;
    G_PTR(float) out_sc_row = do_quant
        ? (reinterpret_cast<G_PTR(float)>(args.out_sc_va) + static_cast<uint64_t>(t) * k_blk)
        : nullptr;
    G_PTR(int32_t) out_sum_row = do_quant
        ? (reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) + static_cast<uint64_t>(t) * k_blk)
        : nullptr;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;

    auto read_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (DoWrite) {
            const uint2 yv0 = *reinterpret_cast<G_CPTR(uint2)>(y0_row + base_c);
            hix2_kir::unpack_h2_word(yv0.x, y[0], y[1]);
            hix2_kir::unpack_h2_word(yv0.y, y[2], y[3]);
            if (y1_row != nullptr) {
                const uint2 yv1 = *reinterpret_cast<G_CPTR(uint2)>(y1_row + base_c);
                float b0, b1, b2, b3;
                hix2_kir::unpack_h2_word(yv1.x, b0, b1);
                hix2_kir::unpack_h2_word(yv1.y, b2, b3);
                y[0] += b0; y[1] += b1; y[2] += b2; y[3] += b3;
            }
        }
        for (uint32_t s = 0u; s < S; ++s) {
            const float sw = s_rw[s];
            G_PTR(uint2) st_p = reinterpret_cast<G_PTR(uint2)>(st_row + static_cast<uint64_t>(s) * H + base_c);
            uint2 v2 = *st_p;
            float a0, a1, a2, a3;
            hix2_kir::unpack_h2_word(v2.x, a0, a1);
            hix2_kir::unpack_h2_word(v2.y, a2, a3);
            if constexpr (DoWrite) {
                const float rf = s_rfac[s];
                const float wf = s_wfac[s];
                const uint32_t p0 = hix2_kir::pack_h2_bits_rn(rf * a0 + wf * y[0], rf * a1 + wf * y[1]);
                const uint32_t p1 = hix2_kir::pack_h2_bits_rn(rf * a2 + wf * y[2], rf * a3 + wf * y[3]);
                *st_p = make_uint2(p0, p1);
                hix2_kir::unpack_h2_word(p0, a0, a1);
                hix2_kir::unpack_h2_word(p1, a2, a3);
            }
            dst[0] += sw * a0; dst[1] += sw * a1; dst[2] += sw * a2; dst[3] += sw * a3;
        }
        sq += dst[0] * dst[0] + dst[1] * dst[1] + dst[2] * dst[2] + dst[3] * dst[3];
    };
    read_slot(wave, r0);
    if (tiles > 8u) read_slot(wave + 8u, r1);
    if (tiles > 16u) read_slot(wave + 16u, r2);

    const float tot_sq = hix2_kir::block_sum_f32<256>(sq, tid, s_red);
    const float inv_rms = (nw != nullptr) ? rsqrtf(tot_sq / static_cast<float>(H) + args.eps) : 1.0f;

    auto finish_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        if (nw != nullptr) {
            const uint2 wv = *reinterpret_cast<G_CPTR(uint2)>(nw + base_c);
            float w0, w1, w2, w3;
            hix2_kir::unpack_h2_word(wv.x, w0, w1);
            hix2_kir::unpack_h2_word(wv.y, w2, w3);
            dst[0] = (dst[0] * inv_rms) * w0;
            dst[1] = (dst[1] * inv_rms) * w1;
            dst[2] = (dst[2] * inv_rms) * w2;
            dst[3] = (dst[3] * inv_rms) * w3;
        }
        const uint32_t h0 = hix2_kir::pack_h2_bits_rn(dst[0], dst[1]);
        const uint32_t h1 = hix2_kir::pack_h2_bits_rn(dst[2], dst[3]);
        if (out_f16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(out_f16 + base_c) = make_uint2(h0, h1);
        }
        if (!do_quant) return;
        hix2_kir::unpack_h2_word(h0, dst[0], dst[1]);
        hix2_kir::unpack_h2_word(h1, dst[2], dst[3]);
        if (sig != nullptr) {
            const uint32_t sw = sig[base_c >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) dst[i] = hix2_apply_sign_word(dst[i], sw, base_c + i);
        }
        if (args.rot_in > 1u) {
            hix2_fwht_block_wave32_regs(dst, lane, args.rot_in);
        }
        hix2_kir::kir_quantize_blk128_wave32(dst, out_w, out_sc_row, out_sum_row, t_idx, base_c, H, lane);
    };
    finish_slot(wave, r0);
    if (tiles > 8u) finish_slot(wave + 8u, r1);
    if (tiles > 16u) finish_slot(wave + 16u, r2);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_read_rmsnorm_fitq2_quant_i8(Hix2Mistral5WideWriteReadNormFitq2QuantArgs args) {
    m5_wide_wr_rmsnorm_fitq2_quant_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_read_rmsnorm_fitq2_quant_i8(Hix2Mistral5WideWriteReadNormFitq2QuantArgs args) {
    m5_wide_wr_rmsnorm_fitq2_quant_impl<true>(args);
}
