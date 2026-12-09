#include "hix2_common.h"
#include "hix2_qwen4_abi.h"

namespace {

__device__ __forceinline__ float mtp_silu_f32(float x) {
    return x / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

}  // namespace

// Full-dimension GemmaRMSNorm: y = (x / rms(x)) * (1 + w) over `dim` elements per token.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_gemma_rmsnorm_f16(Hix2Qwen4MtpGemmaNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.dim == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = args.dim;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * dim;
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.weight_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * dim;

    const bool vec_ok = ((dim & 7u) == 0u) &&
        (((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(w_ptr) | reinterpret_cast<uint64_t>(out_row)) & 15ull) == 0ull);

    float ss = 0.0f;
    if (vec_ok) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        const uint32_t nv4 = dim >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float a, b;
                hix2_unpack_h2_word(xw[p], a, b);
                ss += a * a + b * b;
            }
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = hix2_h_bits2f(x_row[i]);
            ss += x * x;
        }
    }

    const float w_ss = hix2_wave_sum_f32(ss);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wave] = w_ss;
    __syncthreads();

    float tot_ss = (tid < 8u) ? s_red[tid] : 0.0f;
    if (wave == 0u) {
        tot_ss = hix2_wave_sum_f32(tot_ss);
        if (lane == 0u) s_red[0] = rsqrtf(tot_ss / static_cast<float>(dim) + args.eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    if (vec_ok) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_ptr);
        G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_row);
        const uint32_t nv4 = dim >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            uint32_t ow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[p], x0, x1);
                hix2_unpack_h2_word(ww[p], w0, w1);
                ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
            }
            o4[i] = uint4{ ow[0], ow[1], ow[2], ow[3] };
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = hix2_h_bits2f(x_row[i]);
            const float w = hix2_h_bits2f(w_ptr[i]);
            out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
        }
    }
}

// Combines fc_hidden([m_tokens, hc_count, H]) + broadcast(fc_embedding([m_tokens, H])).
// Grid: ((m_tokens * hc_count * H / 8 + 255) / 256, 1, 1) when aligned, else elementwise, Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_broadcast_add_f16(Hix2Qwen4MtpBroadcastAddArgs args) {
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    if (H == 0u || HC == 0u || args.m_tokens == 0u) return;
    const uint64_t total = static_cast<uint64_t>(args.m_tokens) * HC * H;

    G_CPTR(uint16_t) hp = reinterpret_cast<G_CPTR(uint16_t)>(args.hidden_proj_va);
    G_CPTR(uint16_t) ep = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_proj_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const bool vec_ok = ((H & 7u) == 0u) &&
        (((args.hidden_proj_va | args.embed_proj_va | args.out_va) & 15ull) == 0ull);
    if (vec_ok) {
        const uint64_t total_v4 = total >> 3;
        if (gid >= total_v4) return;
        const uint32_t hv4 = H >> 3;
        const uint64_t stream_v4 = static_cast<uint64_t>(HC) * hv4;
        const uint64_t t = gid / stream_v4;
        const uint32_t rem = static_cast<uint32_t>(gid - t * stream_v4);
        const uint32_t col_v4 = rem % hv4;
        const uint4 hv = reinterpret_cast<G_CPTR(uint4)>(hp)[gid];
        const uint4 ev = reinterpret_cast<G_CPTR(uint4)>(ep)[t * hv4 + col_v4];
        const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
        const uint32_t ew[4] = { ev.x, ev.y, ev.z, ev.w };
        uint32_t ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a0, a1, b0, b1;
            hix2_unpack_h2_word(hw[p], a0, a1);
            hix2_unpack_h2_word(ew[p], b0, b1);
            ow[p] = hix2_pack_h2_bits(a0 + b0, a1 + b1);
        }
        reinterpret_cast<G_PTR(uint4)>(out)[gid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        return;
    }

    if (gid >= total) return;
    const uint64_t stream_stride = static_cast<uint64_t>(HC) * H;
    const uint64_t t = gid / stream_stride;
    const uint32_t col = static_cast<uint32_t>(gid % H);
    out[gid] = hix2_f2h_bits(hix2_h_bits2f(hp[gid]) + hix2_h_bits2f(ep[t * H + col]));
}

// Elementwise FP16 SwiGLU: out[i] = silu(gate[i]) * up[i].
// Grid: ((n_elems / 4 + 255) / 256, 1, 1) when aligned, else elementwise, Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_swiglu_f16(Hix2Qwen4MtpSwigluArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint16_t) g_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va);
    G_CPTR(uint16_t) u_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.up_va);
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const bool vec_ok = ((args.n_elems & 3u) == 0u) &&
        (((args.gate_va | args.up_va | args.out_va) & 7ull) == 0ull);
    if (vec_ok) {
        const uint32_t n_v2 = args.n_elems >> 2;
        if (idx >= n_v2) return;
        const uint2 gv = reinterpret_cast<G_CPTR(uint2)>(g_ptr)[idx];
        const uint2 uv = reinterpret_cast<G_CPTR(uint2)>(u_ptr)[idx];
        float g0, g1, u0, u1;
        hix2_unpack_h2_word(gv.x, g0, g1);
        hix2_unpack_h2_word(uv.x, u0, u1);
        const uint32_t o0 = hix2_pack_h2_bits(mtp_silu_f32(g0) * u0, mtp_silu_f32(g1) * u1);
        hix2_unpack_h2_word(gv.y, g0, g1);
        hix2_unpack_h2_word(uv.y, u0, u1);
        const uint32_t o1 = hix2_pack_h2_bits(mtp_silu_f32(g0) * u0, mtp_silu_f32(g1) * u1);
        reinterpret_cast<G_PTR(uint2)>(out_ptr)[idx] = make_uint2(o0, o1);
        return;
    }

    if (idx >= args.n_elems) return;
    const float g = hix2_h_bits2f(g_ptr[idx]);
    const float u = hix2_h_bits2f(u_ptr[idx]);
    out_ptr[idx] = hix2_f2h_bits(mtp_silu_f32(g) * u);
}

// Wave32 FP16 MoE gate+up+SwiGLU for MTP layer-0 BF16->FP16 experts.
// w13 layout: [num_experts, 2 * inter_size, hidden_size] FP16.
// Grid: ((inter_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_gate_up_swiglu_f16(Hix2Qwen4MtpMoeGateUpArgs args) {
    const uint32_t pair = static_cast<uint32_t>(blockIdx.y);
    const uint32_t total_pairs = args.m_tokens * args.top_k;
    if (pair >= total_pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    if (row >= args.inter_size) return;

    const uint32_t tok = pair / args.top_k;
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    const uint32_t eid = rids[pair];

    const uint64_t H = args.hidden_size;
    const uint64_t inter = args.inter_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(tok) * H;
    const uint64_t exp_base = static_cast<uint64_t>(eid) * (2ull * inter) * H;
    G_CPTR(uint16_t) wg_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w13_va) + exp_base + static_cast<uint64_t>(row) * H;
    G_CPTR(uint16_t) wu_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w13_va) + exp_base + static_cast<uint64_t>(inter + row) * H;
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if ((args.hidden_size & 7u) == 0u &&
        ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(wg_row) | reinterpret_cast<uint64_t>(wu_row)) & 15ull) == 0ull) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(wg_row);
        G_CPTR(uint4) wu4 = reinterpret_cast<G_CPTR(uint4)>(wu_row);
        const uint32_t nv4 = args.hidden_size >> 3;
        for (uint32_t k = lane; k < nv4; k += 32u) {
            const uint4 xv = x4[k];
            const uint4 gv = hix2_load_uint4_slc(wg4 + k, 1u);
            const uint4 uv = hix2_load_uint4_slc(wu4 + k, 1u);
            acc_g = hix2_dot2_u32(xv.x, gv.x, acc_g);
            acc_g = hix2_dot2_u32(xv.y, gv.y, acc_g);
            acc_g = hix2_dot2_u32(xv.z, gv.z, acc_g);
            acc_g = hix2_dot2_u32(xv.w, gv.w, acc_g);
            acc_u = hix2_dot2_u32(xv.x, uv.x, acc_u);
            acc_u = hix2_dot2_u32(xv.y, uv.y, acc_u);
            acc_u = hix2_dot2_u32(xv.z, uv.z, acc_u);
            acc_u = hix2_dot2_u32(xv.w, uv.w, acc_u);
        }
    } else {
        for (uint32_t k = lane; k < args.hidden_size; k += 32u) {
            const float xv = hix2_h_bits2f(x_row[k]);
            acc_g += xv * hix2_h_bits2f(wg_row[k]);
            acc_u += xv * hix2_h_bits2f(wu_row[k]);
        }
    }

    hix2_wave_sum2_f32(acc_g, acc_u);
    if (lane == 0u) {
        out_ptr[static_cast<uint64_t>(pair) * inter + row] = hix2_f2h_bits(mtp_silu_f32(acc_g) * acc_u);
    }
}

// Wave32 FP16 MoE down projection for MTP layer-0 BF16->FP16 experts.
// w2 layout: [num_experts, hidden_size, inter_size] FP16.
// Grid: ((hidden_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_down_f16(Hix2Qwen4MtpMoeDownArgs args) {
    const uint32_t pair = static_cast<uint32_t>(blockIdx.y);
    const uint32_t total_pairs = args.m_tokens * args.top_k;
    if (pair >= total_pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    if (row >= args.hidden_size) return;

    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    const uint32_t eid = rids[pair];

    const uint64_t H = args.hidden_size;
    const uint64_t inter = args.inter_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(pair) * inter;
    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w2_va) +
        (static_cast<uint64_t>(eid) * H + row) * inter;
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    float acc = 0.0f;
    if ((args.inter_size & 7u) == 0u &&
        ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(w_row)) & 15ull) == 0ull) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_row);
        const uint32_t nv4 = args.inter_size >> 3;
        for (uint32_t k = lane; k < nv4; k += 32u) {
            const uint4 xv = x4[k];
            const uint4 wv = hix2_load_uint4_slc(w4 + k, 1u);
            acc = hix2_dot2_u32(xv.x, wv.x, acc);
            acc = hix2_dot2_u32(xv.y, wv.y, acc);
            acc = hix2_dot2_u32(xv.z, wv.z, acc);
            acc = hix2_dot2_u32(xv.w, wv.w, acc);
        }
    } else {
        for (uint32_t k = lane; k < args.inter_size; k += 32u) {
            acc += hix2_h_bits2f(x_row[k]) * hix2_h_bits2f(w_row[k]);
        }
    }

    acc = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        out_ptr[static_cast<uint64_t>(pair) * H + row] = hix2_f2h_bits(acc);
    }
}
