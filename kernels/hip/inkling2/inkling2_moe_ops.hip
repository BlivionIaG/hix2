#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "common/hix2_hi2_v7_abi.h"
#include "hix2_kir_moe_router.h"

static constexpr int kWave = 32;
static constexpr int kRouterThreads = 128;
static constexpr int kRouterWaves = kRouterThreads / kWave;
static constexpr int kSwiGluThreads = 256;

#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define wave_sum hix2_wave_sum_f32

extern "C" __global__ __launch_bounds__(kRouterThreads)
void hix2_moe_router_topk8_f32(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w_router,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float route_scale,
    uint32_t pad) {
    (void)pad;
    __shared__ __attribute__((aligned(16))) uint16_t lds_x[4096];
    __shared__ float lds_scores[256];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens || num_experts == 0u || num_experts > 256u || top_k == 0u || top_k > num_experts) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kWave - 1u);
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x)) + static_cast<uint64_t>(t) * hidden_size;

    if (hidden_size <= 4096u) {
        if ((hidden_size & 7u) == 0u && (reinterpret_cast<uint64_t>(x_row) & 15ull) == 0ull) {
            const uint32_t h8 = hidden_size >> 3;
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
            uint4* lx4 = reinterpret_cast<uint4*>(lds_x);
            for (uint32_t i = tid; i < h8; i += kRouterThreads) {
                lx4[i] = x4[i];
            }
        } else {
            for (uint32_t h = tid; h < hidden_size; h += kRouterThreads) {
                lds_x[h] = x_row[h];
            }
        }
        __syncthreads();
        hix2_kir_moe_router::sigmoid_router_scores_wave<true>(
            lds_x, reinterpret_cast<uint64_t>(w_router), lds_scores,
            hidden_size, num_experts, wave, kRouterWaves, lane);
    } else {
        hix2_kir_moe_router::sigmoid_router_scores_wave<false>(
            x_row, reinterpret_cast<uint64_t>(w_router), lds_scores,
            hidden_size, num_experts, wave, kRouterWaves, lane);
    }
    __syncthreads();

    if (wave == 0u) {
        G_CPTR(float) bias_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(bias));
        const uint64_t out_off = static_cast<uint64_t>(t) * top_k;
        G_PTR(uint32_t) out_ids_g = reinterpret_cast<G_PTR(uint32_t)>(reinterpret_cast<uint64_t>(out_ids)) + out_off;
        G_PTR(float) out_wts_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_weights)) + out_off;
        hix2_kir_moe_router::topk_select_reg_wave32<true, true>(
            lds_scores, bias_g, out_ids_g, out_wts_g, num_experts, top_k, lane, 0u, route_scale);
    }
}

extern "C" __global__ __launch_bounds__(kSwiGluThreads)
void hix2_softcapped_swiglu_f16(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    uint32_t n_rows,
    uint32_t inter_size,
    float gate_cap,
    float up_cap) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kSwiGluThreads + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(n_rows) * inter_size;
    if (idx >= total) {
        return;
    }
    const uint64_t row = idx / inter_size;
    const uint64_t col = idx - row * inter_size;
    G_CPTR(uint16_t) gu_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_up));
    G_PTR(uint16_t) out_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out));
    const float g = h_bits2f(gu_g[row * (2u * inter_size) + col]);
    const float u = h_bits2f(gu_g[row * (2u * inter_size) + inter_size + col]);
    const float y = (tanhf(g / gate_cap) * gate_cap) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / up_cap) * up_cap);
    out_g[idx] = f2h_bits(y);
}

// Fused Inkling-2 softcapped SwiGLU + optional inv_col_scale + Rademacher + FWHT-128 + INT8 quant.
// Eliminates the intermediate [pairs, inter] FP16 DRAM round-trip and 1 launch+barrier per MoE visit.
// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Supports inter_size % 128 == 0, inter_size <= 4096.
extern "C" __global__ __launch_bounds__(256)
void hix2_softcapped_swiglu_fwht_i8(
    const uint16_t* __restrict__ gate_up,
    const Hix2Hi2V7MoeExpertEntry* __restrict__ expert_tbl,
    const uint32_t* __restrict__ router_ids,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    uint32_t n_rows,
    uint32_t inter_size,
    uint32_t expert_mod,
    float gate_cap,
    float up_cap,
    uint32_t pad0) {
    (void)pad0;
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= n_rows || expert_mod == 0u || inter_size == 0u || (inter_size & 127u) != 0u || inter_size > 4096u) {
        return;
    }
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(router_ids));
    const uint32_t raw_eid = hix2_readfirst_u32(rids[pid]);
    if (raw_eid == HIX2_MOE_SKIP_EID) return;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(reinterpret_cast<uint64_t>(expert_tbl))[raw_eid % expert_mod];
    const uint64_t desc_va =
        static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(entry->desc_va))) |
        (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(entry->desc_va >> 32))) << 32);
    if (desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(desc_va);
    const uint32_t col_seed = hix2_readfirst_u32(desc->col_seed);
    const uint32_t col_off = hix2_readfirst_u32(static_cast<uint32_t>(entry->pad0));
    const uint64_t ics_va =
        static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(entry->inv_col_scale_va))) |
        (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(entry->inv_col_scale_va >> 32))) << 32);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(ics_va);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = inter_size >> 7;
    const float inv_gcap = 1.0f / gate_cap;
    const float inv_ucap = 1.0f / up_cap;

    G_CPTR(uint16_t) gu_row =
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_up)) + static_cast<uint64_t>(pid) * (2u * inter_size);
    G_PTR(int8_t) out_row =
        reinterpret_cast<G_PTR(int8_t)>(reinterpret_cast<uint64_t>(out_i8)) + static_cast<uint64_t>(pid) * inter_size;

    float regs[4][4];
    float am = 0.0f;
    #pragma unroll
    for (uint32_t slot = 0u; slot < 4u; ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < tiles) {
            const uint32_t bc = t * 128u + lane * 4u;
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gu_row + bc);
            const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(gu_row + inter_size + bc);
            float g[4], u[4];
            hix2_kir::unpack_h2_word(gv.x, g[0], g[1]);
            hix2_kir::unpack_h2_word(gv.y, g[2], g[3]);
            hix2_kir::unpack_h2_word(uv.x, u[0], u[1]);
            hix2_kir::unpack_h2_word(uv.y, u[2], u[3]);
            float ic[4];
            if (ics != nullptr) {
                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(ics + bc);
                hix2_kir::unpack_h2_word(iv.x, ic[0], ic[1]);
                hix2_kir::unpack_h2_word(iv.y, ic[2], ic[3]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gg = g[i];
                const float uu = u[i];
                float y = (tanhf(gg * inv_gcap) * gate_cap) * (1.0f / (1.0f + expf(-gg))) * (tanhf(uu * inv_ucap) * up_cap);
                y = h_bits2f(f2h_bits(y));
                if (ics != nullptr) y *= ic[i];
                regs[slot][i] = hix2_xor_sign(y, hix2_pw_sbit(col_seed, col_off + bc + static_cast<uint32_t>(i)));
            }
            hix2_fwht128_wave32_regs(regs[slot], lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
        }
    }

    __shared__ float s_am[8];
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    hix2_kir::kir_lds_barrier();
    float tok_am = s_am[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) tok_am = fmaxf(tok_am, s_am[w]);
    const float inv = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;

    #pragma unroll
    for (uint32_t slot = 0u; slot < 4u; ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < tiles) {
            const uint32_t bc = t * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(out_row + bc) =
                hix2_pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
        }
    }
    if (tid == 0u) {
        reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_sc))[pid] = tok_am * (1.0f / 127.0f);
    }
}

// Groups router_ids[m_batch * top_k] into Hix2MoeUniqueGroup chunks (max 8 pairs per group)
// for hix2_fitq2_<code>_gemv_a8_grouped[_m4]. Routed through hix2-kir (zero atomics, deterministic order).
extern "C" __global__ __launch_bounds__(256)
void hix2_build_moe_unique_groups(
    const uint32_t* __restrict__ router_ids,
    Hix2MoeUniqueGroup* __restrict__ groups_out,
    uint32_t* __restrict__ num_uniq_out,
    uint32_t m_batch,
    uint32_t top_k,
    uint32_t expert_mod,
    uint32_t max_groups) {
    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kWaves = kThreads / hix2_kir::kTargetArch.wave_size;
    __shared__ uint32_t lds_rids[kThreads];
    __shared__ uint32_t lds_wave_totals[kWaves];

    hix2_kir_moe_router::build_moe_unique_groups_cta<kThreads>(
        static_cast<uint32_t>(threadIdx.x),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(router_ids)),
        reinterpret_cast<G_PTR(Hix2MoeUniqueGroup)>(reinterpret_cast<uint64_t>(groups_out)),
        reinterpret_cast<G_PTR(uint32_t)>(reinterpret_cast<uint64_t>(num_uniq_out)),
        m_batch,
        top_k,
        expert_mod,
        max_groups,
        lds_rids,
        lds_wave_totals);
}
