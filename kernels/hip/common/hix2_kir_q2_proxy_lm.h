#pragma once
// HIX2-KIR Wave32 Draft-Only 2-Bit Proxy Shadow LM Head + Exact Shortlist Re-Evaluation.
//
// Strictly address_space(1) global pointers (zero flat_*), zero movrel, zero raw arch
// #ifdefs, zero scratch, Wave32 kir_dot4_i8, and DPP/permlanex16 reductions.
//
// Packing (2.0x smaller than Q4 shadow lm_head; 32B weights + 2B fp16 scale per 128 elems):
//   Each uint32_t word w holds 16 weights as 2-bit unsigned codes c in {0,1,2,3}
//   mapping to symmetric signed levels {-3,-1,+1,+3} = 2*c - 3:
//     p=0: (w >> 0) & 0x03030303u -> elements [0, 4, 8, 12]
//     p=1: (w >> 2) & 0x03030303u -> elements [1, 5, 9, 13]
//     p=2: (w >> 4) & 0x03030303u -> elements [2, 6, 10, 14]
//     p=3: (w >> 6) & 0x03030303u -> elements [3, 7, 11, 15]
//   Exact dot identity: sum((2*c - 3) * x) = 2 * sum(c * x) - 3 * sum_x_grp (zero byte borrow!).

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "../quant/hix2_hi2_v5.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "../../../abi/common/hix2_quant_abi.h"

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "hix2_kir_q2_proxy_lm.h requires Wave32 targets");

// Sum 4 signed int8 lanes packed inside u32 using kir_dot4_i8 against 0x01010101u.
__device__ __forceinline__ int32_t q2_sum_i8x4(uint32_t x_u32) {
    return kir_dot4_i8(0x01010101u, x_u32, 0);
}

// Insert (val, idx) into descending top-K buffer (ties broken by smaller idx).
// Compile-time unrolled ripple-swap avoids dynamic VGPR array indexing (movrel=0).
template <uint32_t KMax>
__device__ __forceinline__ void q2_topk_insert(float (&tv)[KMax], uint32_t (&ti)[KMax], uint32_t k, float val, uint32_t idx) {
    bool shift = false;
    #pragma unroll
    for (uint32_t p = 0u; p < KMax; ++p) {
        if (p < k) {
            const float cur_v = tv[p];
            const uint32_t cur_i = ti[p];
            const bool better = (val > cur_v) || (val == cur_v && idx < cur_i);
            const bool do_swap = shift || better;
            tv[p] = do_swap ? val : cur_v;
            ti[p] = do_swap ? idx : cur_i;
            val = do_swap ? cur_v : val;
            idx = do_swap ? cur_i : idx;
            shift = do_swap;
        }
    }
}

template <bool H8K>
__device__ __forceinline__ void q2_proxy_lm_score_part_impl(const Hix2Q2ProxyLmScoreArgs& args) {
    constexpr uint32_t kMaxH = H8K ? 8192u : 4096u;
    constexpr uint32_t kMaxGrp = kMaxH >> 7;
    constexpr uint32_t kSmemU32 = kMaxH >> 2;
    constexpr uint32_t kMaxK = 8u;

    const uint32_t H = args.hidden_size;
    const uint32_t k_per = (args.k_per == 0u) ? 4u : ((args.k_per > kMaxK) ? kMaxK : args.k_per);
    if (H == 0u || H > kMaxH || (H & 127u) != 0u || args.vocab_local == 0u) return;

    __shared__ uint32_t s_x_u32[kSmemU32];
    __shared__ int32_t s_x_sum[kMaxGrp];
    __shared__ float s_am[8];
    __shared__ float s_val[8 * kMaxK];
    __shared__ uint32_t s_idx[8 * kMaxK];

    const uint32_t cta = static_cast<uint32_t>(blockIdx.x);
    const uint32_t grid_x = static_cast<uint32_t>(gridDim.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t n_groups = H >> 7;
    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);

    auto load_tile = [&](uint32_t t, float (&r)[4]) {
        const uint32_t base_c = t * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base_c);
        hix2_unpack_h2_word(xv.x, r[0], r[1]);
        hix2_unpack_h2_word(xv.y, r[2], r[3]);
        if (args.rot_in == 128u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                r[i] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + static_cast<uint32_t>(i));
            }
            hix2_fwht128_wave32_regs(r, lane);
        }
    };

    // 1. Optional Rademacher + FWHT-128 + per-token sym INT8 quant into s_x_u32 + group sums into s_x_sum.
    float am = 0.0f;
    float regs[4][4];
    for (uint32_t slot = 0u; slot < (H8K ? 8u : 4u); ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < n_groups) {
            if constexpr (H8K) {
                float r[4];
                load_tile(t, r);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(r[i]));
            } else {
                load_tile(t, regs[slot]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
            }
        }
    }
    am = wave_max_f32<true>(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    const float x_sc = tok_am * (1.0f / 127.0f);

    for (uint32_t slot = 0u; slot < (H8K ? 8u : 4u); ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < n_groups) {
            uint32_t px;
            if constexpr (H8K) {
                float r[4];
                load_tile(t, r);
                px = hix2_pack_i8x4_from_f(r[0], r[1], r[2], r[3], inv);
            } else {
                px = hix2_pack_i8x4_from_f(
                    regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
            }
            // Store transposed across each 4-lane (16-elem) block so Phase 2 matches
            // (c0=[0,4,8,12], c1=[1,5,9,13], c2=[2,6,10,14], c3=[3,7,11,15]) with zero shuffles.
            const uint32_t blk_b = (t * 32u + (lane & ~3u)) * 4u + (lane & 3u);
            uint8_t* sx_b = reinterpret_cast<uint8_t*>(s_x_u32);
            sx_b[blk_b + 0u] = static_cast<uint8_t>(px & 0xFFu);
            sx_b[blk_b + 4u] = static_cast<uint8_t>((px >> 8) & 0xFFu);
            sx_b[blk_b + 8u] = static_cast<uint8_t>((px >> 16) & 0xFFu);
            sx_b[blk_b + 12u] = static_cast<uint8_t>((px >> 24) & 0xFFu);
            const int32_t gsum = wave_sum_i32<true>(q2_sum_i8x4(px));
            if (lane == 0u) s_x_sum[t] = gsum;
        }
    }
    __syncthreads();

    // 2. 2-bit proxy GEMV via kir_dot4_i8 + per-wave top-K shortlist.
    const uint32_t k_words = H >> 4; // 16 weights per uint32_t
    G_CPTR(uint32_t) w_base = reinterpret_cast<G_CPTR(uint32_t)>(args.w_q2_va);
    G_CPTR(uint16_t) sc_base = reinterpret_cast<G_CPTR(uint16_t)>(args.w_scale_va);

    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = grid_x * 8u;
    float top_v[kMaxK];
    uint32_t top_i[kMaxK];
    #pragma unroll
    for (uint32_t j = 0u; j < kMaxK; ++j) {
        top_v[j] = -1.0e30f;
        top_i[j] = 0xFFFFFFFFu;
    }

    for (uint32_t row = global_wave; row < args.vocab_local; row += total_waves) {
        G_CPTR(uint32_t) w_row = w_base + static_cast<uint64_t>(row) * k_words;
        G_CPTR(uint16_t) sc_row = sc_base + static_cast<uint64_t>(row) * n_groups;
        const uint32_t sc_lo = (lane < n_groups) ? static_cast<uint32_t>(sc_row[lane]) : 0u;
        const uint32_t sc_hi = (H8K && (lane + 32u) < n_groups) ? static_cast<uint32_t>(sc_row[lane + 32u]) : 0u;
        auto shfl_scale = [&](uint32_t grp) -> float {
            const int src_lane = static_cast<int>(grp & 31u);
            const uint32_t lo_b = static_cast<uint32_t>(__shfl(static_cast<int>(sc_lo), src_lane, 32));
            const uint32_t hi_b = H8K ? static_cast<uint32_t>(__shfl(static_cast<int>(sc_hi), src_lane, 32)) : 0u;
            const uint16_t g_bits = static_cast<uint16_t>((H8K && grp >= 32u) ? hi_b : lo_b);
            return f16_bits_to_f32(g_bits);
        };

        const uint32_t k_u4 = H >> 6; // 64 weights (4 uint32_t words, half a 128-group) per uint4
        G_CPTR(kir_u32x4) w_row4 = reinterpret_cast<G_CPTR(kir_u32x4)>(w_base + static_cast<uint64_t>(row) * k_words);
        float row_acc = 0.0f;
        for (uint32_t ku4_base = 0u; ku4_base < k_u4; ku4_base += 32u) {
            const uint32_t ku4 = ku4_base + lane;
            const bool active = (ku4 < k_u4);
            const uint32_t grp = active ? (ku4 >> 1) : 0u;
            // Keep __shfl outside divergent branch so full Wave32 EXEC is active.
            const float g_sc = shfl_scale(grp);
            if (active) {
                const kir_u32x4 w4 = kir_load_u32x4_slc(w_row4 + ku4);
                const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
                int32_t g_acc = 0;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t w = words[i];
                    const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_u32[(ku4 * 4u + i) * 4u]);
                    const uint32_t c0 = w & 0x03030303u;
                    const uint32_t c1 = (w >> 2) & 0x03030303u;
                    const uint32_t c2 = (w >> 4) & 0x03030303u;
                    const uint32_t c3 = (w >> 6) & 0x03030303u;
                    g_acc = kir_dot4_i8(c0, xv.x, g_acc);
                    g_acc = kir_dot4_i8(c1, xv.y, g_acc);
                    g_acc = kir_dot4_i8(c2, xv.z, g_acc);
                    g_acc = kir_dot4_i8(c3, xv.w, g_acc);
                }
                const int32_t corr = ((ku4 & 1u) == 0u) ? (-3 * s_x_sum[grp]) : 0;
                row_acc += static_cast<float>(2 * g_acc + corr) * g_sc;
            }
        }
        float logit = wave_sum_f32<true>(row_acc) * x_sc;
        if (isnan(logit)) logit = -1.0e30f;
        if (lane == 0u) {
            q2_topk_insert<kMaxK>(top_v, top_i, k_per, logit, row);
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < kMaxK; ++j) {
            if (j < k_per) {
                s_val[wave * kMaxK + j] = top_v[j];
                s_idx[wave * kMaxK + j] = top_i[j];
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float c_val[kMaxK];
        uint32_t c_idx[kMaxK];
        #pragma unroll
        for (uint32_t j = 0u; j < kMaxK; ++j) {
            c_val[j] = -1.0e30f;
            c_idx[j] = 0xFFFFFFFFu;
        }
        for (uint32_t w = 0u; w < 8u; ++w) {
            for (uint32_t j = 0u; j < k_per; ++j) {
                const uint32_t idx = s_idx[w * kMaxK + j];
                if (idx != 0xFFFFFFFFu) {
                    q2_topk_insert<kMaxK>(c_val, c_idx, k_per, s_val[w * kMaxK + j], idx);
                }
            }
        }
        const uint32_t out_base = cta * k_per;
        #pragma unroll
        for (uint32_t j = 0u; j < kMaxK; ++j) {
            if (j < k_per) {
                reinterpret_cast<G_PTR(float)>(args.part_val_va)[out_base + j] = c_val[j];
                reinterpret_cast<G_PTR(uint32_t)>(args.part_idx_va)[out_base + j] = c_idx[j];
            }
        }
    }
}

// Re-evaluates exact full-precision logits on the shortlist emitted by score_part.
// Each wave computes one candidate row at a time with coalesced fp16/fp32 loads.
__device__ __forceinline__ void q2_proxy_lm_final_exact_impl(const Hix2Q2ProxyLmFinalArgs& args) {
    constexpr uint32_t kMaxCands = 1024u;
    constexpr uint32_t kMaxK = 8u;
    const uint32_t n_cands = (args.num_cands > kMaxCands) ? kMaxCands : args.num_cands;
    const uint32_t H = args.hidden_size;
    if (n_cands == 0u || H == 0u) return;

    __shared__ uint32_t s_cand[kMaxCands];
    __shared__ float s_val[8 * kMaxK];
    __shared__ uint32_t s_idx[8 * kMaxK];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t out_k = (args.out_k == 0u) ? 1u : ((args.out_k > kMaxK) ? kMaxK : args.out_k);

    G_CPTR(uint32_t) part_idx = reinterpret_cast<G_CPTR(uint32_t)>(args.part_idx_va);
    for (uint32_t i = tid; i < n_cands; i += 256u) {
        s_cand[i] = part_idx[i];
    }
    __syncthreads();

    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    float top_v[kMaxK];
    uint32_t top_i[kMaxK];
    #pragma unroll
    for (uint32_t j = 0u; j < kMaxK; ++j) {
        top_v[j] = -1.0e30f;
        top_i[j] = 0xFFFFFFFFu;
    }

    for (uint32_t ci = wave; ci < n_cands; ci += 8u) {
        const uint32_t row = s_cand[ci];
        if (row == 0xFFFFFFFFu) continue;
        bool dup = false;
        for (uint32_t p = 0u; p < ci; ++p) {
            if (s_cand[p] == row) { dup = true; break; }
        }
        if (dup) continue;

        float acc = 0.0f;
        if (args.exact_is_f32 != 0u) {
            G_CPTR(float) w_row = reinterpret_cast<G_CPTR(float)>(args.exact_w_va) + static_cast<uint64_t>(row) * H;
            const uint32_t h_f4 = H >> 2;
            G_CPTR(uint2) x2 = reinterpret_cast<G_CPTR(uint2)>(x_f16);
            G_CPTR(float4) w4 = reinterpret_cast<G_CPTR(float4)>(w_row);
            for (uint32_t u = lane; u < h_f4; u += 32u) {
                const uint2 xv = x2[u];
                const float4 wv = w4[u];
                float x0, x1, x2f, x3;
                hix2_unpack_h2_word(xv.x, x0, x1);
                hix2_unpack_h2_word(xv.y, x2f, x3);
                acc += x0 * wv.x + x1 * wv.y + x2f * wv.z + x3 * wv.w;
            }
            for (uint32_t col = (h_f4 << 2) + lane; col < H; col += 32u) {
                acc += f16_bits_to_f32(x_f16[col]) * w_row[col];
            }
        } else {
            G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(args.exact_w_va) + static_cast<uint64_t>(row) * H;
            const uint32_t h_u4 = H >> 3;
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_row);
            for (uint32_t u = lane; u < h_u4; u += 32u) {
                const uint4 xv = x4[u];
                const uint4 wv = w4[u];
                float x0, x1, y0, y1;
                hix2_unpack_h2_word(xv.x, x0, x1); hix2_unpack_h2_word(wv.x, y0, y1); acc += x0 * y0 + x1 * y1;
                hix2_unpack_h2_word(xv.y, x0, x1); hix2_unpack_h2_word(wv.y, y0, y1); acc += x0 * y0 + x1 * y1;
                hix2_unpack_h2_word(xv.z, x0, x1); hix2_unpack_h2_word(wv.z, y0, y1); acc += x0 * y0 + x1 * y1;
                hix2_unpack_h2_word(xv.w, x0, x1); hix2_unpack_h2_word(wv.w, y0, y1); acc += x0 * y0 + x1 * y1;
            }
            for (uint32_t col = (h_u4 << 3) + lane; col < H; col += 32u) {
                acc += f16_bits_to_f32(x_f16[col]) * f16_bits_to_f32(w_row[col]);
            }
        }
        float logit = wave_sum_f32<true>(acc);
        if (isnan(logit)) logit = -1.0e30f;
        if (lane == 0u) {
            q2_topk_insert<kMaxK>(top_v, top_i, out_k, logit, row);
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < kMaxK; ++j) {
            if (j < out_k) {
                s_val[wave * kMaxK + j] = top_v[j];
                s_idx[wave * kMaxK + j] = top_i[j];
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float c_val[kMaxK];
        uint32_t c_idx[kMaxK];
        #pragma unroll
        for (uint32_t j = 0u; j < kMaxK; ++j) {
            c_val[j] = -1.0e30f;
            c_idx[j] = 0xFFFFFFFFu;
        }
        for (uint32_t w = 0u; w < 8u; ++w) {
            for (uint32_t j = 0u; j < out_k; ++j) {
                const uint32_t idx = s_idx[w * kMaxK + j];
                if (idx != 0xFFFFFFFFu) {
                    q2_topk_insert<kMaxK>(c_val, c_idx, out_k, s_val[w * kMaxK + j], idx);
                }
            }
        }
        *reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va) = c_idx[0];
        if (args.out_val_va != 0ull) {
            *reinterpret_cast<G_PTR(float)>(args.out_val_va) = c_val[0];
        }
        if (args.out_shortlist_val_va != 0ull && args.out_shortlist_idx_va != 0ull) {
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxK; ++j) {
                if (j < out_k) {
                    reinterpret_cast<G_PTR(float)>(args.out_shortlist_val_va)[j] = c_val[j];
                    reinterpret_cast<G_PTR(uint32_t)>(args.out_shortlist_idx_va)[j] = c_idx[j];
                }
            }
        }
    }
}

} // namespace hix2_kir
