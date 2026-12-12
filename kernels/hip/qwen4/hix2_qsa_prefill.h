#pragma once

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"
#include "hix2_qwen4.h"
#include "hix2_wmma.h"

// ---------------------------------------------------------------------------
// Architecture-Derived Cache & L3 Infinity Cache Swizzling Helpers
// ---------------------------------------------------------------------------

// Indexer score GEMM Q-tile rasterization height: keep Q-tiles grouped so
// k_comp slabs stay L2-resident (even when l3_infinity_cache_mb == 0).
inline constexpr int kQsaIdxRastQ =
    (hix2_kir::kTargetArch.l2_mb <= 2) ? 4 : 8;

// QSA prefill BR=4 L3/L2 Q-tile group height for split-K CTA swizzling:
// keeps concurrent waves grouped on the same KV head across adjacent Q tiles,
// conservative for 64 MiB W7800 SKUs and graceful when l3_infinity_cache_mb == 0.
inline constexpr int kQsaPrefillBr4RastQ =
    (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0)
        ? 4
        : ((hix2_kir::kTargetArch.l3_infinity_cache_mb >= 64 && hix2_kir::kTargetArch.l2_mb >= 4) ? 8 : 4);

// QSA prefill BM=16 L3/L2 Q-tile group height (each CTA covers 16 Q tokens):
inline constexpr int kQsaPrefillBm16RastQ =
    (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0) ? 2 : 4;

template <int RastQ>
__device__ __forceinline__ void hix2_qsa_swizzle_idx_grid(
    uint32_t& tm_out,
    uint32_t& tn_out) {
    const int ntm = static_cast<int>(gridDim.y);
    const int ntn = static_cast<int>(gridDim.x);
    const int lb = static_cast<int>(blockIdx.y) * ntn + static_cast<int>(blockIdx.x);
    int tm = 0, tn = 0;
    hix2_kir::kir_rasterize_tile<RastQ>(lb, ntm, ntn, tm, tn);
    tm_out = static_cast<uint32_t>(tm);
    tn_out = static_cast<uint32_t>(tn);
}

template <int RastQ>
__device__ __forceinline__ void hix2_qsa_swizzle_attn_grid(
    uint32_t& t_tile_out,
    uint32_t& kh_out,
    uint32_t& sp_out) {
    const uint32_t nx = static_cast<uint32_t>(gridDim.x);
    const uint32_t ny = static_cast<uint32_t>(gridDim.y);
    const uint32_t nz = static_cast<uint32_t>(gridDim.z);
    if (nz <= 1u) {
        t_tile_out = static_cast<uint32_t>(blockIdx.x);
        kh_out = static_cast<uint32_t>(blockIdx.y);
        sp_out = 0u;
        return;
    }
    const uint32_t wg_id =
        static_cast<uint32_t>(blockIdx.x) +
        nx * (static_cast<uint32_t>(blockIdx.y) + ny * static_cast<uint32_t>(blockIdx.z));
    const uint32_t per_kh = nx * nz;
    kh_out = wg_id / per_kh;
    const uint32_t lb = wg_id % per_kh;
    int tm = 0, sp = 0;
    hix2_kir::kir_rasterize_tile<RastQ>(static_cast<int>(lb), static_cast<int>(nx), static_cast<int>(nz), tm, sp);
    t_tile_out = static_cast<uint32_t>(tm);
    sp_out = static_cast<uint32_t>(sp);
}

// ---------------------------------------------------------------------------
// 32k-128k+ Indexer Top-K Selection Helpers (Wave-Coalesced & Overflow-Safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hix2_qsa_block256_exc_scan_pair_u32(
    uint32_t v0,
    uint32_t v1,
    uint32_t tid,
    uint32_t (&s_wave_scratch)[2][8],
    uint32_t& exc0,
    uint32_t& exc1,
    uint32_t* tot0_out,
    uint32_t* tot1_out) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint32_t w0 = v0;
    uint32_t w1 = v1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t u0 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w0), off, HIX2_WAVE_SIZE));
        const uint32_t u1 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w1), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) {
            w0 += u0;
            w1 += u1;
        }
    }
    if (lane == 31u) {
        s_wave_scratch[0][wave] = w0;
        s_wave_scratch[1][wave] = w1;
    }
    __syncthreads();
    uint32_t base0 = 0u, tot0 = 0u;
    uint32_t base1 = 0u, tot1 = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wt0 = s_wave_scratch[0][w];
        const uint32_t wt1 = s_wave_scratch[1][w];
        if (w < wave) {
            base0 += wt0;
            base1 += wt1;
        }
        tot0 += wt0;
        tot1 += wt1;
    }
    __syncthreads();
    if (tot0_out != nullptr) *tot0_out = tot0;
    if (tot1_out != nullptr) *tot1_out = tot1;
    exc0 = base0 + w0 - v0;
    exc1 = base1 + w1 - v1;
}

__device__ __forceinline__ void hix2_qsa_wave_hist_add(
    uint32_t* s_hist,
    uint32_t bkt,
    bool active,
    uint32_t lane) {
    const uint32_t act_mask = static_cast<uint32_t>(__ballot(active ? 1 : 0));
    if (act_mask != 0u) {
        const uint32_t lead = static_cast<uint32_t>(__ffs(static_cast<int>(act_mask)) - 1);
        const uint32_t first_bkt = static_cast<uint32_t>(
            __shfl(static_cast<int>(bkt), static_cast<int>(lead), HIX2_WAVE_SIZE));
        const uint32_t eq_mask = static_cast<uint32_t>(__ballot((active && bkt == first_bkt) ? 1 : 0));
        if (lane == lead) {
            atomicAdd(&s_hist[first_bkt], static_cast<uint32_t>(__popc(eq_mask)));
        }
        if (active && bkt != first_bkt) {
            atomicAdd(&s_hist[bkt], 1u);
        }
    }
}

__device__ __forceinline__ void hix2_qsa_idx_topk_select_impl(
    Hix2Qwen4QsaIdxTopkArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_head_dim != 128u || args.compress_ratio == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t p = args.pos_start + t;
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
    const uint32_t max_sel = args.max_sel_blocks;

    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * max_sel;
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(args.sel_counts_va);

    if (max_sel == 0u) {
        if (tid == 0u) sel_counts[t] = 0u;
        return;
    }
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    constexpr uint32_t kCandCap = 2048u;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_idx[kCandCap];
    __shared__ uint32_t s_cand_key[kCandCap];
    __shared__ uint32_t s_wave_scan2[2][8];
    __shared__ uint32_t s_bkt0;
    __shared__ uint32_t s_gt0_tot;
    __shared__ uint32_t s_cand0_tot;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_prefix_ok;

    const uint32_t scratch_stride = args.seq_len_total / args.compress_ratio + 1u;
    G_CPTR(uint32_t) scores_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.scores_scratch_va) +
                                  static_cast<uint64_t>(t) * scratch_stride;
    const uint32_t n_round = (n_vis + 255u) & ~255u;

    // Pass 1: 11-bit MSB histogram over bits [20..30] with wave-coalesced atomics.
    for (uint32_t b = tid; b < 2048u; b += 256u) s_hist[b] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_round; i += 256u) {
        const bool active = (i < n_vis);
        const uint32_t bkt = active ? ((scores_u32[i] >> 20) & 2047u) : 0u;
        hix2_qsa_wave_hist_add(s_hist, bkt, active, lane);
    }
    __syncthreads();

    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        grp_sum += s_hist[2047u - (tid * 8u + k)];
    }
    const uint32_t grp_exc = hix2_block256_exc_scan_u32(grp_sum, tid, s_wave_scan2[0], nullptr);
    if (grp_exc < max_sel && grp_exc + grp_sum >= max_sel) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s_hist[b];
            if (cur < max_sel && cur + c >= max_sel) {
                s_bkt0 = b;
                s_gt0_tot = cur;
                s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    }
    __syncthreads();

    const uint32_t bkt0 = s_bkt0;
    const uint32_t gt0_tot = s_gt0_tot;
    const uint32_t cand0_tot = s_cand0_tot;
    const uint32_t rem_k = max_sel - gt0_tot;

    // Fast path A: exact boundary on 11-bit MSB bucket.
    if (cand0_tot == rem_k) {
        uint32_t local_acc = 0u;
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            if (((scores_u32[i] >> 20) & 2047u) >= bkt0) ++local_acc;
        }
        uint32_t out_pos = hix2_block256_exc_scan_u32(local_acc, tid, s_wave_scan2[0], nullptr);
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            if (((scores_u32[i] >> 20) & 2047u) >= bkt0) {
                sel_blocks[out_pos++] = i;
            }
        }
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    // Helper: finish remaining low bits [0..19] or [0..9] in LDS once candidates <= kCandCap.
    auto finish_in_lds = [&](uint32_t cand_tot, uint32_t gt_done, uint32_t rk_start, int start_pass, uint32_t init_prefix) {
        const uint32_t rem_k_lds = max_sel - gt_done;
        uint32_t prefix = init_prefix;
        uint32_t rk = rk_start;
        #pragma nounroll
        for (int pass = start_pass; pass < 2; ++pass) {
            const uint32_t shift = (pass == 0) ? 10u : 0u;
            const uint32_t mask = (pass == 0) ? 0u : (~0u << 10);
            for (uint32_t b = tid; b < 1024u; b += 256u) s_hist[b] = 0u;
            __syncthreads();

            const uint32_t c_round = (cand_tot + 255u) & ~255u;
            for (uint32_t j = tid; j < c_round; j += 256u) {
                bool active = false;
                uint32_t bkt = 0u;
                if (j < cand_tot) {
                    const uint32_t ck = s_cand_key[j];
                    if ((ck & mask) == prefix) {
                        active = true;
                        bkt = (ck >> shift) & 1023u;
                    }
                }
                hix2_qsa_wave_hist_add(s_hist, bkt, active, lane);
            }
            __syncthreads();

            uint32_t c_sum = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                c_sum += s_hist[1023u - (tid * 4u + k)];
            }
            const uint32_t c_exc = hix2_block256_exc_scan_u32(c_sum, tid, s_wave_scan2[0], nullptr);
            if (c_exc < rk && c_exc + c_sum >= rk) {
                uint32_t cur = c_exc;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t b = 1023u - (tid * 4u + k);
                    const uint32_t c = s_hist[b];
                    if (cur < rk && cur + c >= rk) {
                        s_thresh = prefix | (b << shift);
                        s_prefix_ok = rk - cur;
                        break;
                    }
                    cur += c;
                }
            }
            __syncthreads();
            prefix = s_thresh;
            rk = s_prefix_ok;
        }

        const uint32_t low_thresh = prefix;
        uint32_t c_gt = 0u;
        uint32_t c_eq = 0u;
        for (uint32_t j = tid; j < cand_tot; j += 256u) {
            const uint32_t ck = s_cand_key[j];
            if (ck > low_thresh) ++c_gt;
            else if (ck == low_thresh) ++c_eq;
        }
        uint32_t tot_gt_c = 0u;
        uint32_t c_gt_pos = 0u, c_eq_pos = 0u;
        hix2_qsa_block256_exc_scan_pair_u32(c_gt, c_eq, tid, s_wave_scan2, c_gt_pos, c_eq_pos, &tot_gt_c, nullptr);
        c_eq_pos += tot_gt_c;

        for (uint32_t j = tid; j < cand_tot; j += 256u) {
            const uint32_t ck = s_cand_key[j];
            if (ck > low_thresh) {
                if (c_gt_pos < rem_k_lds) sel_blocks[gt_done + c_gt_pos++] = s_cand_idx[j];
            } else if (ck == low_thresh) {
                if (c_eq_pos < rem_k_lds) sel_blocks[gt_done + c_eq_pos++] = s_cand_idx[j];
            }
        }
        if (tid == 0u) sel_counts[t] = max_sel;
    };

    // Fast path B: <= 2048 candidates in bkt0 -> emit gt0 + gather cand0 in 1 pass, finish in LDS.
    if (cand0_tot <= kCandCap) {
        uint32_t local_gt = 0u;
        uint32_t local_eq = 0u;
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            const uint32_t bkt = (scores_u32[i] >> 20) & 2047u;
            if (bkt > bkt0) ++local_gt;
            else if (bkt == bkt0) ++local_eq;
        }
        uint32_t gt_pos = 0u, cand_pos = 0u;
        hix2_qsa_block256_exc_scan_pair_u32(local_gt, local_eq, tid, s_wave_scan2, gt_pos, cand_pos, nullptr, nullptr);

        for (uint32_t i = tid; i < n_vis; i += 256u) {
            const uint32_t k = scores_u32[i];
            const uint32_t bkt = (k >> 20) & 2047u;
            if (bkt > bkt0) {
                sel_blocks[gt_pos++] = i;
            } else if (bkt == bkt0) {
                s_cand_idx[cand_pos] = i;
                s_cand_key[cand_pos] = k & 0xFFFFFu;
                ++cand_pos;
            }
        }
        __syncthreads();
        finish_in_lds(cand0_tot, gt0_tot, rem_k, 0, 0u);
        return;
    }

    // Smart Fallback (> 2048 candidates in bkt0, common at 64k-128k+):
    // Step 1: Refine bits [10..19] globally with wave-coalesced histogramming.
    const uint32_t pfx20 = bkt0 << 20;
    for (uint32_t b = tid; b < 1024u; b += 256u) s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n_round; i += 256u) {
        bool active = false;
        uint32_t bkt = 0u;
        if (i < n_vis) {
            const uint32_t k = scores_u32[i];
            if ((k & (~0u << 20)) == pfx20) {
                active = true;
                bkt = (k >> 10) & 1023u;
            }
        }
        hix2_qsa_wave_hist_add(s_hist, bkt, active, lane);
    }
    __syncthreads();

    uint32_t c_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        c_sum += s_hist[1023u - (tid * 4u + k)];
    }
    const uint32_t c_exc = hix2_block256_exc_scan_u32(c_sum, tid, s_wave_scan2[0], nullptr);
    if (c_exc < rem_k && c_exc + c_sum >= rem_k) {
        uint32_t cur = c_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = 1023u - (tid * 4u + k);
            const uint32_t c = s_hist[b];
            if (cur < rem_k && cur + c >= rem_k) {
                s_thresh = pfx20 | (b << 10);
                s_gt0_tot = gt0_tot + cur;
                s_cand0_tot = c;
                s_prefix_ok = rem_k - cur;
                break;
            }
            cur += c;
        }
    }
    __syncthreads();

    const uint32_t pfx21 = s_thresh;
    const uint32_t gt1_tot = s_gt0_tot;
    const uint32_t cand1_tot = s_cand0_tot;
    const uint32_t rem_k1 = s_prefix_ok;
    const uint32_t pfx21_hi = pfx21 >> 10;

    // Early-exit A: exact 21-bit boundary.
    if (cand1_tot == rem_k1) {
        uint32_t local_acc = 0u;
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            if ((scores_u32[i] >> 10) >= pfx21_hi) ++local_acc;
        }
        uint32_t out_pos = hix2_block256_exc_scan_u32(local_acc, tid, s_wave_scan2[0], nullptr);
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            if ((scores_u32[i] >> 10) >= pfx21_hi) {
                sel_blocks[out_pos++] = i;
            }
        }
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    // Early-exit B: <= 2048 candidates after 21-bit prefix -> gather & finish bits [0..9] in LDS!
    if (cand1_tot <= kCandCap) {
        uint32_t local_gt = 0u;
        uint32_t local_eq = 0u;
        for (uint32_t i = tid; i < n_vis; i += 256u) {
            const uint32_t hi = scores_u32[i] >> 10;
            if (hi > pfx21_hi) ++local_gt;
            else if (hi == pfx21_hi) ++local_eq;
        }
        uint32_t gt_pos = 0u, cand_pos = 0u;
        hix2_qsa_block256_exc_scan_pair_u32(local_gt, local_eq, tid, s_wave_scan2, gt_pos, cand_pos, nullptr, nullptr);

        for (uint32_t i = tid; i < n_vis; i += 256u) {
            const uint32_t k = scores_u32[i];
            const uint32_t hi = k >> 10;
            if (hi > pfx21_hi) {
                sel_blocks[gt_pos++] = i;
            } else if (hi == pfx21_hi) {
                s_cand_idx[cand_pos] = i;
                s_cand_key[cand_pos] = k & 0x3FFu;
                ++cand_pos;
            }
        }
        __syncthreads();
        finish_in_lds(cand1_tot, gt1_tot, rem_k1, 1, 0u);
        return;
    }

    // Final global Pass 3 (bits [0..9]) for >2048 ties within 21-bit prefix (e.g. >2048 zeros).
    for (uint32_t b = tid; b < 1024u; b += 256u) s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n_round; i += 256u) {
        bool active = false;
        uint32_t bkt = 0u;
        if (i < n_vis) {
            const uint32_t k = scores_u32[i];
            if ((k & (~0u << 10)) == pfx21) {
                active = true;
                bkt = k & 1023u;
            }
        }
        hix2_qsa_wave_hist_add(s_hist, bkt, active, lane);
    }
    __syncthreads();

    uint32_t c3_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        c3_sum += s_hist[1023u - (tid * 4u + k)];
    }
    const uint32_t c3_exc = hix2_block256_exc_scan_u32(c3_sum, tid, s_wave_scan2[0], nullptr);
    if (c3_exc < rem_k1 && c3_exc + c3_sum >= rem_k1) {
        uint32_t cur = c3_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = 1023u - (tid * 4u + k);
            const uint32_t c = s_hist[b];
            if (cur < rem_k1 && cur + c >= rem_k1) {
                s_thresh = pfx21 | b;
                break;
            }
            cur += c;
        }
    }
    __syncthreads();

    const uint32_t thresh = s_thresh;
    uint32_t local_gt = 0u;
    uint32_t local_eq = 0u;
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = scores_u32[i];
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    uint32_t total_gt = 0u, total_eq = 0u;
    uint32_t gt_pos = 0u, eq_pos = 0u;
    hix2_qsa_block256_exc_scan_pair_u32(local_gt, local_eq, tid, s_wave_scan2, gt_pos, eq_pos, &total_gt, &total_eq);
    eq_pos += total_gt;
    if (tid == 0u) {
        sel_counts[t] = (total_gt + total_eq < max_sel) ? (total_gt + total_eq) : max_sel;
    }

    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = scores_u32[i];
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < max_sel) sel_blocks[eq_pos++] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// L2/L3-Swizzled Indexer Scoring GEMM (BM=32 x BN=64, D=128)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hix2_qsa_idx_score_gemm_impl(
    uint64_t q_idx_va,
    uint64_t k_comp_va,
    uint64_t scores_scratch_va,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    float idx_scale) {
    constexpr uint32_t kBM = 32u;
    constexpr uint32_t kBN = 64u;
    constexpr uint32_t kID = 128u;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kThreads = 128u;
#else
    constexpr uint32_t kThreads = 256u;
#endif

    uint32_t tm = 0u, tn = 0u;
    hix2_qsa_swizzle_idx_grid<kQsaIdxRastQ>(tm, tn);
    const uint32_t b0 = tn * kBN;
    const uint32_t t0 = tm * kBM;
    if (t0 >= m_tokens) return;

    const uint32_t ntok = (m_tokens - t0 < kBM) ? (m_tokens - t0) : kBM;
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t p_last = pos_start + t0 + ntok - 1u;
    const uint32_t n_vis_tile = ((p_last + 1u) / R < n_vis_tot) ? ((p_last + 1u) / R) : n_vis_tot;
    if (b0 >= n_vis_tile || n_vis_tile <= max_sel_blocks) return;

    // Conflict-free XOR-swizzled LDS (zero padding, 24 KiB total):
    // RDNA3: swizzle 32B pairs ((c & ~1) ^ ((row & 7) << 1)) | (c & 1) so kt*16 pairs stay contiguous.
    // RDNA2: swizzle 16B chunks (c ^ (row & 15)) for 2-cycle full LDS bandwidth.
    __shared__ __attribute__((aligned(16))) uint16_t sK[kBN * kID];
    __shared__ __attribute__((aligned(16))) uint16_t sQ[kBM * kID];

    auto swz_c = [](uint32_t row, uint32_t c) -> uint32_t {
#if defined(HIX2_RDNA3)
        return c ^ ((row & 7u) << 1);
#else
        return c ^ (row & 15u);
#endif
    };

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);

    // Load K_comp[b0..b0+63][0..127] once into sK
    for (uint32_t idx = tid; idx < kBN * 16u; idx += kThreads) {
        const uint32_t kb = idx >> 4;
        const uint32_t c = idx & 15u;
        const uint32_t b = b0 + kb;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_vis_tile) {
            kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * kID)[c];
        }
        *reinterpret_cast<uint4*>(&sK[kb * kID + swz_c(kb, c) * 8u]) = kv;
    }

#if defined(HIX2_RDNA3)
    constexpr uint32_t kQPerThr = (kBM * 16u) / kThreads; // 4
    uint4 q_buf[kQPerThr];
    #pragma unroll
    for (uint32_t u = 0u; u < kQPerThr; ++u) {
        const uint32_t idx = tid + u * kThreads;
        const uint32_t tq = idx >> 4;
        const uint32_t c = idx & 15u;
        if (tq < ntok) {
            q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads) * kID)[c];
        } else {
            q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t k_row = wave * 16u + lane_rc;
    hix2_f32x8 sum_relu[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
    };

    #pragma nounroll
    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
        #pragma unroll
        for (uint32_t u = 0u; u < kQPerThr; ++u) {
            const uint32_t idx = tid + u * kThreads;
            const uint32_t tq = idx >> 4;
            const uint32_t c = idx & 15u;
            *reinterpret_cast<uint4*>(&sQ[tq * kID + swz_c(tq, c) * 8u]) = q_buf[u];
        }
        __syncthreads();

        if (h + 1u < idx_n_heads) {
            #pragma unroll
            for (uint32_t u = 0u; u < kQPerThr; ++u) {
                const uint32_t idx = tid + u * kThreads;
                const uint32_t tq = idx >> 4;
                const uint32_t c = idx & 15u;
                if (tq < ntok) {
                    q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(
                        q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads + (h + 1u)) * kID)[c];
                } else {
                    q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        hix2_f32x8 s_acc[2] = {
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        };
        #pragma nounroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint32_t k_off = (kt ^ (k_row & 7u)) * 16u;
            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sK[k_row * kID + k_off]);
            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sK[k_row * kID + k_off + 8u]);
            const hix2_f16x16 k_frag = hix2_wmma_pack_f16x16(k_lo, k_hi);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const uint32_t qr = mt * 16u + lane_rc;
                const uint32_t q_off = (kt ^ (qr & 7u)) * 16u;
                const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[qr * kID + q_off]);
                const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[qr * kID + q_off + 8u]);
                s_acc[mt] = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(q_lo, q_hi), k_frag, s_acc[mt]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (s_acc[mt][i] > 0.0f) sum_relu[mt][i] += s_acc[mt][i];
            }
        }
        __syncthreads();
    }

    const uint32_t scratch_stride = seq_len_total / R + 1u;
    const uint32_t b = b0 + wave * 16u + col;
    G_PTR(uint32_t) scores_base = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va);
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t tq = mt * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (tq >= ntok) continue;
            const uint32_t p = pos_start + t0 + tq;
            const uint32_t n_vis_q = (p + 1u) / R;
            const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
            if (b < n_vis) {
                scores_base[static_cast<uint64_t>(t0 + tq) * scratch_stride + b] =
                    hix2_nonneg_f32_to_u32(sum_relu[mt][i] * idx_scale);
            }
        }
    }
#else
    constexpr uint32_t kQPerThr = (kBM * 16u) / kThreads; // 2
    uint4 q_buf[kQPerThr];
    #pragma unroll
    for (uint32_t u = 0u; u < kQPerThr; ++u) {
        const uint32_t idx = tid + u * kThreads;
        const uint32_t tq = idx >> 4;
        const uint32_t c = idx & 15u;
        if (tq < ntok) {
            q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads) * kID)[c];
        } else {
            q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint32_t rg = tid >> 4;
    const uint32_t kg = tid & 15u;
    float sum_relu[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };

    #pragma nounroll
    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
        #pragma unroll
        for (uint32_t u = 0u; u < kQPerThr; ++u) {
            const uint32_t idx = tid + u * kThreads;
            const uint32_t tq = idx >> 4;
            const uint32_t c = idx & 15u;
            *reinterpret_cast<uint4*>(&sQ[tq * kID + swz_c(tq, c) * 8u]) = q_buf[u];
        }
        __syncthreads();

        if (h + 1u < idx_n_heads) {
            #pragma unroll
            for (uint32_t u = 0u; u < kQPerThr; ++u) {
                const uint32_t idx = tid + u * kThreads;
                const uint32_t tq = idx >> 4;
                const uint32_t c = idx & 15u;
                if (tq < ntok) {
                    q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(
                        q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads + (h + 1u)) * kID)[c];
                } else {
                    q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        float dot[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };
        if (rg < ntok) {
            const bool has_row1 = (rg + 16u) < ntok;
            #pragma unroll 2
            for (uint32_t dch = 0u; dch < 16u; ++dch) {
                const uint4 qv0 = *reinterpret_cast<const uint4*>(&sQ[rg * kID + swz_c(rg, dch) * 8u]);
                const uint4 qv1 = has_row1
                    ? *reinterpret_cast<const uint4*>(&sQ[(rg + 16u) * kID + swz_c(rg + 16u, dch) * 8u])
                    : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t kb = kg + 16u * u;
                    const uint4 kv = *reinterpret_cast<const uint4*>(&sK[kb * kID + swz_c(kb, dch) * 8u]);
                    dot[0][u] = hix2_dot2_u32(qv0.x, kv.x, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.y, kv.y, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.z, kv.z, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.w, kv.w, dot[0][u]);
                    if (has_row1) {
                        dot[1][u] = hix2_dot2_u32(qv1.x, kv.x, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.y, kv.y, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.z, kv.z, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.w, kv.w, dot[1][u]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (dot[0][u] > 0.0f) sum_relu[0][u] += dot[0][u];
                if (dot[1][u] > 0.0f) sum_relu[1][u] += dot[1][u];
            }
        }
        __syncthreads();
    }

    const uint32_t scratch_stride = seq_len_total / R + 1u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t tq = rg + mt * 16u;
        if (tq < ntok) {
            const uint32_t p = pos_start + t0 + tq;
            const uint32_t n_vis_q = (p + 1u) / R;
            const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
            G_PTR(uint32_t) row_scores = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va) +
                                         static_cast<uint64_t>(t0 + tq) * scratch_stride;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t b = b0 + kg + 16u * u;
                if (b < n_vis) {
                    row_scores[b] = hix2_nonneg_f32_to_u32(sum_relu[mt][u] * idx_scale);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Shared Register-Resident Sparse Tile Iterator (Zero LDS sp_st Barriers)
// ---------------------------------------------------------------------------

struct QsaPrefillSparseState {
    uint32_t sp_phase;
    uint32_t win_lo;
    uint32_t win_len;
    uint32_t s_off;
    uint32_t sp_pos;
    uint32_t n_buf;
    uint32_t tile_idx;
    uint32_t tail_bi;
    uint32_t tail_ri;
    uint32_t tail_kp;
};

struct QsaPrefillParams {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t out_va;
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint32_t t0;
    uint32_t kh;
    uint32_t sp;
    uint32_t num_splits;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    float attn_scale;
};

__device__ __forceinline__ uint32_t hix2_qsa_resolve_rec_idx(
    const QsaPrefillParams& pm,
    uint32_t kp) {
    const uint32_t block_size = pm.block_size;
    const bool blk16 = (block_size == 16u);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(pm.block_table_va);
    const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * block_size;
    return static_cast<uint32_t>(
        static_cast<uint64_t>(pb) * 2u * pool_recs +
        static_cast<uint64_t>(pm.kh) * block_size + ps);
}

// Generic sparse union tile iterator parameterized by kBR (4 or 16), kThreads, kWinBlks, kStepBlks.
template <bool IsSplit, uint32_t kBR, uint32_t kBC, uint32_t kThreads, uint32_t kWinBlks, uint32_t kStepBlks, uint32_t kWaves, typename MaskT>
__device__ __forceinline__ uint32_t hix2_qsa_next_sparse_tile(
    const QsaPrefillParams& pm,
    QsaPrefillSparseState& st_lds,
    uint32_t* s_blk_mask_u32,
    uint32_t* s_comp_blk,
    uint32_t* s_kp,
    MaskT* s_km,
    uint32_t* s_wave_scan,
    uint32_t* s_tail_sel,
    uint32_t tid) {
    QsaPrefillSparseState st = st_lds;
    constexpr uint32_t kBlksPerThr = kStepBlks / kThreads;
    constexpr uint32_t kBitsPerBlk = (kBR <= 4u) ? 4u : 16u;
    constexpr uint32_t kBlksPerU32 = 32u / kBitsPerBlk;
    constexpr uint32_t kMaskVal = (1u << kBitsPerBlk) - 1u;

    const uint32_t t0 = pm.t0;
    const uint32_t m_tokens = pm.m_tokens;
    const uint32_t ntok = (m_tokens - t0 < kBR) ? (m_tokens - t0) : kBR;
    const uint32_t pos_start = pm.pos_start;
    const uint32_t seq_len_total = pm.seq_len_total;
    const uint32_t p_first = pos_start + t0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t hi_all = (p_last + 1u < seq_len_total) ? (p_last + 1u) : seq_len_total;
    const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
    const bool r_pow2 = (R & (R - 1u)) == 0u;
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t n_vis_q0 = r_pow2 ? ((p_first + 1u) >> r_shift) : ((p_first + 1u) / R);
    const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
    const uint32_t bc_blks = (R <= kBC) ? (kBC / R) : 1u;
    const uint32_t max_sel_blocks = pm.max_sel_blocks;
    const uint32_t num_splits = pm.num_splits;
    const uint32_t sp = pm.sp;
    const uint64_t sel_blocks_va = pm.sel_blocks_va;
    const uint64_t sel_counts_va = pm.sel_counts_va;

    uint32_t out_cnt = 0u;
    while (st.sp_phase < 4u) {
        if (st.sp_phase == 0u) {
            if (st.win_lo >= n_vis_first) {
                st.sp_phase = 3u;
                continue;
            }
            const uint32_t win_rem = n_vis_first - st.win_lo;
            st.win_len = (win_rem < kWinBlks) ? win_rem : kWinBlks;
            const uint32_t win_u32 = (st.win_len + kBlksPerU32 - 1u) / kBlksPerU32;
            for (uint32_t i = tid; i < win_u32; i += kThreads) {
                s_blk_mask_u32[i] = 0u;
            }
            __syncthreads();

            auto mark_blk = [&](uint32_t b, uint32_t tq) {
                if (b >= st.win_lo && b < st.win_lo + st.win_len) {
                    const uint32_t loc = b - st.win_lo;
                    atomicOr(&s_blk_mask_u32[loc / kBlksPerU32], (1u << tq) << ((loc % kBlksPerU32) * kBitsPerBlk));
                } else if (st.win_lo == 0u && b >= n_vis_first) {
                    const uint32_t bo = b - n_vis_first;
                    if constexpr (kBR <= 4u) {
                        if (bo < 4u) atomicOr(&s_tail_sel[0], (1u << tq) << (bo * 8u));
                    } else {
                        if (bo < 16u) atomicOr(&s_tail_sel[bo >> 1], (1u << tq) << ((bo & 1u) * 16u));
                    }
                }
            };

            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * max_sel_blocks;
                const bool aligned4 = ((reinterpret_cast<uint64_t>(sb_tq) & 15ull) == 0ull);
                uint32_t vec_end = 0u;
                if (aligned4) {
                    const uint32_t n_v4 = n_sel_tq >> 2;
                    G_CPTR(uint4) sb4 = reinterpret_cast<G_CPTR(uint4)>(sb_tq);
                    for (uint32_t i4 = tid; i4 < n_v4; i4 += kThreads) {
                        const uint4 v = sb4[i4];
                        mark_blk(v.x, tq);
                        mark_blk(v.y, tq);
                        mark_blk(v.z, tq);
                        mark_blk(v.w, tq);
                    }
                    vec_end = n_v4 << 2;
                }
                for (uint32_t i = vec_end + tid; i < n_sel_tq; i += kThreads) {
                    mark_blk(sb_tq[i], tq);
                }
            }
            __syncthreads();
            st.s_off = 0u;
            st.sp_phase = 1u;
        } else if (st.sp_phase == 1u) {
            if (st.s_off >= st.win_len) {
                st.win_lo += kWinBlks;
                st.sp_phase = (st.win_lo < n_vis_first) ? 0u : 3u;
                continue;
            }
            const uint32_t b_base = st.s_off + tid * kBlksPerThr;
            uint32_t local_cnt = 0u;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < kBlksPerThr; ++k) {
                const uint32_t b_loc = b_base + k;
                if (b_loc < st.win_len) {
                    const uint32_t m =
                        (s_blk_mask_u32[b_loc / kBlksPerU32] >> ((b_loc % kBlksPerU32) * kBitsPerBlk)) & kMaskVal;
                    if (m != 0u) {
                        const uint32_t val = ((st.win_lo + b_loc) << kBitsPerBlk) | m;
                        if (local_cnt == 0u) p0 = val;
                        else p1 = val;
                        ++local_cnt;
                    }
                }
            }
            uint32_t step_tot = 0u;
            const uint32_t pos_out = hix2_qwen4_block_exc_scan_u32<kWaves>(
                local_cnt, tid, s_wave_scan, &step_tot);
            if (local_cnt > 0u) s_comp_blk[st.n_buf + pos_out] = p0;
            if constexpr (kBlksPerThr > 1u) {
                if (local_cnt > 1u) s_comp_blk[st.n_buf + pos_out + 1u] = p1;
            }
            st.n_buf += step_tot;
            if (step_tot > 0u) __syncthreads();
            st.s_off += kStepBlks;
            st.sp_pos = 0u;
            st.sp_phase = (R * bc_blks == kBC) ? 2u : 1u;
            if (R * bc_blks != kBC && st.s_off >= st.win_len) {
                st.sp_phase = 3u;
            }
        } else if (st.sp_phase == 2u) {
            if (st.sp_pos + bc_blks <= st.n_buf) {
                const bool take = !IsSplit || ((st.tile_idx % num_splits) == sp);
                if (take && tid < kBC) {
                    const uint32_t bi = tid / R;
                    const uint32_t ri = tid - bi * R;
                    const uint32_t entry = s_comp_blk[st.sp_pos + bi];
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, (entry >> kBitsPerBlk) * R + ri);
                    s_km[tid] = static_cast<MaskT>(entry & kMaskVal);
                }
                st.sp_pos += bc_blks;
                ++st.tile_idx;
                if (take) {
                    out_cnt = kBC;
                    break;
                }
            } else {
                const uint32_t rem_b = st.n_buf - st.sp_pos;
                if (st.sp_pos > 0u) {
                    uint32_t tmp_b = 0u;
                    if (tid < rem_b) tmp_b = s_comp_blk[st.sp_pos + tid];
                    __syncthreads();
                    if (tid < rem_b) s_comp_blk[tid] = tmp_b;
                    st.n_buf = rem_b;
                    __syncthreads();
                }
                st.sp_phase = 1u;
            }
        } else {
            uint32_t k_cnt = 0u;
            uint32_t my_kp = 0u;
            MaskT my_km = 0u;
            while (st.tail_bi < st.n_buf && k_cnt < kBC) {
                const uint32_t entry = s_comp_blk[st.tail_bi];
                const uint32_t b_id = entry >> kBitsPerBlk;
                const MaskT b_mask = static_cast<MaskT>(entry & kMaskVal);
                if (tid == k_cnt) {
                    my_kp = b_id * R + st.tail_ri;
                    my_km = b_mask;
                }
                ++k_cnt;
                ++st.tail_ri;
                if (st.tail_ri == R) {
                    st.tail_ri = 0u;
                    ++st.tail_bi;
                }
            }
            while (st.tail_kp < hi_all && k_cnt < kBC) {
                const uint32_t kp = st.tail_kp++;
                uint32_t m_kp = 0u;
                const uint32_t b_kp = r_pow2 ? (kp >> r_shift) : (kp / R);
                const uint32_t b_off = b_kp - n_vis_first;
                for (uint32_t tq = 0u; tq < ntok; ++tq) {
                    const uint32_t p_tq = pos_start + t0 + tq;
                    const uint32_t causal_end_tq = (p_tq + 1u < seq_len_total) ? (p_tq + 1u) : seq_len_total;
                    const uint32_t tail_start_tq = (r_pow2 ? ((p_tq + 1u) >> r_shift) : ((p_tq + 1u) / R)) * R;
                    bool in_sel = false;
                    if constexpr (kBR <= 4u) {
                        in_sel = (b_off < 4u) && (((s_tail_sel[0] >> (b_off * 8u + tq)) & 1u) != 0u);
                    } else {
                        in_sel = (b_off < 16u) && (((s_tail_sel[b_off >> 1] >> ((b_off & 1u) * 16u + tq)) & 1u) != 0u);
                    }
                    if (kp < causal_end_tq && (kp >= tail_start_tq || in_sel)) {
                        m_kp |= (1u << tq);
                    }
                }
                if (m_kp != 0u) {
                    if (tid == k_cnt) {
                        my_kp = kp;
                        my_km = static_cast<MaskT>(m_kp);
                    }
                    ++k_cnt;
                }
            }
            if (st.tail_bi >= st.n_buf && st.tail_kp >= hi_all) st.sp_phase = 4u;
            if (k_cnt > 0u) {
                const bool take = !IsSplit || ((st.tile_idx % num_splits) == sp);
                ++st.tile_idx;
                if (take) {
                    if (tid < k_cnt) {
                        s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, my_kp);
                        s_km[tid] = my_km;
                    }
                    out_cnt = k_cnt;
                    break;
                }
            }
        }
    }
    if (out_cnt > 0u) {
        __syncthreads();
        if (tid == 0u) st_lds = st;
    }
    return out_cnt;
}

// ---------------------------------------------------------------------------
// Optimized BR=4 QSA Prefill (100% ABI & Launch-Geometry Compatible)
// ---------------------------------------------------------------------------

struct alignas(16) QsaPrefillBr4Lds {
    static constexpr uint32_t kBR = 4u;
    static constexpr uint32_t kBC = 32u;
    static constexpr uint32_t kG = 8u;
    static constexpr uint32_t kD = 256u;
    static constexpr uint32_t kRows = kBR * kG;
    static constexpr uint32_t kQKStride = 264u;
    static constexpr uint32_t kKHalfStride = 136u;
    static constexpr uint32_t kWinBlks = 4096u;
    static constexpr uint32_t kStepBlks = 256u;
    static constexpr uint32_t kCompCap = 264u;
#if defined(HIX2_RDNA3)
    static constexpr uint32_t kWaves = 4u;
    static constexpr uint32_t kThreads = 128u;
    static constexpr uint32_t kVtStride = 40u;
    static constexpr uint32_t kPStride = 40u;
#else
    static constexpr uint32_t kWaves = 8u;
    static constexpr uint32_t kThreads = 256u;
    static constexpr uint32_t kVHalfStride = 136u;
    static constexpr uint32_t kKI8StrideU32 = 68u;
    static constexpr uint32_t kVI8StrideU32 = 20u;
#endif
    alignas(16) uint16_t sQ[kRows * kQKStride];
#if defined(HIX2_RDNA3)
    union {
        struct {
            alignas(16) uint16_t sK_half[kBC * kKHalfStride];
            alignas(16) uint32_t s_k_meta[kBC][4];
        };
        struct {
            alignas(16) uint16_t sP[kRows * kPStride];
            alignas(16) uint16_t sP_lo[kRows * kPStride];
            alignas(16) uint16_t sVt_64[64u * kVtStride];
        };
        struct {
            alignas(16) uint16_t sP_i8[kRows * kPStride];
            alignas(16) uint16_t sP_i8_lo[kRows * kPStride];
            alignas(16) uint16_t sVt_32[32u * kVtStride];
            alignas(16) uint16_t sVt_32_lo[32u * kVtStride];
        };
    } sKV;
    float s_mx[kRows][2];
    float s_lsum[kRows][2];
#else
    union {
        struct {
            alignas(16) uint16_t sK_half[kBC * kKHalfStride];
            alignas(16) uint32_t s_k_meta[kBC][4];
        };
        alignas(16) uint32_t sV_half[16u * kVHalfStride];
        struct {
            alignas(16) uint32_t sK_i8[kBC * kKI8StrideU32];
            alignas(16) uint32_t s_k_meta_i8[kBC][8];
        };
        struct {
            alignas(16) uint32_t sV_i8[128u * kVI8StrideU32];
            alignas(16) uint32_t s_v_meta_i8[kBC][8];
        };
    } sKV;
#endif
    alignas(16) float s_q_sum[kRows][8];
    alignas(16) uint32_t s_blk_mask_u32[kWinBlks / 8u];
    uint32_t s_comp_blk[kCompCap];
    uint32_t s_kp[kBC];
    uint8_t s_km[kBC];
    uint32_t s_wave_scan[kWaves];
    uint32_t s_tail_sel_u32;
    QsaPrefillParams params;
    QsaPrefillSparseState sp_st;
};

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qsa_prefill_br4_core(
    QsaPrefillBr4Lds& s_lds) {
    const QsaPrefillParams& pm = s_lds.params;
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBR = QsaPrefillBr4Lds::kBR;
    constexpr uint32_t kBC = QsaPrefillBr4Lds::kBC;
    constexpr uint32_t kG = QsaPrefillBr4Lds::kG;
    constexpr uint32_t kD = QsaPrefillBr4Lds::kD;
    constexpr uint32_t kRows = QsaPrefillBr4Lds::kRows;
    constexpr uint32_t kQKStride = QsaPrefillBr4Lds::kQKStride;
    constexpr uint32_t kKHalfStride = QsaPrefillBr4Lds::kKHalfStride;
    constexpr uint32_t kThreads = QsaPrefillBr4Lds::kThreads;
    constexpr float kLn2 = 0.6931471805599453f;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kVtStride = QsaPrefillBr4Lds::kVtStride;
    constexpr uint32_t kPStride = QsaPrefillBr4Lds::kPStride;
    auto& sKV = s_lds.sKV;
    auto& s_mx = s_lds.s_mx;
    auto& s_lsum = s_lds.s_lsum;
#else
    constexpr uint32_t kVHalfStride = QsaPrefillBr4Lds::kVHalfStride;
    auto& sKV = s_lds.sKV;
#endif
    auto& sQ = s_lds.sQ;
    auto& s_q_sum = s_lds.s_q_sum;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t ntok = (pm.m_tokens - pm.t0 < kBR) ? (pm.m_tokens - pm.t0) : kBR;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);

    // 1. Load Q[ntok][gqa][256] into sQ[32][264]
    {
        G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);
        for (uint32_t idx = tid; idx < kRows * 32u; idx += kThreads) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            const uint32_t tq = r >> 3;
            const uint32_t g = r & 7u;
            const uint32_t h = pm.kh * gqa + g;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tq < ntok && g < gqa) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[r * kQKStride + c * 8u]) = qv;
        }
    }

    if constexpr (!is_fp16) {
        __syncthreads();
        for (uint32_t idx = tid; idx < kRows * 8u; idx += kThreads) {
            const uint32_t r = idx >> 3;
            const uint32_t g = idx & 7u;
            float qsum = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r * kQKStride + g * 32u + u * 8u]);
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float f0 = 0.0f, f1 = 0.0f;
                    hix2_unpack_h2_word(qw[p], f0, f1);
                    qsum += f0 + f1;
                }
            }
            s_q_sum[r][g] = qsum;
        }
    }

#if defined(HIX2_RDNA3)
    const uint32_t wg_m = wave >> 1;
    const uint32_t wg_kn = wave & 1u;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t tp = tid >> 4;
    const uint32_t cc = tid & 15u;
    hix2_f32x8 o_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc4 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc5 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc6 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc7 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run[8], l_run[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        m_run[ni] = -INFINITY;
        l_run[ni] = 0.0f;
    }
#else
    const uint32_t rg = tid >> 4;
    const uint32_t kg = tid & 15u;
    const uint32_t m_v = tid >> 4;
    f32x4 o0_q0 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q1 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q2 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q3 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q0 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q1 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q2 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q3 = {0.f, 0.f, 0.f, 0.f};
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
#endif

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (pm.use_sparse == 0u) {
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((pm.sp * n_tiles_dense) / pm.num_splits) : 0u;
        dense_hi = IsSplit ? (((pm.sp + 1u) * n_tiles_dense) / pm.num_splits) : n_tiles_dense;
    } else {
        if (tid == 0u) s_lds.s_tail_sel_u32 = 0u;
        __syncthreads();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 4u) {
                        atomicOr(&s_lds.s_tail_sel_u32, (1u << tq) << (b * 8u));
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            __syncthreads();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint8_t full_mask = static_cast<uint8_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                    uint8_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint8_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                QsaPrefillBr4Lds::kBR,
                QsaPrefillBr4Lds::kBC,
                QsaPrefillBr4Lds::kThreads,
                QsaPrefillBr4Lds::kWinBlks,
                QsaPrefillBr4Lds::kStepBlks,
                QsaPrefillBr4Lds::kWaves>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km, s_lds.s_wave_scan,
                &s_lds.s_tail_sel_u32, tid);
        }
        if (tile_n == 0u) break;
        __syncthreads();

#if defined(HIX2_RDNA3)
        hix2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t q_row = wg_m * 16u + lane_rc;
        const uint32_t k_row = wg_kn * 16u + lane_rc;
        const uint32_t key_j = wg_kn * 16u + col;
        {
            const uint32_t key = tid >> 2;
            const uint32_t grp_loc = tid & 3u;
            const bool k_valid = (key < tile_n);
            const uint64_t k_rec_idx = k_valid ? static_cast<uint64_t>(s_kp[key]) : 0ull;

            uint4 k_pf0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf3 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_i8_pf0 = make_uint4(0u, 0u, 0u, 0u), k_i8_pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t km_pf = 0u;
            auto prefetch_k_half = [&](uint32_t dh) __attribute__((always_inline)) {
                if constexpr (is_fp16) {
                    if (k_valid) {
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                            kv_pool_bytes + k_rec_idx * 512ull + dh * 256ull + grp_loc * 64ull);
                        k_pf0 = k4[0];
                        k_pf1 = k4[1];
                        k_pf2 = k4[2];
                        k_pf3 = k4[3];
                    } else {
                        k_pf0 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf1 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf2 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf3 = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    if (k_valid) {
                        G_CPTR(uint8_t) k_rec = kv_pool_bytes + k_rec_idx * 288ull;
                        const uint32_t grp = dh * 4u + grp_loc;
                        km_pf = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + grp * 32u);
                        k_i8_pf0 = k4[0];
                        k_i8_pf1 = k4[1];
                    } else {
                        km_pf = 0u;
                        k_i8_pf0 = make_uint4(0u, 0u, 0u, 0u);
                        k_i8_pf1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto stage_k_half = [&]() __attribute__((always_inline)) {
                if constexpr (is_fp16) {
                    uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    dst[0] = k_pf0;
                    dst[1] = k_pf1;
                    dst[2] = k_pf2;
                    dst[3] = k_pf3;
                } else {
                    sKV.s_k_meta[key][grp_loc] = km_pf;
                    v4u32* dst = reinterpret_cast<v4u32*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    dst[0] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf0.x, k_i8_pf0.y));
                    dst[1] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf0.z, k_i8_pf0.w));
                    dst[2] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf1.x, k_i8_pf1.y));
                    dst[3] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf1.z, k_i8_pf1.w));
                }
            };

            prefetch_k_half(0u);
            #pragma nounroll
            for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
                stage_k_half();
                __syncthreads();
                if (d_half == 0u) prefetch_k_half(1u);

                if constexpr (is_fp16) {
                    #pragma nounroll
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u]);
                        const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u + 8u]);
                        const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u]);
                        const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u + 8u]);
                        s_acc = hix2_wmma_f32_f16(
                            hix2_wmma_pack_f16x16(q_lo, q_hi),
                            hix2_wmma_pack_f16x16(k_lo, k_hi),
                            s_acc);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    #pragma nounroll
                    for (uint32_t g_loc = 0u; g_loc < 4u; ++g_loc) {
                        hix2_f32x8 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma unroll
                        for (uint32_t u = 0u; u < 2u; ++u) {
                            const uint32_t kt = g_loc * 2u + u;
                            const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u]);
                            const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u + 8u]);
                            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u]);
                            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u + 8u]);
                            g_acc = hix2_wmma_f32_f16(
                                hix2_wmma_pack_f16x16(q_lo, q_hi),
                                hix2_wmma_pack_f16x16(k_lo, k_hi),
                                g_acc);
                        }
                        float k_sc = 0.0f, k_zp = 0.0f;
                        hix2_unpack_h2_word(sKV.s_k_meta[key_j][g_loc], k_sc, k_zp);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            const float qs = s_q_sum[rr][d_half * 4u + g_loc];
                            s_acc[i] = fmaf(g_acc[i], k_sc, fmaf(qs, k_zp, s_acc[i]));
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                __syncthreads();
            }
        }

        const uint8_t key_mask = (key_j < tile_n) ? s_km[key_j] : 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const bool vis = ((key_mask >> tq) & 1u) != 0u;
            const float sv = vis ? (s_acc[i] * attn_scale_l2) : -INFINITY;
            s_acc[i] = sv;
            float mx = sv;
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));
            if (lane_rc == 0u) s_mx[rr][wg_kn] = mx;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const float mx = fmaxf(s_mx[rr][0], s_mx[rr][1]);
            float p = 0.0f;
            if (mx > -INFINITY) {
                const float m_new = fmaxf(m_run[i], mx);
                const float o_scale = (m_run[i] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[i] - m_new);
                m_run[i] = m_new;
                l_run[i] *= o_scale;
                p = (s_acc[i] == -INFINITY) ? 0.0f : hw_exp2_f32(s_acc[i] - m_new);
                o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
            }
            const uint16_t p_hi = hix2_f2h_bits(p);
            if constexpr (is_fp16) {
                sKV.sP[rr * kPStride + key_j] = p_hi;
            } else {
                sKV.sP_i8[rr * kPStride + key_j] = p_hi;
                sKV.sP_i8_lo[rr * kPStride + key_j] = hix2_f2h_bits(p - hix2_h_bits2f(p_hi));
            }
            float ls = p;
            ls += hix2_qwen4_dpp_row_xor<1>(ls);
            ls += hix2_qwen4_dpp_row_xor<2>(ls);
            ls += hix2_qwen4_dpp_row_xor<4>(ls);
            ls += hix2_qwen4_dpp_row_xor<8>(ls);
            if (lane_rc == 0u) s_lsum[rr][wg_kn] = ls;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            l_run[i] += s_lsum[rr][0] + s_lsum[rr][1];
        }

        if constexpr (is_fp16) {
            auto load_v_qtr = [&](uint32_t kidx, uint32_t ch64) __attribute__((always_inline)) -> uint2 {
                if (kidx >= tile_n) return make_uint2(0u, 0u);
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                G_CPTR(uint2) vp = reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + rec_idx * 512ull + ch64 * 128ull);
                return vp[cc];
            };
            const uint32_t ka = ((tp & 3u) * 2u) + ((tp >> 2) * 16u);
            uint2 va0 = load_v_qtr(ka, 0u);
            uint2 va1 = load_v_qtr(ka + 1u, 0u);
            uint2 vb0 = load_v_qtr(ka + 8u, 0u);
            uint2 vb1 = load_v_qtr(ka + 9u, 0u);
            #pragma nounroll
            for (uint32_t chunk64 = 0u; chunk64 < 4u; ++chunk64) {
                const uint32_t va0w[2] = {va0.x, va0.y};
                const uint32_t va1w[2] = {va1.x, va1.y};
                const uint32_t vb0w[2] = {vb0.x, vb0.y};
                const uint32_t vb1w[2] = {vb1.x, vb1.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t d0 = cc * 4u + static_cast<uint32_t>(j) * 2u;
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[d0 * kVtStride + ka]) =
                        __builtin_amdgcn_perm(va1w[j], va0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[(d0 + 1u) * kVtStride + ka]) =
                        __builtin_amdgcn_perm(va1w[j], va0w[j], 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[d0 * kVtStride + ka + 8u]) =
                        __builtin_amdgcn_perm(vb1w[j], vb0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[(d0 + 1u) * kVtStride + ka + 8u]) =
                        __builtin_amdgcn_perm(vb1w[j], vb0w[j], 0x07060302u);
                }
                __syncthreads();
                if (chunk64 + 1u < 4u) {
                    va0 = load_v_qtr(ka, chunk64 + 1u);
                    va1 = load_v_qtr(ka + 1u, chunk64 + 1u);
                    vb0 = load_v_qtr(ka + 8u, chunk64 + 1u);
                    vb1 = load_v_qtr(ka + 9u, chunk64 + 1u);
                }

                hix2_f32x8 loc_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_f32x8 loc_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u + 8u]);
                    const hix2_f16x16 p_frag = hix2_wmma_pack_f16x16(p_lo, p_hi);
                    const uint32_t d_row0 = wg_kn * 32u + lane_rc;
                    const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row0 * kVtStride + ki * 16u]);
                    const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row0 * kVtStride + ki * 16u + 8u]);
                    loc_acc0 = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(v0_lo, v0_hi), loc_acc0);
                    const uint32_t d_row1 = wg_kn * 32u + 16u + lane_rc;
                    const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u]);
                    const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u + 8u]);
                    loc_acc1 = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(v1_lo, v1_hi), loc_acc1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                switch (chunk64) {
                    case 0u: o_acc0 += loc_acc0; o_acc1 += loc_acc1; break;
                    case 1u: o_acc2 += loc_acc0; o_acc3 += loc_acc1; break;
                    case 2u: o_acc4 += loc_acc0; o_acc5 += loc_acc1; break;
                    default: o_acc6 += loc_acc0; o_acc7 += loc_acc1; break;
                }
                __syncthreads();
            }
        } else {
            // Coalesced uint4 loads: 4 threads per key load 2 consecutive 32-byte groups at once
            // (1 uint4 per thread covers 16B = half of a group; 2 uint4s load 2 groups in 1 shot).
            const uint32_t k_pair = tid >> 3;
            const uint32_t seg = tid & 7u;
            const bool k0_ok = (2u * k_pair) < tile_n;
            const bool k1_ok = (2u * k_pair + 1u) < tile_n;
            const uint64_t r0 = k0_ok ? (static_cast<uint64_t>(s_kp[2u * k_pair]) + pool_recs) : 0ull;
            const uint64_t r1 = k1_ok ? (static_cast<uint64_t>(s_kp[2u * k_pair + 1u]) + pool_recs) : 0ull;
            G_CPTR(uint8_t) vr0 = kv_pool_bytes + r0 * 288ull;
            G_CPTR(uint8_t) vr1 = kv_pool_bytes + r1 * 288ull;

            uint4 v0_4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_4 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t m0_a = 0u, m0_b = 0u, m1_a = 0u, m1_b = 0u;
            const uint32_t grp_pair_seg = seg & 3u; // 0..3 within 64B (2 groups)
            const uint32_t which_grp = seg >> 2;    // 0 or 1 within pair
            auto fetch_v_pair = [&](uint32_t gp) __attribute__((always_inline)) {
                if (k0_ok) {
                    v0_4 = reinterpret_cast<G_CPTR(uint4)>(vr0 + gp * 64u)[grp_pair_seg];
                    m0_a = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + 256u + (gp * 2u + which_grp) * 4u);
                } else {
                    v0_4 = make_uint4(0u, 0u, 0u, 0u);
                    m0_a = 0u;
                }
                if (k1_ok) {
                    v1_4 = reinterpret_cast<G_CPTR(uint4)>(vr1 + gp * 64u)[grp_pair_seg];
                    m1_a = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + 256u + (gp * 2u + which_grp) * 4u);
                } else {
                    v1_4 = make_uint4(0u, 0u, 0u, 0u);
                    m1_a = 0u;
                }
            };
            fetch_v_pair(0u);
            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if ((g & 1u) == 0u) {
                    m0_b = __shfl_xor(static_cast<int>(m0_a), 4, HIX2_WAVE_SIZE);
                    m1_b = __shfl_xor(static_cast<int>(m1_a), 4, HIX2_WAVE_SIZE);
                }
                const uint32_t b4_0 = ((g & 1u) == 0u)
                    ? ((grp_pair_seg == 0u) ? v0_4.x : ((grp_pair_seg == 1u) ? v0_4.y : ((grp_pair_seg == 2u) ? v0_4.z : v0_4.w)))
                    : 0u;
                (void)b4_0;
                // Extract the 4B chunk for group `g` from the 16B `uint4` fetched for groups `2*gp .. 2*gp+1`:
                const uint32_t off_in_64 = (g & 1u) * 32u + seg * 4u;
                // Since `seg` spans 0..7 -> 0..31B inside group `g`, lane `seg` has `which_grp = seg>>2`,
                // while `g&1` selects which half of the 2-group fetch we need. Exchange across `xor 4`:
                const uint32_t peer0 = static_cast<uint32_t>(
                    __shfl_xor(static_cast<int>((g & 1u) == 0u ? ((which_grp == 0u) ? 0 : 0) : 0), 4, HIX2_WAVE_SIZE));
                (void)peer0;
                (void)off_in_64;
                // Clean direct group fetch from L1/L2 (already cached from uint4/same 64B line):
                // Actually use the fetched uint4 directly by arranging `seg` so thread `seg` reads group `2*gp + (g&1)`:
                const uint32_t word_sel = seg & 3u;
                const uint32_t u0_w = (word_sel == 0u) ? v0_4.x : ((word_sel == 1u) ? v0_4.y : ((word_sel == 2u) ? v0_4.z : v0_4.w));
                const uint32_t u1_w = (word_sel == 0u) ? v1_4.x : ((word_sel == 1u) ? v1_4.y : ((word_sel == 2u) ? v1_4.z : v1_4.w));
                //Wait: for `v0_4`: `seg=0..3` loaded bytes [0..63] of group `2*gp`, `seg=4..7` loaded bytes [0..63] of group `2*gp+1`!
                // Wait: `vr0 + gp*64` has bytes [0..31] = group `2*gp`, bytes [32..63] = group `2*gp+1`!
                // So `grp_pair_seg = 0` (`seg=0` and `seg=4`) loaded bytes [0..15] of group `2*gp`;
                // `grp_pair_seg = 1` loaded bytes [16..31] of group `2*gp`;
                // `grp_pair_seg = 2` loaded bytes [0..15] of group `2*gp+1`;
                // `grp_pair_seg = 3` loaded bytes [16..31] of group `2*gp+1`!
                // Let's remap `seg` cleanly instead: let `t_in_8 = tid & 7`:
                // - Even `g` needs bytes [0..31] (`grp_pair_seg = 0, 1`), odd `g` needs bytes [32..63] (`grp_pair_seg = 2, 3`)!
                // - Thread `seg` (`0..7`) needs word `seg & 3` from `grp_pair_seg = ((g & 1) << 1) | (seg >> 2)`!
                // Using `ds_bpermute` / `__shfl`: lane `(tid & ~7u) | (((g & 1u) << 1) | (seg >> 2))`?
                // Wait: `seg` = `0..7` has `grp_pair_seg = seg & 3`, so lanes `0, 1` (`which_grp=0`) hold group `2*gp`!
                // Lanes `2, 3` (`which_grp=0`) hold group `2*gp+1`!
                // Lanes `4, 5` (`which_grp=1`) ALSO hold group `2*gp`, lanes `6, 7` hold group `2*gp+1`!
                // Even simpler: lane `tid` loads `uint4` for `2*gp + (tid & 1)`? No, `seg & 1` = `0` loads group `2*gp` [0..15], `seg & 1` = `1` loads group `2*gp` [16..31], ...
                // Let's keep it crystal clear and branch-free:
                const uint32_t src_lane = (lane & ~7u) | ((g & 1u) << 1) | (seg >> 2);
                const uint32_t p0_x = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.x), static_cast<int>(src_lane), 32));
                const uint32_t p0_y = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.y), static_cast<int>(src_lane), 32));
                const uint32_t p0_z = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.z), static_cast<int>(src_lane), 32));
                const uint32_t p0_w = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.w), static_cast<int>(src_lane), 32));
                const uint32_t p1_x = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.x), static_cast<int>(src_lane), 32));
                const uint32_t p1_y = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.y), static_cast<int>(src_lane), 32));
                const uint32_t p1_z = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.z), static_cast<int>(src_lane), 32));
                const uint32_t p1_w = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.w), static_cast<int>(src_lane), 32));
                (void)u0_w; (void)u1_w;
                const uint32_t b4_v0 = (word_sel == 0u) ? p0_x : ((word_sel == 1u) ? p0_y : ((word_sel == 2u) ? p0_z : p0_w));
                const uint32_t b4_v1 = (word_sel == 0u) ? p1_x : ((word_sel == 1u) ? p1_y : ((word_sel == 2u) ? p1_z : p1_w));
                const uint32_t mv0 = ((g & 1u) == 0u) ? ((which_grp == 0u) ? m0_a : m0_b) : ((which_grp == 1u) ? m0_a : m0_b);
                const uint32_t mv1 = ((g & 1u) == 0u) ? ((which_grp == 0u) ? m1_a : m1_b) : ((which_grp == 1u) ? m1_a : m1_b);

                uint2 v0_lo, v1_lo, v0, v1;
                hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4_v0, mv0, v0, v0_lo);
                hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4_v1, mv1, v1, v1_lo);
                const uint32_t v0w[2] = {v0.x, v0.y};
                const uint32_t v1w[2] = {v1.x, v1.y};
                const uint32_t v0lw[2] = {v0_lo.x, v0_lo.y};
                const uint32_t v1lw[2] = {v1_lo.x, v1_lo.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t d0 = seg * 4u + static_cast<uint32_t>(j) * 2u;
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32[d0 * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32[(d0 + 1u) * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32_lo[d0 * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32_lo[(d0 + 1u) * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x07060302u);
                }
                __syncthreads();
                if ((g & 1u) == 0u && (g + 2u) < 8u) {
                    fetch_v_pair((g >> 1) + 1u);
                }

                hix2_f32x8 loc_acc = {0, 0, 0, 0, 0, 0, 0, 0};
                const uint32_t d_row = wg_kn * 16u + lane_rc;
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 v_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_32[d_row * kVtStride + ki * 16u]);
                    const v4u32 v_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_32[d_row * kVtStride + ki * 16u + 8u]);
                    const hix2_f16x16 v_frag = hix2_wmma_pack_f16x16(v_lo, v_hi);
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(p_lo, p_hi), v_frag, loc_acc);
                    const v4u32 plo_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8_lo[q_row * kPStride + ki * 16u]);
                    const v4u32 plo_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8_lo[q_row * kPStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(plo_lo, plo_hi), v_frag, loc_acc);
                }
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u + 8u]);
                    const v4u32 vlo_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_32_lo[d_row * kVtStride + ki * 16u]);
                    const v4u32 vlo_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_32_lo[d_row * kVtStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(
                        hix2_wmma_pack_f16x16(p_lo, p_hi),
                        hix2_wmma_pack_f16x16(vlo_lo, vlo_hi),
                        loc_acc);
                }
                switch (g) {
                    case 0u: o_acc0 += loc_acc; break;
                    case 1u: o_acc1 += loc_acc; break;
                    case 2u: o_acc2 += loc_acc; break;
                    case 3u: o_acc3 += loc_acc; break;
                    case 4u: o_acc4 += loc_acc; break;
                    case 5u: o_acc5 += loc_acc; break;
                    case 6u: o_acc6 += loc_acc; break;
                    default: o_acc7 += loc_acc; break;
                }
                __syncthreads();
            }
        }
#else
        float sacc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        uint4 v0_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t v_meta_val = 0u;
        const uint32_t k_pair = tid >> 4;
        const uint32_t seg16 = tid & 15u;
        const uint32_t v_key0 = k_pair;
        const uint32_t v_key1 = k_pair + 16u;

        if constexpr (is_fp16) {
            const uint32_t key = tid >> 3;
            const uint32_t seg = tid & 7u;
            const bool k_ok = (key < tile_n);
            const uint64_t k_rec_idx = k_ok ? static_cast<uint64_t>(s_kp[key]) : 0ull;

            uint4 kp0 = make_uint4(0u, 0u, 0u, 0u), kp1 = make_uint4(0u, 0u, 0u, 0u);
            if (k_ok) {
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                    kv_pool_bytes + k_rec_idx * 512ull + seg * 32ull);
                kp0 = k4[0];
                kp1 = k4[1];
            }
            auto load_v_half_f16 = [&](uint32_t kidx, uint32_t half_d) -> v4u32 {
                if (kidx >= tile_n) return v4u32{0u, 0u, 0u, 0u};
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                G_CPTR(v4u32) vp = reinterpret_cast<G_CPTR(v4u32)>(kv_pool_bytes + rec_idx * 512ull);
                return vp[half_d * 16u + kg];
            };
            v4u32 va_pf = {0u, 0u, 0u, 0u}, vb_pf = {0u, 0u, 0u, 0u};

            #pragma nounroll
            for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
                uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + seg * 16u]);
                dst[0] = kp0;
                dst[1] = kp1;
                __syncthreads();
                if (d_half == 0u) {
                    if (k_ok) {
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                            kv_pool_bytes + k_rec_idx * 512ull + 256ull + seg * 32ull);
                        kp0 = k4[0];
                        kp1 = k4[1];
                    }
                } else {
                    va_pf = load_v_half_f16(m_v, 0u);
                    vb_pf = load_v_half_f16(m_v + 16u, 0u);
                }

                #pragma nounroll
                for (uint32_t dch = 0u; dch < 16u; ++dch) {
                    const uint4 k0 = *reinterpret_cast<const uint4*>(&sKV.sK_half[kg * kKHalfStride + dch * 8u]);
                    const uint4 k1 = *reinterpret_cast<const uint4*>(&sKV.sK_half[(kg + 16u) * kKHalfStride + dch * 8u]);
                    const uint4 q0 = *reinterpret_cast<const uint4*>(&sQ[(2u * rg) * kQKStride + d_half * 128u + dch * 8u]);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(&sQ[(2u * rg + 1u) * kQKStride + d_half * 128u + dch * 8u]);
                    sacc[0][0] = hix2_dot2_u32(q0.x, k0.x, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.y, k0.y, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.z, k0.z, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.w, k0.w, sacc[0][0]);
                    sacc[0][1] = hix2_dot2_u32(q0.x, k1.x, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.y, k1.y, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.z, k1.z, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.w, k1.w, sacc[0][1]);
                    sacc[1][0] = hix2_dot2_u32(q1.x, k0.x, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.y, k0.y, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.z, k0.z, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.w, k0.w, sacc[1][0]);
                    sacc[1][1] = hix2_dot2_u32(q1.x, k1.x, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.y, k1.y, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.z, k1.z, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.w, k1.w, sacc[1][1]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }

            uint32_t pk[2] = {0u, 0u};
            uint32_t pk_lo[2] = {0u, 0u};
            const uint8_t km0 = (kg < tile_n) ? s_km[kg] : 0u;
            const uint8_t km1 = (kg + 16u < tile_n) ? s_km[kg + 16u] : 0u;
            const uint32_t tq = (2u * rg) >> 3;
            const bool vis0 = ((km0 >> tq) & 1u) != 0u;
            const bool vis1 = ((km1 >> tq) & 1u) != 0u;
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const float s0 = vis0 ? (sacc[ri][0] * attn_scale_l2) : -INFINITY;
                const float s1 = vis1 ? (sacc[ri][1] * attn_scale_l2) : -INFINITY;
                float mx = fmaxf(s0, s1);
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));
                float p0 = 0.0f, p1 = 0.0f;
                if (mx > -INFINITY) {
                    const float m_new = fmaxf(m_run[ri], mx);
                    const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                    m_run[ri] = m_new;
                    p0 = (s0 == -INFINITY) ? 0.0f : hw_exp2_f32(s0 - m_new);
                    p1 = (s1 == -INFINITY) ? 0.0f : hw_exp2_f32(s1 - m_new);
                    l_run[ri] = l_run[ri] * o_scale + (p0 + p1);
                    if (ri == 0) {
                        o0_q0 *= o_scale; o0_q1 *= o_scale; o0_q2 *= o_scale; o0_q3 *= o_scale;
                    } else {
                        o1_q0 *= o_scale; o1_q1 *= o_scale; o1_q2 *= o_scale; o1_q3 *= o_scale;
                    }
                }
                const uint32_t p_hi = hix2_pack_h2_bits(p0, p1);
                float p0_hi = 0.0f, p1_hi = 0.0f;
                hix2_unpack_h2_word(p_hi, p0_hi, p1_hi);
                pk[ri] = p_hi;
                pk_lo[ri] = hix2_pack_h2_bits(p0 - p0_hi, p1 - p1_hi);
            }

            #pragma nounroll
            for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j)] =
                        __builtin_amdgcn_perm(vb_pf[j], va_pf[j], 0x05040100u);
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j) + 1u] =
                        __builtin_amdgcn_perm(vb_pf[j], va_pf[j], 0x07060302u);
                }
                __syncthreads();
                if (half_d == 0u) {
                    va_pf = load_v_half_f16(m_v, 1u);
                    vb_pf = load_v_half_f16(m_v + 16u, 1u);
                }

                f32x4 h0a = {0, 0, 0, 0}, h0b = {0, 0, 0, 0};
                f32x4 h1a = {0, 0, 0, 0}, h1b = {0, 0, 0, 0};
                #define QSA_BR4_PV_HALF_STEP(m_idx) \
                    do { \
                        const uint4 va0_m = *reinterpret_cast<const uint4*>(&sKV.sV_half[(m_idx) * kVHalfStride + kg * 4u]); \
                        const uint4 va1_m = *reinterpret_cast<const uint4*>(&sKV.sV_half[(m_idx) * kVHalfStride + 64u + kg * 4u]); \
                        const uint32_t pwd0 = hix2_qwen4_dpp_row_share<(m_idx)>(pk[0]); \
                        const uint32_t pwd1 = hix2_qwen4_dpp_row_share<(m_idx)>(pk[1]); \
                        const uint32_t pwd0_lo = hix2_qwen4_dpp_row_share<(m_idx)>(pk_lo[0]); \
                        const uint32_t pwd1_lo = hix2_qwen4_dpp_row_share<(m_idx)>(pk_lo[1]); \
                        h0a[0] = hix2_dot2_u32(pwd0, va0_m.x, h0a[0]); \
                        h0a[1] = hix2_dot2_u32(pwd0, va0_m.y, h0a[1]); \
                        h0a[2] = hix2_dot2_u32(pwd0, va0_m.z, h0a[2]); \
                        h0a[3] = hix2_dot2_u32(pwd0, va0_m.w, h0a[3]); \
                        h0b[0] = hix2_dot2_u32(pwd0, va1_m.x, h0b[0]); \
                        h0b[1] = hix2_dot2_u32(pwd0, va1_m.y, h0b[1]); \
                        h0b[2] = hix2_dot2_u32(pwd0, va1_m.z, h0b[2]); \
                        h0b[3] = hix2_dot2_u32(pwd0, va1_m.w, h0b[3]); \
                        h0a[0] = hix2_dot2_u32(pwd0_lo, va0_m.x, h0a[0]); \
                        h0a[1] = hix2_dot2_u32(pwd0_lo, va0_m.y, h0a[1]); \
                        h0a[2] = hix2_dot2_u32(pwd0_lo, va0_m.z, h0a[2]); \
                        h0a[3] = hix2_dot2_u32(pwd0_lo, va0_m.w, h0a[3]); \
                        h0b[0] = hix2_dot2_u32(pwd0_lo, va1_m.x, h0b[0]); \
                        h0b[1] = hix2_dot2_u32(pwd0_lo, va1_m.y, h0b[1]); \
                        h0b[2] = hix2_dot2_u32(pwd0_lo, va1_m.z, h0b[2]); \
                        h0b[3] = hix2_dot2_u32(pwd0_lo, va1_m.w, h0b[3]); \
                        h1a[0] = hix2_dot2_u32(pwd1, va0_m.x, h1a[0]); \
                        h1a[1] = hix2_dot2_u32(pwd1, va0_m.y, h1a[1]); \
                        h1a[2] = hix2_dot2_u32(pwd1, va0_m.z, h1a[2]); \
                        h1a[3] = hix2_dot2_u32(pwd1, va0_m.w, h1a[3]); \
                        h1b[0] = hix2_dot2_u32(pwd1, va1_m.x, h1b[0]); \
                        h1b[1] = hix2_dot2_u32(pwd1, va1_m.y, h1b[1]); \
                        h1b[2] = hix2_dot2_u32(pwd1, va1_m.z, h1b[2]); \
                        h1b[3] = hix2_dot2_u32(pwd1, va1_m.w, h1b[3]); \
                        h1a[0] = hix2_dot2_u32(pwd1_lo, va0_m.x, h1a[0]); \
                        h1a[1] = hix2_dot2_u32(pwd1_lo, va0_m.y, h1a[1]); \
                        h1a[2] = hix2_dot2_u32(pwd1_lo, va0_m.z, h1a[2]); \
                        h1a[3] = hix2_dot2_u32(pwd1_lo, va0_m.w, h1a[3]); \
                        h1b[0] = hix2_dot2_u32(pwd1_lo, va1_m.x, h1b[0]); \
                        h1b[1] = hix2_dot2_u32(pwd1_lo, va1_m.y, h1b[1]); \
                        h1b[2] = hix2_dot2_u32(pwd1_lo, va1_m.z, h1b[2]); \
                        h1b[3] = hix2_dot2_u32(pwd1_lo, va1_m.w, h1b[3]); \
                        __builtin_amdgcn_sched_barrier(0); \
                    } while (0)

                #pragma nounroll
                for (uint32_t m_grp = 0u; m_grp < 4u; ++m_grp) {
                    switch (m_grp) {
                        case 0u: QSA_BR4_PV_HALF_STEP(0);  QSA_BR4_PV_HALF_STEP(1);  QSA_BR4_PV_HALF_STEP(2);  QSA_BR4_PV_HALF_STEP(3);  break;
                        case 1u: QSA_BR4_PV_HALF_STEP(4);  QSA_BR4_PV_HALF_STEP(5);  QSA_BR4_PV_HALF_STEP(6);  QSA_BR4_PV_HALF_STEP(7);  break;
                        case 2u: QSA_BR4_PV_HALF_STEP(8);  QSA_BR4_PV_HALF_STEP(9);  QSA_BR4_PV_HALF_STEP(10); QSA_BR4_PV_HALF_STEP(11); break;
                        default: QSA_BR4_PV_HALF_STEP(12); QSA_BR4_PV_HALF_STEP(13); QSA_BR4_PV_HALF_STEP(14); QSA_BR4_PV_HALF_STEP(15); break;
                    }
                }
                #undef QSA_BR4_PV_HALF_STEP
                if (half_d == 0u) {
                    o0_q0 += h0a; o0_q1 += h0b;
                    o1_q0 += h1a; o1_q1 += h1b;
                } else {
                    o0_q2 += h0a; o0_q3 += h0b;
                    o1_q2 += h1a; o1_q3 += h1b;
                }
                __syncthreads();
            }
        } else {
            // RDNA2 INT8: Joint coalesced K + V uint4 global load (V stays in registers across QK^T)
            const uint32_t key = tid >> 3;
            const uint32_t seg = tid & 7u;
            uint4 k0_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k1_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t k_meta_val = 0u;
            if (key < tile_n) {
                const uint64_t k_rec_idx = static_cast<uint64_t>(s_kp[key]);
                G_CPTR(uint8_t) k_rec = kv_pool_bytes + k_rec_idx * 288ull;
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + seg * 32u);
                k0_u4 = k4[0];
                k1_u4 = k4[1];
                k_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + seg * 4u);
            }
            {
                const uint32_t meta_g = seg16 & 7u;
                if (v_key0 < tile_n) {
                    const uint64_t v_rec0_idx = static_cast<uint64_t>(s_kp[v_key0]) + pool_recs;
                    G_CPTR(uint8_t) v_rec0 = kv_pool_bytes + v_rec0_idx * 288ull;
                    v0_u4 = reinterpret_cast<G_CPTR(uint4)>(v_rec0)[seg16];
                    if (seg16 < 8u) {
                        v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec0 + 256u + meta_g * 4u);
                    }
                }
                if (v_key1 < tile_n) {
                    const uint64_t v_rec1_idx = static_cast<uint64_t>(s_kp[v_key1]) + pool_recs;
                    G_CPTR(uint8_t) v_rec1 = kv_pool_bytes + v_rec1_idx * 288ull;
                    v1_u4 = reinterpret_cast<G_CPTR(uint4)>(v_rec1)[seg16];
                    if (seg16 >= 8u) {
                        v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec1 + 256u + meta_g * 4u);
                    }
                }
            }
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBr4Lds::kKI8StrideU32 + seg * 8u]) = k0_u4;
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBr4Lds::kKI8StrideU32 + seg * 8u + 4u]) = k1_u4;
            sKV.s_k_meta_i8[key][seg] = k_meta_val;
            __syncthreads();

            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                float gdot[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                #pragma nounroll
                for (uint32_t half_g = 0u; half_g < 2u; ++half_g) {
                    const uint4 k0_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[kg * QsaPrefillBr4Lds::kKI8StrideU32 + g * 8u + half_g * 4u]);
                    const uint4 k1_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kg + 16u) * QsaPrefillBr4Lds::kKI8StrideU32 + g * 8u + half_g * 4u]);
                    const v4u32 k0_f0 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k0_a.x, k0_a.y));
                    const v4u32 k0_f1 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k0_a.z, k0_a.w));
                    const v4u32 k1_f0 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k1_a.x, k1_a.y));
                    const v4u32 k1_f1 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k1_a.z, k1_a.w));
                    const uint4 q0_0 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg) * kQKStride + g * 32u + half_g * 16u]);
                    const uint4 q0_1 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg) * kQKStride + g * 32u + half_g * 16u + 8u]);
                    const uint4 q1_0 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg + 1u) * kQKStride + g * 32u + half_g * 16u]);
                    const uint4 q1_1 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg + 1u) * kQKStride + g * 32u + half_g * 16u + 8u]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.x, k0_f0[0], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.y, k0_f0[1], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.z, k0_f0[2], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.w, k0_f0[3], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.x, k0_f1[0], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.y, k0_f1[1], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.z, k0_f1[2], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.w, k0_f1[3], gdot[0][0]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.x, k1_f0[0], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.y, k1_f0[1], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.z, k1_f0[2], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.w, k1_f0[3], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.x, k1_f1[0], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.y, k1_f1[1], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.z, k1_f1[2], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.w, k1_f1[3], gdot[0][1]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.x, k0_f0[0], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.y, k0_f0[1], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.z, k0_f0[2], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.w, k0_f0[3], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.x, k0_f1[0], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.y, k0_f1[1], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.z, k0_f1[2], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.w, k0_f1[3], gdot[1][0]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.x, k1_f0[0], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.y, k1_f0[1], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.z, k1_f0[2], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.w, k1_f0[3], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.x, k1_f1[0], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.y, k1_f1[1], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.z, k1_f1[2], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.w, k1_f1[3], gdot[1][1]);
                }
                float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                hix2_unpack_h2_word(sKV.s_k_meta_i8[kg][g], sc0, zp0);
                hix2_unpack_h2_word(sKV.s_k_meta_i8[kg + 16u][g], sc1, zp1);
                const float qs0 = s_q_sum[2u * rg][g];
                const float qs1 = s_q_sum[2u * rg + 1u][g];
                sacc[0][0] = fmaf(gdot[0][0], sc0, fmaf(qs0, zp0, sacc[0][0]));
                sacc[0][1] = fmaf(gdot[0][1], sc1, fmaf(qs0, zp1, sacc[0][1]));
                sacc[1][0] = fmaf(gdot[1][0], sc0, fmaf(qs1, zp0, sacc[1][0]));
                sacc[1][1] = fmaf(gdot[1][1], sc1, fmaf(qs1, zp1, sacc[1][1]));
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();

            float p_f32[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
            const uint8_t km0 = (kg < tile_n) ? s_km[kg] : 0u;
            const uint8_t km1 = (kg + 16u < tile_n) ? s_km[kg + 16u] : 0u;
            const uint32_t tq = (2u * rg) >> 3;
            const bool vis0 = ((km0 >> tq) & 1u) != 0u;
            const bool vis1 = ((km1 >> tq) & 1u) != 0u;
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const float s0 = vis0 ? (sacc[ri][0] * attn_scale_l2) : -INFINITY;
                const float s1 = vis1 ? (sacc[ri][1] * attn_scale_l2) : -INFINITY;
                float mx = fmaxf(s0, s1);
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));
                float p0 = 0.0f, p1 = 0.0f;
                if (mx > -INFINITY) {
                    const float m_new = fmaxf(m_run[ri], mx);
                    const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                    m_run[ri] = m_new;
                    p0 = (s0 == -INFINITY) ? 0.0f : hw_exp2_f32(s0 - m_new);
                    p1 = (s1 == -INFINITY) ? 0.0f : hw_exp2_f32(s1 - m_new);
                    l_run[ri] = l_run[ri] * o_scale + (p0 + p1);
                    if (ri == 0) {
                        o0_q0 *= o_scale; o0_q1 *= o_scale; o0_q2 *= o_scale; o0_q3 *= o_scale;
                    } else {
                        o1_q0 *= o_scale; o1_q1 *= o_scale; o1_q2 *= o_scale; o1_q3 *= o_scale;
                    }
                }
                p_f32[ri][0] = p0;
                p_f32[ri][1] = p1;
            }

            const uint32_t v0w[4] = {v0_u4.x, v0_u4.y, v0_u4.z, v0_u4.w};
            const uint32_t v1w[4] = {v1_u4.x, v1_u4.y, v1_u4.z, v1_u4.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t dp = seg16 * 8u + 2u * j;
                sKV.sV_i8[dp * QsaPrefillBr4Lds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05010400u);
                sKV.sV_i8[(dp + 1u) * QsaPrefillBr4Lds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07030602u);
            }
            sKV.s_v_meta_i8[(seg16 < 8u) ? v_key0 : v_key1][seg16 & 7u] = v_meta_val;
            __syncthreads();

            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                hix2_unpack_h2_word(sKV.s_v_meta_i8[kg][g], sc0, zp0);
                hix2_unpack_h2_word(sKV.s_v_meta_i8[kg + 16u][g], sc1, zp1);

                const uint32_t ps0_a = __float_as_uint(p_f32[0][0] * sc0);
                const uint32_t ps0_b = __float_as_uint(p_f32[0][1] * sc1);
                const uint32_t ps1_a = __float_as_uint(p_f32[1][0] * sc0);
                const uint32_t ps1_b = __float_as_uint(p_f32[1][1] * sc1);

                float z0 = p_f32[0][0] * zp0 + p_f32[0][1] * zp1;
                z0 += hix2_qwen4_dpp_row_xor<1>(z0);
                z0 += hix2_qwen4_dpp_row_xor<2>(z0);
                z0 += hix2_qwen4_dpp_row_xor<4>(z0);
                z0 += hix2_qwen4_dpp_row_xor<8>(z0);

                float z1 = p_f32[1][0] * zp0 + p_f32[1][1] * zp1;
                z1 += hix2_qwen4_dpp_row_xor<1>(z1);
                z1 += hix2_qwen4_dpp_row_xor<2>(z1);
                z1 += hix2_qwen4_dpp_row_xor<4>(z1);
                z1 += hix2_qwen4_dpp_row_xor<8>(z1);

                float g_acc0[2] = {0.0f, 0.0f};
                float g_acc1[2] = {0.0f, 0.0f};
                const uint32_t d_pair = g * 16u + kg;
                #define QSA_BR4_PV_I8_STEP(m_idx, v_word) \
                    do { \
                        const uint2 vi = hix2_qwen4_i8x4_to_fp16x4(v_word); \
                        const float fa0 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps0_a)); \
                        const float fb0 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps0_b)); \
                        const float fa1 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps1_a)); \
                        const float fb1 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps1_b)); \
                        float v0a = 0.0f, v0b = 0.0f, v1a = 0.0f, v1b = 0.0f; \
                        hix2_unpack_h2_word(vi.x, v0a, v0b); \
                        hix2_unpack_h2_word(vi.y, v1a, v1b); \
                        g_acc0[0] = fmaf(fa0, v0a, g_acc0[0]); \
                        g_acc0[0] = fmaf(fb0, v0b, g_acc0[0]); \
                        g_acc0[1] = fmaf(fa0, v1a, g_acc0[1]); \
                        g_acc0[1] = fmaf(fb0, v1b, g_acc0[1]); \
                        g_acc1[0] = fmaf(fa1, v0a, g_acc1[0]); \
                        g_acc1[0] = fmaf(fb1, v0b, g_acc1[0]); \
                        g_acc1[1] = fmaf(fa1, v1a, g_acc1[1]); \
                        g_acc1[1] = fmaf(fb1, v1b, g_acc1[1]); \
                        __builtin_amdgcn_sched_barrier(0); \
                    } while (0)

                #pragma nounroll
                for (uint32_t m_grp = 0u; m_grp < 4u; ++m_grp) {
                    const uint4 vp = *reinterpret_cast<const uint4*>(
                        &sKV.sV_i8[d_pair * QsaPrefillBr4Lds::kVI8StrideU32 + m_grp * 4u]);
                    switch (m_grp) {
                        case 0u: QSA_BR4_PV_I8_STEP(0, vp.x);  QSA_BR4_PV_I8_STEP(1, vp.y);  QSA_BR4_PV_I8_STEP(2, vp.z);  QSA_BR4_PV_I8_STEP(3, vp.w);  break;
                        case 1u: QSA_BR4_PV_I8_STEP(4, vp.x);  QSA_BR4_PV_I8_STEP(5, vp.y);  QSA_BR4_PV_I8_STEP(6, vp.z);  QSA_BR4_PV_I8_STEP(7, vp.w);  break;
                        case 2u: QSA_BR4_PV_I8_STEP(8, vp.x);  QSA_BR4_PV_I8_STEP(9, vp.y);  QSA_BR4_PV_I8_STEP(10, vp.z); QSA_BR4_PV_I8_STEP(11, vp.w); break;
                        default: QSA_BR4_PV_I8_STEP(12, vp.x); QSA_BR4_PV_I8_STEP(13, vp.y); QSA_BR4_PV_I8_STEP(14, vp.z); QSA_BR4_PV_I8_STEP(15, vp.w); break;
                    }
                }
                #undef QSA_BR4_PV_I8_STEP
                const float r0a = g_acc0[0] + z0;
                const float r0b = g_acc0[1] + z0;
                const float r1a = g_acc1[0] + z1;
                const float r1b = g_acc1[1] + z1;
                switch (g) {
                    case 0u: o0_q0[0] += r0a; o0_q0[1] += r0b; o1_q0[0] += r1a; o1_q0[1] += r1b; break;
                    case 1u: o0_q0[2] += r0a; o0_q0[3] += r0b; o1_q0[2] += r1a; o1_q0[3] += r1b; break;
                    case 2u: o0_q1[0] += r0a; o0_q1[1] += r0b; o1_q1[0] += r1a; o1_q1[1] += r1b; break;
                    case 3u: o0_q1[2] += r0a; o0_q1[3] += r0b; o1_q1[2] += r1a; o1_q1[3] += r1b; break;
                    case 4u: o0_q2[0] += r0a; o0_q2[1] += r0b; o1_q2[0] += r1a; o1_q2[1] += r1b; break;
                    case 5u: o0_q2[2] += r0a; o0_q2[3] += r0b; o1_q2[2] += r1a; o1_q2[3] += r1b; break;
                    case 6u: o0_q3[0] += r0a; o0_q3[1] += r0b; o1_q3[0] += r1a; o1_q3[1] += r1b; break;
                    default: o0_q3[2] += r0a; o0_q3[3] += r0b; o1_q3[2] += r1a; o1_q3[3] += r1b; break;
                }
            }
            __syncthreads();
        }
#endif
    }

    // Epilogue
#if defined(HIX2_RDNA3)
    const uint32_t d_col = col;
    if constexpr (!IsSplit) {
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(pm.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto store_gated = [&](uint32_t u_ni, float o_val) __attribute__((always_inline)) {
                const uint32_t d = is_fp16
                    ? ((u_ni >> 1) * 64u + wg_kn * 32u + (u_ni & 1u) * 16u + d_col)
                    : (u_ni * 32u + wg_kn * 16u + d_col);
                const float g0 = hix2_h_bits2f(gate_base[q_off + d]);
                const float sig0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                out_base[q_off + d] = hix2_f2h_bits((o_val * inv_l) * sig0);
            };
            store_gated(0u, o_acc0[i]); store_gated(1u, o_acc1[i]);
            store_gated(2u, o_acc2[i]); store_gated(3u, o_acc3[i]);
            store_gated(4u, o_acc4[i]); store_gated(5u, o_acc5[i]);
            store_gated(6u, o_acc6[i]); store_gated(7u, o_acc7[i]);
        }
    } else {
        G_PTR(float) ml_base = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va);
        G_PTR(float) acc_base = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (wg_kn == 0u && d_col == 0u) {
                ml_base[hs_idx * 2u + 0u] = (l_tot > 0.0f) ? (m_run[i] * kLn2) : -1.0e30f;
                ml_base[hs_idx * 2u + 1u] = l_tot;
            }
            G_PTR(float) dst = acc_base + hs_idx * kD;
            auto store_part = [&](uint32_t u_ni, float o_val) __attribute__((always_inline)) {
                const uint32_t d = is_fp16
                    ? ((u_ni >> 1) * 64u + wg_kn * 32u + (u_ni & 1u) * 16u + d_col)
                    : (u_ni * 32u + wg_kn * 16u + d_col);
                dst[d] = o_val;
            };
            store_part(0u, o_acc0[i]); store_part(1u, o_acc1[i]);
            store_part(2u, o_acc2[i]); store_part(3u, o_acc3[i]);
            store_part(4u, o_acc4[i]); store_part(5u, o_acc5[i]);
            store_part(6u, o_acc6[i]); store_part(7u, o_acc7[i]);
        }
    }
#else
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const uint32_t rr = 2u * rg + static_cast<uint32_t>(ri);
        const uint32_t tq = rr >> 3;
        const uint32_t g = rr & 7u;
        if (tq >= ntok || g >= gqa) continue;
        float l_tot = l_run[ri];
        l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
        const uint32_t h = pm.kh * gqa + g;
        const f32x4 o_c0 = (ri == 0) ? o0_q0 : o1_q0;
        const f32x4 o_c1 = (ri == 0) ? o0_q1 : o1_q1;
        const f32x4 o_c2 = (ri == 0) ? o0_q2 : o1_q2;
        const f32x4 o_c3 = (ri == 0) ? o0_q3 : o1_q3;
        if constexpr (!IsSplit) {
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            if constexpr (is_fp16) {
                auto store_gated_vec = [&](uint32_t off, f32x4 ov) {
                    const uint2 g2 = *reinterpret_cast<G_CPTR(uint2)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off + off);
                    float g0, g1, g2f, g3;
                    hix2_unpack_h2_word(g2.x, g0, g1);
                    hix2_unpack_h2_word(g2.y, g2f, g3);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                    const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                    const uint2 o2 = make_uint2(
                        hix2_pack_h2_bits((ov[0] * inv_l) * s0, (ov[1] * inv_l) * s1),
                        hix2_pack_h2_bits((ov[2] * inv_l) * s2, (ov[3] * inv_l) * s3));
                    *reinterpret_cast<G_PTR(uint2)>(
                        reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off + off) = o2;
                };
                store_gated_vec(kg * 4u, o_c0);
                store_gated_vec(64u + kg * 4u, o_c1);
                store_gated_vec(128u + kg * 4u, o_c2);
                store_gated_vec(192u + kg * 4u, o_c3);
            } else {
                auto store_gated_pair = [&](uint32_t off, float v0, float v1) {
                    const uint32_t g2 = *reinterpret_cast<G_CPTR(uint32_t)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off + off);
                    float g0 = 0.0f, g1 = 0.0f;
                    hix2_unpack_h2_word(g2, g0, g1);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    *reinterpret_cast<G_PTR(uint32_t)>(
                        reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off + off) =
                        hix2_pack_h2_bits((v0 * inv_l) * s0, (v1 * inv_l) * s1);
                };
                store_gated_pair(2u * kg, o_c0[0], o_c0[1]);
                store_gated_pair(32u + 2u * kg, o_c0[2], o_c0[3]);
                store_gated_pair(64u + 2u * kg, o_c1[0], o_c1[1]);
                store_gated_pair(96u + 2u * kg, o_c1[2], o_c1[3]);
                store_gated_pair(128u + 2u * kg, o_c2[0], o_c2[1]);
                store_gated_pair(160u + 2u * kg, o_c2[2], o_c2[3]);
                store_gated_pair(192u + 2u * kg, o_c3[0], o_c3[1]);
                store_gated_pair(224u + 2u * kg, o_c3[2], o_c3[3]);
            }
        } else {
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (kg == 0u) {
                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                ml[0] = (l_tot > 0.0f) ? (m_run[ri] * kLn2) : -1.0e30f;
                ml[1] = l_tot;
            }
            G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kD;
            if constexpr (is_fp16) {
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + kg * 4u) = o_c0;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 64u + kg * 4u) = o_c1;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 128u + kg * 4u) = o_c2;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 192u + kg * 4u) = o_c3;
            } else {
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 2u * kg) = make_float2(o_c0[0], o_c0[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 32u + 2u * kg) = make_float2(o_c0[2], o_c0[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 64u + 2u * kg) = make_float2(o_c1[0], o_c1[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 96u + 2u * kg) = make_float2(o_c1[2], o_c1[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 128u + 2u * kg) = make_float2(o_c2[0], o_c2[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 160u + 2u * kg) = make_float2(o_c2[2], o_c2[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 192u + 2u * kg) = make_float2(o_c3[0], o_c3[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 224u + 2u * kg) = make_float2(o_c3[2], o_c3[3]);
            }
        }
    }
#endif
}

template <bool IsSplit>
__device__ __forceinline__ void hix2_qsa_prefill_br4_impl(
    uint32_t t0,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint32_t kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va) {
    __shared__ QsaPrefillBr4Lds s_lds;
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t p_first = pos_start + t0;
        const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
        const uint32_t n_vis_tot = seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        s_lds.params = {
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va,
            t0, kh, sp, num_splits, m_tokens, pos_start, seq_len_total,
            num_q_heads, num_kv_heads, block_size, compress_ratio, max_sel_blocks,
            use_sparse, attn_scale,
        };
        s_lds.sp_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R };
    }
    __syncthreads();

    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qsa_prefill_br4_core<IsSplit, true>(s_lds);
    } else {
        hix2_qsa_prefill_br4_core<IsSplit, false>(s_lds);
    }
}

// ---------------------------------------------------------------------------
// Wider-Tile BM_Q=16 QSA Prefill (512 threads = 16 waves: 8 wg_m x 2 wg_d)
// 4x Q-tile KV reuse per K/V fetch, register-resident Q (32 VGPRs) & O (64 VGPRs)
// ---------------------------------------------------------------------------

struct alignas(16) QsaPrefillBm16Lds {
    static constexpr uint32_t kBR = 16u;
    static constexpr uint32_t kBC = 32u;
    static constexpr uint32_t kG = 8u;
    static constexpr uint32_t kD = 256u;
    static constexpr uint32_t kRows = kBR * kG; // 128
    static constexpr uint32_t kWaves = 16u;
    static constexpr uint32_t kThreads = 512u;
    static constexpr uint32_t kWinBlks = 2048u;
    static constexpr uint32_t kStepBlks = 512u;
    static constexpr uint32_t kCompCap = 528u;
    static constexpr uint32_t kKStride = 264u;
#if defined(HIX2_RDNA3)
    static constexpr uint32_t kPStride = 40u;
    static constexpr uint32_t kVtStride = 40u;
    union {
        // Phase A (QK^T):
        struct {
            alignas(16) uint16_t sK_half[kBC * kKStride]; // 16,896 B
            alignas(16) uint32_t s_k_meta[kBC][8];      // 1,024 B
        };
        // Phase B (Softmax) & Phase C (PV):
        // sP occupies [0..20,479]; sS and sVt occupy [20,480..40,959] -> completely disjoint!
        struct {
            alignas(16) uint16_t sP[kRows * kPStride];      // 10,240 B
            alignas(16) uint16_t sP_lo[kRows * kPStride];   // 10,240 B
            union {
                alignas(16) float sS[kRows][kBC];           // 16,384 B
                struct {
                    alignas(16) uint16_t sVt[128u * kVtStride];    // 10,240 B
                    alignas(16) uint16_t sVt_lo[128u * kVtStride]; // 10,240 B
                };
            };
        };
    } sKV; // 40,960 B
    alignas(16) float s_q_sum[kRows][8]; // 4,096 B
#else
    static constexpr uint32_t kKI8StrideU32 = 68u;
    static constexpr uint32_t kPStrideF16 = 32u;
    // Disjoint Region A ([0..16,895]: K or P) and Region B ([16,896..49,663]: S0+S1 or V)
    struct {
        union {
            alignas(16) uint16_t sK_half[kBC * kKStride]; // 16,896 B
            struct {
                alignas(16) uint32_t sK_i8[kBC * kKI8StrideU32]; // 8,704 B
                alignas(16) uint32_t s_k_meta_i8[kBC][8];        // 1,024 B
            };
            struct {
                alignas(16) uint16_t sP_hi[kRows][kPStrideF16]; // 8,192 B
                alignas(16) uint16_t sP_lo[kRows][kPStrideF16]; // 8,192 B
            };
            alignas(16) float sP_f32[kRows][kBC]; // 16,384 B
        };
        union {
            struct {
                alignas(16) float sS0[kRows][kBC]; // 16,384 B
                alignas(16) float sS1[kRows][kBC]; // 16,384 B
            };
            // FP16 V: 8 key-pairs x 8 kg_global x 36 dwords (32+4 pad) = 9,216 B
            alignas(16) uint32_t sV_half[8u][8u][36u]; // 9,216 B
            struct {
                alignas(16) uint32_t sV_i8[128u][20u];   // 10,240 B
                alignas(16) uint32_t s_v_meta_i8[kBC][8]; // 1,024 B
            };
        };
    } sKV; // 49,664 B (+ 7,184 B rest = 56,848 B <= 65,536 B)
#endif
    alignas(16) float s_oscale[kRows];                  // 512 B (also holds inv_l in epilogue)
    alignas(16) uint32_t s_blk_mask_u32[kWinBlks / 2u]; // 4,096 B (16 bits/blk)
    uint32_t s_comp_blk[kCompCap];                      // 2,112 B
    uint32_t s_kp[kBC];                                 // 128 B
    uint16_t s_km[kBC];                                 // 64 B
    uint32_t s_wave_scan[kWaves];                       // 64 B
    uint32_t s_tail_sel_u32[8];                         // 32 B (16 blocks x 16 bits)
    QsaPrefillParams params;                            // 128 B
    QsaPrefillSparseState sp_st;                        // 40 B
};

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_core(
    QsaPrefillBm16Lds& s_lds) {
    const QsaPrefillParams& pm = s_lds.params;
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBR = QsaPrefillBm16Lds::kBR;
    constexpr uint32_t kBC = QsaPrefillBm16Lds::kBC;
    constexpr uint32_t kG = QsaPrefillBm16Lds::kG;
    constexpr uint32_t kD = QsaPrefillBm16Lds::kD;
    constexpr uint32_t kThreads = QsaPrefillBm16Lds::kThreads;
    constexpr float kLn2 = 0.6931471805599453f;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t wg_m = wave >> 1;  // 0..7 (16 Q rows = 2 tokens x 8 heads)
    const uint32_t wg_d = wave & 1u;  // 0..1 (128 dims each)
    const uint32_t d_base = wg_d * 128u;
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t ntok = (pm.m_tokens - pm.t0 < kBR) ? (pm.m_tokens - pm.t0) : kBR;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);

    auto& sKV = s_lds.sKV;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

#if defined(HIX2_RDNA3)
    constexpr uint32_t kPStride = QsaPrefillBm16Lds::kPStride;
    constexpr uint32_t kVtStride = QsaPrefillBm16Lds::kVtStride;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t half_w = lane >> 4; // 0: kt=0..3, 1: kt=4..7
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));

    // 1. Compute Q group sums once for INT8 (Q itself streams from RDNA3 256 KB L1 per QK^T step to save 32 VGPRs)
    if constexpr (!is_fp16) {
        const uint32_t rr_abs = wg_m * 16u + lane_rc;
        const uint32_t tq = rr_abs >> 3;
        const uint32_t g = rr_abs & 7u;
        const uint32_t h = pm.kh * gqa + g;
        const bool q_ok = (tq < ntok && g < gqa);
        G_CPTR(uint16_t) q_row_ptr = q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
        auto sum_u4 = [](uint4 v) -> float {
            float s = 0.0f;
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float f0 = 0.0f, f1 = 0.0f;
                hix2_unpack_h2_word(w[p], f0, f1);
                s += f0 + f1;
            }
            return s;
        };
        float qs0 = 0.0f, qs1 = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t kt = half_w * 4u + u;
            uint4 ql = make_uint4(0u, 0u, 0u, 0u);
            uint4 qh = make_uint4(0u, 0u, 0u, 0u);
            if (q_ok) {
                ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
            }
            const float s = sum_u4(ql) + sum_u4(qh);
            if (u < 2u) qs0 += s; else qs1 += s;
        }
        s_lds.s_q_sum[rr_abs][wg_d * 4u + half_w * 2u + 0u] = qs0;
        s_lds.s_q_sum[rr_abs][wg_d * 4u + half_w * 2u + 1u] = qs1;
    }

    hix2_f32x8 o_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc4 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc5 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc6 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc7 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run[8], l_run[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        m_run[ni] = -INFINITY;
        l_run[ni] = 0.0f;
    }
#else
    const uint32_t rg = lane >> 2;  // 0..7 (rows 2*rg, 2*rg+1 inside wg_m)
    const uint32_t kg = lane & 3u;  // 0..3 (32 dims each inside wg_d)
    const uint32_t d_off = d_base + kg * 32u;

    // 1. Compute Q group sums once for INT8 (Q itself streams from L1 per QK^T step to save 32 VGPRs)
    const uint32_t rr0 = wg_m * 16u + 2u * rg;
    const uint32_t rr1 = rr0 + 1u;
    float q0_sum = 0.0f, q1_sum = 0.0f;
    if constexpr (!is_fp16) {
        const uint32_t tq0 = rr0 >> 3, g0 = rr0 & 7u;
        const uint32_t tq1 = rr1 >> 3, g1 = rr1 & 7u;
        G_CPTR(uint16_t) qp0 = q_base + (static_cast<uint64_t>(pm.t0 + tq0) * pm.num_q_heads + pm.kh * gqa + g0) * kD + d_off;
        G_CPTR(uint16_t) qp1 = q_base + (static_cast<uint64_t>(pm.t0 + tq1) * pm.num_q_heads + pm.kh * gqa + g1) * kD + d_off;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint4 q0v = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1v = make_uint4(0u, 0u, 0u, 0u);
            if (tq0 < ntok && g0 < gqa) q0v = reinterpret_cast<G_CPTR(uint4)>(qp0)[u];
            if (tq1 < ntok && g1 < gqa) q1v = reinterpret_cast<G_CPTR(uint4)>(qp1)[u];
            const uint32_t w0[4] = {q0v.x, q0v.y, q0v.z, q0v.w};
            const uint32_t w1[4] = {q1v.x, q1v.y, q1v.z, q1v.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float a0, a1, b0, b1;
                hix2_unpack_h2_word(w0[p], a0, a1);
                hix2_unpack_h2_word(w1[p], b0, b1);
                q0_sum += a0 + a1;
                q1_sum += b0 + b1;
            }
        }
    }

    f32x4 o0_acc[8], o1_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o0_acc[i] = f32x4{0.f, 0.f, 0.f, 0.f};
        o1_acc[i] = f32x4{0.f, 0.f, 0.f, 0.f};
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
#endif

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (pm.use_sparse == 0u) {
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((pm.sp * n_tiles_dense) / pm.num_splits) : 0u;
        dense_hi = IsSplit ? (((pm.sp + 1u) * n_tiles_dense) / pm.num_splits) : n_tiles_dense;
    } else {
        if (tid < 8u) s_lds.s_tail_sel_u32[tid] = 0u;
        __syncthreads();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 16u) {
                        atomicOr(&s_lds.s_tail_sel_u32[b >> 1], (1u << tq) << ((b & 1u) * 16u));
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            __syncthreads();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint16_t full_mask = static_cast<uint16_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                    uint16_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint16_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                QsaPrefillBm16Lds::kBR,
                QsaPrefillBm16Lds::kBC,
                QsaPrefillBm16Lds::kThreads,
                QsaPrefillBm16Lds::kWinBlks,
                QsaPrefillBm16Lds::kStepBlks,
                QsaPrefillBm16Lds::kWaves>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km, s_lds.s_wave_scan,
                s_lds.s_tail_sel_u32, tid);
        }
        if (tile_n == 0u) break;
        __syncthreads();

#if defined(HIX2_RDNA3)
        // 2. Load ALL 32 keys x 256 dims into sK_half (and s_k_meta for INT8) in 1 barrier!
        {
            const uint32_t key = tid >> 4;   // 0..31
            const uint32_t seg = tid & 15u;  // 0..15 (16 dims/seg for INT8, 2x8 dims/seg for FP16)
            if (key < tile_n) {
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[key]);
                if constexpr (is_fp16) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(kv_pool_bytes + rec_idx * 512ull);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = k4[seg];
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = k4[16u + seg];
                } else {
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * 288ull;
                    const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec)[seg];
                    v4u32* dst = reinterpret_cast<v4u32*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u]);
                    dst[0] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k4.x, k4.y));
                    dst[1] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k4.z, k4.w));
                    if ((seg & 1u) == 0u) {
                        const uint32_t grp = seg >> 1;
                        sKV.s_k_meta[key][grp] = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                    }
                }
            } else {
                if constexpr (is_fp16) {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    if ((seg & 1u) == 0u) sKV.s_k_meta[key][seg >> 1] = 0u;
                }
            }
        }
        __syncthreads();

        // 3. QK^T: wg_d=0 computes D=0..127, wg_d=1 computes D=128..255 across all 32 keys
        hix2_f32x8 s_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hix2_f32x8 s_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        {
            const bool lo_half = (lane < 16u);
            auto shfl_u4 = [lo_half](uint4 my_v, uint4& out_a, uint4& out_b) {
                const uint32_t px = hix2_shfl_xor_u32<16>(my_v.x);
                const uint32_t py = hix2_shfl_xor_u32<16>(my_v.y);
                const uint32_t pz = hix2_shfl_xor_u32<16>(my_v.z);
                const uint32_t pw = hix2_shfl_xor_u32<16>(my_v.w);
                out_a = lo_half ? my_v : make_uint4(px, py, pz, pw);
                out_b = lo_half ? make_uint4(px, py, pz, pw) : my_v;
            };

            const uint32_t rr_abs = wg_m * 16u + lane_rc;
            const uint32_t tq = rr_abs >> 3;
            const uint32_t g = rr_abs & 7u;
            const uint32_t h = pm.kh * gqa + g;
            const bool q_ok = (tq < ntok && g < gqa);
            G_CPTR(uint16_t) q_row_ptr = q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto load_shfl_q = [&](uint32_t u, uint4& qa_lo, uint4& qb_lo, uint4& qa_hi, uint4& qb_hi) {
                const uint32_t kt = half_w * 4u + u;
                uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                if (q_ok) {
                    ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                    qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                }
                shfl_u4(ql, qa_lo, qb_lo);
                shfl_u4(qh, qa_hi, qb_hi);
            };

            if constexpr (is_fp16) {
                #pragma nounroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint4 qa_lo, qb_lo, qa_hi, qb_hi;
                    load_shfl_q(u, qa_lo, qb_lo, qa_hi, qb_hi);
                    {
                        const hix2_f16x16 q_frag_a = hix2_wmma_pack_f16x16(
                            v4u32{qa_lo.x, qa_lo.y, qa_lo.z, qa_lo.w},
                            v4u32{qa_hi.x, qa_hi.y, qa_hi.z, qa_hi.w});
                        const uint32_t ka = d_base + u * 16u;
                        const v4u32 k0a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka]);
                        const v4u32 k0a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                        const v4u32 k1a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka]);
                        const v4u32 k1a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                        s_acc0 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k0a_lo, k0a_hi), s_acc0);
                        s_acc1 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k1a_lo, k1a_hi), s_acc1);
                    }
                    {
                        const hix2_f16x16 q_frag_b = hix2_wmma_pack_f16x16(
                            v4u32{qb_lo.x, qb_lo.y, qb_lo.z, qb_lo.w},
                            v4u32{qb_hi.x, qb_hi.y, qb_hi.z, qb_hi.w});
                        const uint32_t kb = d_base + (u + 4u) * 16u;
                        const v4u32 k0b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb]);
                        const v4u32 k0b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                        const v4u32 k1b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb]);
                        const v4u32 k1b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                        s_acc0 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k0b_lo, k0b_hi), s_acc0);
                        s_acc1 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k1b_lo, k1b_hi), s_acc1);
                    }
                }
            } else {
                // INT8: 4 groups of 32 dims inside d_base..d_base+127.
                // Run Pass A (ga) then Pass B (gb) sequentially inside a nounroll g_pair loop (0 v_movrel, 16 VGPRs saved).
                auto load_shfl_q_a = [&](uint32_t u) -> hix2_f16x16 {
                    const uint32_t kt = half_w * 4u + u;
                    uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                    uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                    if (q_ok) {
                        ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                        qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                    }
                    const uint4 qa_lo = lo_half ? ql : make_uint4(
                        hix2_shfl_xor_u32<16>(ql.x), hix2_shfl_xor_u32<16>(ql.y),
                        hix2_shfl_xor_u32<16>(ql.z), hix2_shfl_xor_u32<16>(ql.w));
                    const uint4 qa_hi = lo_half ? qh : make_uint4(
                        hix2_shfl_xor_u32<16>(qh.x), hix2_shfl_xor_u32<16>(qh.y),
                        hix2_shfl_xor_u32<16>(qh.z), hix2_shfl_xor_u32<16>(qh.w));
                    return hix2_wmma_pack_f16x16(
                        v4u32{qa_lo.x, qa_lo.y, qa_lo.z, qa_lo.w},
                        v4u32{qa_hi.x, qa_hi.y, qa_hi.z, qa_hi.w});
                };
                auto load_shfl_q_b = [&](uint32_t u) -> hix2_f16x16 {
                    const uint32_t kt = half_w * 4u + u;
                    uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                    uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                    if (q_ok) {
                        ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                        qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                    }
                    const uint4 qb_lo = lo_half ? make_uint4(
                        hix2_shfl_xor_u32<16>(ql.x), hix2_shfl_xor_u32<16>(ql.y),
                        hix2_shfl_xor_u32<16>(ql.z), hix2_shfl_xor_u32<16>(ql.w)) : ql;
                    const uint4 qb_hi = lo_half ? make_uint4(
                        hix2_shfl_xor_u32<16>(qh.x), hix2_shfl_xor_u32<16>(qh.y),
                        hix2_shfl_xor_u32<16>(qh.z), hix2_shfl_xor_u32<16>(qh.w)) : qh;
                    return hix2_wmma_pack_f16x16(
                        v4u32{qb_lo.x, qb_lo.y, qb_lo.z, qb_lo.w},
                        v4u32{qb_hi.x, qb_hi.y, qb_hi.z, qb_hi.w});
                };
                #pragma nounroll
                for (uint32_t g_pair = 0u; g_pair < 2u; ++g_pair) {
                    {
                        hix2_f32x8 g_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        hix2_f32x8 g_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t u = g_pair * 2u + sub;
                            const hix2_f16x16 q_frag_a = load_shfl_q_a(u);
                            const uint32_t ka = d_base + u * 16u;
                            const v4u32 k0a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka]);
                            const v4u32 k0a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                            const v4u32 k1a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka]);
                            const v4u32 k1a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                            g_acc0 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k0a_lo, k0a_hi), g_acc0);
                            g_acc1 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k1a_lo, k1a_hi), g_acc1);
                        }
                        const uint32_t ga = wg_d * 4u + g_pair;
                        float sc0_a = 0.f, zp0_a = 0.f, sc1_a = 0.f, zp1_a = 0.f;
                        hix2_unpack_h2_word(sKV.s_k_meta[col][ga], sc0_a, zp0_a);
                        hix2_unpack_h2_word(sKV.s_k_meta[16u + col][ga], sc1_a, zp1_a);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            const float qsa = s_lds.s_q_sum[rr][ga];
                            s_acc0[i] = fmaf(g_acc0[i], sc0_a, fmaf(qsa, zp0_a, s_acc0[i]));
                            s_acc1[i] = fmaf(g_acc1[i], sc1_a, fmaf(qsa, zp1_a, s_acc1[i]));
                        }
                    }
                    {
                        hix2_f32x8 g_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        hix2_f32x8 g_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t u = g_pair * 2u + sub;
                            const hix2_f16x16 q_frag_b = load_shfl_q_b(u);
                            const uint32_t kb = d_base + (u + 4u) * 16u;
                            const v4u32 k0b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb]);
                            const v4u32 k0b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                            const v4u32 k1b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb]);
                            const v4u32 k1b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                            g_acc0 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k0b_lo, k0b_hi), g_acc0);
                            g_acc1 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k1b_lo, k1b_hi), g_acc1);
                        }
                        const uint32_t gb = wg_d * 4u + g_pair + 2u;
                        float sc0_b = 0.f, zp0_b = 0.f, sc1_b = 0.f, zp1_b = 0.f;
                        hix2_unpack_h2_word(sKV.s_k_meta[col][gb], sc0_b, zp0_b);
                        hix2_unpack_h2_word(sKV.s_k_meta[16u + col][gb], sc1_b, zp1_b);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            const float qsb = s_lds.s_q_sum[rr][gb];
                            s_acc0[i] = fmaf(g_acc0[i], sc0_b, fmaf(qsb, zp0_b, s_acc0[i]));
                            s_acc1[i] = fmaf(g_acc1[i], sc1_b, fmaf(qsb, zp1_b, s_acc1[i]));
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cross-wg_d reduction & wave-local Softmax (sS and sP are completely disjoint!)
        if (wg_d == 1u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                sKV.sS[rr][col] = s_acc0[i];
                sKV.sS[rr][16u + col] = s_acc1[i];
            }
        }
        __syncthreads();

        if (wg_d == 0u) {
            const uint16_t km0 = (col < tile_n) ? s_km[col] : 0u;
            const uint16_t km1 = (16u + col < tile_n) ? s_km[16u + col] : 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const uint32_t rr = wg_m * 16u + rr_loc;
                const uint32_t tq = rr >> 3;
                const bool vis0 = ((km0 >> tq) & 1u) != 0u;
                const bool vis1 = ((km1 >> tq) & 1u) != 0u;
                const float sv0 = vis0 ? ((s_acc0[i] + sKV.sS[rr][col]) * attn_scale_l2) : -INFINITY;
                const float sv1 = vis1 ? ((s_acc1[i] + sKV.sS[rr][16u + col]) * attn_scale_l2) : -INFINITY;
                float mx = fmaxf(sv0, sv1);
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));

                float p0 = 0.0f, p1 = 0.0f;
                float o_scale = 1.0f;
                if (mx > -INFINITY) {
                    const float m_new = fmaxf(m_run[i], mx);
                    o_scale = (m_run[i] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[i] - m_new);
                    m_run[i] = m_new;
                    p0 = (sv0 == -INFINITY) ? 0.0f : hw_exp2_f32(sv0 - m_new);
                    p1 = (sv1 == -INFINITY) ? 0.0f : hw_exp2_f32(sv1 - m_new);
                    o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                    o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                    o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                    o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
                }
                if (col == 0u) s_lds.s_oscale[rr] = o_scale;

                float ls = p0 + p1;
                ls += hix2_qwen4_dpp_row_xor<1>(ls);
                ls += hix2_qwen4_dpp_row_xor<2>(ls);
                ls += hix2_qwen4_dpp_row_xor<4>(ls);
                ls += hix2_qwen4_dpp_row_xor<8>(ls);
                l_run[i] = l_run[i] * o_scale + ls;

                const uint16_t p0_hi = hix2_f2h_bits(p0);
                const uint16_t p1_hi = hix2_f2h_bits(p1);
                sKV.sP[rr * kPStride + col] = p0_hi;
                sKV.sP[rr * kPStride + 16u + col] = p1_hi;
                if constexpr (!is_fp16) {
                    sKV.sP_lo[rr * kPStride + col] = hix2_f2h_bits(p0 - hix2_h_bits2f(p0_hi));
                    sKV.sP_lo[rr * kPStride + 16u + col] = hix2_f2h_bits(p1 - hix2_h_bits2f(p1_hi));
                }
            }
        }
        __syncthreads();

        if (wg_d == 1u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const float o_scale = s_lds.s_oscale[rr];
                o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
            }
        }

        // 5. PV in 2 chunks of 128 dims (64 dims/wg_d concurrently!)
        {
            const uint32_t key_pair = tid >> 5; // 0..15
            const uint32_t seg = tid & 31u;     // 0..31 (4 dims per seg -> 128 dims)
            const uint32_t k0_idx = 2u * key_pair;
            const uint32_t k1_idx = k0_idx + 1u;
            const bool k0_ok = (k0_idx < tile_n);
            const bool k1_ok = (k1_idx < tile_n);
            const uint64_t r0 = k0_ok ? (static_cast<uint64_t>(s_kp[k0_idx]) + pool_recs) : 0ull;
            const uint64_t r1 = k1_ok ? (static_cast<uint64_t>(s_kp[k1_idx]) + pool_recs) : 0ull;
            const uint32_t d_lds0 = seg * 4u;
            const uint32_t q_row = wg_m * 16u + lane_rc;

            #pragma unroll
            for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
                const uint32_t actual_d = (seg >> 4) * 128u + half_d * 64u + (seg & 15u) * 4u;
                if constexpr (is_fp16) {
                    uint2 va = make_uint2(0u, 0u);
                    uint2 vb = make_uint2(0u, 0u);
                    if (k0_ok) va = *reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + r0 * 512ull + actual_d * 2ull);
                    if (k1_ok) vb = *reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + r1 * 512ull + actual_d * 2ull);
                    const uint32_t vaw[2] = {va.x, va.y};
                    const uint32_t vbw[2] = {vb.x, vb.y};
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t dl = d_lds0 + static_cast<uint32_t>(j) * 2u;
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(vbw[j], vaw[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(vbw[j], vaw[j], 0x07060302u);
                    }
                } else {
                    const uint32_t grp = actual_d >> 5;
                    const uint32_t in_g = actual_d & 31u;
                    uint2 v0_hi = make_uint2(0u, 0u), v0_lo = make_uint2(0u, 0u);
                    uint2 v1_hi = make_uint2(0u, 0u), v1_lo = make_uint2(0u, 0u);
                    if (k0_ok) {
                        G_CPTR(uint8_t) vr0 = kv_pool_bytes + r0 * 288ull;
                        const uint32_t b4 = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + grp * 32u + in_g);
                        const uint32_t m = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + 256u + grp * 4u);
                        hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4, m, v0_hi, v0_lo);
                    }
                    if (k1_ok) {
                        G_CPTR(uint8_t) vr1 = kv_pool_bytes + r1 * 288ull;
                        const uint32_t b4 = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + grp * 32u + in_g);
                        const uint32_t m = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + 256u + grp * 4u);
                        hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4, m, v1_hi, v1_lo);
                    }
                    const uint32_t v0w[2] = {v0_hi.x, v0_hi.y};
                    const uint32_t v1w[2] = {v1_hi.x, v1_hi.y};
                    const uint32_t v0lw[2] = {v0_lo.x, v0_lo.y};
                    const uint32_t v1lw[2] = {v1_lo.x, v1_lo.y};
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t dl = d_lds0 + static_cast<uint32_t>(j) * 2u;
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07060302u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt_lo[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt_lo[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x07060302u);
                    }
                }
                __syncthreads();

                const uint32_t d_off_lds = wg_d * 64u + lane_rc;
                auto& acc_a = (half_d == 0u) ? o_acc0 : o_acc4;
                auto& acc_b = (half_d == 0u) ? o_acc1 : o_acc5;
                auto& acc_c = (half_d == 0u) ? o_acc2 : o_acc6;
                auto& acc_d = (half_d == 0u) ? o_acc3 : o_acc7;
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u + 8u]);
                    const hix2_f16x16 p_frag = hix2_wmma_pack_f16x16(p_lo, p_hi);
                    hix2_f16x16 plo_frag;
                    if constexpr (!is_fp16) {
                        const v4u32 plo_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_lo[q_row * kPStride + ki * 16u]);
                        const v4u32 plo_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_lo[q_row * kPStride + ki * 16u + 8u]);
                        plo_frag = hix2_wmma_pack_f16x16(plo_lo, plo_hi);
                    }
                    auto wmma_tile = [&](uint32_t d_sub, hix2_f32x8& dst) {
                        const v4u32 v_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt[(d_off_lds + d_sub) * kVtStride + ki * 16u]);
                        const v4u32 v_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt[(d_off_lds + d_sub) * kVtStride + ki * 16u + 8u]);
                        const hix2_f16x16 vf = hix2_wmma_pack_f16x16(v_lo, v_hi);
                        dst = hix2_wmma_f32_f16(p_frag, vf, dst);
                        if constexpr (!is_fp16) {
                            dst = hix2_wmma_f32_f16(plo_frag, vf, dst);
                            const v4u32 vlo_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_lo[(d_off_lds + d_sub) * kVtStride + ki * 16u]);
                            const v4u32 vlo_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_lo[(d_off_lds + d_sub) * kVtStride + ki * 16u + 8u]);
                            dst = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(vlo_lo, vlo_hi), dst);
                        }
                    };
                    wmma_tile(0u, acc_a);
                    wmma_tile(16u, acc_b);
                    wmma_tile(32u, acc_c);
                    wmma_tile(48u, acc_d);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }
        }
#else
        // RDNA2 (512 threads = 16 waves: 8 wg_m x 2 wg_d)
        // 2. Load K[32][256] into LDS in 1 barrier
        {
            const uint32_t key = tid >> 4;   // 0..31
            const uint32_t seg = tid & 15u;  // 0..15
            if (key < tile_n) {
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[key]);
                if constexpr (is_fp16) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(kv_pool_bytes + rec_idx * 512ull);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = k4[seg];
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = k4[16u + seg];
                } else {
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * 288ull;
                    *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 4u]) =
                        reinterpret_cast<G_CPTR(uint4)>(k_rec)[seg];
                    if ((seg & 1u) == 0u) {
                        const uint32_t grp = seg >> 1;
                        sKV.s_k_meta_i8[key][grp] = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                    }
                }
            } else {
                if constexpr (is_fp16) {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 4u]) = make_uint4(0u, 0u, 0u, 0u);
                    if ((seg & 1u) == 0u) sKV.s_k_meta_i8[key][seg >> 1] = 0u;
                }
            }
        }
        __syncthreads();

        // 3. QK^T: 8 key-blocks of 4 keys -> reduce across 4 kg lanes -> store directly into sS0/sS1 (0 score VGPRs!)
        {
            const uint32_t grp = wg_d * 4u + kg;
            const uint32_t tq0 = rr0 >> 3, g0 = rr0 & 7u;
            const uint32_t tq1 = rr1 >> 3, g1 = rr1 & 7u;
            G_CPTR(uint16_t) qp0 = q_base + (static_cast<uint64_t>(pm.t0 + tq0) * pm.num_q_heads + pm.kh * gqa + g0) * kD + d_off;
            G_CPTR(uint16_t) qp1 = q_base + (static_cast<uint64_t>(pm.t0 + tq1) * pm.num_q_heads + pm.kh * gqa + g1) * kD + d_off;
            #pragma nounroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f};
                float d1[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma nounroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint4 q0_u = make_uint4(0u, 0u, 0u, 0u);
                    uint4 q1_u = make_uint4(0u, 0u, 0u, 0u);
                    if (tq0 < ntok && g0 < gqa) q0_u = reinterpret_cast<G_CPTR(uint4)>(qp0)[u];
                    if (tq1 < ntok && g1 < gqa) q1_u = reinterpret_cast<G_CPTR(uint4)>(qp1)[u];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t key = kb * 4u + j;
                        if constexpr (is_fp16) {
                            const uint4 kv = *reinterpret_cast<const uint4*>(
                                &sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + d_off + u * 8u]);
                            d0[j] = hix2_dot2_u32(q0_u.x, kv.x, d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.y, kv.y, d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.z, kv.z, d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.w, kv.w, d0[j]);
                            d1[j] = hix2_dot2_u32(q1_u.x, kv.x, d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.y, kv.y, d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.z, kv.z, d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.w, kv.w, d1[j]);
                        } else {
                            const uint2 ka2 = *reinterpret_cast<const uint2*>(
                                &sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + grp * 8u + u * 2u]);
                            const v4u32 kf = hix2_qwen4_i8x8_to_fp16x8(ka2);
                            d0[j] = hix2_dot2_u32(q0_u.x, kf[0], d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.y, kf[1], d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.z, kf[2], d0[j]);
                            d0[j] = hix2_dot2_u32(q0_u.w, kf[3], d0[j]);
                            d1[j] = hix2_dot2_u32(q1_u.x, kf[0], d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.y, kf[1], d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.z, kf[2], d1[j]);
                            d1[j] = hix2_dot2_u32(q1_u.w, kf[3], d1[j]);
                        }
                    }
                }
                if constexpr (!is_fp16) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t key = kb * 4u + j;
                        float k_sc = 0.0f, k_zp = 0.0f;
                        hix2_unpack_h2_word(sKV.s_k_meta_i8[key][grp], k_sc, k_zp);
                        d0[j] = fmaf(d0[j], k_sc, q0_sum * k_zp);
                        d1[j] = fmaf(d1[j], k_sc, q1_sum * k_zp);
                    }
                }
                // Reduce 4 keys across kg=0..3 so lane kg holds key (kb * 4 + kg)
                auto reduce_4_to_1 = [&](float (&arr)[4]) -> float {
                    const float p0 = hix2_shfl_xor_f32<2>(arr[0]);
                    const float p1 = hix2_shfl_xor_f32<2>(arr[1]);
                    const float p2 = hix2_shfl_xor_f32<2>(arr[2]);
                    const float p3 = hix2_shfl_xor_f32<2>(arr[3]);
                    const float a0 = ((kg & 2u) == 0u) ? (arr[0] + p0) : (arr[2] + p2);
                    const float a1 = ((kg & 2u) == 0u) ? (arr[1] + p1) : (arr[3] + p3);
                    const float q0 = hix2_shfl_xor_f32<1>(a0);
                    const float q1 = hix2_shfl_xor_f32<1>(a1);
                    return ((kg & 1u) == 0u) ? (a0 + q0) : (a1 + q1);
                };
                const float r0 = reduce_4_to_1(d0);
                const float r1 = reduce_4_to_1(d1);
                const uint32_t k0 = kb * 4u + kg;
                if (wg_d == 0u) {
                    sKV.sS0[rr0][k0] = r0;
                    sKV.sS0[rr1][k0] = r1;
                } else {
                    sKV.sS1[rr0][k0] = r0;
                    sKV.sS1[rr1][k0] = r1;
                }
            }
        }
        __syncthreads();

        // 4. Cross-wg_d reduction & Softmax (Region A sP and Region B sS0/sS1 are completely disjoint!)
        if (wg_d == 0u) {
            auto softmax_row = [&](uint32_t rr, float& m_r, float& l_r, f32x4 (&o_r)[8]) {
                const uint32_t tq = rr >> 3;
                float mx = -INFINITY;
                #pragma nounroll
                for (uint32_t kb = 0u; kb < 8u; ++kb) {
                    const uint32_t k0 = kb * 4u + kg;
                    if ((k0 < tile_n) && (((s_km[k0] >> tq) & 1u) != 0u)) {
                        const float sv = (sKV.sS0[rr][k0] + sKV.sS1[rr][k0]) * attn_scale_l2;
                        mx = fmaxf(mx, sv);
                    }
                }
                mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
                mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));

                float o_scale = 1.0f;
                float ls = 0.0f;
                if (mx > -INFINITY) {
                    const float m_new = fmaxf(m_r, mx);
                    o_scale = (m_r == -INFINITY) ? 0.0f : hw_exp2_f32(m_r - m_new);
                    m_r = m_new;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_r[i] *= o_scale;
                    #pragma nounroll
                    for (uint32_t kb = 0u; kb < 8u; ++kb) {
                        const uint32_t k0 = kb * 4u + kg;
                        float p0 = 0.0f;
                        if ((k0 < tile_n) && (((s_km[k0] >> tq) & 1u) != 0u)) {
                            const float sv = (sKV.sS0[rr][k0] + sKV.sS1[rr][k0]) * attn_scale_l2;
                            p0 = hw_exp2_f32(sv - m_new);
                        }
                        ls += p0;
                        if constexpr (is_fp16) {
                            const uint16_t p0h = hix2_f2h_bits(p0);
                            sKV.sP_hi[rr][k0] = p0h;
                            sKV.sP_lo[rr][k0] = hix2_f2h_bits(p0 - hix2_h_bits2f(p0h));
                        } else {
                            sKV.sP_f32[rr][k0] = p0;
                        }
                    }
                    ls += hix2_shfl_xor_f32<1>(ls);
                    ls += hix2_shfl_xor_f32<2>(ls);
                    l_r = l_r * o_scale + ls;
                } else {
                    #pragma nounroll
                    for (uint32_t kb = 0u; kb < 8u; ++kb) {
                        const uint32_t k0 = kb * 4u + kg;
                        if constexpr (is_fp16) {
                            sKV.sP_hi[rr][k0] = 0u;
                            sKV.sP_lo[rr][k0] = 0u;
                        } else {
                            sKV.sP_f32[rr][k0] = 0.0f;
                        }
                    }
                }
                if (kg == 0u) s_lds.s_oscale[rr] = o_scale;
            };
            softmax_row(rr0, m_run[0], l_run[0], o0_acc);
            softmax_row(rr1, m_run[1], l_run[1], o1_acc);
        }
        __syncthreads();

        if (wg_d == 1u) {
            const float os0 = s_lds.s_oscale[rr0];
            const float os1 = s_lds.s_oscale[rr1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o0_acc[i] *= os0;
                o1_acc[i] *= os1;
            }
        }

        // 5. PV on RDNA2
        if constexpr (is_fp16) {
            // 2 chunks of 16 keys (8 key-pairs) across all 256 dims simultaneously
            const uint32_t m = tid >> 6;   // 0..7
            const uint32_t d4 = tid & 63u; // 0..63 (4 dims each = 256 dims)
            const uint32_t kg_g = wg_d * 4u + kg;

            #pragma nounroll
            for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
                const uint32_t ka = k_half * 16u + 2u * m;
                const uint32_t kb = ka + 1u;
                uint2 va = make_uint2(0u, 0u);
                uint2 vb = make_uint2(0u, 0u);
                if (ka < tile_n) {
                    va = reinterpret_cast<G_CPTR(uint2)>(
                        kv_pool_bytes + (static_cast<uint64_t>(s_kp[ka]) + pool_recs) * 512ull)[d4];
                }
                if (kb < tile_n) {
                    vb = reinterpret_cast<G_CPTR(uint2)>(
                        kv_pool_bytes + (static_cast<uint64_t>(s_kp[kb]) + pool_recs) * 512ull)[d4];
                }
                const uint32_t p0 = __builtin_amdgcn_perm(vb.x, va.x, 0x05040100u);
                const uint32_t p1 = __builtin_amdgcn_perm(vb.x, va.x, 0x07060302u);
                const uint32_t p2 = __builtin_amdgcn_perm(vb.y, va.y, 0x05040100u);
                const uint32_t p3 = __builtin_amdgcn_perm(vb.y, va.y, 0x07060302u);
                *reinterpret_cast<uint4*>(&sKV.sV_half[m][d4 >> 3][(d4 & 7u) * 4u]) = make_uint4(p0, p1, p2, p3);
                __syncthreads();

                #pragma nounroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    const uint32_t pw0h = *reinterpret_cast<const uint32_t*>(&sKV.sP_hi[rr0][k_half * 16u + mi * 2u]);
                    const uint32_t pw0l = *reinterpret_cast<const uint32_t*>(&sKV.sP_lo[rr0][k_half * 16u + mi * 2u]);
                    const uint32_t pw1h = *reinterpret_cast<const uint32_t*>(&sKV.sP_hi[rr1][k_half * 16u + mi * 2u]);
                    const uint32_t pw1l = *reinterpret_cast<const uint32_t*>(&sKV.sP_lo[rr1][k_half * 16u + mi * 2u]);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint4 vw = *reinterpret_cast<const uint4*>(&sKV.sV_half[mi][kg_g][i * 4u]);
                        o0_acc[i][0] = hix2_dot2_u32(pw0h, vw.x, o0_acc[i][0]);
                        o0_acc[i][1] = hix2_dot2_u32(pw0h, vw.y, o0_acc[i][1]);
                        o0_acc[i][2] = hix2_dot2_u32(pw0h, vw.z, o0_acc[i][2]);
                        o0_acc[i][3] = hix2_dot2_u32(pw0h, vw.w, o0_acc[i][3]);
                        o0_acc[i][0] = hix2_dot2_u32(pw0l, vw.x, o0_acc[i][0]);
                        o0_acc[i][1] = hix2_dot2_u32(pw0l, vw.y, o0_acc[i][1]);
                        o0_acc[i][2] = hix2_dot2_u32(pw0l, vw.z, o0_acc[i][2]);
                        o0_acc[i][3] = hix2_dot2_u32(pw0l, vw.w, o0_acc[i][3]);

                        o1_acc[i][0] = hix2_dot2_u32(pw1h, vw.x, o1_acc[i][0]);
                        o1_acc[i][1] = hix2_dot2_u32(pw1h, vw.y, o1_acc[i][1]);
                        o1_acc[i][2] = hix2_dot2_u32(pw1h, vw.z, o1_acc[i][2]);
                        o1_acc[i][3] = hix2_dot2_u32(pw1h, vw.w, o1_acc[i][3]);
                        o1_acc[i][0] = hix2_dot2_u32(pw1l, vw.x, o1_acc[i][0]);
                        o1_acc[i][1] = hix2_dot2_u32(pw1l, vw.y, o1_acc[i][1]);
                        o1_acc[i][2] = hix2_dot2_u32(pw1l, vw.z, o1_acc[i][2]);
                        o1_acc[i][3] = hix2_dot2_u32(pw1l, vw.w, o1_acc[i][3]);
                    }
                }
                __syncthreads();
            }
        } else {
            // RDNA2 INT8 PV: all 512 threads load V_i8 in parallel (uint4 each), swap via shfl_xor<16>,
            // transpose into sV_i8[128][20], then each lane computes its 1 exact 32-dim group!
            const uint32_t k_pair = tid >> 5;       // 0..15
            const uint32_t which_k = (tid >> 4) & 1u; // 0: k_pair, 1: k_pair+16
            const uint32_t seg16 = tid & 15u;       // 0..15 (16B per seg = 256B)
            const uint32_t v_key = k_pair + which_k * 16u;
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t v_meta_val = 0u;
            if (v_key < tile_n) {
                const uint64_t vr_idx = static_cast<uint64_t>(s_kp[v_key]) + pool_recs;
                G_CPTR(uint8_t) v_rec = kv_pool_bytes + vr_idx * 288ull;
                v_my = reinterpret_cast<G_CPTR(uint4)>(v_rec)[seg16];
                if (seg16 < 8u) {
                    v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + seg16 * 4u);
                }
            }
            const uint32_t px = hix2_shfl_xor_u32<16>(v_my.x);
            const uint32_t py = hix2_shfl_xor_u32<16>(v_my.y);
            const uint32_t pz = hix2_shfl_xor_u32<16>(v_my.z);
            const uint32_t pw = hix2_shfl_xor_u32<16>(v_my.w);
            if (which_k == 0u) {
                const uint32_t v0w[4] = {v_my.x, v_my.y, v_my.z, v_my.w};
                const uint32_t v1w[4] = {px, py, pz, pw};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t dp = seg16 * 8u + 2u * j;
                    sKV.sV_i8[dp][k_pair] = __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05010400u);
                    sKV.sV_i8[dp + 1u][k_pair] = __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07030602u);
                }
            }
            if (seg16 < 8u) {
                sKV.s_v_meta_i8[v_key][seg16] = v_meta_val;
            }
            __syncthreads();

            const uint32_t grp = wg_d * 4u + kg;
            float z0 = 0.0f, z1 = 0.0f;
            #pragma nounroll
            for (uint32_t m_grp = 0u; m_grp < 4u; ++m_grp) {
                uint32_t ps0_hi[4], ps0_lo[4], ps1_hi[4], ps1_lo[4];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t kp = m_grp * 4u + s;
                    float sc_a = 0.0f, zp_a = 0.0f, sc_b = 0.0f, zp_b = 0.0f;
                    hix2_unpack_h2_word(sKV.s_v_meta_i8[kp][grp], sc_a, zp_a);
                    hix2_unpack_h2_word(sKV.s_v_meta_i8[kp + 16u][grp], sc_b, zp_b);
                    const float p0a = sKV.sP_f32[rr0][kp];
                    const float p0b = sKV.sP_f32[rr0][kp + 16u];
                    const float p1a = sKV.sP_f32[rr1][kp];
                    const float p1b = sKV.sP_f32[rr1][kp + 16u];
                    z0 = fmaf(p0a, zp_a, fmaf(p0b, zp_b, z0));
                    z1 = fmaf(p1a, zp_a, fmaf(p1b, zp_b, z1));
                    const float f0a = p0a * sc_a, f0b = p0b * sc_b;
                    const float f1a = p1a * sc_a, f1b = p1b * sc_b;
                    ps0_hi[s] = hix2_pack_h2_bits(f0a, f0b);
                    float h0a = 0.f, h0b = 0.f;
                    hix2_unpack_h2_word(ps0_hi[s], h0a, h0b);
                    ps0_lo[s] = hix2_pack_h2_bits(f0a - h0a, f0b - h0b);

                    ps1_hi[s] = hix2_pack_h2_bits(f1a, f1b);
                    float h1a = 0.f, h1b = 0.f;
                    hix2_unpack_h2_word(ps1_hi[s], h1a, h1b);
                    ps1_lo[s] = hix2_pack_h2_bits(f1a - h1a, f1b - h1b);
                }

                #pragma unroll
                for (uint32_t d_i = 0u; d_i < 8u; ++d_i) {
                    const uint32_t dp0 = grp * 16u + 2u * d_i;
                    const uint4 vp0 = *reinterpret_cast<const uint4*>(&sKV.sV_i8[dp0][m_grp * 4u]);
                    const uint4 vp1 = *reinterpret_cast<const uint4*>(&sKV.sV_i8[dp0 + 1u][m_grp * 4u]);
                    const uint32_t vw0[4] = {vp0.x, vp0.y, vp0.z, vp0.w};
                    const uint32_t vw1[4] = {vp1.x, vp1.y, vp1.z, vp1.w};
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint2 vi0 = hix2_qwen4_i8x4_to_fp16x4(vw0[s]);
                        const uint2 vi1 = hix2_qwen4_i8x4_to_fp16x4(vw1[s]);
                        o0_acc[d_i][0] = hix2_dot2_u32(ps0_hi[s], vi0.x, o0_acc[d_i][0]);
                        o0_acc[d_i][1] = hix2_dot2_u32(ps0_hi[s], vi0.y, o0_acc[d_i][1]);
                        o0_acc[d_i][2] = hix2_dot2_u32(ps0_hi[s], vi1.x, o0_acc[d_i][2]);
                        o0_acc[d_i][3] = hix2_dot2_u32(ps0_hi[s], vi1.y, o0_acc[d_i][3]);
                        o0_acc[d_i][0] = hix2_dot2_u32(ps0_lo[s], vi0.x, o0_acc[d_i][0]);
                        o0_acc[d_i][1] = hix2_dot2_u32(ps0_lo[s], vi0.y, o0_acc[d_i][1]);
                        o0_acc[d_i][2] = hix2_dot2_u32(ps0_lo[s], vi1.x, o0_acc[d_i][2]);
                        o0_acc[d_i][3] = hix2_dot2_u32(ps0_lo[s], vi1.y, o0_acc[d_i][3]);

                        o1_acc[d_i][0] = hix2_dot2_u32(ps1_hi[s], vi0.x, o1_acc[d_i][0]);
                        o1_acc[d_i][1] = hix2_dot2_u32(ps1_hi[s], vi0.y, o1_acc[d_i][1]);
                        o1_acc[d_i][2] = hix2_dot2_u32(ps1_hi[s], vi1.x, o1_acc[d_i][2]);
                        o1_acc[d_i][3] = hix2_dot2_u32(ps1_hi[s], vi1.y, o1_acc[d_i][3]);
                        o1_acc[d_i][0] = hix2_dot2_u32(ps1_lo[s], vi0.x, o1_acc[d_i][0]);
                        o1_acc[d_i][1] = hix2_dot2_u32(ps1_lo[s], vi0.y, o1_acc[d_i][1]);
                        o1_acc[d_i][2] = hix2_dot2_u32(ps1_lo[s], vi1.x, o1_acc[d_i][2]);
                        o1_acc[d_i][3] = hix2_dot2_u32(ps1_lo[s], vi1.y, o1_acc[d_i][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o0_acc[i][0] += z0; o0_acc[i][1] += z0; o0_acc[i][2] += z0; o0_acc[i][3] += z0;
                o1_acc[i][0] += z1; o1_acc[i][1] += z1; o1_acc[i][2] += z1; o1_acc[i][3] += z1;
            }
            __syncthreads();
        }
#endif
    }

    // Epilogue: store final gated FP16 output or split partials
#if defined(HIX2_RDNA3)
    if constexpr (!IsSplit) {
        if (wg_d == 0u && col == 0u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                s_lds.s_oscale[rr] = (l_run[i] > 0.0f) ? __builtin_amdgcn_rcpf(l_run[i]) : 0.0f;
            }
        }
        __syncthreads();
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(pm.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const float inv_l = s_lds.s_oscale[rr];
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto store_gated = [&](uint32_t n_idx, float o_val) {
                const uint32_t d = d_base + n_idx * 16u + col;
                const float g0 = hix2_h_bits2f(gate_base[q_off + d]);
                const float sig0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                out_base[q_off + d] = hix2_f2h_bits((o_val * inv_l) * sig0);
            };
            store_gated(0u, o_acc0[i]); store_gated(1u, o_acc1[i]);
            store_gated(2u, o_acc2[i]); store_gated(3u, o_acc3[i]);
            store_gated(4u, o_acc4[i]); store_gated(5u, o_acc5[i]);
            store_gated(6u, o_acc6[i]); store_gated(7u, o_acc7[i]);
        }
    } else {
        G_PTR(float) ml_base = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va);
        G_PTR(float) acc_base = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (wg_d == 0u && col == 0u) {
                ml_base[hs_idx * 2u + 0u] = (l_run[i] > 0.0f) ? (m_run[i] * kLn2) : -1.0e30f;
                ml_base[hs_idx * 2u + 1u] = l_run[i];
            }
            G_PTR(float) dst = acc_base + hs_idx * kD;
            dst[d_base + 0u + col] = o_acc0[i];
            dst[d_base + 16u + col] = o_acc1[i];
            dst[d_base + 32u + col] = o_acc2[i];
            dst[d_base + 48u + col] = o_acc3[i];
            dst[d_base + 64u + col] = o_acc4[i];
            dst[d_base + 80u + col] = o_acc5[i];
            dst[d_base + 96u + col] = o_acc6[i];
            dst[d_base + 112u + col] = o_acc7[i];
        }
    }
#else
    if constexpr (!IsSplit) {
        if (wg_d == 0u && kg == 0u) {
            s_lds.s_oscale[rr0] = (l_run[0] > 0.0f) ? __builtin_amdgcn_rcpf(l_run[0]) : 0.0f;
            s_lds.s_oscale[rr1] = (l_run[1] > 0.0f) ? __builtin_amdgcn_rcpf(l_run[1]) : 0.0f;
        }
        __syncthreads();
        auto store_row = [&](uint32_t rr, const f32x4 (&o_r)[8]) {
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) return;
            const uint32_t h = pm.kh * gqa + g;
            const float inv_l = s_lds.s_oscale[rr];
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + d_off;
            G_CPTR(uint2) gate2 = reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off);
            G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 g2 = gate2[i];
                float g0, g1, g2f, g3;
                hix2_unpack_h2_word(g2.x, g0, g1);
                hix2_unpack_h2_word(g2.y, g2f, g3);
                const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                out2[i] = make_uint2(
                    hix2_pack_h2_bits((o_r[i][0] * inv_l) * s0, (o_r[i][1] * inv_l) * s1),
                    hix2_pack_h2_bits((o_r[i][2] * inv_l) * s2, (o_r[i][3] * inv_l) * s3));
            }
        };
        store_row(rr0, o0_acc);
        store_row(rr1, o1_acc);
    } else {
        auto store_split_row = [&](uint32_t rr, float m_r, float l_r, const f32x4 (&o_r)[8]) {
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) return;
            const uint32_t h = pm.kh * gqa + g;
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (wg_d == 0u && kg == 0u) {
                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                ml[0] = (l_r > 0.0f) ? (m_r * kLn2) : -1.0e30f;
                ml[1] = l_r;
            }
            G_PTR(f32x4) acc_dst = reinterpret_cast<G_PTR(f32x4)>(
                reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kD + d_off);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_dst[i] = o_r[i];
            }
        };
        store_split_row(rr0, m_run[0], l_run[0], o0_acc);
        store_split_row(rr1, m_run[1], l_run[1], o1_acc);
    }
#endif
}

template <bool IsSplit>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_impl(
    uint32_t t0,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint32_t kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va) {
    __shared__ QsaPrefillBm16Lds s_lds;
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t p_first = pos_start + t0;
        const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
        const uint32_t n_vis_tot = seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        s_lds.params = {
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va,
            t0, kh, sp, num_splits, m_tokens, pos_start, seq_len_total,
            num_q_heads, num_kv_heads, block_size, compress_ratio, max_sel_blocks,
            use_sparse, attn_scale,
        };
        s_lds.sp_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R };
    }
    __syncthreads();

    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qsa_prefill_bm16_core<IsSplit, true>(s_lds);
    } else {
        hix2_qsa_prefill_bm16_core<IsSplit, false>(s_lds);
    }
}
