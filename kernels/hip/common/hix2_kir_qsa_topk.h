#pragma once
// HIX2-KIR Megakernel-Friendly Uint16 Radix Top-K Select & Half-Wave Helpers.
//
// Zero static __shared__ allocations: all scratch lives in the caller-supplied
// KirQsaTopkU16Lds struct (16 KiB union — fits inside MegaSmem's existing 26 KiB
// union with zero LDS growth).
//
// Replaces scalar 32-bit multi-pass hix2_radix_topk_compact_u32_256 (10 passes
// over 256 KiB at 256K ctx) with 2 vectorized uint4 passes over 128 KiB using
// direct LDS histogram atomics and single-barrier atomic scatter.

#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"

namespace hix2_kir {

static constexpr uint32_t kKirQsaTopkCandCap = 2048u;

struct KirQsaTopkU16Lds {
    union {
        uint32_t s_hist_p1[2][2048];  // 16 KiB
        struct {
            uint32_t s_hist_lds[2][16];
            uint32_t s_cand_idx[kKirQsaTopkCandCap];   // 8 KiB
            uint16_t s_cand_key[kKirQsaTopkCandCap];   // 4 KiB
        } lds;
    } u;
    uint32_t s_bkt0;
    uint32_t s_gt0_tot;
    uint32_t s_cand0_tot;
    uint32_t s_thresh;
    uint32_t s_prefix_ok;
    uint32_t s_gt_cnt;
    uint32_t s_cand_cnt;
    uint32_t s_gt_c_cnt;
    uint32_t s_eq_c_cnt;
    uint32_t s_wave_scan2[2][8];
};

__device__ __forceinline__ float kir_qsa_half_wave_sum_f32(float v) {
#if defined(HIX2_RDNA)
    float t;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
#else
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
#endif
}

__device__ __forceinline__ float kir_qsa_dot4_h2_u4(uint4 qv, uint4 kv) {
    float d = kir_dot2_f16(qv.x, kv.x, 0.0f);
    d = kir_dot2_f16(qv.y, kv.y, d);
    d = kir_dot2_f16(qv.z, kv.z, d);
    return kir_dot2_f16(qv.w, kv.w, d);
}

__device__ __forceinline__ uint16_t kir_qsa_nonneg_f32_to_u16(float v) {
    const float c = (v > 0.0f) ? ((v > 65504.0f) ? 65504.0f : v) : 0.0f;
    return hix2_f2h_bits(c);
}

__device__ __forceinline__ void kir_qsa_topk_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void kir_qsa_topk_sort_u32_asc_256(
    G_PTR(uint32_t) sel_blocks,
    uint32_t count,
    uint32_t tid,
    uint32_t* s_buf,
    uint32_t buf_cap) {
    if (count <= 1u || count > buf_cap) return;
    __threadfence_block();
    kir_qsa_topk_lds_barrier();
    uint32_t n_pad = 1u;
    while (n_pad < count && n_pad < buf_cap) n_pad <<= 1;
    for (uint32_t i = tid; i < n_pad; i += 256u) {
        s_buf[i] = (i < count) ? sel_blocks[i] : 0xFFFFFFFFu;
    }
    kir_qsa_topk_lds_barrier();
    const uint32_t half_n = n_pad >> 1;
    for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t lo_mask = j - 1u;
            for (uint32_t p = tid; p < half_n; p += 256u) {
                const uint32_t i = ((p & ~lo_mask) << 1) | (p & lo_mask);
                const uint32_t ixj = i | j;
                const uint32_t a = s_buf[i];
                const uint32_t b = s_buf[ixj];
                const bool asc = ((i & k) == 0u);
                if ((a > b) == asc) {
                    s_buf[i] = b;
                    s_buf[ixj] = a;
                }
            }
            kir_qsa_topk_lds_barrier();
        }
    }
    for (uint32_t i = tid; i < count; i += 256u) {
        sel_blocks[i] = s_buf[i];
    }
}

__device__ __forceinline__ void kir_qsa_topk_exc_scan_pair_256(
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
    kir_qsa_topk_lds_barrier();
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
    kir_qsa_topk_lds_barrier();
    if (tot0_out != nullptr) *tot0_out = tot0;
    if (tot1_out != nullptr) *tot1_out = tot1;
    exc0 = base0 + w0 - v0;
    exc1 = base1 + w1 - v1;
}

__device__ __forceinline__ void kir_qsa_radix_topk_compact_u16_256(
    G_CPTR(uint16_t) scores_u16,
    uint32_t n_vis,
    uint32_t max_sel,
    uint32_t tid,
    G_PTR(uint32_t) sel_blocks,
    G_PTR(uint32_t) sel_counts,
    KirQsaTopkU16Lds& s) {
    if (max_sel == 0u) {
        if (tid == 0u) sel_counts[0] = 0u;
        return;
    }
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }

    const uint32_t w_half = tid >> 7;
    const uint32_t align_u16 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(scores_u16) >> 1) & 7ull);
    const uint32_t head_raw = (8u - align_u16) & 7u;
    const uint32_t lead = (head_raw < n_vis) ? head_raw : n_vis;
    const uint32_t n_vec8 = (n_vis - lead) >> 3;
    const uint32_t tail0 = lead + (n_vec8 << 3);
    const uint32_t n_vec_full2 = n_vec8 & ~511u;
    const uint32_t n_vec_round = (n_vec8 + 255u) & ~255u;
    G_CPTR(uint4) scores_v4 = reinterpret_cast<G_CPTR(uint4)>(scores_u16 + lead);

    auto hist_p1_full = [&](uint4 v) __attribute__((always_inline)) {
        uint32_t* h = s.u.s_hist_p1[w_half];
        atomicAdd(&h[(v.x >> 4) & 2047u], 1u);
        atomicAdd(&h[(v.x >> 20) & 2047u], 1u);
        atomicAdd(&h[(v.y >> 4) & 2047u], 1u);
        atomicAdd(&h[(v.y >> 20) & 2047u], 1u);
        atomicAdd(&h[(v.z >> 4) & 2047u], 1u);
        atomicAdd(&h[(v.z >> 20) & 2047u], 1u);
        atomicAdd(&h[(v.w >> 4) & 2047u], 1u);
        atomicAdd(&h[(v.w >> 20) & 2047u], 1u);
    };

    for (uint32_t b = tid; b < 4096u; b += 256u) {
        s.u.s_hist_p1[b >> 11][b & 2047u] = 0u;
    }
    if (tid == 0u) {
        s.s_gt_cnt = 0u;
        s.s_cand_cnt = 0u;
        s.s_gt_c_cnt = 0u;
        s.s_eq_c_cnt = 0u;
    }
    kir_qsa_topk_lds_barrier();

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[tid]);
        atomicAdd(&s.u.s_hist_p1[w_half][(k >> 4) & 2047u], 1u);
    }
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = scores_v4[vi];
        const uint4 v1 = scores_v4[vi + 256u];
        hist_p1_full(v0);
        hist_p1_full(v1);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec_round; vi += 256u) {
        if (vi < n_vec8) hist_p1_full(scores_v4[vi]);
    }
    if (tail0 + tid < n_vis) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[tail0 + tid]);
        atomicAdd(&s.u.s_hist_p1[w_half][(k >> 4) & 2047u], 1u);
    }
    kir_qsa_topk_lds_barrier();

    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = s.u.s_hist_p1[0][b] + s.u.s_hist_p1[1][b];
        s.u.s_hist_p1[0][b] = c;
        grp_sum += c;
    }
    const uint32_t grp_exc = hix2_block256_exc_scan_u32(grp_sum, tid, s.s_wave_scan2[0], nullptr);
    if (grp_exc < max_sel && grp_exc + grp_sum >= max_sel) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s.u.s_hist_p1[0][b];
            if (cur < max_sel && cur + c >= max_sel) {
                s.s_bkt0 = b;
                s.s_gt0_tot = cur;
                s.s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    }
    kir_qsa_topk_lds_barrier();

    const uint32_t bkt0 = s.s_bkt0;
    const uint32_t gt0_tot = s.s_gt0_tot;
    const uint32_t cand0_tot = s.s_cand0_tot;
    const uint32_t rem_k = max_sel - gt0_tot;

    if (cand0_tot == rem_k && max_sel <= kKirQsaTopkCandCap) {
        auto emit_word_a = [&](uint32_t word, uint32_t bi_base) __attribute__((always_inline)) {
            if (((word & 0xFFFFu) >> 4) >= bkt0) sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi_base;
            if ((word >> 20) >= bkt0) sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi_base + 1u;
        };
        if (tid < lead && (static_cast<uint32_t>(scores_u16[tid]) >> 4) >= bkt0) {
            sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = tid;
        }
        for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
            const uint4 v = scores_v4[vi];
            const uint32_t bi = lead + (vi << 3);
            emit_word_a(v.x, bi + 0u);
            emit_word_a(v.y, bi + 2u);
            emit_word_a(v.z, bi + 4u);
            emit_word_a(v.w, bi + 6u);
        }
        if (tail0 + tid < n_vis && (static_cast<uint32_t>(scores_u16[tail0 + tid]) >> 4) >= bkt0) {
            sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = tail0 + tid;
        }
        kir_qsa_topk_sort_u32_asc_256(sel_blocks, max_sel, tid, s.u.lds.s_cand_idx, kKirQsaTopkCandCap);
        if (tid == 0u) sel_counts[0] = max_sel;
        return;
    }

    if (cand0_tot <= kKirQsaTopkCandCap && max_sel <= kKirQsaTopkCandCap) {
        auto gather_word_b = [&](uint32_t word, uint32_t bi_base) __attribute__((always_inline)) {
            const uint32_t k0 = word & 0xFFFFu;
            const uint32_t h0 = k0 >> 4;
            if (h0 > bkt0) {
                sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi_base;
            } else if (h0 == bkt0) {
                const uint32_t cp = atomicAdd(&s.s_cand_cnt, 1u);
                s.u.lds.s_cand_idx[cp] = bi_base;
                s.u.lds.s_cand_key[cp] = static_cast<uint16_t>(k0 & 15u);
            }
            const uint32_t k1 = word >> 16;
            const uint32_t h1 = k1 >> 4;
            if (h1 > bkt0) {
                sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi_base + 1u;
            } else if (h1 == bkt0) {
                const uint32_t cp = atomicAdd(&s.s_cand_cnt, 1u);
                s.u.lds.s_cand_idx[cp] = bi_base + 1u;
                s.u.lds.s_cand_key[cp] = static_cast<uint16_t>(k1 & 15u);
            }
        };
        if (tid < lead) {
            const uint32_t kv = static_cast<uint32_t>(scores_u16[tid]);
            const uint32_t hi = kv >> 4;
            if (hi > bkt0) sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = tid;
            else if (hi == bkt0) {
                const uint32_t cp = atomicAdd(&s.s_cand_cnt, 1u);
                s.u.lds.s_cand_idx[cp] = tid;
                s.u.lds.s_cand_key[cp] = static_cast<uint16_t>(kv & 15u);
            }
        }
        for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
            const uint4 v = scores_v4[vi];
            const uint32_t bi = lead + (vi << 3);
            gather_word_b(v.x, bi + 0u);
            gather_word_b(v.y, bi + 2u);
            gather_word_b(v.z, bi + 4u);
            gather_word_b(v.w, bi + 6u);
        }
        if (tail0 + tid < n_vis) {
            const uint32_t idx = tail0 + tid;
            const uint32_t kv = static_cast<uint32_t>(scores_u16[idx]);
            const uint32_t hi = kv >> 4;
            if (hi > bkt0) sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = idx;
            else if (hi == bkt0) {
                const uint32_t cp = atomicAdd(&s.s_cand_cnt, 1u);
                s.u.lds.s_cand_idx[cp] = idx;
                s.u.lds.s_cand_key[cp] = static_cast<uint16_t>(kv & 15u);
            }
        }
        kir_qsa_topk_lds_barrier();

        if (tid < 16u) {
            s.u.lds.s_hist_lds[0][tid] = 0u;
            s.u.lds.s_hist_lds[1][tid] = 0u;
        }
        kir_qsa_topk_lds_barrier();

        for (uint32_t j = tid; j < cand0_tot; j += 256u) {
            atomicAdd(&s.u.lds.s_hist_lds[w_half][s.u.lds.s_cand_key[j] & 15u], 1u);
        }
        kir_qsa_topk_lds_barrier();

        if (tid == 0u) {
            uint32_t cur = 0u;
            uint32_t thr4 = 0u;
            uint32_t need = 0u;
            for (int b = 15; b >= 0; --b) {
                const uint32_t c = s.u.lds.s_hist_lds[0][b] + s.u.lds.s_hist_lds[1][b];
                if (cur < rem_k && cur + c >= rem_k) {
                    thr4 = static_cast<uint32_t>(b);
                    need = rem_k - cur;
                    break;
                }
                cur += c;
            }
            s.s_thresh = thr4;
            s.s_prefix_ok = need;
        }
        kir_qsa_topk_lds_barrier();

        const uint32_t low_thresh = s.s_thresh;
        const uint32_t need_eq = s.s_prefix_ok;
        const uint32_t eq_tot = s.u.lds.s_hist_lds[0][low_thresh] + s.u.lds.s_hist_lds[1][low_thresh];
        const uint32_t eq_base = max_sel - need_eq;
        if (eq_tot == need_eq) {
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                const uint32_t ck = static_cast<uint32_t>(s.u.lds.s_cand_key[j]) & 15u;
                const uint32_t my_idx = s.u.lds.s_cand_idx[j];
                if (ck > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s.s_gt_c_cnt, 1u)] = my_idx;
                } else if (ck == low_thresh) {
                    sel_blocks[eq_base + atomicAdd(&s.s_eq_c_cnt, 1u)] = my_idx;
                }
            }
        } else {
            // Emit strictly higher candidates first, then find the exact need_eq-th
            // smallest block index among tied entries in O(cand0_tot) via 4-bit MSB radix.
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if ((static_cast<uint32_t>(s.u.lds.s_cand_key[j]) & 15u) > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s.s_gt_c_cnt, 1u)] = s.u.lds.s_cand_idx[j];
                }
            }
            kir_qsa_topk_lds_barrier();
            uint32_t prefix = 0u;
            uint32_t rem = need_eq;
            for (int shift = 28; shift >= 0; shift -= 4) {
                if (tid < 16u) {
                    s.u.lds.s_hist_lds[0][tid] = 0u;
                    s.u.lds.s_hist_lds[1][tid] = 0u;
                }
                kir_qsa_topk_lds_barrier();
                for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                    if ((static_cast<uint32_t>(s.u.lds.s_cand_key[j]) & 15u) == low_thresh) {
                        const uint32_t idx = s.u.lds.s_cand_idx[j];
                        if (shift == 28 || (idx >> (shift + 4)) == prefix) {
                            atomicAdd(&s.u.lds.s_hist_lds[w_half][(idx >> shift) & 15u], 1u);
                        }
                    }
                }
                kir_qsa_topk_lds_barrier();
                if (tid == 0u) {
                    uint32_t cur = 0u, pick = 0u;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        const uint32_t c = s.u.lds.s_hist_lds[0][b] + s.u.lds.s_hist_lds[1][b];
                        if (cur + c >= rem) {
                            pick = b;
                            rem -= cur;
                            break;
                        }
                        cur += c;
                    }
                    s.s_thresh = pick;
                }
                kir_qsa_topk_lds_barrier();
                prefix = (prefix << 4) | s.s_thresh;
            }
            const uint32_t idx_thresh = prefix;
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if ((static_cast<uint32_t>(s.u.lds.s_cand_key[j]) & 15u) == low_thresh) {
                    const uint32_t my_idx = s.u.lds.s_cand_idx[j];
                    if (my_idx <= idx_thresh) {
                        sel_blocks[eq_base + atomicAdd(&s.s_eq_c_cnt, 1u)] = my_idx;
                    }
                }
            }
        }
        kir_qsa_topk_sort_u32_asc_256(sel_blocks, max_sel, tid, s.u.lds.s_cand_idx, kKirQsaTopkCandCap);
        if (tid == 0u) sel_counts[0] = max_sel;
        return;
    }

    // Fallback (> 2048 candidates in bkt0): exact 16-bucket low-4-bit pass + scan compact.
    for (uint32_t b = tid; b < 32u; b += 256u) {
        s.u.s_hist_p1[b >> 4][b & 15u] = 0u;
    }
    kir_qsa_topk_lds_barrier();

    auto hist_p2 = [&](uint32_t k) __attribute__((always_inline)) {
        if ((k >> 4) == bkt0) atomicAdd(&s.u.s_hist_p1[w_half][k & 15u], 1u);
    };
    if (tid < lead) hist_p2(static_cast<uint32_t>(scores_u16[tid]));
    for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
        const uint4 v = scores_v4[vi];
        hist_p2(v.x & 0xFFFFu); hist_p2(v.x >> 16);
        hist_p2(v.y & 0xFFFFu); hist_p2(v.y >> 16);
        hist_p2(v.z & 0xFFFFu); hist_p2(v.z >> 16);
        hist_p2(v.w & 0xFFFFu); hist_p2(v.w >> 16);
    }
    if (tail0 + tid < n_vis) hist_p2(static_cast<uint32_t>(scores_u16[tail0 + tid]));
    kir_qsa_topk_lds_barrier();

    if (tid == 0u) {
        uint32_t cur = 0u, b4 = 0u, need = 0u;
        for (int b = 15; b >= 0; --b) {
            const uint32_t c = s.u.s_hist_p1[0][b] + s.u.s_hist_p1[1][b];
            if (cur < rem_k && cur + c >= rem_k) {
                b4 = static_cast<uint32_t>(b);
                need = rem_k - cur;
                break;
            }
            cur += c;
        }
        s.s_thresh = (bkt0 << 4) | b4;
        s.s_prefix_ok = need;
    }
    kir_qsa_topk_lds_barrier();

    const uint32_t thresh = s.s_thresh;
    const uint32_t need_eq = s.s_prefix_ok;
    uint32_t local_gt = 0u, local_eq = 0u;
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    uint32_t total_gt = 0u, total_eq = 0u, gt_pos = 0u, eq_pos = 0u;
    kir_qsa_topk_exc_scan_pair_256(local_gt, local_eq, tid, s.s_wave_scan2, gt_pos, eq_pos, &total_gt, &total_eq);
    const uint32_t eq_limit = total_gt + need_eq;
    eq_pos += total_gt;
    if (tid == 0u) {
        sel_counts[0] = (total_gt + total_eq < max_sel) ? (total_gt + total_eq) : max_sel;
    }
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < eq_limit) sel_blocks[eq_pos++] = i;
        }
    }
}

} // namespace hix2_kir
